"""Train the Waste_Scan baseline CNN using the team's saved CSV splits.

Run from the repository root:
    python train.py --epochs 15 --batch-size 32
Quick pipeline check (not a quality measurement):
    python train.py --smoke-test
"""
import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import ARCHITECTURE, IMAGE_SIZE, NORMALIZATION, WasteCNN, get_transform

ROOT = Path(__file__).resolve().parent


def read_split(csv_path, data_root):
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{csv_path} must have path and label columns.")
        records = [
            {"path": (data_root / row["path"]).resolve(), "label": row["label"]}
            for row in reader
        ]
    if not records:
        raise ValueError(f"Empty split: {csv_path}")
    missing = [str(row["path"]) for row in records if not row["path"].is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images are missing. Download/extract the dataset to "
            f"{data_root / 'data/raw'}. Examples: {missing[:3]}"
        )
    paths = [row["path"] for row in records]
    if len(paths) != len(set(paths)):
        raise ValueError(f"Repeated file paths in {csv_path}")
    return records


def small_subset(records, per_class):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["label"]].append(row)
    return [row for label in sorted(grouped) for row in grouped[label][:per_class]]


class WasteDataset(Dataset):
    def __init__(self, records, class_to_index, transform):
        self.records = records
        self.class_to_index = class_to_index
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        try:
            with Image.open(row["path"]) as image:
                tensor = self.transform(image)
        except Exception as error:
            raise RuntimeError(f"Cannot read image: {row['path']}") from error
        return tensor, self.class_to_index[row["label"]]


def run_epoch(model, loader, criterion, device, num_classes, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_images = 0.0, 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    amp_enabled = scaler is not None and scaler.is_enabled()
    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Loss became non-finite; check inputs or lower the learning rate.")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        targets = labels.detach().cpu()
        predictions = logits.detach().argmax(dim=1).cpu()
        confusion += torch.bincount(
            targets * num_classes + predictions, minlength=num_classes**2
        ).reshape(num_classes, num_classes)
        total_loss += loss.detach().item() * images.shape[0]
        total_images += images.shape[0]
        if training and batch_index % 100 == 0:
            print(f"  batch {batch_index}/{len(loader)} | loss {total_loss / total_images:.4f}", flush=True)
    true_positives = confusion.diag().double()
    denominators = confusion.sum(0).double() + confusion.sum(1).double()
    class_f1 = 2 * true_positives / denominators.clamp(min=1)
    return {
        "loss": total_loss / total_images,
        "accuracy": true_positives.sum().item() / total_images,
        "macro_f1": class_f1.mean().item(),
    }


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_curves(history, output_path):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = [row["epoch"] for row in history]
    for axis, metric in zip(axes, ("loss", "accuracy", "macro_f1")):
        axis.plot(epochs, [row[f"train_{metric}"] for row in history], label="Train")
        axis.plot(epochs, [row[f"val_{metric}"] for row in history], label="Validation")
        axis.set(xlabel="Epoch", ylabel=metric.replace("_", " ").title())
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0, help="Zero is a safe Windows default.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke-test", action="store_true",
                        help="One epoch on a few images per class; not an accuracy estimate.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.image_size < 16:
        parser.error("epochs, batch-size and patience must be positive; image-size must be >= 16.")
    if args.workers < 0 or args.learning_rate <= 0:
        parser.error("workers must be nonnegative and learning-rate must be positive.")
    args.data_root = args.data_root.resolve()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check the PyTorch installation or use --device cpu.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    train_csv = args.data_root / "splits/train.csv"
    val_csv = args.data_root / "splits/val.csv"
    train_records = read_split(train_csv, args.data_root)
    val_records = read_split(val_csv, args.data_root)
    class_names = sorted({row["label"] for row in train_records})
    if len(class_names) < 2:
        raise ValueError("Training requires at least two classes.")
    if {row["label"] for row in val_records} != set(class_names):
        raise ValueError("Train and validation splits must contain the same classes.")
    if {row["path"] for row in train_records} & {row["path"] for row in val_records}:
        raise ValueError("Train and validation file paths overlap.")
    training_class_counts = dict(sorted(Counter(row["label"] for row in train_records).items()))
    if args.smoke_test:
        train_records = small_subset(train_records, 4)
        val_records = small_subset(val_records, 2)
        args.epochs = 1
        args.batch_size = min(args.batch_size, 8)
        print("SMOKE TEST: a pipeline check only; its metrics do not measure model quality.", flush=True)

    output_dir = args.output_dir or args.data_root / "artifacts" / (
        "smoke_test" if args.smoke_test else "baseline_cnn"
    )
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Choose a new --output-dir.")
    output_dir.mkdir(parents=True, exist_ok=True)

    class_to_index = {name: index for index, name in enumerate(class_names)}
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        WasteDataset(train_records, class_to_index, get_transform(args.image_size, training=True)),
        batch_size=args.batch_size, shuffle=True, generator=generator,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        WasteDataset(val_records, class_to_index, get_transform(args.image_size)),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    model = WasteCNN(len(class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    configuration = {
        "architecture": ARCHITECTURE,
        "class_names": class_names,
        "preprocessing": {"image_size": args.image_size, **NORMALIZATION},
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "patience": args.patience,
        "workers": args.workers, "smoke_test": args.smoke_test,
        "device": str(device), "mixed_precision": scaler.is_enabled(),
        "torch_version": str(torch.__version__),
        "train_images": len(train_records), "val_images": len(val_records),
        "training_class_counts": training_class_counts,
        "split_sha256": {
            "train": hashlib.sha256(train_csv.read_bytes()).hexdigest(),
            "val": hashlib.sha256(val_csv.read_bytes()).hexdigest(),
        },
        "selection_metric": "validation_macro_f1",
    }
    save_json(output_dir / "config.json", configuration)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Device: {device_name} | classes: {len(class_names)}", flush=True)
    print(f"Train: {len(train_records)} | validation: {len(val_records)} | batch: {args.batch_size}", flush=True)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"Results: {output_dir}", flush=True)

    history, best_score, stale_epochs = [], -1.0, 0
    history_fields = ["epoch", "train_loss", "train_accuracy", "train_macro_f1",
                      "val_loss", "val_accuracy", "val_macro_f1", "seconds"]
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=history_fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            training = run_epoch(model, train_loader, criterion, device, len(class_names), optimizer, scaler)
            validation = run_epoch(model, val_loader, criterion, device, len(class_names), scaler=scaler)
            row = {"epoch": epoch,
                   **{f"train_{key}": value for key, value in training.items()},
                   **{f"val_{key}": value for key, value in validation.items()},
                   "seconds": time.perf_counter() - started}
            history.append(row)
            writer.writerow(row)
            stream.flush()
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train loss {training['loss']:.4f}, "
                f"acc {training['accuracy']:.3f} | val loss {validation['loss']:.4f}, "
                f"acc {validation['accuracy']:.3f}, macro F1 {validation['macro_f1']:.3f} "
                f"| {row['seconds']:.1f}s", flush=True,
            )
            if validation["macro_f1"] > best_score:
                best_score, stale_epochs = validation["macro_f1"], 0
                metadata = {
                    **configuration, "best_epoch": epoch,
                    "val_loss": validation["loss"], "val_accuracy": validation["accuracy"],
                    "val_macro_f1": validation["macro_f1"],
                }
                checkpoint = {
                    **metadata,
                    "model_state_dict": {
                        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                    },
                }
                torch.save(checkpoint, output_dir / "best_model.pt")
                save_json(output_dir / "metadata.json", metadata)
            else:
                stale_epochs += 1
            scheduler.step(validation["macro_f1"])
            save_curves(history, output_dir / "training_curves.png")
            if stale_epochs >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improving validation macro F1.", flush=True)
                break

    print(f"Finished. Best validation macro F1: {best_score:.4f}", flush=True)
    print(f"Saved model: {output_dir / 'best_model.pt'}", flush=True)
    print("Use the separate test split for the later final evaluation.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        raise SystemExit(f"Error: {error}")
