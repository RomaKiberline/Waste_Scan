"""Evaluate the trained Waste_Scan CNN on the held-out test split.

Run from the repository root:
    python evaluate.py
Results are written to artifacts/evaluation/.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from model import load_classifier, to_rgb

ROOT = Path(__file__).resolve().parent


def read_split(csv_path: Path) -> list[tuple[str, str]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        return [(row["path"], row["label"]) for row in csv.DictReader(stream)]


@torch.inference_mode()
def predict(model, transform, records, batch_size, device):
    """Return the predicted class index and its probability for every image."""
    indices, confidences = [], []
    for start in range(0, len(records), batch_size):
        tensors = []
        for path, _ in records[start:start + batch_size]:
            with Image.open(ROOT / path) as image:
                tensors.append(transform(image))
        probabilities = model(torch.stack(tensors).to(device)).softmax(dim=1).cpu()
        confidence, index = probabilities.max(dim=1)
        indices += index.tolist()
        confidences += confidence.tolist()
        print(f"  {len(indices)}/{len(records)}", end="\r", flush=True)
    print()
    return indices, confidences


def compute_metrics(targets, predictions, class_names):
    """Confusion matrix (rows: true class, columns: predicted) and metrics."""
    size = len(class_names)
    pairs = torch.tensor(targets) * size + torch.tensor(predictions)
    confusion = torch.bincount(pairs, minlength=size**2).reshape(size, size)
    correct = confusion.diag().double()
    predicted = confusion.sum(0).double()
    actual = confusion.sum(1).double()
    # precision: how often a predicted class is right; recall: how much of a class is found
    precision = correct / predicted.clamp(min=1)
    recall = correct / actual.clamp(min=1)
    f1 = 2 * correct / (predicted + actual).clamp(min=1)
    per_class = [
        {"class": name, "precision": precision[i].item(), "recall": recall[i].item(),
         "f1": f1[i].item(), "support": int(actual[i])}
        for i, name in enumerate(class_names)
    ]
    summary = {
        "test_images": len(targets),
        "accuracy": (correct.sum() / len(targets)).item(),
        "macro_precision": precision.mean().item(),
        "macro_recall": recall.mean().item(),
        "macro_f1": f1.mean().item(),
    }
    return confusion, per_class, summary


def plot_confusion(confusion, class_names, output: Path) -> None:
    """Colour shows the share of each true class, numbers show image counts."""
    shares = confusion.double() / confusion.sum(1, keepdim=True).clamp(min=1)
    figure, axis = plt.subplots(figsize=(10, 9))
    image = axis.imshow(shares.numpy(), cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set(xlabel="Predicted class", ylabel="True class", title="Confusion matrix (test)")
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            if confusion[row, column]:
                axis.text(column, row, int(confusion[row, column]), ha="center", va="center",
                          fontsize=8, color="white" if shares[row, column] > 0.5 else "black")
    figure.colorbar(image, ax=axis, label="Share of true class", shrink=0.8)
    figure.tight_layout()
    figure.savefig(output, dpi=130)
    plt.close(figure)


def plot_examples(rows, title: str, output: Path) -> None:
    figure, axes = plt.subplots(3, 4, figsize=(12, 10))
    for axis in axes.flat:
        axis.axis("off")
    for axis, row in zip(axes.flat, rows):
        with Image.open(ROOT / row["path"]) as image:
            axis.imshow(to_rgb(image))
        axis.set_title(
            f"true: {row['label']}\npredicted: {row['predicted']} ({row['confidence']:.0%})",
            fontsize=9,
        )
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output, dpi=110)
    plt.close(figure)


def pick_examples(rows, correct: bool, count: int = 12):
    """The most confident example of each class, so the choice is not hand-picked."""
    chosen = {}
    for row in sorted(rows, key=lambda r: (-r["confidence"], r["path"])):
        if (row["label"] == row["predicted"]) == correct:
            chosen.setdefault(row["label"], row)
    return [chosen[label] for label in sorted(chosen)][:count]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "artifacts" / "baseline_cnn" / "best_model.pt")
    parser.add_argument("--split", type=Path, default=ROOT / "splits" / "test.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "evaluation")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Model file not found: {args.checkpoint}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The class order and preprocessing come from the checkpoint itself.
    model, transform, class_names = load_classifier(args.checkpoint, device)

    records = read_split(args.split)
    missing = [path for path, _ in records if not (ROOT / path).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} images are missing, run scripts/prepare_data.py")
    unknown = {label for _, label in records} - set(class_names)
    if unknown:
        raise SystemExit(f"Labels unknown to the model: {sorted(unknown)}")

    print(f"Evaluating {len(records)} images on {device}")
    predictions, confidences = predict(model, transform, records, args.batch_size, device)
    targets = [class_names.index(label) for _, label in records]
    confusion, per_class, summary = compute_metrics(targets, predictions, class_names)
    summary["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()

    rows = [
        {"path": path, "label": label, "predicted": class_names[index],
         "confidence": round(confidence, 4)}
        for (path, label), index, confidence in zip(records, predictions, confidences)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "per_class.csv", per_class)
    write_csv(args.output_dir / "predictions.csv", rows)
    plot_confusion(confusion, class_names, args.output_dir / "confusion_matrix.png")
    plot_examples(pick_examples(rows, True), "Correct predictions",
                  args.output_dir / "examples_correct.png")
    plot_examples(pick_examples(rows, False), "Incorrect predictions",
                  args.output_dir / "examples_incorrect.png")

    print(f"\n{'Class':<14}{'precision':>10}{'recall':>8}{'f1':>8}{'support':>9}")
    for row in per_class:
        print(f"{row['class']:<14}{row['precision']:>10.3f}{row['recall']:>8.3f}"
              f"{row['f1']:>8.3f}{row['support']:>9}")
    print(f"\nAccuracy:        {summary['accuracy']:.4f}")
    print(f"Macro precision: {summary['macro_precision']:.4f}")
    print(f"Macro recall:    {summary['macro_recall']:.4f}")
    print(f"Macro F1:        {summary['macro_f1']:.4f}")
    print(f"\nSaved to {args.output_dir}")


if __name__ == "__main__":
    main()
