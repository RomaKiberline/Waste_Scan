"""Prepare the Garbage Classification dataset.

Steps: extract to data/raw, verify images, exclude corrupted files and
duplicates, and save a stratified 70/15/15 split to splits/*.csv.

Usage (from the repository root):
    python scripts/prepare_data.py path/to/archive.zip
    python scripts/prepare_data.py            # use an existing data/raw
"""

import argparse
import csv
import hashlib
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EXPECTED_CLASSES = {
    "battery", "biological", "brown-glass", "cardboard", "clothes",
    "green-glass", "metal", "paper", "plastic", "shoes", "trash",
    "white-glass",
}
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


def extract(archive: Path, raw_dir: Path) -> None:
    """Copy images to raw_dir/<class>/<file>, dropping the archive's top folder."""
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            path = PurePosixPath(info.filename)
            if info.is_dir() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            class_name = path.parent.name
            if class_name not in EXPECTED_CLASSES:
                print(f"Skipped (unknown folder): {info.filename}")
                continue
            target = raw_dir / class_name / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as source, open(target, "wb") as destination:
                shutil.copyfileobj(source, destination)


def verify(raw_dir: Path) -> tuple[dict[str, list[Path]], list[str]]:
    """Fully decode every image; return readable files per class and problems."""
    images, problems = {}, []
    found = {p.name for p in raw_dir.iterdir() if p.is_dir()}
    problems += [f"Missing class folder: {n}" for n in sorted(EXPECTED_CLASSES - found)]
    problems += [f"Unexpected folder: {n}" for n in sorted(found - EXPECTED_CLASSES)]

    for class_name in sorted(found):
        images[class_name] = []
        for path in sorted((raw_dir / class_name).iterdir(), key=lambda p: p.name):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                problems.append(f"Not an image: {path}")
                continue
            try:
                with Image.open(path) as img:
                    img.load()
                images[class_name].append(path)
            except Exception as error:
                problems.append(f"Unreadable: {path} ({error})")
        if not images[class_name]:
            problems.append(f"No readable images in: {class_name}")
    return images, problems


def image_hashes(path: Path) -> tuple[str, int]:
    """Return an exact hash of the pixels and a 256-bit perceptual (difference) hash."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    exact = hashlib.sha256(f"{rgb.size}".encode() + rgb.tobytes()).hexdigest()
    pixels = rgb.convert("L").resize((17, 16), Image.Resampling.LANCZOS).tobytes()
    perceptual = 0
    for row in range(16):
        for col in range(16):
            left = row * 17 + col
            perceptual = perceptual << 1 | (pixels[left] > pixels[left + 1])
    return exact, perceptual


def clean(images: dict[str, list[Path]]):
    """Drop duplicates and group look-alike images.

    Identical pictures: keep one copy. Identical pictures stored under
    different classes have conflicting labels, so all copies are dropped.
    Pictures with the same perceptual hash are kept, but grouped so that
    they always end up in the same split.

    Returns {class: [group, ...]} and a list of (path, reason) exclusions.
    """
    exact_matches = defaultdict(list)
    perceptual = {}
    for class_name in sorted(images):
        for path in images[class_name]:
            exact, perceptual[path] = image_hashes(path)
            exact_matches[exact].append((class_name, path))

    excluded = []
    look_alikes = defaultdict(list)
    for matches in exact_matches.values():
        if len({class_name for class_name, _ in matches}) > 1:
            excluded += [(path, "same image in different classes") for _, path in matches]
            continue
        class_name, kept = matches[0]
        excluded += [(path, f"duplicate of {kept.name}") for _, path in matches[1:]]
        look_alikes[perceptual[kept]].append((class_name, kept))

    groups = defaultdict(list)
    for matches in look_alikes.values():
        if len({class_name for class_name, _ in matches}) > 1:
            excluded += [(path, "look-alike images in different classes") for _, path in matches]
        else:
            groups[matches[0][0]].append([path for _, path in matches])
    return groups, excluded


def split(groups: dict[str, list[list[Path]]], seed: int = SEED):
    """Stratified split: each class is divided 70/15/15, groups stay together."""
    rng = random.Random(seed)
    splits = {name: [] for name in SPLIT_RATIOS}
    for class_name in sorted(groups):
        class_groups = sorted(groups[class_name], key=lambda g: g[0].name)
        rng.shuffle(class_groups)
        class_groups.sort(key=len, reverse=True)  # place large groups first
        total = sum(map(len, class_groups))
        counts = dict.fromkeys(SPLIT_RATIOS, 0)
        for group in class_groups:
            # the split that is furthest below its target share
            name = min(SPLIT_RATIOS, key=lambda n: counts[n] / (SPLIT_RATIOS[n] * total))
            counts[name] += len(group)
            splits[name] += [(path, class_name) for path in group]
    return splits


def relative(path: Path, raw_dir: Path) -> str:
    """Path as stored in the CSV files: data/raw/<class>/<file>."""
    return f"data/raw/{path.relative_to(raw_dir).as_posix()}"


def save_csv(output: Path, header: list[str], rows: list) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def save_preview(images: dict[str, list[Path]], output: Path, per_class: int = 5) -> None:
    """Save a grid of random samples (one row per class) for a visual check."""
    size, label_width = 128, 110
    sheet = Image.new("RGB", (label_width + size * per_class, size * len(images)), "white")
    draw = ImageDraw.Draw(sheet)
    rng = random.Random(SEED)
    for row, (class_name, paths) in enumerate(images.items()):
        draw.text((5, row * size + size // 2), class_name, fill="black")
        for col, path in enumerate(rng.sample(paths, min(per_class, len(paths)))):
            with Image.open(path) as img:
                thumb = img.convert("RGB")
                thumb.thumbnail((size, size))
                sheet.paste(thumb, (label_width + col * size, row * size))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="zip downloaded from Kaggle")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--preview", type=Path, default=ROOT / "reports" / "samples.png")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    args = parser.parse_args()

    if args.archive:
        extract(args.archive, args.raw_dir)
    if not args.raw_dir.is_dir():
        print(f"Folder not found: {args.raw_dir}. Pass the path to the zip archive.")
        return 1

    images, problems = verify(args.raw_dir)
    print(f"\n{'Class':<15}{'Images':>8}")
    for class_name, paths in images.items():
        print(f"{class_name:<15}{len(paths):>8}")
    print(f"{'TOTAL':<15}{sum(map(len, images.values())):>8}")

    images = {name: paths for name, paths in images.items() if paths}
    if images:
        save_preview(images, args.preview)
        print(f"\nSample grid saved to {args.preview}")

    print(f"\nProblems: {len(problems)}")
    for problem in problems:
        print(" -", problem)

    missing = EXPECTED_CLASSES - set(images)
    if missing:
        print(f"\nSplits not created, no images for: {', '.join(sorted(missing))}")
        return 1

    # Unreadable files are not in `images`, so they never reach the splits.
    print("\nSearching for duplicates...")
    groups, excluded = clean({name: images[name] for name in EXPECTED_CLASSES})
    splits = split(groups)

    for name, rows in splits.items():
        csv_rows = sorted((relative(path, args.raw_dir), label) for path, label in rows)
        save_csv(args.splits_dir / f"{name}.csv", ["path", "label"], csv_rows)
    excluded_rows = sorted((relative(path, args.raw_dir), reason) for path, reason in excluded)
    save_csv(args.splits_dir / "excluded.csv", ["path", "reason"], excluded_rows)

    per_split = {name: Counter(label for _, label in rows) for name, rows in splits.items()}
    print(f"Excluded duplicates: {len(excluded)}")
    print(f"\n{'Class':<15}{'train':>8}{'val':>8}{'test':>8}")
    for class_name in sorted(groups):
        print(f"{class_name:<15}" + "".join(f"{per_split[n][class_name]:>8}" for n in splits))
    print(f"{'TOTAL':<15}" + "".join(f"{len(rows):>8}" for rows in splits.values()))
    print(f"\nSplits saved to {args.splits_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
