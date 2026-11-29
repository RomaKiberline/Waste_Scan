"""Extract the Garbage Classification dataset to data/raw and verify it.

Usage (from the repository root):
    python scripts/prepare_data.py path/to/archive.zip
    python scripts/prepare_data.py            # only verify an existing data/raw
"""

import argparse
import random
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EXPECTED_CLASSES = {
    "battery", "biological", "brown-glass", "cardboard", "clothes",
    "green-glass", "metal", "paper", "plastic", "shoes", "trash",
    "white-glass",
}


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
        for path in sorted((raw_dir / class_name).iterdir()):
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


def save_preview(images: dict[str, list[Path]], output: Path, per_class: int = 5) -> None:
    """Save a grid of random samples (one row per class) for a visual check."""
    size, label_width = 128, 110
    sheet = Image.new("RGB", (label_width + size * per_class, size * len(images)), "white")
    draw = ImageDraw.Draw(sheet)
    rng = random.Random(42)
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
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
