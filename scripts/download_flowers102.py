#!/usr/bin/env python3
from __future__ import annotations

"""Download Oxford Flowers-102 and export ImageFolder-style split data."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.error import URLError

from PIL import Image
from torchvision import datasets

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from flower102_labels import FLOWER102_NAMES, FLOWER102_NAMES_ZH


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset download/export."""
    parser = argparse.ArgumentParser(
        description="Download Oxford Flowers-102 and export to ImageFolder-style splits."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/flowers102"),
        help="Dataset cache directory for torchvision download files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/real_splits"),
        help="Output directory with train/val/test split folders.",
    )
    parser.add_argument("--img-size", type=int, default=224, help="Resized image side length.")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Optional cap per class per split. 0 means no cap.",
    )
    return parser.parse_args()


def save_image(img: Image.Image, dst_path: Path, img_size: int) -> None:
    """Convert image to RGB, resize, and save as JPEG."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB").resize((img_size, img_size))
    rgb.save(dst_path, format="JPEG", quality=95)


def export_split(
    split: str,
    root: Path,
    out_dir: Path,
    img_size: int,
    max_per_class: int,
) -> tuple[int, int]:
    """Export one split into class folders and return saved/skipped counts."""
    try:
        ds = datasets.Flowers102(root=str(root), split=split, download=True)
    except URLError as exc:
        raise RuntimeError(
            "Failed to download Flowers-102. Network or SSL certificate issue detected.\n"
            "If you are on macOS Python.org build, run:\n"
            "  /Applications/Python\\ 3.11/Install\\ Certificates.command\n"
            "Then retry this script.\n"
            f"Original error: {exc}"
        ) from exc

    saved_count = 0
    skipped_count = 0
    class_counts: dict[str, int] = defaultdict(int)

    for img, label in ds:
        label_id = int(label) + 1
        class_name = f"class_{label_id:03d}"
        if max_per_class > 0 and class_counts[class_name] >= max_per_class:
            skipped_count += 1
            continue

        file_idx = class_counts[class_name]
        dst = out_dir / split / class_name / f"{file_idx:05d}.jpg"
        save_image(img, dst, img_size=img_size)
        class_counts[class_name] += 1
        saved_count += 1

    print(
        f"[{split}] saved={saved_count}, skipped={skipped_count}, "
        f"num_classes={len(class_counts)}"
    )
    return saved_count, skipped_count


def main() -> None:
    """Execute dataset download, conversion, and label-map export."""
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    total_saved = 0
    total_skipped = 0
    for split in ("train", "val", "test"):
        saved, skipped = export_split(
            split=split,
            root=args.root,
            out_dir=args.output,
            img_size=args.img_size,
            max_per_class=args.max_per_class,
        )
        total_saved += saved
        total_skipped += skipped

    class_to_name = {f"class_{i:03d}": FLOWER102_NAMES[i] for i in range(1, 103)}
    map_path = args.output / "class_to_name.json"
    with map_path.open("w", encoding="utf-8") as f:
        json.dump(class_to_name, f, ensure_ascii=False, indent=2)
    class_to_name_zh = {f"class_{i:03d}": FLOWER102_NAMES_ZH[i] for i in range(1, 103)}
    map_zh_path = args.output / "class_to_name_zh.json"
    with map_zh_path.open("w", encoding="utf-8") as f:
        json.dump(class_to_name_zh, f, ensure_ascii=False, indent=2)

    print(f"Done. Exported Flowers-102 to: {args.output}")
    print(f"Total saved={total_saved}, total skipped={total_skipped}")
    print(f"Saved readable class names to: {map_path}")
    print(f"Saved Chinese class names to: {map_zh_path}")


if __name__ == "__main__":
    main()
