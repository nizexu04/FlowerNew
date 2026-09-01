#!/usr/bin/env python3
from __future__ import annotations

"""Prepare clean train/val/test splits from custom flower image folders."""

import argparse
import random
import shutil
from pathlib import Path

from PIL import Image, UnidentifiedImageError


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for split preparation."""
    parser = argparse.ArgumentParser(description="Prepare train/val/test splits for flower images.")
    parser.add_argument("--input", required=True, type=Path, help="Root dir with class subdirectories.")
    parser.add_argument("--output", required=True, type=Path, help="Output split directory.")
    parser.add_argument("--img-size", type=int, default=224, help="Output image side length.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test ratio.")
    return parser.parse_args()


def is_image_file(path: Path) -> bool:
    """Return True if file extension is a supported image format."""
    return path.suffix.lower() in IMAGE_EXTS


def save_rgb_resized(src_path: Path, dst_path: Path, img_size: int) -> bool:
    """Safely load, convert, resize, and save an image."""
    try:
        with Image.open(src_path) as img:
            img = img.convert("RGB").resize((img_size, img_size))
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst_path, format="JPEG")
        return True
    except (UnidentifiedImageError, OSError):
        return False


def main() -> None:
    """Split dataset by class and export normalized JPEG files."""
    args = parse_args()
    random.seed(args.seed)

    if not args.input.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input}")

    if args.val_ratio < 0 or args.test_ratio < 0 or args.val_ratio + args.test_ratio >= 1:
        raise ValueError("val_ratio + test_ratio must be in [0, 1).")

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    class_dirs = [p for p in args.input.iterdir() if p.is_dir()]
    if not class_dirs:
        raise ValueError("No class subdirectories found in input.")

    for class_dir in sorted(class_dirs):
        files = [p for p in class_dir.rglob("*") if p.is_file() and is_image_file(p)]
        random.shuffle(files)

        n = len(files)
        n_test = int(n * args.test_ratio)
        n_val = int(n * args.val_ratio)
        n_train = n - n_val - n_test

        split_map = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }

        valid_count = 0
        for split_name, split_files in split_map.items():
            for i, src in enumerate(split_files):
                dst = args.output / split_name / class_dir.name / f"{i:05d}.jpg"
                if save_rgb_resized(src, dst, args.img_size):
                    valid_count += 1

        print(f"{class_dir.name}: total={n}, valid_saved={valid_count}")

    print(f"Done. Output saved to: {args.output}")


if __name__ == "__main__":
    main()
