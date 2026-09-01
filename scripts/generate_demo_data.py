#!/usr/bin/env python3
from __future__ import annotations

"""Generate synthetic flower-like images for quick end-to-end demo runs."""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


CLASSES = ["rose", "tulip", "sunflower", "daisy", "dandelion"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for demo data generation."""
    parser = argparse.ArgumentParser(description="Generate demo flower-like images.")
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--per-class", type=int, default=120)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def class_color(name: str) -> tuple[int, int, int]:
    """Return representative RGB color for each demo flower class."""
    colors = {
        "rose": (220, 40, 60),
        "tulip": (255, 120, 40),
        "sunflower": (250, 200, 20),
        "daisy": (235, 235, 235),
        "dandelion": (245, 180, 30),
    }
    return colors[name]


def draw_flower(img: Image.Image, flower_name: str) -> None:
    """Draw a simple procedural flower shape on top of the background."""
    draw = ImageDraw.Draw(img)
    w, h = img.size
    cx = random.randint(w // 3, 2 * w // 3)
    cy = random.randint(h // 3, 2 * h // 3)
    petals = random.randint(8, 16)
    petal_color = class_color(flower_name)
    center_color = (90, 60, 20)

    for i in range(petals):
        angle = (360 / petals) * i
        r = random.randint(45, 70)
        px = int(cx + r * 0.9 * (random.random() - 0.5))
        py = int(cy + r * 0.9 * (random.random() - 0.5))
        rx = random.randint(18, 30)
        ry = random.randint(10, 18)
        draw.ellipse((px - rx, py - ry, px + rx, py + ry), fill=petal_color)

    draw.ellipse((cx - 18, cy - 18, cx + 18, cy + 18), fill=center_color)
    stem_x = cx + random.randint(-5, 5)
    draw.line((stem_x, cy + 20, stem_x, h - 20), fill=(40, 140, 40), width=5)


def noisy_bg(size: int) -> Image.Image:
    """Create a light noisy background to reduce overfitting to flat colors."""
    r = random.randint(180, 235)
    g = random.randint(200, 245)
    b = random.randint(180, 235)
    img = Image.new("RGB", (size, size), (r, g, b))
    draw = ImageDraw.Draw(img)
    for _ in range(80):
        x = random.randint(0, size - 1)
        y = random.randint(0, size - 1)
        rr = random.randint(1, 3)
        color = (
            max(0, min(255, r + random.randint(-20, 20))),
            max(0, min(255, g + random.randint(-20, 20))),
            max(0, min(255, b + random.randint(-20, 20))),
        )
        draw.ellipse((x - rr, y - rr, x + rr, y + rr), fill=color)
    return img


def main() -> None:
    """Generate class folders and save synthetic samples."""
    args = parse_args()
    random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    for class_name in CLASSES:
        class_dir = args.output / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            img = noisy_bg(args.size)
            draw_flower(img, class_name)
            img.save(class_dir / f"{i:05d}.jpg", format="JPEG", quality=92)
        print(f"Generated {args.per_class} images for class '{class_name}'")

    print(f"Done. Demo data saved to: {args.output}")


if __name__ == "__main__":
    main()
