#!/usr/bin/env python3
from __future__ import annotations

"""Export trained PyTorch classifier checkpoint to TorchScript format."""

import argparse
from pathlib import Path

import torch
from torchvision import models


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for model export."""
    parser = argparse.ArgumentParser(description="Export model to TorchScript.")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", default=Path("models/model.ts"), type=Path)
    parser.add_argument("--model", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18", "efficientnet_b0"])
    parser.add_argument("--num-classes", type=int, required=True)
    return parser.parse_args()


def build_model(name: str, num_classes: int) -> torch.nn.Module:
    """Create model backbone and replace final classifier layer."""
    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def main() -> None:
    """Load checkpoint and export traced TorchScript model."""
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    model = build_model(args.model, args.num_classes)
    state_dict = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    example = torch.randn(1, 3, 224, 224)
    ts_model = torch.jit.trace(model, example)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ts_model.save(str(args.output))
    print(f"Exported TorchScript model to: {args.output}")


if __name__ == "__main__":
    main()
