#!/usr/bin/env python3
from __future__ import annotations

"""Training script for flower classification models."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from flower102_labels import class_token_to_flower_name, class_token_to_flower_name_zh


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Train flower recognition model.")
    parser.add_argument("--train-dir", required=True, type=Path)
    parser.add_argument("--val-dir", required=True, type=Path)
    parser.add_argument("--model", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="plateau", choices=["none", "plateau", "cosine"])
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience by val_acc.")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="Minimal val_acc improvement to reset patience.")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--output", type=Path, default=Path("models/best_model.pth"))
    parser.add_argument("--history-path", type=Path, default=Path("models/train_history.json"))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    """Resolve compute device with explicit override support."""
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in current environment.")
        return torch.device("cuda")
    if device_arg == "mps":
        if not (torch.backends.mps.is_built() and torch.backends.mps.is_available()):
            raise RuntimeError("MPS is not available in current environment.")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(name: str, num_classes: int) -> nn.Module:
    """Create model backbone and replace final classifier layer."""
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Evaluate loss and accuracy on a dataloader."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += loss.item() * targets.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == targets).sum().item()
            total_count += targets.size(0)
    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


def _detect_zero_based_class_tokens(class_names: list[str]) -> bool | None:
    """Infer whether class tokens start from 0 or 1 for label mapping."""
    tokens = []
    for name in class_names:
        m = re.fullmatch(r"class_(\d{3})", name)
        if not m:
            return None
        tokens.append(int(m.group(1)))
    if not tokens:
        return None
    if min(tokens) == 0:
        return True
    if min(tokens) == 1:
        return False
    return None


def main() -> None:
    """Execute end-to-end training with scheduler, early stop, and logging."""
    args = parse_args()
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    train_tfms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tfms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(args.train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(args.val_dir, transform=val_tfms)
    num_classes = len(train_ds.classes)
    print(f"Classes ({num_classes}): {train_ds.classes}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(args.model, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler: torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=args.min_lr,
        )
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(args.epochs, 1),
            eta_min=args.min_lr,
        )
    else:
        scheduler = None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.history_path.parent.mkdir(parents=True, exist_ok=True)
    class_map_path = args.output.parent / "class_to_idx.json"
    with class_map_path.open("w", encoding="utf-8") as f:
        json.dump(train_ds.class_to_idx, f, ensure_ascii=False, indent=2)
    zero_based = _detect_zero_based_class_tokens(train_ds.classes)
    class_to_name = {name: class_token_to_flower_name(name, zero_based=zero_based) for name in train_ds.classes}
    class_name_map_path = args.output.parent / "class_to_name.json"
    with class_name_map_path.open("w", encoding="utf-8") as f:
        json.dump(class_to_name, f, ensure_ascii=False, indent=2)
    class_to_name_zh = {name: class_token_to_flower_name_zh(name, zero_based=zero_based) for name in train_ds.classes}
    class_name_map_zh_path = args.output.parent / "class_to_name_zh.json"
    with class_name_map_zh_path.open("w", encoding="utf-8") as f:
        json.dump(class_to_name_zh, f, ensure_ascii=False, indent=2)

    best_acc = 0.0
    best_epoch = 0
    no_improve_epochs = 0
    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_count = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * targets.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == targets).sum().item()
            total_count += targets.size(0)

        train_loss = total_loss / max(total_count, 1)
        train_acc = total_correct / max(total_count, 1)
        val_loss, val_acc = evaluate(model, val_loader, device)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={current_lr:.6f}"
        )

        if scheduler is not None:
            if args.scheduler == "plateau":
                scheduler.step(val_acc)
            else:
                scheduler.step()

        improved = val_acc > best_acc + args.min_delta
        if improved:
            best_acc = val_acc
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save(model.state_dict(), args.output)
            print(f"Saved best model to {args.output} (val_acc={best_acc:.4f})")
        else:
            no_improve_epochs += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": current_lr,
                "improved": improved,
                "elapsed_sec": round(time.time() - epoch_start, 3),
            }
        )
        with args.history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

        if no_improve_epochs >= args.patience:
            print(
                f"Early stopping at epoch {epoch}: "
                f"no val_acc improvement for {no_improve_epochs} epochs."
            )
            break

    print(f"Training finished. Best val_acc={best_acc:.4f} at epoch={best_epoch}")
    print(f"Class mapping saved to: {class_map_path}")
    print(f"Class display names saved to: {class_name_map_path}")
    print(f"Chinese class names saved to: {class_name_map_zh_path}")
    print(f"Training history saved to: {args.history_path}")


if __name__ == "__main__":
    main()
