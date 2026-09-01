#!/usr/bin/env python3
from __future__ import annotations

"""Evaluation script with confusion matrix and misclassification export."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate flower recognition model.")
    parser.add_argument("--test-dir", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--class-map", type=Path, default=Path("models/class_to_idx.json"))
    parser.add_argument(
        "--class-name-map",
        type=Path,
        default=Path("models/class_to_name_zh.json"),
        help="Optional readable class name mapping JSON.",
    )
    parser.add_argument("--model", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18", "efficientnet_b0"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--confusion-image",
        type=Path,
        default=Path("models/confusion_matrix.png"),
        help="Output confusion matrix image path.",
    )
    parser.add_argument(
        "--normalize-confusion",
        action="store_true",
        help="Normalize confusion matrix by each true label row.",
    )
    parser.add_argument(
        "--misclassified-dir",
        type=Path,
        default=Path("models/misclassified"),
        help="Directory to export misclassified samples.",
    )
    parser.add_argument(
        "--max-misclassified-copy",
        type=int,
        default=300,
        help="Maximum number of misclassified image files to copy.",
    )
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


def macro_f1(conf_mat: torch.Tensor) -> float:
    """Compute macro F1-score from confusion matrix."""
    f1_scores = []
    for i in range(conf_mat.size(0)):
        tp = conf_mat[i, i].item()
        fp = conf_mat[:, i].sum().item() - tp
        fn = conf_mat[i, :].sum().item() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision + recall == 0:
            f1_scores.append(0.0)
        else:
            f1_scores.append(2 * precision * recall / (precision + recall))
    return sum(f1_scores) / max(len(f1_scores), 1)


def save_confusion_matrix_image(
    conf_mat: torch.Tensor,
    labels: list[str],
    output_path: Path,
    normalize: bool,
) -> None:
    """Save confusion matrix visualization as PNG."""
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required to export confusion matrix image. "
            "Please run: pip install matplotlib"
        ) from exc

    mat = conf_mat.float().cpu()
    if normalize:
        row_sum = mat.sum(dim=1, keepdim=True).clamp(min=1.0)
        mat = mat / row_sum

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig_size = max(8, min(28, int(len(labels) * 0.35)))
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(mat.numpy(), interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix (Normalized)" if normalize else "Confusion Matrix")
    plt.colorbar(fraction=0.046, pad=0.04)
    ticks = range(len(labels))
    plt.xticks(ticks, labels, rotation=90, fontsize=7)
    plt.yticks(ticks, labels, fontsize=7)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def load_display_labels(class_to_idx: dict[str, int], class_name_map_path: Path) -> list[str]:
    """Load display labels for plot axes and report output."""
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in sorted(idx_to_class)]
    if not class_name_map_path.exists():
        return class_names
    with class_name_map_path.open("r", encoding="utf-8") as f:
        mapping: dict[str, str] = json.load(f)
    return [mapping.get(name, name) for name in class_names]


def export_misclassified(
    items: list[dict[str, str | int]],
    output_dir: Path,
    max_copy: int,
) -> tuple[Path, int]:
    """Export misclassified samples to CSV and optionally copy image files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "misclassified.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_index",
                "source_path",
                "true_class",
                "true_name",
                "pred_class",
                "pred_name",
            ],
        )
        writer.writeheader()
        writer.writerows(items)

    copied = 0
    for item in items:
        if copied >= max_copy:
            break
        src = Path(str(item["source_path"]))
        if not src.exists():
            continue
        group_dir = output_dir / f"{item['true_class']}__to__{item['pred_class']}"
        group_dir.mkdir(parents=True, exist_ok=True)
        dst_name = f"{int(item['sample_index']):06d}_{src.name}"
        shutil.copy2(src, group_dir / dst_name)
        copied += 1

    return csv_path, copied


def main() -> None:
    """Run evaluation and export analysis artifacts."""
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")
    if not args.class_map.exists():
        raise FileNotFoundError(f"Class map not found: {args.class_map}")

    with args.class_map.open("r", encoding="utf-8") as f:
        class_to_idx: dict[str, int] = json.load(f)
    num_classes = len(class_to_idx)
    display_labels = load_display_labels(class_to_idx, args.class_name_map)
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    idx_to_display = {idx: display_labels[idx] for idx in range(len(display_labels))}

    device = resolve_device(args.device)
    print(f"Using device: {device}")
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    test_ds = datasets.ImageFolder(args.test_dir, transform=transform)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(args.model, num_classes=num_classes).to(device)
    state_dict = torch.load(args.weights, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    total_correct = 0
    total_count = 0
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    misclassified_items: list[dict[str, str | int]] = []

    with torch.no_grad():
        running_idx = 0
        for images, targets in test_loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            total_correct += (preds == targets).sum().item()
            total_count += targets.size(0)

            targets_cpu = targets.cpu()
            preds_cpu = preds.cpu()
            for local_idx, (t, p) in enumerate(zip(targets_cpu, preds_cpu)):
                t_idx = t.item()
                p_idx = p.item()
                conf_mat[t_idx, p_idx] += 1

                if t_idx != p_idx:
                    ds_idx = running_idx + local_idx
                    src_path = test_ds.samples[ds_idx][0] if ds_idx < len(test_ds.samples) else ""
                    misclassified_items.append(
                        {
                            "sample_index": ds_idx,
                            "source_path": src_path,
                            "true_class": idx_to_class[t_idx],
                            "true_name": idx_to_display[t_idx],
                            "pred_class": idx_to_class[p_idx],
                            "pred_name": idx_to_display[p_idx],
                        }
                    )
            running_idx += targets.size(0)

    acc = total_correct / max(total_count, 1)
    f1 = macro_f1(conf_mat)
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1: {f1:.4f}")
    print("Confusion Matrix:")
    print(conf_mat)
    save_confusion_matrix_image(
        conf_mat=conf_mat,
        labels=display_labels,
        output_path=args.confusion_image,
        normalize=args.normalize_confusion,
    )
    print(f"Confusion matrix image saved to: {args.confusion_image}")

    csv_path, copied_count = export_misclassified(
        items=misclassified_items,
        output_dir=args.misclassified_dir,
        max_copy=max(args.max_misclassified_copy, 0),
    )
    print(f"Misclassified samples: {len(misclassified_items)}")
    print(f"Misclassified CSV saved to: {csv_path}")
    print(f"Misclassified images copied: {copied_count} -> {args.misclassified_dir}")


if __name__ == "__main__":
    main()
