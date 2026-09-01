from __future__ import annotations

"""Model loading and inference utilities for flower recognition."""

import hashlib
import io
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from flower102_labels import class_token_to_flower_name, class_token_to_flower_name_zh


DEFAULT_CLASSES = ["rose", "tulip", "sunflower", "daisy", "dandelion"]


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve runtime device with graceful fallback logic."""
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


class Predictor:
    """Inference wrapper that handles labels, model loading, and prediction."""

    def __init__(
        self,
        weights_path: str = "models/best_model.pth",
        class_map_path: str = "models/class_to_idx.json",
        class_name_map_path: str = "models/class_to_name.json",
        class_name_map_zh_path: str = "models/class_to_name_zh.json",
        model_name: str = "auto",
        device: str | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.class_map_path = Path(class_map_path)
        self.class_name_map_path = Path(class_name_map_path)
        self.class_name_map_zh_path = Path(class_name_map_zh_path)
        self.model_name = model_name
        device_arg = device or os.getenv("FLOWER_DEVICE", "auto")
        self.device = resolve_device(device_arg)

        self.classes = self._load_classes()
        self.class_display_names = self._load_display_names(self.classes)
        self.class_display_names_zh = self._load_display_names_zh(self.classes)
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        self.model: torch.nn.Module | None = None
        self.model_ready = False
        self._load_model_if_possible()

    def _load_classes(self) -> list[str]:
        """Load classes from mapping file; fallback to demo classes."""
        if not self.class_map_path.exists():
            return DEFAULT_CLASSES

        with self.class_map_path.open("r", encoding="utf-8") as f:
            class_to_idx: dict[str, int] = json.load(f)

        idx_to_class = {idx: name for name, idx in class_to_idx.items()}
        return [idx_to_class[i] for i in sorted(idx_to_class)]

    def _load_display_names(self, classes: list[str]) -> dict[str, str]:
        """Load English readable names for classes."""
        if self.class_name_map_path.exists():
            with self.class_name_map_path.open("r", encoding="utf-8") as f:
                data: dict[str, str] = json.load(f)
            return {c: data.get(c, c) for c in classes}
        return {c: class_token_to_flower_name(c) for c in classes}

    def _load_display_names_zh(self, classes: list[str]) -> dict[str, str]:
        """Load Chinese readable names for classes."""
        if self.class_name_map_zh_path.exists():
            with self.class_name_map_zh_path.open("r", encoding="utf-8") as f:
                data: dict[str, str] = json.load(f)
            return {c: data.get(c, c) for c in classes}
        return {c: class_token_to_flower_name_zh(c) for c in classes}

    def _build_model(self, num_classes: int) -> torch.nn.Module:
        """Build the selected backbone with a task-specific classifier head."""
        if self.model_name == "resnet18":
            model = models.resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
            return model

        if self.model_name == "efficientnet_b0":
            model = models.efficientnet_b0(weights=None)
            model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
            return model

        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, num_classes)
        return model

    def _infer_model_name_from_state_dict(self, state_dict: dict[str, torch.Tensor]) -> str:
        """Infer backbone name from checkpoint keys to avoid shape mismatch."""
        keys = state_dict.keys()
        if any(k.startswith("classifier.1.") for k in keys):
            return "efficientnet_b0"
        if any(k.startswith("fc.") for k in keys):
            return "resnet18"
        if any(k.startswith("classifier.3.") for k in keys):
            return "mobilenet_v3_small"
        return "mobilenet_v3_small"

    def _load_model_if_possible(self) -> None:
        """Load model weights if present; keep fallback mode otherwise."""
        if not self.weights_path.exists():
            self.model = None
            self.model_ready = False
            return

        state_dict = torch.load(self.weights_path, map_location=self.device)
        if self.model_name == "auto":
            self.model_name = self._infer_model_name_from_state_dict(state_dict)

        self.model = self._build_model(len(self.classes))
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.model_ready = True

    def _fallback_scores(self, image_bytes: bytes) -> torch.Tensor:
        # Deterministic fallback for demo environments with no trained weights.
        digest = hashlib.sha256(image_bytes).digest()
        values = [digest[i] / 255.0 for i in range(len(self.classes))]
        return torch.tensor(values, dtype=torch.float32)

    def predict_bytes(self, image_bytes: bytes, topk: int = 3) -> dict:
        """Run a forward pass from image bytes and return top-k predictions."""
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        if self.model is None:
            logits = self._fallback_scores(image_bytes)
            probs = torch.softmax(logits, dim=0)
        else:
            with torch.no_grad():
                logits = self.model(tensor).squeeze(0).cpu()
                probs = torch.softmax(logits, dim=0)

        topk = max(1, min(topk, len(self.classes)))
        scores, indices = torch.topk(probs, k=topk)

        top_items = [
            {
                "class_name": self.idx_to_class[idx.item()],
                "display_name": self.class_display_names.get(self.idx_to_class[idx.item()], self.idx_to_class[idx.item()]),
                "display_name_zh": self.class_display_names_zh.get(self.idx_to_class[idx.item()], self.idx_to_class[idx.item()]),
                "score": float(score.item()),
            }
            for score, idx in zip(scores, indices)
        ]
        return {
            "predicted_class": top_items[0]["class_name"],
            "predicted_display_name": top_items[0]["display_name"],
            "predicted_display_name_zh": top_items[0]["display_name_zh"],
            "confidence": top_items[0]["score"],
            "topk": top_items,
        }
