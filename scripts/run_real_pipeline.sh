#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

echo "[1/3] Download and convert Oxford Flowers-102..."
"${PYTHON_BIN}" scripts/download_flowers102.py \
  --root data/flowers102 \
  --output data/real_splits \
  --img-size 224

echo "[2/3] Train model on real dataset..."
"${PYTHON_BIN}" scripts/train.py \
  --train-dir data/real_splits/train \
  --val-dir data/real_splits/val \
  --model mobilenet_v3_small \
  --epochs 12 \
  --batch-size 32 \
  --lr 1e-3 \
  --output models/best_model.pth

echo "[3/3] Evaluate on test split..."
"${PYTHON_BIN}" scripts/evaluate.py \
  --test-dir data/real_splits/test \
  --weights models/best_model.pth \
  --class-map models/class_to_idx.json \
  --model mobilenet_v3_small

echo "Real dataset pipeline finished."
