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

echo "[1/4] Generate demo data..."
"${PYTHON_BIN}" scripts/generate_demo_data.py --output data/raw --per-class 120 --size 256 --seed 42

echo "[2/4] Prepare splits..."
"${PYTHON_BIN}" scripts/prepare_data.py --input data/raw --output data/splits --img-size 224 --seed 42 --val-ratio 0.2 --test-ratio 0.1

echo "[3/4] Train model..."
"${PYTHON_BIN}" scripts/train.py \
  --train-dir data/splits/train \
  --val-dir data/splits/val \
  --model mobilenet_v3_small \
  --epochs 5 \
  --batch-size 16 \
  --lr 1e-3 \
  --output models/best_model.pth

echo "[4/4] Evaluate model..."
"${PYTHON_BIN}" scripts/evaluate.py \
  --test-dir data/splits/test \
  --weights models/best_model.pth \
  --class-map models/class_to_idx.json \
  --model mobilenet_v3_small

echo "Demo pipeline finished."
