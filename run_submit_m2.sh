#!/usr/bin/env bash
set -euo pipefail

# Auto-bootstrap Python environment on first run (instant no-op if already installed)
python3 - <<'PY' || {
import importlib.util, sys
need = ("radio_var", "torch", "torchvision", "diffusers", "transformers", "peft", "accelerate", "safetensors", "huggingface_hub", "lpips", "timm", "einops", "sentencepiece", "attrdict", "scipy", "gdown")
missing = [m for m in need if importlib.util.find_spec(m) is None]
sys.exit(1 if missing else 0)
PY
  echo "[BOOTSTRAP] Installing missing Python dependencies..."
  python3 -m pip install -q -e .
  python3 -m pip install -q "timm==0.9.6" einops "transformers>=4.45,<5" sentencepiece scipy scikit-learn diffusers peft accelerate safetensors lpips attrdict omegaconf easydict typed-argument-parser gdown
}

TARGET="${1:-all}"
exec python3 -m radio_var.m2.server_job "${TARGET}"
