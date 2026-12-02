#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" -m kmbc.cli train-m1 --config configs/lora_no_cycle.yaml "$@"
