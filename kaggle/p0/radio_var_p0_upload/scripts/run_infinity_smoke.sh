#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" -m kmbc.cli smoke-gpu --config configs/infinity_2b.yaml "$@"
