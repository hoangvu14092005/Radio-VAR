#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" -m kmbc.cli evaluate-m2 --config configs/radioactivity.yaml "$@"
