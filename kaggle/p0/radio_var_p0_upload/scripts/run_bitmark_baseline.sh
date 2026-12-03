#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" -m kmbc.cli baseline-bitmark --config configs/bitmark_baseline.yaml "$@"
