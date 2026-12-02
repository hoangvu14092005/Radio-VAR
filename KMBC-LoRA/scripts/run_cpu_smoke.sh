#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" -m kmbc.cli smoke-cpu --config configs/smoke_cpu.yaml "$@"
