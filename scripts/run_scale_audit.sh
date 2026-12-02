#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" -m kmbc.cli audit-features --config configs/feature_audit.yaml "$@"
