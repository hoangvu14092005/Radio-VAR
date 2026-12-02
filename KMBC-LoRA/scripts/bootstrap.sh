#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${PYTHON:-python}" -m pip install -e '.[test]'
exec "${PYTHON:-python}" scripts/bootstrap.py
