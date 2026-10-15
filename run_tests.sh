#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${VWM_PYTHON:-$ROOT/.venv/bin/python}"
cd "$ROOT/.."
exec "$PYTHON" -m unittest discover -s "$ROOT/tests" -v
