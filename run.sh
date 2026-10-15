#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${VWM_PYTHON:-$ROOT/.venv/bin/python}"
exec "$PYTHON" "$ROOT/pipeline.py" "$@"
