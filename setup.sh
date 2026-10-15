#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_PYTHON="${VWM_BASE_PYTHON:-/home/makomiki/uv-envs/pytorch/bin/python}"
"$BASE_PYTHON" -m venv --system-site-packages "$ROOT/.venv"
# A nested venv does not inherit its parent venv's packages automatically.
# Reference the existing environment without reinstalling or upgrading its torch/CUDA.
BASE_SITE="$("$BASE_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
TARGET_SITE="$("$ROOT/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
printf '%s\n' "$BASE_SITE" > "$TARGET_SITE/vwm_base_environment.pth"
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements.txt"
"$ROOT/.venv/bin/python" -c 'import torch, av, cv2, yaml, scenedetect, reedsolo; print("Runtime ready:", torch.__version__, av.__version__, scenedetect.__version__)'
