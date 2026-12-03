#!/bin/bash
# m3-smoke venv install (run from trainer/)
set -euxo pipefail
export UV_CACHE_DIR="$PWD/.cache/uv"
export XDG_CACHE_HOME="$PWD/.cache"
uv venv --python python3 .venv
uv pip install --python .venv/bin/python --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1201]==2.15.0+rocm10.2.0" "triton==3.9.0+git0a6e13e6.rocm10.2.0"
uv pip install --python .venv/bin/python -e '.[test]'
uv pip freeze --python .venv/bin/python
uv pip install --python .venv/bin/python -r ../loop_data/requirements.txt
