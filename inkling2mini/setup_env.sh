#!/usr/bin/env bash
# Create the two Python environments this pipeline needs. They cannot be merged:
# Unsloth and vLLM pin different torch and transformers versions.
#
#   train  Unsloth + transformers 5.24.0   -> 00, 01, 03, 05, 06
#   vllm   vLLM built from main            -> 02, 04, 07  (08 and 09 run in either)
#
# Usage: ./setup_env.sh            (environments go to $VENV_ROOT, default /workspace/venvs)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV_ROOT="${VENV_ROOT:-/workspace/venvs}"
# The vLLM commit that requirements-vllm.txt pins. vLLM 0.34.0, the latest release when
# this was written, only knows Inkling v1; Inkling 2 support landed on main on 2026-11-21.
VLLM_COMMIT="d98eaeac8a03e3e65c104a96ac6f4c74bfddc8bc"

command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/"; exit 1; }
mkdir -p "$VENV_ROOT"

# --- train ---------------------------------------------------------------------------
# Unsloth 2026.11.13 supports Inkling 2 but still declares transformers<=5.17, while
# Inkling 2 needs transformers>=5.24. The override file lifts that one constraint.
uv venv "$VENV_ROOT/train" --python 3.12
VIRTUAL_ENV="$VENV_ROOT/train" uv pip install \
  --override "$HERE/overrides-train.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu132 \
  --index-strategy unsafe-best-match \
  -r "$HERE/requirements-train.txt"

# --- vllm ----------------------------------------------------------------------------
uv venv "$VENV_ROOT/vllm" --python 3.12
VIRTUAL_ENV="$VENV_ROOT/vllm" uv pip install --pre \
  --extra-index-url "https://wheels.vllm.ai/$VLLM_COMMIT" \
  --index-strategy unsafe-best-match \
  -r "$HERE/requirements-vllm.txt"

echo
echo "Done. Check the training environment with:"
echo "  $VENV_ROOT/train/bin/python 00_check_env.py"
