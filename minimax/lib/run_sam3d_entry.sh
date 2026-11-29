#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -d "$ROOT_DIR/.venv-sam3d" ] \
   || [ ! -d "$ROOT_DIR/third_party/trellis2-apple" ]; then
    SKIP_MODELS=1 bash "$ROOT_DIR/setup-sam3d.sh"
fi

source "$ROOT_DIR/lib/load_hf_token.sh"
export PATH="$ROOT_DIR/bin:$ROOT_DIR/.venv-sam3d/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT_DIR/.mpl-cache}"
mkdir -p "$MPLCONFIGDIR"

ENTRY_SCRIPT="$1"
shift
exec "$ROOT_DIR/.venv-sam3d/bin/python" "$ROOT_DIR/src/$ENTRY_SCRIPT" "$@"
