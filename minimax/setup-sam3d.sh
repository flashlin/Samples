#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# setup-sam3d.sh - Photo-to-3D (TRELLIS.2-4B MLX + GroundingDINO/SAM2 + 備用引擎)
# 獨立環境初始化腳本 (Mac Apple Silicon / MLX + MPS，完全獨立於 .venv / ComfyUI)
#
# 負責安裝：
# 1. Python 3.11 獨立虛擬環境 (.venv-sam3d) 與 requirements-sam3d.txt (含 MLX)
# 2. third_party/trellis2-apple (+ eigen submodule 與 o-voxel C++ 擴充套件)
# 3. third_party/sam-3d-body (+ Apple Silicon MPS/CPU 補丁，供選用人體骨架模式)
# 4. 下載免審核預設權重至 models/ (支援斷點續傳；可設 SKIP_MODELS=1 略過):
#    - microsoft/TRELLIS.2-4B                      -> models/TRELLIS.2-4B/
#    - microsoft/TRELLIS-image-large (ss_dec)      -> models/TRELLIS-image-large/
#    - camenduru/dinov3-vitl16-pretrain-lvd1689m   -> models/dinov3-vitl16/
#    - IDEA-Research/grounding-dino-base           -> models/grounding-dino-base/
#    - facebook/sam2.1-hiera-large                 -> models/sam2.1-hiera-large/
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

source "$ROOT_DIR/lib/load_hf_token.sh"

echo "========================================================"
echo "🧊 開始安裝 Photo-to-3D (TRELLIS.2-4B MLX) 獨立環境"
echo "📁 專案目錄: $ROOT_DIR"
echo "========================================================"

# 1. 確保 uv 已安裝
if ! command -v uv &> /dev/null; then
    echo "📦 未偵測到 uv，正在透過 Homebrew 或官方腳本安裝 uv..."
    if command -v brew &> /dev/null; then
        brew install uv
    else
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi

# 2. 建立獨立 Python 3.11 虛擬環境 (.venv-sam3d)
if [ ! -d "$ROOT_DIR/.venv-sam3d" ]; then
    echo "🐍 建立 Python 3.11 虛擬環境 (.venv-sam3d)..."
    uv venv "$ROOT_DIR/.venv-sam3d" --python 3.11
fi

VENV_PYTHON="$ROOT_DIR/.venv-sam3d/bin/python"
UV_CACHE="$ROOT_DIR/.uv-cache-sam3d"

# 3. 安裝依賴套件
echo "📦 安裝 MLX / PyTorch / Transformers / 3D 套件至 .venv-sam3d..."
export UV_HTTP_TIMEOUT=120
export UV_CONCURRENT_DOWNLOADS=4
uv pip install --python "$VENV_PYTHON" --cache-dir "$UV_CACHE" \
    -r "$ROOT_DIR/requirements-sam3d.txt"

# 4. Clone / 更新後端程式碼至 third_party/
mkdir -p "$ROOT_DIR/third_party" "$ROOT_DIR/models" "$ROOT_DIR/outputs" "$ROOT_DIR/images"

if [ ! -d "$ROOT_DIR/third_party/trellis2-apple" ]; then
    echo "📥 下載 Apple Silicon TRELLIS.2 MLX 後端 (pedronaugusto/trellis2-apple)..."
    git clone --depth 1 https://github.com/pedronaugusto/trellis2-apple.git \
        "$ROOT_DIR/third_party/trellis2-apple"
fi
git -C "$ROOT_DIR/third_party/trellis2-apple" submodule update --init --depth 1

# 確保 PyTorch 2.15+ 使用 C++20 編譯 o-voxel
"$VENV_PYTHON" -c "
from pathlib import Path
p = Path('$ROOT_DIR/third_party/trellis2-apple/o-voxel/setup.py')
txt = p.read_text(encoding='utf-8')
if '-std=c++17' in txt:
    p.write_text(txt.replace('-std=c++17', '-std=c++20'), encoding='utf-8')
"
echo "🔧 編譯並安裝 o-voxel C++ 擴充套件..."
uv pip install --python "$VENV_PYTHON" --cache-dir "$UV_CACHE" --no-build-isolation \
    "$ROOT_DIR/third_party/trellis2-apple/o-voxel"
rm -rf "$UV_CACHE"

if [ ! -d "$ROOT_DIR/third_party/sam-3d-body" ]; then
    echo "📥 下載 Meta SAM 3D Body (選用人體骨架模式)..."
    git clone --depth 1 https://github.com/facebookresearch/sam-3d-body.git \
        "$ROOT_DIR/third_party/sam-3d-body"
fi
"$VENV_PYTHON" "$ROOT_DIR/src/sam3d_mac_patch.py" --repo-dir "$ROOT_DIR/third_party/sam-3d-body"

# 5. 檢查與下載預設免審核權重 (TRELLIS.2-4B + DINOv3 + GroundingDINO + SAM 2.1)
if [ "${SKIP_MODELS:-0}" = "1" ]; then
    echo "⏭️ 已設定 SKIP_MODELS=1，略過模型權重下載（執行 ./gen-p2m.sh 時會自動補齊）。"
else
    echo "📥 正在下載 TRELLIS.2-4B + GroundingDINO + SAM 2.1 權重 (全免審核)..."
    "$VENV_PYTHON" "$ROOT_DIR/src/p2m_assets.py" --models default
fi

echo "========================================================"
echo "🎉 setup-sam3d.sh 執行完畢！"
echo "👉 執行 ./gen-p2m.sh 即可將 images/ 照片轉成 PBR 3D 模型供 Blender 載入！"
echo "========================================================"
