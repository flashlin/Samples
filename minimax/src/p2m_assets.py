#!/usr/bin/env python3
"""
Download and verify 3D generation & prompt-segmentation weights into `models/`.

Default (all ungated, MIT / Apache / open weights):
  - `trellis2`  : Microsoft TRELLIS.2-4B + ss_dec (from TRELLIS-image-large) + DINOv3-ViT-L/16
  - `gdino-sam2`: IDEA-Research/grounding-dino-base + facebook/sam2.1-hiera-large

Optional / Backup models (downloaded only on demand):
  - `hunyuan3d` : Tencent Hunyuan3D-2.1 (ungated backup PBR 3D engine)
  - `body`      : Meta SAM 3D Body (gated — human pose + MHR skeleton)
  - `sam3`      : Meta SAM 3 (gated — optional prompt segmentation)
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
THIRD_PARTY_DIR = ROOT_DIR / "third_party"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    repo_id: str
    local_dir: Path
    required_files: Tuple[str, ...]
    probe_file: str
    allow_patterns: Optional[Tuple[str, ...]] = None
    gated_possible: bool = False

    @property
    def hf_url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}"


MODEL_SPECS: Dict[str, ModelSpec] = {
    "trellis2_main": ModelSpec(
        key="trellis2_main",
        title="Microsoft TRELLIS.2-4B (O-Voxel PBR 3D Generator)",
        repo_id="microsoft/TRELLIS.2-4B",
        local_dir=MODELS_DIR / "TRELLIS.2-4B",
        required_files=(
            "pipeline.json",
            "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors",
            "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
            "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
            "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
            "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
            "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
            "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
        ),
        probe_file="pipeline.json",
        allow_patterns=("pipeline.json", "texturing_pipeline.json", "ckpts/*"),
    ),
    "trellis2_ss_dec": ModelSpec(
        key="trellis2_ss_dec",
        title="Microsoft TRELLIS Sparse Structure Decoder",
        repo_id="microsoft/TRELLIS-image-large",
        local_dir=MODELS_DIR / "TRELLIS-image-large",
        required_files=(
            "ckpts/ss_dec_conv3d_16l8_fp16.json",
            "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
        ),
        probe_file="ckpts/ss_dec_conv3d_16l8_fp16.json",
        allow_patterns=("ckpts/ss_dec_conv3d_16l8_fp16.*",),
    ),
    "dinov3": ModelSpec(
        key="dinov3",
        title="DINOv3 ViT-L/16 Image Feature Extractor (ungated mirror)",
        repo_id="camenduru/dinov3-vitl16-pretrain-lvd1689m",
        local_dir=MODELS_DIR / "dinov3-vitl16",
        required_files=(
            "config.json",
            "model.safetensors",
        ),
        probe_file="config.json",
        allow_patterns=("config.json", "model.safetensors", "preprocessor_config.json"),
    ),
    "grounding_dino": ModelSpec(
        key="grounding_dino",
        title="GroundingDINO Base (Text Prompt -> Bounding Box)",
        repo_id="IDEA-Research/grounding-dino-base",
        local_dir=MODELS_DIR / "grounding-dino-base",
        required_files=(
            "config.json",
            "model.safetensors",
        ),
        probe_file="config.json",
    ),
    "sam2": ModelSpec(
        key="sam2",
        title="Meta SAM 2.1 Hiera Large (Bounding Box -> Pixel Mask)",
        repo_id="facebook/sam2.1-hiera-large",
        local_dir=MODELS_DIR / "sam2.1-hiera-large",
        required_files=(
            "config.json",
            "model.safetensors",
        ),
        probe_file="config.json",
    ),
    "depth_anything": ModelSpec(
        key="depth_anything",
        title="Depth Anything V2 Small (Scene Photo -> 3D Blocking Geometry)",
        repo_id="depth-anything/Depth-Anything-V2-Small-hf",
        local_dir=MODELS_DIR / "depth-anything-v2-small",
        required_files=(
            "config.json",
            "model.safetensors",
        ),
        probe_file="config.json",
    ),
    "hunyuan3d": ModelSpec(
        key="hunyuan3d",
        title="Tencent Hunyuan3D-2.1 (Backup PBR 3D Generator)",
        repo_id="tencent/Hunyuan3D-2.1",
        local_dir=MODELS_DIR / "Hunyuan3D-2.1",
        required_files=(
            "hunyuan3d-dit-v2-1/model.fp16.ckpt",
            "hunyuan3d-vae-v2-1/model.fp16.ckpt",
        ),
        probe_file="README.md",
    ),
    "body": ModelSpec(
        key="body",
        title="Meta SAM 3D Body (Human Pose + Rigged MHR Skeleton)",
        repo_id="facebook/sam-3d-body-dinov3",
        local_dir=MODELS_DIR / "sam-3d-body-dinov3",
        required_files=(
            "model.ckpt",
            "model_config.yaml",
            "assets/mhr_model.pt",
        ),
        probe_file="model_config.yaml",
        gated_possible=True,
    ),
    "sam3": ModelSpec(
        key="sam3",
        title="Meta SAM 3 (Optional Gated Text-Prompt Segmentation)",
        repo_id="facebook/sam3",
        local_dir=MODELS_DIR / "sam3",
        required_files=("config.json", "model.safetensors"),
        probe_file="config.json",
        gated_possible=True,
    ),
}

MODEL_GROUPS: Dict[str, Tuple[str, ...]] = {
    "default": ("trellis2_main", "trellis2_ss_dec", "dinov3", "grounding_dino", "sam2", "depth_anything"),
    "trellis2": ("trellis2_main", "trellis2_ss_dec", "dinov3"),
    "gdino-sam2": ("grounding_dino", "sam2"),
    "stage1": ("depth_anything",),
    "hunyuan3d": ("hunyuan3d",),
    "body": ("body",),
    "sam3": ("sam3",),
    "all": (
        "trellis2_main",
        "trellis2_ss_dec",
        "dinov3",
        "grounding_dino",
        "sam2",
        "depth_anything",
        "hunyuan3d",
        "body",
        "sam3",
    ),
}


def is_model_ready(spec: ModelSpec) -> bool:
    for rel in spec.required_files:
        p = spec.local_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            return False
    return True


def missing_files(spec: ModelSpec) -> List[str]:
    missing: List[str] = []
    for rel in spec.required_files:
        p = spec.local_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            missing.append(rel)
    return missing


def check_hf_access(spec: ModelSpec, token: Optional[str] = None) -> Tuple[bool, int, str]:
    """Probe download permission on Hugging Face without downloading weights."""
    import requests
    from huggingface_hub import hf_hub_url

    tok = token if token is not None else os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    url = hf_hub_url(spec.repo_id, spec.probe_file)
    try:
        resp = requests.head(url, headers=headers, allow_redirects=True, timeout=15)
        if resp.status_code == 200:
            return True, 200, "OK"
        return False, resp.status_code, resp.reason or f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, 0, str(exc)


def format_gated_access_help(blocked_specs: Sequence[ModelSpec]) -> str:
    lines = [
        "",
        "=" * 72,
        "🔒 Hugging Face 授權尚未開通（Gated Repo HTTP 401/403）",
        "=" * 72,
        "以下模型需要先用你的 Hugging Face 帳號前往網頁同意條款並通過審核：",
        "",
    ]
    for spec in blocked_specs:
        lines.append(f"  • {spec.title}")
        lines.append(f"    {spec.hf_url}")
    lines.extend(
        [
            "",
            "開通後：",
            "  1. 確認 HF_TOKEN（位於 .env 或環境變數）屬於同一個已獲核准的 HF 帳號，且具備 Read 權限",
            "  2. 重新執行 `./setup-sam3d.sh` 或 `./gen-p2m.sh` 即可自動續傳下載權重。",
            "=" * 72,
            "",
        ]
    )
    return "\n".join(lines)


def download_model(spec: ModelSpec, token: Optional[str] = None, max_workers: int = 4) -> bool:
    """Download a single model into spec.local_dir (resumable)."""
    if is_model_ready(spec):
        print(f"✅ [{spec.key}] 已就緒：{spec.local_dir}")
        return True

    tok = token if token is not None else os.environ.get("HF_TOKEN")
    ok, status, reason = check_hf_access(spec, token=tok)
    if not ok:
        if status in (401, 403):
            print(format_gated_access_help([spec]), file=sys.stderr)
        else:
            print(f"❌ [{spec.key}] 無法存取 {spec.repo_id} ({status}: {reason})", file=sys.stderr)
        return False

    from huggingface_hub import snapshot_download

    spec.local_dir.mkdir(parents=True, exist_ok=True)
    print(f"📥 [{spec.key}] 正在下載 {spec.repo_id} -> {spec.local_dir} ...")
    kwargs = {
        "repo_id": spec.repo_id,
        "local_dir": str(spec.local_dir),
        "token": tok,
        "max_workers": max_workers,
    }
    if spec.allow_patterns:
        kwargs["allow_patterns"] = list(spec.allow_patterns)

    snapshot_download(**kwargs)

    if not is_model_ready(spec):
        print(
            f"❌ [{spec.key}] 下載完成但缺少必要檔案：{', '.join(missing_files(spec))}",
            file=sys.stderr,
        )
        return False

    print(f"✅ [{spec.key}] 下載完成：{spec.local_dir}")
    return True


def resolve_specs(keys: Iterable[str]) -> List[ModelSpec]:
    resolved: List[ModelSpec] = []
    seen = set()
    for key in keys:
        if key in MODEL_GROUPS:
            for member in MODEL_GROUPS[key]:
                if member not in seen:
                    seen.add(member)
                    resolved.append(MODEL_SPECS[member])
        elif key in MODEL_SPECS:
            if key not in seen:
                seen.add(key)
                resolved.append(MODEL_SPECS[key])
        else:
            raise ValueError(f"Unknown model key: {key}")
    return resolved


def ensure_p2m_assets(
    keys: Sequence[str] = ("default",),
    *,
    check_only: bool = False,
    token: Optional[str] = None,
    max_workers: int = 4,
) -> bool:
    specs = resolve_specs(keys)
    tok = token if token is not None else os.environ.get("HF_TOKEN")

    if check_only:
        all_ok = True
        blocked: List[ModelSpec] = []
        for spec in specs:
            if is_model_ready(spec):
                print(f"✅ [{spec.key}] 本地權重已就緒 ({spec.local_dir})")
                continue
            ok, status, reason = check_hf_access(spec, token=tok)
            if ok:
                print(f"🟡 [{spec.key}] HF 可存取（尚未下載）-> {spec.repo_id}")
            elif status in (401, 403):
                print(f"🔒 [{spec.key}] HF 授權未通過 (HTTP {status}) -> {spec.hf_url}")
                blocked.append(spec)
            else:
                print(f"❌ [{spec.key}] 連線檢查失敗 ({status}: {reason})")
            all_ok = False
        if blocked:
            print(format_gated_access_help(blocked), file=sys.stderr)
        return all_ok

    pending = [s for s in specs if not is_model_ready(s)]
    blocked: List[ModelSpec] = []
    for spec in pending:
        ok, status, _ = check_hf_access(spec, token=tok)
        if not ok and status in (401, 403):
            blocked.append(spec)
    if blocked:
        print(format_gated_access_help(blocked), file=sys.stderr)
        return False

    all_ok = True
    for spec in specs:
        if not download_model(spec, token=tok, max_workers=max_workers):
            all_ok = False
    return all_ok


def main() -> int:
    choices = sorted(set(MODEL_GROUPS.keys()) | set(MODEL_SPECS.keys()))
    parser = argparse.ArgumentParser(description="Download or verify Photo-to-3D model weights.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["default"],
        choices=choices,
        help="Model groups/keys to check or download (default: trellis2 + gdino-sam2)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check local readiness and HF access without downloading",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Max concurrent download workers for Hugging Face snapshot_download",
    )
    args = parser.parse_args()
    ok = ensure_p2m_assets(
        args.models,
        check_only=args.check_only,
        max_workers=args.max_workers,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
