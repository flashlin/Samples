#!/usr/bin/env python3
"""
Download and verify Stage 2 Wan 2.1 VACE + SeedVR2 weights into `ComfyUI/models/`.

All weights are 100% ungated open models compatible with Apple Silicon (MPS):
  - Shared:
      * text_encoders/umt5_xxl_fp16.safetensors
      * vae/wan_2.1_vae.safetensors
  - Fast tier (`fast` = 1.3B FP16 + CausVid speed LoRA):
      * diffusion_models/wan2.1_vace_1.3B_fp16.safetensors
      * loras/Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors
  - Quality tier (`quality` = 14B GGUF Q4_K_M + Lightx2v 4-step distilled LoRA):
      * diffusion_models/Wan2.1_14B_VACE-Q4_K_M.gguf
      * loras/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors
  - Upscale (`seedvr2` = existing SeedVR2 3B FP16 already used by gen.sh):
      * SEEDVR2/seedvr2_ema_3b_fp16.safetensors
      * SEEDVR2/ema_vae_fp16.safetensors
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
COMFY_MODELS_DIR = ROOT_DIR / "ComfyUI" / "models"


@dataclass(frozen=True)
class Stage2ModelFile:
    key: str
    title: str
    repo_id: str
    hf_filename: str
    local_relpath: str  # Relative to ComfyUI/models/
    approx_size: str

    @property
    def local_path(self) -> Path:
        return COMFY_MODELS_DIR / self.local_relpath

    @property
    def comfy_filename(self) -> str:
        return Path(self.local_relpath).name


STAGE2_MODELS: Dict[str, Stage2ModelFile] = {
    "umt5_xxl_fp16": Stage2ModelFile(
        key="umt5_xxl_fp16",
        title="Wan 2.1 Text Encoder (UMT5-XXL FP16 for Mac MPS)",
        repo_id="Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        hf_filename="split_files/text_encoders/umt5_xxl_fp16.safetensors",
        local_relpath="text_encoders/umt5_xxl_fp16.safetensors",
        approx_size="~11.4 GB",
    ),
    "wan21_vae": Stage2ModelFile(
        key="wan21_vae",
        title="Wan 2.1 Video VAE",
        repo_id="Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        hf_filename="split_files/vae/wan_2.1_vae.safetensors",
        local_relpath="vae/wan_2.1_vae.safetensors",
        approx_size="~508 MB",
    ),
    "vace_1_3b_fp16": Stage2ModelFile(
        key="vace_1_3b_fp16",
        title="Wan 2.1 VACE 1.3B FP16 (Fast Tier)",
        repo_id="Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        hf_filename="split_files/diffusion_models/wan2.1_vace_1.3B_fp16.safetensors",
        local_relpath="diffusion_models/wan2.1_vace_1.3B_fp16.safetensors",
        approx_size="~2.8 GB",
    ),
    "causvid_1_3b_lora": Stage2ModelFile(
        key="causvid_1_3b_lora",
        title="Wan 2.1 CausVid 1.3B Speed LoRA (6-8 steps)",
        repo_id="Kijai/WanVideo_comfy",
        hf_filename="Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors",
        local_relpath="loras/Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors",
        approx_size="~320 MB",
    ),
    "vace_14b_q4km": Stage2ModelFile(
        key="vace_14b_q4km",
        title="Wan 2.1 VACE 14B GGUF Q4_K_M (Quality Tier)",
        repo_id="QuantStack/Wan2.1_14B_VACE-GGUF",
        hf_filename="Wan2.1_14B_VACE-Q4_K_M.gguf",
        local_relpath="diffusion_models/Wan2.1_14B_VACE-Q4_K_M.gguf",
        approx_size="~10.6 GB",
    ),
    "lightx2v_14b_lora": Stage2ModelFile(
        key="lightx2v_14b_lora",
        title="Wan 2.1 Lightx2v 14B 4-Step Distilled LoRA",
        repo_id="Kijai/WanVideo_comfy",
        hf_filename="Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors",
        local_relpath="loras/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors",
        approx_size="~738 MB",
    ),
    "seedvr2_dit": Stage2ModelFile(
        key="seedvr2_dit",
        title="SeedVR2 3B DiT Video Upscaler (FP16)",
        repo_id="numz/SeedVR2_comfyUI",
        hf_filename="seedvr2_ema_3b_fp16.safetensors",
        local_relpath="SEEDVR2/seedvr2_ema_3b_fp16.safetensors",
        approx_size="~6.8 GB",
    ),
    "seedvr2_vae": Stage2ModelFile(
        key="seedvr2_vae",
        title="SeedVR2 Video VAE (FP16)",
        repo_id="numz/SeedVR2_comfyUI",
        hf_filename="ema_vae_fp16.safetensors",
        local_relpath="SEEDVR2/ema_vae_fp16.safetensors",
        approx_size="~501 MB",
    ),
}

TIER_MODEL_KEYS: Dict[str, Tuple[str, ...]] = {
    "fast": ("umt5_xxl_fp16", "wan21_vae", "vace_1_3b_fp16", "causvid_1_3b_lora"),
    "quality": ("umt5_xxl_fp16", "wan21_vae", "vace_14b_q4km", "lightx2v_14b_lora"),
}


def required_keys_for_tier(
    tier: str = "fast",
    use_speed_lora: bool = True,
    upscale_with_seedvr2: bool = False,
) -> List[str]:
    if tier not in TIER_MODEL_KEYS:
        raise ValueError(f"Unknown Stage 2 tier '{tier}'; expected 'fast' or 'quality'")
    keys = list(TIER_MODEL_KEYS[tier])
    if not use_speed_lora:
        keys = [k for k in keys if not k.endswith("_lora")]
    if upscale_with_seedvr2:
        keys.extend(["seedvr2_dit", "seedvr2_vae"])
    return keys


def is_model_ready(spec: Stage2ModelFile) -> bool:
    p = spec.local_path
    return p.is_file() and p.stat().st_size > 1_000_000


def check_stage2_models(
    tier: str = "fast",
    use_speed_lora: bool = True,
    upscale_with_seedvr2: bool = False,
) -> Tuple[List[Stage2ModelFile], List[Stage2ModelFile]]:
    ready: List[Stage2ModelFile] = []
    missing: List[Stage2ModelFile] = []
    for k in required_keys_for_tier(tier, use_speed_lora=use_speed_lora, upscale_with_seedvr2=upscale_with_seedvr2):
        spec = STAGE2_MODELS[k]
        if is_model_ready(spec):
            ready.append(spec)
        else:
            missing.append(spec)
    return ready, missing


def download_stage2_model(spec: Stage2ModelFile, token: Optional[str] = None) -> Path:
    if is_model_ready(spec):
        return spec.local_path

    from huggingface_hub import hf_hub_download

    target = spec.local_path
    target.parent.mkdir(parents=True, exist_ok=True)
    hf_token = token or os.environ.get("HF_TOKEN") or None

    print(f"📥 [Stage 2] 下載 {spec.title} ({spec.approx_size})")
    print(f"   來源: {spec.repo_id} :: {spec.hf_filename}")
    print(f"   目標: {target}")

    downloaded = Path(
        hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.hf_filename,
            token=hf_token,
        )
    )
    # Materialize into ComfyUI/models/... so ComfyUI folder_paths discovers it reliably
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.link(downloaded.resolve(), target)
    except OSError:
        shutil.copy2(downloaded.resolve(), target)
    print(f"✅ [Stage 2] 就緒: {target.name}")
    return target


def ensure_stage2_models(
    tier: str = "fast",
    use_speed_lora: bool = True,
    upscale_with_seedvr2: bool = False,
    token: Optional[str] = None,
) -> List[Path]:
    paths: List[Path] = []
    for k in required_keys_for_tier(tier, use_speed_lora=use_speed_lora, upscale_with_seedvr2=upscale_with_seedvr2):
        spec = STAGE2_MODELS[k]
        paths.append(download_stage2_model(spec, token=token))
    return paths


def print_status(tier: str = "fast", upscale: bool = False) -> None:
    print("\n=== Stage 2 Wan 2.1 VACE 模型狀態 ===")
    keys = required_keys_for_tier(tier, use_speed_lora=True, upscale_with_seedvr2=upscale)
    for k in keys:
        spec = STAGE2_MODELS[k]
        ok = is_model_ready(spec)
        mark = "✅ READY" if ok else "⬜ MISSING"
        print(f"  {mark:10s} | {spec.key:18s} | {spec.approx_size:10s} | {spec.local_path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check or download Stage 2 Wan 2.1 VACE weights.")
    parser.add_argument("--tier", choices=["fast", "quality", "all"], default="fast")
    parser.add_argument("--upscale", action="store_true", help="Include SeedVR2 3B upscaler models")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)

    tiers = ["fast", "quality"] if args.tier == "all" else [args.tier]
    if args.check_only:
        for t in tiers:
            print_status(t, upscale=args.upscale)
        return 0

    for t in tiers:
        ensure_stage2_models(tier=t, use_speed_lora=True, upscale_with_seedvr2=args.upscale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
