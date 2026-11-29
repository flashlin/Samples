#!/usr/bin/env python3
"""
Download and verify Stage 2 MiniMax pi-H3 + Fun ControlNet Union 2.0 (+ optional SeedVR2 3B)
weights under `ComfyUI/models/`.

All weights are 100% ungated open models compatible with Apple Silicon (MPS):
  - Base pi-H3 (shared with gen-pi-h3.sh):
      * diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
      * loras/pi_h3_4step_dwd_adapter_int8_convrot.safetensors (or 2-step)
      * text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
      * vae/minimax_h3_video_vae_int8_convrot.safetensors
      * vae/minimax_h3_audio_vae_fp32.safetensors
  - Fun ControlNet Union 2.0 (pruned int8_convrot, exact adaln_basis=8 match for pi-H3):
      * model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors (~4.53 GB)
  - Optional SeedVR2 3B Upscaler (shared with gen.sh):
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
COMFY_DIR = ROOT_DIR / "ComfyUI"
COMFY_MODELS_DIR = COMFY_DIR / "models"

from pi_h3_assets import (
    PI_H3_AUDIO_VAE_NAME,
    PI_H3_CLIP_NAME,
    PI_H3_STEPS,
    PI_H3_UNET_NAME,
    PI_H3_VIDEO_VAE_NAME,
    adapter_name,
    ensure_pi_h3_assets,
)

FUN_CONTROLNET_REPO = "Comfy-Org/MiniMax-H3"
FUN_CONTROLNET_HF_FILENAME = "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"
FUN_CONTROLNET_NAME = "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"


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
    "pih3_unet": Stage2ModelFile(
        key="pih3_unet",
        title="MiniMax H3 FL2VA Pruned (INT8 ConvRot)",
        repo_id="Comfy-Org/MiniMax-H3",
        hf_filename=f"diffusion_models/{PI_H3_UNET_NAME}",
        local_relpath=f"diffusion_models/{PI_H3_UNET_NAME}",
        approx_size="~21.0 GB",
    ),
    "pih3_clip": Stage2ModelFile(
        key="pih3_clip",
        title="MiniMax H3 Text Encoder (Qwen3-VL 32B NVFP4)",
        repo_id="Comfy-Org/MiniMax-H3",
        hf_filename=f"text_encoders/{PI_H3_CLIP_NAME}",
        local_relpath=f"text_encoders/{PI_H3_CLIP_NAME}",
        approx_size="~15.7 GB",
    ),
    "pih3_video_vae": Stage2ModelFile(
        key="pih3_video_vae",
        title="MiniMax H3 Video VAE (INT8 ConvRot)",
        repo_id="Comfy-Org/MiniMax-H3",
        hf_filename=f"vae/{PI_H3_VIDEO_VAE_NAME}",
        local_relpath=f"vae/{PI_H3_VIDEO_VAE_NAME}",
        approx_size="~2.8 GB",
    ),
    "pih3_audio_vae": Stage2ModelFile(
        key="pih3_audio_vae",
        title="MiniMax H3 Audio VAE (FP32)",
        repo_id="Comfy-Org/MiniMax-H3",
        hf_filename=f"vae/{PI_H3_AUDIO_VAE_NAME}",
        local_relpath=f"vae/{PI_H3_AUDIO_VAE_NAME}",
        approx_size="~605 MB",
    ),
    "pih3_adapter_4step": Stage2ModelFile(
        key="pih3_adapter_4step",
        title="pi-H3 4-Step DWD Adapter (INT8 ConvRot)",
        repo_id="Lakonik/pi-H3",
        hf_filename=adapter_name(4),
        local_relpath=f"loras/{adapter_name(4)}",
        approx_size="~2.2 GB",
    ),
    "pih3_adapter_2step": Stage2ModelFile(
        key="pih3_adapter_2step",
        title="pi-H3 2-Step DWD Adapter (INT8 ConvRot)",
        repo_id="Lakonik/pi-H3",
        hf_filename=adapter_name(2),
        local_relpath=f"loras/{adapter_name(2)}",
        approx_size="~2.2 GB",
    ),
    "h3_fun_controlnet": Stage2ModelFile(
        key="h3_fun_controlnet",
        title="MiniMax H3 Fun ControlNet Union 2.0 (Pruned INT8 ConvRot)",
        repo_id=FUN_CONTROLNET_REPO,
        hf_filename=FUN_CONTROLNET_HF_FILENAME,
        local_relpath=f"model_patches/{FUN_CONTROLNET_NAME}",
        approx_size="~4.53 GB",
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


def required_keys_for_stage2(
    steps: int = 4,
    upscale_with_seedvr2: bool = False,
) -> List[str]:
    if steps not in PI_H3_STEPS:
        raise ValueError(f"pi-H3 supports steps in {PI_H3_STEPS}, got {steps}")
    keys = [
        "pih3_unet",
        "pih3_clip",
        "pih3_video_vae",
        "pih3_audio_vae",
        f"pih3_adapter_{steps}step",
        "h3_fun_controlnet",
    ]
    if upscale_with_seedvr2:
        keys.extend(["seedvr2_dit", "seedvr2_vae"])
    return keys


def is_model_ready(spec: Stage2ModelFile) -> bool:
    p = spec.local_path
    return p.is_file() and p.stat().st_size > 1_000_000


def check_stage2_models(
    steps: int = 4,
    upscale_with_seedvr2: bool = False,
) -> Tuple[List[Stage2ModelFile], List[Stage2ModelFile]]:
    ready: List[Stage2ModelFile] = []
    missing: List[Stage2ModelFile] = []
    for k in required_keys_for_stage2(steps=steps, upscale_with_seedvr2=upscale_with_seedvr2):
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
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.link(downloaded.resolve(), target)
    except OSError:
        shutil.copy2(downloaded.resolve(), target)
    print(f"✅ [Stage 2] 就緒: {target.name}")
    return target


def ensure_stage2_models(
    steps: int = 4,
    upscale_with_seedvr2: bool = False,
    token: Optional[str] = None,
) -> List[Path]:
    # Ensure pi-H3 base weights via existing helper first
    ensure_pi_h3_assets(COMFY_DIR, [steps])
    paths: List[Path] = []
    for k in required_keys_for_stage2(steps=steps, upscale_with_seedvr2=upscale_with_seedvr2):
        spec = STAGE2_MODELS[k]
        paths.append(download_stage2_model(spec, token=token))
    return paths


def print_status(steps: int = 4, upscale: bool = False) -> None:
    print(f"\n=== Stage 2 MiniMax pi-H3 ({steps}-step) + Fun ControlNet Union 2.0 模型狀態 ===")
    for k in required_keys_for_stage2(steps=steps, upscale_with_seedvr2=upscale):
        spec = STAGE2_MODELS[k]
        mark = "✅ READY" if is_model_ready(spec) else "⬜ MISSING"
        print(f"  {mark:10s} | {spec.key:20s} | {spec.approx_size:10s} | {spec.local_path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check or download Stage 2 MiniMax pi-H3 + Fun ControlNet Union 2.0 weights."
    )
    parser.add_argument("--steps", type=int, choices=list(PI_H3_STEPS), default=4)
    parser.add_argument("--upscale", action="store_true", help="Include SeedVR2 3B upscaler models")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)

    if args.check_only:
        print_status(steps=args.steps, upscale=args.upscale)
        return 0

    ensure_stage2_models(steps=args.steps, upscale_with_seedvr2=args.upscale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
