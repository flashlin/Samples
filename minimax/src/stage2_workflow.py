#!/usr/bin/env python3
"""
Build ComfyUI API workflows for Stage 2 Wan 2.1 VACE photorealistic video rendering
(+ optional SeedVR2 3B upscaling) and prepare multi-reference collages & blended control guides.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageOps

from stage2_assets import STAGE2_MODELS
from workflow_builder import nearest_4n_plus_1

DEFAULT_NEGATIVE_PROMPT = (
    "white clay, 3d render, untextured, mannequin, plastic doll, lowres, blurry, "
    "bad anatomy, extra limbs, distorted face, flickering, watermark, text, cartoon, cgi"
)


def align_wan_size(width: int, height: int) -> Tuple[int, int]:
    """Align video resolution to multiples of 16 for Wan 2.1 VACE."""
    w = max(256, (int(width) // 16) * 16)
    h = max(256, (int(height) // 16) * 16)
    return w, h


def align_wan_frames(num_frames: int) -> int:
    """Wan 2.1 VACE expects 4n + 1 frames (e.g., 17, 33, 49, 65, 81)."""
    n = max(5, int(num_frames))
    k = max(1, round((n - 1) / 4))
    return 4 * k + 1


def compose_reference_collage(
    ref_items: Sequence[Tuple[str, Path]],
    out_path: Path,
    width: int = 832,
    height: int = 480,
) -> Optional[Path]:
    """
    Pack 1..N reference photos (scene + characters + props) into a single clean
    reference image for WanVaceToVideo (which consumes `reference_image[:1]`).
    - 1 image: letterbox-fitted cleanly onto neutral gray canvas.
    - 2+ images: scene on the left half (or top slot) and character/prop panels neatly tiled.
    """
    valid: List[Tuple[str, Path]] = []
    seen: set[Path] = set()
    for label, p in ref_items:
        rp = Path(p).resolve()
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            valid.append((label, rp))

    if not valid:
        return None

    w, h = align_wan_size(width, height)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (w, h), (128, 128, 128))
    pad = 8

    def _paste_fitted(img_path: Path, box: Tuple[int, int, int, int]) -> None:
        x0, y0, x1, y1 = box
        bw, bh = max(16, x1 - x0), max(16, y1 - y0)
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        fitted = ImageOps.contain(img, (bw, bh), method=Image.Resampling.LANCZOS)
        ox = x0 + (bw - fitted.width) // 2
        oy = y0 + (bh - fitted.height) // 2
        canvas.paste(fitted, (ox, oy))

    n = len(valid)
    if n == 1:
        _paste_fitted(valid[0][1], (pad, pad, w - pad, h - pad))
    elif n == 2:
        mid_x = w // 2
        _paste_fitted(valid[0][1], (pad, pad, mid_x - pad // 2, h - pad))
        _paste_fitted(valid[1][1], (mid_x + pad // 2, pad, w - pad, h - pad))
    else:
        # First reference (typically scene) gets the left 50% showcase panel;
        # remaining references (characters + props) tile cleanly on the right 50%.
        left_w = int(w * 0.50)
        _paste_fitted(valid[0][1], (pad, pad, left_w - pad // 2, h - pad))

        rest = valid[1:]
        cols = 1 if len(rest) <= 2 else 2
        rows = math.ceil(len(rest) / cols)
        rx0 = left_w + pad // 2
        rw = w - rx0 - pad
        rh = h - 2 * pad
        cell_w = rw // cols
        cell_h = rh // rows

        for idx, (_lbl, rp) in enumerate(rest):
            r = idx // cols
            c = idx % cols
            bx0 = rx0 + c * cell_w + (pad // 2 if c > 0 else 0)
            by0 = pad + r * cell_h + (pad // 2 if r > 0 else 0)
            bx1 = rx0 + (c + 1) * cell_w - (pad // 2 if c + 1 < cols else 0)
            by1 = pad + (r + 1) * cell_h - (pad // 2 if r + 1 < rows else 0)
            _paste_fitted(rp, (bx0, by0, bx1, by1))

    canvas.save(out_path)
    return out_path


def blend_control_videos(
    depth_mp4: Path,
    pose_mp4: Path,
    out_mp4: Path,
    fps: int = 16,
    pose_weight: float = 0.78,
) -> Path:
    """
    Combine Stage 1 depth.mp4 (architecture + camera geometry) and pose.mp4
    (OpenPose character skeletons) into a single high-contrast VACE control video.
    Non-black pose limbs overlay cleanly over the grayscale depth map.
    """
    depth_frames = iio.imread(str(depth_mp4))
    pose_frames = iio.imread(str(pose_mp4))
    count = min(len(depth_frames), len(pose_frames))
    if count <= 0:
        raise RuntimeError(f"Empty control video frames: depth={len(depth_frames)}, pose={len(pose_frames)}")

    blended: List[np.ndarray] = []
    for i in range(count):
        d = depth_frames[i].astype(np.float32)
        p = pose_frames[i].astype(np.float32)
        if d.ndim == 2:
            d = np.repeat(d[:, :, None], 3, axis=2)
        if p.ndim == 2:
            p = np.repeat(p[:, :, None], 3, axis=2)
        if p.shape[:2] != d.shape[:2]:
            p_img = Image.fromarray(p.astype(np.uint8)).resize((d.shape[1], d.shape[0]), Image.Resampling.BILINEAR)
            p = np.asarray(p_img, dtype=np.float32)

        # Mask where pose skeleton is drawn (non-black pixels)
        pose_mask = (p.max(axis=2, keepdims=True) > 18.0).astype(np.float32)
        alpha = pose_mask * float(pose_weight)
        frame = np.clip(d * (1.0 - alpha) + p * alpha, 0, 255).astype(np.uint8)
        blended.append(frame)

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        str(out_mp4),
        np.stack(blended, axis=0),
        fps=int(fps),
        codec="libx264",
        macro_block_size=1,
    )
    return out_mp4


def build_vace_workflow(
    prompt: str,
    control_video_name: str,
    *,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    reference_image_name: Optional[str] = None,
    tier: str = "fast",
    width: int = 832,
    height: int = 480,
    length_frames: int = 81,
    fps: int = 16,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    strength: float = 0.90,
    seed: int = 42,
    use_speed_lora: bool = True,
    upscale_with_seedvr2: bool = False,
    target_short_edge: int = 1080,
    target_max_edge: int = 1920,
    seedvr2_device: str = "mps",
    filename_prefix: str = "stage2/vace_render",
) -> Dict[str, dict]:
    """
    Build a schema-verified ComfyUI API workflow for Wan 2.1 VACE (+ optional SeedVR2 3B).

    Tiers:
      - `fast`:    Wan 2.1 VACE 1.3B FP16 + CausVid 1.3B LoRA (default 8 steps, cfg 1.0, shift 8.0)
      - `quality`: Wan 2.1 VACE 14B GGUF Q4_K_M + Lightx2v 14B 4-step LoRA (default 6 steps, cfg 1.0, shift 5.0)
    """
    if tier not in ("fast", "quality"):
        raise ValueError(f"Unsupported tier '{tier}'; expected 'fast' or 'quality'")

    gen_w, gen_h = align_wan_size(width, height)
    gen_len = align_wan_frames(length_frames)

    if use_speed_lora:
        eff_steps = int(steps if steps is not None else (8 if tier == "fast" else 6))
        eff_cfg = float(cfg if cfg is not None else 1.0)
        shift = 8.0 if tier == "fast" else 5.0
    else:
        eff_steps = int(steps if steps is not None else 20)
        eff_cfg = float(cfg if cfg is not None else 5.0)
        shift = 8.0

    workflow: Dict[str, dict] = {}

    # 1. Diffusion model loader (1.3B FP16 via UNETLoader or 14B Q4_K_M via UnetLoaderGGUF)
    if tier == "fast":
        workflow["1"] = {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": STAGE2_MODELS["vace_1_3b_fp16"].comfy_filename,
                "weight_dtype": "default",
            },
            "_meta": {"title": "Wan 2.1 VACE 1.3B FP16 (Fast)"},
        }
        lora_key = "causvid_1_3b_lora"
        lora_strength = 0.85
    else:
        workflow["1"] = {
            "class_type": "UnetLoaderGGUF",
            "inputs": {
                "unet_name": STAGE2_MODELS["vace_14b_q4km"].comfy_filename,
            },
            "_meta": {"title": "Wan 2.1 VACE 14B Q4_K_M GGUF (Quality)"},
        }
        lora_key = "lightx2v_14b_lora"
        lora_strength = 1.0

    model_src = ["1", 0]

    # 2. Optional speed-distilled LoRA (cuts inference 3-5x on Mac M4 Max!)
    if use_speed_lora:
        workflow["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_src,
                "lora_name": STAGE2_MODELS[lora_key].comfy_filename,
                "strength_model": lora_strength,
            },
            "_meta": {"title": f"Speed LoRA ({STAGE2_MODELS[lora_key].comfy_filename})"},
        }
        model_src = ["2", 0]

    # 3. Flow-matching schedule shift for Wan 2.1
    workflow["3"] = {
        "class_type": "ModelSamplingSD3",
        "inputs": {
            "model": model_src,
            "shift": float(shift),
        },
        "_meta": {"title": f"ModelSamplingSD3 (shift={shift})"},
    }

    # 4. Shared UMT5-XXL FP16 Text Encoder + Wan 2.1 VAE
    workflow["4"] = {
        "class_type": "CLIPLoader",
        "inputs": {
            "clip_name": STAGE2_MODELS["umt5_xxl_fp16"].comfy_filename,
            "type": "wan",
            "device": "default",
        },
        "_meta": {"title": "UMT5-XXL Text Encoder (FP16)"},
    }
    workflow["5"] = {
        "class_type": "VAELoader",
        "inputs": {
            "vae_name": STAGE2_MODELS["wan21_vae"].comfy_filename,
        },
        "_meta": {"title": "Wan 2.1 Video VAE"},
    }

    # 6 & 7. Positive / Negative Prompts
    workflow["6"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": ["4", 0],
            "text": prompt,
        },
        "_meta": {"title": "Positive Scene & Character Detail Prompt"},
    }
    workflow["7"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": ["4", 0],
            "text": negative_prompt,
        },
        "_meta": {"title": "Negative Prompt"},
    }

    # 8 & 9. Load Stage 1 control guide video (depth.mp4 / pose.mp4 / control_blend.mp4)
    workflow["8"] = {
        "class_type": "LoadVideo",
        "inputs": {
            "file": control_video_name,
        },
        "_meta": {"title": f"Load Stage 1 Control Video ({control_video_name})"},
    }
    workflow["9"] = {
        "class_type": "GetVideoComponents",
        "inputs": {
            "video": ["8", 0],
        },
        "_meta": {"title": "Extract Control Video Frames"},
    }

    # 11. WanVaceToVideo conditioning & latent
    vace_inputs: Dict[str, object] = {
        "positive": ["6", 0],
        "negative": ["7", 0],
        "vae": ["5", 0],
        "width": gen_w,
        "height": gen_h,
        "length": gen_len,
        "batch_size": 1,
        "strength": float(strength),
        "control_video": ["9", 0],
    }

    if reference_image_name:
        workflow["10"] = {
            "class_type": "LoadImage",
            "inputs": {
                "image": reference_image_name,
            },
            "_meta": {"title": f"Load Scene & Character Reference Collage ({reference_image_name})"},
        }
        vace_inputs["reference_image"] = ["10", 0]

    workflow["11"] = {
        "class_type": "WanVaceToVideo",
        "inputs": vace_inputs,
        "_meta": {"title": "Wan 2.1 VACE Conditioning & Control"},
    }

    # 12. KSampler
    workflow["12"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["3", 0],
            "seed": int(seed),
            "steps": eff_steps,
            "cfg": eff_cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["11", 0],
            "negative": ["11", 1],
            "latent_image": ["11", 2],
            "denoise": 1.0,
        },
        "_meta": {"title": f"KSampler ({eff_steps} steps, cfg={eff_cfg})"},
    }

    # 13. Trim prepended reference latent frame
    workflow["13"] = {
        "class_type": "TrimVideoLatent",
        "inputs": {
            "samples": ["12", 0],
            "trim_amount": ["11", 3],
        },
        "_meta": {"title": "Trim Reference Frame from Latent"},
    }

    # 14. VAE Decode
    workflow["14"] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["13", 0],
            "vae": ["5", 0],
        },
        "_meta": {"title": "Decode Photorealistic Frames"},
    }

    video_images_src = ["14", 0]

    # Optional 30-32. SeedVR2 3B Video Upscaler (1080p / 2K cinema finish)
    if upscale_with_seedvr2:
        batch_4n1 = nearest_4n_plus_1(min(21, gen_len))
        workflow["30"] = {
            "class_type": "SeedVR2LoadDiTModel",
            "inputs": {
                "model": STAGE2_MODELS["seedvr2_dit"].comfy_filename,
                "device": seedvr2_device,
                "blocks_to_swap": 0,
                "swap_io_components": False,
                "offload_device": "none",
                "cache_model": False,
                "attention_mode": "sdpa",
            },
            "_meta": {"title": "SeedVR2 Load 3B DiT Model"},
        }
        workflow["31"] = {
            "class_type": "SeedVR2LoadVAEModel",
            "inputs": {
                "model": STAGE2_MODELS["seedvr2_vae"].comfy_filename,
                "device": seedvr2_device,
                "encode_tiled": True,
                "encode_tile_size": 1024,
                "encode_tile_overlap": 128,
                "decode_tiled": True,
                "decode_tile_size": 1024,
                "decode_tile_overlap": 128,
                "tile_debug": "false",
                "offload_device": "none",
                "cache_model": False,
            },
            "_meta": {"title": "SeedVR2 Load VAE Model"},
        }
        workflow["32"] = {
            "class_type": "SeedVR2VideoUpscaler",
            "inputs": {
                "image": ["14", 0],
                "dit": ["30", 0],
                "vae": ["31", 0],
                "seed": int(seed),
                "resolution": int(target_short_edge),
                "max_resolution": int(target_max_edge),
                "batch_size": batch_4n1,
                "uniform_batch_size": True,
                "temporal_overlap": 2,
                "prepend_frames": 0,
                "color_correction": "lab",
                "input_noise_scale": 0.0,
                "latent_noise_scale": 0.0,
                "offload_device": "none",
                "enable_debug": False,
            },
            "_meta": {"title": f"SeedVR2 Upscale ({target_short_edge}p)"},
        }
        video_images_src = ["32", 0]

    # 15 & 16. CreateVideo + SaveVideo (.mp4)
    workflow["15"] = {
        "class_type": "CreateVideo",
        "inputs": {
            "images": video_images_src,
            "fps": float(fps),
        },
        "_meta": {"title": f"Assemble MP4 ({fps} fps)"},
    }
    workflow["16"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["15", 0],
            "filename_prefix": filename_prefix,
            "format": "mp4",
            "codec": "auto",
        },
        "_meta": {"title": "Save Final Photorealistic MP4"},
    }

    return workflow
