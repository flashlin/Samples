#!/usr/bin/env python3
"""
Build ComfyUI API workflows for Stage 2:
  MiniMax pi-H3 (4-step / 2-step FL2VA + DWD stereo audio)
  + MiniMax H3 Fun ControlNet Union 2.0 (Depth / Pose / Depth+Pose from Blender Stage 1)
  + optional SeedVR2 3B 1080p cinema upscaling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio.v3 as iio
import numpy as np
from PIL import Image

from pi_h3_assets import (
    PI_H3_AUDIO_VAE_NAME,
    PI_H3_CLIP_NAME,
    PI_H3_STEPS,
    PI_H3_UNET_NAME,
    PI_H3_VIDEO_VAE_NAME,
    adapter_name,
)
from pi_h3_workflow import MAX_RAW_T_BY_STEPS
from stage2_assets import FUN_CONTROLNET_NAME, STAGE2_MODELS
from workflow_builder import CANVAS_MULTIPLE, api_node, nearest_4n_plus_1

H3_FPS = 24


def align_h3_size(width: int, height: int) -> Tuple[int, int]:
    """Align video resolution to multiples of 32 for MiniMax H3."""
    w = max(256, (int(width) // CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    h = max(256, (int(height) // CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return w, h


def align_h3_frames(num_frames: int) -> int:
    """Snap frame count to MiniMax H3's native 17k + 5 grid (22, 39, 56, 73, 90, 107, 124, ...)."""
    n = max(22, int(num_frames))
    k = max(1, round((n - 5) / 17))
    return 17 * k + 5


def split_h3_segments(total_seconds: float, max_seg_seconds: float = 10.2, fps: int = H3_FPS) -> List[int]:
    """
    Split a desired total duration (seconds) into 1..N seamless MiniMax H3 segments,
    each snapped to the native `17k + 5` frame grid.
    MiniMax H3 is trained on 5-15s continuous shots, so defaulting to ~10.2s per segment
    makes a 20s video just 2 seamless 10s shots (instead of 4), minimizing handoff seams.
    """
    secs = max(1.0, float(total_seconds))
    n_segs = max(1, int(np.ceil(secs / max_seg_seconds)))
    per_seg_frames = align_h3_frames(int(round((secs / n_segs) * fps)))
    return [per_seg_frames] * n_segs


def _x_to_screen_region(nx: float) -> str:
    if nx < 0.38:
        return "on the left side of the frame"
    if nx > 0.62:
        return "on the right side of the frame"
    return "in the center of the frame"


def analyze_segment_blocking(
    pose_tracks_path: Optional[Path],
    seg_frame_counts: List[int],
) -> List[List[Dict[str, object]]]:
    """
    Analyze Stage 1's per-frame 2D screen projections (`pose_tracks.json`) for each Stage 2
    segment so Stage 2 knows:
      - Which characters are ACTUALLY visible on screen during each segment (omits characters
        who already walked off-screen so they never repeat in later segments!).
      - Exact left/center/right screen position (ordered left-to-right so each silhouette in
        the depth map maps unambiguously to the right person's appearance & outfit!).
      - Actual in-segment screen motion (moving closer, crossing left->right, exiting frame).
    Returns a list (one entry per segment) of visible character blocking dicts ordered left-to-right.
    """
    import json

    n_segs = len(seg_frame_counts)
    if pose_tracks_path is None or not Path(pose_tracks_path).is_file():
        return [[] for _ in range(n_segs)]

    data = json.loads(Path(pose_tracks_path).read_text(encoding="utf-8"))
    width = max(1.0, float(data.get("width", 672)))
    height = max(1.0, float(data.get("height", 384)))
    frames = data.get("frames", [])
    total_src = len(frames)
    if total_src == 0:
        return [[] for _ in range(n_segs)]

    total_dst = max(1, sum(int(c) for c in seg_frame_counts))
    result: List[List[Dict[str, object]]] = []
    dst_cursor = 0

    for seg_len in seg_frame_counts:
        f0 = int(round((dst_cursor / total_dst) * (total_src - 1)))
        f1 = int(round(((dst_cursor + seg_len - 1) / total_dst) * (total_src - 1)))
        f0 = max(0, min(total_src - 1, f0))
        f1 = max(f0, min(total_src - 1, f1))
        dst_cursor += seg_len

        seg_slice = frames[f0 : f1 + 1]
        n_slice = max(1, len(seg_slice))

        # Collect per-character screen samples across this segment
        per_char: Dict[str, List[Tuple[int, float, float, float]]] = {}
        for local_i, frame_chars in enumerate(seg_slice):
            for ch in frame_chars:
                cname = ch.get("name", "")
                joints = ch.get("joints", {})
                # Prefer chest/neck/pelvis anchor for stable screen presence
                anchor = joints.get("neck") or joints.get("head") or joints.get("pelvis")
                if anchor is None and joints:
                    anchor = next(iter(joints.values()))
                if anchor is None:
                    continue
                px, py, pz = float(anchor[0]), float(anchor[1]), float(anchor[2])
                nx, ny = px / width, py / height
                in_frame = (pz > 0.25) and (-0.06 <= nx <= 1.06) and (-0.08 <= ny <= 1.08)
                if in_frame:
                    per_char.setdefault(cname, []).append((local_i, nx, ny, pz))

        seg_entries: List[Dict[str, object]] = []
        for cname, samples in per_char.items():
            vis_ratio = len(samples) / float(n_slice)
            if vis_ratio < 0.12:
                continue
            first_i, sx, _sy, sz = samples[0]
            last_i, ex, _ey, ez = samples[-1]
            dx = ex - sx
            dz = ez - sz

            enters = first_i > int(n_slice * 0.15)
            exits = last_i < int(n_slice * 0.85)
            exit_dir = "right" if ex >= 0.5 else "left"
            enter_dir = "left" if sx < 0.5 else "right"

            motion_bits: List[str] = []
            if enters:
                motion_bits.append(f"entering from the {enter_dir}")
            if abs(dx) >= 0.16:
                motion_bits.append("walking from left to right" if dx > 0 else "walking from right to left")
            elif dz <= -0.35:
                motion_bits.append("walking forward closer to the camera")
            elif dz >= 0.35:
                motion_bits.append("walking deeper into the scene")
            if exits:
                motion_bits.append(f"exiting off-screen to the {exit_dir}")

            seg_entries.append({
                "name": cname,
                "visible_ratio": round(vis_ratio, 3),
                "start_x": round(sx, 3),
                "end_x": round(ex, 3),
                "start_region": _x_to_screen_region(sx),
                "end_region": _x_to_screen_region(ex),
                "enters_frame": enters,
                "exits_frame": exits,
                "motion_summary": ", ".join(motion_bits),
            })

        # Sort visible characters strictly left-to-right for unambiguous spatial mapping!
        seg_entries.sort(key=lambda item: float(item["start_x"]))
        result.append(seg_entries)

    return result


def slice_control_video_segments(
    control_mp4: Path,
    seg_frame_counts: List[int],
    out_dir: Path,
    *,
    fps: int = H3_FPS,
) -> List[Path]:
    """
    Resample a full control video cleanly to `sum(seg_frame_counts)` frames and slice it
    into sequential per-segment MP4 files so multi-segment continuation follows Stage 1 smoothly.
    """
    raw = iio.imread(str(control_mp4))
    total_target = sum(int(c) for c in seg_frame_counts)
    full = _resample_frames(raw, total_target)
    if full.ndim == 3:
        full = np.repeat(full[:, :, :, None], 3, axis=3)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_paths: List[Path] = []
    cursor = 0
    for idx, count in enumerate(seg_frame_counts, start=1):
        chunk = full[cursor : cursor + count]
        cursor += count
        p = out_dir / f"{control_mp4.stem}_seg{idx:02d}.mp4"
        iio.imwrite(str(p), chunk.astype(np.uint8), fps=int(fps), codec="libx264", macro_block_size=1)
        seg_paths.append(p)
    return seg_paths


def _resample_frames(frames: np.ndarray, target_count: int) -> np.ndarray:
    """Uniformly time-resample a video array (T, H, W, C) to `target_count` frames."""
    src_n = len(frames)
    if src_n == target_count:
        return frames
    if src_n == 1:
        return np.repeat(frames, target_count, axis=0)
    indices = np.linspace(0, src_n - 1, target_count).round().astype(np.int64)
    return frames[indices]


def prepare_control_video(
    depth_mp4: Optional[Path],
    pose_mp4: Optional[Path],
    control_mode: str,
    out_mp4: Path,
    *,
    target_frames: int,
    fps: int = H3_FPS,
    pose_weight: float = 0.78,
) -> Path:
    """
    Prepare a 24 fps, 17k+5-frame control guide video for MiniMax H3 Fun ControlNet Union 2.0.
      - `depth`:      Inverted Mist Z-Depth (white=near, black=far) — best for architecture & camera push-in.
      - `pose`:       OpenPose colored skeletons on black background — best for human pose & walk paths.
      - `depth+pose`: High-contrast blend overlaying colored OpenPose limbs onto grayscale depth.
    Automatically time-resamples Stage 1 frames to `target_frames` so the full camera/character
    trajectory spans 0% -> 100% smoothly with zero frozen tail frames.
    """
    has_depth = depth_mp4 is not None and depth_mp4.is_file()
    has_pose = pose_mp4 is not None and pose_mp4.is_file()
    if not has_depth and not has_pose:
        raise FileNotFoundError("Missing Stage 1 control videos (depth.mp4 / pose.mp4)")

    gen_frames = align_h3_frames(target_frames)

    if control_mode == "pose" and has_pose:
        arr = _resample_frames(iio.imread(str(pose_mp4)), gen_frames)
    elif control_mode == "depth" and has_depth:
        arr = _resample_frames(iio.imread(str(depth_mp4)), gen_frames)
    elif control_mode == "depth+pose" and has_depth and has_pose:
        d_raw = _resample_frames(iio.imread(str(depth_mp4)), gen_frames)
        p_raw = _resample_frames(iio.imread(str(pose_mp4)), gen_frames)
        blended: List[np.ndarray] = []
        for i in range(gen_frames):
            d = d_raw[i].astype(np.float32)
            p = p_raw[i].astype(np.float32)
            if d.ndim == 2:
                d = np.repeat(d[:, :, None], 3, axis=2)
            if p.ndim == 2:
                p = np.repeat(p[:, :, None], 3, axis=2)
            if p.shape[:2] != d.shape[:2]:
                p = np.asarray(
                    Image.fromarray(p.astype(np.uint8)).resize((d.shape[1], d.shape[0]), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
            pose_mask = (p.max(axis=2, keepdims=True) > 18.0).astype(np.float32)
            alpha = pose_mask * float(pose_weight)
            blended.append(np.clip(d * (1.0 - alpha) + p * alpha, 0, 255).astype(np.uint8))
        arr = np.stack(blended, axis=0)
    else:
        fallback = depth_mp4 if has_depth else pose_mp4
        arr = _resample_frames(iio.imread(str(fallback)), gen_frames)

    if arr.ndim == 3:
        arr = np.repeat(arr[:, :, :, None], 3, axis=3)

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        str(out_mp4),
        arr.astype(np.uint8),
        fps=int(fps),
        codec="libx264",
        macro_block_size=1,
    )
    return out_mp4


def build_pih3_control_workflow(
    prompt: str,
    control_video_name: str,
    *,
    width: int = 672,
    height: int = 384,
    length_frames: int = 73,
    steps: int = 4,
    seed: int = 42,
    control_strength: float = 0.80,
    control_start_percent: float = 0.0,
    control_end_percent: float = 0.90,
    first_frame_image: Optional[str] = None,
    upscale_with_seedvr2: bool = False,
    target_short_edge: int = 1080,
    target_max_edge: int = 1920,
    seedvr2_device: str = "mps",
    filename_prefix: str = "stage2/pih3_control",
) -> Dict[str, dict]:
    """
    Build a schema-verified ComfyUI API workflow for Route 1:
      MiniMax pi-H3 (FL2VA pruned INT8 ConvRot + 4-step/2-step DWD adapter)
      + MiniMax H3 Fun ControlNet Union 2.0 (pruned INT8 ConvRot)
      + optional First-Frame anchor + optional SeedVR2 3B 1080p Upscaler
      + Native 24fps Stereo Audio output.
    """
    if steps not in PI_H3_STEPS:
        raise ValueError(f"Unsupported pi-H3 steps={steps}; expected one of {PI_H3_STEPS}")

    gen_w, gen_h = align_h3_size(width, height)
    gen_len = align_h3_frames(length_frames)

    workflow: Dict[str, dict] = {
        # Base pi-H3 model chain (matching pi_h3_workflow.py)
        "1": api_node(
            "UNETLoader",
            "MiniMax H3 FL2VA Pruned (INT8 ConvRot)",
            unet_name=PI_H3_UNET_NAME,
            weight_dtype="default",
        ),
        "2": api_node(
            "Load LakonLab Adapter",
            f"pi-H3 {steps}-step DWD Adapter",
            model=["1", 0],
            adapter_name=adapter_name(steps),
            adapter_strength=1.0,
        ),
        "3": api_node(
            "MiniMaxH3SigmaShift",
            "Sigma Shift 12 / 3",
            model=["2", 0],
            shift_video=12.0,
            shift_audio=3.0,
        ),
        "4": api_node(
            "BlockSparseAttention",
            "Sparse Attention (Mac MPS dense fallback)",
            model=["3", 0],
            selection="sol-attn",
            **{"selection.tau": 1.0},
            start_percent=0.0,
            end_percent=1.0,
            dense_blocks="0, 1",
            min_tokens=12288,
            extra_tokens=0,
            sink_conditioning="exact_kv_and_rows",
            verbose=False,
        ),
        # Fun ControlNet Union 2.0 ModelPatch
        "5": api_node(
            "ModelPatchLoader",
            "MiniMax H3 Fun ControlNet Union 2.0",
            name=FUN_CONTROLNET_NAME,
        ),
        # Shared Qwen3-VL Text Encoder + Video/Audio VAEs
        "6": api_node(
            "CLIPLoader",
            "Qwen3-VL 32B Text Encoder (MiniMax H3)",
            clip_name=PI_H3_CLIP_NAME,
            type="minimax",
            device="default",
        ),
        "7": api_node(
            "VAELoader",
            "MiniMax H3 Video VAE (INT8 ConvRot)",
            vae_name=PI_H3_VIDEO_VAE_NAME,
        ),
        "8": api_node(
            "VAELoader",
            "MiniMax H3 Audio VAE (FP32)",
            vae_name=PI_H3_AUDIO_VAE_NAME,
        ),
        # Load Stage 1 control video (depth / pose / depth+pose)
        "9": api_node(
            "LoadVideo",
            f"Load Stage 1 Control Video ({control_video_name})",
            file=control_video_name,
        ),
        "10": api_node(
            "GetVideoComponents",
            "Extract Control Frames",
            video=["9", 0],
        ),
        # Patch pi-H3 with Fun ControlNet Union 2.0
        "11": api_node(
            "MiniMaxH3FunControlNetApply",
            f"Apply H3 Fun ControlNet (str={control_strength:.2f})",
            model=["4", 0],
            model_patch=["5", 0],
            vae=["7", 0],
            strength=float(control_strength),
            start_percent=float(control_start_percent),
            end_percent=float(control_end_percent),
            control_video=["10", 0],
        ),
    }

    # Conditioning (Prompt + optional first_frame anchor)
    cond_inputs: Dict[str, object] = {
        "clip": ["6", 0],
        "vae": ["7", 0],
        "prompt": prompt,
        "width": gen_w,
        "height": gen_h,
        "length": gen_len,
    }
    if first_frame_image:
        workflow["21"] = api_node(
            "LoadImage",
            f"Load Optional First Frame ({first_frame_image})",
            image=first_frame_image,
        )
        workflow["22"] = api_node(
            "ImageScale",
            "Scale First Frame to Canvas",
            image=["21", 0],
            upscale_method="lanczos",
            width=gen_w,
            height=gen_h,
            crop="center",
        )
        cond_inputs["first_frame"] = ["22", 0]

    workflow["12"] = api_node(
        "MiniMaxH3ImageToVideo",
        "MiniMax H3 FL2VA Conditioning & Latent",
        **cond_inputs,
    )

    # pi-Flow 4-step / 2-step Sampling
    workflow["13"] = api_node("KSamplerSelect", "Sampler (euler)", sampler_name="euler")
    workflow["14"] = api_node(
        "pi-Flow Scheduler",
        f"pi-Flow Scheduler ({steps} steps)",
        model=["11", 0],
        steps=int(steps),
        min_raw_t=0.0,
        max_raw_t=float(MAX_RAW_T_BY_STEPS[steps]),
        final_step_size_scale=0.6,
    )
    workflow["15"] = api_node(
        "BasicGuider",
        "Basic Guider (CFG=1.0)",
        model=["11", 0],
        conditioning=["12", 0],
    )
    workflow["16"] = api_node("RandomNoise", "Noise Seed", noise_seed=int(seed))
    workflow["17"] = api_node(
        "SamplerCustomAdvanced",
        "pi-H3 + ControlNet Sampling",
        noise=["16", 0],
        guider=["15", 0],
        sampler=["13", 0],
        sigmas=["14", 0],
        latent_image=["12", 1],
    )

    # Decode Video (DWD Decode) + Native Stereo Audio
    workflow["18"] = api_node("DWD Decode", "DWD Decode Video", samples=["17", 0])
    workflow["19"] = api_node(
        "VAEDecodeAudio",
        "Decode Stereo Audio",
        samples=["17", 0],
        vae=["8", 0],
    )

    video_images_src = ["18", 0]

    # Optional SeedVR2 3B 1080p Upscaler
    if upscale_with_seedvr2:
        batch_4n1 = nearest_4n_plus_1(min(21, gen_len))
        workflow["30"] = api_node(
            "SeedVR2LoadDiTModel",
            "SeedVR2 Load 3B DiT Model",
            model=STAGE2_MODELS["seedvr2_dit"].comfy_filename,
            device=seedvr2_device,
            blocks_to_swap=0,
            swap_io_components=False,
            offload_device="none",
            cache_model=False,
            attention_mode="sdpa",
        )
        workflow["31"] = api_node(
            "SeedVR2LoadVAEModel",
            "SeedVR2 Load VAE Model",
            model=STAGE2_MODELS["seedvr2_vae"].comfy_filename,
            device=seedvr2_device,
            encode_tiled=True,
            encode_tile_size=1024,
            encode_tile_overlap=128,
            decode_tiled=True,
            decode_tile_size=1024,
            decode_tile_overlap=128,
            tile_debug="false",
            offload_device="none",
            cache_model=False,
        )
        workflow["32"] = api_node(
            "SeedVR2VideoUpscaler",
            f"SeedVR2 Upscale ({target_short_edge}p)",
            image=["18", 0],
            dit=["30", 0],
            vae=["31", 0],
            seed=int(seed),
            resolution=int(target_short_edge),
            max_resolution=int(target_max_edge),
            batch_size=batch_4n1,
            uniform_batch_size=True,
            temporal_overlap=2,
            prepend_frames=0,
            color_correction="lab",
            input_noise_scale=0.0,
            latent_noise_scale=0.0,
            offload_device="none",
            enable_debug=False,
        )
        video_images_src = ["32", 0]

    workflow["20"] = api_node(
        "CreateVideo",
        "Combine Photorealistic Video + Stereo Audio (24 fps)",
        images=video_images_src,
        audio=["19", 0],
        fps=float(H3_FPS),
    )
    workflow["25"] = api_node(
        "SaveVideo",
        "Save Final MP4",
        video=["20", 0],
        filename_prefix=filename_prefix,
        format="mp4",
        codec="auto",
    )

    return workflow
