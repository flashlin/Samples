#!/usr/bin/env python3
"""
Stage 2 Interactive Photorealistic Video Renderer (`stage2-render.sh`) — Route 1:
  MiniMax pi-H3 (4-step / 2-step FL2VA + Native Stereo Audio)
  + MiniMax H3 Fun ControlNet Union 2.0 (Depth / Pose / Depth+Pose from Blender Stage 1)
  + Optional SeedVR2 3B 1080p Upscaling.

Interactive flow mirrors `stage1-shoot.sh` with finer detail controls:
  1. Pick a shot from `shots/` (built by `stage1-shoot.sh`), auto-loading its reusable
     scene, character trajectories/actions, props, camera movement, and Stage 1 control guides.
  2. Refine **Scene fine details**: lighting/weather/time-of-day, architectural textures,
     and ambient soundscape / dialogue audio cues for pi-H3's native stereo audio.
  3. Refine **each Character's fine details**: face, hair, outfit fabrics, expression, interaction.
  4. Choose **Cinematography & Lens** look, **Control Mode** (`depth` / `pose` / `depth+pose`),
     **Control Strength**, **Duration/Resolution** (native 24fps 17k+5 grid), **pi-H3 steps** (4 or 2),
     optional **First Frame** anchor image, and optional **SeedVR2 3B 1080p** upscale.
  5. Execute via existing local ComfyUI server, save final `.mp4` (with stereo audio) under
     `shots/<shot>/stage2/`, and auto-open it on macOS.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pi_h3_assets import PI_H3_STEPS
from run_pipeline import (
    COMFY_DIR,
    concatenate_segments,
    execute_workflow_with_progress,
    extract_last_frame,
    start_comfy_server_via_cli,
)
from stage2_assets import check_stage2_models, ensure_stage2_models, print_status
from stage2_workflow import (
    H3_FPS,
    align_h3_frames,
    align_h3_size,
    analyze_segment_blocking,
    build_pih3_control_workflow,
    prepare_control_video,
    slice_control_video_segments,
    split_h3_segments,
)
from studio_assets import SHOTS_DIR, list_shots, load_shot_config, save_shot_config

LIGHTING_PRESETS: List[Tuple[str, str]] = [
    ("golden_hour", "warm golden hour late afternoon sunlight, long natural shadows, soft atmospheric rim light"),
    ("natural_daylight", "natural cinematic daylight, realistic sky bounce, crisp real-world color rendition"),
    ("overcast_moody", "cinematic overcast natural light, soft diffused shadows, realistic reflections"),
    ("neon_night_rain", "atmospheric night scene after light rain, glowing streetlamps and neon reflections on wet ground"),
    ("indoor_warm", "warm practical indoor lighting, natural window key light, cinematic depth contrast"),
]

LENS_PRESETS: List[Tuple[str, str]] = [
    ("35mm_cinema", "shot on 35mm cinema lens, authentic live-action film footage, natural skin texture, shallow depth of field"),
    ("50mm_natural", "shot on 50mm prime lens, photorealistic documentary look, natural motion blur and crisp focus"),
    ("85mm_portrait", "shot on 85mm telephoto cinema lens, creamy bokeh background, rich facial micro-details"),
    ("24mm_wide", "shot on 24mm wide-angle cinema lens, immersive architectural perspective and realistic depth"),
]

SIZE_PRESETS: List[Tuple[str, str]] = [
    ("672x384", "快速寫實 (pi-H3 原生預設，最流暢)"),
    ("832x480", "標準電影寬銀幕 (細節更清晰)"),
    ("1024x576", "高解析 16:9 (需較長推論時間)"),
]

DURATION_PRESETS: List[Tuple[str, str]] = [
    ("5.2", "約 5.2 秒 (單段 124 frames @ 24fps，標準電影鏡頭)"),
    ("10", "約 10 秒 (單段 243 frames @ 24fps，一鏡到底無接縫)"),
    ("20", "約 20 秒 (2 段 × 10 秒無縫接續 @ 24fps，自動分段控角)"),
    ("3.0", "約 3.0 秒 (單段 73 frames @ 24fps，快速驗證)"),
]

CONTROL_MODES = ("depth", "pose", "depth+pose")

CAMERA_DESCRIPTIONS: Dict[str, str] = {
    "dolly_in": "smooth steady dolly-in push toward the subjects",
    "dolly_out": "smooth slow dolly-out pull back revealing the full scene",
    "follow_walk": "smooth handheld gimbal tracking shot following the walking subject",
    "orbit_left": "smooth slow cinematic arc orbiting to the left around the scene",
    "orbit_right": "smooth slow cinematic arc orbiting to the right around the scene",
    "truck_right": "smooth lateral tracking shot gliding across the scene to the right",
    "static_cinematic": "locked-off cinema tripod shot with subtle natural breathing",
}

ACTION_DESCRIPTIONS: Dict[str, str] = {
    "walk_toward_camera": "walking naturally forward toward the camera with relaxed stride",
    "walk_forward": "walking naturally away into the scene",
    "walk_left_to_right": "walking smoothly from left to right across the foreground",
    "walk_right_to_left": "walking smoothly from right to left across the foreground",
    "turn_and_face": "pausing, turning smoothly to face the camera with natural posture",
    "idle_talk": "standing naturally with subtle conversational gestures and head movement",
    "martial_duel_left": "engaged in an intense martial arts sparring duel, circling and trading hard punches, blocks, and kicks",
    "martial_duel_right": "engaged in an intense martial arts sparring duel, sidestepping, parrying, and countering with crisp strikes and high kicks",
}


def _prompt_text(label: str, default: str = "") -> str:
    suffix = f" [預設: {default}]" if default else ""
    try:
        val = input(f"👉 {label}{suffix}: ").strip()
    except EOFError:
        val = ""
    return val if val else default


def _prompt_yes_no(label: str, default: bool = False) -> bool:
    hint = "Y/n" if default else "y/N"
    try:
        val = input(f"👉 {label} [{hint}]: ").strip().lower()
    except EOFError:
        return default
    if not val:
        return default
    return val in ("y", "yes", "1", "true")


def _prompt_choice(label: str, options: Sequence[Tuple[str, str]], default_idx: int = 0) -> str:
    print(f"\n{label}")
    for i, (key, desc) in enumerate(options, start=1):
        mark = " (預設)" if (i - 1) == default_idx else ""
        print(f"  {i}. {key:16s} — {desc}{mark}")
    try:
        raw = input(f"👉 請選擇 [1-{len(options)}，Enter={default_idx + 1}]: ").strip()
    except EOFError:
        raw = ""
    if not raw:
        return options[default_idx][0]
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(options):
            return options[idx][0]
    for key, _ in options:
        if raw.lower() == key.lower():
            return key
    return options[default_idx][0]


def _pick_image_optional(prompt_label: str) -> Optional[Path]:
    images_dir = ROOT_DIR / "images"
    candidates = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    ) if images_dir.is_dir() else []

    if not candidates:
        raw = _prompt_text(f"{prompt_label} (輸入圖片路徑，Enter 跳過)", default="")
        return Path(raw).expanduser().resolve() if raw else None

    print(f"\n🖼️  {prompt_label} (直接按 Enter 跳過):")
    for i, p in enumerate(candidates, start=1):
        print(f"  {i}. {p.name}")
    raw = _prompt_text(f"輸入編號 [1-{len(candidates)}] 或檔案路徑 (Enter 跳過)", default="")
    if not raw:
        return None
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(candidates):
            return candidates[idx].resolve()
    p = Path(raw).expanduser()
    return p.resolve() if p.is_file() else None


def _pick_shot_interactive() -> Path:
    shots = list_shots()
    if not shots:
        raise FileNotFoundError(
            f"在 {SHOTS_DIR} 找不到任何 Stage 1 分鏡！請先執行 ./stage1-shoot.sh 建立粗模分鏡。"
        )
    if shutil.which("fzf") and sys.stdin.isatty():
        lines = []
        for sdir in shots:
            cfg = load_shot_config(sdir)
            sc = cfg.get("scene", {}).get("name", "-")
            n_ch = len(cfg.get("characters", []))
            cam = cfg.get("camera", {}).get("preset", "-")
            has_d = (sdir / "stage1" / "depth.mp4").is_file()
            status = "ready" if has_d else "no-stage1"
            lines.append(f"{sdir.name}\tscene={sc} | chars={n_ch} | cam={cam} | {status}")
        proc = subprocess.run(
            ["fzf", "--height=45%", "--reverse", "--border", "--prompt=選擇要以 pi-H3 渲染的 Stage 1 分鏡 > "],
            input="\n".join(lines),
            text=True,
            stdout=subprocess.PIPE,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            chosen = proc.stdout.strip().split("\t")[0]
            return SHOTS_DIR / chosen

    print("\n📂 可用的 Stage 1 分鏡列表：")
    for i, sdir in enumerate(shots, start=1):
        cfg = load_shot_config(sdir)
        sc = cfg.get("scene", {}).get("name", "-")
        n_ch = len(cfg.get("characters", []))
        cam = cfg.get("camera", {}).get("preset", "-")
        print(f"  {i}. {sdir.name:24s} (場景: {sc}, 人物: {n_ch}位, 運鏡: {cam})")
    raw = _prompt_text(f"請選擇分鏡 [1-{len(shots)}，Enter=1]", default="1")
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(shots):
            return shots[idx]
    candidate = SHOTS_DIR / raw
    return candidate if candidate.is_dir() else shots[0]


def _parse_size(size_str: str) -> Tuple[int, int]:
    cleaned = size_str.lower().replace("*", "x").replace("×", "x").strip()
    w, h = cleaned.split("x")
    return align_h3_size(int(w), int(h))


def compose_stage2_prompt(
    scene_base_desc: str,
    scene_detail: str,
    lighting_desc: str,
    character_details: Sequence[Dict[str, str]],
    prop_names: Sequence[str],
    camera_preset: str,
    lens_desc: str,
    audio_desc: str = "",
    user_extra_prompt: str = "",
    *,
    segment_blocking: Optional[Sequence[Dict[str, object]]] = None,
    seg_idx: int = 1,
    total_segs: int = 1,
    segment_beat: str = "",
) -> str:
    """
    Combine Stage 1's per-segment screen visibility & spatial blocking (`pose_tracks.json`)
    with Stage 2's fine photorealistic details & audio cues into a cohesive live-action prompt.

    Key anti-duplication & anti-repetition safeguards:
      1. When `segment_blocking` is provided, ONLY characters actually visible inside this segment's
         camera view are included (characters who already walked off-screen are dropped so they
         never re-enter repeatedly in later segments!).
      2. Visible characters are ordered left-to-right with explicit screen region labels
         ("on the left side of the frame", "on the right side of the frame") and exact headcount,
         preventing the model from painting two silhouettes as identical twin outfits/faces.
      3. Continuation segments (`seg_idx > 1`) explicitly instruct continuity from the opening
         frame without re-introducing exited characters.
    """
    parts: List[str] = [
        "Photorealistic live-action cinema footage, real people in a real-world location, natural lighting and textures."
    ]
    if seg_idx > 1:
        parts.append(
            "Seamless continuous continuation from the exact opening frame, keeping identical faces, "
            "outfits, lighting, and camera motion without introducing duplicate people or repeating exited passersby."
        )

    scene_bits = [b.strip() for b in (scene_base_desc, scene_detail, lighting_desc) if b and b.strip()]
    if scene_bits:
        parts.append("Setting: " + ", ".join(scene_bits) + ".")

    if segment_blocking is not None and len(segment_blocking) > 0:
        char_by_name = {ch.get("name", ""): ch for ch in character_details}
        char_clauses: List[str] = []
        for b in segment_blocking:
            cname = str(b.get("name", ""))
            ch = char_by_name.get(cname, {})
            base = ch.get("base_desc", "").strip()
            detail = ch.get("fine_detail", "").strip()
            desc_parts = [x for x in (base, detail) if x]
            region = str(b.get("start_region", "in the frame"))
            action_key = ch.get("action", "").strip()
            if action_key.startswith("martial_duel"):
                motion = ACTION_DESCRIPTIONS.get(action_key, action_key.replace("_", " "))
                if b.get("end_region") and b.get("end_region") != region:
                    motion = f"{motion}, circling and shifting from {region} toward {b['end_region']}"
            else:
                motion = str(b.get("motion_summary", "")).strip()
                if not motion:
                    motion = ACTION_DESCRIPTIONS.get(action_key, action_key.replace("_", " "))
            who = ", ".join(desc_parts) if desc_parts else f"subject {cname}"
            clause = f"{region}, {who}"
            if motion:
                clause += f" is {motion}"
            char_clauses.append(clause)

        n_vis = len(char_clauses)
        if n_vis == 1:
            header = "Foreground Subject (exactly one single foreground person, no duplicate people): "
        else:
            header = (
                f"Foreground Subjects (exactly {n_vis} distinct people with completely different "
                f"appearances and outfits, left to right, never duplicated): "
            )
        parts.append(header + "; ".join(char_clauses) + ".")
    elif segment_blocking is not None and len(segment_blocking) == 0 and character_details:
        # All scripted characters exited frame in this segment — describe pure environment continuation
        parts.append("Foreground Subjects: no scripted foreground characters remain in frame; focus on the scenic environment.")
    elif character_details:
        # Fallback when legacy shot has no pose_tracks.json
        char_clauses = []
        for idx, ch in enumerate(character_details, start=1):
            base = ch.get("base_desc", "").strip()
            detail = ch.get("fine_detail", "").strip()
            action_key = ch.get("action", "").strip()
            action_desc = ACTION_DESCRIPTIONS.get(action_key, action_key.replace("_", " "))
            desc_parts = [x for x in (base, detail) if x]
            clause = f"Person {idx}"
            if desc_parts:
                clause += f" ({', '.join(desc_parts)})"
            if action_desc:
                clause += f" is {action_desc}"
            char_clauses.append(clause)
        parts.append("Subjects & Blocking: " + "; ".join(char_clauses) + ".")

    if prop_names:
        parts.append("Props in environment: " + ", ".join(prop_names) + ".")

    cam_desc = CAMERA_DESCRIPTIONS.get(camera_preset, camera_preset.replace("_", " "))
    parts.append(f"Camera: {cam_desc}, {lens_desc}.")

    if segment_beat and segment_beat.strip():
        parts.append(f"Scene beat (part {seg_idx}/{total_segs}): {segment_beat.strip().rstrip('.')}.")

    if user_extra_prompt and user_extra_prompt.strip():
        parts.append(user_extra_prompt.strip().rstrip(".") + ".")

    if audio_desc and audio_desc.strip():
        parts.append(f"Audio: {audio_desc.strip().rstrip('.')}.")

    return " ".join(parts)


def stage_into_comfy_input(src_path: Path, prefix: str) -> str:
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{prefix}_{src_path.name}"
    shutil.copy2(src_path, input_dir / safe_name)
    return safe_name


def run_stage2_render(
    shot_dir: Path,
    stage2_cfg: Dict[str, object],
    *,
    dry_run: bool = False,
    open_output: bool = True,
) -> Dict[str, Path]:
    """
    Prepare 24fps 17k+5 control video from Stage 1 depth/pose, build pi-H3 + Fun ControlNet
    Union 2.0 workflow (+ optional SeedVR2 3B 1080p), execute via ComfyUI, and save `.mp4`.
    """
    shot_cfg = load_shot_config(shot_dir)
    stage1_dir = shot_dir / "stage1"
    stage2_dir = shot_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)

    depth_mp4 = stage1_dir / "depth.mp4"
    pose_mp4 = stage1_dir / "pose.mp4"
    if not depth_mp4.is_file() and not pose_mp4.is_file():
        raise FileNotFoundError(
            f"找不到 Stage 1 導軌影片 ({depth_mp4} 或 {pose_mp4})，請先執行 ./stage1-shoot.sh --shot {shot_dir.name}"
        )

    width, height = align_h3_size(int(stage2_cfg.get("width", 672)), int(stage2_cfg.get("height", 384)))
    raw_seg_frames = stage2_cfg.get("segment_frames")
    if isinstance(raw_seg_frames, list) and raw_seg_frames:
        seg_frame_counts = [align_h3_frames(int(f)) for f in raw_seg_frames]
    elif stage2_cfg.get("seconds"):
        seg_frame_counts = split_h3_segments(float(stage2_cfg["seconds"]))
    else:
        seg_frame_counts = [align_h3_frames(int(stage2_cfg.get("num_frames", 73)))]

    total_frames = sum(seg_frame_counts)
    steps = int(stage2_cfg.get("steps", 4))
    seed = int(stage2_cfg.get("seed", random.randint(1, 2**31 - 1)))
    control_mode = str(stage2_cfg.get("control_mode", "depth"))
    control_strength = float(stage2_cfg.get("control_strength", 0.80))
    control_end_percent = float(stage2_cfg.get("control_end_percent", 0.90))
    upscale = bool(stage2_cfg.get("upscale_1080p", False))
    prompt = str(stage2_cfg.get("prompt", ""))
    raw_seg_prompts = stage2_cfg.get("segment_prompts")
    if isinstance(raw_seg_prompts, list) and len(raw_seg_prompts) == len(seg_frame_counts):
        seg_prompts = [str(p) for p in raw_seg_prompts]
    else:
        seg_prompts = [prompt] * len(seg_frame_counts)

    # Prepare full control guide video & slice seamlessly per segment
    full_control_path = prepare_control_video(
        depth_mp4 if depth_mp4.is_file() else None,
        pose_mp4 if pose_mp4.is_file() else None,
        control_mode,
        stage2_dir / f"h3_control_{control_mode.replace('+', '_')}_{total_frames}f.mp4",
        target_frames=total_frames,
        fps=H3_FPS,
    )
    if len(seg_frame_counts) > 1:
        seg_control_paths = slice_control_video_segments(
            full_control_path, seg_frame_counts, stage2_dir / "segments", fps=H3_FPS
        )
    else:
        seg_control_paths = [full_control_path]

    run_tag = f"s2h3_{shot_dir.name}_{int(time.time())}"
    first_frame_override = str(stage2_cfg.get("first_frame_image") or "").strip()
    initial_first_frame = None
    if first_frame_override and Path(first_frame_override).is_file():
        initial_first_frame = stage_into_comfy_input(Path(first_frame_override), run_tag)

    # Save segment 1 workflow JSON for inspection / dry-run
    seg1_ctrl_comfy = stage_into_comfy_input(seg_control_paths[0], f"{run_tag}_s01")
    seg1_workflow = build_pih3_control_workflow(
        prompt=seg_prompts[0],
        control_video_name=seg1_ctrl_comfy,
        width=width,
        height=height,
        length_frames=seg_frame_counts[0],
        steps=steps,
        seed=seed,
        control_strength=control_strength,
        control_end_percent=control_end_percent,
        first_frame_image=initial_first_frame,
        upscale_with_seedvr2=upscale,
        target_short_edge=1080,
        target_max_edge=1920,
        filename_prefix=f"stage2/{shot_dir.name}_pih3_seg01",
    )

    workflow_path = stage2_dir / "workflow_pih3_control.json"
    workflow_path.write_text(json.dumps(seg1_workflow, ensure_ascii=False, indent=2), encoding="utf-8")

    stage2_cfg_path = stage2_dir / "stage2_config.json"
    stage2_cfg["engine"] = "pi-h3+fun-controlnet-2.0"
    stage2_cfg["generated_at"] = datetime.now().isoformat(timespec="seconds")
    stage2_cfg["width"] = width
    stage2_cfg["height"] = height
    stage2_cfg["num_frames"] = total_frames
    stage2_cfg["segment_frames"] = seg_frame_counts
    stage2_cfg["segment_prompts"] = seg_prompts
    stage2_cfg["fps"] = H3_FPS
    stage2_cfg["steps"] = steps
    stage2_cfg["seed"] = seed
    stage2_cfg["workflow_json"] = str(workflow_path.relative_to(ROOT_DIR))
    stage2_cfg_path.write_text(json.dumps(stage2_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also persist human-readable prompt into prompts/ for easy reuse in gen-pi-h3.sh / future shots
    prompts_dir = ROOT_DIR / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    prompt_txt_path = prompts_dir / f"prompt_pih3_{shot_dir.name}.txt"
    if len(seg_prompts) == 1:
        prompt_txt_path.write_text(seg_prompts[0].strip() + "\n", encoding="utf-8")
    else:
        blocks = [f"[Segment {i}/{len(seg_prompts)}]\n{sp.strip()}" for i, sp in enumerate(seg_prompts, start=1)]
        prompt_txt_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

    shot_cfg["stage2"] = {
        "engine": "pi-h3+fun-controlnet-2.0",
        "control_mode": control_mode,
        "steps": steps,
        "segments": len(seg_frame_counts),
        "total_frames": total_frames,
        "upscale_1080p": upscale,
        "config_path": str(stage2_cfg_path.relative_to(ROOT_DIR)),
    }
    save_shot_config(shot_dir, shot_cfg)

    results: Dict[str, Path] = {
        "workflow": workflow_path,
        "config": stage2_cfg_path,
        "control_video": full_control_path,
    }

    if dry_run:
        print(
            f"🧪 [Dry Run] Stage 2 pi-H3 + Fun ControlNet 2.0 工作流已產生 "
            f"({len(seg_frame_counts)} 段 / 共 {total_frames} frames ≈ {total_frames / H3_FPS:.1f}s):"
        )
        print(f"   • Workflow JSON : {workflow_path}")
        print(f"   • Control Guide : {full_control_path}")
        return results

    ensure_stage2_models(steps=steps, upscale_with_seedvr2=upscale)

    proc = start_comfy_server_via_cli()
    rendered_segments: List[Path] = []
    next_first_frame = initial_first_frame
    total_segs = len(seg_frame_counts)
    try:
        for seg_idx, (seg_len, seg_ctrl_path, seg_prompt) in enumerate(
            zip(seg_frame_counts, seg_control_paths, seg_prompts), start=1
        ):
            comfy_ctrl = seg1_ctrl_comfy if seg_idx == 1 else stage_into_comfy_input(seg_ctrl_path, f"{run_tag}_s{seg_idx:02d}")
            wf = (
                seg1_workflow
                if seg_idx == 1
                else build_pih3_control_workflow(
                    prompt=seg_prompt,
                    control_video_name=comfy_ctrl,
                    width=width,
                    height=height,
                    length_frames=seg_len,
                    steps=steps,
                    seed=seed + seg_idx - 1,
                    control_strength=control_strength,
                    control_end_percent=control_end_percent,
                    first_frame_image=next_first_frame,
                    upscale_with_seedvr2=upscale,
                    target_short_edge=1080,
                    target_max_edge=1920,
                    filename_prefix=f"stage2/{shot_dir.name}_pih3_seg{seg_idx:02d}",
                )
            )
            print(
                f"\n🎬 [Stage 2 · pi-H3 + ControlNet] 段落 [{seg_idx}/{total_segs}] "
                f"({width}x{height} | {seg_len} frames ≈ {seg_len / H3_FPS:.1f}s @ 24fps | "
                f"{steps} steps | control={control_mode}@{control_strength:.2f} | first_frame={next_first_frame or 'none'})..."
            )
            seg_out = execute_workflow_with_progress(wf, segment_idx=seg_idx, total_segments=total_segs)
            rendered_segments.append(seg_out)

            if seg_idx < total_segs:
                cont_name = f"{run_tag}_cont_after_seg{seg_idx:02d}.png"
                extract_last_frame(seg_out, COMFY_DIR / "input" / cont_name)
                next_first_frame = cont_name
    finally:
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

    suffix = "_1080p" if upscale else ""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dur_tag = f"{int(round(total_frames / H3_FPS))}s"
    final_mp4 = stage2_dir / f"final_pih3_{dur_tag}{suffix}_{ts}.mp4"
    if len(rendered_segments) == 1:
        shutil.copy2(rendered_segments[0], final_mp4)
    else:
        concatenate_segments(rendered_segments, final_mp4)

    latest_mp4 = stage2_dir / "latest.mp4"
    shutil.copy2(final_mp4, latest_mp4)

    results["mp4"] = final_mp4
    results["latest_mp4"] = latest_mp4

    print("\n========================================================")
    print(f"🎉 Stage 2 pi-H3 寫實成片完成（{total_frames / H3_FPS:.1f} 秒 · 含原生立體聲音訊）！")
    print(f"   • 最終成片 : {final_mp4}")
    print(f"   • 最新連結 : {latest_mp4}")
    print(f"   • 導軌影片 : {full_control_path}")
    print("========================================================")

    if open_output and sys.platform == "darwin" and final_mp4.is_file():
        try:
            subprocess.Popen(["open", str(final_mp4)])
        except Exception:
            pass

    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 Interactive AI Photorealistic Renderer (MiniMax pi-H3 + Fun ControlNet Union 2.0 + SeedVR2)."
    )
    parser.add_argument("--shot", default=None, help="Shot name under shots/ (built by stage1-shoot.sh)")
    parser.add_argument("--scene-detail", default=None, help="Fine scene detail prompt (materials, weather, atmosphere)")
    parser.add_argument(
        "--lighting",
        choices=[k for k, _ in LIGHTING_PRESETS],
        default=None,
        help="Lighting & time-of-day preset",
    )
    parser.add_argument(
        "--lens",
        choices=[k for k, _ in LENS_PRESETS],
        default=None,
        help="Camera lens & color look preset",
    )
    parser.add_argument(
        "--char-detail",
        action="append",
        default=[],
        help="Fine appearance detail for each character (repeatable in character order)",
    )
    parser.add_argument("--prompt", default="", help="Optional extra director prompt added to all segments")
    parser.add_argument(
        "--segment-prompt",
        action="append",
        default=[],
        help="Optional per-segment story beat prompt (repeatable for segment 1, segment 2, ...)",
    )
    parser.add_argument("--audio", default="", help="Ambient sound / dialogue description for pi-H3 stereo audio")
    parser.add_argument("--first-frame", default=None, help="Optional first-frame image path to anchor shot start")
    parser.add_argument("--control-mode", choices=list(CONTROL_MODES), default=None, help="Control guide mode")
    parser.add_argument("--strength", type=float, default=None, help="ControlNet strength (default: 0.80)")
    parser.add_argument("--end-percent", type=float, default=0.90, help="ControlNet release percent (default: 0.90)")
    parser.add_argument("--size", default=None, help="Output resolution WxH (multiple of 32, default: 672x384)")
    parser.add_argument("--seconds", type=float, default=None, help="Target total duration in seconds (auto-splits >5.2s into seamless segments)")
    parser.add_argument("--frames", type=int, default=None, help="Single-segment frame count at 24fps (snapped to 17k+5, default: 73)")
    parser.add_argument("--steps", type=int, choices=list(PI_H3_STEPS), default=4, help="pi-H3 steps (default: 4)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--upscale-1080p", action="store_true", help="Enable SeedVR2 3B 1080p cinema upscaling")
    parser.add_argument("--check-models", action="store_true", help="Check Stage 2 model readiness and exit")
    parser.add_argument("--download-models", action="store_true", help="Download Stage 2 models and exit")
    parser.add_argument("--dry-run", action="store_true", help="Build workflow & control guide without starting ComfyUI")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open final MP4")
    return parser.parse_args(argv)


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.check_models:
        print_status(steps=args.steps, upscale=args.upscale_1080p)
        return 0

    if args.download_models:
        ensure_stage2_models(steps=args.steps, upscale_with_seedvr2=args.upscale_1080p)
        return 0

    interactive = args.shot is None and args.scene_detail is None and args.size is None

    print("\n========================================================")
    print("✨ Stage 2 — MiniMax pi-H3 + Fun ControlNet 2.0 寫實成片引擎")
    print("   吃進 Stage 1 景深/骨架導軌與場景人物動作 → 4步電影級寫實 + 立體聲")
    print("========================================================")

    # 1. Pick Shot
    if args.shot:
        shot_dir = SHOTS_DIR / args.shot
        if not shot_dir.is_dir():
            raise FileNotFoundError(f"找不到分鏡目錄: {shot_dir}")
    else:
        shot_dir = _pick_shot_interactive()

    shot_cfg = load_shot_config(shot_dir)
    scene_info = shot_cfg.get("scene", {})
    chars_info = shot_cfg.get("characters", [])
    props_info = shot_cfg.get("props", [])
    cam_preset = shot_cfg.get("camera", {}).get("preset", "dolly_in")

    print(f"\n🎞️  已載入分鏡: {shot_dir.name}")
    print(f"   • 場景資產: {scene_info.get('name', '-')} ({scene_info.get('description', '')})")
    print(f"   • 人物數量: {len(chars_info)} 位 | 道具數量: {len(props_info)} 件 | 運鏡: {cam_preset}")

    lighting_map = dict(LIGHTING_PRESETS)
    lens_map = dict(LENS_PRESETS)

    # 2. Scene fine details & audio atmosphere
    if interactive:
        print("\n--- [1/4] 場景細節、光影與環境音效 (細化 Stage 1 場景) ---")
        lighting_key = _prompt_choice("選擇光影與時段氛圍：", LIGHTING_PRESETS, default_idx=0)
        scene_detail = _prompt_text(
            "補充場景材質/建築/天氣/氛圍細節 (例：石板廣場反光、古典建築立面、微風吹拂樹葉)",
            default="rich realistic architectural textures, subtle depth atmosphere, natural reflections",
        )
        audio_desc = _prompt_text(
            "環境音效或對白氛圍 (pi-H3 會同步生成立體聲，例：柔和腳步聲、微風與城市環境音)",
            default="natural outdoor ambient sound, subtle footsteps on stone pavement, gentle breeze",
        )
    else:
        lighting_key = args.lighting or "golden_hour"
        scene_detail = args.scene_detail or "rich realistic architectural textures, natural reflections"
        audio_desc = args.audio or "natural ambient sound matching the environment, soft footsteps"

    lighting_desc = lighting_map[lighting_key]

    # 3. Per-character fine details
    char_details: List[Dict[str, str]] = []
    if interactive and chars_info:
        print("\n--- [2/4] 各人物細部外觀、服裝與神態設定 ---")
    for idx, ch in enumerate(chars_info):
        cname = ch.get("name", f"char_{idx + 1}")
        base_desc = ch.get("description", "")
        action = ch.get("action", "")
        if interactive:
            print(f"\n  👤 人物 #{idx + 1} [{cname}] (Stage 1: {base_desc or '白模人物'} | 動作: {action})")
            fine = _prompt_text(
                f"補充人物 #{idx + 1} 的臉部/表情/服裝材質/髮型細節",
                default="natural skin texture, detailed realistic clothing fabric, lifelike facial expression",
            )
        else:
            fine = (
                args.char_detail[idx]
                if idx < len(args.char_detail)
                else "natural skin texture, detailed realistic clothing fabric, lifelike expression"
            )
        char_details.append({
            "name": cname,
            "base_desc": base_desc,
            "fine_detail": fine,
            "action": action,
        })

    # 4. Cinematography, extra prompt, ControlNet & Output specs
    if interactive:
        print("\n--- [3/4] 攝影機鏡頭質感與自由補充 Prompt ---")
        lens_key = _prompt_choice("選擇鏡頭焦段與電影質感：", LENS_PRESETS, default_idx=0)
        extra_prompt = _prompt_text("額外想補充的導演指令/畫面細節 (Enter 跳過)", default="")

        print("\n--- [4/4] Fun ControlNet 2.0 導軌與 pi-H3 成片設定 ---")
        control_mode = _prompt_choice(
            "選擇 Stage 1 導軌控制模式：",
            [
                ("depth", "景深鎖定（推薦，最貼合場景建築與鏡頭推進，服裝人物最自然）"),
                ("depth+pose", "景深 + 骨架雙重鎖定（人物四肢動作最精準）"),
                ("pose", "純骨架鎖定（人物走位精準、場景細節最自由）"),
            ],
            default_idx=0,
        )
        strength_str = _prompt_text("ControlNet 導軌強度 [0.5 ~ 1.0，預設 0.80]", default="0.80")
        try:
            strength = max(0.3, min(1.2, float(strength_str)))
        except ValueError:
            strength = 0.80

        size_key = _prompt_choice("選擇生成解析度 (32 倍數)：", SIZE_PRESETS, default_idx=0)
        width, height = _parse_size(size_key)

        dur_str = _prompt_choice("選擇影片總長度 (24fps，超過 10 秒自動以 10 秒為單位無縫分段)：", DURATION_PRESETS, default_idx=0)
        seg_frames = split_h3_segments(float(dur_str))
        num_frames = sum(seg_frames)

        seg_beats: List[str] = []
        if len(seg_frames) > 1:
            print(f"\n🎞️  本次將分為 {len(seg_frames)} 段無縫生成（每段會自動偵測該段畫面內實際出現的人物）。")
            if _prompt_yes_no("是否要為每一段補充不同的劇情變化？（Enter 跳過則完全交由 Stage 1 走位自動推導）", default=False):
                t_acc = 0.0
                for si, sf in enumerate(seg_frames, start=1):
                    t_end = t_acc + sf / H3_FPS
                    beat = _prompt_text(f"第 {si}/{len(seg_frames)} 段 ({t_acc:.1f}s ~ {t_end:.1f}s) 劇情補充", default="")
                    seg_beats.append(beat)
                    t_acc = t_end

        steps_str = _prompt_choice(
            "選擇 pi-H3 採樣步數：",
            [("4", "4 步高品質電影寫實 (推薦)"), ("2", "2 步極速草稿")],
            default_idx=0,
        )
        steps = int(steps_str)

        first_frame_path = None
        if _prompt_yes_no("是否額外指定一張首幀圖 (first_frame) 鎖定開頭畫面？", default=False):
            picked = _pick_image_optional("選擇首幀錨定圖")
            if picked:
                first_frame_path = str(picked)

        upscale_1080p = _prompt_yes_no("成片後是否自動串接現有 SeedVR2 3B 放大至 1080p？", default=False)
    else:
        lens_key = args.lens or "35mm_cinema"
        extra_prompt = args.prompt or ""
        control_mode = args.control_mode or "depth"
        strength = float(args.strength if args.strength is not None else 0.80)
        width, height = _parse_size(args.size) if args.size else (672, 384)
        if args.seconds is not None:
            seg_frames = split_h3_segments(float(args.seconds))
            num_frames = sum(seg_frames)
        else:
            seg_frames = [align_h3_frames(args.frames if args.frames is not None else 73)]
            num_frames = seg_frames[0]
        seg_beats = list(args.segment_prompt or [])
        steps = int(args.steps)
        first_frame_path = str(Path(args.first_frame).expanduser().resolve()) if args.first_frame else None
        upscale_1080p = bool(args.upscale_1080p)

    lens_desc = lens_map[lens_key]
    prop_names = [p.get("name", "") for p in props_info if p.get("name")]

    # Automatically analyze Stage 1's pose_tracks.json per segment so each segment ONLY
    # describes characters actually on screen with exact left/center/right spatial mapping!
    pose_tracks_path = shot_dir / "stage1" / "pose_tracks.json"
    has_tracks = pose_tracks_path.is_file()
    seg_blockings = analyze_segment_blocking(pose_tracks_path, seg_frames) if has_tracks else [None] * len(seg_frames)

    seg_prompts: List[str] = []
    for si in range(len(seg_frames)):
        beat = seg_beats[si] if si < len(seg_beats) else ""
        sp = compose_stage2_prompt(
            scene_base_desc=scene_info.get("description", ""),
            scene_detail=scene_detail,
            lighting_desc=lighting_desc,
            character_details=char_details,
            prop_names=prop_names,
            camera_preset=cam_preset,
            lens_desc=lens_desc,
            audio_desc=audio_desc,
            user_extra_prompt=extra_prompt,
            segment_blocking=seg_blockings[si],
            seg_idx=si + 1,
            total_segs=len(seg_frames),
            segment_beat=beat,
        )
        seg_prompts.append(sp)

    final_prompt = seg_prompts[0]
    print(f"\n📝 組合完成的 Stage 2 pi-H3 寫實提示詞（共 {len(seg_prompts)} 段，已套用逐段角色空間對應）：")
    for si, sp in enumerate(seg_prompts, start=1):
        print(f"   [段落 {si}/{len(seg_prompts)}] {sp}\n")

    _ready, missing = check_stage2_models(steps=steps, upscale_with_seedvr2=upscale_1080p)
    if missing and not args.dry_run:
        print(f"📦 本次需要下載 {len(missing)} 個模型檔案（免審核開源權重，下載後永久重用）：")
        for m in missing:
            print(f"   • {m.title} ({m.approx_size})")
        if interactive and not _prompt_yes_no("是否立即下載並開始渲染？", default=True):
            print("已取消。")
            return 0

    stage2_cfg: Dict[str, object] = {
        "shot": shot_dir.name,
        "control_mode": control_mode,
        "control_strength": strength,
        "control_end_percent": float(args.end_percent),
        "lighting": lighting_key,
        "lens": lens_key,
        "scene_detail": scene_detail,
        "audio_desc": audio_desc,
        "extra_prompt": extra_prompt,
        "segment_beats": seg_beats,
        "characters": char_details,
        "first_frame_image": first_frame_path or "",
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "segment_frames": seg_frames,
        "steps": steps,
        "upscale_1080p": upscale_1080p,
        "prompt": final_prompt,
        "segment_prompts": seg_prompts,
        "seed": args.seed if args.seed is not None else random.randint(1, 2**31 - 1),
    }

    run_stage2_render(
        shot_dir,
        stage2_cfg,
        dry_run=args.dry_run,
        open_output=not args.no_open,
    )
    return 0


if __name__ == "__main__":
    sys.exit(run_cli())
