#!/usr/bin/env python3
"""
Stage 2 Interactive Photorealistic Video Renderer (`stage2-render.sh`):
Same interactive flow as `stage1-shoot.sh`, asking the user for finer detail refinements:
  1. Pick a shot from `shots/` (built by `stage1-shoot.sh`) — automatically links reusable
     scene, character, and prop assets (`ref.png` + descriptions) and Stage 1 guides.
  2. Refine **Scene fine details**: lighting/time of day, weather/atmosphere, surface materials,
     and optional scene reference photo override.
  3. Refine **each Character's fine details**: face/expression, hair/outfit textures, interaction,
     and optional per-character reference photo override.
  4. Choose **Cinematography & Lens** look, **Control Mode** (`depth+pose` / `depth` / `pose`),
     **Model Tier** (`fast` Wan 2.1 VACE 1.3B FP16 vs `quality` Wan 2.1 VACE 14B Q4_K_M),
     and optional **SeedVR2 3B 1080p Upscale**.
  5. Execute via existing local ComfyUI server (`WanVaceToVideo` + optional `SeedVR2VideoUpscaler`),
     save final `.mp4` under `shots/<shot>/stage2/`, and automatically open it on macOS.
"""

from __future__ import annotations

import argparse
import json
import os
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

from run_pipeline import COMFY_DIR, execute_workflow_with_progress, start_comfy_server_via_cli
from stage2_assets import check_stage2_models, ensure_stage2_models, print_status
from stage2_workflow import (
    DEFAULT_NEGATIVE_PROMPT,
    align_wan_frames,
    align_wan_size,
    blend_control_videos,
    build_vace_workflow,
    compose_reference_collage,
)
from studio_assets import (
    ASSETS_DIR,
    SHOTS_DIR,
    list_shots,
    load_shot_config,
    save_shot_config,
)

LIGHTING_PRESETS: List[Tuple[str, str]] = [
    ("natural_daylight", "natural cinematic daylight, soft bounced shadows, realistic atmospheric perspective"),
    ("golden_hour", "warm golden hour late afternoon sunlight, long soft shadows, subtle rim light, natural film bloom"),
    ("overcast_moody", "cinematic overcast natural lighting, soft diffused sky light, crisp realistic reflections"),
    ("neon_night_rain", "atmospheric night scene after light rain, glowing neon and streetlamp reflections on wet pavement"),
    ("indoor_warm", "warm practical indoor lighting, soft window key light, subtle depth haze"),
]

LENS_PRESETS: List[Tuple[str, str]] = [
    ("35mm_cinema", "shot on 35mm cinema lens, photorealistic live-action footage, natural film grain, shallow depth of field"),
    ("50mm_natural", "shot on 50mm prime lens, authentic documentary realism, crisp focus, natural skin tones"),
    ("85mm_portrait", "shot on 85mm telephoto cinema lens, creamy bokeh background, detailed facial features"),
    ("24mm_wide", "shot on 24mm wide-angle cinema lens, immersive architectural perspective, crisp detail throughout"),
]

CONTROL_MODES = ("depth+pose", "depth", "pose")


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
        print(f"  {i}. {key:18s} — {desc}{mark}")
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
        raw = _prompt_text(f"{prompt_label} (輸入圖片路徑，Enter 維持原參考圖)", default="")
        return Path(raw).expanduser().resolve() if raw else None

    print(f"\n🖼️  {prompt_label} (直接按 Enter 維持原參考圖):")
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
    if p.is_file():
        return p.resolve()
    return None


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
            ["fzf", "--height=45%", "--reverse", "--border", "--prompt=選擇要細化渲染的 Stage 1 分鏡 > "],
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
    if candidate.is_dir():
        return candidate
    return shots[0]


def _resolve_asset_ref(rel_or_abs: str) -> Optional[Path]:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if p.is_file():
        return p.resolve()
    p2 = ROOT_DIR / rel_or_abs
    if p2.is_file():
        return p2.resolve()
    return None


def compose_stage2_prompt(
    scene_base_desc: str,
    scene_detail: str,
    lighting_desc: str,
    character_details: Sequence[Dict[str, str]],
    prop_names: Sequence[str],
    camera_preset: str,
    lens_desc: str,
) -> str:
    """Assemble a rich, cohesive photorealistic cinema prompt from Stage 1 + Stage 2 user details."""
    parts: List[str] = [
        "Photorealistic live-action cinema footage, ultra-detailed natural textures, physically accurate lighting."
    ]

    scene_bits = [b.strip() for b in (scene_base_desc, scene_detail, lighting_desc) if b and b.strip()]
    if scene_bits:
        parts.append("Scene & Environment: " + ", ".join(scene_bits) + ".")

    if character_details:
        char_clauses = []
        for idx, ch in enumerate(character_details, start=1):
            base = ch.get("base_desc", "").strip()
            detail = ch.get("fine_detail", "").strip()
            action = ch.get("action", "").replace("_", " ").strip()
            desc_parts = [x for x in (base, detail) if x]
            action_txt = f" ({action})" if action else ""
            if desc_parts:
                char_clauses.append(f"Character {idx}{action_txt}: {', '.join(desc_parts)}")
        if char_clauses:
            parts.append("Subjects: " + "; ".join(char_clauses) + ".")

    if prop_names:
        parts.append("Props in scene: " + ", ".join(prop_names) + ".")

    cam_clean = (camera_preset or "cinematic").replace("_", " ")
    parts.append(f"Camera & Look: smooth {cam_clean} camera motion, {lens_desc}.")
    return " ".join(parts)


def stage_into_comfy_input(src_path: Path, prefix: str) -> str:
    """Copy a media file into ComfyUI/input/ with a clean unique filename and return its basename."""
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{prefix}_{src_path.name}"
    dst = input_dir / safe_name
    shutil.copy2(src_path, dst)
    return safe_name


def run_stage2_render(
    shot_dir: Path,
    stage2_cfg: Dict[str, object],
    *,
    dry_run: bool = False,
    open_output: bool = True,
) -> Dict[str, Path]:
    """
    Prepare control guide & reference collage, build ComfyUI Wan 2.1 VACE workflow,
    optionally run SeedVR2 3B upscaling, and save final `.mp4` under `shots/<shot>/stage2/`.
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

    width, height = align_wan_size(int(shot_cfg.get("width", 832)), int(shot_cfg.get("height", 480)))
    num_frames = align_wan_frames(int(shot_cfg.get("num_frames", 81)))
    fps = int(shot_cfg.get("fps", 16))

    control_mode = str(stage2_cfg.get("control_mode", "depth+pose"))
    if control_mode == "depth+pose" and depth_mp4.is_file() and pose_mp4.is_file():
        control_video_path = blend_control_videos(
            depth_mp4, pose_mp4, stage2_dir / "control_blend.mp4", fps=fps
        )
    elif control_mode == "pose" and pose_mp4.is_file():
        control_video_path = pose_mp4
    else:
        control_video_path = depth_mp4 if depth_mp4.is_file() else pose_mp4

    # Collect multi-reference images (scene + characters + props) into a single clean collage
    ref_items: List[Tuple[str, Path]] = []
    scene_ref = _resolve_asset_ref(str(stage2_cfg.get("scene_ref_override") or shot_cfg.get("scene", {}).get("ref_image", "")))
    if scene_ref:
        ref_items.append(("scene", scene_ref))

    for ch in stage2_cfg.get("characters", []):
        cref = _resolve_asset_ref(str(ch.get("ref_override") or ch.get("ref_image", "")))
        if cref:
            ref_items.append((ch.get("name", "char"), cref))

    for prop in shot_cfg.get("props", []):
        pref = _resolve_asset_ref(str(prop.get("ref_image", "")))
        if pref:
            ref_items.append((prop.get("name", "prop"), pref))

    collage_path = compose_reference_collage(
        ref_items, stage2_dir / "reference_collage.png", width=width, height=height
    )

    tier = str(stage2_cfg.get("tier", "fast"))
    use_speed_lora = bool(stage2_cfg.get("use_speed_lora", True))
    upscale = bool(stage2_cfg.get("upscale_1080p", False))
    seed = int(stage2_cfg.get("seed", random.randint(1, 2**31 - 1)))
    strength = float(stage2_cfg.get("control_strength", 0.90))
    prompt = str(stage2_cfg["prompt"])
    negative_prompt = str(stage2_cfg.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT))

    # Stage inputs into ComfyUI/input/
    run_tag = f"s2_{shot_dir.name}_{int(time.time())}"
    comfy_control_name = stage_into_comfy_input(control_video_path, run_tag)
    comfy_ref_name = stage_into_comfy_input(collage_path, run_tag) if collage_path else None

    workflow = build_vace_workflow(
        prompt=prompt,
        negative_prompt=negative_prompt,
        control_video_name=comfy_control_name,
        reference_image_name=comfy_ref_name,
        tier=tier,
        width=width,
        height=height,
        length_frames=num_frames,
        fps=fps,
        steps=stage2_cfg.get("steps"),
        cfg=stage2_cfg.get("cfg"),
        strength=strength,
        seed=seed,
        use_speed_lora=use_speed_lora,
        upscale_with_seedvr2=upscale,
        target_short_edge=1080,
        target_max_edge=1920,
        filename_prefix=f"stage2/{shot_dir.name}_{tier}",
    )

    workflow_path = stage2_dir / "workflow_vace.json"
    workflow_path.write_text(json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save Stage 2 config & link back into shot.json
    stage2_cfg_path = stage2_dir / "stage2_config.json"
    stage2_cfg["generated_at"] = datetime.now().isoformat(timespec="seconds")
    stage2_cfg["width"] = width
    stage2_cfg["height"] = height
    stage2_cfg["num_frames"] = num_frames
    stage2_cfg["fps"] = fps
    stage2_cfg["seed"] = seed
    stage2_cfg["workflow_json"] = str(workflow_path.relative_to(ROOT_DIR))
    stage2_cfg_path.write_text(json.dumps(stage2_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    shot_cfg["stage2"] = {
        "tier": tier,
        "control_mode": control_mode,
        "upscale_1080p": upscale,
        "config_path": str(stage2_cfg_path.relative_to(ROOT_DIR)),
    }
    save_shot_config(shot_dir, shot_cfg)

    results: Dict[str, Path] = {
        "workflow": workflow_path,
        "config": stage2_cfg_path,
        "control_video": control_video_path,
    }
    if collage_path:
        results["reference_collage"] = collage_path

    if dry_run:
        print(f"🧪 [Dry Run] Stage 2 工作流與參考拼圖已產生（未啟動 ComfyUI）:")
        print(f"   • Workflow JSON : {workflow_path}")
        print(f"   • Control Guide : {control_video_path}")
        if collage_path:
            print(f"   • Ref Collage   : {collage_path}")
        return results

    # Ensure required Wan 2.1 VACE (+ optional SeedVR2) weights are downloaded
    ensure_stage2_models(tier=tier, use_speed_lora=use_speed_lora, upscale_with_seedvr2=upscale)

    # Start ComfyUI server (or reuse already running one) & run workflow with live tqdm progress
    proc = start_comfy_server_via_cli()
    try:
        print(f"\n🎬 [Stage 2] 開始 AI 寫實重繪 ({tier} tier | {width}x{height} | {num_frames} frames | control={control_mode})...")
        comfy_out_mp4 = execute_workflow_with_progress(workflow, segment_idx=1, total_segments=1)
    finally:
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

    suffix = "_1080p" if upscale else ""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_mp4 = stage2_dir / f"final_{tier}{suffix}_{ts}.mp4"
    shutil.copy2(comfy_out_mp4, final_mp4)
    # Also keep a convenient latest symlink/copy
    latest_mp4 = stage2_dir / "latest.mp4"
    shutil.copy2(comfy_out_mp4, latest_mp4)

    results["mp4"] = final_mp4
    results["latest_mp4"] = latest_mp4

    print("\n========================================================")
    print("🎉 Stage 2 AI 寫實成片完成！")
    print(f"   • 最終成片 : {final_mp4}")
    print(f"   • 最新連結 : {latest_mp4}")
    print(f"   • 參考拼圖 : {collage_path}")
    print("========================================================")

    if open_output and sys.platform == "darwin" and final_mp4.is_file():
        try:
            subprocess.Popen(["open", str(final_mp4)])
        except Exception:
            pass

    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 Interactive AI Photorealistic Video Renderer (Wan 2.1 VACE + optional SeedVR2)."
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
    parser.add_argument("--control-mode", choices=list(CONTROL_MODES), default=None, help="Control guide video mode")
    parser.add_argument("--strength", type=float, default=None, help="VACE control strength (default: 0.90)")
    parser.add_argument("--tier", choices=["fast", "quality"], default=None, help="fast=1.3B FP16, quality=14B Q4_K_M")
    parser.add_argument("--steps", type=int, default=None, help="Override sampling steps")
    parser.add_argument("--cfg", type=float, default=None, help="Override CFG scale")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--no-speed-lora", action="store_true", help="Disable CausVid/Lightx2v speed LoRA")
    parser.add_argument("--upscale-1080p", action="store_true", help="Enable SeedVR2 3B 1080p cinema upscaling")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--check-models", action="store_true", help="Check Stage 2 model readiness and exit")
    parser.add_argument("--download-models", action="store_true", help="Download Stage 2 models for chosen tier and exit")
    parser.add_argument("--dry-run", action="store_true", help="Build workflow & collage without starting ComfyUI")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open final MP4")
    return parser.parse_args(argv)


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.check_models:
        t = args.tier or "fast"
        print_status(t, upscale=args.upscale_1080p)
        return 0

    if args.download_models:
        t = args.tier or "fast"
        ensure_stage2_models(tier=t, use_speed_lora=not args.no_speed_lora, upscale_with_seedvr2=args.upscale_1080p)
        return 0

    interactive = args.shot is None and args.scene_detail is None and args.tier is None

    print("\n========================================================")
    print("✨ Stage 2 — AI 寫實細化與成片引擎 (stage2-render)")
    print("   沿用 Stage 1 景深/骨架導軌與可重用參考圖 → Wan 2.1 VACE + SeedVR2")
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

    # 2. Scene fine details (mirrors Stage 1, with finer realism controls)
    lighting_map = dict(LIGHTING_PRESETS)
    lens_map = dict(LENS_PRESETS)
    scene_ref_override: Optional[str] = None

    if interactive:
        print("\n--- [1/4] 場景細節與光影設定 (細化 Stage 1 場景) ---")
        lighting_key = _prompt_choice("選擇光影與時段氛圍：", LIGHTING_PRESETS, default_idx=1)
        scene_detail = _prompt_text(
            "補充場景材質/建築/天氣/氛圍細節 (例：濕潤石板路反光、玻璃帷幕、柔和散景行人)",
            default="rich realistic architectural materials, subtle depth atmosphere, natural reflections",
        )
        if _prompt_yes_no("是否更換或額外指定一張場景參考圖？（預設沿用 Stage 1 場景圖）", default=False):
            picked = _pick_image_optional("選擇新的場景參考圖")
            if picked:
                scene_ref_override = str(picked)
    else:
        lighting_key = args.lighting or "golden_hour"
        scene_detail = args.scene_detail or "rich realistic architectural materials, subtle depth atmosphere"

    lighting_desc = lighting_map[lighting_key]

    # 3. Per-character fine details (mirrors Stage 1 character loop, with finer realism controls)
    char_details: List[Dict[str, str]] = []
    if interactive and chars_info:
        print("\n--- [2/4] 各人物細部外觀與神態設定 ---")
    for idx, ch in enumerate(chars_info):
        cname = ch.get("name", f"char_{idx + 1}")
        base_desc = ch.get("description", "")
        action = ch.get("action", "")
        ref_img = ch.get("ref_image", "")
        ref_override = ""

        if interactive:
            print(f"\n  👤 人物 #{idx + 1} [{cname}] (Stage 1: {base_desc or '白模人物'} | 動作: {action})")
            fine = _prompt_text(
                f"補充人物 #{idx + 1} 的臉部/表情/服裝材質/髮型細節",
                default="natural skin texture, detailed realistic clothing fabric, lifelike facial expression and gaze",
            )
            if _prompt_yes_no(f"是否更換人物 #{idx + 1} 的參考圖？（預設沿用 {Path(ref_img).name if ref_img else '無'}）", default=False):
                picked = _pick_image_optional(f"選擇人物 #{idx + 1} 的參考圖")
                if picked:
                    ref_override = str(picked)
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
            "ref_image": ref_img,
            "ref_override": ref_override,
        })

    # 4. Cinematography, Control Mode, Quality Tier & SeedVR2 Upscale
    if interactive:
        print("\n--- [3/4] 攝影機鏡頭質感 ---")
        lens_key = _prompt_choice("選擇鏡頭焦段與成片質感：", LENS_PRESETS, default_idx=0)

        print("\n--- [4/4] 控制引導與畫質速度設定 (Mac M4 Max 最佳化) ---")
        control_mode = _prompt_choice(
            "選擇 Stage 1 導軌控制模式：",
            [
                ("depth+pose", "景深 + 骨架雙重鎖定（推薦，場景運鏡與人物四肢都最穩）"),
                ("depth", "純景深鎖定（場景透視與鏡頭推進最自然）"),
                ("pose", "純骨架鎖定（人物動作準確、背景由參考圖自由發揮）"),
            ],
            default_idx=0,
        )
        strength_str = _prompt_text("導軌控制強度 [0.5 ~ 1.0，預設 0.82]", default="0.82")
        try:
            strength = max(0.3, min(1.2, float(strength_str)))
        except ValueError:
            strength = 0.82

        tier = _prompt_choice(
            "選擇 AI 寫實重繪模型檔位：",
            [
                ("fast", "Wan 2.1 VACE 1.3B FP16 + CausVid 加速 LoRA（最快預覽細化，8 步）"),
                ("quality", "Wan 2.1 VACE 14B Q4_K_M GGUF + Lightx2v 4-6 步蒸餾（電影級高寫實）"),
            ],
            default_idx=0,
        )
        upscale_1080p = _prompt_yes_no("成片後是否自動串接現有 SeedVR2 3B 放大至 1080p？", default=False)
    else:
        lens_key = args.lens or "35mm_cinema"
        control_mode = args.control_mode or "depth+pose"
        strength = float(args.strength if args.strength is not None else 0.82)
        tier = args.tier or "fast"
        upscale_1080p = bool(args.upscale_1080p)

    lens_desc = lens_map[lens_key]
    prop_names = [p.get("name", "") for p in props_info if p.get("name")]

    final_prompt = compose_stage2_prompt(
        scene_base_desc=scene_info.get("description", ""),
        scene_detail=scene_detail,
        lighting_desc=lighting_desc,
        character_details=char_details,
        prop_names=prop_names,
        camera_preset=cam_preset,
        lens_desc=lens_desc,
    )

    print("\n📝 組合完成的 Stage 2 寫實提示詞：")
    print(f"   {final_prompt}\n")

    # Show missing weights clearly before downloading
    ready, missing = check_stage2_models(
        tier=tier,
        use_speed_lora=not args.no_speed_lora,
        upscale_with_seedvr2=upscale_1080p,
    )
    if missing and not args.dry_run:
        print(f"📦 本次需要下載 {len(missing)} 個 Wan 2.1 VACE 模型檔案（皆為免審核開源權重，下載後永久重用）：")
        for m in missing:
            print(f"   • {m.title} ({m.approx_size})")
        if interactive and not _prompt_yes_no("是否立即下載並開始渲染？", default=True):
            print("已取消。")
            return 0

    stage2_cfg: Dict[str, object] = {
        "shot": shot_dir.name,
        "tier": tier,
        "use_speed_lora": not args.no_speed_lora,
        "control_mode": control_mode,
        "control_strength": strength,
        "lighting": lighting_key,
        "lens": lens_key,
        "scene_detail": scene_detail,
        "scene_ref_override": scene_ref_override or "",
        "characters": char_details,
        "upscale_1080p": upscale_1080p,
        "prompt": final_prompt,
        "negative_prompt": args.negative_prompt,
        "steps": args.steps,
        "cfg": args.cfg,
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
