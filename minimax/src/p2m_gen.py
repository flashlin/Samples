#!/usr/bin/env python3
"""
Interactive & CLI Photo-to-3D-Model generator (`./gen-p2m.sh`).

Flow:
  1. Select a photo from `images/` via `fzf` (or `--image <path>`).
  2. Choose 3D reconstruction engine:
       - `trellis2`  (Default ⭐) : Microsoft TRELLIS.2-4B (Mac MLX -> high-detail PBR `.glb`)
       - `hunyuan3d` (Backup)     : Tencent Hunyuan3D-2.1 (Mac MLX -> watertight PBR `.glb`)
       - `body`      (Human Rig)  : Meta SAM 3D Body (MHR human pose + Blender Armature `.glb`/`.blend`)
  3. Enter a text prompt describing the target object/person in the photo
     (segmented by ungated GroundingDINO + SAM 2.1; press Enter to auto-extract foreground via `rembg`;
     or pass `--mask-backend sam3` if Meta SAM 3 is approved).
  4. Generate 3D asset into `outputs/p2m_<mode>_<stem>_<timestamp>/`.
  5. Optionally save a clean studio-lit `.blend` scene and/or open directly in Blender.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from p2m_assets import ROOT_DIR, ensure_p2m_assets
from p2m_blender import (
    create_objects_blend,
    find_blender,
    open_in_blender,
    open_preview_image,
    render_preview_sheet,
)
from p2m_body import run_sam3d_body
from p2m_hunyuan3d import run_hunyuan3d
from p2m_segment import segment_image
from p2m_trellis2 import run_trellis2
from studio_assets import save_asset_pack

IMAGES_DIR = ROOT_DIR / "images"
OUTPUTS_DIR = ROOT_DIR / "outputs"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")

MODE_LABELS = {
    "trellis2": "TRELLIS.2-4B (推薦 · Mac MLX · 乾淨平滑白模 .glb，速度最快)",
    "hunyuan3d": "Hunyuan3D-2.1 (備用 · Mac MLX · 水密 .glb)",
    "body": "SAM 3D Body (人體骨架 · MHR 姿態 + Blender Armature .glb / .blend)",
}

BLENDER_ACTION_LABELS = {
    "none": "僅輸出檔案到 outputs/（稍後自行在 Blender 匯入）",
    "save_blend": "輸出 .glb 並自動建立 scene.blend",
    "open": "輸出 .glb、建立 scene.blend 並立即用 Blender 開啟",
}


def fzf_pick(options: List[str], prompt: str) -> str:
    if shutil.which("fzf") is None:
        print(f"\n{prompt}")
        for idx, opt in enumerate(options, start=1):
            print(f"  [{idx}] {opt}")
        while True:
            raw = input(f"請選擇 (1-{len(options)}) [1]: ").strip() or "1"
            if raw.isdigit() and 1 <= int(raw) <= len(options):
                return options[int(raw) - 1]
            print(f"請輸入 1 到 {len(options)} 之間的數字。")

    result = subprocess.run(
        ["fzf", f"--prompt={prompt} ", "--height=40%", "--reverse", "--no-multi"],
        input="\n".join(options),
        stdout=subprocess.PIPE,
        text=True,
    )
    choice = result.stdout.strip()
    if result.returncode != 0 or not choice:
        raise SystemExit("已取消操作。")
    return choice


def list_images(images_dir: Path = IMAGES_DIR) -> List[Path]:
    if not images_dir.exists():
        return []
    return sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".")
    )


def select_image(cli_image: Optional[str], images_dir: Path = IMAGES_DIR) -> Path:
    if cli_image:
        p = Path(cli_image).expanduser()
        if not p.is_file():
            candidate = images_dir / cli_image
            if candidate.is_file():
                p = candidate
            else:
                raise SystemExit(f"❌ 找不到圖片檔案：{cli_image}")
        return p.resolve()

    images = list_images(images_dir)
    if not images:
        raise SystemExit(
            f"❌ {images_dir} 中沒有可用圖片。請放入 .png / .jpg / .webp 照片後再執行 ./gen-p2m.sh。"
        )
    names = [p.name for p in images]
    picked = fzf_pick(names, "選擇照片 (images/)>")
    return (images_dir / picked).resolve()


def select_mode(cli_mode: Optional[str]) -> str:
    if cli_mode:
        return cli_mode
    label_to_key = {v: k for k, v in MODE_LABELS.items()}
    picked = fzf_pick(list(MODE_LABELS.values()), "3D 引擎>")
    return label_to_key[picked]


def ask_prompt(cli_prompt: Optional[str], mode: str) -> str:
    if cli_prompt is not None:
        return cli_prompt.strip()
    hint = (
        "例如：character、red backpack、chair、girl on the left（直接按 Enter 則自動去背取主體）"
        if mode != "body"
        else "例如：person、woman in blue dress、man on the right（直接按 Enter 則自動去背取主體）"
    )
    print("\n📝 請輸入提示詞以指定照片中要轉成 3D 的對象（英文通常最準確）")
    print(f"   {hint}")
    try:
        return input("提示詞> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit("已取消操作。")


def select_trellis_resolution(cli_resolution: Optional[str]) -> str:
    if cli_resolution is not None:
        return cli_resolution
    choices = [
        "512  — 推薦白模（512³ 幾何，約 1.5 分鐘，乾淨平滑）",
        "1024 — 高細節白模（1024³ 幾何，約 4 分鐘）",
        "1536 — 極致細節（1536³ 幾何，耗時較長）",
    ]
    picked = fzf_pick(choices, "幾何解析度>")
    return picked.split()[0]


def select_blender_action(
    save_blend_flag: Optional[bool],
    open_blender_flag: Optional[bool],
    non_interactive: bool,
) -> tuple[bool, bool]:
    if save_blend_flag is not None or open_blender_flag is not None or non_interactive:
        do_open = bool(open_blender_flag)
        do_save = bool(save_blend_flag) or do_open
        return do_save, do_open

    if find_blender() is None:
        return False, False

    label_to_key = {v: k for k, v in BLENDER_ACTION_LABELS.items()}
    picked = fzf_pick(list(BLENDER_ACTION_LABELS.values()), "Blender 動作>")
    key = label_to_key[picked]
    if key == "open":
        return True, True
    if key == "save_blend":
        return True, False
    return False, False


def safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return cleaned[:48] or "photo"


def build_output_dir(mode: str, image_path: Path, output_dir: Optional[str] = None) -> Path:
    if output_dir:
        out = Path(output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        return out
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = safe_slug(image_path.stem)
    out = (OUTPUTS_DIR / f"p2m_{mode}_{stem}_{ts}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Photo-to-3D-Model generator (TRELLIS.2-4B MLX / Hunyuan3D-2.1 / SAM 3D Body) for Blender.",
    )
    parser.add_argument("--image", help="Input photo path (default: pick from images/ with fzf)")
    parser.add_argument(
        "--mode",
        choices=["trellis2", "hunyuan3d", "body"],
        help="3D engine: 'trellis2' (default, PBR GLB), 'hunyuan3d' (backup), or 'body' (rigged human)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Text prompt to isolate an object/person in the photo (pass '' for auto foreground rembg)",
    )
    parser.add_argument(
        "--mask-backend",
        choices=["auto", "gdino-sam2", "sam3", "rembg"],
        default="auto",
        help="Segmentation backend (default: auto -> ungated gdino-sam2 if prompt given, else rembg)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Detection confidence threshold for prompt segmentation (default: 0.25)",
    )
    parser.add_argument(
        "--instance-index",
        type=int,
        default=None,
        help="Select specific detected instance index (0 = highest confidence)",
    )
    parser.add_argument(
        "--merge-instances",
        action="store_true",
        help="Merge all detected instances matching the prompt into a single mask",
    )
    parser.add_argument(
        "--resolution",
        choices=["512", "1024", "1536"],
        default=None,
        help="TRELLIS.2 O-Voxel resolution (default: 1024)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Sampling steps (default: 12 for trellis2, 30 for hunyuan3d)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )
    parser.add_argument(
        "--texture-size",
        type=int,
        default=2048,
        choices=[1024, 2048, 4096],
        help="PBR texture atlas resolution for TRELLIS.2 (default: 2048)",
    )
    parser.add_argument(
        "--decimation-target",
        type=int,
        default=40000,
        help="Target face count for clean white-clay mesh export (default: 40000)",
    )
    parser.add_argument(
        "--textured",
        action="store_true",
        help="Enable PBR texture generation (default: off — outputs clean fast white clay model)",
    )
    parser.add_argument(
        "--save-asset",
        default=None,
        help="Save generated model + reference photo to reusable asset library, e.g. 'props/chair' or 'characters/hero1'",
    )
    parser.add_argument(
        "--remesh",
        action="store_true",
        help="Enable watertight remeshing in TRELLIS.2 GLB export",
    )
    parser.add_argument(
        "--alpha-mode",
        choices=["OPAQUE", "auto", "BLEND", "MASK"],
        default="OPAQUE",
        help="glTF alphaMode for TRELLIS.2 material (default: OPAQUE)",
    )
    parser.add_argument(
        "--body-type",
        choices=["full", "body", "hand"],
        default="full",
        help="SAM 3D Body inference mode (default: full)",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip rendering the 4-view studio preview.png via Blender",
    )
    parser.add_argument(
        "--no-open-preview",
        action="store_true",
        help="Do not automatically open preview.png in macOS Preview after generation",
    )
    parser.add_argument(
        "--save-blend",
        action="store_true",
        default=None,
        help="Also create a ready-to-use Blender scene.blend file",
    )
    parser.add_argument(
        "--open-blender",
        action="store_true",
        default=None,
        help="Automatically open the generated 3D scene in Blender after completion",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Custom output directory (default: outputs/p2m_<mode>_<stem>_<timestamp>)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu", "cuda"],
        default="auto",
        help="Torch device for prompt segmentation / SAM 3D Body (default: auto)",
    )
    parser.add_argument(
        "--check-models",
        action="store_true",
        help="Check local model readiness and Hugging Face access, then exit",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download required model weights (default: trellis2 + gdino-sam2) and exit",
    )
    return parser


def required_model_keys(mode: str, prompt: str, mask_backend: str) -> List[str]:
    keys: List[str] = []
    has_prompt = bool(prompt.strip())
    if mask_backend == "sam3":
        keys.append("sam3")
    elif mask_backend == "gdino-sam2" or (mask_backend == "auto" and has_prompt):
        keys.append("gdino-sam2")

    if mode == "trellis2":
        keys.append("trellis2")
    elif mode == "hunyuan3d":
        keys.append("hunyuan3d")
    elif mode == "body":
        keys.append("body")
    return keys


def run_cli(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check_models:
        targets = [args.mode] if args.mode else ["default"]
        ok = ensure_p2m_assets(targets, check_only=True)
        return 0 if ok else 1

    if args.download_only:
        targets = [args.mode] if args.mode else ["default"]
        ok = ensure_p2m_assets(targets)
        return 0 if ok else 1

    non_interactive = args.image is not None and args.mode is not None and args.prompt is not None

    print("========================================================")
    print("🧊 Photo-to-3D Model Generator (TRELLIS.2-4B MLX / Blender)")
    print("========================================================")

    image_path = select_image(args.image)
    mode = select_mode(args.mode)
    prompt = ask_prompt(args.prompt, mode)

    resolution = args.resolution
    if mode == "trellis2" and resolution is None:
        resolution = "1024" if non_interactive else select_trellis_resolution(None)

    save_asset_spec = args.save_asset
    if save_asset_spec is None and not non_interactive:
        save_choice = fzf_pick(
            [
                "不收錄（僅存至 outputs/）",
                "收錄至可重複使用道具庫 (assets/props/)",
                "收錄至可重複使用人物庫 (assets/characters/)",
            ],
            "資產庫收錄>",
        )
        if "props/" in save_choice:
            default_name = safe_slug(prompt or image_path.stem)
            entered = input(f"道具資產名稱 [{default_name}]> ").strip() or default_name
            save_asset_spec = f"props/{entered}"
        elif "characters/" in save_choice:
            default_name = safe_slug(prompt or image_path.stem)
            entered = input(f"人物資產名稱 [{default_name}]> ").strip() or default_name
            save_asset_spec = f"characters/{entered}"

    save_blend, open_blender_flag = select_blender_action(
        args.save_blend,
        args.open_blender,
        non_interactive,
    )

    needed_keys = required_model_keys(mode, prompt, args.mask_backend)
    print(f"\n📦 檢查必要模型權重：{', '.join(needed_keys)}")
    if not ensure_p2m_assets(needed_keys):
        print("❌ 必要模型權重尚未就緒，請依上方提示完成下載或授權後再重試。", file=sys.stderr)
        return 1

    out_dir = build_output_dir(mode, image_path, args.output_dir)
    print("\n--------------------------------------------------------")
    print(f"🖼️  照片    : {image_path}")
    print(f"🎯 引擎    : {MODE_LABELS[mode]}")
    print(f"💬 提示詞  : {prompt or '(空 — 使用 rembg 自動去背主體)'}")
    if mode == "trellis2":
        steps = args.steps or 12
        clay_mode = not args.textured
        mode_desc = "乾淨白模 (免貼圖烘焙)" if clay_mode else f"{args.texture_size}px PBR 貼圖"
        print(
            f"⚙️  設定    : {resolution}³ | {steps} steps | {mode_desc} | "
            f"target={args.decimation_target:,} faces"
        )
    elif mode == "hunyuan3d":
        steps = args.steps or 30
        print(f"⚙️  設定    : {steps} steps | Hunyuan3D-2.1 MLX")
    else:
        steps = 0
        print(f"⚙️  人體模式: {args.body_type}")
    print(f"📁 輸出目錄: {out_dir}")
    print("--------------------------------------------------------\n")

    # Stage 1: Prompt-to-Mask Segmentation
    seg = segment_image(
        image_path,
        prompt,
        out_dir,
        mask_backend=args.mask_backend,
        threshold=args.threshold,
        instance_index=args.instance_index,
        merge_instances=args.merge_instances,
        device=args.device,
    )

    blend_path: Optional[Path] = None
    preview_path: Optional[Path] = None
    extra_meta: dict = {}
    has_blender = find_blender() is not None

    # Stage 2: 3D Reconstruction
    if mode == "trellis2":
        clay_mode = not args.textured
        asset_blend_tmp = (out_dir / "asset.blend") if save_asset_spec else None
        res = run_trellis2(
            seg.extracted_path,
            out_dir,
            resolution=resolution or "512",
            steps=steps,
            seed=args.seed,
            clay_mode=clay_mode,
            decimation_target=args.decimation_target,
            texture_size=args.texture_size,
            remesh=args.remesh,
            alpha_mode=args.alpha_mode,
            asset_name=safe_slug(save_asset_spec.split("/", 1)[-1] if save_asset_spec else image_path.stem),
            asset_blend_path=asset_blend_tmp,
        )
        glb_path = res.glb_path
        if has_blender:
            target_blend = (out_dir / "scene.blend") if save_blend else None
            if not args.no_preview:
                print("📸 [Blender] 渲染 4 視角白模預覽圖 (preview.png)...")
                preview_path = render_preview_sheet(
                    glb_path,
                    out_dir / "preview.png",
                    blend_path=target_blend,
                )
                blend_path = target_blend
            elif target_blend is not None:
                print("🎬 [Blender] 建立帶攝影棚燈光的 scene.blend ...")
                blend_path = create_objects_blend(glb_path, target_blend)
        extra_meta = {
            "glb_path": str(glb_path),
            "clay_mode": res.clay_mode,
            "resolution": res.resolution,
            "steps": res.steps,
            "seed": res.seed,
            "texture_size": res.texture_size,
            "decimation_target": res.decimation_target,
            "num_vertices": res.num_vertices,
            "num_faces": res.num_faces,
            "gen_seconds": round(res.gen_seconds, 2),
            "post_seconds": round(res.post_seconds, 2),
            "elapsed_seconds": round(res.elapsed_seconds, 2),
        }
    elif mode == "hunyuan3d":
        res = run_hunyuan3d(
            seg.extracted_path,
            out_dir,
            steps=steps,
            seed=args.seed,
        )
        glb_path = res.glb_path
        if has_blender:
            target_blend = (out_dir / "scene.blend") if save_blend else None
            if not args.no_preview:
                print("📸 [Blender] 渲染 4 視角 PBR 預覽圖 (preview.png)...")
                preview_path = render_preview_sheet(
                    glb_path,
                    out_dir / "preview.png",
                    blend_path=target_blend,
                )
                blend_path = target_blend
            elif target_blend is not None:
                print("🎬 [Blender] 建立帶燈光的 scene.blend ...")
                blend_path = create_objects_blend(glb_path, target_blend)
        extra_meta = {
            "glb_path": str(glb_path),
            "steps": res.steps,
            "seed": res.seed,
            "elapsed_seconds": round(res.elapsed_seconds, 2),
        }
    else:
        body_res = run_sam3d_body(
            image_path,
            seg.mask,
            seg.bbox_xyxy,
            out_dir,
            inference_type=args.body_type,
            save_blend=save_blend,
            device=args.device,
        )
        glb_path = body_res.glb_path
        blend_path = body_res.blend_path
        if has_blender and not args.no_preview:
            print("📸 [Blender] 渲染 4 視角人體預覽圖 (preview.png)...")
            preview_path = render_preview_sheet(glb_path, out_dir / "preview.png")
        extra_meta = {
            "glb_path": str(glb_path),
            "obj_path": str(body_res.obj_path),
            "npz_path": str(body_res.npz_path),
            "rigged": body_res.rigged,
            "num_vertices": body_res.num_vertices,
            "num_faces": body_res.num_faces,
            "num_keypoints": body_res.num_keypoints,
            "elapsed_seconds": round(body_res.elapsed_seconds, 2),
        }

    saved_asset_dir: Optional[Path] = None
    if save_asset_spec:
        if "/" in save_asset_spec:
            cat, aname = save_asset_spec.split("/", 1)
        else:
            cat, aname = "props", save_asset_spec
        blend_for_asset = (out_dir / "asset.blend") if (out_dir / "asset.blend").is_file() else blend_path
        saved_asset_dir = save_asset_pack(
            cat,
            aname,
            description=prompt or image_path.stem,
            ref_image=image_path,
            glb_path=glb_path,
            blend_path=blend_for_asset,
            preview_path=preview_path,
            extra={"source_image": str(image_path), "mode": mode, "clay_mode": not args.textured},
        )

    metadata = {
        "source_image": str(image_path),
        "mode": mode,
        "prompt": prompt,
        "segmentation": seg.to_metadata(),
        "preview_path": str(preview_path) if preview_path else None,
        "blend_path": str(blend_path) if blend_path else None,
        "saved_asset_dir": str(saved_asset_dir) if saved_asset_dir else None,
        **extra_meta,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========================================================")
    print("🎉 3D 模型生成完成！")
    print(f"   • 遮罩預覽 : {seg.overlay_path}")
    print(f"   • 去背圖   : {seg.extracted_path}")
    if preview_path:
        print(f"   • 3D 預覽圖: {preview_path}")
    print(f"   • GLB 模型 : {glb_path}")
    if blend_path:
        print(f"   • Blender  : {blend_path}")
    if saved_asset_dir:
        print(f"   • 資產庫   : {saved_asset_dir} (可於 stage1-shoot.sh 與 Blender 重複使用)")
    print("   👉 Blender 匯入方式：File → Import → glTF 2.0 (.glb/.gltf)")
    print("========================================================")

    if preview_path and not args.no_open_preview:
        print(f"🖼️  正在開啟預覽圖：{preview_path}")
        open_preview_image(preview_path)

    if open_blender_flag:
        target = blend_path if (blend_path and blend_path.exists()) else glb_path
        print(f"🚀 正在使用 Blender 開啟：{target}")
        open_in_blender(target)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_cli())
    except KeyboardInterrupt:
        print("\n已中斷。")
        sys.exit(130)
