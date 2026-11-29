#!/usr/bin/env python3
"""
Reusable 3D + 2D Dual Asset Library and Shot Manager for the 2-stage
Blender Director -> Wan 2.1 VACE / SeedVR2 photorealistic video studio.

Directory layout:
  assets/
    characters/<name>/  -> ref.png, rig.blend, model.glb (optional), preview.png, meta.json
    props/<name>/       -> ref.png, model.glb, asset.blend, preview.png, meta.json
    scenes/<name>/      -> ref.png, scene.blend, depth.png, preview.png, meta.json
    motions/<file>.fbx  -> reusable animations (optional Mixamo .fbx/.bvh)
  shots/
    <shot_name>/
      shot.json         -> links asset names, camera/motion settings, prompt overrides
      shot.blend        -> assembled Blender scene (linked/appended assets)
      stage1/           -> draft.mp4, depth.mp4, pose.mp4, first_frame.png
      stage2/           -> reference_collage.png, preview_vace.mp4, final_1080p.mp4
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
SHOTS_DIR = ROOT_DIR / "shots"

ASSET_CATEGORIES = ("characters", "props", "scenes", "motions")


def safe_asset_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    return cleaned[:64] or "asset"


def ensure_library_dirs(
    assets_dir: Path = ASSETS_DIR,
    shots_dir: Path = SHOTS_DIR,
) -> None:
    for cat in ASSET_CATEGORIES:
        (assets_dir / cat).mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)


def asset_dir(category: str, name: str, assets_dir: Path = ASSETS_DIR) -> Path:
    if category not in ASSET_CATEGORIES:
        raise ValueError(f"Invalid asset category: {category} (expected one of {ASSET_CATEGORIES})")
    return assets_dir / category / safe_asset_name(name)


def list_assets(category: str, assets_dir: Path = ASSETS_DIR) -> List[Path]:
    cat_dir = assets_dir / category
    if not cat_dir.exists():
        return []
    if category == "motions":
        return sorted(
            p for p in cat_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".fbx", ".bvh", ".glb") and not p.name.startswith(".")
        )
    return sorted(
        p for p in cat_dir.iterdir()
        if p.is_dir() and (p / "meta.json").is_file() and not p.name.startswith(".")
    )


def load_asset_meta(category: str, name: str, assets_dir: Path = ASSETS_DIR) -> Dict[str, Any]:
    meta_path = asset_dir(category, name, assets_dir) / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Asset metadata not found: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def save_asset_pack(
    category: str,
    name: str,
    *,
    description: str = "",
    ref_image: Optional[Path] = None,
    glb_path: Optional[Path] = None,
    blend_path: Optional[Path] = None,
    preview_path: Optional[Path] = None,
    depth_path: Optional[Path] = None,
    extra: Optional[Dict[str, Any]] = None,
    assets_dir: Path = ASSETS_DIR,
) -> Path:
    """Save a reusable Dual Asset Pack (3D proxy + 2D reference + meta.json)."""
    ensure_library_dirs(assets_dir=assets_dir)
    dest = asset_dir(category, name, assets_dir)
    dest.mkdir(parents=True, exist_ok=True)

    meta: Dict[str, Any] = {
        "category": category,
        "name": dest.name,
        "description": description.strip(),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }

    def _copy_if_present(src: Optional[Path], target_name: str, key: str) -> None:
        if src is None or not src.is_file():
            return
        dst = dest / target_name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        meta[key] = target_name

    _copy_if_present(ref_image, "ref.png", "ref_image")
    _copy_if_present(glb_path, "model.glb", "glb_file")
    blend_name = "scene.blend" if category == "scenes" else ("rig.blend" if category == "characters" else "asset.blend")
    _copy_if_present(blend_path, blend_name, "blend_file")
    _copy_if_present(preview_path, "preview.png", "preview_image")
    _copy_if_present(depth_path, "depth.png", "depth_image")

    if extra:
        meta.update(extra)

    (dest / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return dest


def list_shots(shots_dir: Path = SHOTS_DIR) -> List[Path]:
    if not shots_dir.exists():
        return []
    return sorted(
        (
            p for p in shots_dir.iterdir()
            if p.is_dir() and (p / "shot.json").is_file() and not p.name.startswith(".")
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def shot_dir(shot_name: str, shots_dir: Path = SHOTS_DIR) -> Path:
    return shots_dir / safe_asset_name(shot_name)


def save_shot_config(shot_path: Path, config: Dict[str, Any]) -> Path:
    shot_path.mkdir(parents=True, exist_ok=True)
    cfg_path = shot_path / "shot.json"
    cfg_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return cfg_path


def load_shot_config(shot_path: Path) -> Dict[str, Any]:
    cfg_path = shot_path / "shot.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Shot config not found: {cfg_path}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))
