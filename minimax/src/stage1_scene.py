#!/usr/bin/env python3
"""
Stage 1 Scene Builder: Converts a user-selected scene description photo into a
reusable 3D white-clay architectural/environment blocking scene (`assets/scenes/<name>/`).

Uses `depth-anything/Depth-Anything-V2-Small-hf` (ungated, <0.5s on Apple MPS)
to estimate dense depth from the scene photo and back-projects it into a real
3D perspective white-clay environment mesh + flat walkable ground plane at Z=0.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from p2m_assets import MODEL_SPECS, ensure_p2m_assets, is_model_ready
from p2m_blender import create_objects_blend, find_blender, render_preview_sheet
from studio_assets import ASSETS_DIR, save_asset_pack


def _select_device(preferred: Optional[str] = None) -> str:
    import torch

    if preferred and preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def estimate_scene_depth(
    image_path: Path,
    *,
    device: Optional[str] = None,
) -> np.ndarray:
    """Return normalized relative depth map (H, W) float32 in [0, 1] where 1 = closest, 0 = farthest."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    spec = MODEL_SPECS["depth_anything"]
    if not is_model_ready(spec):
        ensure_p2m_assets(["depth_anything"])
    src = str(spec.local_dir) if is_model_ready(spec) else spec.repo_id
    dev = _select_device(device)

    img = Image.open(image_path).convert("RGB")
    proc = AutoImageProcessor.from_pretrained(src)
    model = AutoModelForDepthEstimation.from_pretrained(src).to(dev)
    model.eval()
    try:
        inputs = proc(images=img, return_tensors="pt")
        inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            pred = outputs.predicted_depth
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=(img.height, img.width),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        depth = pred.detach().cpu().numpy().astype(np.float32)
    finally:
        del model, proc
        gc.collect()
        if dev == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    lo, hi = np.percentile(depth, 2), np.percentile(depth, 98)
    depth_norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return depth_norm


def depth_to_3d_scene_mesh(
    depth_near: np.ndarray,
    *,
    grid_w: int = 160,
    fov_deg: float = 50.0,
    near_m: float = 4.2,
    far_m: float = 18.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project a normalized near-depth map (1=near, 0=far) into a Blender Z-up 3D scene mesh.

    Camera sits at origin looking along +Y, with floor placed cleanly at Z = 0 so
    walkable characters stand naturally in front of buildings/walls/scenery.
    """
    h_orig, w_orig = depth_near.shape
    grid_h = max(32, int(round(grid_w * h_orig / max(w_orig, 1))))

    d_img = Image.fromarray((np.clip(depth_near, 0.0, 1.0) * 255).astype(np.uint8), mode="L")
    d_small = np.asarray(d_img.resize((grid_w, grid_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    # Convert relative closeness (1=near, 0=far) to smooth metric distance Y in [near_m, far_m]
    dist_y = near_m + (1.0 - d_small) ** 1.35 * (far_m - near_m)

    # Perspective pinhole back-projection into Blender coords (+X right, +Y forward, +Z up)
    fx = (grid_w * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    fy = fx
    cx = (grid_w - 1) * 0.5
    cy = (grid_h - 1) * 0.5

    u = np.arange(grid_w, dtype=np.float32)[None, :]
    v = np.arange(grid_h, dtype=np.float32)[:, None]

    x = (u - cx) / fx * dist_y
    z = -(v - cy) / fy * dist_y  # image top = +Z up

    # Shift Z so the foreground floor region sits at Z = 0
    floor_band = z[int(grid_h * 0.82) :, :]
    floor_z = float(np.percentile(floor_band, 20))
    z = z - floor_z

    verts = np.stack([x, dist_y, z], axis=-1).reshape(-1, 3).astype(np.float32)

    # Build triangle indices, skipping sharp depth-discontinuity stretching walls slightly
    idx = np.arange(grid_h * grid_w, dtype=np.int32).reshape(grid_h, grid_w)
    v00 = idx[:-1, :-1].ravel()
    v10 = idx[:-1, 1:].ravel()
    v01 = idx[1:, :-1].ravel()
    v11 = idx[1:, 1:].ravel()

    tri1 = np.stack([v00, v01, v10], axis=-1)
    tri2 = np.stack([v10, v01, v11], axis=-1)
    faces = np.concatenate([tri1, tri2], axis=0)

    # Append a clean walkable ground plane (Z = 0) spanning X in [-8, 8], Y in [0, far_m]
    base_idx = len(verts)
    ground_verts = np.array(
        [
            [-10.0, -2.0, 0.0],
            [10.0, -2.0, 0.0],
            [10.0, far_m + 2.0, 0.0],
            [-10.0, far_m + 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    ground_faces = np.array(
        [
            [base_idx, base_idx + 1, base_idx + 2],
            [base_idx, base_idx + 2, base_idx + 3],
        ],
        dtype=np.int32,
    )
    verts = np.concatenate([verts, ground_verts], axis=0)
    faces = np.concatenate([faces, ground_faces], axis=0)
    return verts, faces


def build_reusable_scene_from_image(
    image_path: Path,
    scene_name: str,
    description: str,
    *,
    assets_dir: Path = ASSETS_DIR,
    device: Optional[str] = None,
    render_preview: bool = True,
) -> Path:
    """Create a reusable white-clay 3D scene pack in `assets/scenes/<scene_name>/`."""
    import tempfile
    import trimesh

    print(f"🏛️  [Stage 1 Scene] Analyzing scene photo: {image_path.name} ...")
    depth_near = estimate_scene_depth(image_path, device=device)
    verts, faces = depth_to_3d_scene_mesh(depth_near)

    with tempfile.TemporaryDirectory(prefix="p2m_scene_") as tmpdir:
        tmp = Path(tmpdir)
        depth_png = tmp / "depth.png"
        Image.fromarray((np.clip(depth_near, 0.0, 1.0) * 255).astype(np.uint8), mode="L").save(depth_png)

        # Convert Blender Z-up (X, Y, Z) -> glTF Y-up (X, Z, -Y)
        v_gltf = verts.copy()
        v_gltf[:, 1], v_gltf[:, 2] = verts[:, 2].copy(), -verts[:, 1].copy()
        mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[220, 223, 228, 255],
            metallicFactor=0.0,
            roughnessFactor=0.72,
            doubleSided=True,
        )
        tm = trimesh.Trimesh(vertices=v_gltf, faces=faces, process=False)
        tm.visual = trimesh.visual.TextureVisuals(material=mat)
        glb_path = tmp / "model.glb"
        tm.export(str(glb_path))

        blend_path: Optional[Path] = None
        preview_path: Optional[Path] = None
        if find_blender() is not None:
            blend_path = tmp / "scene.blend"
            if render_preview:
                preview_path = tmp / "preview.png"
                render_preview_sheet(glb_path, preview_path, blend_path=blend_path, view_size=384, samples=8)
            else:
                create_objects_blend(glb_path, blend_path)

        pack_dir = save_asset_pack(
            "scenes",
            scene_name,
            description=description,
            ref_image=image_path,
            glb_path=glb_path,
            blend_path=blend_path,
            preview_path=preview_path,
            depth_path=depth_png,
            extra={
                "source_image": str(image_path.resolve()),
                "num_vertices": int(len(verts)),
                "num_faces": int(len(faces)),
            },
            assets_dir=assets_dir,
        )
    print(f"✅ [Stage 1 Scene] Saved reusable white-clay scene -> {pack_dir}")
    return pack_dir
