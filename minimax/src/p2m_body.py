#!/usr/bin/env python3
"""
Stage 2B: Meta SAM 3D Body runner (Apple Silicon MPS + CPU hybrid MHR).

Takes the input photo + Stage-1 segmentation mask & bbox (from Meta SAM 3 or
rembg), runs `facebook/sam-3d-body-dinov3` to recover the full-body MHR human
mesh and 3D skeleton keypoints, converts OpenCV camera coordinates to Blender
Z-up coordinates grounded at Z=0, and builds a rigged `.glb` (and optional
`.blend`) via Blender (`p2m_blender.py`).
"""

from __future__ import annotations

import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from p2m_assets import MODEL_SPECS, THIRD_PARTY_DIR
from p2m_blender import find_blender, rig_body_with_blender
from sam3d_mac_patch import patch_sam3d_body

SAM3D_BODY_REPO = THIRD_PARTY_DIR / "sam-3d-body"


@dataclass(frozen=True)
class BodyResult:
    glb_path: Path
    blend_path: Optional[Path]
    obj_path: Path
    npz_path: Path
    rigged: bool
    num_vertices: int
    num_faces: int
    num_keypoints: int
    elapsed_seconds: float


def opencv_to_blender_coords(points: np.ndarray) -> np.ndarray:
    """Convert OpenCV camera coords (+X right, +Y down, +Z forward) to Blender (+X right, +Y back, +Z up).

    This is a proper right-handed +90 deg X rotation (det = +1), preserving face winding.
    """
    arr = np.asarray(points, dtype=np.float32)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 2]
    out[..., 2] = -arr[..., 1]
    return out


def ground_mesh_and_keypoints(
    vertices_bl: np.ndarray,
    keypoints_bl: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Center X/Y around mesh bbox center and place lowest vertex on Z = 0."""
    min_xyz = vertices_bl.min(axis=0)
    max_xyz = vertices_bl.max(axis=0)
    offset = np.array(
        [
            0.5 * (min_xyz[0] + max_xyz[0]),
            0.5 * (min_xyz[1] + max_xyz[1]),
            min_xyz[2],
        ],
        dtype=np.float32,
    )
    grounded_verts = vertices_bl - offset
    grounded_kps = (keypoints_bl - offset) if keypoints_bl is not None else None
    return grounded_verts, grounded_kps


def _export_static_glb_fallback(
    vertices: np.ndarray,
    faces: np.ndarray,
    glb_path: Path,
) -> None:
    """Export unrigged glTF-Y-up GLB with trimesh if Blender is unavailable."""
    import trimesh

    # Convert Blender Z-up (X, Y, Z) -> glTF Y-up (X, Z, -Y)
    v_gltf = np.empty_like(vertices)
    v_gltf[:, 0] = vertices[:, 0]
    v_gltf[:, 1] = vertices[:, 2]
    v_gltf[:, 2] = -vertices[:, 1]
    mesh = trimesh.Trimesh(vertices=v_gltf, faces=faces, process=False)
    mesh.export(str(glb_path))


def _save_obj(vertices: np.ndarray, faces: np.ndarray, obj_path: Path) -> None:
    with obj_path.open("w", encoding="ascii") as f:
        f.write("# SAM 3D Body MHR Mesh (Blender Z-up coords)\n")
        for x, y, z in vertices:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n")


def _select_device(preferred: Optional[str] = None) -> str:
    import torch

    if preferred and preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_sam3d_body(
    image_path: Path,
    mask: np.ndarray,
    bbox_xyxy: np.ndarray,
    output_dir: Path,
    *,
    inference_type: str = "full",
    save_blend: bool = False,
    device: Optional[str] = None,
) -> BodyResult:
    """Run SAM 3D Body inference and export rigged GLB (+ optional .blend)."""
    import torch

    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Ensure Apple Silicon MPS/CPU patch is applied
    patch_sam3d_body(SAM3D_BODY_REPO)

    repo_str = str(SAM3D_BODY_REPO)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

    spec = MODEL_SPECS["body"]
    ckpt_path = spec.local_dir / "model.ckpt"
    mhr_path = spec.local_dir / "assets" / "mhr_model.pt"
    if not ckpt_path.exists() or not mhr_path.exists():
        raise FileNotFoundError(
            f"SAM 3D Body weights not found in {spec.local_dir}. Run `./setup-sam3d.sh` first."
        )

    dev = _select_device(device)
    print(f"🧍 [SAM 3D Body] Loading {ckpt_path.name} on {dev} (MHR FK on CPU when MPS)...")
    model, model_cfg = load_sam_3d_body(
        str(ckpt_path),
        device=dev,
        mhr_path=str(mhr_path),
    )

    try:
        estimator = SAM3DBodyEstimator(
            sam_3d_body_model=model,
            model_cfg=model_cfg,
            human_detector=None,
            human_segmentor=None,
            fov_estimator=None,
        )

        img_rgb = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        boxes = np.asarray(bbox_xyxy, dtype=np.float32).reshape(1, 4)
        masks_arr = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
        masks_arr = masks_arr.reshape(1, img_rgb.shape[0], img_rgb.shape[1], 1)

        print(f"🧍 [SAM 3D Body] Running {inference_type} human pose & mesh recovery...")
        outputs = estimator.process_one_image(
            img_rgb,
            bboxes=boxes,
            masks=masks_arr,
            use_mask=True,
            inference_type=inference_type,
        )
        if not outputs:
            raise RuntimeError("SAM 3D Body returned no person reconstruction.")

        person = outputs[0]
        faces = np.asarray(estimator.faces, dtype=np.int32)
        verts_cv = np.asarray(person["pred_vertices"], dtype=np.float32)
        kps_cv = np.asarray(person["pred_keypoints_3d"], dtype=np.float32)
        joints_cv = np.asarray(person["pred_joint_coords"], dtype=np.float32)

        verts_bl = opencv_to_blender_coords(verts_cv)
        kps_bl = opencv_to_blender_coords(kps_cv)
        joints_bl = opencv_to_blender_coords(joints_cv)
        verts_bl, kps_bl = ground_mesh_and_keypoints(verts_bl, kps_bl)
    finally:
        del model
        gc.collect()
        if dev == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif dev == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    obj_path = output_dir / "body_mesh.obj"
    _save_obj(verts_bl, faces, obj_path)

    npz_path = output_dir / "body_data.npz"
    np.savez(
        npz_path,
        vertices=verts_bl,
        faces=faces,
        keypoints_3d=kps_bl,
        joint_coords_3d=joints_bl,
        cam_t=np.asarray(person["pred_cam_t"], dtype=np.float32),
        focal_length=np.asarray(person["focal_length"], dtype=np.float32),
    )

    glb_path = output_dir / "model.glb"
    blend_path: Optional[Path] = (output_dir / "scene.blend") if save_blend else None
    rigged = False

    if find_blender() is not None:
        print("🦴 [Blender] Building MHR Armature + automatic skin weights -> rigged model.glb...")
        rig_body_with_blender(npz_path, glb_path, blend_path)
        rigged = True
    else:
        print("⚠️  Blender not found; exporting static (unrigged) model.glb via trimesh.")
        _export_static_glb_fallback(verts_bl, faces, glb_path)
        blend_path = None

    elapsed = time.time() - t0
    summary = {
        "rigged": rigged,
        "num_vertices": int(verts_bl.shape[0]),
        "num_faces": int(faces.shape[0]),
        "num_keypoints": int(kps_bl.shape[0]),
        "inference_type": inference_type,
        "elapsed_seconds": round(elapsed, 2),
    }
    (output_dir / "body_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"✅ [SAM 3D Body] Exported {'rigged' if rigged else 'static'} GLB -> {glb_path} "
        f"({verts_bl.shape[0]:,} verts, {faces.shape[0]:,} faces, {elapsed:.1f}s)"
    )

    return BodyResult(
        glb_path=glb_path,
        blend_path=blend_path if (blend_path and blend_path.exists()) else None,
        obj_path=obj_path,
        npz_path=npz_path,
        rigged=rigged,
        num_vertices=int(verts_bl.shape[0]),
        num_faces=int(faces.shape[0]),
        num_keypoints=int(kps_bl.shape[0]),
        elapsed_seconds=elapsed,
    )
