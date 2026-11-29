#!/usr/bin/env python3
"""
Stage 2A (Primary): Microsoft TRELLIS.2-4B runner on Apple Silicon (MLX + MPS).

Uses `third_party/trellis2-apple` (`mlx_backend`) so all 4B neural models
(DINOv3 ViT-L/16, SparseStructureFlowModel, SLatFlowModel, FlexiDualGrid
shape decoder, SparseUnet texture decoder) execute natively on Apple Silicon
MLX GPU, while `o_voxel.postprocess.to_glb` exports a clean PBR `.glb`
(Base Color, Metallic, Roughness, Alpha) ready for Blender.

Differences from upstream `create_mlx_pipeline`:
  1. Loads `ss_dec_conv3d_16l8_fp16` from local `models/TRELLIS-image-large/`.
  2. Loads DINOv3-ViT-L/16 from local ungated `models/dinov3-vitl16/`.
  3. Skips gated `briaai/RMBG-2.0` because Stage 1 (`p2m_segment.py`) already
     provides an RGBA cutout (`extracted.png`) with an alpha channel.
"""

from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image

from p2m_assets import MODEL_SPECS, THIRD_PARTY_DIR

TRELLIS2_REPO = THIRD_PARTY_DIR / "trellis2-apple"

RESOLUTION_TO_PIPELINE_TYPE = {
    "512": "512",
    "1024": "1024_cascade",
    "1536": "1536_cascade",
}


@dataclass(frozen=True)
class Trellis2Result:
    glb_path: Path
    resolution: str
    steps: int
    seed: int
    texture_size: int
    decimation_target: int
    num_vertices: int
    num_faces: int
    gen_seconds: float
    post_seconds: float
    elapsed_seconds: float


def _ensure_trellis2_syspath() -> None:
    repo = str(TRELLIS2_REPO)
    if repo not in sys.path:
        sys.path.insert(0, repo)


def _load_local_dinov3(dinov3_dir: Path):
    import mlx.core as mx
    from mlx_backend.dinov3 import MlxDINOv3FeatureExtractor, _remap_dinov3_weights

    cfg_path = dinov3_dir / "config.json"
    weights_path = dinov3_dir / "model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Local DINOv3 weights missing in {dinov3_dir}. Run `./gen-p2m.sh --download-only` first."
        )

    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    dim = config.get("hidden_size", 1024)
    num_heads = config.get("num_attention_heads", 16)
    num_layers = config.get("num_hidden_layers", 24)
    patch_size = config.get("patch_size", 16)
    mlp_ratio = config.get("mlp_ratio", 4.0)
    num_register = config.get("num_register_tokens", 4)

    model = MlxDINOv3FeatureExtractor(
        dim=dim,
        num_heads=num_heads,
        num_layers=num_layers,
        patch_size=patch_size,
        mlp_ratio=mlp_ratio,
        num_register_tokens=num_register,
    )
    weights = mx.load(str(weights_path))
    remapped = _remap_dinov3_weights(weights, num_layers, dim)
    model.load_weights(list(remapped.items()))
    return model


def _resolve_local_ckpt(rel_path: str, trellis2_dir: Path, ss_dec_dir: Path) -> str:
    """Resolve model checkpoint path from local models/ directories first."""
    direct = trellis2_dir / rel_path
    if (direct.parent / f"{direct.name}.json").is_file():
        return str(direct)

    # e.g. "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"
    parts = rel_path.split("/")
    if len(parts) >= 3 and parts[1] == "TRELLIS-image-large":
        sub = "/".join(parts[2:])
        local_ss = ss_dec_dir / sub
        if (local_ss.parent / f"{local_ss.name}.json").is_file():
            return str(local_ss)

    from mlx_backend.pipeline import _resolve_hf_path

    return _resolve_hf_path(rel_path)


def _create_local_mlx_pipeline(
    trellis2_dir: Path,
    ss_dec_dir: Path,
    dinov3_dir: Path,
    resolution: str,
):
    import torch
    from mlx_backend.adapters import MlxImageCondAdapter
    from mlx_backend.pipeline import _get_loader
    from trellis2.pipelines import samplers
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    config_file = trellis2_dir / "pipeline.json"
    if not config_file.is_file():
        raise FileNotFoundError(
            f"TRELLIS.2 pipeline.json not found at {config_file}. Run `./gen-p2m.sh --download-only`."
        )
    args = json.loads(config_file.read_text(encoding="utf-8"))["args"]

    # Skip loading 1024 flow models if user only asked for 512 (saves load time + RAM)
    skip_1024 = resolution == "512"
    models = {}
    print(f"🧊 [TRELLIS.2-4B MLX] Loading weights from {trellis2_dir}...")
    for name, rel_path in args["models"].items():
        if skip_1024 and name.endswith("_1024"):
            continue
        ckpt_base = _resolve_local_ckpt(rel_path, trellis2_dir, ss_dec_dir)
        model_config = json.loads(Path(f"{ckpt_base}.json").read_text(encoding="utf-8"))
        t0 = time.time()
        loader = _get_loader(name, model_config)
        models[name] = loader(ckpt_base, model_config)
        print(f"   ✓ {name} ({time.time() - t0:.1f}s)")

    pipeline = Trellis2ImageTo3DPipeline(models)
    pipeline._pretrained_args = args

    pipeline.sparse_structure_sampler = getattr(
        samplers, args["sparse_structure_sampler"]["name"]
    )(**args["sparse_structure_sampler"]["args"])
    pipeline.sparse_structure_sampler_params = args["sparse_structure_sampler"]["params"]

    pipeline.shape_slat_sampler = getattr(
        samplers, args["shape_slat_sampler"]["name"]
    )(**args["shape_slat_sampler"]["args"])
    pipeline.shape_slat_sampler_params = args["shape_slat_sampler"]["params"]

    pipeline.tex_slat_sampler = getattr(
        samplers, args["tex_slat_sampler"]["name"]
    )(**args["tex_slat_sampler"]["args"])
    pipeline.tex_slat_sampler_params = args["tex_slat_sampler"]["params"]

    pipeline.shape_slat_normalization = args["shape_slat_normalization"]
    pipeline.tex_slat_normalization = args["tex_slat_normalization"]

    t0 = time.time()
    pipeline.image_cond_model = MlxImageCondAdapter(_load_local_dinov3(dinov3_dir))
    print(f"   ✓ dinov3-vitl16 MLX ({time.time() - t0:.1f}s)")

    # Stage 1 already extracts RGBA with alpha channel, so rembg_model is not needed
    pipeline.rembg_model = None
    pipeline.low_vram = True
    pipeline._device = torch.device("cpu")
    pipeline.default_pipeline_type = args.get("default_pipeline_type", "1024_cascade")
    pipeline.pbr_attr_layout = {
        "base_color": slice(0, 3),
        "metallic": slice(3, 4),
        "roughness": slice(4, 5),
        "alpha": slice(5, 6),
    }
    return pipeline


def _sparse_trilinear_sample_3d(
    attr_volume,
    coords,
    grid_size,
    query_pts,
    voxel_size,
    aabb,
    device=None,
):
    """Exact sparse 8-corner trilinear sampler with nearest-voxel surface snap.

    Advantages over dense `F.grid_sample`:
      1. Uses <200 MB RAM even at 1024^3 / 1536^3 (vs 26-87 GB dense buffer).
      2. Normalizes by active neighbor weights so exterior empty voxels never darken seams.
      3. Snaps any decimated-surface texel that drifted outside the thin 1-voxel
         O-Voxel shell onto the nearest active surface voxel via cKDTree (preventing
         black patches on decimated meshes without needing a GPU BVH).
    """
    import numpy as np
    import torch
    from scipy.spatial import cKDTree

    C = int(attr_volume.shape[1])
    D, H, W = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])

    coords_np = coords.detach().cpu().numpy().astype(np.int64)
    attrs_np = attr_volume.detach().cpu().numpy().astype(np.float32)
    aabb_np = aabb.detach().cpu().numpy().astype(np.float32)
    vs_np = voxel_size.detach().cpu().numpy().astype(np.float32)
    q_np = query_pts.detach().cpu().numpy().astype(np.float32)

    stride_y = np.int64(W)
    stride_x = np.int64(H) * stride_y
    keys = coords_np[:, 0] * stride_x + coords_np[:, 1] * stride_y + coords_np[:, 2]
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_attrs = attrs_np[order]

    # Map query positions to continuous voxel coordinates [0, D-1] x [0, H-1] x [0, W-1]
    g = (q_np - aabb_np[0]) / vs_np
    gx = np.clip(g[:, 0], 0.0, float(D - 1))
    gy = np.clip(g[:, 1], 0.0, float(H - 1))
    gz = np.clip(g[:, 2], 0.0, float(W - 1))

    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    z0 = np.floor(gz).astype(np.int64)
    x1 = np.minimum(x0 + 1, D - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    z1 = np.minimum(z0 + 1, W - 1)

    fx = (gx - x0).astype(np.float32)
    fy = (gy - y0).astype(np.float32)
    fz = (gz - z0).astype(np.float32)

    out = np.zeros((q_np.shape[0], C), dtype=np.float32)
    weight_sum = np.zeros((q_np.shape[0], 1), dtype=np.float32)
    n_keys = len(sorted_keys)

    for ix, wx in ((x0, 1.0 - fx), (x1, fx)):
        for iy, wy in ((y0, 1.0 - fy), (y1, fy)):
            wxy = wx * wy
            for iz, wz in ((z0, 1.0 - fz), (z1, fz)):
                w = (wxy * wz)[:, None]
                q_keys = ix * stride_x + iy * stride_y + iz
                idx = np.searchsorted(sorted_keys, q_keys)
                valid = (idx < n_keys) & (sorted_keys[np.minimum(idx, n_keys - 1)] == q_keys)
                if np.any(valid):
                    out[valid] += sorted_attrs[idx[valid]] * w[valid]
                    weight_sum[valid] += w[valid]

    nonzero = weight_sum[:, 0] > 1e-6
    out[nonzero] /= weight_sum[nonzero]

    # Snap any missed texel (decimated surface outside 1-voxel shell) to nearest active voxel
    missed = ~nonzero
    if np.any(missed) and len(coords_np) > 0:
        tree = cKDTree(coords_np.astype(np.float32))
        q_missed = np.stack([gx[missed], gy[missed], gz[missed]], axis=-1).astype(np.float32)
        _, nn_idx = tree.query(q_missed, k=1, workers=-1)
        out[missed] = attrs_np[nn_idx]

    return torch.from_numpy(out)


def _install_sparse_sampler_hook() -> None:
    import o_voxel.postprocess_cpu as _ppc

    if not hasattr(_ppc, "_orig_grid_sample_3d_gpu"):
        _ppc._orig_grid_sample_3d_gpu = _ppc._grid_sample_3d_gpu
        _ppc._grid_sample_3d_gpu = _sparse_trilinear_sample_3d


def _clean_and_decimate_mesh(vertices, faces, target_faces: int):
    """Fast, guaranteed quadric decimation + cleanup before xatlas UV unwrapping.

    Upstream `o_voxel/postprocess_cpu.py` runs pure-Python trimesh hole-filling on
    the raw 3M-face Dual Contouring mesh and relies on single-pass fast_simplification
    which stops early around ~300k faces on non-manifold meshes, stalling CPU xatlas
    for 10+ minutes. Open3D quadric decimation cleanly hits `target_faces` in ~2s.
    """
    import numpy as np
    import open3d as o3d
    import torch

    v_np = vertices.detach().cpu().numpy().astype(np.float64)
    f_np = faces.detach().cpu().numpy().astype(np.int32)

    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(v_np)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(f_np)
    o3d_mesh.remove_duplicated_vertices()
    o3d_mesh.remove_degenerate_triangles()
    o3d_mesh.remove_duplicated_triangles()
    o3d_mesh.remove_non_manifold_edges()

    cur_faces = len(o3d_mesh.triangles)
    if target_faces > 0 and cur_faces > target_faces:
        # Remove tiny floating noise components before decimation
        tri_clusters, cluster_n_tris, _ = o3d_mesh.cluster_connected_triangles()
        if len(cluster_n_tris) > 1:
            n_tris = np.asarray(cluster_n_tris)
            keep_thresh = max(32, int(n_tris.max() * 0.002))
            remove_mask = n_tris[np.asarray(tri_clusters)] < keep_thresh
            if remove_mask.any() and not remove_mask.all():
                o3d_mesh.remove_triangles_by_mask(remove_mask)
                o3d_mesh.remove_unreferenced_vertices()

        o3d_mesh = o3d_mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
        o3d_mesh.remove_degenerate_triangles()
        o3d_mesh.remove_duplicated_triangles()
        o3d_mesh.remove_non_manifold_edges()

        # If non-manifold seams prevented quadric collapse from hitting target_faces,
        # use voxel vertex-clustering to guarantee <= target_faces so CPU xatlas stays fast.
        if len(o3d_mesh.triangles) > int(target_faces * 1.3):
            bbox = o3d_mesh.get_axis_aligned_bounding_box()
            extent = float(np.max(bbox.get_extent()))
            scale = np.sqrt(len(o3d_mesh.triangles) / float(target_faces))
            voxel_size = max(extent / 512.0, extent / (220.0 / min(scale, 6.0)))
            for _ in range(4):
                clustered = o3d_mesh.simplify_vertex_clustering(
                    voxel_size=voxel_size,
                    contraction=o3d.geometry.SimplificationContraction.Average,
                )
                clustered.remove_degenerate_triangles()
                clustered.remove_duplicated_triangles()
                clustered.remove_non_manifold_edges()
                if len(clustered.triangles) <= int(target_faces * 1.3) or len(clustered.triangles) < 1000:
                    o3d_mesh = clustered
                    break
                voxel_size *= 1.35
            if len(o3d_mesh.triangles) > target_faces:
                o3d_mesh = o3d_mesh.simplify_quadric_decimation(
                    target_number_of_triangles=int(target_faces)
                )
        o3d_mesh.remove_unreferenced_vertices()

    v_out = np.asarray(o3d_mesh.vertices, dtype=np.float32)
    f_out = np.asarray(o3d_mesh.triangles, dtype=np.int32)
    return torch.from_numpy(v_out), torch.from_numpy(f_out)


def _decimate_and_uv_with_blender(verts_np, faces_np, target_faces: int):
    """Fast, smooth, hang-proof decimation + Smart UV Project in a single Blender pass.

    Replaces slow Open3D coarse vertex-clustering and xatlas CPU stalls:
      1. Weld coincident vertices (merge by distance)
      2. Smooth C++ Collapse Decimate down to `target_faces` (preserving curvature!)
      3. Recalculate smooth normals & Smart UV Project (~1-3s for 100k faces)
    """
    import subprocess
    import tempfile
    import numpy as np
    from p2m_blender import find_blender

    blender = find_blender()
    if blender is None:
        return None

    script = r'''
import sys
import numpy as np
import bpy

argv = sys.argv
in_npz = argv[argv.index("--") + 1]
out_npz = argv[argv.index("--") + 2]
target_faces = int(argv[argv.index("--") + 3])

data = np.load(in_npz)
verts = data["vertices"].astype(np.float32)
faces = data["faces"].astype(np.int32)

bpy.ops.wm.read_factory_settings(use_empty=True)
mesh = bpy.data.meshes.new("UVMesh")
mesh.from_pydata(verts.tolist(), [], faces.tolist())
mesh.update()

obj = bpy.data.objects.new("UVObj", mesh)
bpy.context.scene.collection.objects.link(obj)
bpy.context.view_layer.objects.active = obj
obj.select_set(True)

# 1. Weld coincident vertices so Decimate collapses smoothly across Dual Contouring cells
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.remove_doubles(threshold=1e-5)
bpy.ops.object.mode_set(mode="OBJECT")

# 2. Smooth curvature-preserving Decimate to target_faces
cur_faces = len(mesh.polygons)
if target_faces > 0 and cur_faces > target_faces:
    mod = obj.modifiers.new(name="Decimate", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = max(0.005, min(1.0, float(target_faces) / float(cur_faces)))
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)

# 3. Clean degenerate faces + Smart UV Project
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.quads_convert_to_tris()
bpy.ops.uv.smart_project(angle_limit=1.1519, island_margin=0.002, scale_to_bounds=True)
bpy.ops.object.mode_set(mode="OBJECT")

mesh = obj.data
mesh.calc_loop_triangles()
uv_layer = mesh.uv_layers.active.data

num_tris = len(mesh.loop_triangles)
v_co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
mesh.vertices.foreach_get("co", v_co)
v_co = v_co.reshape(-1, 3)

v_no = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
mesh.vertices.foreach_get("normal", v_no)
v_no = v_no.reshape(-1, 3)

uv_all = np.empty(len(uv_layer) * 2, dtype=np.float32)
uv_layer.foreach_get("uv", uv_all)
uv_all = uv_all.reshape(-1, 2)

loop_vidx = np.empty(len(mesh.loops), dtype=np.int32)
mesh.loops.foreach_get("vertex_index", loop_vidx)

tri_loops = np.empty(num_tris * 3, dtype=np.int32)
mesh.loop_triangles.foreach_get("loops", tri_loops)

tri_vidx = loop_vidx[tri_loops]
out_verts = v_co[tri_vidx]
out_norms = v_no[tri_vidx]
out_uvs = uv_all[tri_loops]
out_faces = np.arange(num_tris * 3, dtype=np.int32).reshape(num_tris, 3)

np.savez(out_npz, vertices=out_verts, normals=out_norms, faces=out_faces, uvs=out_uvs)
print("BLENDER_UV_OK")
'''
    with tempfile.TemporaryDirectory(prefix="p2m_uv_") as tmpdir:
        tmp = Path(tmpdir)
        in_npz = tmp / "in.npz"
        out_npz = tmp / "out.npz"
        script_p = tmp / "uv.py"
        np.savez(in_npz, vertices=verts_np.astype(np.float32), faces=faces_np.astype(np.int32))
        script_p.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [
                str(blender),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(script_p),
                "--",
                str(in_npz),
                str(out_npz),
                str(int(target_faces)),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0 or not out_npz.is_file():
            print(f"⚠️  Blender Decimate+UV failed ({proc.returncode}); falling back to Open3D+xatlas.")
            return None
        res = np.load(out_npz)
        return (
            res["vertices"].astype(np.float32),
            res["normals"].astype(np.float32),
            res["faces"].astype(np.int64),
            res["uvs"].astype(np.float32),
        )


def _export_pbr_glb_fast(
    vertices,
    faces,
    attr_volume,
    coords,
    attr_layout,
    voxel_size,
    aabb,
    *,
    decimation_target: int = 100000,
    texture_size: int = 2048,
    alpha_mode: str = "OPAQUE",
):
    """Clean, hang-proof macOS PBR GLB exporter (Blender smooth decimate + Smart UV -> MPS/Sparse bake)."""
    import cv2
    import numpy as np
    import torch
    import trimesh
    import trimesh.visual
    import o_voxel.postprocess_cpu as _ppc

    _install_sparse_sampler_hook()
    device = _ppc._get_device()

    aabb_t = torch.tensor(aabb, dtype=torch.float32)
    vs_t = (
        torch.tensor([voxel_size] * 3, dtype=torch.float32)
        if isinstance(voxel_size, (int, float))
        else torch.as_tensor(voxel_size, dtype=torch.float32)
    )
    grid_size = ((aabb_t[1] - aabb_t[0]) / vs_t).round().int()

    raw_verts_np = vertices.detach().cpu().numpy().astype(np.float32)
    raw_faces_np = faces.detach().cpu().numpy().astype(np.int32)

    t_uv = time.time()
    uv_res = _decimate_and_uv_with_blender(raw_verts_np, raw_faces_np, decimation_target)
    if uv_res is not None:
        out_vertices_np, out_normals_np, out_faces_np, out_uvs_np = uv_res
        print(
            f"   ✓ Blender Decimate + Smart UV finished in {time.time() - t_uv:.1f}s "
            f"({len(out_vertices_np):,} loop-verts / {len(out_faces_np):,} faces)"
        )
    else:
        import xatlas

        clean_verts, clean_faces = _clean_and_decimate_mesh(vertices, faces, decimation_target)
        verts_np = clean_verts.numpy()
        faces_np = clean_faces.numpy()
        tm = trimesh.Trimesh(vertices=verts_np, faces=faces_np, process=False)
        vmapping, out_faces_np, out_uvs_np = xatlas.parametrize(
            verts_np.astype(np.float32), faces_np.astype(np.uint32)
        )
        out_vertices_np = verts_np[vmapping].astype(np.float32)
        out_normals_np = tm.vertex_normals[vmapping].astype(np.float32)
        out_faces_np = out_faces_np.astype(np.int64)
        print(f"   ✓ Open3D + xatlas UV finished in {time.time() - t_uv:.1f}s")

    t_bake = time.time()
    pos, mask = _ppc._rasterize_uv_gpu(
        torch.from_numpy(out_vertices_np),
        torch.from_numpy(out_faces_np),
        torch.from_numpy(out_uvs_np),
        texture_size,
        device,
    )
    valid_pos = torch.from_numpy(pos[mask]).float()
    attrs_full = torch.zeros(texture_size, texture_size, attr_volume.shape[1])
    if valid_pos.shape[0] > 0:
        sampled = _sparse_trilinear_sample_3d(
            attr_volume.cpu(), coords.cpu(), grid_size, valid_pos, vs_t, aabb_t, device
        )
        attrs_full[mask] = sampled
    print(f"   ✓ Baked {texture_size}px PBR textures in {time.time() - t_bake:.1f}s")

    mask_inv = (~mask).astype(np.uint8)
    base_color = np.clip(attrs_full[..., attr_layout["base_color"]].numpy() * 255, 0, 255).astype(np.uint8)
    metallic = np.clip(attrs_full[..., attr_layout["metallic"]].numpy() * 255, 0, 255).astype(np.uint8)
    roughness = np.clip(attrs_full[..., attr_layout["roughness"]].numpy() * 255, 0, 255).astype(np.uint8)
    alpha = np.clip(attrs_full[..., attr_layout["alpha"]].numpy() * 255, 0, 255).astype(np.uint8)

    base_color = cv2.inpaint(base_color, mask_inv, 3, cv2.INPAINT_TELEA)
    metallic = cv2.inpaint(metallic, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    roughness = cv2.inpaint(roughness, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    alpha = cv2.inpaint(alpha, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]

    resolved_alpha = "OPAQUE" if alpha_mode == "auto" else alpha_mode
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], axis=-1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(
            np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)
        ),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode=resolved_alpha,
        doubleSided=True,
    )

    # Coordinate conversion matching upstream TRELLIS.2 GLB export
    vertices_out = out_vertices_np.copy()
    normals_out = out_normals_np.copy()
    vertices_out[:, 1], vertices_out[:, 2] = out_vertices_np[:, 2].copy(), -out_vertices_np[:, 1].copy()
    normals_out[:, 1], normals_out[:, 2] = out_normals_np[:, 2].copy(), -out_normals_np[:, 1].copy()
    uvs_out = out_uvs_np.copy()
    uvs_out[:, 1] = 1.0 - uvs_out[:, 1]

    return trimesh.Trimesh(
        vertices=vertices_out,
        faces=out_faces_np,
        vertex_normals=normals_out,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uvs_out, material=material),
    )


def run_trellis2(
    extracted_rgba_path: Path,
    output_dir: Path,
    *,
    resolution: str = "1024",
    steps: int = 12,
    seed: Optional[int] = None,
    decimation_target: int = 60000,
    texture_size: int = 2048,
    remesh: bool = False,
    alpha_mode: str = "OPAQUE",
) -> Trellis2Result:
    """Run Microsoft TRELLIS.2-4B (MLX) on an RGBA cutout and export PBR `model.glb`."""
    if resolution not in RESOLUTION_TO_PIPELINE_TYPE:
        raise ValueError(f"Unsupported resolution: {resolution} (choose 512, 1024, or 1536)")

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    _ensure_trellis2_syspath()

    import mlx.core as mx
    import o_voxel
    import torch

    t_total = time.time()
    chosen_seed = random.randint(0, 2**31 - 1) if seed is None else int(seed)
    pipeline_type = RESOLUTION_TO_PIPELINE_TYPE[resolution]

    trellis2_dir = MODEL_SPECS["trellis2_main"].local_dir
    ss_dec_dir = MODEL_SPECS["trellis2_ss_dec"].local_dir
    dinov3_dir = MODEL_SPECS["dinov3"].local_dir

    pipeline = _create_local_mlx_pipeline(trellis2_dir, ss_dec_dir, dinov3_dir, resolution)
    rgba_image = Image.open(extracted_rgba_path).convert("RGBA")

    print(
        f"🧊 [TRELLIS.2-4B MLX] Generating O-Voxel 3D asset "
        f"(res={resolution}^3, steps={steps}, seed={chosen_seed})..."
    )
    t_gen = time.time()
    meshes = pipeline.run(
        rgba_image,
        seed=chosen_seed,
        sparse_structure_sampler_params={"steps": steps, "guidance_strength": 7.5},
        shape_slat_sampler_params={"steps": steps, "guidance_strength": 7.5},
        tex_slat_sampler_params={"steps": steps, "guidance_strength": 1.0},
        pipeline_type=pipeline_type,
    )
    dt_gen = time.time() - t_gen
    mesh = meshes[0]
    raw_verts = int(mesh.vertices.shape[0])
    raw_faces = int(mesh.faces.shape[0])
    print(
        f"✅ [TRELLIS.2-4B MLX] O-Voxel generated in {dt_gen:.1f}s "
        f"({raw_verts:,} verts / {raw_faces:,} faces)"
    )

    # Free MLX neural weights before UV unwrap + MPS texture baking
    del pipeline
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    print(
        f"🎨 [TRELLIS.2-4B] Cleaning & decimating to {decimation_target:,} faces, "
        f"UV unwrapping + baking {texture_size}px PBR textures..."
    )
    t_post = time.time()
    glb = _export_pbr_glb_fast(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=decimation_target,
        texture_size=texture_size,
        alpha_mode=alpha_mode,
    )
    dt_post = time.time() - t_post

    output_dir.mkdir(parents=True, exist_ok=True)
    glb_path = output_dir / "model.glb"
    glb.export(str(glb_path))

    final_verts = int(len(glb.vertices))
    final_faces = int(len(glb.faces))

    del mesh, glb
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    elapsed = time.time() - t_total
    print(
        f"✅ [TRELLIS.2-4B] Exported PBR GLB -> {glb_path} "
        f"({final_verts:,} verts / {final_faces:,} faces, post={dt_post:.1f}s, total={elapsed:.1f}s)"
    )

    return Trellis2Result(
        glb_path=glb_path,
        resolution=resolution,
        steps=steps,
        seed=chosen_seed,
        texture_size=texture_size,
        decimation_target=decimation_target,
        num_vertices=final_verts,
        num_faces=final_faces,
        gen_seconds=dt_gen,
        post_seconds=dt_post,
        elapsed_seconds=elapsed,
    )
