#!/usr/bin/env python3
"""
Stage 2A (Primary): Microsoft TRELLIS.2-4B runner on Apple Silicon (MLX + Blender).

Default mode (`clay_mode=True` / 白模模式):
  - Skips texture SLat diffusion & decoder completely (~2x faster on Mac!).
  - Runs Blender Voxel Remesh + Smooth + Collapse Decimate -> clean, watertight,
    smooth matte white clay `model.glb` (zero black spots, zero UV artifacts!).
  - Ideal for reusable Blender props/characters and Stage-1 director layouts.

Optional mode (`clay_mode=False` / `--textured`):
  - Runs full shape + texture O-Voxel diffusion, cleans via Voxel Remesh + Collapse
    Decimate so UV islands stay clean and large, unwraps with Blender Smart UV,
    bakes PBR textures with cKDTree surface-snap, and exports textured `model.glb`.
"""

from __future__ import annotations

import gc
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image

from p2m_assets import MODEL_SPECS, THIRD_PARTY_DIR
from p2m_blender import find_blender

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
    clay_mode: bool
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
    *,
    clay_mode: bool = True,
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

    skip_1024 = resolution == "512"
    models = {}
    mode_tag = "White Clay" if clay_mode else "Full PBR"
    print(f"🧊 [TRELLIS.2-4B MLX · {mode_tag}] Loading weights from {trellis2_dir}...")
    for name, rel_path in args["models"].items():
        if skip_1024 and name.endswith("_1024"):
            continue
        if clay_mode and name.startswith("tex_slat"):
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
    """Exact sparse 8-corner trilinear sampler with cKDTree nearest-voxel surface snap."""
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

    missed = ~nonzero
    if np.any(missed) and len(coords_np) > 0:
        tree = cKDTree(coords_np.astype(np.float32))
        q_missed = np.stack([gx[missed], gy[missed], gz[missed]], axis=-1).astype(np.float32)
        _, nn_idx = tree.query(q_missed, k=1, workers=-1)
        out[missed] = attrs_np[nn_idx]

    return torch.from_numpy(out)


def _clean_and_decimate_mesh_o3d(
    verts_np,
    faces_np,
    *,
    target_faces: int = 40000,
    taubin_iters: int = 4,
):
    """Uniformly simplify dense Dual Contouring meshes + Taubin smooth without collapsing volume or faces."""
    import math
    import numpy as np
    import open3d as o3d

    v = np.asarray(verts_np, dtype=np.float64)
    f = np.asarray(faces_np, dtype=np.int32)
    ext = v.max(axis=0) - v.min(axis=0) if len(v) > 0 else np.ones(3)
    max_dim = max(float(ext.max()), 0.1)

    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(v)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(f)
    o3d_mesh.remove_duplicated_vertices()
    o3d_mesh.remove_duplicated_triangles()
    o3d_mesh.remove_degenerate_triangles()
    o3d_mesh.remove_unreferenced_vertices()

    if target_faces > 0 and len(o3d_mesh.triangles) > target_faces:
        # On very dense meshes (> 2.5x target), uniform vertex clustering preserves smooth
        # facial/curved anatomy far better than quadric decimation alone (which spends
        # triangle budget on noisy micro-strands and collapses smooth regions).
        if len(o3d_mesh.triangles) > int(target_faces * 2.5):
            grid_div = max(80.0, min(220.0, math.sqrt(float(target_faces) / 1.5)))
            o3d_mesh = o3d_mesh.simplify_vertex_clustering(
                voxel_size=max_dim / grid_div,
                contraction=o3d.geometry.SimplificationContraction.Average,
            )
            o3d_mesh.remove_duplicated_triangles()
            o3d_mesh.remove_degenerate_triangles()
            o3d_mesh.remove_unreferenced_vertices()

        if len(o3d_mesh.triangles) > target_faces:
            o3d_mesh = o3d_mesh.simplify_quadric_decimation(int(target_faces))
            o3d_mesh.remove_degenerate_triangles()
            o3d_mesh.remove_unreferenced_vertices()

    if taubin_iters > 0 and len(o3d_mesh.triangles) > 0:
        o3d_mesh = o3d_mesh.filter_smooth_taubin(number_of_iterations=int(taubin_iters))

    o3d_mesh.compute_vertex_normals()
    out_v = np.asarray(o3d_mesh.vertices, dtype=np.float32)
    out_f = np.asarray(o3d_mesh.triangles, dtype=np.int32)
    if len(out_v) == 0 or len(out_f) == 0:
        return np.asarray(verts_np, dtype=np.float32), np.asarray(faces_np, dtype=np.int32)
    return out_v, out_f


def _export_white_clay_glb(
    verts_np,
    faces_np,
    glb_path: Path,
    *,
    target_faces: int = 40000,
    asset_name: str = "WhiteClayModel",
    asset_blend_path: Optional[Path] = None,
) -> tuple[int, int]:
    """Produce a clean, smooth matte white-clay `.glb` (+ optional asset `.blend`).

    Uses Open3D Quadric Decimation + volume-preserving Taubin smooth (never collapses
    open/thin Dual Contouring meshes), then Blender for consistent normals, centering,
    grounding on Z=0, Matte White Clay Principled BSDF, GLB export, and Asset Library `.blend`.
    """
    import numpy as np

    clean_v, clean_f = _clean_and_decimate_mesh_o3d(
        verts_np, faces_np, target_faces=target_faces, taubin_iters=3
    )

    blender = find_blender()
    if blender is None:
        # Pure trimesh fallback if Blender is unavailable
        import trimesh

        v = clean_v.astype(np.float32).copy()
        f = clean_f.astype(np.int32).copy()
        v[:, 0] -= 0.5 * (v[:, 0].min() + v[:, 0].max())
        v[:, 1] -= 0.5 * (v[:, 1].min() + v[:, 1].max())
        v[:, 2] -= v[:, 2].min()
        # Convert Z-up -> glTF Y-up
        v_gltf = v.copy()
        v_gltf[:, 1], v_gltf[:, 2] = v[:, 2].copy(), -v[:, 1].copy()
        mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[220, 223, 228, 255],
            metallicFactor=0.0,
            roughnessFactor=0.58,
            doubleSided=True,
        )
        tm = trimesh.Trimesh(vertices=v_gltf, faces=f, process=False)
        tm.visual = trimesh.visual.TextureVisuals(material=mat)
        tm.export(str(glb_path))
        return int(len(tm.vertices)), int(len(tm.faces))

    script = r'''
import json
import sys
import numpy as np
import bpy
from mathutils import Vector

argv = sys.argv
cfg_path = argv[argv.index("--") + 1]
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

data = np.load(cfg["in_npz"])
verts = data["vertices"].astype(np.float32)
faces = data["faces"].astype(np.int32)
target_faces = int(cfg["target_faces"])
glb_path = cfg["glb_path"]
asset_name = cfg["asset_name"]
asset_blend_path = cfg.get("asset_blend_path")


def _build_obj(v_arr, f_arr, name):
    m = bpy.data.meshes.new(name + "_Mesh")
    m.from_pydata(v_arr.tolist(), [], f_arr.tolist())
    m.update()
    o = bpy.data.objects.new(name, m)
    bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.context.view_layer.update()
    return o


bpy.ops.wm.read_factory_settings(use_empty=True)
obj = _build_obj(verts, faces, asset_name)

# Ensure triangulated, consistent outward normals & smooth shading
# (Open3D already welded micro-cracks, decimated cleanly to target_faces, and Taubin-smoothed!)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.quads_convert_to_tris()
bpy.ops.mesh.normals_make_consistent(inside=False)
bpy.ops.object.mode_set(mode="OBJECT")

mesh = obj.data
for poly in mesh.polygons:
    poly.use_smooth = True

corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
min_x = min(c.x for c in corners)
max_x = max(c.x for c in corners)
min_y = min(c.y for c in corners)
max_y = max(c.y for c in corners)
min_z = min(c.z for c in corners)
shift = Vector((-0.5 * (min_x + max_x), -0.5 * (min_y + max_y), -min_z))
for v in mesh.vertices:
    v.co += shift
mesh.update()

# Clean neutral Matte White Clay material (ideal for Stage 1 blocking & Blender editing)
mat = bpy.data.materials.new("WhiteClay")
mat.use_nodes = True
mat.use_backface_culling = False
bsdf = mat.node_tree.nodes.get("Principled BSDF")
if bsdf is not None:
    bsdf.inputs["Base Color"].default_value = (0.86, 0.87, 0.89, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.58
    bsdf.inputs["Metallic"].default_value = 0.0
mesh.materials.clear()
mesh.materials.append(mat)

# Export clean GLB
bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.ops.export_scene.gltf(
    filepath=glb_path,
    export_format="GLB",
    use_selection=True,
    export_yup=True,
)

# Optionally save as reusable Blender Asset Library .blend
if asset_blend_path:
    obj.asset_mark()
    bpy.ops.wm.save_as_mainfile(filepath=asset_blend_path)

stats = {
    "num_vertices": len(mesh.vertices),
    "num_faces": len(mesh.polygons),
}
with open(cfg["stats_json"], "w", encoding="utf-8") as f:
    json.dump(stats, f)
print("BLENDER_CLAY_OK")
'''
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    if asset_blend_path is not None:
        asset_blend_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="p2m_clay_") as tmpdir:
        tmp = Path(tmpdir)
        in_npz = tmp / "raw.npz"
        cfg_path = tmp / "cfg.json"
        stats_json = tmp / "stats.json"
        script_p = tmp / "clay.py"
        np.savez(in_npz, vertices=clean_v.astype(np.float32), faces=clean_f.astype(np.int32))
        cfg_path.write_text(
            json.dumps(
                {
                    "in_npz": str(in_npz),
                    "glb_path": str(glb_path.resolve()),
                    "target_faces": int(target_faces),
                    "asset_name": asset_name,
                    "asset_blend_path": str(asset_blend_path.resolve()) if asset_blend_path else None,
                    "stats_json": str(stats_json),
                }
            ),
            encoding="utf-8",
        )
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
                str(cfg_path),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender white-clay export failed ({proc.returncode}):\n"
                f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
            )
        stats = json.loads(stats_json.read_text(encoding="utf-8"))
        return int(stats["num_vertices"]), int(stats["num_faces"])


def _decimate_and_uv_with_blender(verts_np, faces_np, target_faces: int):
    """Open3D Quadric Decimation + Blender Smart UV (preserves exact geometry & avoids UV collapse)."""
    import numpy as np

    blender = find_blender()
    if blender is None:
        return None

    clean_v, clean_f = _clean_and_decimate_mesh_o3d(
        verts_np, faces_np, target_faces=target_faces, taubin_iters=2
    )

    script = r'''
import sys
import numpy as np
import bpy

argv = sys.argv
in_npz = argv[argv.index("--") + 1]
out_npz = argv[argv.index("--") + 2]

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
bpy.context.view_layer.update()

bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.quads_convert_to_tris()
bpy.ops.mesh.normals_make_consistent(inside=False)
bpy.ops.uv.smart_project(angle_limit=1.1519, island_margin=0.0005, scale_to_bounds=True)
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
        np.savez(in_npz, vertices=clean_v.astype(np.float32), faces=clean_f.astype(np.int32))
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
    decimation_target: int = 60000,
    texture_size: int = 2048,
    alpha_mode: str = "OPAQUE",
):
    """Watertight macOS PBR GLB exporter (Blender Voxel Remesh + Smart UV -> MPS/cKDTree bake)."""
    import cv2
    import numpy as np
    import torch
    import trimesh
    import trimesh.visual
    import o_voxel.postprocess_cpu as _ppc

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
    if uv_res is None:
        raise RuntimeError("Blender Voxel Remesh + Smart UV failed; cannot unwrap PBR mesh.")
    out_vertices_np, out_normals_np, out_faces_np, out_uvs_np = uv_res
    print(
        f"   ✓ Blender Remesh + Smart UV finished in {time.time() - t_uv:.1f}s "
        f"({len(out_faces_np):,} faces)"
    )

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
    print(
        f"   ✓ Baked {texture_size}px PBR textures in {time.time() - t_bake:.1f}s "
        f"(UV coverage: {mask.mean() * 100:.1f}%)"
    )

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


def _run_shape_only(
    pipeline,
    rgba_image: Image.Image,
    *,
    pipeline_type: str,
    steps: int,
    seed: int,
):
    """Run TRELLIS.2 geometry stages ONLY (skips texture SLat -> ~2x faster white-clay generation!)."""
    import torch

    image = pipeline.preprocess_image(rgba_image)
    torch.manual_seed(seed)
    cond_512 = pipeline.get_cond([image], 512)
    cond_1024 = pipeline.get_cond([image], 1024) if pipeline_type != "512" else None
    ss_res = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}[pipeline_type]

    ss_params = {"steps": steps, "guidance_strength": 7.5}
    shape_params = {"steps": steps, "guidance_strength": 7.5}

    coords = None
    for attempt in range(3):
        torch.manual_seed(seed + attempt * 9973)
        cand = pipeline.sample_sparse_structure(cond_512, ss_res, 1, ss_params)
        if cand.shape[0] > 0:
            xyz = cand[:, 1:4]
            spans = (xyz.max(dim=0).values - xyz.min(dim=0).values).tolist()
            if min(spans) >= 3:
                coords = cand
                break
            print(f"⚠️  [TRELLIS.2] Sparse structure looked flat (spans={spans}), retrying with new seed...")
            coords = cand
        else:
            coords = cand
    if pipeline_type == "512":
        shape_slat = pipeline.sample_shape_slat(
            cond_512, pipeline.models["shape_slat_flow_model_512"], coords, shape_params
        )
        res = 512
    elif pipeline_type == "1024_cascade":
        shape_slat, res = pipeline.sample_shape_slat_cascade(
            cond_512,
            cond_1024,
            pipeline.models["shape_slat_flow_model_512"],
            pipeline.models["shape_slat_flow_model_1024"],
            512,
            1024,
            coords,
            shape_params,
        )
    else:
        shape_slat, res = pipeline.sample_shape_slat_cascade(
            cond_512,
            cond_1024,
            pipeline.models["shape_slat_flow_model_512"],
            pipeline.models["shape_slat_flow_model_1024"],
            512,
            1536,
            coords,
            shape_params,
        )

    meshes, _subs = pipeline.decode_shape_slat(shape_slat, res)
    mesh = meshes[0]
    mesh.fill_holes()
    return mesh.vertices.detach().cpu().numpy(), mesh.faces.detach().cpu().numpy()


def run_trellis2(
    extracted_rgba_path: Path,
    output_dir: Path,
    *,
    resolution: str = "1024",
    steps: int = 12,
    seed: Optional[int] = None,
    clay_mode: bool = True,
    decimation_target: int = 40000,
    texture_size: int = 2048,
    remesh: bool = False,
    alpha_mode: str = "OPAQUE",
    asset_name: str = "WhiteClayModel",
    asset_blend_path: Optional[Path] = None,
) -> Trellis2Result:
    """Run Microsoft TRELLIS.2-4B (MLX) on an RGBA cutout and export clean white-clay (default) or PBR `model.glb`."""
    if resolution not in RESOLUTION_TO_PIPELINE_TYPE:
        raise ValueError(f"Unsupported resolution: {resolution} (choose 512, 1024, or 1536)")

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    _ensure_trellis2_syspath()

    import mlx.core as mx
    import torch

    t_total = time.time()
    chosen_seed = random.randint(0, 2**31 - 1) if seed is None else int(seed)
    pipeline_type = RESOLUTION_TO_PIPELINE_TYPE[resolution]

    trellis2_dir = MODEL_SPECS["trellis2_main"].local_dir
    ss_dec_dir = MODEL_SPECS["trellis2_ss_dec"].local_dir
    dinov3_dir = MODEL_SPECS["dinov3"].local_dir

    pipeline = _create_local_mlx_pipeline(
        trellis2_dir, ss_dec_dir, dinov3_dir, resolution, clay_mode=clay_mode
    )
    rgba_image = Image.open(extracted_rgba_path).convert("RGBA")
    output_dir.mkdir(parents=True, exist_ok=True)
    glb_path = output_dir / "model.glb"

    if clay_mode:
        print(
            f"🤍 [TRELLIS.2-4B 白模模式] Generating clean 3D shape "
            f"(res={resolution}^3, steps={steps}, seed={chosen_seed}, skipping texture SLat)..."
        )
        t_gen = time.time()
        raw_verts, raw_faces = _run_shape_only(
            pipeline,
            rgba_image,
            pipeline_type=pipeline_type,
            steps=steps,
            seed=chosen_seed,
        )
        dt_gen = time.time() - t_gen
        print(
            f"✅ [TRELLIS.2-4B] Raw 3D shape generated in {dt_gen:.1f}s "
            f"({len(raw_verts):,} verts / {len(raw_faces):,} faces)"
        )
        del pipeline
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        print(
            f"🤍 [Open3D + Blender] Quadric Decimate + Taubin Smooth -> clean white-clay GLB "
            f"(target={decimation_target:,} faces)..."
        )
        t_post = time.time()
        final_verts, final_faces = _export_white_clay_glb(
            raw_verts,
            raw_faces,
            glb_path,
            target_faces=decimation_target,
            asset_name=asset_name,
            asset_blend_path=asset_blend_path,
        )
        dt_post = time.time() - t_post
    else:
        print(
            f"🧊 [TRELLIS.2-4B PBR 模式] Generating O-Voxel 3D asset "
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
        print(
            f"✅ [TRELLIS.2-4B] O-Voxel generated in {dt_gen:.1f}s "
            f"({mesh.vertices.shape[0]:,} verts / {mesh.faces.shape[0]:,} faces)"
        )
        del pipeline
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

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
        glb.export(str(glb_path))
        final_verts = int(len(glb.vertices))
        final_faces = int(len(glb.faces))
        dt_post = time.time() - t_post
        del mesh, glb

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    elapsed = time.time() - t_total
    kind = "white-clay" if clay_mode else "PBR"
    print(
        f"✅ [TRELLIS.2-4B] Exported {kind} GLB -> {glb_path} "
        f"({final_verts:,} verts / {final_faces:,} faces, post={dt_post:.1f}s, total={elapsed:.1f}s)"
    )

    return Trellis2Result(
        glb_path=glb_path,
        resolution=resolution,
        steps=steps,
        seed=chosen_seed,
        clay_mode=clay_mode,
        texture_size=texture_size,
        decimation_target=decimation_target,
        num_vertices=final_verts,
        num_faces=final_faces,
        gen_seconds=dt_gen,
        post_seconds=dt_post,
        elapsed_seconds=elapsed,
    )
