from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import p2m_assets
import p2m_blender
import p2m_body
import p2m_gen
import p2m_segment
import p2m_trellis2
import sam3d_mac_patch

SAM3D_VENV_ONLY = "needs .venv-sam3d packages; run: .venv-sam3d/bin/python -m pytest tests/test_p2m.py"


def test_sam3d_body_patch_is_idempotent_and_removes_hardcoded_cuda():
    repo = p2m_assets.THIRD_PARTY_DIR / "sam-3d-body"
    if not repo.exists():
        pytest.skip("third_party/sam-3d-body not cloned")

    modified = sam3d_mac_patch.patch_sam3d_body(repo)
    assert modified == []

    estimator_text = (repo / "sam_3d_body" / "sam_3d_body_estimator.py").read_text(encoding="utf-8")
    assert 'recursive_to(batch, "cuda")' not in estimator_text
    assert "recursive_to(batch, self.device)" in estimator_text

    meta_text = (repo / "sam_3d_body" / "models" / "meta_arch" / "sam3d_body.py").read_text(encoding="utf-8")
    assert ".cuda()" not in meta_text
    assert 'recursive_to(batch_lhand, "cuda")' not in meta_text
    assert 'recursive_to(batch_rhand, "cuda")' not in meta_text

    mhr_head_text = (repo / "sam_3d_body" / "models" / "heads" / "mhr_head.py").read_text(encoding="utf-8")
    assert "if _orig_dev.type == 'mps':" in mhr_head_text


def test_p2m_assets_groups_and_resolution():
    default_specs = p2m_assets.resolve_specs(["default"])
    assert [s.key for s in default_specs] == [
        "trellis2_main",
        "trellis2_ss_dec",
        "dinov3",
        "grounding_dino",
        "sam2",
        "depth_anything",
    ]
    assert all(not s.gated_possible for s in default_specs)

    stage1_specs = p2m_assets.resolve_specs(["stage1"])
    assert [s.key for s in stage1_specs] == ["depth_anything"]

    trellis_specs = p2m_assets.resolve_specs(["trellis2"])
    assert [s.key for s in trellis_specs] == ["trellis2_main", "trellis2_ss_dec", "dinov3"]

    backup_specs = p2m_assets.resolve_specs(["hunyuan3d"])
    assert [s.key for s in backup_specs] == ["hunyuan3d"]

    body_specs = p2m_assets.resolve_specs(["body"])
    help_text = p2m_assets.format_gated_access_help(body_specs)
    assert "https://huggingface.co/facebook/sam-3d-body-dinov3" in help_text


def test_trellis2_local_ckpt_resolution(tmp_path):
    t2_dir = tmp_path / "TRELLIS.2-4B"
    (t2_dir / "ckpts").mkdir(parents=True)
    (t2_dir / "ckpts" / "flow.json").write_text("{}", encoding="utf-8")

    ss_dir = tmp_path / "TRELLIS-image-large"
    (ss_dir / "ckpts").mkdir(parents=True)
    (ss_dir / "ckpts" / "ss_dec_conv3d_16l8_fp16.json").write_text("{}", encoding="utf-8")

    assert p2m_trellis2._resolve_local_ckpt("ckpts/flow", t2_dir, ss_dir) == str(t2_dir / "ckpts" / "flow")
    assert (
        p2m_trellis2._resolve_local_ckpt(
            "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16",
            t2_dir,
            ss_dir,
        )
        == str(ss_dir / "ckpts" / "ss_dec_conv3d_16l8_fp16")
    )


def test_sparse_trilinear_sampler_snaps_missed_texels():
    import torch

    coords = torch.tensor([[5, 5, 5], [5, 5, 6]], dtype=torch.int32)
    attrs = torch.tensor([[1.0, 0.2, 0.0], [0.0, 0.8, 1.0]], dtype=torch.float32)
    grid_size = torch.tensor([16, 16, 16], dtype=torch.int32)
    aabb = torch.tensor([[0.0, 0.0, 0.0], [16.0, 16.0, 16.0]], dtype=torch.float32)
    vs = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)

    # Point 0: exact midpoint between (5,5,5) and (5,5,6); Point 1: far outside shell -> must snap (not black!)
    query = torch.tensor([[5.0, 5.0, 5.5], [10.0, 10.0, 10.0]], dtype=torch.float32)
    sampled = p2m_trellis2._sparse_trilinear_sample_3d(attrs, coords, grid_size, query, vs, aabb)
    assert np.allclose(sampled[0].numpy(), [0.5, 0.5, 0.5], atol=1e-5)
    assert np.allclose(sampled[1].numpy(), [0.0, 0.8, 1.0], atol=1e-5)


def test_segmentation_prompt_bbox_and_artifacts(tmp_path):
    assert p2m_segment.format_gdino_prompt("Red Backpack") == "red backpack."
    assert p2m_segment.format_gdino_prompt("character.") == "character."

    img = Image.new("RGB", (64, 48), color=(30, 60, 90))
    mask = np.zeros((48, 64), dtype=bool)
    mask[10:30, 20:50] = True

    bbox = p2m_segment.compute_tight_bbox(mask)
    assert bbox.tolist() == [20.0, 10.0, 50.0, 30.0]

    mask_p, ext_p, ov_p = p2m_segment.save_segmentation_artifacts(img, mask, bbox, tmp_path)
    assert mask_p.is_file()
    assert ext_p.is_file()
    assert ov_p.is_file()

    rgba = np.array(Image.open(ext_p))
    assert rgba.shape == (48, 64, 4)
    assert rgba[15, 25, 3] == 255
    assert rgba[0, 0, 3] == 0


def test_opencv_to_blender_coords_and_grounding():
    pts = np.array(
        [
            [0.0, -1.0, 2.0],
            [0.0, 0.5, 2.0],
            [1.0, 0.0, 2.0],
        ],
        dtype=np.float32,
    )
    bl = p2m_body.opencv_to_blender_coords(pts)
    assert np.allclose(bl[0], [0.0, 2.0, 1.0])
    assert np.allclose(bl[1], [0.0, 2.0, -0.5])
    assert np.allclose(bl[2], [1.0, 2.0, 0.0])

    verts_g, kps_g = p2m_body.ground_mesh_and_keypoints(bl, bl.copy())
    assert pytest.approx(float(verts_g[:, 2].min()), abs=1e-6) == 0.0
    assert kps_g is not None
    assert np.allclose(verts_g, kps_g)


def test_required_model_keys_and_cli_parsing():
    assert p2m_gen.required_model_keys("trellis2", "red chair", "auto") == ["gdino-sam2", "trellis2"]
    assert p2m_gen.required_model_keys("trellis2", "", "auto") == ["trellis2"]
    assert p2m_gen.required_model_keys("hunyuan3d", "character", "auto") == ["gdino-sam2", "hunyuan3d"]
    assert p2m_gen.required_model_keys("body", "person", "sam3") == ["sam3", "body"]
    assert p2m_gen.required_model_keys("trellis2", "person", "rembg") == ["trellis2"]

    parser = p2m_gen.build_parser()
    args = parser.parse_args(
        [
            "--image", "images/char1.png",
            "--mode", "trellis2",
            "--prompt", "character",
            "--resolution", "512",
            "--steps", "12",
            "--save-blend",
        ]
    )
    assert args.mode == "trellis2"
    assert args.prompt == "character"
    assert args.resolution == "512"
    assert args.steps == 12
    assert args.save_blend is True


def test_blender_real_body_rig_and_objects_blend(tmp_path):
    GLTF2 = pytest.importorskip("pygltflib", reason=SAM3D_VENV_ONLY).GLTF2
    blender = p2m_blender.find_blender()
    if blender is None:
        pytest.skip("Blender not installed")

    verts = np.array(
        [
            [-0.25, -0.15, 0.0],
            [0.25, -0.15, 0.0],
            [0.25, 0.15, 0.0],
            [-0.25, 0.15, 0.0],
            [-0.25, -0.15, 1.7],
            [0.25, -0.15, 1.7],
            [0.25, 0.15, 1.7],
            [-0.25, 0.15, 1.7],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    kps = np.zeros((70, 3), dtype=np.float32)
    kps[:, 2] = 1.0
    kps[0] = [0.0, -0.05, 1.62]
    kps[69] = [0.0, 0.0, 1.48]
    kps[5] = [-0.2, 0.0, 1.42]
    kps[6] = [0.2, 0.0, 1.42]
    kps[7] = [-0.25, 0.0, 1.15]
    kps[8] = [0.25, 0.0, 1.15]
    kps[62] = [-0.25, 0.0, 0.90]
    kps[41] = [0.25, 0.0, 0.90]
    kps[9] = [-0.12, 0.0, 0.92]
    kps[10] = [0.12, 0.0, 0.92]
    kps[11] = [-0.12, 0.0, 0.50]
    kps[12] = [0.12, 0.0, 0.50]
    kps[13] = [-0.12, 0.0, 0.08]
    kps[14] = [0.12, 0.0, 0.08]
    kps[15] = [-0.12, -0.1, 0.02]
    kps[18] = [0.12, -0.1, 0.02]

    npz_path = tmp_path / "body_data.npz"
    np.savez(npz_path, vertices=verts, faces=faces, keypoints_3d=kps)

    glb_path = tmp_path / "model.glb"
    blend_path = tmp_path / "scene.blend"
    out_glb, out_blend = p2m_blender.rig_body_with_blender(npz_path, glb_path, blend_path)
    assert out_glb.is_file() and out_glb.stat().st_size > 1000
    assert out_blend is not None and out_blend.is_file() and out_blend.stat().st_size > 10000

    gltf = GLTF2().load(str(out_glb))
    assert len(gltf.meshes) >= 1
    assert len(gltf.skins) >= 1
    assert len(gltf.skins[0].joints) >= 10

    obj_blend = tmp_path / "objects_scene.blend"
    preview_png = tmp_path / "preview.png"
    p2m_blender.render_preview_sheet(
        out_glb,
        preview_png,
        blend_path=obj_blend,
        view_size=128,
        samples=4,
    )
    assert obj_blend.is_file() and obj_blend.stat().st_size > 10000
    assert preview_png.is_file()
    assert Image.open(preview_png).size == (256, 256)


def test_white_clay_export_preserves_3d_volume_and_hits_target(tmp_path):
    """Ensure Open3D quadric decimation + Blender white-clay GLB preserves 3D bounds without collapsing."""
    trimesh = pytest.importorskip("trimesh", reason=SAM3D_VENV_ONLY)
    pytest.importorskip("open3d", reason=SAM3D_VENV_ONLY)

    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.45)  # 1280 faces
    verts = np.asarray(sphere.vertices, dtype=np.float32)
    faces = np.asarray(sphere.faces, dtype=np.int32)

    glb_path = tmp_path / "clay.glb"
    blend_path = tmp_path / "asset.blend"
    n_verts, n_faces = p2m_trellis2._export_white_clay_glb(
        verts,
        faces,
        glb_path,
        target_faces=400,
        asset_name="TestClaySphere",
        asset_blend_path=blend_path,
    )
    assert glb_path.is_file() and glb_path.stat().st_size > 1000
    assert n_verts > 100
    assert 200 <= n_faces <= 450

    scene = trimesh.load(str(glb_path))
    geom = list(scene.geometry.values())[0] if hasattr(scene, "geometry") else scene
    extents = geom.vertices.max(axis=0) - geom.vertices.min(axis=0)
    # All three axes must remain > 0.65 (no collapsed thin plane)
    assert float(extents.min()) > 0.65
    # Grounded cleanly at Y=0 in glTF Y-up space
    assert abs(float(geom.vertices[:, 1].min())) < 0.02


def test_gen_p2m_shell_help():
    root = p2m_assets.ROOT_DIR
    proc = subprocess.run(
        ["bash", str(root / "gen-p2m.sh"), "--help"],
        capture_output=True,
        text=True,
        cwd=str(root),
        timeout=30,
    )
    assert proc.returncode == 0
    assert "--mode" in proc.stdout
    assert "trellis2" in proc.stdout
    assert "hunyuan3d" in proc.stdout
    assert "--prompt" in proc.stdout
    assert "--open-blender" in proc.stdout
