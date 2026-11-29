#!/usr/bin/env python3
"""
Unit & integration tests for the reusable 2-stage Blender + Wan 2.1 VACE studio pipeline:
  - studio_assets.py (Dual Asset Library: assets/{characters,props,scenes,motions} + shots/)
  - p2m_trellis2.py (clean white-clay default + Blender Voxel Remesh & Decimate export)
  - stage1_scene.py (Depth -> Z-up 3D white-clay scene mesh)
  - stage2_assets.py & stage2_workflow.py (Wan 2.1 VACE 1.3B/14B + SeedVR2 ComfyUI workflow JSON,
    multi-reference collage, depth+pose control video blending)
  - stage2_render.py (prompt assembly & dry-run workflow generation)
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import imageio.v3 as iio
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import studio_assets
from stage2_assets import STAGE2_MODELS, required_keys_for_tier
from stage2_render import compose_stage2_prompt
from stage2_workflow import (
    align_wan_frames,
    align_wan_size,
    blend_control_videos,
    build_vace_workflow,
    compose_reference_collage,
)


class TestStudioAssets(unittest.TestCase):
    def test_save_list_and_load_asset_packs_and_shots(self):
        with tempfile.TemporaryDirectory(prefix="studio_assets_test_") as tmp:
            root = Path(tmp)
            assets_dir = root / "assets"
            shots_dir = root / "shots"
            src_img = root / "hero_ref.png"
            src_glb = root / "hero.glb"
            Image.new("RGB", (64, 64), (120, 160, 200)).save(src_img)
            src_glb.write_bytes(b"glTF_dummy_bytes")

            with mock.patch.object(studio_assets, "ASSETS_DIR", assets_dir), \
                 mock.patch.object(studio_assets, "SHOTS_DIR", shots_dir):
                pack = studio_assets.save_asset_pack(
                    category="characters",
                    name="Hero One!",
                    ref_image=src_img,
                    glb_path=src_glb,
                    description="young explorer in jacket",
                    extra={"profile": "female_slim"},
                    assets_dir=assets_dir,
                )
                self.assertEqual(pack.name, "Hero_One")
                self.assertTrue((pack / "ref.png").is_file())
                self.assertTrue((pack / "model.glb").is_file())
                self.assertTrue((pack / "meta.json").is_file())

                listed = studio_assets.list_assets("characters", assets_dir=assets_dir)
                self.assertEqual([p.name for p in listed], ["Hero_One"])

                meta = studio_assets.load_asset_meta("characters", "Hero_One", assets_dir=assets_dir)
                self.assertEqual(meta["description"], "young explorer in jacket")
                self.assertEqual(meta["profile"], "female_slim")

                shot_dir = shots_dir / "shot_alpha"
                studio_assets.save_shot_config(shot_dir, {"shot": "shot_alpha", "fps": 16})
                self.assertEqual([p.name for p in studio_assets.list_shots(shots_dir=shots_dir)], ["shot_alpha"])
                loaded = studio_assets.load_shot_config(shot_dir)
                self.assertEqual(loaded["fps"], 16)


class TestStage2WorkflowAndAssets(unittest.TestCase):
    def test_alignment_helpers(self):
        self.assertEqual(align_wan_size(835, 485), (832, 480))
        self.assertEqual(align_wan_size(100, 100), (256, 256))
        self.assertEqual(align_wan_frames(81), 81)
        self.assertEqual(align_wan_frames(17), 17)
        self.assertEqual(align_wan_frames(16), 17)
        self.assertEqual((align_wan_frames(50) - 1) % 4, 0)

    def test_required_keys_for_tiers(self):
        fast_keys = required_keys_for_tier("fast", use_speed_lora=True, upscale_with_seedvr2=False)
        self.assertIn("vace_1_3b_fp16", fast_keys)
        self.assertIn("causvid_1_3b_lora", fast_keys)
        self.assertIn("umt5_xxl_fp16", fast_keys)
        self.assertNotIn("seedvr2_dit", fast_keys)

        qual_keys = required_keys_for_tier("quality", use_speed_lora=True, upscale_with_seedvr2=True)
        self.assertIn("vace_14b_q4km", qual_keys)
        self.assertIn("lightx2v_14b_lora", qual_keys)
        self.assertIn("seedvr2_dit", qual_keys)
        self.assertIn("seedvr2_vae", qual_keys)

        no_lora = required_keys_for_tier("fast", use_speed_lora=False, upscale_with_seedvr2=False)
        self.assertNotIn("causvid_1_3b_lora", no_lora)

    def test_compose_reference_collage(self):
        with tempfile.TemporaryDirectory(prefix="collage_test_") as tmp:
            root = Path(tmp)
            imgs = []
            for idx, color in enumerate([(220, 60, 60), (60, 220, 60), (60, 60, 220), (220, 220, 60)]):
                p = root / f"ref_{idx}.png"
                Image.new("RGB", (128, 128), color).save(p)
                imgs.append((f"ref_{idx}", p))

            for count in (1, 2, 4):
                out = root / f"collage_{count}.png"
                res = compose_reference_collage(imgs[:count], out, width=832, height=480)
                self.assertEqual(res, out)
                self.assertTrue(out.is_file())
                with Image.open(out) as im:
                    self.assertEqual(im.size, (832, 480))

    def test_blend_control_videos(self):
        with tempfile.TemporaryDirectory(prefix="blend_test_") as tmp:
            root = Path(tmp)
            depth_mp4 = root / "depth.mp4"
            pose_mp4 = root / "pose.mp4"
            out_mp4 = root / "blend.mp4"

            depth_arr = np.full((5, 64, 96, 3), 100, dtype=np.uint8)
            pose_arr = np.zeros((5, 64, 96, 3), dtype=np.uint8)
            pose_arr[:, 20:40, 40:56, 0] = 255  # bright red limb on black background

            iio.imwrite(str(depth_mp4), depth_arr, fps=16, codec="libx264", macro_block_size=1)
            iio.imwrite(str(pose_mp4), pose_arr, fps=16, codec="libx264", macro_block_size=1)

            blend_control_videos(depth_mp4, pose_mp4, out_mp4, fps=16)
            self.assertTrue(out_mp4.is_file())
            out_arr = iio.imread(str(out_mp4))
            self.assertEqual(out_arr.shape[0], 5)
            self.assertEqual(out_arr.shape[1:3], (64, 96))
            # Limb region should have noticeably higher red channel than background
            self.assertGreater(float(out_arr[0, 30, 48, 0]), float(out_arr[0, 5, 5, 0]) + 40.0)

    def test_build_vace_workflow_fast_and_quality_and_seedvr2(self):
        wf_fast = build_vace_workflow(
            prompt="cinematic street walk",
            control_video_name="ctrl.mp4",
            reference_image_name="ref.png",
            tier="fast",
            width=832,
            height=480,
            length_frames=81,
            use_speed_lora=True,
            upscale_with_seedvr2=False,
        )
        self.assertEqual(wf_fast["1"]["class_type"], "UNETLoader")
        self.assertEqual(wf_fast["1"]["inputs"]["unet_name"], STAGE2_MODELS["vace_1_3b_fp16"].comfy_filename)
        self.assertEqual(wf_fast["2"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(wf_fast["4"]["inputs"]["type"], "wan")
        self.assertEqual(wf_fast["11"]["class_type"], "WanVaceToVideo")
        self.assertEqual(wf_fast["11"]["inputs"]["reference_image"], ["10", 0])
        self.assertEqual(wf_fast["13"]["class_type"], "TrimVideoLatent")
        self.assertEqual(wf_fast["13"]["inputs"]["trim_amount"], ["11", 3])
        self.assertEqual(wf_fast["15"]["inputs"]["images"], ["14", 0])
        self.assertNotIn("32", wf_fast)

        wf_qual = build_vace_workflow(
            prompt="cinematic portrait dolly in",
            control_video_name="ctrl.mp4",
            reference_image_name=None,
            tier="quality",
            width=832,
            height=480,
            length_frames=49,
            use_speed_lora=True,
            upscale_with_seedvr2=True,
        )
        self.assertEqual(wf_qual["1"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(wf_qual["1"]["inputs"]["unet_name"], STAGE2_MODELS["vace_14b_q4km"].comfy_filename)
        self.assertNotIn("10", wf_qual)
        self.assertNotIn("reference_image", wf_qual["11"]["inputs"])
        self.assertEqual(wf_qual["30"]["class_type"], "SeedVR2LoadDiTModel")
        self.assertEqual(wf_qual["31"]["class_type"], "SeedVR2LoadVAEModel")
        self.assertEqual(wf_qual["32"]["class_type"], "SeedVR2VideoUpscaler")
        self.assertEqual(wf_qual["15"]["inputs"]["images"], ["32", 0])
        # SeedVR2 batch_size must be 4n + 1
        self.assertEqual((wf_qual["32"]["inputs"]["batch_size"] - 1) % 4, 0)

    def test_compose_stage2_prompt(self):
        prompt = compose_stage2_prompt(
            scene_base_desc="modern plaza with glass buildings",
            scene_detail="wet stone tiles after rain",
            lighting_desc="golden hour warm light",
            character_details=[
                {
                    "base_desc": "woman in beige coat",
                    "fine_detail": "soft smile, windswept hair",
                    "action": "walk_toward_camera",
                },
                {
                    "base_desc": "tall man with backpack",
                    "fine_detail": "navy jacket, natural stride",
                    "action": "walk_left_to_right",
                },
            ],
            prop_names=["street_bench"],
            camera_preset="dolly_in",
            lens_desc="35mm cinema lens",
        )
        self.assertIn("modern plaza with glass buildings", prompt)
        self.assertIn("wet stone tiles after rain", prompt)
        self.assertIn("Character 1 (walk toward camera)", prompt)
        self.assertIn("Character 2 (walk left to right)", prompt)
        self.assertIn("street_bench", prompt)
        self.assertIn("dolly in", prompt)


if __name__ == "__main__":
    unittest.main()
