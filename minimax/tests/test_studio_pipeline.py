#!/usr/bin/env python3
"""
Unit & integration tests for the reusable 2-stage Blender + MiniMax pi-H3 Fun ControlNet pipeline:
  - studio_assets.py (Dual Asset Library: assets/{characters,props,scenes,motions} + shots/)
  - stage2_assets.py & stage2_workflow.py (pi-H3 4-step/2-step + MiniMaxH3FunControlNetApply
    + SeedVR2 3B upscaler ComfyUI API workflow JSON, 17k+5 frame resampling & control video prep)
  - stage2_render.py (Stage 1 + Stage 2 prompt assembly)
"""

from __future__ import annotations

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
from stage2_assets import FUN_CONTROLNET_NAME, STAGE2_MODELS, required_keys_for_stage2
from stage2_render import compose_stage2_prompt
from stage2_workflow import (
    align_h3_frames,
    align_h3_size,
    build_pih3_control_workflow,
    prepare_control_video,
    slice_control_video_segments,
    split_h3_segments,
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
                studio_assets.save_shot_config(shot_dir, {"shot": "shot_alpha", "fps": 24})
                self.assertEqual([p.name for p in studio_assets.list_shots(shots_dir=shots_dir)], ["shot_alpha"])
                loaded = studio_assets.load_shot_config(shot_dir)
                self.assertEqual(loaded["fps"], 24)


class TestStage2PiH3ControlWorkflow(unittest.TestCase):
    def test_h3_alignment_helpers(self):
        self.assertEqual(align_h3_size(672, 384), (672, 384))
        self.assertEqual(align_h3_size(835, 485), (832, 480))
        self.assertEqual(align_h3_size(100, 100), (256, 256))
        self.assertEqual(align_h3_frames(22), 22)
        self.assertEqual(align_h3_frames(73), 73)
        self.assertEqual(align_h3_frames(124), 124)
        self.assertEqual(align_h3_frames(17), 22)
        self.assertEqual((align_h3_frames(60) - 5) % 17, 0)
        segs_20s = split_h3_segments(20.0)
        self.assertEqual(len(segs_20s), 4)
        self.assertTrue(all((f - 5) % 17 == 0 for f in segs_20s))
        self.assertAlmostEqual(sum(segs_20s) / 24.0, 20.67, delta=1.0)

    def test_slice_control_video_segments(self):
        with tempfile.TemporaryDirectory(prefix="h3_slice_test_") as tmp:
            root = Path(tmp)
            ctrl = root / "ctrl.mp4"
            arr = np.full((30, 64, 96, 3), 128, dtype=np.uint8)
            iio.imwrite(str(ctrl), arr, fps=24, codec="libx264", macro_block_size=1)
            segs = slice_control_video_segments(ctrl, [22, 22], root / "segs", fps=24)
            self.assertEqual(len(segs), 2)
            for sp in segs:
                self.assertEqual(iio.imread(str(sp)).shape[0], 22)

    def test_required_keys_for_stage2(self):
        base = required_keys_for_stage2(steps=4, upscale_with_seedvr2=False)
        self.assertIn("pih3_unet", base)
        self.assertIn("pih3_adapter_4step", base)
        self.assertIn("h3_fun_controlnet", base)
        self.assertNotIn("seedvr2_dit", base)

        upscaled = required_keys_for_stage2(steps=2, upscale_with_seedvr2=True)
        self.assertIn("pih3_adapter_2step", upscaled)
        self.assertIn("h3_fun_controlnet", upscaled)
        self.assertIn("seedvr2_dit", upscaled)
        self.assertIn("seedvr2_vae", upscaled)

    def test_prepare_control_video_resamples_and_blends(self):
        with tempfile.TemporaryDirectory(prefix="h3_ctrl_test_") as tmp:
            root = Path(tmp)
            depth_mp4 = root / "depth.mp4"
            pose_mp4 = root / "pose.mp4"

            depth_arr = np.full((10, 64, 96, 3), 100, dtype=np.uint8)
            pose_arr = np.zeros((10, 64, 96, 3), dtype=np.uint8)
            pose_arr[:, 20:40, 40:56, 0] = 255

            iio.imwrite(str(depth_mp4), depth_arr, fps=24, codec="libx264", macro_block_size=1)
            iio.imwrite(str(pose_mp4), pose_arr, fps=24, codec="libx264", macro_block_size=1)

            out_depth = prepare_control_video(
                depth_mp4, pose_mp4, "depth", root / "out_depth.mp4", target_frames=22, fps=24
            )
            arr_d = iio.imread(str(out_depth))
            self.assertEqual(arr_d.shape[0], 22)

            out_blend = prepare_control_video(
                depth_mp4, pose_mp4, "depth+pose", root / "out_blend.mp4", target_frames=39, fps=24
            )
            arr_b = iio.imread(str(out_blend))
            self.assertEqual(arr_b.shape[0], 39)
            self.assertGreater(float(arr_b[0, 30, 48, 0]), float(arr_b[0, 5, 5, 0]) + 40.0)

    def test_build_pih3_control_workflow_with_and_without_seedvr2(self):
        wf = build_pih3_control_workflow(
            prompt="cinematic European street walk",
            control_video_name="ctrl_depth.mp4",
            width=672,
            height=384,
            length_frames=73,
            steps=4,
            control_strength=0.80,
            upscale_with_seedvr2=False,
        )
        self.assertEqual(wf["1"]["class_type"], "UNETLoader")
        self.assertEqual(wf["2"]["class_type"], "Load LakonLab Adapter")
        self.assertEqual(wf["5"]["class_type"], "ModelPatchLoader")
        self.assertEqual(wf["5"]["inputs"]["name"], FUN_CONTROLNET_NAME)
        self.assertEqual(wf["11"]["class_type"], "MiniMaxH3FunControlNetApply")
        self.assertEqual(wf["11"]["inputs"]["control_video"], ["10", 0])
        self.assertEqual(wf["12"]["class_type"], "MiniMaxH3ImageToVideo")
        self.assertEqual(wf["12"]["inputs"]["length"], 73)
        self.assertEqual(wf["14"]["class_type"], "pi-Flow Scheduler")
        self.assertEqual(wf["14"]["inputs"]["model"], ["11", 0])
        self.assertEqual(wf["15"]["inputs"]["model"], ["11", 0])
        self.assertEqual(wf["18"]["class_type"], "DWD Decode")
        self.assertEqual(wf["19"]["class_type"], "VAEDecodeAudio")
        self.assertEqual(wf["20"]["inputs"]["images"], ["18", 0])
        self.assertEqual(wf["20"]["inputs"]["audio"], ["19", 0])
        self.assertEqual(wf["20"]["inputs"]["fps"], 24.0)
        self.assertNotIn("32", wf)

        wf_up = build_pih3_control_workflow(
            prompt="cinematic portrait dolly in",
            control_video_name="ctrl_depth.mp4",
            width=832,
            height=480,
            length_frames=124,
            steps=4,
            first_frame_image="start.png",
            upscale_with_seedvr2=True,
        )
        self.assertEqual(wf_up["21"]["class_type"], "LoadImage")
        self.assertEqual(wf_up["12"]["inputs"]["first_frame"], ["22", 0])
        self.assertEqual(wf_up["30"]["class_type"], "SeedVR2LoadDiTModel")
        self.assertEqual(wf_up["31"]["class_type"], "SeedVR2LoadVAEModel")
        self.assertEqual(wf_up["32"]["class_type"], "SeedVR2VideoUpscaler")
        self.assertEqual(wf_up["20"]["inputs"]["images"], ["32", 0])
        self.assertEqual((wf_up["32"]["inputs"]["batch_size"] - 1) % 4, 0)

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
            audio_desc="soft footsteps and gentle city breeze",
            user_extra_prompt="shallow focus transition",
        )
        self.assertIn("modern plaza with glass buildings", prompt)
        self.assertIn("wet stone tiles after rain", prompt)
        self.assertIn("Person 1", prompt)
        self.assertIn("walking naturally forward toward the camera", prompt)
        self.assertIn("Person 2", prompt)
        self.assertIn("street_bench", prompt)
        self.assertIn("dolly-in", prompt)
        self.assertIn("Audio: soft footsteps", prompt)


if __name__ == "__main__":
    unittest.main()
