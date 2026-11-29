#!/usr/bin/env python3
"""
Stage 1 Interactive Blender 3D Director (`./stage1-shoot.sh`).

Flow:
  1. Choose or create a shot (`shots/<shot_name>/`).
  2. Choose a reusable scene (`assets/scenes/`) OR pick a scene description
     photo from `images/` (buildings / landscape / location / props) -> builds
     a reusable 3D white-clay scene automatically via Depth-Anything-V2.
  3. Choose 1..N reusable characters (`assets/characters/`) OR pick multiple
     character photos from `images/` + key traits -> creates distinct,
     articulated white-clay humanoid character rigs saved for reuse!
  4. Optionally add 0..N reusable white-clay props (`assets/props/`).
  5. Choose character walk paths/actions, camera movement (dolly_in, follow,
     orbit, etc.), resolution, and duration (default 81 frames @ 16fps for Wan VACE).
  6. Assembles `shots/<shot_name>/shot.blend` and rapidly renders:
       - `stage1/draft.mp4`       (clean white-clay blocking preview, auto-opened!)
       - `stage1/depth.mp4`       (normalized Z-Depth guide for Stage 2 Wan VACE)
       - `stage1/pose.mp4`        (OpenPose-style 3D-projected skeleton guide)
       - `stage1/first_frame.png` (first frame preview)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from p2m_assets import ROOT_DIR
from p2m_blender import find_blender, open_in_blender, open_preview_image
from p2m_gen import IMAGES_DIR, fzf_pick, list_images, safe_slug
from stage1_scene import build_reusable_scene_from_image
from studio_assets import (
    ASSETS_DIR,
    SHOTS_DIR,
    asset_dir,
    ensure_library_dirs,
    list_assets,
    list_shots,
    load_asset_meta,
    load_shot_config,
    save_asset_pack,
    save_shot_config,
    shot_dir,
)

CHARACTER_PROFILES: Dict[str, Dict[str, float]] = {
    "female_slim": {"height": 1.64, "shoulder_w": 0.36, "hip_w": 0.32, "waist_w": 0.23, "head_r": 0.105, "limb_r": 0.044, "hair_len": 0.32},
    "female_avg": {"height": 1.68, "shoulder_w": 0.39, "hip_w": 0.35, "waist_w": 0.26, "head_r": 0.108, "limb_r": 0.048, "hair_len": 0.22},
    "male_athletic": {"height": 1.80, "shoulder_w": 0.47, "hip_w": 0.34, "waist_w": 0.30, "head_r": 0.115, "limb_r": 0.056, "hair_len": 0.06},
    "male_avg": {"height": 1.76, "shoulder_w": 0.44, "hip_w": 0.35, "waist_w": 0.31, "head_r": 0.114, "limb_r": 0.053, "hair_len": 0.06},
    "tall": {"height": 1.88, "shoulder_w": 0.48, "hip_w": 0.36, "waist_w": 0.32, "head_r": 0.118, "limb_r": 0.056, "hair_len": 0.08},
    "petite": {"height": 1.54, "shoulder_w": 0.34, "hip_w": 0.30, "waist_w": 0.22, "head_r": 0.102, "limb_r": 0.041, "hair_len": 0.26},
}

ACTION_LABELS = {
    "walk_toward_camera": "朝鏡頭走來（walk_toward_camera）",
    "walk_forward": "往前／朝場景深處走（walk_forward）",
    "walk_left_to_right": "從左往右走過（walk_left_to_right）",
    "walk_right_to_left": "從右往左走過（walk_right_to_left）",
    "turn_and_face": "原地轉身面向鏡頭（turn_and_face）",
    "idle_talk": "站立自然微動／交談（idle_talk）",
    "martial_duel_left": "武打對招·左側攻防錯位（martial_duel_left）",
    "martial_duel_right": "武打對招·右側攻防錯位（martial_duel_right）",
}

CAMERA_LABELS = {
    "dolly_in": "鏡頭緩慢推軌拉近（dolly_in）",
    "dolly_out": "鏡頭緩慢拉遠揭示場景（dolly_out）",
    "follow_walk": "跟拍主角行走推進（follow_walk）",
    "orbit_left": "向左環繞運鏡（orbit_left）",
    "orbit_right": "向右環繞運鏡（orbit_right）",
    "truck_right": "向右橫移運鏡（truck_right）",
    "static_cinematic": "固定電影機位（static_cinematic）",
}

# OpenPose-like limb connections & BGR colors for clean pose.mp4 generation
OPENPOSE_LIMBS: List[Tuple[str, str, Tuple[int, int, int]]] = [
    ("head", "neck", (0, 0, 255)),
    ("neck", "shoulder_l", (0, 85, 255)),
    ("shoulder_l", "elbow_l", (0, 170, 255)),
    ("elbow_l", "wrist_l", (0, 255, 255)),
    ("neck", "shoulder_r", (0, 255, 170)),
    ("shoulder_r", "elbow_r", (0, 255, 85)),
    ("elbow_r", "wrist_r", (0, 255, 0)),
    ("neck", "pelvis", (255, 255, 255)),
    ("pelvis", "hip_l", (255, 170, 0)),
    ("hip_l", "knee_l", (255, 85, 0)),
    ("knee_l", "ankle_l", (255, 0, 0)),
    ("pelvis", "hip_r", (255, 0, 85)),
    ("hip_r", "knee_r", (255, 0, 170)),
    ("knee_r", "ankle_r", (255, 0, 255)),
]


def _find_ffmpeg() -> str:
    local_bin = ROOT_DIR / "bin" / "ffmpeg"
    if local_bin.is_file():
        return str(local_bin)
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _encode_frames_to_mp4(frames_dir: Path, pattern: str, out_mp4: Path, fps: int = 16) -> Path:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / pattern),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed encoding {out_mp4}:\n{proc.stderr[-1000:]}")
    return out_mp4


def _blender_build_and_render_script() -> str:
    return r'''
import json
import math
import os
import sys
import bpy
from mathutils import Euler, Vector
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv
cfg_path = argv[argv.index("--") + 1]
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

width = int(cfg["width"])
height = int(cfg["height"])
num_frames = int(cfg["num_frames"])
fps = int(cfg["fps"])
camera_motion = cfg["camera_motion"]
scene_glb = cfg.get("scene_glb")
characters_cfg = cfg["characters"]
props_cfg = cfg.get("props", [])
shot_blend_path = cfg["shot_blend_path"]
draft_dir = cfg["draft_dir"]
depth_dir = cfg["depth_dir"]
pose_json_path = cfg["pose_json_path"]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = num_frames
scene.render.fps = fps

# Clean studio neutral clay materials
def make_clay_mat(name, rgba, roughness=0.6):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = 0.0
    return mat

scene_mat = make_clay_mat("SceneWhiteClay", (0.82, 0.84, 0.87, 1.0), 0.72)
prop_mat = make_clay_mat("PropWhiteClay", (0.90, 0.90, 0.92, 1.0), 0.55)
# Slightly distinguishable clean clay tints for multiple characters in draft.mp4
char_tints = [
    (0.92, 0.92, 0.95, 1.0),
    (0.86, 0.91, 0.95, 1.0),
    (0.95, 0.90, 0.87, 1.0),
    (0.88, 0.94, 0.89, 1.0),
]

# 1. Import white-clay 3D Scene (or create default walkable floor if none)
if scene_glb and os.path.isfile(scene_glb):
    bpy.ops.import_scene.gltf(filepath=scene_glb)
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.name = "Scene_" + obj.name
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.clear()
            obj.data.materials.append(scene_mat)
else:
    bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0.0, 6.0, 0.0))
    fl = bpy.context.active_object
    fl.name = "Scene_Ground"
    fl.data.materials.append(scene_mat)

# 2. Import reusable white-clay Props
for idx, pcfg in enumerate(props_cfg):
    p_glb = pcfg.get("glb_path")
    if not p_glb or not os.path.isfile(p_glb):
        continue
    before = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=p_glb)
    added = [o for o in scene.objects if o not in before]
    px, py, pz = pcfg.get("position", [1.2 * (idx + 1), 5.0, 0.0])
    pscale = float(pcfg.get("scale", 1.0))
    for obj in added:
        obj.location = Vector((px, py, pz))
        obj.scale = Vector((pscale, pscale, pscale))
        if obj.type == "MESH":
            obj.data.materials.clear()
            obj.data.materials.append(prop_mat)

# 3. Helper: create distinct articulated white-clay humanoid character with procedural walk/turn/idle
def add_capsule(name, radius, length, loc, parent, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=radius, depth=max(length, 0.02), location=(0, 0, -length * 0.5))
    obj = bpy.context.active_object
    obj.name = name
    for p in obj.data.polygons:
        p.use_smooth = True
    obj.data.materials.append(mat)
    pivot = bpy.data.objects.new(name + "_Pivot", None)
    pivot.location = loc
    scene.collection.objects.link(pivot)
    pivot.parent = parent
    obj.parent = pivot
    return pivot

def build_character(ccfg, char_idx):
    cname = ccfg["name"]
    prof = ccfg["profile"]
    H = float(prof["height"])
    sw = float(prof["shoulder_w"])
    hw = float(prof["hip_w"])
    ww = float(prof["waist_w"])
    hr = float(prof["head_r"])
    lr = float(prof["limb_r"])
    hair_len = float(prof.get("hair_len", 0.15))

    mat = make_clay_mat(f"CharClay_{cname}", char_tints[char_idx % len(char_tints)], 0.55)
    root = bpy.data.objects.new(f"Char_{cname}_Root", None)
    scene.collection.objects.link(root)

    # Proportions (Z-up, grounded at feet Z=0)
    ankle_z = 0.06 * H
    knee_z = 0.28 * H
    pelvis_z = 0.52 * H
    waist_z = 0.62 * H
    shoulder_z = 0.82 * H
    neck_z = 0.86 * H
    head_z = 0.93 * H

    thigh_len = pelvis_z - knee_z
    shin_len = knee_z - ankle_z
    upper_arm_len = 0.17 * H
    forearm_len = 0.15 * H

    # Pelvis pivot (main body root inside Char_Root)
    pelvis = bpy.data.objects.new(f"{cname}_Pelvis", None)
    pelvis.location = (0.0, 0.0, pelvis_z)
    scene.collection.objects.link(pelvis)
    pelvis.parent = root

    # Pelvis block
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=1.0, location=(0, 0, 0))
    pelv_m = bpy.context.active_object
    pelv_m.name = f"{cname}_PelvisMesh"
    pelv_m.scale = (hw * 0.52, hw * 0.34, 0.07 * H)
    pelv_m.parent = pelvis
    pelv_m.data.materials.append(mat)
    for p in pelv_m.data.polygons: p.use_smooth = True

    # Organic Chest + Waist Torso (smooth rounded shoulders so Stage 2 never traces boxy edges!)
    torso_h = shoulder_z - pelvis_z
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=1.0, location=(0, 0, torso_h * 0.66))
    chest_m = bpy.context.active_object
    chest_m.name = f"{cname}_ChestMesh"
    chest_m.scale = (sw * 0.48, ww * 0.42, torso_h * 0.44)
    chest_m.parent = pelvis
    chest_m.data.materials.append(mat)
    for p in chest_m.data.polygons: p.use_smooth = True

    bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=1.0, location=(0, 0, torso_h * 0.28))
    waist_m = bpy.context.active_object
    waist_m.name = f"{cname}_WaistMesh"
    waist_m.scale = (ww * 0.50, ww * 0.38, torso_h * 0.36)
    waist_m.parent = pelvis
    waist_m.data.materials.append(mat)
    for p in waist_m.data.polygons: p.use_smooth = True

    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=hr * 0.45, depth=0.07 * H, location=(0, 0, torso_h + 0.025 * H))
    neck_m = bpy.context.active_object
    neck_m.name = f"{cname}_NeckMesh"
    neck_m.parent = pelvis
    neck_m.data.materials.append(mat)
    for p in neck_m.data.polygons: p.use_smooth = True

    # Neck + Head + Distinct Hair Volume (so different characters read clearly as different people!)
    neck_piv = bpy.data.objects.new(f"{cname}_Neck", None)
    neck_piv.location = (0.0, 0.0, neck_z - pelvis_z)
    scene.collection.objects.link(neck_piv)
    neck_piv.parent = pelvis

    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=hr, location=(0, 0, head_z - neck_z))
    head_m = bpy.context.active_object
    head_m.name = f"{cname}_HeadMesh"
    head_m.scale = (0.86, 0.96, 1.12)
    head_m.parent = neck_piv
    head_m.data.materials.append(mat)
    for p in head_m.data.polygons: p.use_smooth = True

    # Hair silhouette cap (distinguishes long hair vs short hair characters in draft + depth!)
    if hair_len > 0.12:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=hr * 1.12, location=(0, 0.025, head_z - neck_z - hair_len * 0.25))
        hair_m = bpy.context.active_object
        hair_m.name = f"{cname}_HairMesh"
        hair_m.scale = (0.98, 1.02, 1.15 + hair_len * 1.4)
        hair_m.parent = neck_piv
        hair_m.data.materials.append(mat)
        for p in hair_m.data.polygons: p.use_smooth = True

    # Arms
    sh_l = add_capsule(f"{cname}_UpperArmL", lr, upper_arm_len, (-sw * 0.52, 0.0, shoulder_z - pelvis_z), pelvis, mat)
    el_l = add_capsule(f"{cname}_ForearmL", lr * 0.85, forearm_len, (0.0, 0.0, -upper_arm_len), sh_l, mat)
    wr_l = bpy.data.objects.new(f"{cname}_WristL", None)
    wr_l.location = (0.0, 0.0, -forearm_len)
    scene.collection.objects.link(wr_l)
    wr_l.parent = el_l

    sh_r = add_capsule(f"{cname}_UpperArmR", lr, upper_arm_len, (sw * 0.52, 0.0, shoulder_z - pelvis_z), pelvis, mat)
    el_r = add_capsule(f"{cname}_ForearmR", lr * 0.85, forearm_len, (0.0, 0.0, -upper_arm_len), sh_r, mat)
    wr_r = bpy.data.objects.new(f"{cname}_WristR", None)
    wr_r.location = (0.0, 0.0, -forearm_len)
    scene.collection.objects.link(wr_r)
    wr_r.parent = el_r

    # Legs
    hip_l = add_capsule(f"{cname}_ThighL", lr * 1.35, thigh_len, (-hw * 0.28, 0.0, 0.0), pelvis, mat)
    kn_l = add_capsule(f"{cname}_ShinL", lr * 1.05, shin_len, (0.0, 0.0, -thigh_len), hip_l, mat)
    an_l = bpy.data.objects.new(f"{cname}_AnkleL", None)
    an_l.location = (0.0, 0.0, -shin_len)
    scene.collection.objects.link(an_l)
    an_l.parent = kn_l

    hip_r = add_capsule(f"{cname}_ThighR", lr * 1.35, thigh_len, (hw * 0.28, 0.0, 0.0), pelvis, mat)
    kn_r = add_capsule(f"{cname}_ShinR", lr * 1.05, shin_len, (0.0, 0.0, -thigh_len), hip_r, mat)
    an_r = bpy.data.objects.new(f"{cname}_AnkleR", None)
    an_r.location = (0.0, 0.0, -shin_len)
    scene.collection.objects.link(an_r)
    an_r.parent = kn_r

    # Head tip marker for OpenPose export
    head_tip = bpy.data.objects.new(f"{cname}_HeadPt", None)
    head_tip.location = (0.0, 0.0, head_z - neck_z)
    scene.collection.objects.link(head_tip)
    head_tip.parent = neck_piv

    joints = {
        "head": head_tip,
        "neck": neck_piv,
        "pelvis": pelvis,
        "shoulder_l": sh_l,
        "elbow_l": el_l,
        "wrist_l": wr_l,
        "shoulder_r": sh_r,
        "elbow_r": el_r,
        "wrist_r": wr_r,
        "hip_l": hip_l,
        "knee_l": kn_l,
        "ankle_l": an_l,
        "hip_r": hip_r,
        "knee_r": kn_r,
        "ankle_r": an_r,
    }

    # Optional: save standalone reusable rig.blend into assets/characters/<name>/rig.blend
    rig_out = ccfg.get("save_rig_blend")
    if rig_out:
        os.makedirs(os.path.dirname(rig_out), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=rig_out)

    # Animate walk path & procedural limbs across 1..num_frames
    action = ccfg.get("action", "walk_toward_camera")
    sx, sy = ccfg.get("start_xy", [0.0, 6.0])
    ex, ey = ccfg.get("end_xy", [0.0, 3.0])

    dx = ex - sx
    dy = ey - sy
    dist = math.hypot(dx, dy)
    is_walking = action.startswith("walk_") and dist > 0.1
    # Character local -Y faces forward (toward camera at Y=0)
    if dist > 0.05:
        base_yaw = math.atan2(dx, -dy)
    else:
        base_yaw = 0.0

    for f in range(1, num_frames + 1):
        t = (f - 1) / max(num_frames - 1, 1)
        x = sx + dx * t
        y = sy + dy * t
        yaw = base_yaw
        if action == "turn_and_face":
            yaw = math.radians(150.0 * (1.0 - t))

        bob = 0.0
        if action in ("martial_duel_left", "martial_duel_right"):
            # Two-fighter circling & position-swapping sparring choreography (一來一回錯位交錯、拳腳到肉)
            side = 0.0 if action == "martial_duel_left" else math.pi
            arena_cx, arena_cy = 0.0, 4.1
            # Circle smoothly 2.4 half-turns across the shot so fighters repeatedly swap left/right!
            orbit_angle = side + t * 2.4 * math.pi + 0.25 * math.sin(t * 6.0 * math.pi)
            # Distance closes in for crisp clashes and opens slightly for kicks/footwork
            strike_wave = math.sin(t * 12.0 * math.pi + side)
            kick_wave = math.sin(t * 6.0 * math.pi + side + 1.2)
            radius = 0.72 + 0.22 * math.cos(t * 10.0 * math.pi) - 0.14 * max(0.0, strike_wave)
            x = arena_cx - math.cos(orbit_angle) * radius
            y = arena_cy + math.sin(orbit_angle) * (radius * 0.55)
            # Always face directly toward the opponent across arena center (limbs extend along local +Y)
            to_cx = arena_cx - x
            to_cy = arena_cy - y
            yaw = math.atan2(-to_cx, to_cy)

            # Athletic martial arts stance + alternating punches, blocks, and kicks
            punch_r = max(0.0, strike_wave)
            punch_l = max(0.0, -strike_wave)
            kick_r = max(0.0, kick_wave - 0.35) / 0.65
            bob = -0.06 + abs(math.sin(t * 12.0 * math.pi)) * 0.04

            # Torso/neck slight twist on strike
            neck_piv.rotation_euler = Euler((0.0, 0.0, (punch_r - punch_l) * math.radians(12.0)), "XYZ")

            # Raised guard + snapping cross punch / high block
            sh_r.rotation_euler = Euler((math.radians(52.0) + punch_r * math.radians(46.0), 0.0, -punch_r * math.radians(14.0)), "XYZ")
            el_r.rotation_euler = Euler((math.radians(78.0) - punch_r * math.radians(66.0), 0.0, 0.0), "XYZ")
            sh_l.rotation_euler = Euler((math.radians(48.0) + punch_l * math.radians(42.0), 0.0, punch_l * math.radians(14.0)), "XYZ")
            el_l.rotation_euler = Euler((math.radians(82.0) - punch_l * math.radians(58.0), 0.0, 0.0), "XYZ")

            # Agile horse/sparring footwork + alternating high front/roundhouse kick
            hip_l.rotation_euler = Euler((math.radians(16.0) + punch_l * math.radians(16.0), 0.0, 0.0), "XYZ")
            kn_l.rotation_euler = Euler((-math.radians(24.0), 0.0, 0.0), "XYZ")
            hip_r.rotation_euler = Euler((math.radians(-12.0) + kick_r * math.radians(86.0), kick_r * math.radians(18.0), 0.0), "XYZ")
            kn_r.rotation_euler = Euler((-math.radians(22.0) * (1.0 - kick_r * 0.85), 0.0, 0.0), "XYZ")
        elif is_walking:
            cycles = max(1.5, dist / 1.15)
            phase = t * cycles * 2.0 * math.pi
            bob = abs(math.sin(phase)) * 0.035
            leg_amp = math.radians(26.0)
            arm_amp = math.radians(20.0)
            knee_l = max(0.0, math.sin(phase)) * math.radians(38.0)
            knee_r = max(0.0, -math.sin(phase)) * math.radians(38.0)

            hip_l.rotation_euler = Euler((math.sin(phase) * leg_amp, 0.0, 0.0), "XYZ")
            hip_r.rotation_euler = Euler((-math.sin(phase) * leg_amp, 0.0, 0.0), "XYZ")
            kn_l.rotation_euler = Euler((-knee_l, 0.0, 0.0), "XYZ")
            kn_r.rotation_euler = Euler((-knee_r, 0.0, 0.0), "XYZ")
            sh_l.rotation_euler = Euler((-math.sin(phase) * arm_amp, 0.0, 0.0), "XYZ")
            sh_r.rotation_euler = Euler((math.sin(phase) * arm_amp, 0.0, 0.0), "XYZ")
            el_l.rotation_euler = Euler((math.radians(14.0), 0.0, 0.0), "XYZ")
            el_r.rotation_euler = Euler((math.radians(14.0), 0.0, 0.0), "XYZ")
        else:
            phase = t * 2.0 * math.pi
            bob = math.sin(phase) * 0.008
            neck_piv.rotation_euler = Euler((0.0, 0.0, math.sin(phase) * math.radians(10.0)), "XYZ")
            sh_l.rotation_euler = Euler((math.radians(4.0) + math.sin(phase) * math.radians(5.0), 0.0, 0.0), "XYZ")
            sh_r.rotation_euler = Euler((math.radians(4.0) - math.sin(phase) * math.radians(5.0), 0.0, 0.0), "XYZ")
            el_l.rotation_euler = Euler((math.radians(16.0), 0.0, 0.0), "XYZ")
            el_r.rotation_euler = Euler((math.radians(16.0), 0.0, 0.0), "XYZ")
            hip_l.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
            hip_r.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
            kn_l.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
            kn_r.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")

        root.location = (x, y, bob)
        root.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
        for obj_k in (root, neck_piv, hip_l, hip_r, kn_l, kn_r, sh_l, sh_r, el_l, el_r):
            obj_k.keyframe_insert(data_path="location", frame=f)
            obj_k.keyframe_insert(data_path="rotation_euler", frame=f)

    return root, joints

built_chars = []
for idx, ccfg in enumerate(characters_cfg):
    built_chars.append((ccfg["name"], *build_character(ccfg, idx)))

# 4. Studio World & Soft Directional Light (clean clay readability)
world = bpy.data.worlds.new("Stage1World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg is not None:
    bg.inputs[0].default_value = (0.28, 0.30, 0.34, 1.0)
    bg.inputs[1].default_value = 0.85

sun_data = bpy.data.lights.new("SunKey", type="SUN")
sun_data.energy = 2.6
sun_obj = bpy.data.objects.new("SunKey", sun_data)
scene.collection.objects.link(sun_obj)
sun_obj.rotation_euler = Euler((math.radians(48.0), math.radians(18.0), math.radians(-30.0)), "XYZ")

# 5. Cinematic Camera Animation
cam_data = bpy.data.cameras.new("DirectorCamera")
cam_data.lens = 35.0
cam_data.clip_start = 0.1
cam_data.clip_end = 50.0
cam_obj = bpy.data.objects.new("DirectorCamera", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

# Focus midpoint of all characters across the shot
if characters_cfg:
    focus_start = Vector((
        sum(c["start_xy"][0] for c in characters_cfg) / len(characters_cfg),
        sum(c["start_xy"][1] for c in characters_cfg) / len(characters_cfg),
        1.25,
    ))
    focus_end = Vector((
        sum(c["end_xy"][0] for c in characters_cfg) / len(characters_cfg),
        sum(c["end_xy"][1] for c in characters_cfg) / len(characters_cfg),
        1.25,
    ))
else:
    focus_start = Vector((0.0, 5.0, 1.25))
    focus_end = Vector((0.0, 5.0, 1.25))

for f in range(1, num_frames + 1):
    t = (f - 1) / max(num_frames - 1, 1)
    # Smoothstep ease-in-out
    s = t * t * (3.0 - 2.0 * t)
    target = focus_start.lerp(focus_end, s)

    if camera_motion == "dolly_in":
        cam_loc = Vector((0.0, 0.6 + 2.2 * s, 1.48 - 0.12 * s))
    elif camera_motion == "dolly_out":
        cam_loc = Vector((0.0, 2.8 - 2.2 * s, 1.36 + 0.18 * s))
    elif camera_motion == "follow_walk":
        cam_loc = Vector((target.x * 0.4, max(0.4, target.y - 3.2), 1.45))
    elif camera_motion == "orbit_left":
        ang = math.radians(-28.0 * s)
        r = 4.2
        cam_loc = Vector((target.x + math.sin(ang) * r, target.y - math.cos(ang) * r, 1.48))
    elif camera_motion == "orbit_right":
        ang = math.radians(28.0 * s)
        r = 4.2
        cam_loc = Vector((target.x + math.sin(ang) * r, target.y - math.cos(ang) * r, 1.48))
    elif camera_motion == "truck_right":
        cam_loc = Vector((-1.4 + 2.8 * s, 1.2, 1.45))
    else:
        cam_loc = Vector((0.0, 1.0, 1.48))

    cam_obj.location = cam_loc
    cam_obj.rotation_euler = (target - cam_loc).to_track_quat("-Z", "Y").to_euler()
    cam_obj.keyframe_insert(data_path="location", frame=f)
    cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)

# Save editable shot.blend (user can open in Blender GUI to tweak anytime!)
os.makedirs(os.path.dirname(shot_blend_path), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=shot_blend_path)

# 6. Export per-frame 2D projected skeleton keypoints for fast OpenPose pose.mp4
pose_frames = []
depsgraph = bpy.context.evaluated_depsgraph_get()
for f in range(1, num_frames + 1):
    scene.frame_set(f)
    frame_chars = []
    for cname, _root, joints in built_chars:
        pts = {}
        for jname, jobj in joints.items():
            co_ndc = world_to_camera_view(scene, cam_obj, jobj.matrix_world.translation)
            pts[jname] = [float(co_ndc.x * width), float((1.0 - co_ndc.y) * height), float(co_ndc.z)]
        frame_chars.append({"name": cname, "joints": pts})
    pose_frames.append(frame_chars)

with open(pose_json_path, "w", encoding="utf-8") as f:
    json.dump({"width": width, "height": height, "frames": pose_frames}, f)

# 7. Fast Cycles render (direct lighting + Mist Depth pass simultaneously via Compositor!)
os.makedirs(draft_dir, exist_ok=True)
os.makedirs(depth_dir, exist_ok=True)

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    metal_devs = [d for d in prefs.devices if d.type == "METAL"]
    if metal_devs:
        for d in prefs.devices:
            d.use = (d.type == "METAL")
        scene.cycles.device = "GPU"
except Exception:
    scene.cycles.device = "CPU"

if hasattr(scene.render, "compositor_device"):
    scene.render.compositor_device = "GPU" if scene.cycles.device == "GPU" else "CPU"

scene.cycles.samples = 4
scene.cycles.max_bounces = 1
scene.cycles.diffuse_bounces = 1
scene.cycles.glossy_bounces = 0
scene.cycles.use_denoising = False
scene.render.resolution_x = width
scene.render.resolution_y = height
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

# Enable Mist Pass for smooth normalized Z-Depth (inverted so WHITE = near, BLACK = far for Wan VACE!)
view_layer = scene.view_layers[0]
view_layer.use_pass_mist = True
world.mist_settings.start = 0.8
world.mist_settings.depth = 15.0
world.mist_settings.falloff = "LINEAR"

# Setup Compositor (compatible with Blender 5.x compositing_node_group and 4.x node_tree)
scene.render.use_compositing = True
if hasattr(scene, "use_nodes"):
    scene.use_nodes = True
tree = getattr(scene, "compositing_node_group", None)
if tree is None:
    if hasattr(bpy.data, "node_groups") and hasattr(scene, "compositing_node_group"):
        tree = bpy.data.node_groups.new("Stage1Comp", "CompositorNodeTree")
        scene.compositing_node_group = tree
    else:
        tree = scene.node_tree

nodes = tree.nodes
links = tree.links
nodes.clear()

rl = nodes.new("CompositorNodeRLayers")
# Invert Mist (0 near -> 1 near white, 1 far -> 0 far black)
inv = nodes.new("CompositorNodeInvert")
links.new(rl.outputs["Mist"], inv.inputs["Color"])

# Save Mist Depth frames via File Output node (Blender 5.x defaults to MULTI_LAYER_IMAGE EXR unless media_type='IMAGE')
fout = nodes.new("CompositorNodeOutputFile")
if hasattr(fout, "format"):
    if hasattr(fout.format, "media_type"):
        fout.format.media_type = "IMAGE"
    fout.format.file_format = "PNG"
    fout.format.color_mode = "RGB"
    fout.format.color_depth = "8"

if hasattr(fout, "directory"):
    fout.directory = depth_dir
    if hasattr(fout, "file_name"):
        fout.file_name = ""
    if hasattr(fout, "file_output_items"):
        fout.file_output_items.clear()
        fout.file_output_items.new("RGBA", "depth_####")
    links.new(inv.outputs["Color"], fout.inputs[0])
else:
    fout.base_path = depth_dir
    fout.file_slots[0].path = "depth_####"
    links.new(inv.outputs["Color"], fout.inputs[0])

# Composite output for draft frames
if hasattr(tree, "interface"):
    has_img_out = any(
        item.item_type == "SOCKET" and item.in_out == "OUTPUT"
        for item in tree.interface.items_tree
    )
    if not has_img_out:
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    gout = nodes.new("NodeGroupOutput")
    links.new(rl.outputs["Image"], gout.inputs[0])
else:
    comp = nodes.new("CompositorNodeComposite")
    links.new(rl.outputs["Image"], comp.inputs["Image"])

for f in range(1, num_frames + 1):
    scene.frame_set(f)
    scene.render.filepath = os.path.join(draft_dir, f"frame_{f:04d}.png")
    bpy.ops.render.render(write_still=True)

print("STAGE1_RENDER_OK")
'''


def render_pose_video_from_json(pose_json_path: Path, out_mp4: Path, fps: int = 16) -> Path:
    """Draw OpenPose-colored 2D projected skeletons onto black frames and encode pose.mp4."""
    data = json.loads(pose_json_path.read_text(encoding="utf-8"))
    w = int(data["width"])
    h = int(data["height"])
    frames = data["frames"]

    with tempfile.TemporaryDirectory(prefix="p2m_pose_") as tmpdir:
        tmp = Path(tmpdir)
        thickness = max(3, min(w, h) // 130)
        radius = max(4, min(w, h) // 100)
        for idx, frame_chars in enumerate(frames, start=1):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            for ch in frame_chars:
                joints = ch["joints"]
                for a, b, color in OPENPOSE_LIMBS:
                    if a in joints and b in joints:
                        ax, ay, az = joints[a]
                        bx, by, bz = joints[b]
                        if az > 0.05 and bz > 0.05:
                            cv2.line(
                                canvas,
                                (int(round(ax)), int(round(ay))),
                                (int(round(bx)), int(round(by))),
                                color,
                                thickness,
                                cv2.LINE_AA,
                            )
                for _jname, (jx, jy, jz) in joints.items():
                    if jz > 0.05:
                        cv2.circle(
                            canvas,
                            (int(round(jx)), int(round(jy))),
                            radius,
                            (255, 255, 255),
                            -1,
                            cv2.LINE_AA,
                        )
            cv2.imwrite(str(tmp / f"pose_{idx:04d}.png"), canvas)
        return _encode_frames_to_mp4(tmp, "pose_%04d.png", out_mp4, fps=fps)


def _normalize_depth_frames(depth_dir: Path, num_frames: int) -> Path:
    """Rename Blender's depth_0001.png (or depth_0001.png/Image0001.png) to uniform depth_%04d.png."""
    pngs = sorted(depth_dir.glob("*.png"))
    if not pngs:
        raise RuntimeError(f"No depth frames found in {depth_dir}")
    norm_dir = depth_dir / "_norm"
    norm_dir.mkdir(exist_ok=True)
    for idx, src in enumerate(pngs[:num_frames], start=1):
        shutil.copy2(src, norm_dir / f"depth_{idx:04d}.png")
    return norm_dir


def execute_stage1_shot(
    shot_path: Path,
    shot_cfg: Dict[str, Any],
    *,
    open_draft: bool = True,
) -> Dict[str, Path]:
    """Assemble `shot.blend` in Blender and render `draft.mp4`, `depth.mp4`, `pose.mp4`, `first_frame.png`."""
    blender = find_blender()
    if blender is None:
        raise FileNotFoundError("Blender not found at /Applications/Blender.app.")

    stage1_dir = shot_path / "stage1"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    shot_blend_path = shot_path / "shot.blend"

    scene_pack = asset_dir("scenes", shot_cfg["scene"]["name"])
    scene_glb = scene_pack / "model.glb"

    blender_chars = []
    for ch in shot_cfg["characters"]:
        cpack = asset_dir("characters", ch["name"])
        blender_chars.append(
            {
                "name": ch["name"],
                "profile": CHARACTER_PROFILES.get(ch.get("profile_key", "female_avg"), CHARACTER_PROFILES["female_avg"]),
                "action": ch.get("action", "walk_toward_camera"),
                "start_xy": ch.get("start_xy", [0.0, 5.5]),
                "end_xy": ch.get("end_xy", [0.0, 2.8]),
                "save_rig_blend": str((cpack / "rig.blend").resolve()) if not (cpack / "rig.blend").is_file() else None,
            }
        )

    blender_props = []
    for pr in shot_cfg.get("props", []):
        ppack = asset_dir("props", pr["name"])
        blender_props.append(
            {
                "name": pr["name"],
                "glb_path": str((ppack / "model.glb").resolve()),
                "position": pr.get("position", [1.5, 4.5, 0.0]),
                "scale": pr.get("scale", 1.0),
            }
        )

    with tempfile.TemporaryDirectory(prefix="stage1_render_") as tmpdir:
        tmp = Path(tmpdir)
        draft_dir = tmp / "draft"
        depth_dir = tmp / "depth"
        pose_json = tmp / "pose.json"
        cfg_json = tmp / "blender_cfg.json"
        script_py = tmp / "run_stage1.py"

        cfg_json.write_text(
            json.dumps(
                {
                    "width": shot_cfg["width"],
                    "height": shot_cfg["height"],
                    "num_frames": shot_cfg["num_frames"],
                    "fps": shot_cfg["fps"],
                    "camera_motion": shot_cfg["camera_motion"],
                    "scene_glb": str(scene_glb.resolve()) if scene_glb.is_file() else None,
                    "characters": blender_chars,
                    "props": blender_props,
                    "shot_blend_path": str(shot_blend_path.resolve()),
                    "draft_dir": str(draft_dir),
                    "depth_dir": str(depth_dir),
                    "pose_json_path": str(pose_json),
                }
            ),
            encoding="utf-8",
        )
        script_py.write_text(_blender_build_and_render_script(), encoding="utf-8")

        print(
            f"🎬 [Blender Stage 1] 組裝分鏡並渲染 {shot_cfg['num_frames']} 幀 "
            f"({shot_cfg['width']}x{shot_cfg['height']} @ {shot_cfg['fps']}fps)..."
        )
        proc = subprocess.run(
            [
                str(blender),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(script_py),
                "--",
                str(cfg_json),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender Stage 1 render failed ({proc.returncode}):\n"
                f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
            )

        draft_mp4 = _encode_frames_to_mp4(draft_dir, "frame_%04d.png", stage1_dir / "draft.mp4", fps=shot_cfg["fps"])
        norm_depth = _normalize_depth_frames(depth_dir, shot_cfg["num_frames"])
        depth_mp4 = _encode_frames_to_mp4(norm_depth, "depth_%04d.png", stage1_dir / "depth.mp4", fps=shot_cfg["fps"])
        pose_tracks_json = stage1_dir / "pose_tracks.json"
        if pose_json.is_file():
            shutil.copy2(pose_json, pose_tracks_json)
        pose_mp4 = render_pose_video_from_json(pose_tracks_json if pose_tracks_json.is_file() else pose_json, stage1_dir / "pose.mp4", fps=shot_cfg["fps"])

        first_frame = stage1_dir / "first_frame.png"
        frame1 = draft_dir / "frame_0001.png"
        if frame1.is_file():
            shutil.copy2(frame1, first_frame)

    shot_cfg["stage1_outputs"] = {
        "shot_blend": str(shot_blend_path.resolve()),
        "draft_mp4": str(draft_mp4.resolve()),
        "depth_mp4": str(depth_mp4.resolve()),
        "pose_mp4": str(pose_mp4.resolve()),
        "pose_tracks": str(pose_tracks_json.resolve()),
        "first_frame": str(first_frame.resolve()),
    }
    save_shot_config(shot_path, shot_cfg)

    print("\n========================================================")
    print("🎉 Stage 1 粗篩導軌完成！")
    print(f"   • Blender 場景 : {shot_blend_path}")
    print(f"   • 粗模預覽片   : {draft_mp4}")
    print(f"   • 深度導軌片   : {depth_mp4}")
    print(f"   • 骨架導軌片   : {pose_mp4}")
    print(f"   👉 確認運鏡與人物走向沒問題後，執行：./stage2-render.sh --shot {shot_path.name}")
    print("========================================================")

    if open_draft:
        print(f"▶️  正在開啟粗篩預覽片：{draft_mp4}")
        open_preview_image(draft_mp4)

    return {
        "shot_blend": shot_blend_path,
        "draft_mp4": draft_mp4,
        "depth_mp4": depth_mp4,
        "pose_mp4": pose_mp4,
        "first_frame": first_frame,
    }


def _default_path_for_action(action: str, idx: int, total: int) -> Tuple[List[float], List[float]]:
    x_offset = (idx - (total - 1) / 2.0) * 1.15
    if action == "walk_toward_camera":
        return [x_offset, 6.2], [x_offset * 0.7, 3.0]
    if action == "walk_forward":
        return [x_offset, 3.2], [x_offset * 0.9, 6.6]
    if action == "walk_left_to_right":
        return [-2.2, 4.6 + idx * 0.6], [2.2, 4.6 + idx * 0.6]
    if action == "walk_right_to_left":
        return [2.2, 4.6 + idx * 0.6], [-2.2, 4.6 + idx * 0.6]
    if action == "martial_duel_left":
        return [-0.85, 4.1], [0.85, 4.1]
    if action == "martial_duel_right":
        return [0.85, 4.1], [-0.85, 4.1]
    return [x_offset, 4.4], [x_offset, 4.4]


def _pick_image_from_images_dir(prompt_title: str) -> Path:
    imgs = list_images(IMAGES_DIR)
    if not imgs:
        raise SystemExit(f"❌ {IMAGES_DIR} 裡沒有圖片，請先放入照片。")
    picked = fzf_pick([p.name for p in imgs], prompt_title)
    return (IMAGES_DIR / picked).resolve()


def _interactive_choose_scene(device: str) -> Dict[str, Any]:
    existing = list_assets("scenes")
    options = ["➕ 從 images/ 選取「場景描述圖」建立新的可重複使用白模場景"]
    for p in existing:
        meta = load_asset_meta("scenes", p.name)
        desc = meta.get("description", "")[:40]
        options.append(f"♻️  重複使用場景：{p.name} ({desc})")

    choice = fzf_pick(options, "步驟 1/4 — 選擇場景>")
    if choice.startswith("♻️"):
        name = choice.split("：", 1)[1].split(" (", 1)[0].strip()
        meta = load_asset_meta("scenes", name)
        return {"name": name, "description": meta.get("description", ""), "ref_image": str((asset_dir("scenes", name) / "ref.png").resolve())}

    img_path = _pick_image_from_images_dir("選擇場景描述圖 (images/)>")
    default_name = safe_slug(img_path.stem)
    scene_name = safe_slug(input(f"場景資產名稱（可重複使用）[{default_name}]> ").strip() or default_name)
    scene_desc = input("請描述此場景（建築物／風景／地點／關鍵道具，給 Stage 1 & 2 使用）> ").strip() or scene_name
    pack = build_reusable_scene_from_image(img_path, scene_name, scene_desc, device=device, render_preview=False)
    return {"name": pack.name, "description": scene_desc, "ref_image": str((pack / "ref.png").resolve())}


def _interactive_choose_characters() -> List[Dict[str, Any]]:
    raw_n = input("\n步驟 2/4 — 本分鏡有幾位人物？[1]> ").strip() or "1"
    count = max(1, min(6, int(raw_n))) if raw_n.isdigit() else 1

    existing_chars = list_assets("characters")
    chosen: List[Dict[str, Any]] = []

    for i in range(count):
        print(f"\n--- 設定人物 #{i + 1} / {count} ---")
        options = ["➕ 從 images/ 選取人物特徵圖建立新的白模人物（可重複使用）"]
        for p in existing_chars:
            meta = load_asset_meta("characters", p.name)
            desc = meta.get("description", "")[:36]
            options.append(f"♻️  重複使用人物：{p.name} ({desc})")

        pick = fzf_pick(options, f"人物 #{i + 1} 來源>")
        if pick.startswith("♻️"):
            cname = pick.split("：", 1)[1].split(" (", 1)[0].strip()
            meta = load_asset_meta("characters", cname)
            desc = meta.get("description", "")
            prof_key = meta.get("profile_key", "female_avg")
            ref_img = str((asset_dir("characters", cname) / "ref.png").resolve())
        else:
            img_path = _pick_image_from_images_dir(f"選擇人物 #{i + 1} 特徵圖 (images/)>")
            default_cname = safe_slug(f"{img_path.stem}_{i + 1}" if i > 0 else img_path.stem)
            cname = safe_slug(input(f"人物 #{i + 1} 資產名稱 [{default_cname}]> ").strip() or default_cname)
            desc = input(f"人物 #{i + 1} 特徵重要描述（性別／髮型／穿搭／氣質）> ").strip() or cname
            prof_pick = fzf_pick(
                [
                    "female_slim   — 纖細女性 (1.64m · 長髮輪廓)",
                    "female_avg    — 標準女性 (1.68m · 中長髮輪廓)",
                    "male_athletic — 精壯男性 (1.80m · 短髮輪廓)",
                    "male_avg      — 標準男性 (1.76m · 短髮輪廓)",
                    "tall          — 高挑體型 (1.88m)",
                    "petite        — 嬌小體型 (1.54m)",
                ],
                f"人物 #{i + 1} 白模體型>",
            )
            prof_key = prof_pick.split()[0]
            pack = save_asset_pack(
                "characters",
                cname,
                description=desc,
                ref_image=img_path,
                extra={"profile_key": prof_key, "source_image": str(img_path)},
            )
            ref_img = str((pack / "ref.png").resolve())
            existing_chars = list_assets("characters")

        act_label_to_key = {v: k for k, v in ACTION_LABELS.items()}
        act_choice = fzf_pick(list(ACTION_LABELS.values()), f"人物 #{i + 1} 動作與走向>")
        action = act_label_to_key[act_choice]
        start_xy, end_xy = _default_path_for_action(action, i, count)

        chosen.append(
            {
                "name": cname,
                "description": desc,
                "profile_key": prof_key,
                "ref_image": ref_img,
                "action": action,
                "start_xy": start_xy,
                "end_xy": end_xy,
            }
        )
    return chosen


def _interactive_choose_props() -> List[Dict[str, Any]]:
    existing_props = list_assets("props")
    if not existing_props:
        return []
    chosen: List[Dict[str, Any]] = []
    while True:
        options = ["✅ 完成道具選擇（不加／結束）"] + [
            f"♻️  加入道具：{p.name}" for p in existing_props
        ]
        pick = fzf_pick(options, "步驟 3/4 — 加入可重複使用道具（選填）>")
        if pick.startswith("✅"):
            break
        pname = pick.split("：", 1)[1].strip()
        meta = load_asset_meta("props", pname)
        idx = len(chosen)
        chosen.append(
            {
                "name": pname,
                "description": meta.get("description", pname),
                "ref_image": str((asset_dir("props", pname) / "ref.png").resolve()),
                "position": [1.4 * (1 if idx % 2 == 0 else -1), 4.6 + idx * 0.5, 0.0],
                "scale": 0.9,
            }
        )
    return chosen


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1 Interactive Blender 3D Director (reusable scene/characters/props -> draft/depth/pose mp4).",
    )
    parser.add_argument("--shot", help="Shot name (created under shots/<shot>/)")
    parser.add_argument("--scene-image", help="Scene description photo path (builds reusable assets/scenes/<name>)")
    parser.add_argument("--scene-name", help="Reusable scene asset name")
    parser.add_argument("--scene-desc", default="", help="Scene description (buildings/landscape/location/props)")
    parser.add_argument(
        "--char-image",
        action="append",
        default=[],
        help="Character reference photo path (repeatable for multiple distinct white-clay characters)",
    )
    parser.add_argument(
        "--char-desc",
        action="append",
        default=[],
        help="Character trait description matching each --char-image",
    )
    parser.add_argument(
        "--char-profile",
        action="append",
        default=[],
        choices=list(CHARACTER_PROFILES.keys()),
        help="Character white-clay body profile matching each --char-image",
    )
    parser.add_argument(
        "--char-action",
        action="append",
        default=[],
        choices=list(ACTION_LABELS.keys()),
        help="Character action/walk direction matching each --char-image",
    )
    parser.add_argument("--prop", action="append", default=[], help="Reusable prop asset name(s) from assets/props/")
    parser.add_argument("--camera", choices=list(CAMERA_LABELS.keys()), default=None, help="Camera movement preset")
    parser.add_argument("--size", default="672x384", help="Video resolution WxH (multiple of 32, default: 672x384 for pi-H3)")
    parser.add_argument("--frames", type=int, default=73, help="Number of frames (17k+5 @ 24fps, default: 73 = 3.0s for pi-H3)")
    parser.add_argument("--fps", type=int, default=24, help="Frame rate (default: 24fps for MiniMax pi-H3)")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--open-blender", action="store_true", help="Also open shot.blend in Blender GUI after rendering")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open draft.mp4")
    return parser


def run_cli(argv: Optional[List[str]] = None) -> int:
    ensure_library_dirs()
    parser = build_parser()
    args = parser.parse_args(argv)

    w_str, h_str = args.size.lower().split("x", 1)
    width, height = int(w_str), int(h_str)

    non_interactive = bool(args.scene_image or args.scene_name) and bool(args.char_image)

    print("========================================================")
    print("🎬 Stage 1 — Blender 3D 粗模導演機 (stage1-shoot)")
    print("   場景圖建白模場景 + 多張人物圖建不同白模人物 + 可控運鏡")
    print("========================================================")

    if non_interactive:
        if args.scene_image:
            s_img = Path(args.scene_image).expanduser().resolve()
            sname = safe_slug(args.scene_name or s_img.stem)
            sdesc = args.scene_desc or sname
            spack = build_reusable_scene_from_image(s_img, sname, sdesc, device=args.device, render_preview=False)
            scene_info = {"name": spack.name, "description": sdesc, "ref_image": str((spack / "ref.png").resolve())}
        else:
            sname = safe_slug(args.scene_name)
            meta = load_asset_meta("scenes", sname)
            scene_info = {"name": sname, "description": meta.get("description", ""), "ref_image": str((asset_dir("scenes", sname) / "ref.png").resolve())}

        characters_info: List[Dict[str, Any]] = []
        n_chars = len(args.char_image)
        for i, cimg_str in enumerate(args.char_image):
            cimg = Path(cimg_str).expanduser().resolve()
            cname = safe_slug(f"{cimg.stem}_{i + 1}" if n_chars > 1 else cimg.stem)
            cdesc = args.char_desc[i] if i < len(args.char_desc) else cname
            cprof = args.char_profile[i] if i < len(args.char_profile) else ("female_slim" if i % 2 == 0 else "male_athletic")
            cact = args.char_action[i] if i < len(args.char_action) else "walk_toward_camera"
            cpack = save_asset_pack(
                "characters",
                cname,
                description=cdesc,
                ref_image=cimg,
                extra={"profile_key": cprof, "source_image": str(cimg)},
            )
            start_xy, end_xy = _default_path_for_action(cact, i, n_chars)
            characters_info.append(
                {
                    "name": cpack.name,
                    "description": cdesc,
                    "profile_key": cprof,
                    "ref_image": str((cpack / "ref.png").resolve()),
                    "action": cact,
                    "start_xy": start_xy,
                    "end_xy": end_xy,
                }
            )

        props_info: List[Dict[str, Any]] = []
        for idx, pname in enumerate(args.prop):
            meta = load_asset_meta("props", pname)
            props_info.append(
                {
                    "name": pname,
                    "description": meta.get("description", pname),
                    "ref_image": str((asset_dir("props", pname) / "ref.png").resolve()),
                    "position": [1.4 * (1 if idx % 2 == 0 else -1), 4.6 + idx * 0.5, 0.0],
                    "scale": 0.9,
                }
            )
        camera_motion = args.camera or "dolly_in"
        shot_name = safe_slug(args.shot or f"shot_{scene_info['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    else:
        scene_info = _interactive_choose_scene(args.device)
        characters_info = _interactive_choose_characters()
        props_info = _interactive_choose_props()

        cam_label_to_key = {v: k for k, v in CAMERA_LABELS.items()}
        cam_pick = fzf_pick(list(CAMERA_LABELS.values()), "步驟 4/4 — 鏡頭運鏡>")
        camera_motion = cam_label_to_key[cam_pick]

        default_shot = safe_slug(f"shot_{scene_info['name']}_{datetime.now().strftime('%m%d_%H%M')}")
        shot_name = safe_slug(input(f"\n分鏡名稱 [{default_shot}]> ").strip() or default_shot)

    s_path = shot_dir(shot_name)
    shot_cfg: Dict[str, Any] = {
        "shot_name": s_path.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "width": width,
        "height": height,
        "num_frames": int(args.frames),
        "fps": int(args.fps),
        "camera_motion": camera_motion,
        "scene": scene_info,
        "characters": characters_info,
        "props": props_info,
    }
    save_shot_config(s_path, shot_cfg)

    outputs = execute_stage1_shot(s_path, shot_cfg, open_draft=not args.no_open)
    if args.open_blender:
        open_in_blender(outputs["shot_blend"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_cli())
    except KeyboardInterrupt:
        print("\n已中斷。")
        sys.exit(130)
