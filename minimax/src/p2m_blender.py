#!/usr/bin/env python3
"""
Blender integration for Photo-to-3D (`gen-p2m.sh`).

Capabilities:
  1. Locate Blender (`/Applications/Blender.app/Contents/MacOS/Blender` or PATH).
  2. Objects mode: import textured `.glb` into a clean lit Blender scene and
     optionally save `.blend`.
  3. Body mode: build MHR human mesh + anatomical Blender Armature from SAM 3D
     Body vertices/faces/3D keypoints, bind with automatic weights, export a
     rigged `.glb`, and optionally save `.blend`.
  4. Launch Blender GUI directly on the generated `.blend` or `.glb`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

DEFAULT_MAC_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
DEFAULT_STUDIO_HDRI = (
    Path(__file__).resolve().parent.parent
    / "third_party"
    / "trellis2-apple"
    / "assets"
    / "hdri"
    / "studio.exr"
)

# Anatomical bone hierarchy over MHR-70 keypoint indices (see sam_3d_body/metadata/mhr70.py).
# Tuple: (bone_name, parent_bone_name_or_None, head_spec, tail_spec)
# Spec can be an int (keypoint index) or a string keyword computed from keypoints:
#   "pelvis" = midpoint(left_hip=9, right_hip=10)
#   "chest"  = midpoint(left_shoulder=5, right_shoulder=6)
#   "head_top" = nose(0) + (nose(0) - neck(69)) * 0.8
MHR70_BONE_SPECS: List[Tuple[str, Optional[str], object, object]] = [
    ("Pelvis", None, "pelvis", "spine_mid"),
    ("Spine", "Pelvis", "spine_mid", "chest"),
    ("Neck", "Spine", "chest", 69),
    ("Head", "Neck", 69, "head_top"),
    # Left arm
    ("Shoulder.L", "Spine", "chest", 5),
    ("UpperArm.L", "Shoulder.L", 5, 7),
    ("Forearm.L", "UpperArm.L", 7, 62),
    ("Hand.L", "Forearm.L", 62, 53),
    ("Thumb1.L", "Hand.L", 62, 45),
    ("Thumb2.L", "Thumb1.L", 45, 44),
    ("Thumb3.L", "Thumb2.L", 44, 42),
    ("Index1.L", "Hand.L", 62, 49),
    ("Index2.L", "Index1.L", 49, 48),
    ("Index3.L", "Index2.L", 48, 46),
    ("Middle1.L", "Hand.L", 62, 53),
    ("Middle2.L", "Middle1.L", 53, 52),
    ("Middle3.L", "Middle2.L", 52, 50),
    ("Ring1.L", "Hand.L", 62, 57),
    ("Ring2.L", "Ring1.L", 57, 56),
    ("Ring3.L", "Ring2.L", 56, 54),
    ("Pinky1.L", "Hand.L", 62, 61),
    ("Pinky2.L", "Pinky1.L", 61, 60),
    ("Pinky3.L", "Pinky2.L", 60, 58),
    # Right arm
    ("Shoulder.R", "Spine", "chest", 6),
    ("UpperArm.R", "Shoulder.R", 6, 8),
    ("Forearm.R", "UpperArm.R", 8, 41),
    ("Hand.R", "Forearm.R", 41, 32),
    ("Thumb1.R", "Hand.R", 41, 24),
    ("Thumb2.R", "Thumb1.R", 24, 23),
    ("Thumb3.R", "Thumb2.R", 23, 21),
    ("Index1.R", "Hand.R", 41, 28),
    ("Index2.R", "Index1.R", 28, 27),
    ("Index3.R", "Index2.R", 27, 25),
    ("Middle1.R", "Hand.R", 41, 32),
    ("Middle2.R", "Middle1.R", 32, 31),
    ("Middle3.R", "Middle2.R", 31, 29),
    ("Ring1.R", "Hand.R", 41, 36),
    ("Ring2.R", "Ring1.R", 36, 35),
    ("Ring3.R", "Ring2.R", 35, 33),
    ("Pinky1.R", "Hand.R", 41, 40),
    ("Pinky2.R", "Pinky1.R", 40, 39),
    ("Pinky3.R", "Pinky2.R", 39, 37),
    # Left leg
    ("Hip.L", "Pelvis", "pelvis", 9),
    ("Thigh.L", "Hip.L", 9, 11),
    ("Shin.L", "Thigh.L", 11, 13),
    ("Foot.L", "Shin.L", 13, 15),
    # Right leg
    ("Hip.R", "Pelvis", "pelvis", 10),
    ("Thigh.R", "Hip.R", 10, 12),
    ("Shin.R", "Thigh.R", 12, 14),
    ("Foot.R", "Shin.R", 14, 18),
]


def find_blender() -> Optional[Path]:
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file():
            return p
    if DEFAULT_MAC_BLENDER.is_file():
        return DEFAULT_MAC_BLENDER
    which = shutil.which("blender")
    if which:
        return Path(which)
    return None


def _blender_objects_script() -> str:
    return r'''
import json
import math
import os
import sys
import bpy
from mathutils import Vector

argv = sys.argv
cfg_path = argv[argv.index("--") + 1]
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

glb_path = cfg["glb_path"]
blend_path = cfg.get("blend_path")
hdri_path = cfg.get("hdri_path")
render_dir = cfg.get("render_dir")
render_size = int(cfg.get("render_size", 512))
render_samples = int(cfg.get("render_samples", 16))
azimuths = cfg.get("azimuths", [0, 45, 90, 180])

# Reset clean scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# Import GLB
bpy.ops.import_scene.gltf(filepath=glb_path)

mesh_objs = [o for o in scene.objects if o.type == "MESH"]
for obj in mesh_objs:
    for poly in obj.data.polygons:
        poly.use_smooth = True

# Compute bounding box to frame camera nicely
all_corners = []
for obj in mesh_objs:
    for corner in obj.bound_box:
        all_corners.append(obj.matrix_world @ Vector(corner))

if all_corners:
    min_v = Vector((min(v.x for v in all_corners), min(v.y for v in all_corners), min(v.z for v in all_corners)))
    max_v = Vector((max(v.x for v in all_corners), max(v.y for v in all_corners), max(v.z for v in all_corners)))
    center = (min_v + max_v) * 0.5
    radius = max((max_v - min_v).length * 0.5, 0.25)
else:
    center = Vector((0.0, 0.0, 0.0))
    radius = 1.0

# Studio HDRI environment for metallic PBR reflections + clean gray camera backdrop
world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
wnodes = world.node_tree.nodes
wlinks = world.node_tree.links
wnodes.clear()
w_out = wnodes.new("ShaderNodeOutputWorld")
bg_cam = wnodes.new("ShaderNodeBackground")
bg_cam.inputs[0].default_value = (0.18, 0.19, 0.22, 1.0)
bg_cam.inputs[1].default_value = 1.0

if hdri_path and os.path.isfile(hdri_path):
    tex_env = wnodes.new("ShaderNodeTexEnvironment")
    tex_env.image = bpy.data.images.load(hdri_path)
    bg_env = wnodes.new("ShaderNodeBackground")
    bg_env.inputs[1].default_value = 1.35
    wlinks.new(tex_env.outputs["Color"], bg_env.inputs["Color"])
    lp = wnodes.new("ShaderNodeLightPath")
    mix = wnodes.new("ShaderNodeMixShader")
    wlinks.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    wlinks.new(bg_env.outputs["Background"], mix.inputs[1])
    wlinks.new(bg_cam.outputs["Background"], mix.inputs[2])
    wlinks.new(mix.outputs["Shader"], w_out.inputs["Surface"])
else:
    bg_env = wnodes.new("ShaderNodeBackground")
    bg_env.inputs[0].default_value = (0.75, 0.78, 0.84, 1.0)
    bg_env.inputs[1].default_value = 1.1
    lp = wnodes.new("ShaderNodeLightPath")
    mix = wnodes.new("ShaderNodeMixShader")
    wlinks.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    wlinks.new(bg_env.outputs["Background"], mix.inputs[1])
    wlinks.new(bg_cam.outputs["Background"], mix.inputs[2])
    wlinks.new(mix.outputs["Shader"], w_out.inputs["Surface"])

# Add camera aimed at object center
cam_data = bpy.data.cameras.new("Camera")
cam_data.lens = 50.0
cam_obj = bpy.data.objects.new("Camera", cam_data)
scene.collection.objects.link(cam_obj)
cam_dist = radius * 3.1
cam_obj.location = center + Vector((0.0, -cam_dist, radius * 0.35))
cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam_obj

# Soft 3-point studio lighting
def add_area_light(name, offset, energy_scale, size_scale):
    ldata = bpy.data.lights.new(name, type="AREA")
    ldata.energy = energy_scale * (radius ** 2)
    ldata.size = radius * size_scale
    lobj = bpy.data.objects.new(name, ldata)
    scene.collection.objects.link(lobj)
    lobj.location = center + Vector(offset)
    lobj.rotation_euler = (center - lobj.location).to_track_quat("-Z", "Y").to_euler()
    return lobj

add_area_light("KeyLight", (radius * 2.2, -radius * 2.2, radius * 2.4), 180.0, 1.8)
add_area_light("FillLight", (-radius * 2.5, -radius * 1.6, radius * 1.0), 85.0, 2.2)
add_area_light("RimLight", (0.0, radius * 2.6, radius * 1.8), 110.0, 2.0)

if blend_path:
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

if render_dir:
    os.makedirs(render_dir, exist_ok=True)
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

    scene.cycles.samples = render_samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = render_size
    scene.render.resolution_y = render_size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"

    elev = math.radians(12.0)
    for idx, deg in enumerate(azimuths):
        ang = math.radians(float(deg))
        # deg=0 -> front (-Y); deg=90 -> right (+X); deg=180 -> back (+Y)
        dx = math.sin(ang) * math.cos(elev) * cam_dist
        dy = -math.cos(ang) * math.cos(elev) * cam_dist
        dz = math.sin(elev) * cam_dist
        cam_obj.location = center + Vector((dx, dy, dz))
        cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = os.path.join(render_dir, f"view_{idx}.png")
        bpy.ops.render.render(write_still=True)

print("BLENDER_OBJECTS_OK")
'''


def _blender_body_rig_script() -> str:
    return r'''
import json
import sys
import numpy as np
import bpy
from mathutils import Vector

argv = sys.argv
cfg_path = argv[argv.index("--") + 1]
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

npz_path = cfg["npz_path"]
glb_path = cfg["glb_path"]
blend_path = cfg.get("blend_path")
bone_specs = cfg["bone_specs"]

data = np.load(npz_path)
verts = data["vertices"].astype(np.float32)  # already Blender coords (X, Z, -Y) grounded at Z=0
faces = data["faces"].astype(np.int32)
kps = data["keypoints_3d"].astype(np.float32) if "keypoints_3d" in data else None

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# 1. Create MHR Body Mesh
mesh = bpy.data.meshes.new("SAM3D_Body_Mesh")
mesh.from_pydata(verts.tolist(), [], faces.tolist())
mesh.update()
for poly in mesh.polygons:
    poly.use_smooth = True

mesh_obj = bpy.data.objects.new("SAM3D_Body", mesh)
scene.collection.objects.link(mesh_obj)

# Assign clean clay material
mat = bpy.data.materials.new("SAM3D_Body_Material")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
if bsdf is not None:
    bsdf.inputs["Base Color"].default_value = (0.68, 0.75, 0.86, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
mesh.materials.append(mat)

# 2. Build Anatomical Armature from MHR-70 3D keypoints
arm_obj = None
if kps is not None and len(kps) >= 70:
    def resolve_pt(spec):
        if isinstance(spec, int):
            return Vector(kps[spec].tolist())
        pelvis = (Vector(kps[9].tolist()) + Vector(kps[10].tolist())) * 0.5
        chest = (Vector(kps[5].tolist()) + Vector(kps[6].tolist())) * 0.5
        if spec == "pelvis":
            return pelvis
        if spec == "spine_mid":
            return pelvis.lerp(chest, 0.5)
        if spec == "chest":
            return chest
        if spec == "head_top":
            neck = Vector(kps[69].tolist())
            nose = Vector(kps[0].tolist())
            up_dir = nose - neck
            if up_dir.length < 1e-4:
                up_dir = Vector((0.0, 0.0, 0.12))
            return nose + up_dir * 0.8
        raise ValueError(f"Unknown keypoint spec: {spec}")

    arm_data = bpy.data.armatures.new("SAM3D_Body_Armature")
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj = bpy.data.objects.new("SAM3D_Body_Rig", arm_data)
    arm_obj.show_in_front = True
    scene.collection.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    created_bones = {}
    for bone_name, parent_name, head_spec, tail_spec in bone_specs:
        head = resolve_pt(head_spec)
        tail = resolve_pt(tail_spec)
        if (tail - head).length < 1e-4:
            tail = head + Vector((0.0, 0.0, 0.02))
        eb = arm_data.edit_bones.new(bone_name)
        eb.head = head
        eb.tail = tail
        if parent_name and parent_name in created_bones:
            eb.parent = created_bones[parent_name]
            eb.use_connect = (eb.head - created_bones[parent_name].tail).length < 1e-3
        created_bones[bone_name] = eb

    bpy.ops.object.mode_set(mode="OBJECT")

    # Bind mesh to armature with Automatic Weights (fallback to Envelope/Empty if degenerate)
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except Exception:
        bpy.ops.object.parent_set(type="ARMATURE_ENVELOPE")

# 3. Studio Camera & Lighting
min_v = Vector((float(verts[:, 0].min()), float(verts[:, 1].min()), float(verts[:, 2].min())))
max_v = Vector((float(verts[:, 0].max()), float(verts[:, 1].max()), float(verts[:, 2].max())))
center = (min_v + max_v) * 0.5
radius = max((max_v - min_v).length * 0.5, 0.5)

cam_data = bpy.data.cameras.new("Camera")
cam_obj = bpy.data.objects.new("Camera", cam_data)
scene.collection.objects.link(cam_obj)
cam_obj.location = center + Vector((0.0, -radius * 3.0, radius * 0.25))
cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam_obj

key_data = bpy.data.lights.new("KeyLight", type="AREA")
key_data.energy = 180.0 * (radius ** 2)
key_data.size = radius * 1.5
key_obj = bpy.data.objects.new("KeyLight", key_data)
scene.collection.objects.link(key_obj)
key_obj.location = center + Vector((radius * 2.0, -radius * 2.0, radius * 2.5))
key_obj.rotation_euler = (center - key_obj.location).to_track_quat("-Z", "Y").to_euler()

# 4. Export Rigged GLB
bpy.ops.object.select_all(action="DESELECT")
mesh_obj.select_set(True)
if arm_obj is not None:
    arm_obj.select_set(True)

bpy.ops.export_scene.gltf(
    filepath=glb_path,
    export_format="GLB",
    use_selection=True,
    export_yup=True,
    export_skins=True,
    export_apply=False,
)

# 5. Optionally save .blend
if blend_path:
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

print("BLENDER_BODY_RIG_OK")
'''


def _run_blender_script(script_text: str, config: dict, *, timeout: int = 180) -> subprocess.CompletedProcess:
    blender = find_blender()
    if blender is None:
        raise FileNotFoundError(
            "Blender not found. Install Blender at /Applications/Blender.app or set BLENDER_BIN."
        )
    with tempfile.TemporaryDirectory(prefix="p2m_blender_") as tmpdir:
        tmp = Path(tmpdir)
        script_path = tmp / "run.py"
        cfg_path = tmp / "config.json"
        script_path.write_text(script_text, encoding="utf-8")
        cfg_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        cmd = [
            str(blender),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script_path),
            "--",
            str(cfg_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender exited with code {proc.returncode}:\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
        return proc


def create_objects_blend(glb_path: Path, blend_path: Path) -> Path:
    """Import textured `.glb` into a clean Blender scene and save `.blend`."""
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    hdri = str(DEFAULT_STUDIO_HDRI.resolve()) if DEFAULT_STUDIO_HDRI.is_file() else None
    _run_blender_script(
        _blender_objects_script(),
        {
            "glb_path": str(glb_path.resolve()),
            "blend_path": str(blend_path.resolve()),
            "hdri_path": hdri,
        },
    )
    return blend_path


def render_preview_sheet(
    glb_path: Path,
    preview_path: Path,
    *,
    blend_path: Optional[Path] = None,
    view_size: int = 512,
    samples: int = 16,
) -> Path:
    """Render a 2x2 studio PBR turnaround preview (Front, 3/4, Side, Back) via Blender.

    If `blend_path` is provided, also saves the configured `.blend` scene in the same pass.
    """
    from PIL import Image, ImageDraw

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    if blend_path is not None:
        blend_path.parent.mkdir(parents=True, exist_ok=True)

    views = [
        (0, "Front (0°)"),
        (45, "3/4 View (45°)"),
        (90, "Side (90°)"),
        (180, "Back (180°)"),
    ]
    hdri = str(DEFAULT_STUDIO_HDRI.resolve()) if DEFAULT_STUDIO_HDRI.is_file() else None

    with tempfile.TemporaryDirectory(prefix="p2m_preview_") as tmpdir:
        tmp = Path(tmpdir)
        cfg = {
            "glb_path": str(glb_path.resolve()),
            "blend_path": str(blend_path.resolve()) if blend_path is not None else None,
            "hdri_path": hdri,
            "render_dir": str(tmp),
            "render_size": int(view_size),
            "render_samples": int(samples),
            "azimuths": [v[0] for v in views],
        }
        _run_blender_script(_blender_objects_script(), cfg, timeout=300)

        sheet = Image.new("RGB", (view_size * 2, view_size * 2), color=(36, 38, 44))
        draw = ImageDraw.Draw(sheet)
        positions = [(0, 0), (view_size, 0), (0, view_size), (view_size, view_size)]
        for idx, ((_, label), (ox, oy)) in enumerate(zip(views, positions)):
            vp = tmp / f"view_{idx}.png"
            if vp.is_file():
                tile = Image.open(vp).convert("RGB")
                sheet.paste(tile, (ox, oy))
            # Subtle pill label in top-left corner of each tile
            draw.rectangle([ox + 10, oy + 10, ox + 150, oy + 36], fill=(20, 22, 26))
            draw.text((ox + 18, oy + 17), label, fill=(235, 240, 248))

        sheet.save(preview_path)
    return preview_path


def open_preview_image(preview_path: Path) -> bool:
    """Open `preview_path` in the default macOS viewer (`open`)."""
    resolved = preview_path.resolve()
    if not resolved.is_file():
        return False
    opener = shutil.which("open")
    if opener is None:
        return False
    subprocess.Popen([opener, str(resolved)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


def rig_body_with_blender(
    npz_path: Path,
    glb_path: Path,
    blend_path: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """Build MHR mesh + Armature in Blender, export rigged `.glb`, optionally save `.blend`."""
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    if blend_path is not None:
        blend_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "npz_path": str(npz_path.resolve()),
        "glb_path": str(glb_path.resolve()),
        "blend_path": str(blend_path.resolve()) if blend_path is not None else None,
        "bone_specs": [list(spec) for spec in MHR70_BONE_SPECS],
    }
    _run_blender_script(_blender_body_rig_script(), cfg)
    return glb_path, blend_path


def open_in_blender(target_path: Path) -> None:
    """Launch Blender GUI asynchronously with a `.blend` or `.glb` file."""
    blender = find_blender()
    if blender is None:
        raise FileNotFoundError(
            "Blender not found. Install Blender at /Applications/Blender.app or set BLENDER_BIN."
        )
    resolved = target_path.resolve()
    if resolved.suffix.lower() == ".blend":
        cmd = [str(blender), str(resolved)]
    else:
        expr = (
            "import bpy; "
            "bpy.ops.wm.read_factory_settings(use_empty=True); "
            f"bpy.ops.import_scene.gltf(filepath={str(resolved)!r})"
        )
        cmd = [str(blender), "--python-expr", expr]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
