#!/usr/bin/env python3
"""
Stage 2B (Backup): Tencent Hunyuan3D-2.1 runner on Apple Silicon (MLX).

Lazily clones `dgrauet/hunyuan3d-2.1-mlx` on first use so the default
TRELLIS.2-4B setup stays lean unless the user explicitly selects `--mode hunyuan3d`.
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from p2m_assets import MODEL_SPECS, THIRD_PARTY_DIR

HUNYUAN3D_REPO_URL = "https://github.com/dgrauet/hunyuan3d-2.1-mlx.git"
HUNYUAN3D_REPO = THIRD_PARTY_DIR / "hunyuan3d-2.1-mlx"


@dataclass(frozen=True)
class Hunyuan3DResult:
    glb_path: Path
    steps: int
    seed: int
    elapsed_seconds: float


def ensure_hunyuan3d_repo() -> Path:
    if HUNYUAN3D_REPO.exists():
        return HUNYUAN3D_REPO
    print(f"📥 [Hunyuan3D-2.1] Cloning Apple Silicon MLX backend -> {HUNYUAN3D_REPO} ...")
    HUNYUAN3D_REPO.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", HUNYUAN3D_REPO_URL, str(HUNYUAN3D_REPO)],
        check=True,
    )
    return HUNYUAN3D_REPO


def run_hunyuan3d(
    extracted_rgba_path: Path,
    output_dir: Path,
    *,
    steps: int = 30,
    seed: Optional[int] = None,
    with_texture: bool = True,
) -> Hunyuan3DResult:
    """Run Hunyuan3D-2.1 (MLX) on an RGBA image and export PBR `model.glb`."""
    repo = ensure_hunyuan3d_repo()
    model_dir = MODEL_SPECS["hunyuan3d"].local_dir
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Hunyuan3D-2.1 weights not found at {model_dir}. "
            "Run `./gen-p2m.sh --download-only --mode hunyuan3d` first."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    glb_path = output_dir / "model.glb"
    chosen_seed = 42 if seed is None else int(seed)
    t0 = time.time()

    # Check common inference entrypoints provided by dgrauet/hunyuan3d-2.1-mlx
    for candidate in ("hy3dshape", "hy3dpaint"):
        p = repo / candidate
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    print(f"🗿 [Hunyuan3D-2.1 MLX] Generating 3D mesh (steps={steps}, seed={chosen_seed})...")
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(str(model_dir))
    mesh = shape_pipe(
        image=str(extracted_rgba_path),
        num_inference_steps=steps,
        seed=chosen_seed,
    )[0]

    if with_texture:
        try:
            from hy3dpaint.textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

            paint_cfg = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
            paint_pipe = Hunyuan3DPaintPipeline(paint_cfg)
            raw_mesh_path = output_dir / "shape_untextured.glb"
            mesh.export(str(raw_mesh_path))
            painted_path = paint_pipe(
                mesh_path=str(raw_mesh_path),
                image_path=str(extracted_rgba_path),
                output_mesh_path=str(glb_path),
            )
            if painted_path and Path(painted_path).exists() and Path(painted_path) != glb_path:
                import shutil

                shutil.copy2(painted_path, glb_path)
        except Exception as exc:
            print(f"⚠️  [Hunyuan3D-2.1] Texture paint stage fallback ({exc}); exporting untextured shape GLB.")
            mesh.export(str(glb_path))
    else:
        mesh.export(str(glb_path))

    elapsed = time.time() - t0
    print(f"✅ [Hunyuan3D-2.1] Exported GLB -> {glb_path} ({elapsed:.1f}s)")
    return Hunyuan3DResult(
        glb_path=glb_path,
        steps=steps,
        seed=chosen_seed,
        elapsed_seconds=elapsed,
    )
