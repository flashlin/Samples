#!/usr/bin/env python3
"""
Idempotent Apple Silicon (MPS / CPU hybrid) compatibility patches for
third_party/sam-3d-body.

Upstream facebookresearch/sam-3d-body hardcodes `.cuda()` and `"cuda"` in
several places and runs the MHR TorchScript module (`mhr_model.pt`) on the
same device as the model, which fails on Apple MPS due to missing float64
support and TorchScript buffer allocation errors.

This patcher replaces hardcoded CUDA calls with dynamic device routing and
keeps the MHR TorchScript forward pass safely on CPU when running on MPS.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SAM3D_BODY_DIR = ROOT_DIR / "third_party" / "sam-3d-body"

PATCH_MARKER = "# [sam3d-mac-patch]"


def _apply_replacements(path: Path, replacements: List[Tuple[str, str]]) -> bool:
    if not path.exists():
        return False
    original = path.read_text(encoding="utf-8")
    updated = original
    for old, new in replacements:
        if new in updated:
            continue
        if old in updated:
            updated = updated.replace(old, new)
    if updated != original:
        path.write_text(updated, encoding="utf-8")
        return True
    return False


def patch_sam3d_body(repo_dir: Path = DEFAULT_SAM3D_BODY_DIR) -> List[Path]:
    """Apply Apple Silicon MPS/CPU patches to third_party/sam-3d-body.

    Returns the list of files modified (empty if already patched).
    """
    modified: List[Path] = []
    pkg_dir = repo_dir / "sam_3d_body"
    if not pkg_dir.exists():
        return modified

    # 1. sam_3d_body_estimator.py
    estimator_path = pkg_dir / "sam_3d_body_estimator.py"
    if _apply_replacements(
        estimator_path,
        [
            (
                "        torch.cuda.empty_cache()",
                f"        {PATCH_MARKER}\n"
                "        if torch.cuda.is_available():\n"
                "            torch.cuda.empty_cache()\n"
                "        elif getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():\n"
                "            torch.mps.empty_cache()",
            ),
            (
                '        batch = recursive_to(batch, "cuda")',
                f'        {PATCH_MARKER}\n        batch = recursive_to(batch, self.device)',
            ),
        ],
    ):
        modified.append(estimator_path)

    # 2. models/meta_arch/sam3d_body.py
    meta_arch_path = pkg_dir / "models" / "meta_arch" / "sam3d_body.py"
    if _apply_replacements(
        meta_arch_path,
        [
            (
                "            .repeat(B, N, 1, 1, 1)\n            .cuda()",
                f"            .repeat(B, N, 1, 1, 1)\n            .to(batch['img'].device)  {PATCH_MARKER}",
            ),
            (
                '        batch_lhand = recursive_to(batch_lhand, "cuda")',
                f'        batch_lhand = recursive_to(batch_lhand, batch["img"].device)  {PATCH_MARKER}',
            ),
            (
                '        batch_rhand = recursive_to(batch_rhand, "cuda")',
                f'        batch_rhand = recursive_to(batch_rhand, batch["img"].device)  {PATCH_MARKER}',
            ),
            (
                "        lowarm_joint_idxs = torch.LongTensor([76, 40]).cuda()  # left, right",
                f"        lowarm_joint_idxs = torch.LongTensor([76, 40]).to(joint_rotations.device)  {PATCH_MARKER}",
            ),
            (
                "        wrist_twist_joint_idxs = torch.LongTensor([77, 41]).cuda()  # left, right",
                f"        wrist_twist_joint_idxs = torch.LongTensor([77, 41]).to(joint_rotations.device)  {PATCH_MARKER}",
            ),
        ],
    ):
        modified.append(meta_arch_path)

    # 3. models/heads/mhr_head.py — keep TorchScript MHR on CPU when model is on MPS
    mhr_head_path = pkg_dir / "models" / "heads" / "mhr_head.py"
    if _apply_replacements(
        mhr_head_path,
        [
            (
                "        curr_skinned_verts, curr_skel_state = self.mhr(\n"
                "            shape_params, model_params, expr_params\n"
                "        )",
                f"        {PATCH_MARKER}\n"
                "        _orig_dev = shape_params.device\n"
                "        if _orig_dev.type == 'mps':\n"
                "            self.mhr.to('cpu')\n"
                "            _expr_cpu = expr_params.to('cpu') if expr_params is not None else None\n"
                "            curr_skinned_verts, curr_skel_state = self.mhr(\n"
                "                shape_params.to('cpu'), model_params.to('cpu'), _expr_cpu\n"
                "            )\n"
                "            curr_skinned_verts = curr_skinned_verts.to(_orig_dev)\n"
                "            curr_skel_state = curr_skel_state.to(_orig_dev)\n"
                "        else:\n"
                "            curr_skinned_verts, curr_skel_state = self.mhr(\n"
                "                shape_params, model_params, expr_params\n"
                "            )",
            ),
        ],
    ):
        modified.append(mhr_head_path)

    # 4. build_models.py — keep MHR TorchScript modules on CPU after model.to('mps')
    build_models_path = pkg_dir / "build_models.py"
    if _apply_replacements(
        build_models_path,
        [
            (
                "    model = model.to(device)\n    model.eval()",
                f"    model = model.to(device)\n"
                f"    {PATCH_MARKER}\n"
                "    if torch.device(device).type == 'mps':\n"
                "        for _head_name in ('head_pose', 'head_pose_hand'):\n"
                "            _head = getattr(model, _head_name, None)\n"
                "            if _head is not None and hasattr(_head, 'mhr'):\n"
                "                _head.mhr.to('cpu')\n"
                "    model.eval()",
            ),
        ],
    ):
        modified.append(build_models_path)

    return modified


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Apple Silicon patches to sam-3d-body.")
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=DEFAULT_SAM3D_BODY_DIR,
        help="Path to third_party/sam-3d-body",
    )
    args = parser.parse_args()
    changed = patch_sam3d_body(args.repo_dir)
    if changed:
        print(f"✅ Applied Apple Silicon MPS patch to {len(changed)} file(s) in {args.repo_dir}:")
        for p in changed:
            print(f"   - {p.relative_to(args.repo_dir)}")
    else:
        print(f"✅ Apple Silicon MPS patch already applied in {args.repo_dir}")


if __name__ == "__main__":
    main()
