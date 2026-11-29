#!/usr/bin/env python3
"""
Stage 1: Prompt-to-Mask Segmentation for Photo-to-3D (`gen-p2m.sh`).

Backends:
  - `gdino-sam2` (default when text prompt is provided — 100% ungated!):
      1. GroundingDINO (`IDEA-Research/grounding-dino-base`) locates bounding
         box(es) matching the text prompt.
      2. Meta SAM 2.1 (`facebook/sam2.1-hiera-large`) produces a pixel-exact
         segmentation mask inside the selected bounding box.
  - `rembg` (default when text prompt is empty):
      Automatic foreground background removal keeping the main subject.
  - `sam3` (optional gated):
      Meta SAM 3 (`facebook/sam3`) native concept segmentation.

Outputs written to `output_dir`:
  - `mask.png`         : 8-bit grayscale binary mask (0 / 255)
  - `extracted.png`    : RGBA foreground cutout (used directly by TRELLIS.2 / Hunyuan3D)
  - `mask_overlay.png` : Visual preview overlay with bounding box
"""

from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from p2m_assets import MODEL_SPECS, is_model_ready


@dataclass(frozen=True)
class SegmentationResult:
    mask: np.ndarray  # bool (H, W)
    bbox_xyxy: np.ndarray  # float32 (4,) -> [x1, y1, x2, y2]
    backend: str
    prompt: str
    score: float
    num_instances: int
    selected_index: int
    mask_path: Path
    extracted_path: Path
    overlay_path: Path

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "prompt": self.prompt,
            "score": float(self.score),
            "num_instances": int(self.num_instances),
            "selected_index": int(self.selected_index),
            "bbox_xyxy": [float(v) for v in self.bbox_xyxy.tolist()],
            "mask_pixels": int(self.mask.sum()),
            "mask_coverage": float(self.mask.mean()),
            "mask_path": str(self.mask_path),
            "extracted_path": str(self.extracted_path),
            "overlay_path": str(self.overlay_path),
        }


def compute_tight_bbox(mask: np.ndarray) -> np.ndarray:
    """Return [x1, y1, x2, y2] tight bounding box around True pixels in `mask`."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(ys) == 0:
        h, w = mask.shape[:2]
        return np.array([0.0, 0.0, float(w), float(h)], dtype=np.float32)
    return np.array(
        [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
        dtype=np.float32,
    )


def save_segmentation_artifacts(
    image: Image.Image,
    mask: np.ndarray,
    bbox_xyxy: np.ndarray,
    output_dir: Path,
) -> Tuple[Path, Path, Path]:
    """Write mask.png, extracted.png (RGBA), and mask_overlay.png into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    mask_bool = mask.astype(bool)
    mask_u8 = (mask_bool.astype(np.uint8)) * 255

    mask_path = output_dir / "mask.png"
    Image.fromarray(mask_u8, mode="L").save(mask_path)

    rgba = np.dstack([rgb, mask_u8])
    extracted_path = output_dir / "extracted.png"
    Image.fromarray(rgba, mode="RGBA").save(extracted_path)

    # Visual overlay (green tint on mask + cyan bounding box)
    overlay = rgb.astype(np.float32)
    tint = np.array([40.0, 220.0, 120.0], dtype=np.float32)
    overlay[mask_bool] = overlay[mask_bool] * 0.55 + tint * 0.45
    overlay[~mask_bool] = overlay[~mask_bool] * 0.45
    overlay_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(overlay_img)
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy.tolist()]
    draw.rectangle(
        [x1, y1, x2, y2],
        outline=(0, 240, 255),
        width=max(2, min(rgb.shape[:2]) // 200),
    )
    overlay_path = output_dir / "mask_overlay.png"
    overlay_img.save(overlay_path)

    return mask_path, extracted_path, overlay_path


def _select_device(preferred: Optional[str] = None) -> str:
    import torch

    if preferred and preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clear_torch_cache(dev: str) -> None:
    import torch

    gc.collect()
    if dev == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif dev == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def format_gdino_prompt(prompt: str) -> str:
    """GroundingDINO expects lowercase dot-terminated phrases (e.g. 'red chair.')."""
    cleaned = prompt.strip().lower()
    if not cleaned.endswith("."):
        cleaned += "."
    return cleaned


def _segment_with_gdino_sam2(
    image: Image.Image,
    prompt: str,
    *,
    threshold: float = 0.25,
    instance_index: Optional[int] = None,
    merge_instances: bool = False,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float, int, int]:
    import torch
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        Sam2Model,
        Sam2Processor,
    )

    dev = _select_device(device)
    gdino_spec = MODEL_SPECS["grounding_dino"]
    sam2_spec = MODEL_SPECS["sam2"]
    gdino_src = str(gdino_spec.local_dir) if is_model_ready(gdino_spec) else gdino_spec.repo_id
    sam2_src = str(sam2_spec.local_dir) if is_model_ready(sam2_spec) else sam2_spec.repo_id

    gdino_text = format_gdino_prompt(prompt)
    print(f"🔎 [GroundingDINO] Detecting {prompt!r} on {dev}...")
    gdino_proc = AutoProcessor.from_pretrained(gdino_src)
    gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_src).to(dev)
    gdino_model.eval()

    try:
        inputs = gdino_proc(images=image, text=gdino_text, return_tensors="pt")
        inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = gdino_model(**inputs)

        det = gdino_proc.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=threshold,
            text_threshold=threshold,
            target_sizes=[(image.height, image.width)],
        )[0]
        boxes_np = det["boxes"].detach().cpu().numpy().astype(np.float32)
        scores_np = det["scores"].detach().cpu().numpy().astype(np.float32)
    finally:
        del gdino_model, gdino_proc
        _clear_torch_cache(dev)

    if len(scores_np) == 0:
        raise RuntimeError(
            f"GroundingDINO did not detect any object matching {prompt!r} (threshold={threshold}). "
            "Try lowering --threshold, simplifying the English noun, or pressing Enter for auto rembg."
        )

    order = np.argsort(-scores_np)
    boxes_np = boxes_np[order]
    scores_np = scores_np[order]
    num_instances = len(scores_np)
    print(
        f"✅ [GroundingDINO] Found {num_instances} match(es) for {prompt!r} "
        f"(top score: {scores_np[0]:.3f})"
    )

    if merge_instances:
        selected_boxes = boxes_np.tolist()
        sel_idx = -1
        top_score = float(scores_np[0])
    else:
        sel_idx = 0 if instance_index is None else int(instance_index)
        if sel_idx < 0 or sel_idx >= num_instances:
            raise ValueError(
                f"--instance-index {sel_idx} out of range (detected {num_instances} instance(s))."
            )
        selected_boxes = [boxes_np[sel_idx].tolist()]
        top_score = float(scores_np[sel_idx])

    print(f"✂️  [SAM 2.1] Refining pixel mask on {dev}...")
    sam2_proc = Sam2Processor.from_pretrained(sam2_src)
    sam2_model = Sam2Model.from_pretrained(sam2_src).to(dev)
    sam2_model.eval()

    try:
        # input_boxes expects shape [batch, num_boxes, 4]
        sam_inputs = sam2_proc(
            images=image,
            input_boxes=[selected_boxes],
            return_tensors="pt",
        )
        sam_inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in sam_inputs.items()}
        with torch.no_grad():
            sam_outputs = sam2_model(**sam_inputs, multimask_output=True)

        post_masks = sam2_proc.post_process_masks(
            sam_outputs.pred_masks.cpu(),
            sam_inputs["original_sizes"].cpu(),
        )[0]  # (num_boxes, num_multimasks, H, W)
        iou_scores = sam_outputs.iou_scores.detach().cpu().numpy()[0]  # (num_boxes, num_multimasks)

        combined = np.zeros((image.height, image.width), dtype=bool)
        for box_idx in range(post_masks.shape[0]):
            best_m = int(np.argmax(iou_scores[box_idx]))
            combined |= post_masks[box_idx, best_m].numpy() > 0.5

        if not combined.any():
            raise RuntimeError("SAM 2.1 returned an empty mask for the detected box.")

        tight_box = compute_tight_bbox(combined)
        return combined, tight_box, top_score, num_instances, sel_idx
    finally:
        del sam2_model, sam2_proc
        _clear_torch_cache(dev)


def _segment_with_sam3(
    image: Image.Image,
    prompt: str,
    *,
    threshold: float = 0.3,
    mask_threshold: float = 0.5,
    instance_index: Optional[int] = None,
    merge_instances: bool = False,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float, int, int]:
    import torch
    from transformers import Sam3Model, Sam3Processor

    spec = MODEL_SPECS["sam3"]
    model_source = str(spec.local_dir) if is_model_ready(spec) else spec.repo_id
    token = os.environ.get("HF_TOKEN")
    dev = _select_device(device)

    print(f"🔎 [SAM 3] Loading {model_source} on {dev} for prompt: {prompt!r}...")
    load_kwargs: Dict[str, Any] = {}
    if not is_model_ready(spec) and token:
        load_kwargs["token"] = token

    processor = Sam3Processor.from_pretrained(model_source, **load_kwargs)
    model = Sam3Model.from_pretrained(model_source, **load_kwargs)
    model.to(dev)
    model.eval()

    try:
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=mask_threshold,
            target_sizes=[(image.height, image.width)],
        )
        res = results[0]
        masks_t = res["masks"]
        scores_t = res["scores"]

        if len(scores_t) == 0:
            raise RuntimeError(
                f"SAM 3 did not detect any object matching prompt {prompt!r} "
                f"(threshold={threshold}). Try lowering --threshold or simplifying the prompt."
            )

        scores = scores_t.detach().cpu().numpy().astype(np.float32)
        order = np.argsort(-scores)
        masks_np = masks_t.detach().cpu().numpy()[order] > 0.5
        scores = scores[order]

        num_instances = len(scores)
        print(
            f"✅ [SAM 3] Detected {num_instances} instance(s) for {prompt!r} "
            f"(top score: {scores[0]:.3f})"
        )

        if merge_instances:
            merged_mask = np.any(masks_np, axis=0)
            return merged_mask, compute_tight_bbox(merged_mask), float(scores[0]), num_instances, -1

        idx = 0 if instance_index is None else int(instance_index)
        if idx < 0 or idx >= num_instances:
            raise ValueError(
                f"--instance-index {idx} out of range (detected {num_instances} instance(s))."
            )
        chosen_mask = masks_np[idx].astype(bool)
        return chosen_mask, compute_tight_bbox(chosen_mask), float(scores[idx]), num_instances, idx
    finally:
        del model, processor
        _clear_torch_cache(dev)


def _segment_with_rembg(image: Image.Image) -> Tuple[np.ndarray, np.ndarray, float, int, int]:
    # If the source image already has a meaningful alpha channel, preserve it directly
    if image.mode == "RGBA":
        alpha_orig = np.array(image)[:, :, 3]
        if alpha_orig.min() < 250 and (alpha_orig > 127).any():
            print("✂️  [alpha] Input image already has transparency — preserving existing alpha mask.")
            mask = alpha_orig > 127
            return mask.astype(bool), compute_tight_bbox(mask), 1.0, 1, 0

    from rembg import remove

    print("✂️  [rembg] No text prompt given — extracting primary foreground subject...")
    rgba = remove(image.convert("RGB"))
    alpha = np.array(rgba.convert("RGBA"))[:, :, 3]
    mask = alpha > 127
    if not mask.any():
        mask = alpha > 16
    if not mask.any():
        raise RuntimeError("rembg produced an empty foreground mask.")

    try:
        from scipy import ndimage

        labeled, count = ndimage.label(mask)
        if count > 1:
            sizes = ndimage.sum(mask, labeled, range(1, count + 1))
            largest_label = int(np.argmax(sizes)) + 1
            mask = labeled == largest_label
    except Exception:
        pass

    return mask.astype(bool), compute_tight_bbox(mask), 1.0, 1, 0


def segment_image(
    image_path: Path,
    prompt: str,
    output_dir: Path,
    *,
    mask_backend: str = "auto",
    threshold: float = 0.25,
    mask_threshold: float = 0.5,
    instance_index: Optional[int] = None,
    merge_instances: bool = False,
    device: Optional[str] = None,
) -> SegmentationResult:
    """Segment target object/person from `image_path` using GroundingDINO+SAM2, SAM 3, or rembg."""
    raw_image = Image.open(image_path)
    image = raw_image.convert("RGB")
    clean_prompt = (prompt or "").strip()

    if mask_backend == "auto":
        chosen_backend = "gdino-sam2" if clean_prompt else "rembg"
    elif mask_backend in ("gdino-sam2", "sam3", "rembg"):
        chosen_backend = mask_backend
    else:
        raise ValueError(f"Unsupported mask_backend: {mask_backend}")

    if chosen_backend == "gdino-sam2":
        if not clean_prompt:
            raise ValueError("gdino-sam2 requires a non-empty text prompt (or use --mask-backend auto/rembg).")
        mask, bbox, score, count, sel_idx = _segment_with_gdino_sam2(
            image,
            clean_prompt,
            threshold=threshold,
            instance_index=instance_index,
            merge_instances=merge_instances,
            device=device,
        )
    elif chosen_backend == "sam3":
        if not clean_prompt:
            raise ValueError("SAM 3 requires a non-empty text prompt (or use --mask-backend auto/rembg).")
        mask, bbox, score, count, sel_idx = _segment_with_sam3(
            image,
            clean_prompt,
            threshold=threshold,
            mask_threshold=mask_threshold,
            instance_index=instance_index,
            merge_instances=merge_instances,
            device=device,
        )
    else:
        mask, bbox, score, count, sel_idx = _segment_with_rembg(raw_image)

    mask_path, extracted_path, overlay_path = save_segmentation_artifacts(
        image, mask, bbox, output_dir
    )
    result = SegmentationResult(
        mask=mask,
        bbox_xyxy=bbox,
        backend=chosen_backend,
        prompt=clean_prompt,
        score=score,
        num_instances=count,
        selected_index=sel_idx,
        mask_path=mask_path,
        extracted_path=extracted_path,
        overlay_path=overlay_path,
    )
    (output_dir / "segmentation.json").write_text(
        json.dumps(result.to_metadata(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result
