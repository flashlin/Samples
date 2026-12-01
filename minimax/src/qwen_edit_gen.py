#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image

from image_gen_common import (
    MIN_DIMENSION,
    OUTPUTS_DIR,
    PROMPTS_DIR,
    SPATIAL_MULTIPLE,
    ask,
    expected_output_paths,
    find_mflux_bin,
    fzf_pick,
    order_prompt_choices,
    read_prompt_text,
    report_saved_outputs,
    resolve_existing_file,
    resolve_positive_int,
    resolve_seeds,
    sanitize_stem,
    snap_to_multiple,
)

PROMPT_PREFIX = "prompt_edit_"
DEFAULT_MODEL = "mflux-community/qwen-image-edit-2511-mflux-q8"
BASE_MODEL = "qwen-image-edit-2511"
DEFAULT_STEPS = 20
DEFAULT_COUNT = 1
AUTO_RESOLUTION = "auto"
AUTO_TARGET_PIXELS = 1024 * 1024
NO_QUANTIZE = 0


@dataclass(frozen=True)
class EditRunSettings:
    image_paths: List[Path]
    prompt_path: Path
    prompt: str
    negative_prompt: Optional[str]
    width: int
    height: int
    steps: int
    guidance: Optional[float]
    seeds: List[int]
    model: str
    quantize: Optional[int]
    low_ram: bool
    output_path: Path


def clean_dropped_path(raw: str) -> str:
    stripped = raw.strip()
    if not stripped:
        return stripped
    parts = shlex.split(stripped)
    return parts[0] if len(parts) == 1 else stripped


def select_image_paths(cli_images: Optional[Sequence[str]], non_interactive: bool) -> List[Path]:
    if cli_images:
        return [resolve_existing_file(raw) for raw in cli_images]
    if non_interactive:
        raise SystemExit("--image is required with --yes")
    try:
        raw = input("👉 Source image path (drag the file here): ")
    except EOFError:
        raw = ""
    cleaned = clean_dropped_path(raw)
    if not cleaned:
        raise SystemExit("No source image given.")
    return [resolve_existing_file(cleaned)]


def list_prompt_choices() -> List[str]:
    names = (p.name for p in PROMPTS_DIR.glob("*.txt"))
    return order_prompt_choices(names, None, PROMPT_PREFIX)


def select_prompt_file(cli_prompt_file: Optional[str]) -> Path:
    if cli_prompt_file:
        return resolve_existing_file(cli_prompt_file)
    choices = list_prompt_choices()
    if not choices:
        raise SystemExit(f"No .txt prompt files found in {PROMPTS_DIR}")
    return PROMPTS_DIR / fzf_pick(choices, "Edit prompt file>")


def auto_resolution(source_size: Tuple[int, int]) -> Tuple[int, int]:
    width, height = source_size
    scale = math.sqrt(AUTO_TARGET_PIXELS / (width * height))
    return snap_to_multiple(round(width * scale)), snap_to_multiple(round(height * scale))


def parse_resolution(raw: str, source_size: Tuple[int, int]) -> Tuple[int, int]:
    cleaned = raw.strip().lower().replace("*", "x").replace("×", "x")
    if cleaned in ("", AUTO_RESOLUTION):
        return auto_resolution(source_size)
    parts = cleaned.split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{raw}', expected WxH such as 1568x640 or '{AUTO_RESOLUTION}'")
    width, height = int(parts[0].strip()), int(parts[1].strip())
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise ValueError(f"Width and height must be at least {MIN_DIMENSION}")
    return snap_to_multiple(width), snap_to_multiple(height)


def resolve_resolution(cli_resolution: Optional[str], source_size: Tuple[int, int], non_interactive: bool) -> Tuple[int, int]:
    auto_width, auto_height = auto_resolution(source_size)
    raw = cli_resolution or ask(
        f"Resolution (WxH, multiples of {SPATIAL_MULTIPLE}; {AUTO_RESOLUTION} = {auto_width}x{auto_height}, about 1 MP, same aspect as source)",
        AUTO_RESOLUTION,
        non_interactive,
    )
    try:
        return parse_resolution(raw, source_size)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def read_image_size(image_path: Path) -> Tuple[int, int]:
    with Image.open(image_path) as image:
        return image.size


def build_output_path(output_dir: Path, image_path: Path, prompt_path: Path, size: Tuple[int, int]) -> Path:
    image_stem = sanitize_stem(image_path.stem)[:40]
    prompt_stem = sanitize_stem(prompt_path.stem.removeprefix(PROMPT_PREFIX))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"qwen_edit_{prompt_stem}_{image_stem}_{size[0]}x{size[1]}_{timestamp}.png"


def build_mflux_command(settings: EditRunSettings, mflux_bin: Optional[str] = None) -> List[str]:
    cmd = [
        mflux_bin or find_mflux_bin("mflux-generate-qwen-edit"),
        "--model", settings.model,
        "--base-model", BASE_MODEL,
        "--image-paths", *[str(p) for p in settings.image_paths],
        "--prompt", settings.prompt,
        "--width", str(settings.width),
        "--height", str(settings.height),
        "--steps", str(settings.steps),
        "--seed", *[str(seed) for seed in settings.seeds],
        "--output", str(settings.output_path),
    ]
    if settings.negative_prompt:
        cmd.extend(["--negative-prompt", settings.negative_prompt])
    if settings.guidance is not None:
        cmd.extend(["--guidance", str(settings.guidance)])
    if settings.quantize is not None:
        cmd.extend(["--quantize", str(settings.quantize)])
    if settings.low_ram:
        cmd.append("--low-ram")
    return cmd


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Edit an image with a text instruction using Qwen-Image-Edit-2511 on Apple Silicon (MLX / mflux)."
    )
    parser.add_argument("--image", "-i", nargs="+", help="Source image path(s); the first one sets the auto resolution")
    parser.add_argument("--prompt-file", help="Skip fzf: path to the edit instruction text file (default: pick from prompts/)")
    parser.add_argument("--negative-prompt", help="Things the edit should avoid")
    parser.add_argument("--resolution", help=f"Output WxH or '{AUTO_RESOLUTION}' (default: about 1 MP with the source aspect ratio)")
    parser.add_argument("--steps", type=int, help=f"Inference steps (default: {DEFAULT_STEPS})")
    parser.add_argument("--guidance", type=float, help="Guidance scale (default: mflux default)")
    parser.add_argument("--count", "-n", type=int, help=f"Number of images (default: {DEFAULT_COUNT})")
    parser.add_argument("--seed", type=int, help="Starting random seed (increments by 1 when --count > 1)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"mflux model name, HF repo or local path (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--quantize", "-q",
        type=int,
        choices=(NO_QUANTIZE, 3, 4, 5, 6, 8),
        default=NO_QUANTIZE,
        help=f"Runtime quantization bits, {NO_QUANTIZE} = none; the default model is already 8-bit (default: {NO_QUANTIZE})",
    )
    parser.add_argument("--low-ram", action="store_true", help="Enable mflux --low-ram mode")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help=f"Output directory (default: {OUTPUTS_DIR})")
    parser.add_argument("--yes", "-y", action="store_true", help="Non-interactive: use defaults for resolution, steps and count")
    parser.add_argument("--dry-run", action="store_true", help="Print the mflux command without downloading or generating")
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace) -> EditRunSettings:
    print("🖌️  Qwen-Image-Edit-2511 (Apple Silicon MLX / mflux)")
    image_paths = select_image_paths(args.image, args.yes)
    prompt_path = select_prompt_file(args.prompt_file)
    print(f"🖼️  Source image: {image_paths[0]}")
    print(f"📄 Prompt file: {prompt_path}")

    width, height = resolve_resolution(args.resolution, read_image_size(image_paths[0]), args.yes)
    steps = resolve_positive_int(args.steps, "Inference steps", DEFAULT_STEPS, args.yes, "Steps")
    count = resolve_positive_int(args.count, "Number of images", DEFAULT_COUNT, args.yes, "Count")

    return EditRunSettings(
        image_paths=image_paths,
        prompt_path=prompt_path,
        prompt=read_prompt_text(prompt_path),
        negative_prompt=args.negative_prompt,
        width=width,
        height=height,
        steps=steps,
        guidance=args.guidance,
        seeds=resolve_seeds(args.seed, count),
        model=args.model,
        quantize=None if args.quantize == NO_QUANTIZE else args.quantize,
        low_ram=args.low_ram,
        output_path=build_output_path(args.output_dir.expanduser().resolve(), image_paths[0], prompt_path, (width, height)),
    )


def describe_settings(settings: EditRunSettings) -> str:
    seeds_text = ", ".join(str(s) for s in settings.seeds)
    quantize_text = f"runtime {settings.quantize}-bit" if settings.quantize else "no runtime quantize"
    return (
        f"📐 {settings.width}x{settings.height}, {settings.steps} steps, {len(settings.seeds)} image(s), "
        f"seed(s) [{seeds_text}], model {settings.model}, {quantize_text}"
    )


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    settings = build_settings(args)
    print(describe_settings(settings))

    cmd = build_mflux_command(settings)
    planned_outputs = expected_output_paths(settings.output_path, settings.seeds)

    if args.dry_run:
        print("🧪 Dry-run command:")
        print("   " + subprocess.list2cmdline(cmd))
        for path in planned_outputs:
            print(f"🖼️  Planned output: {path}")
        return 0

    settings.output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"🚀 Editing -> {settings.output_path.parent} (first run downloads about 38 GB of weights) ...")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    return report_saved_outputs(planned_outputs, settings.output_path)


if __name__ == "__main__":
    try:
        sys.exit(run_cli())
    except KeyboardInterrupt:
        sys.exit(130)
