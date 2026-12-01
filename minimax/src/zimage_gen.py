#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from image_gen_common import (
    OUTPUTS_DIR,
    PROMPTS_DIR,
    SPATIAL_MULTIPLE,
    ask,
    execute_mflux,
    expected_output_paths,
    find_mflux_bin,
    fzf_pick,
    normalize_resolution_text,
    order_prompt_choices,
    parse_dimensions,
    print_dry_run,
    read_prompt_text,
    resolve_existing_file,
    resolve_positive_int,
    resolve_seeds,
    sanitize_stem,
)

PROMPT_PREFIX = "prompt_zimage_"
DEFAULT_MODEL = "mflux-community/z-image-turbo-mflux-q8"
BASE_MODEL = "z-image-turbo"
DEFAULT_SIZE = (1024, 1024)
DEFAULT_STEPS = 9
DEFAULT_COUNT = 1


@dataclass(frozen=True)
class ZImageRunSettings:
    prompt_path: Path
    prompt: str
    width: int
    height: int
    steps: int
    seeds: List[int]
    model: str
    low_ram: bool
    output_path: Path


def list_prompt_choices() -> List[str]:
    names = (p.name for p in PROMPTS_DIR.glob("*.txt"))
    return order_prompt_choices(names, None, PROMPT_PREFIX)


def select_prompt_file(cli_prompt_file: Optional[str]) -> Path:
    if cli_prompt_file:
        return resolve_existing_file(cli_prompt_file)
    choices = list_prompt_choices()
    if not choices:
        raise SystemExit(f"No .txt prompt files found in {PROMPTS_DIR}")
    return PROMPTS_DIR / fzf_pick(choices, "Prompt file>")


def parse_resolution(raw: str) -> Tuple[int, int]:
    if not normalize_resolution_text(raw):
        return DEFAULT_SIZE
    return parse_dimensions(raw)


def resolve_resolution(cli_resolution: Optional[str], non_interactive: bool) -> Tuple[int, int]:
    raw = cli_resolution or ask(
        f"Resolution (WxH, multiples of {SPATIAL_MULTIPLE})",
        f"{DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}",
        non_interactive,
    )
    try:
        return parse_resolution(raw)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def build_output_path(output_dir: Path, prompt_path: Path, size: Tuple[int, int]) -> Path:
    stem = sanitize_stem(prompt_path.stem.removeprefix(PROMPT_PREFIX))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"zimage_turbo_{stem}_{size[0]}x{size[1]}_{timestamp}.png"


def build_mflux_command(settings: ZImageRunSettings, mflux_bin: Optional[str] = None) -> List[str]:
    cmd = [
        mflux_bin or find_mflux_bin("mflux-generate-z-image-turbo"),
        "--model", settings.model,
        "--base-model", BASE_MODEL,
        "--prompt", settings.prompt,
        "--width", str(settings.width),
        "--height", str(settings.height),
        "--steps", str(settings.steps),
        "--seed", *[str(seed) for seed in settings.seeds],
        "--output", str(settings.output_path),
    ]
    if settings.low_ram:
        cmd.append("--low-ram")
    return cmd


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate photorealistic image(s) with Z-Image-Turbo on Apple Silicon (MLX / mflux)."
    )
    parser.add_argument("--prompt-file", help="Skip fzf: path to prompt text file (default: pick from prompts/)")
    parser.add_argument("--resolution", help=f"Output WxH (multiples of {SPATIAL_MULTIPLE}), default {DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}")
    parser.add_argument("--steps", type=int, help=f"Inference steps (default: {DEFAULT_STEPS})")
    parser.add_argument("--count", "-n", type=int, help=f"Number of images (default: {DEFAULT_COUNT})")
    parser.add_argument("--seed", type=int, help="Starting random seed (increments by 1 when --count > 1)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"mflux model name, HF repo or local path (default: {DEFAULT_MODEL})")
    parser.add_argument("--low-ram", action="store_true", help="Enable mflux --low-ram mode")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help=f"Output directory (default: {OUTPUTS_DIR})")
    parser.add_argument("--yes", "-y", action="store_true", help="Non-interactive: use defaults for resolution, steps and count")
    parser.add_argument("--dry-run", action="store_true", help="Print the mflux command without downloading or generating")
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace) -> ZImageRunSettings:
    print("📷 Z-Image-Turbo (Apple Silicon MLX / mflux)")
    prompt_path = select_prompt_file(args.prompt_file)
    print(f"📄 Prompt file: {prompt_path}")

    width, height = resolve_resolution(args.resolution, args.yes)
    steps = resolve_positive_int(args.steps, "Inference steps", DEFAULT_STEPS, args.yes, "Steps")
    count = resolve_positive_int(args.count, "Number of images", DEFAULT_COUNT, args.yes, "Count")

    return ZImageRunSettings(
        prompt_path=prompt_path,
        prompt=read_prompt_text(prompt_path),
        width=width,
        height=height,
        steps=steps,
        seeds=resolve_seeds(args.seed, count),
        model=args.model,
        low_ram=args.low_ram,
        output_path=build_output_path(args.output_dir.expanduser().resolve(), prompt_path, (width, height)),
    )


def describe_settings(settings: ZImageRunSettings) -> str:
    seeds_text = ", ".join(str(s) for s in settings.seeds)
    return (
        f"📐 {settings.width}x{settings.height}, {settings.steps} steps, {len(settings.seeds)} image(s), "
        f"seed(s) [{seeds_text}], model {settings.model}"
    )


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    settings = build_settings(args)
    print(describe_settings(settings))

    cmd = build_mflux_command(settings)
    planned_outputs = expected_output_paths(settings.output_path, settings.seeds)
    if args.dry_run:
        return print_dry_run(cmd, planned_outputs)
    return execute_mflux(cmd, planned_outputs, settings.output_path, f"Generating {len(settings.seeds)} image(s) (first run downloads about 11 GB of weights)")


if __name__ == "__main__":
    try:
        sys.exit(run_cli())
    except KeyboardInterrupt:
        sys.exit(130)
