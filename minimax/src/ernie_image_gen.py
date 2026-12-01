#!/usr/bin/env python3
"""
Interactive & CLI image generator using ERNIE-Image-Turbo Q8 on Apple Silicon (MLX / mflux).

Features:
- Uses `fzf` to pick a prompt file from `prompts/` (or accepts `--prompt-file`)
- Prompts for resolution (default 1024x1024), steps (default 8), and image count (default 1)
- Automatically verifies/downloads ERNIE-Image-Turbo Q8 MLX weights into `models/ernie-image-turbo-q8/`
- Runs `mflux-generate-ernie-image-turbo` once per batch (loading weights once for multiple images)
- Writes generated PNG(s) into `outputs/`
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from ernie_image_assets import (
    DEFAULT_ERNIE_MODEL_DIR,
    DEFAULT_ERNIE_REPO_ID,
    MODELS_DIR,
    ensure_ernie_image_assets,
)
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

PROMPT_TEMPLATE_FILE = Path(__file__).resolve().parent / "prompt_templates" / "ernie" / "t2i.txt"

PROMPT_PREFIX = "prompt_ernie_"
DEFAULT_PROMPT_NAME = f"{PROMPT_PREFIX}t2i.txt"

DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_STEPS = 8
DEFAULT_COUNT = 1


@dataclass(frozen=True)
class ErnieRunSettings:
    prompt_path: Path
    prompt: str
    width: int
    height: int
    steps: int
    seeds: List[int]
    model_source: str
    model_dir: Optional[Path]
    repo_id: Optional[str]
    quantize: Optional[int]
    low_ram: bool
    vae_tiling: bool
    metadata: bool
    output_path: Path
    timestamp: str






def ensure_default_prompt() -> Path:
    target = PROMPTS_DIR / DEFAULT_PROMPT_NAME
    if target.is_file():
        return target
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    if PROMPT_TEMPLATE_FILE.is_file():
        shutil.copy2(PROMPT_TEMPLATE_FILE, target)
    else:
        target.write_text(
            "A cinematic portrait under warm evening street lamps, 35mm film grain, natural lighting.\n",
            encoding="utf-8",
        )
    print(f"📝 Created default ERNIE prompt template: {target}")
    return target


def list_prompt_choices() -> List[str]:
    names = (p.name for p in PROMPTS_DIR.glob("*.txt"))
    return order_prompt_choices(names, DEFAULT_PROMPT_NAME, PROMPT_PREFIX)


def select_prompt_file(cli_prompt_file: Optional[str]) -> Path:
    if cli_prompt_file:
        return resolve_existing_file(cli_prompt_file)
    ensure_default_prompt()
    choices = list_prompt_choices()
    if not choices:
        raise SystemExit(f"No .txt prompt files found in {PROMPTS_DIR}")
    return PROMPTS_DIR / fzf_pick(choices, "Prompt file>")






def parse_resolution(raw: str) -> Tuple[int, int]:
    cleaned = raw.strip().lower().replace("*", "x").replace("×", "x")
    if not cleaned:
        return DEFAULT_WIDTH, DEFAULT_HEIGHT
    if "x" not in cleaned:
        raise ValueError(f"解析度格式錯誤 '{raw}'，請輸入如 1024x1024 或 1280x720")
    parts = cleaned.split("x")
    if len(parts) != 2:
        raise ValueError(f"解析度格式錯誤 '{raw}'，請輸入如 1024x1024")
    width, height = int(parts[0].strip()), int(parts[1].strip())
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise ValueError(f"解析度長寬至少需 {MIN_DIMENSION} 以上")
    return snap_to_multiple(width), snap_to_multiple(height)




def resolve_resolution(cli_resolution: Optional[str], non_interactive: bool) -> Tuple[int, int]:
    default_text = f"{DEFAULT_WIDTH}x{DEFAULT_HEIGHT}"
    raw = cli_resolution or ask(
        f"Resolution (WxH, multiples of {SPATIAL_MULTIPLE})",
        default_text,
        non_interactive,
    )
    try:
        return parse_resolution(raw)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc








def build_output_path(
    output_dir: Path,
    prompt_path: Path,
    width: int,
    height: int,
    timestamp: str,
) -> Path:
    stem = sanitize_stem(prompt_path.stem)
    return output_dir / f"ernie_turbo_{stem}_{width}x{height}_{timestamp}.png"




def _is_hf_repo_id(spec: str) -> bool:
    return (
        "/" in spec
        and spec.count("/") == 1
        and not spec.startswith(("/", "./", "../", "~"))
    )


def resolve_model_target(
    cli_model: Optional[str],
    cli_model_dir: Optional[Path],
) -> Tuple[str, Optional[Path], Optional[str]]:
    """
    Resolve `(model_source_for_mflux, local_dir_to_ensure, hf_repo_id_to_download)`.

    - Default: downloads `DEFAULT_ERNIE_REPO_ID` into `DEFAULT_ERNIE_MODEL_DIR`.
    - Local directory passed to `--model`: uses it directly without downloading.
    - Custom HF repo ID (`org/repo`) passed to `--model`: downloads it into `--model-dir`
      (or `models/<sanitized_repo_name>/`) so all models stay managed under `models/`.
    """
    if cli_model is None:
        target_dir = (cli_model_dir or DEFAULT_ERNIE_MODEL_DIR).expanduser().resolve()
        return str(target_dir), target_dir, DEFAULT_ERNIE_REPO_ID

    candidate_path = Path(cli_model).expanduser()
    if candidate_path.exists():
        resolved = candidate_path.resolve()
        if not resolved.is_dir():
            raise SystemExit(f"--model path must be a directory: {resolved}")
        return str(resolved), None, None

    if _is_hf_repo_id(cli_model):
        if cli_model_dir is not None:
            target_dir = cli_model_dir.expanduser().resolve()
        elif cli_model == DEFAULT_ERNIE_REPO_ID:
            target_dir = DEFAULT_ERNIE_MODEL_DIR.resolve()
        else:
            repo_slug = sanitize_stem(cli_model.split("/", 1)[1])
            target_dir = (MODELS_DIR / repo_slug).resolve()
        return str(target_dir), target_dir, cli_model

    raise SystemExit(
        f"Model not found: {cli_model!r}. "
        f"Pass a local directory path or a Hugging Face repo ID (org/model)."
    )


def find_mflux_ernie_bin() -> str:
    return find_mflux_bin("mflux-generate-ernie-image-turbo")


def build_mflux_command(settings: ErnieRunSettings, mflux_bin: Optional[str] = None) -> List[str]:
    binary = mflux_bin or find_mflux_ernie_bin()
    cmd = [
        binary,
        "--model",
        settings.model_source,
        "--base-model",
        "ernie-image-turbo",
        "--prompt",
        settings.prompt,
        "--width",
        str(settings.width),
        "--height",
        str(settings.height),
        "--steps",
        str(settings.steps),
        "--seed",
        *[str(seed) for seed in settings.seeds],
        "--output",
        str(settings.output_path),
    ]
    if settings.quantize is not None:
        cmd.extend(["--quantize", str(settings.quantize)])
    if settings.low_ram:
        cmd.append("--low-ram")
    if settings.vae_tiling:
        cmd.append("--vae-tiling")
    if settings.metadata:
        cmd.append("--metadata")
    return cmd


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate image(s) with ERNIE-Image-Turbo Q8 on Apple Silicon (MLX / mflux)."
    )
    parser.add_argument(
        "--prompt-file",
        help="Skip fzf: path to prompt text file (default: pick from prompts/)",
    )
    parser.add_argument(
        "--resolution",
        help=f"Output WxH (multiples of {SPATIAL_MULTIPLE}), default {DEFAULT_WIDTH}x{DEFAULT_HEIGHT}",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help=f"Inference steps (default: {DEFAULT_STEPS})",
    )
    parser.add_argument(
        "--count",
        "-n",
        type=int,
        help=f"Number of images to generate (default: {DEFAULT_COUNT})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Starting random seed (increments by 1 when --count > 1)",
    )
    parser.add_argument(
        "--model",
        help=f"Override model repo ID or local path (default: {DEFAULT_ERNIE_REPO_ID})",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help=f"Local model directory for downloaded weights (default: {DEFAULT_ERNIE_MODEL_DIR})",
    )
    parser.add_argument(
        "--quantize",
        "-q",
        type=int,
        choices=(3, 4, 5, 6, 8),
        default=None,
        help="Optional runtime quantization bits (not needed for pre-quantized Q8 weights)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help=f"Output directory for generated images (default: {OUTPUTS_DIR})",
    )
    parser.add_argument(
        "--low-ram",
        action="store_true",
        help="Enable mflux --low-ram mode to reduce peak memory usage",
    )
    parser.add_argument(
        "--vae-tiling",
        action="store_true",
        help="Enable tiled VAE decoding to reduce peak memory usage",
    )
    parser.add_argument(
        "--metadata",
        action="store_true",
        help="Export mflux JSON metadata sidecar next to each generated PNG",
    )
    parser.add_argument(
        "--update-model",
        action="store_true",
        help="Re-check Hugging Face for newer weights before generating",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Non-interactive mode: use defaults for resolution, steps, and count",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved settings and mflux command without downloading or generating",
    )
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace) -> ErnieRunSettings:
    prompt_path = select_prompt_file(args.prompt_file)
    prompt = read_prompt_text(prompt_path)

    print("🎨 ERNIE-Image-Turbo Q8 (Apple Silicon MLX / mflux)")
    print(f"📄 Prompt file: {prompt_path}")

    width, height = resolve_resolution(args.resolution, args.yes)
    steps = resolve_positive_int(args.steps, "Inference steps", DEFAULT_STEPS, args.yes, "Steps")
    count = resolve_positive_int(args.count, "Number of images", DEFAULT_COUNT, args.yes, "Count")
    seeds = resolve_seeds(args.seed, count)

    model_source, model_dir, repo_id = resolve_model_target(args.model, args.model_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir.expanduser().resolve()
    output_path = build_output_path(output_dir, prompt_path, width, height, timestamp)

    return ErnieRunSettings(
        prompt_path=prompt_path,
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        seeds=seeds,
        model_source=model_source,
        model_dir=model_dir,
        repo_id=repo_id,
        quantize=args.quantize,
        low_ram=args.low_ram,
        vae_tiling=args.vae_tiling,
        metadata=args.metadata,
        output_path=output_path,
        timestamp=timestamp,
    )


def describe_settings(settings: ErnieRunSettings) -> str:
    seeds_text = ", ".join(str(s) for s in settings.seeds)
    parts = [
        f"{settings.width}x{settings.height}",
        f"{settings.steps} steps",
        f"{len(settings.seeds)} image(s)",
        f"seed(s) [{seeds_text}]",
        f"model {settings.model_source}",
    ]
    if settings.quantize is not None:
        parts.append(f"quantize {settings.quantize}-bit")
    return "📐 " + ", ".join(parts)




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

    if settings.model_dir is not None and settings.repo_id is not None:
        ok = ensure_ernie_image_assets(
            model_dir=settings.model_dir,
            repo_id=settings.repo_id,
            update=args.update_model,
        )
        if not ok:
            raise SystemExit("ERNIE-Image-Turbo Q8 model download failed. See messages above.")

    settings.output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"🚀 Generating {len(settings.seeds)} image(s) -> {settings.output_path.parent} ...")

    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(result.returncode)

    return report_saved_outputs(planned_outputs, settings.output_path)


if __name__ == "__main__":
    try:
        sys.exit(run_cli())
    except KeyboardInterrupt:
        sys.exit(130)
