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
import random
import re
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

ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT_DIR / "prompts"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PROMPT_TEMPLATE_FILE = Path(__file__).resolve().parent / "prompt_templates" / "ernie" / "t2i.txt"

PROMPT_PREFIX = "prompt_ernie_"
DEFAULT_PROMPT_NAME = f"{PROMPT_PREFIX}t2i.txt"

DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_STEPS = 8
DEFAULT_COUNT = 1
SPATIAL_MULTIPLE = 16
MIN_DIMENSION = 256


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


def fzf_pick(options: List[str], prompt: str) -> str:
    if shutil.which("fzf") is None:
        raise SystemExit("fzf not found. Install it with: brew install fzf")
    result = subprocess.run(
        ["fzf", f"--prompt={prompt} ", "--height=40%", "--reverse", "--no-multi"],
        input="\n".join(options),
        stdout=subprocess.PIPE,
        text=True,
    )
    choice = result.stdout.strip()
    if result.returncode != 0 or not choice:
        raise SystemExit("Cancelled.")
    return choice


def resolve_existing_file(raw_path: str) -> Path:
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")
    return path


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
    candidates = sorted(p.name for p in PROMPTS_DIR.glob("*.txt"))
    default_first = [DEFAULT_PROMPT_NAME] if DEFAULT_PROMPT_NAME in candidates else []
    others = [name for name in candidates if name != DEFAULT_PROMPT_NAME]
    own = [name for name in others if name.startswith(PROMPT_PREFIX)]
    rest = [name for name in others if not name.startswith(PROMPT_PREFIX)]
    return default_first + own + rest


def select_prompt_file(cli_prompt_file: Optional[str]) -> Path:
    if cli_prompt_file:
        return resolve_existing_file(cli_prompt_file)
    ensure_default_prompt()
    choices = list_prompt_choices()
    if not choices:
        raise SystemExit(f"No .txt prompt files found in {PROMPTS_DIR}")
    return PROMPTS_DIR / fzf_pick(choices, "Prompt file>")


def read_prompt_text(prompt_path: Path) -> str:
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"Prompt file is empty: {prompt_path}")
    return text


def snap_to_multiple(value: int, multiple: int = SPATIAL_MULTIPLE) -> int:
    snapped = int(round(value / multiple)) * multiple
    return max(MIN_DIMENSION, snapped)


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


def ask(question: str, default: str, non_interactive: bool) -> str:
    if non_interactive:
        return default
    try:
        answer = input(f"👉 {question} [{default}]: ").strip()
    except EOFError:
        answer = ""
    return answer or default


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


def resolve_positive_int(
    cli_value: Optional[int],
    question: str,
    default: int,
    non_interactive: bool,
    label: str,
) -> int:
    if cli_value is not None:
        value = cli_value
    else:
        raw = ask(question, str(default), non_interactive)
        try:
            value = int(raw)
        except ValueError as exc:
            raise SystemExit(f"{label} must be an integer, got: {raw!r}") from exc
    if value < 1:
        raise SystemExit(f"{label} must be >= 1, got: {value}")
    return value


def resolve_seeds(cli_seed: Optional[int], count: int) -> List[int]:
    if cli_seed is not None:
        return [cli_seed + idx for idx in range(count)]
    return [random.randint(1, 2**31 - 1) for _ in range(count)]


def sanitize_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or "prompt"


def build_output_path(
    output_dir: Path,
    prompt_path: Path,
    width: int,
    height: int,
    timestamp: str,
) -> Path:
    stem = sanitize_stem(prompt_path.stem)
    return output_dir / f"ernie_turbo_{stem}_{width}x{height}_{timestamp}.png"


def expected_output_paths(base_output: Path, seeds: Sequence[int]) -> List[Path]:
    if len(seeds) <= 1:
        return [base_output]
    return [
        base_output.with_stem(f"{base_output.stem}_seed_{seed}")
        for seed in seeds
    ]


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
    candidates = [
        ROOT_DIR / ".venv" / "bin" / "mflux-generate-ernie-image-turbo",
        ROOT_DIR / "bin" / "mflux-generate-ernie-image-turbo",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    found = shutil.which("mflux-generate-ernie-image-turbo")
    if found:
        return found
    raise SystemExit(
        "mflux-generate-ernie-image-turbo not found. Run ./setup.sh to install mflux."
    )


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


def copy_paths_to_clipboard(paths: Sequence[Path]) -> bool:
    """Copy absolute path(s) of generated image file(s) to the macOS clipboard via pbcopy."""
    if not paths:
        return False
    pbcopy_bin = shutil.which("pbcopy")
    if pbcopy_bin is None:
        return False
    text = "\n".join(str(p.resolve()) for p in paths)
    result = subprocess.run([pbcopy_bin], input=text, text=True, check=False)
    return result.returncode == 0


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

    saved = [p for p in planned_outputs if p.is_file()]
    if not saved:
        print(f"⚠️  Generation finished, expected output not found at {settings.output_path}")
        return 1

    for path in saved:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"🎉 Done: {path} ({size_mb:.2f} MB)")

    if copy_paths_to_clipboard(saved):
        if len(saved) == 1:
            print(f"📋 已將圖檔完整路徑複製到剪貼簿: {saved[0].resolve()}")
        else:
            print(f"📋 已將 {len(saved)} 個圖檔完整路徑複製到剪貼簿")
    else:
        print("⚠️  無法複製路徑到剪貼簿（未找到 pbcopy 或剪貼簿不可用）")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_cli())
    except KeyboardInterrupt:
        sys.exit(130)
