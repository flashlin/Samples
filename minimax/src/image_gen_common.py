from __future__ import annotations

import random
import re
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT_DIR / "prompts"
OUTPUTS_DIR = ROOT_DIR / "outputs"

SPATIAL_MULTIPLE = 16
MIN_DIMENSION = 256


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


def order_prompt_choices(names: Iterable[str], default_name: Optional[str], prefix: str) -> List[str]:
    candidates = sorted(names)
    default_first = [default_name] if default_name in candidates else []
    others = [name for name in candidates if name != default_name]
    own = [name for name in others if name.startswith(prefix)]
    rest = [name for name in others if not name.startswith(prefix)]
    return default_first + own + rest


def read_prompt_text(prompt_path: Path) -> str:
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"Prompt file is empty: {prompt_path}")
    return text


def snap_to_multiple(value: int, multiple: int = SPATIAL_MULTIPLE) -> int:
    snapped = int(round(value / multiple)) * multiple
    return max(MIN_DIMENSION, snapped)


def ask(question: str, default: str, non_interactive: bool) -> str:
    if non_interactive:
        return default
    try:
        answer = input(f"👉 {question} [{default}]: ").strip()
    except EOFError:
        answer = ""
    return answer or default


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


def expected_output_paths(base_output: Path, seeds: Sequence[int]) -> List[Path]:
    if len(seeds) <= 1:
        return [base_output]
    return [
        base_output.with_stem(f"{base_output.stem}_seed_{seed}")
        for seed in seeds
    ]


def find_mflux_bin(name: str) -> str:
    for path in (ROOT_DIR / ".venv" / "bin" / name, ROOT_DIR / "bin" / name):
        if path.is_file():
            return str(path)
    found = shutil.which(name)
    if found:
        return found
    raise SystemExit(f"{name} not found. Run ./setup.sh to install mflux.")


def copy_paths_to_clipboard(paths: Sequence[Path]) -> bool:
    if not paths:
        return False
    pbcopy_bin = shutil.which("pbcopy")
    if pbcopy_bin is None:
        return False
    text = "\n".join(str(p.resolve()) for p in paths)
    result = subprocess.run([pbcopy_bin], input=text, text=True, check=False)
    return result.returncode == 0


def report_saved_outputs(planned_outputs: Sequence[Path], base_output: Path) -> int:
    saved = [p for p in planned_outputs if p.is_file()]
    if not saved:
        print(f"⚠️  Generation finished, expected output not found at {base_output}")
        return 1

    for path in saved:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"🎉 Done: {path} ({size_mb:.2f} MB)")

    if copy_paths_to_clipboard(saved):
        if len(saved) == 1:
            print(f"📋 Copied image path to clipboard: {saved[0].resolve()}")
        else:
            print(f"📋 Copied {len(saved)} image paths to clipboard")
    else:
        print("⚠️  Could not copy paths to clipboard (pbcopy not found or clipboard unavailable)")
    return 0


def normalize_resolution_text(raw: str) -> str:
    return raw.strip().lower().replace("*", "x").replace("×", "x")


def parse_dimensions(raw: str) -> Tuple[int, int]:
    parts = normalize_resolution_text(raw).split("x")
    if len(parts) != 2 or not all(part.strip().isdigit() for part in parts):
        raise ValueError(f"Invalid resolution '{raw}', expected WxH such as 1024x1024")
    width, height = int(parts[0]), int(parts[1])
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise ValueError(f"Width and height must be at least {MIN_DIMENSION}")
    return snap_to_multiple(width), snap_to_multiple(height)


def print_dry_run(cmd: Sequence[str], planned_outputs: Sequence[Path]) -> int:
    print("🧪 Dry-run command:")
    print("   " + subprocess.list2cmdline(list(cmd)))
    for path in planned_outputs:
        print(f"🖼️  Planned output: {path}")
    return 0


def execute_mflux(cmd: Sequence[str], planned_outputs: Sequence[Path], base_output: Path, banner: str) -> int:
    base_output.parent.mkdir(parents=True, exist_ok=True)
    print(f"🚀 {banner} -> {base_output.parent} ...")
    result = subprocess.run(list(cmd))
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    return report_saved_outputs(planned_outputs, base_output)
