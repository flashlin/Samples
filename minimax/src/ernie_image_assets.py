#!/usr/bin/env python3
"""
Download and verify ERNIE-Image-Turbo Q8 (Apple Silicon MLX / mflux) weights
into `models/ernie-image-turbo-q8/`.

Default repository:
  - `mflux-community/ernie-image-turbo-mflux-q8` (~12.4 GB, pre-quantized 8-bit MLX)
    Can be overridden via `--repo-id` or the `ERNIE_IMAGE_REPO_ID` environment variable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

DEFAULT_ERNIE_REPO_ID = os.environ.get(
    "ERNIE_IMAGE_REPO_ID",
    "mflux-community/ernie-image-turbo-mflux-q8",
)
DEFAULT_ERNIE_MODEL_DIR = MODELS_DIR / "ernie-image-turbo-q8"

REQUIRED_WEIGHT_SUBDIRS = ("transformer", "text_encoder", "vae")
REQUIRED_TOKENIZER_SUBDIR = "tokenizer"
DOWNLOAD_ALLOW_PATTERNS = (
    "vae/*.safetensors",
    "vae/*.json",
    "transformer/*.safetensors",
    "transformer/*.json",
    "text_encoder/*.safetensors",
    "text_encoder/*.json",
    "tokenizer/**",
    "*.json",
    "README.md",
)


def _referenced_shards_missing(subdir_path: Path) -> List[str]:
    """If a HuggingFace safetensors index JSON exists, verify every referenced shard."""
    missing: List[str] = []
    for index_file in sorted(subdir_path.glob("*.safetensors.index.json")):
        try:
            payload = json.loads(index_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            missing.append(f"{subdir_path.name}/{index_file.name} (invalid JSON)")
            continue
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict):
            continue
        for shard_name in sorted(set(weight_map.values())):
            shard_path = subdir_path / shard_name
            if not shard_path.is_file() or shard_path.stat().st_size == 0:
                missing.append(f"{subdir_path.name}/{shard_name}")
    return missing


def missing_ernie_components(model_dir: Path) -> List[str]:
    """Return a list of missing or incomplete ERNIE-Image-Turbo mflux components."""
    if not model_dir.is_dir():
        return [str(model_dir)]

    missing: List[str] = []
    for subdir in REQUIRED_WEIGHT_SUBDIRS:
        subdir_path = model_dir / subdir
        if not subdir_path.is_dir():
            missing.append(f"{subdir}/")
            continue
        shards = [
            p for p in subdir_path.glob("*.safetensors")
            if p.is_file() and p.stat().st_size > 0
        ]
        if not shards:
            missing.append(f"{subdir}/*.safetensors")
            continue
        missing.extend(_referenced_shards_missing(subdir_path))

    tokenizer_dir = model_dir / REQUIRED_TOKENIZER_SUBDIR
    if not tokenizer_dir.is_dir():
        missing.append(f"{REQUIRED_TOKENIZER_SUBDIR}/")
    else:
        tokenizer_files = [
            p for p in tokenizer_dir.rglob("*")
            if p.is_file() and p.stat().st_size > 0
        ]
        if not tokenizer_files:
            missing.append(f"{REQUIRED_TOKENIZER_SUBDIR}/*")

    return missing


def is_ernie_model_ready(model_dir: Path) -> bool:
    """Return True iff all required ERNIE-Image-Turbo MLX weight subdirs and tokenizer exist."""
    return len(missing_ernie_components(model_dir)) == 0


def directory_size_gb(path: Path) -> float:
    if not path.is_dir():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total_bytes / (1024 ** 3)


def ensure_ernie_image_assets(
    model_dir: Path = DEFAULT_ERNIE_MODEL_DIR,
    repo_id: str = DEFAULT_ERNIE_REPO_ID,
    *,
    check_only: bool = False,
    update: bool = False,
    token: Optional[str] = None,
    max_workers: int = 4,
) -> bool:
    """Verify or download ERNIE-Image-Turbo Q8 MLX weights into `model_dir`."""
    model_dir = Path(model_dir).expanduser().resolve()
    ready = is_ernie_model_ready(model_dir)

    if check_only:
        if ready:
            size_gb = directory_size_gb(model_dir)
            print(f"✅ [ernie-image-turbo-q8] 本地 MLX Q8 權重已就緒：{model_dir} ({size_gb:.2f} GB)")
            return True
        missing = ", ".join(missing_ernie_components(model_dir))
        print(f"⬜ [ernie-image-turbo-q8] 權重尚未齊全 ({repo_id})，缺少：{missing}")
        return False

    if ready and not update:
        size_gb = directory_size_gb(model_dir)
        print(f"✅ [ernie-image-turbo-q8] 已存在本地 MLX Q8 權重：{model_dir} ({size_gb:.2f} GB)")
        return True

    from huggingface_hub import snapshot_download

    tok = token if token is not None else (os.environ.get("HF_TOKEN") or None)
    model_dir.mkdir(parents=True, exist_ok=True)
    action_label = "檢查並更新最新" if ready and update else "下載"
    print(f"📥 [ernie-image-turbo-q8] 正在{action_label} ERNIE-Image-Turbo Q8 (Mac MLX)...")
    print(f"   來源: {repo_id}")
    print(f"   目標: {model_dir}")

    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(model_dir),
            allow_patterns=list(DOWNLOAD_ALLOW_PATTERNS),
            token=tok,
            max_workers=max_workers,
        )
    except Exception as exc:
        print(f"❌ [ernie-image-turbo-q8] 下載失敗 ({repo_id}): {exc}", file=sys.stderr)
        return False

    missing = missing_ernie_components(model_dir)
    if missing:
        print(
            f"❌ [ernie-image-turbo-q8] 下載完成但缺少必要檔案：{', '.join(missing)}",
            file=sys.stderr,
        )
        return False

    size_gb = directory_size_gb(model_dir)
    print(f"✅ [ernie-image-turbo-q8] MLX Q8 權重就緒：{model_dir} ({size_gb:.2f} GB)")
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check or download ERNIE-Image-Turbo Q8 MLX weights for Apple Silicon (mflux)."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_ERNIE_MODEL_DIR,
        help=f"Local model directory (default: {DEFAULT_ERNIE_MODEL_DIR})",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_ERNIE_REPO_ID,
        help=f"Hugging Face repo ID (default: {DEFAULT_ERNIE_REPO_ID})",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check whether local weights are complete without downloading",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Re-check Hugging Face for newer files even if local weights already exist",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Max concurrent download workers for Hugging Face snapshot_download",
    )
    args = parser.parse_args(argv)

    ok = ensure_ernie_image_assets(
        model_dir=args.model_dir,
        repo_id=args.repo_id,
        check_only=args.check_only,
        update=args.update or (os.environ.get("UPDATE_ERNIE_MODEL", "0") == "1"),
        max_workers=args.max_workers,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
