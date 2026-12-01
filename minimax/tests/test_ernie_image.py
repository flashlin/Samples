import json
from pathlib import Path

import pytest

import ernie_image_assets
import ernie_image_gen
import image_gen_common


def _populate_valid_ernie_dir(model_dir: Path) -> None:
    for subdir in ("transformer", "text_encoder", "vae"):
        d = model_dir / subdir
        d.mkdir(parents=True, exist_ok=True)
        (d / "0.safetensors").write_bytes(b"weights")
    tok_dir = model_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_ernie_model_readiness_checks_required_components(tmp_path):
    model_dir = tmp_path / "ernie-q8"
    assert not ernie_image_assets.is_ernie_model_ready(model_dir)
    assert ernie_image_assets.missing_ernie_components(model_dir) == [str(model_dir)]

    _populate_valid_ernie_dir(model_dir)
    assert ernie_image_assets.is_ernie_model_ready(model_dir)
    assert ernie_image_assets.missing_ernie_components(model_dir) == []

    # Remove vae shard -> becomes incomplete
    (model_dir / "vae" / "0.safetensors").unlink()
    assert not ernie_image_assets.is_ernie_model_ready(model_dir)
    assert "vae/*.safetensors" in ernie_image_assets.missing_ernie_components(model_dir)


def test_ernie_model_readiness_validates_sharded_index_json(tmp_path):
    model_dir = tmp_path / "ernie-sharded"
    _populate_valid_ernie_dir(model_dir)
    index_payload = {
        "weight_map": {
            "layer.0": "model-00001-of-00002.safetensors",
            "layer.1": "model-00002-of-00002.safetensors",
        }
    }
    (model_dir / "transformer" / "model.safetensors.index.json").write_text(
        json.dumps(index_payload), encoding="utf-8"
    )
    (model_dir / "transformer" / "model-00001-of-00002.safetensors").write_bytes(b"s1")

    assert not ernie_image_assets.is_ernie_model_ready(model_dir)
    assert "transformer/model-00002-of-00002.safetensors" in ernie_image_assets.missing_ernie_components(model_dir)

    (model_dir / "transformer" / "model-00002-of-00002.safetensors").write_bytes(b"s2")
    assert ernie_image_assets.is_ernie_model_ready(model_dir)


def test_prompt_choices_prioritize_ernie_default_and_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(ernie_image_gen, "PROMPTS_DIR", tmp_path)
    for name in [
        "zebra.txt",
        "prompt_pih3_t2v.txt",
        "prompt_ernie_portrait.txt",
        "prompt_ernie_t2i.txt",
        "prompt_ernie_cyberpunk.txt",
    ]:
        (tmp_path / name).write_text("prompt", encoding="utf-8")

    assert ernie_image_gen.list_prompt_choices() == [
        "prompt_ernie_t2i.txt",
        "prompt_ernie_cyberpunk.txt",
        "prompt_ernie_portrait.txt",
        "prompt_pih3_t2v.txt",
        "zebra.txt",
    ]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1024x1024", (1024, 1024)),
        ("1280*720", (1280, 720)),
        ("1000×750", (992, 752)),
        ("1004x750", (1008, 752)),
        ("", (1024, 1024)),
    ],
)
def test_parse_resolution_snaps_to_multiple_of_16(raw, expected):
    assert ernie_image_gen.parse_resolution(raw) == expected


def test_parse_resolution_rejects_too_small():
    with pytest.raises(ValueError):
        ernie_image_gen.parse_resolution("128x512")


def test_resolve_model_target_default_local_and_custom_hf(tmp_path, monkeypatch):
    monkeypatch.setattr(ernie_image_gen, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(ernie_image_gen, "DEFAULT_ERNIE_MODEL_DIR", tmp_path / "models" / "ernie-image-turbo-q8")

    # Default
    src, local_dir, repo_id = ernie_image_gen.resolve_model_target(None, None)
    assert local_dir == (tmp_path / "models" / "ernie-image-turbo-q8").resolve()
    assert src == str(local_dir)
    assert repo_id == ernie_image_assets.DEFAULT_ERNIE_REPO_ID

    # Existing local directory
    custom_dir = tmp_path / "my-local-model"
    custom_dir.mkdir()
    src, local_dir, repo_id = ernie_image_gen.resolve_model_target(str(custom_dir), None)
    assert src == str(custom_dir.resolve())
    assert local_dir is None
    assert repo_id is None

    # Custom HF repo override
    src, local_dir, repo_id = ernie_image_gen.resolve_model_target("someone/ernie-uncensored-q8", None)
    assert local_dir == (tmp_path / "models" / "ernie-uncensored-q8").resolve()
    assert src == str(local_dir)
    assert repo_id == "someone/ernie-uncensored-q8"


def test_build_mflux_command_and_expected_outputs(tmp_path):
    prompt_file = tmp_path / "prompt_ernie_test.txt"
    prompt_file.write_text("A neon Taipei night street", encoding="utf-8")
    out_dir = tmp_path / "outputs"
    base_out = ernie_image_gen.build_output_path(out_dir, prompt_file, 1024, 768, "20261129_220000")

    settings = ernie_image_gen.ErnieRunSettings(
        prompt_path=prompt_file,
        prompt="A neon Taipei night street",
        width=1024,
        height=768,
        steps=8,
        seeds=[42, 43],
        model_source=str(tmp_path / "models" / "ernie-image-turbo-q8"),
        model_dir=tmp_path / "models" / "ernie-image-turbo-q8",
        repo_id=ernie_image_assets.DEFAULT_ERNIE_REPO_ID,
        quantize=None,
        low_ram=True,
        vae_tiling=False,
        metadata=True,
        output_path=base_out,
        timestamp="20261129_220000",
    )

    cmd = ernie_image_gen.build_mflux_command(settings, mflux_bin="/fake/mflux-generate-ernie-image-turbo")
    assert cmd == [
        "/fake/mflux-generate-ernie-image-turbo",
        "--model",
        str(tmp_path / "models" / "ernie-image-turbo-q8"),
        "--base-model",
        "ernie-image-turbo",
        "--prompt",
        "A neon Taipei night street",
        "--width",
        "1024",
        "--height",
        "768",
        "--steps",
        "8",
        "--seed",
        "42",
        "43",
        "--output",
        str(base_out),
        "--low-ram",
        "--metadata",
    ]

    outputs = ernie_image_gen.expected_output_paths(base_out, settings.seeds)
    assert [p.name for p in outputs] == [
        "ernie_turbo_prompt_ernie_test_1024x768_20261129_220000_seed_42.png",
        "ernie_turbo_prompt_ernie_test_1024x768_20261129_220000_seed_43.png",
    ]


def test_dry_run_cli_succeeds_without_downloading(tmp_path, capsys):
    prompt_file = tmp_path / "my_prompt.txt"
    prompt_file.write_text("A red lantern in fog", encoding="utf-8")
    rc = ernie_image_gen.run_cli([
        "--prompt-file",
        str(prompt_file),
        "--resolution",
        "1024x1024",
        "--steps",
        "8",
        "--count",
        "2",
        "--seed",
        "100",
        "--output-dir",
        str(tmp_path / "outputs"),
        "--yes",
        "--dry-run",
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "--base-model ernie-image-turbo" in captured
    assert "--seed 100 101" in captured
    assert "_seed_100.png" in captured
    assert "_seed_101.png" in captured


def test_copy_paths_to_clipboard_invokes_pbcopy_with_resolved_paths(tmp_path, monkeypatch):
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    img1.write_bytes(b"png1")
    img2.write_bytes(b"png2")

    recorded = {}

    def fake_run(cmd, input=None, text=None, check=None):
        recorded["cmd"] = cmd
        recorded["input"] = input

        class _Res:
            returncode = 0

        return _Res()

    monkeypatch.setattr(image_gen_common.shutil, "which", lambda name: "/usr/bin/pbcopy" if name == "pbcopy" else None)
    monkeypatch.setattr(image_gen_common.subprocess, "run", fake_run)

    assert image_gen_common.copy_paths_to_clipboard([img1]) is True
    assert recorded["cmd"] == ["/usr/bin/pbcopy"]
    assert recorded["input"] == str(img1.resolve())

    assert image_gen_common.copy_paths_to_clipboard([img1, img2]) is True
    assert recorded["input"] == f"{img1.resolve()}\n{img2.resolve()}"


def test_run_cli_copies_generated_image_path_to_clipboard(tmp_path, monkeypatch, capsys):
    prompt_file = tmp_path / "p.txt"
    prompt_file.write_text("A calm lake", encoding="utf-8")
    out_dir = tmp_path / "outputs"
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()

    copied = {}

    def fake_run(cmd, **kwargs):
        out_idx = cmd.index("--output") + 1
        out_path = Path(cmd[out_idx])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-png")

        class _Res:
            returncode = 0

        return _Res()

    def fake_copy(paths):
        copied["paths"] = [p.resolve() for p in paths]
        return True

    monkeypatch.setattr(ernie_image_gen, "find_mflux_ernie_bin", lambda: "/fake/mflux")
    monkeypatch.setattr(image_gen_common.subprocess, "run", fake_run)
    monkeypatch.setattr(image_gen_common, "copy_paths_to_clipboard", fake_copy)

    rc = ernie_image_gen.run_cli([
        "--prompt-file",
        str(prompt_file),
        "--model",
        str(model_dir),
        "--output-dir",
        str(out_dir),
        "--yes",
    ])
    assert rc == 0
    assert len(copied["paths"]) == 1
    assert copied["paths"][0].parent == out_dir.resolve()
    assert copied["paths"][0].is_file()
    assert "Copied image path to clipboard" in capsys.readouterr().out
