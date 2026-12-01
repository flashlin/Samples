from pathlib import Path

import pytest
from PIL import Image

import image_gen_common
import qwen_edit_gen


def _write_image(path: Path, size) -> Path:
    Image.new("RGB", size, "red").save(path)
    return path


@pytest.mark.parametrize(
    "source, expected",
    [
        ((870, 352), (1616, 656)),
        ((1024, 1024), (1024, 1024)),
        ((1920, 1080), (1360, 768)),
    ],
)
def test_auto_resolution_keeps_aspect_near_one_megapixel(source, expected):
    assert qwen_edit_gen.auto_resolution(source) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("", (1616, 656)),
        ("auto", (1616, 656)),
        ("1570*640", (1568, 640)),
    ],
)
def test_parse_resolution_supports_auto_and_explicit(raw, expected):
    assert qwen_edit_gen.parse_resolution(raw, (870, 352)) == expected


def test_parse_resolution_rejects_too_small():
    with pytest.raises(ValueError):
        qwen_edit_gen.parse_resolution("128x512", (870, 352))


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("'/Users/me/My Pics/a.png' ", "/Users/me/My Pics/a.png"),
        ("/Users/me/My\\ Pics/a.png", "/Users/me/My Pics/a.png"),
        ("/tmp/a.png", "/tmp/a.png"),
        ("   ", ""),
    ],
)
def test_clean_dropped_path_handles_terminal_drag_and_drop(raw, expected):
    assert qwen_edit_gen.clean_dropped_path(raw) == expected


def test_select_image_paths_requires_image_when_non_interactive():
    with pytest.raises(SystemExit):
        qwen_edit_gen.select_image_paths(None, non_interactive=True)


def test_prompt_choices_put_edit_prompts_first(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen_edit_gen, "PROMPTS_DIR", tmp_path)
    for name in ["zebra.txt", "prompt_edit_xmas.txt", "prompt_ernie_t2i.txt", "prompt_edit_beach.txt"]:
        (tmp_path / name).write_text("prompt", encoding="utf-8")

    assert qwen_edit_gen.list_prompt_choices() == [
        "prompt_edit_beach.txt",
        "prompt_edit_xmas.txt",
        "prompt_ernie_t2i.txt",
        "zebra.txt",
    ]


def test_build_mflux_command(tmp_path):
    image = _write_image(tmp_path / "banner.png", (870, 352))
    out = tmp_path / "out.png"
    settings = qwen_edit_gen.EditRunSettings(
        image_paths=[image],
        prompt_path=tmp_path / "prompt_edit_x.txt",
        prompt="Make it snow",
        negative_prompt="blurry text",
        width=1616,
        height=656,
        steps=20,
        guidance=4.0,
        seeds=[7],
        model="mflux-community/qwen-image-edit-2511-mflux-q8",
        quantize=8,
        low_ram=True,
        output_path=out,
    )

    assert qwen_edit_gen.build_mflux_command(settings, mflux_bin="/fake/mflux-generate-qwen-edit") == [
        "/fake/mflux-generate-qwen-edit",
        "--model", "mflux-community/qwen-image-edit-2511-mflux-q8",
        "--base-model", "qwen-image-edit-2511",
        "--image-paths", str(image),
        "--prompt", "Make it snow",
        "--width", "1616",
        "--height", "656",
        "--steps", "20",
        "--seed", "7",
        "--output", str(out),
        "--negative-prompt", "blurry text",
        "--guidance", "4.0",
        "--quantize", "8",
        "--low-ram",
    ]


def test_dry_run_uses_auto_resolution_and_prequantized_model(tmp_path, capsys):
    image = _write_image(tmp_path / "banner.png", (870, 352))
    prompt = tmp_path / "prompt_edit_xmas.txt"
    prompt.write_text("Make it snow", encoding="utf-8")

    rc = qwen_edit_gen.run_cli([
        "--image", str(image),
        "--prompt-file", str(prompt),
        "--seed", "5",
        "--count", "2",
        "--output-dir", str(tmp_path / "outputs"),
        "--yes",
        "--dry-run",
    ])

    out = capsys.readouterr().out
    assert rc == 0
    assert "--width 1616 --height 656" in out
    assert "--seed 5 6" in out
    assert "--quantize" not in out
    assert "--model mflux-community/qwen-image-edit-2511-mflux-q8 --base-model qwen-image-edit-2511" in out
    assert "qwen_edit_xmas_banner_1616x656_" in out
    assert "_seed_6.png" in out


def test_run_cli_reports_saved_image(tmp_path, monkeypatch, capsys):
    image = _write_image(tmp_path / "banner.png", (870, 352))
    prompt = tmp_path / "prompt_edit_xmas.txt"
    prompt.write_text("Make it snow", encoding="utf-8")

    def fake_run(cmd, **kwargs):
        out_path = Path(cmd[cmd.index("--output") + 1])
        out_path.write_bytes(b"png")

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(qwen_edit_gen, "find_mflux_bin", lambda name: "/fake/mflux")
    monkeypatch.setattr(image_gen_common.subprocess, "run", fake_run)
    monkeypatch.setattr(image_gen_common, "copy_paths_to_clipboard", lambda paths: True)

    rc = qwen_edit_gen.run_cli([
        "--image", str(image),
        "--prompt-file", str(prompt),
        "--output-dir", str(tmp_path / "outputs"),
        "--yes",
    ])

    assert rc == 0
    assert "🎉 Done:" in capsys.readouterr().out
