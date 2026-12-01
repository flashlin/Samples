from pathlib import Path

import pytest

import image_gen_common
import zimage_gen


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("", (1024, 1024)),
        ("1600x624", (1600, 624)),
        ("1000*750", (992, 752)),
    ],
)
def test_parse_resolution_defaults_and_snaps(raw, expected):
    assert zimage_gen.parse_resolution(raw) == expected


@pytest.mark.parametrize("raw", ["128x512", "abc", "1024"])
def test_parse_resolution_rejects_invalid(raw):
    with pytest.raises(ValueError):
        zimage_gen.parse_resolution(raw)


def test_prompt_choices_put_zimage_prompts_first(tmp_path, monkeypatch):
    monkeypatch.setattr(zimage_gen, "PROMPTS_DIR", tmp_path)
    for name in ["zebra.txt", "prompt_zimage_xmas.txt", "prompt_ernie_t2i.txt", "prompt_zimage_beach.txt"]:
        (tmp_path / name).write_text("prompt", encoding="utf-8")

    assert zimage_gen.list_prompt_choices() == [
        "prompt_zimage_beach.txt",
        "prompt_zimage_xmas.txt",
        "prompt_ernie_t2i.txt",
        "zebra.txt",
    ]


def test_build_mflux_command(tmp_path):
    out = tmp_path / "out.png"
    settings = zimage_gen.ZImageRunSettings(
        prompt_path=tmp_path / "prompt_zimage_x.txt",
        prompt="A snowy street",
        width=1600,
        height=624,
        steps=9,
        seeds=[42, 43],
        model="mflux-community/z-image-turbo-mflux-q8",
        low_ram=True,
        output_path=out,
    )

    assert zimage_gen.build_mflux_command(settings, mflux_bin="/fake/mflux-generate-z-image-turbo") == [
        "/fake/mflux-generate-z-image-turbo",
        "--model", "mflux-community/z-image-turbo-mflux-q8",
        "--base-model", "z-image-turbo",
        "--prompt", "A snowy street",
        "--width", "1600",
        "--height", "624",
        "--steps", "9",
        "--seed", "42", "43",
        "--output", str(out),
        "--low-ram",
    ]


def test_dry_run_prints_command_and_planned_outputs(tmp_path, capsys):
    prompt = tmp_path / "prompt_zimage_xmas.txt"
    prompt.write_text("A snowy street", encoding="utf-8")

    rc = zimage_gen.run_cli([
        "--prompt-file", str(prompt),
        "--resolution", "1600x624",
        "--count", "2",
        "--seed", "42",
        "--output-dir", str(tmp_path / "outputs"),
        "--yes",
        "--dry-run",
    ])

    out = capsys.readouterr().out
    assert rc == 0
    assert "--base-model z-image-turbo" in out
    assert "--steps 9" in out
    assert "--seed 42 43" in out
    assert "zimage_turbo_xmas_1600x624_" in out
    assert "_seed_43.png" in out


def test_run_cli_reports_saved_image(tmp_path, monkeypatch, capsys):
    prompt = tmp_path / "prompt_zimage_xmas.txt"
    prompt.write_text("A snowy street", encoding="utf-8")

    def fake_run(cmd, **kwargs):
        Path(cmd[cmd.index("--output") + 1]).write_bytes(b"png")

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(zimage_gen, "find_mflux_bin", lambda name: "/fake/mflux")
    monkeypatch.setattr(image_gen_common.subprocess, "run", fake_run)
    monkeypatch.setattr(image_gen_common, "copy_paths_to_clipboard", lambda paths: True)

    rc = zimage_gen.run_cli([
        "--prompt-file", str(prompt),
        "--output-dir", str(tmp_path / "outputs"),
        "--yes",
    ])

    assert rc == 0
    assert "🎉 Done:" in capsys.readouterr().out
