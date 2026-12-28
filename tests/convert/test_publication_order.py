"""A conversion publishes nothing unless every required output can be written, and owns its staging."""

from __future__ import annotations

import os

import pytest
import torch

from tools.convert.__main__ import refuse_output_collisions
from tools.convert.model import Model, Parameter
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source


def _model():
    values = torch.arange(128, dtype=torch.float32).to(torch.bfloat16).reshape(1, 128)
    model = Model({"text": {"config": {}}})
    model.add(Parameter("weight", tuple(values.shape), array_source(values, "weight")))
    return model, Recipe(model)


def test_the_volume_hook_runs_before_the_model_is_published(tmp_path):
    out = tmp_path / "model.infernix"
    seen = []

    def volume():
        seen.append(sorted(p.name for p in tmp_path.iterdir()))
        (tmp_path / "model.infernix.ngram").write_bytes(b"volume")

    model, recipe = _model()
    convert(model, recipe, out, device="cpu", before_publish=volume)

    assert len(seen) == 1 and not any(name == "model.infernix" for name in seen[0])
    assert out.is_file() and (tmp_path / "model.infernix.conversion.json").is_file()


def test_a_conversion_that_cannot_fit_is_refused_before_any_work(tmp_path, monkeypatch):
    from collections import namedtuple

    import pytest

    from tools.convert import pipeline

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda _: usage(10 << 30, 0, 1 << 30))
    called = []
    model, recipe = _model()
    volume = tmp_path / "model.infernix.ngram"
    with pytest.raises(OSError, match="still writes"):
        convert(model, recipe, tmp_path / "model.infernix", device="cpu", before_publish=lambda: called.append(1),
                also_writes={volume: 900 << 20})
    assert not called and list(tmp_path.iterdir()) == []
    # With the room, or on a share that reports no size, it runs.
    for number, room in enumerate((usage(10 << 30, 0, 2 << 30), usage(0, 0, 0))):
        monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda _, room=room: room)
        model, recipe = _model()
        convert(model, recipe, tmp_path / f"fits{number}.infernix", device="cpu", also_writes={volume: 900 << 20})


def test_the_report_times_the_volume_too(tmp_path):
    # RX-1326: the volume is written inside the conversion; its time is reported apart and counted in the whole.
    import json
    import time

    def volume():
        time.sleep(0.3)
        (tmp_path / "model.infernix.ngram").write_bytes(b"volume")

    model, recipe = _model()
    report = convert(model, recipe, tmp_path / "model.infernix", device="cpu", before_publish=volume)
    stored = json.loads((tmp_path / "model.infernix.conversion.json").read_text(encoding="utf-8"))
    assert stored["before_publish_seconds"] >= 0.3 and stored["seconds"] >= stored["before_publish_seconds"]
    assert report["seconds"] == stored["seconds"]


def test_a_failed_volume_leaves_no_model_report_or_staging(tmp_path):
    def volume():
        raise OSError("disk full")

    model, recipe = _model()
    with pytest.raises(OSError, match="disk full"):
        convert(model, recipe, tmp_path / "model.infernix", device="cpu", before_publish=volume)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "model, volume",
    [
        ("model.infernix", "model.infernix"),
        ("model.infernix", "model.infernix.conversion.json"),
        ("volume.ngram.tmp", "volume.ngram"),
    ],
)
def test_colliding_output_paths_are_refused_before_conversion(tmp_path, model, volume):
    with pytest.raises(ValueError, match="same file"):
        refuse_output_collisions(tmp_path / model, tmp_path / volume)
    refuse_output_collisions(tmp_path / "model.infernix", tmp_path / "volume.ngram")


def _convert_with_volume(tmp_path):
    volume = tmp_path / "model.infernix.ngram"
    model, recipe = _model()
    return convert(
        model,
        recipe,
        tmp_path / "model.infernix",
        device="cpu",
        before_publish=lambda: volume.write_bytes(b"volume"),
        rollback_publish=lambda: volume.unlink(missing_ok=True),
    ), volume


def _fail_link_to(monkeypatch, suffix):
    real = os.link

    def link(source, target, *args, **kwargs):
        if str(target).endswith(suffix):
            raise OSError("link refused")
        return real(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "link", link)


def test_a_published_model_keeps_its_volume_when_the_report_cannot_be_published(tmp_path, monkeypatch):
    _fail_link_to(monkeypatch, ".conversion.json")
    with pytest.raises(OSError, match="was written, but its report could not be published"):
        _convert_with_volume(tmp_path)

    assert (tmp_path / "model.infernix").is_file() and (tmp_path / "model.infernix.ngram").is_file()
    assert len(list(tmp_path.glob("model.infernix.conversion.json.*.tmp"))) == 1  # the kept report


def test_an_unpublished_model_gives_up_its_volume(tmp_path, monkeypatch):
    _fail_link_to(monkeypatch, "model.infernix")
    with pytest.raises(OSError, match="link refused"):
        _convert_with_volume(tmp_path)

    assert list(tmp_path.iterdir()) == []


def _locked_report_stage(monkeypatch):
    """A report's staging file cannot be removed (it is held open elsewhere)."""
    from pathlib import Path

    real = Path.unlink

    def unlink(self, *args, **kwargs):
        if ".conversion.json." in self.name and self.name.endswith(".tmp"):
            raise PermissionError("the staging file is locked")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)


def test_a_report_staging_file_that_cannot_be_removed_does_not_fail_a_published_conversion(tmp_path, monkeypatch, capsys):
    _locked_report_stage(monkeypatch)
    report, volume = _convert_with_volume(tmp_path)

    assert (tmp_path / "model.infernix").is_file() and (tmp_path / "model.infernix.conversion.json").is_file()
    assert volume.read_bytes() == b"volume" and report["objects"] == 1
    assert "was not removed" in capsys.readouterr().err


def test_a_locked_report_stage_does_not_hide_the_failure_or_keep_the_volume(tmp_path, monkeypatch):
    _locked_report_stage(monkeypatch)
    _fail_link_to(monkeypatch, "model.infernix")
    with pytest.raises(OSError, match="link refused"):
        _convert_with_volume(tmp_path)

    assert not (tmp_path / "model.infernix").exists() and not (tmp_path / "model.infernix.ngram").exists()


def test_a_successful_conversion_keeps_its_volume(tmp_path):
    report, volume = _convert_with_volume(tmp_path)

    assert volume.read_bytes() == b"volume" and (tmp_path / "model.infernix").is_file()
    assert report["objects"] == 1


class _Base:
    """Stands for the checkpoint source: only what the CLI reads of it."""

    config = {}
    path = "checkpoint"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _run_qwen4_cli(tmp_path, monkeypatch):
    """The CLI's Qwen4 route with an n-gram volume, its model, table and volume writer reduced to stand-ins."""
    from tools.convert import __main__ as cli

    def build_model(base, **kwargs):
        model, _ = _model()
        model.components["text"]["config"]["ngram_table"] = {"blocks": 1, "file_bytes": 6}
        return model

    def write_volume(table, path, volume_id, progress=None):
        path.write_bytes(b"volume")

    monkeypatch.setattr(cli, "SafetensorsSource", lambda path: _Base())
    monkeypatch.setattr(cli.qwen4, "is_qwen4", lambda config: True)
    monkeypatch.setattr(cli.qwen4, "build_model", build_model)
    monkeypatch.setattr(cli.qwen4, "ngram_table", lambda base, config: None)
    monkeypatch.setattr(cli.qwen4, "write_ngram_volume", write_volume)
    monkeypatch.setattr(cli, "_function", lambda value: (lambda model, recipe, sources: None))
    cli.main(["--model", str(tmp_path), "--recipe", "unused", "--device", "cpu", "--out", str(tmp_path / "model.infernix")])


def test_cli_keeps_the_volume_of_a_published_model_whose_report_cannot_be_published(tmp_path, monkeypatch):
    _fail_link_to(monkeypatch, ".conversion.json")
    with pytest.raises(OSError, match="was written, but its report could not be published"):
        _run_qwen4_cli(tmp_path, monkeypatch)

    assert (tmp_path / "model.infernix").is_file() and (tmp_path / "model.infernix.ngram").read_bytes() == b"volume"


def test_cli_removes_a_written_volume_when_its_hook_fails_afterwards(tmp_path, monkeypatch):
    from tools.convert import __main__ as cli

    def noisy(*args, **kwargs):
        if args and str(args[0]).startswith("wrote ") and "ngram" in str(args[0]):
            raise BrokenPipeError("progress output closed")

    monkeypatch.setattr(cli, "print", noisy, raising=False)
    with pytest.raises(BrokenPipeError):
        _run_qwen4_cli(tmp_path, monkeypatch)

    assert list(tmp_path.iterdir()) == []


def test_cli_removes_the_volume_of_a_model_that_was_not_published(tmp_path, monkeypatch):
    _fail_link_to(monkeypatch, "model.infernix")
    with pytest.raises(OSError, match="link refused"):
        _run_qwen4_cli(tmp_path, monkeypatch)

    assert list(tmp_path.iterdir()) == []
