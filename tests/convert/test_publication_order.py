"""A conversion publishes nothing unless every required output can be written, and owns its staging."""

from __future__ import annotations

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
