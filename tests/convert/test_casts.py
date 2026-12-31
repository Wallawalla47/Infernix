"""cast_direct and bf16_from_float64 at the precision boundaries of their targets."""

from __future__ import annotations

import pytest
import torch

from tools.artifact.reader import Artifact
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter
from tools.convert.methods import bf16_from_float64
from tools.convert.model import Model, Parameter
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source


def _convert(tmp_path, values: torch.Tensor, direct_format: str, method="cast_direct"):
    model = Model({"text": {"config": {}}})
    model.add(Parameter("w", tuple(values.shape), array_source(values, "w"), direct_format=direct_format))
    recipe = Recipe(model)
    recipe.assign("w", method=method)
    prepared = recipe.prepare(device="cpu", rows_per_chunk=4)
    path = tmp_path / "m.infernix"
    with ArtifactWriter(
        path, [job.spec for job in prepared.weights], components=model.components, bindings=prepared.bindings, uses=prepared.uses
    ) as writer:
        for job in prepared.weights:
            job.prepared.produce(TensorOutput(writer, job.spec.id))
    with Artifact(path) as artifact:
        return artifact.read_object(prepared.bindings["w"]["object"])


@pytest.mark.parametrize("target", ["fp32", "bf16"])
def test_cast_exact_preserves_integer_domain(tmp_path, target):
    for bad in (2**53 + 1, -(2**53 + 1), 2**63 - 1):
        with pytest.raises(ValueError, match="cast_exact"):
            _convert(tmp_path, torch.tensor([[bad]], dtype=torch.int64), target, "cast_exact")
    _convert(tmp_path, torch.tensor([[2**53, -(2**63)]], dtype=torch.int64), target, "cast_exact")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_int32_target_takes_exactly_the_int32_range(tmp_path, dtype):
    low = torch.tensor([[-(2.0**31), 2.0**30 * 1.5, 0.0, 7.0]], dtype=dtype)
    assert torch.frombuffer(bytearray(_convert(tmp_path, low, "int32")), dtype=torch.int32).tolist()[0] == -(2**31)
    for index, bad in enumerate((2.0**31, 2.0**32, -(2.0**33))):
        values = torch.tensor([[1.0, bad, 0.0, 7.0]], dtype=dtype)
        directory = tmp_path / f"bad{index}"
        directory.mkdir()
        with pytest.raises(ValueError, match="outside the representable range"):
            _convert(directory, values, "int32")


def test_int32_target_accepts_the_largest_value_below_two_to_the_31(tmp_path):
    values = torch.tensor([[2.0**31 - 128, 1.0, 0.0, 7.0]], dtype=torch.float32)  # the last FP32 below 2^31
    words = torch.frombuffer(bytearray(_convert(tmp_path, values, "int32")), dtype=torch.int32)
    assert words.tolist() == [2**31 - 128, 1, 0, 7]


@pytest.mark.parametrize("target", ["fp32", "bf16"])
def test_a_finite_float64_source_that_overflows_the_target_is_refused(tmp_path, target):
    big = 1e50 if target == "fp32" else 1e300
    values = torch.tensor([[1.0, big, 0.0, 2.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="overflow|beyond BF16"):
        _convert(tmp_path, values, target)


def test_float_sources_inside_the_target_range_convert_unchanged(tmp_path):
    values = torch.tensor([[1.5, -3.25, 0.0, 65504.0]], dtype=torch.float64)
    assert _convert(tmp_path, values, "fp32") == values.to(torch.float32).numpy().tobytes()


def test_bf16_subnormals_round_to_nearest_even():
    exact = torch.tensor([2.0**-133, 2.0**-132, 2.0**-126 - 2.0**-133, -(2.0**-130), 2.0**-126, 2.0**-127], dtype=torch.float64)
    words = [word & 0xFFFF for word in bf16_from_float64(exact).view(torch.int16).tolist()]
    assert words == [0x0001, 0x0002, 0x007F, 0x8008, 0x0080, 0x0040]
    # Halfway between 1 and 2 units rounds to even (2); between 2 and 3 units to even (2); between 3 and 4 to 4.
    ties = torch.tensor([1.5 * 2.0**-133, 2.5 * 2.0**-133, 3.5 * 2.0**-133, 127.5 * 2.0**-133, 0.75 * 2.0**-133], dtype=torch.float64)
    assert bf16_from_float64(ties).view(torch.int16).tolist() == [2, 2, 4, 128, 1]
    # Every code agrees with the exact binary64 value of the word, and the neighbours of the boundary are refused or exact.
    for word in range(1, 129):
        value = torch.tensor([word * 2.0**-133], dtype=torch.float64)
        assert bf16_from_float64(value).view(torch.int16).item() == word
    with pytest.raises(ValueError, match="subnormal range"):
        bf16_from_float64(torch.tensor([0.25 * 2.0**-133], dtype=torch.float64))
    assert bf16_from_float64(torch.tensor([0.0, -0.0], dtype=torch.float64)).view(torch.int16).tolist() == [0, -32768]
