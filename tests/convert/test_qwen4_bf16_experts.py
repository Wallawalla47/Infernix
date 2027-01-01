"""Qwen4 MoE BF16 recipes and the represented block-FP8 weights."""
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.codecs.fp8_b128 import decode_expert, dequantize, expert_geometry
from tools.artifact.codecs.nvfp4_expert import decode_nvfp4_expert_bank_words
from tools.artifact.reader import Artifact
from tools.convert.__main__ import _function
from tools.convert.expert_banks import FusedBf16Bank
from tools.convert.model import Model, Parameter
from tools.convert.pipeline import convert
from tools.convert.quantization.bf16_experts import quantize_fp8_b128_mse, quantize_nvfp4_mul_mse
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource
from .test_flash_next_recipes import BANK, DENSE8, DRAFTER_EXPERTS, DRAFTER_Q8, _model


def _oracle(tile):
    """Nearest neighbors in the positive E4M3FN alphabet, scored directly in FP64."""
    x = np.abs(tile.double().numpy())
    if not x.any():
        return 1., x
    levels = np.array([m / 512 if e == 0 else (8 + m) * 2.**(e - 10)
                       for e in range(16) for m in range(8)][:-1])
    unique, counts = np.unique(x, return_counts=True)
    base = int(torch.tensor(x.max() / 448).bfloat16().view(torch.int16))
    scales = (np.arange(base, base + 128, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)

    def nearest(v):
        hi = np.searchsorted(levels, v).clip(1, 126)
        lo = hi - 1
        left, right = v - levels[lo], levels[hi] - v
        return levels[np.where((left < right) | ((left == right) & (lo % 2 == 0)), lo, hi)]

    decoded = scales[:, None] * nearest(unique / scales[:, None])
    scale = scales[(((decoded - unique) ** 2) * counts).sum(1).argmin()]
    return scale, np.copysign(nearest(x / scale) * scale, tile.double().numpy())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_fp8_scale_search(device):
    x = torch.randn(1, 128, 256, generator=torch.Generator().manual_seed(181)).bfloat16()
    x[0, :, 128:] = 0
    x[0, 0, :4] = torch.tensor([0., 2.**-18, -2.**-16, 10.])
    codes, words = quantize_fp8_b128_mse(x.to(device))
    scales = words.cpu().numpy().view(np.uint16)
    actual = dequantize(codes[0].cpu().numpy(), scales[0])
    for col in (0, 128):
        scale, reference = _oracle(x[0, :, col:col + 128])
        assert float(words[0, 0, col // 128].view(torch.bfloat16)) == scale
        np.testing.assert_array_equal(actual[:, col:col + 128], reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("shape", [(512, 2048), (2048, 512)])
def test_fp8_real_expert_tiles(shape):
    # The gate/up and down matrices have opposite tile strides. Verify both
    # ends and an interior tile, across the boundary between two matrices.
    x = torch.randn(2, *shape, generator=torch.Generator().manual_seed(35)).bfloat16()
    codes, words = quantize_fp8_b128_mse(x.cuda())
    for index, row, col in [(0, shape[0] - 128, shape[1] - 128), (1, 0, 0), (1, 256, 128)]:
        sl = (index, slice(row, row + 128), slice(col, col + 128))
        _, reference = _oracle(x[sl])
        scale = words[index, row // 128, col // 128].cpu().numpy().view(np.uint16).reshape(1, 1)
        np.testing.assert_array_equal(dequantize(codes[sl].cpu().numpy(), scale), reference)


def test_invalid_fp8_weights():
    with pytest.raises(ValueError, match="128"):
        quantize_fp8_b128_mse(torch.zeros(1, 128, 64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="NaN"):
        quantize_fp8_b128_mse(torch.full((1, 128, 128), torch.inf, dtype=torch.bfloat16))


@pytest.mark.parametrize("mode", ["nvfp4", "fp8"])
def test_bf16_recipe(tmp_path, mode):
    model = _model()
    model.config.update(architectures=["Qwen4MoeForCausalLM"], num_hidden_layers=1)
    apply = _function("qwen4_35b_a3b_bf16_to_" + mode)
    with pytest.raises(ValueError, match="fused BF16"):
        apply(model, Recipe(model), {})
    matrices = torch.randn(2, 3, 128, 128, generator=torch.Generator().manual_seed(7)).bfloat16()
    path = tmp_path / "experts.safetensors"
    save_file({"experts.gate_up_proj": matrices[:, :2].contiguous().view(2, 256, 128),
               "experts.down_proj": matrices[:, 2].contiguous(),
               **{f"experts.{e}.{role}_proj.input_scale": torch.tensor(float(3 * e + j))
                  for e in range(2) for j, role in enumerate(("gate", "up", "down"), 1)}}, str(path))
    with SafetensorsSource(path) as store:
        source = FusedBf16Bank((2, 128, 128), BANK, store, "experts.")
        model.parameters[BANK] = Parameter(BANK, source.shape, source, inputs=("input",))
        recipe = Recipe(model)
        apply(model, recipe, {"calibration": store} if mode == "nvfp4" else {})
        assert all(recipe.selections[name][0].format == "bf16" for name in DENSE8)
        assert all(recipe.selections[name][0].format == "q4_g64_fp16" for name in DRAFTER_EXPERTS)
        assert all(recipe.selections[name][0].format == "q8_g32_fp16" for name in DRAFTER_Q8)
        assert model.config.get("dense_weights_default", "exact") == ("dense8" if mode == "nvfp4" else "exact")
        if mode == "nvfp4":
            assert model.config["expert_a4_activations"] == "optional"
            assert recipe.policies[BANK, "input"] == "AllowA4"
            scales = model.parameters[BANK.removesuffix("experts") + "expert_input_scales"]
            assert scales.source.values().flatten().tolist() == [1, 2, 3, 4, 5, 6]
        else:
            assert recipe.policies[BANK, "input"] == "A16Only"
        # Exercise the real writer on just the expert bank, including stride padding.
        small = Model({"text": {"config": model.config}})
        small.add(model.parameters[BANK])
        recipe = Recipe(small)
        apply(small, recipe, {"calibration": store} if mode == "nvfp4" else {})
        out = tmp_path / "model.infernix"
        convert(small, recipe, out, device="cpu")
        with Artifact(out) as artifact:
            data = artifact.read_object(artifact.directory.bindings[BANK]["object"])
            if mode == "nvfp4":
                decoded = decode_nvfp4_expert_bank_words(data, source.shape)
                for e in range(2):
                    for j, role in enumerate(("gate", "up", "down")):
                        matrix = matrices[e, j]
                        m = float(np.float32(float(matrix.abs().amax()) / 1792))
                        assert decoded["multipliers"][e, j] == m
                        for row, col in [(0, 0), (127, 112)]:
                            word, codes = _nvfp4_oracle(matrix[row, col:col + 16].tolist(), m)
                            assert decoded[role + "_scales"][e, row, col // 16] == word
                            packed = decoded[role + "_codes"][e, row, col // 2:col // 2 + 8]
                            assert torch.stack((packed & 15, packed >> 4), -1).flatten().tolist() == codes
                return
            geo = expert_geometry(128, 128)
            for e in range(2):
                record = data[e * geo.record_stride:(e + 1) * geo.record_stride]
                assert not any(record[geo.record_bytes:])
                for j, pair in enumerate(decode_expert(record, 128, 128)):
                    np.testing.assert_array_equal(dequantize(*pair), _oracle(matrices[e, j])[1])


def _nvfp4_oracle(group, multiplier):
    """Compare integer squared errors at every representable scale. Ties prefer an even code."""
    x = [abs(float(v)) for v in group]
    if not any(x):
        return 0, [0] * 16
    unit = max([v.as_integer_ratio()[1] for v in x] + [multiplier.as_integer_ratio()[1] * 1024])
    values = [int(v * unit) for v in x]
    best = None
    for word in range(1, 127):
        exp, frac = divmod(word, 8)
        s = frac / 512 if not exp else (8 + frac) * 2.0**(exp - 10)
        half = int(s * multiplier * (unit // 2))
        levels = [half * i for i in (0, 1, 2, 3, 4, 6, 8, 12)]
        nearest = [min(range(8), key=lambda i: (abs(v - levels[i]), i % 2)) for v in values]
        cost = sum((v - levels[i]) ** 2 for v, i in zip(values, nearest))
        if best is None or cost < best:
            best, chosen = cost, (word, [i | (8 if v < 0 and i else 0) for v, i in zip(group, nearest)])
    return chosen


def test_nvfp4_mse_ties_and_exponent_extremes():
    # A matrix max of 1792 makes m=1. Include halfway values, an all-tiny nonzero
    # group, and group maxima on both sides of the candidate binade boundaries.
    ties = [0, .25, .75, 1.25, 1.75, 2.5, 3.5, 5, -6, -6, -6, 6, 6, 6, 6, 6]
    groups = [[1792] * 16, ties, [2**-11] * 16, [2**-11 + 2**-18] * 16,
              [31.875] * 16, [32] * 16, [32.25] * 16]
    weights = torch.tensor(groups, dtype=torch.bfloat16)
    batch = torch.stack([weights, weights * 2.0**-126, weights * 2.0**116])
    codes, scales, multipliers = quantize_nvfp4_mul_mse(batch)
    for values, code, scale, m in zip(batch, codes, scales, multipliers):
        for group, c, s in zip(values, code, scale):
            word, expected = _nvfp4_oracle(group.tolist(), float(m))
            assert word == int(s)
            assert expected == c.tolist()


@pytest.mark.parametrize("rows,cols", [(512, 2048), (2048, 512)])
def test_cuda_expert_shapes_against_independent_oracles(rows, cols):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    weights = torch.randn((1, rows, cols), generator=torch.Generator().manual_seed(53)).bfloat16()
    gpu = weights.cuda()
    codes, scales, multiplier = quantize_nvfp4_mul_mse(gpu)
    m = float(np.float32(float(weights.abs().amax()) / 1792))
    assert multiplier.item() == m
    for r, c in ((0, 0), (rows // 2, 32), (rows - 1, cols - 32)):
        x = weights[0, r, c:c + 32].double().numpy()
        for offset in (0, 16):
            s, nibbles = _nvfp4_oracle(x[offset:offset + 16], m)
            assert scales[0, r, (c + offset) // 16].item() == s
            assert codes[0, r, c + offset:c + offset + 16].tolist() == nibbles
