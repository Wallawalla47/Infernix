"""Mistral 5's routed experts (tools/convert/mistral5.py import_mxfp4_bank): per-expert MXFP4 tensors in the
consolidated format become an exact mxfp4_expert_rg16_v1 bank, chunk by chunk, refusing scale words outside
[3, 246] and a row spread beyond the exact A16 route's bound."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.codecs.mxfp4_expert import MXFP4_MAX_ROW_SPREAD, decode_mxfp4_expert_bank_words
from tools.artifact.layouts import mxfp4_expert_geometry
from tools.artifact.schema import TensorSpec
from tools.convert import mistral5
from tools.convert.methods import MethodInput, PrepareRequest
from tools.convert.sources.safetensors import SafetensorsSource

E, H, I = 37, 32, 64  # 37 experts: two chunks of 32, the second partial


def _checkpoint(tmp_path, *, scale=None):
    g = torch.Generator().manual_seed(7)
    tensors = {}
    for e in range(E):
        for matrix, rows, k in (("w1", I, H), ("w2", H, I)):
            tensors[f"layers.5.experts.{e}.{matrix}.weight"] = torch.randint(0, 256, (rows, k // 2), generator=g,
                                                                             dtype=torch.uint8)
            tensors[f"layers.5.experts.{e}.{matrix}.weight_scale"] = torch.randint(100, 110, (rows, k // 32),
                                                                                   generator=g, dtype=torch.uint8)
    if scale is not None:
        scale(tensors)
    save_file(tensors, str(tmp_path / "consolidated-00001-of-00001.safetensors"))
    return tensors, SafetensorsSource(tmp_path)


class _Output:
    def __init__(self, size):
        self.data = bytearray(size)

    def write_bytes(self, offset, data):
        self.data[offset:offset + len(data)] = bytes(data)


def _import(store):
    bank = mistral5.Mxfp4ExpertBank((E, H, I), "bank", store, "layers.5.experts.")
    spec = TensorSpec("experts", (E, H, I), "mxfp4_e2m1_g32_e8m0", "mxfp4_expert_rg16_v1")
    request = PrepareRequest(spec, (MethodInput("text/blocks/2/moe/experts", bank, ()),), {}, {})
    output = _Output(mxfp4_expert_geometry("mxfp4_e2m1_g32_e8m0", (E, H, I)).payload_bytes)
    mistral5.import_mxfp4_bank(request).produce(output)
    return bytes(output.data)


def test_bank_is_the_checkpoint_words(tmp_path):
    tensors, store = _checkpoint(tmp_path)
    words = decode_mxfp4_expert_bank_words(_import(store), (E, H, I))
    for e in (0, 31, 32, 36):
        assert torch.equal(words["up_codes"][e], tensors[f"layers.5.experts.{e}.w1.weight"])
        assert torch.equal(words["up_scales"][e], tensors[f"layers.5.experts.{e}.w1.weight_scale"])
        assert torch.equal(words["down_codes"][e], tensors[f"layers.5.experts.{e}.w2.weight"])
        assert torch.equal(words["down_scales"][e], tensors[f"layers.5.experts.{e}.w2.weight_scale"])


def test_out_of_range_scale_word_is_refused(tmp_path):
    def poison(tensors):
        tensors["layers.5.experts.33.w2.weight_scale"][1, 0] = 250

    _, store = _checkpoint(tmp_path, scale=poison)
    with pytest.raises(ValueError, match="scale words"):
        _import(store)


def test_row_spread_beyond_the_bound_is_refused(tmp_path):
    def spread(tensors):
        name = "layers.5.experts.3.w2.weight"
        tensors[name][0, :] = 0x11  # every block of row 0 live
        tensors[name.replace("weight", "weight_scale")][0, :] = 100
        tensors[name.replace("weight", "weight_scale")][0, 1] = 101 + MXFP4_MAX_ROW_SPREAD

    _, store = _checkpoint(tmp_path, scale=spread)
    with pytest.raises(ValueError, match="binades"):
        _import(store)


def test_wrong_tensor_shape_is_refused(tmp_path):
    def reshape(tensors):
        tensors["layers.5.experts.0.w1.weight"] = torch.zeros(I, H, dtype=torch.uint8)

    _, store = _checkpoint(tmp_path, scale=reshape)
    with pytest.raises(ValueError, match="expected U8"):
        _import(store)
