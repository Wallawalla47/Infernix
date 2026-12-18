"""Mistral 5's params.json (tools/convert/mistral5.py): the block structure of the published checkpoint's pattern and
the refusal of declared mathematics the implementation does not have."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from tools.convert.mistral5 import (blocks, is_mistral5, mtp_entries, read_params, text_config, text_entries,
                                     validate_params, vision_entries)
from tools.convert.sources.safetensors import SafetensorsSource

PARAMS = json.loads((Path(__file__).parents[1] / "fixtures" / "mistral5" / "params.json").read_text(encoding="utf-8"))


def test_published_pattern_blocks():
    result = validate_params(PARAMS)
    assert len(result) == 40 and [b.index for b in result] == list(range(40))
    assert sum(b.mixer == "gdp" for b in result) == 32 and sum(b.mixer == "sparse_mqa" for b in result) == 8
    assert sum(b.ffn == "moe" for b in result) == 28 and sum(b.ffn == "dense" for b in result) == 4
    assert sum(b.ffn is None for b in result) == 8
    # The dense FFNs sit at their own positions (1, 3, 69, 71), a shortcut MoE at its mixer's.
    assert [b.ffn_position for b in result if b.ffn == "dense"] == [1, 3, 69, 71]
    assert all(b.ffn_position == b.position for b in result if b.ffn == "moe")
    assert [b.position for b in result if b.mixer == "sparse_mqa"] == [5, 12, 21, 30, 39, 48, 57, 64]
    # A GDP mixer directly before a sparse-MQA one has no FFN (position 11 before 12).
    assert next(b for b in result if b.position == 11).ffn is None


def test_text_config_carries_params_verbatim():
    config = text_config(PARAMS)
    assert config["architectures"] == ["MistralLarge5ForCausalLM"] and config["params"] == PARAMS


def test_detection(tmp_path):
    assert not is_mistral5(tmp_path)
    (tmp_path / "params.json").write_text(json.dumps(PARAMS), encoding="utf-8")
    assert is_mistral5(tmp_path)


@pytest.mark.parametrize("pattern", ["", "E", "M-E", "MEE", "M--", "MX"])
def test_malformed_patterns(pattern):
    with pytest.raises(ValueError):
        blocks(pattern)


@pytest.mark.parametrize(
    "path,value",
    [
        ("ffn_type", "swiglu"),
        ("squared_relu_tanh_clamp_scale", 8.0),
        ("tied_embeddings", True),
        ("moe.renorm_strategy", "SOFTMAX"),
        ("moe.router_bias_space", "logit"),
        ("gdp.decay.lower_bound", 0.5),
        ("dsa.fp8_kv_cache", False),
        ("quantization.block_size_in", 128),
        ("mtp.n_layers", 2),
        ("mtp.dsa.sharing", "full"),
        ("mtp.dsa.rope_head_dim", 64),
        ("n_kv_heads", 2),
    ],
)
def test_unimplemented_mathematics_is_refused(path, value):
    params = copy.deepcopy(PARAMS)
    target = params
    *parents, leaf = path.split(".")
    for key in parents:
        target = target[key]
    target[leaf] = value
    with pytest.raises(ValueError, match="Mistral 5 params.json"):
        validate_params(params)


def test_text_entries_name_every_block_once():
    entries, groups = text_entries(PARAMS)
    names = [e.name for e in entries]
    assert len(names) == len(set(names)) == 1056
    assert sum(e.qscale is not None for e in entries) == 8 * 5 + 28 * 2 + 4 * 2  # attention q/k/v/o + wq_b, shared, dense
    by_name = {e.name: e for e in entries}
    # The indexer query reads its LayerNorm of the normed input, so it is not in the q/k/v parent.
    # Blocks: 0 at position 0 (M-), 1 at 2 (M-), 2 at 4 (M, no FFN), 3 at 5 (*E, the first sparse MQA), ..., 6 at 11.
    assert ("text/blocks/3/attention/query", "text/blocks/3/attention/key", "text/blocks/3/attention/value") in groups
    assert by_name["text/blocks/3/attention/indexer/query"].inputs == ("text/blocks/3/attention/indexer/query_input",)
    assert by_name["text/blocks/0/gdp/key"].shape == (9216, 3072)  # three Householder steps of 24 x 128
    assert by_name["text/blocks/0/ffn/up"].tensor == "layers.1.ffn.ffn.w1.weight"  # a dense FFN at its own position
    assert by_name["text/blocks/3/moe/router"].tensor == "layers.5.gate.weight"  # a shortcut MoE at its mixer's
    assert "text/blocks/2/ffn_norm" not in by_name and "text/blocks/6/ffn_norm" not in by_name  # no FFN


@pytest.mark.skipif(not os.environ.get("INFERNIX_TEST_MISTRAL5_CHECKPOINT"),
                    reason="set INFERNIX_TEST_MISTRAL5_CHECKPOINT to the consolidated checkpoint directory")
def test_entries_cover_the_checkpoint_exactly():
    # Every tensor of the downloaded checkpoint is an entry (or its scale) of exactly one component, with its dtype
    # and shape, or a routed expert's words: nothing is left over and nothing is named that the checkpoint lacks.
    root = Path(os.environ["INFERNIX_TEST_MISTRAL5_CHECKPOINT"])
    store = SafetensorsSource(root)
    params = read_params(root)
    covered = set()
    for entries in (text_entries(params)[0], mtp_entries(params)[0], vision_entries(params)[0]):
        for entry in entries:
            info = store.describe(entry.tensor)
            assert tuple(info.shape) == (entry.stored or entry.shape) and info.dtype == entry.dtype, entry.tensor
            assert entry.tensor not in covered, entry.tensor
            covered.add(entry.tensor)
            if entry.qscale:
                scale = store.describe(entry.qscale)
                assert scale.dtype == "F32" and tuple(scale.shape) == (entry.shape[0], entry.shape[1] // 32)
                covered.add(entry.qscale)
    experts = {n for n in store.weight_map if ".experts." in n}
    assert len(experts) == (len([b for b in validate_params(params) if b.ffn == "moe"]) + 1) * 512 * 4  # + the MTP's
    assert set(store.weight_map) == covered | experts


def test_sharing_must_mark_exactly_the_sparse_mixers():
    params = copy.deepcopy(PARAMS)
    marks = params["dsa"]["sharing"].split(",")
    marks[5], marks[7] = "off", "full"
    params["dsa"]["sharing"] = ",".join(marks)
    with pytest.raises(ValueError, match="sharing"):
        validate_params(params)
