"""The Qwen4 GGUF import's metadata agreement with the checkpoint config (tools/convert/qwen4_gguf._metadata_checks):
llama.cpp counts an appended NextN (MTP) block in block_count, which the trunk check must allow for (issue #116)."""

from __future__ import annotations

import gguf
import pytest

from tools.convert import qwen4
from tools.convert.qwen4_gguf import _metadata_checks
from tools.convert.sources.gguf_raw import GgufStore
from tools.flash_next.ngram import head_tables, layer_multipliers

CONFIG = {
    "num_hidden_layers": 48, "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
    "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
    "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128, "hc_count": 4, "hc_lowrank": 16,
    "indexer_n_heads": 8, "indexer_head_dim": 128, "indexer_budget": 2048, "ngram_size": 3, "heads_per_ngram": 2,
    "ple_conv_kernel_size": 4, "ple_layer_ids": [1], "vocab_size": 1000, "eos_token_id": 0, "ngram_vocab_size_base": 50,
    "make_ngram_vocab_size_divisible_by": 8, "seed": 7,
    "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
}

U32, U64, ARRAY = gguf.GGUFValueType.UINT32, gguf.GGUFValueType.UINT64, gguf.GGUFValueType.ARRAY


def _gguf(path, block_count: int | float, nextn: int | bool | float | None, extra: dict | None = None) -> int:
    """A metadata-only qwen4exp GGUF that agrees with CONFIG except, possibly, in its block count; returns the
    n-gram table's row count. Integer counts are UINT32 fields; a bool or float count is written as a Boolean or
    FLOAT32 field."""
    c = CONFIG
    spec = qwen4.ngram_config(c)
    sizes, offsets, padded = head_tables(spec, 0)
    writer = gguf.GGUFWriter(str(path), "qwen4exp")
    scalars = {
        "block_count": block_count, "embedding_length": c["hidden_size"],
        "attention.head_count": c["num_attention_heads"], "attention.head_count_kv": c["num_key_value_heads"],
        "attention.key_length": c["head_dim"], "expert_count": c["num_experts"],
        "expert_used_count": c["num_experts_per_tok"], "expert_feed_forward_length": c["moe_intermediate_size"],
        "expert_shared_feed_forward_length": c["shared_expert_intermediate_size"],
        "ssm.group_count": c["linear_num_key_heads"], "ssm.time_step_rank": c["linear_num_value_heads"],
        "ssm.state_size": c["linear_key_head_dim"], "hyper_connection.count": c["hc_count"],
        "hyper_connection.low_rank": c["hc_lowrank"], "attention.indexer.head_count": c["indexer_n_heads"],
        "attention.indexer.key_length": c["indexer_head_dim"], "attention.indexer.top_k": c["indexer_budget"],
        "ple.ngram_size": c["ngram_size"], "ple.heads_per_ngram": c["heads_per_ngram"],
        "ple.conv_kernel": c["ple_conv_kernel_size"],
    }
    if nextn is not None:
        scalars["nextn_predict_layers"] = nextn
    scalars.update(extra or {})
    for key, value in scalars.items():
        if isinstance(value, bool):
            writer.add_bool(f"qwen4exp.{key}", value)
        elif isinstance(value, float):
            writer.add_float32(f"qwen4exp.{key}", value)
        else:
            writer.add_uint32(f"qwen4exp.{key}", value)
    writer.add_key_value("qwen4exp.ple.layers", [c["ple_layer_ids"][0] - 1], ARRAY, sub_type=U32)
    writer.add_key_value("qwen4exp.ple.layer_multipliers", layer_multipliers(spec, 0), ARRAY, sub_type=U64)
    writer.add_key_value("qwen4exp.ple.head_vocab_sizes", sizes, ARRAY, sub_type=U32)
    writer.add_key_value("qwen4exp.ple.head_offsets", offsets, ARRAY, sub_type=U32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return padded


@pytest.mark.parametrize("block_count, nextn", [(48, None), (48, 0), (49, 1)])
def test_the_trunk_is_block_count_less_the_nextn_layers(tmp_path, block_count, nextn):
    rows = _gguf(tmp_path / "model.gguf", block_count, nextn)
    with GgufStore([tmp_path / "model.gguf"]) as store:
        _metadata_checks(store, CONFIG, rows)


@pytest.mark.parametrize("block_count, nextn", [
    (49, None), (49, 0), (50, 1), (48, 1), (47, None),
    # Counts must be integer fields: a Boolean true is not one NextN layer, nor a float a block count (RX-324).
    (49, True), (49, 1.0), (49.0, 1), (48.0, None),
])
def test_another_block_count_is_refused(tmp_path, block_count, nextn):
    rows = _gguf(tmp_path / "model.gguf", block_count, nextn)
    with GgufStore([tmp_path / "model.gguf"]) as store, pytest.raises(ValueError, match="block_count"):
        _metadata_checks(store, CONFIG, rows)


@pytest.mark.parametrize("extra, accepted", [
    ({}, True),  # a GGUF that does not state the constants is not contradicted
    ({"rope.freq_base": 10_000_000.0, "attention.layer_norm_rms_epsilon": 1e-6, "rope.dimension_count": 64}, True),
    ({"rope.freq_base": 1_000_000.0}, False),
    ({"attention.layer_norm_rms_epsilon": 1e-5}, False),
    ({"rope.dimension_count": 128}, False),
])
def test_stated_rope_and_norm_constants_must_match_the_execution_config(tmp_path, extra, accepted):
    """RX-791: a GGUF made for another RoPE base, rotary width or norm epsilon would execute with this config's."""
    rows = _gguf(tmp_path / "model.gguf", 48, None, extra)
    with GgufStore([tmp_path / "model.gguf"]) as store:
        if accepted:
            _metadata_checks(store, CONFIG, rows)
        else:
            with pytest.raises(ValueError, match="checkpoint config says"):
                _metadata_checks(store, CONFIG, rows)


@pytest.mark.parametrize("kind, accepted", [
    (gguf.GGMLQuantizationType.Q4_K, False),
    (gguf.GGMLQuantizationType.IQ4_NL, False),
    (gguf.GGMLQuantizationType.Q6_K, True),
    (gguf.GGMLQuantizationType.IQ4_XS, True),
    (gguf.GGMLQuantizationType.Q8_0, True),
    (gguf.GGMLQuantizationType.F16, True),
])
def test_the_embedding_format_must_be_one_the_engine_gathers(tmp_path, kind, accepted):
    """RX-1066: a valid Q4_K embedding would publish an artifact that fails at engine startup."""
    import numpy as np

    from tools.convert.qwen4_gguf import check_embedding_format

    writer = gguf.GGUFWriter(str(tmp_path / "e.gguf"), "qwen4exp")
    if kind == gguf.GGMLQuantizationType.F16:
        writer.add_tensor("token_embd.weight", np.zeros((2, 256), dtype=np.float16))
    else:
        elems, size = gguf.GGML_QUANT_SIZES[kind]
        writer.add_tensor("token_embd.weight", np.zeros((2, 256 // elems * size), dtype=np.uint8), raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with GgufStore([tmp_path / "e.gguf"]) as store:
        if accepted:
            check_embedding_format(store)
        else:
            with pytest.raises(ValueError, match="token_embd.weight is GGUF type"):
                check_embedding_format(store)


def test_gdn_a_must_be_finite_and_not_positive():
    import pytest
    import torch

    from tools.convert.qwen4_gguf import decay_source
    from tools.convert.sources.logical import array_source

    ok = decay_source(array_source(torch.tensor([-1.5, -0.0, 0.0], dtype=torch.float64), "a"))
    assert ok.values().tolist() == [-1.5, -0.0, 0.0]
    for bad in (0.25, float("inf"), float("nan"), float("-inf")):
        with pytest.raises(ValueError, match="finite and not positive"):
            decay_source(array_source(torch.tensor([-1.0, bad], dtype=torch.float64), "a")).values()
