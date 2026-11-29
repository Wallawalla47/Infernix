"""The DSpine drafter's conversion (tools/convert/dspine.py): its stored config and its derived sender table."""

import pytest
import torch

from tools.convert import dspine


def _raw():
    return {
        "architectures": ["DSpineDraftModel"], "model_type": "qwen3", "hidden_size": 5120, "intermediate_size": 17408,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "num_hidden_layers": 5,
        "max_position_embeddings": 262144, "vocab_size": 248320, "num_target_layers": 64, "block_size": 16,
        "rms_norm_eps": 1e-6, "layer_types": ["sliding_attention"] * 5, "sliding_window": 8192,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}, "rope_theta": 10000000,
        "code_bridge_second_pass": {"first_exact": 4, "head_topk": 16, "mode": "serial_table"},
        "dflash_config": {
            "mask_token_id": 248070, "target_layer_ids": [1, 16, 31, 46, 61],
            "selected_prefix_code_bridge": {"code_size": 1024, "eps": 1e-6, "kappa": 10.0, "rank": 512},
            "draft_block_causal": True, "selected_prefix_decode_mode": "serial",
            "selected_prefix_feature_layers": [1, 2, 3, 4, 5], "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_terminal": False,
            "selected_prefix_last_write_refine": {"head_topk": 16, "kind": "exact_sender", "version": 1, "weight": 1.0},
        },
    }


@pytest.mark.parametrize("change", [
    lambda r: r.update(attention_bias=True),
    lambda r: r.update(hidden_act="gelu"),
    lambda r: r["dflash_config"].update(selected_prefix_terminal=True),
    lambda r: r["dflash_config"].update(selected_prefix_decode_mode="parallel"),
    lambda r: r["dflash_config"].update(selected_prefix_feature_write_mode="shared"),
    lambda r: r["dflash_config"].update(draft_block_causal=False),
    lambda r: r["dflash_config"].update(selected_prefix_feature_layers=[1, 2, 3]),
    lambda r: r["dflash_config"]["selected_prefix_last_write_refine"].update(kind="approximate"),
    lambda r: r["dflash_config"]["selected_prefix_last_write_refine"].update(version=2),
    lambda r: r["dflash_config"]["selected_prefix_last_write_refine"].update(head_topk=8),
    lambda r: r["code_bridge_second_pass"].update(first_exact=3),
    lambda r: r["code_bridge_second_pass"].update(mode="parallel_table"),
    lambda r: (r.pop("code_bridge_second_pass"), r["dflash_config"].pop("selected_prefix_last_write_refine")),
], ids=["bias", "act", "terminal", "decode", "write", "causal", "layers", "kind", "version", "widths", "exact",
        "mode", "no-width"])
def test_component_config_refuses_another_mathematics(change):
    # Tencent's reference loader refuses each of these (dspine_mlx/config.py); converting one would give an artifact
    # whose drafts follow mathematics the engine does not implement.
    raw = _raw()
    change(raw)
    with pytest.raises(ValueError, match="DSpine drafter"):
        dspine.component_config(raw)


class _Store:
    def __init__(self, tensors):
        self.tensors = tensors
        self.weight_map = {name: "model.safetensors" for name in tensors}

    def has(self, name):
        return name in self.tensors

    def read_flat(self, name):
        return self.tensors[name].reshape(-1)


def _bridge(**changes):
    tensors = {f"selected_prefix_bridge.{n}": torch.zeros(2, dtype=torch.bfloat16) for n in dspine._BRIDGE_READ}
    tensors["selected_prefix_bridge.out.weight"] = torch.zeros(4, dtype=torch.bfloat16)
    for name in dspine._BRIDGE_VERSIONS:
        tensors[f"selected_prefix_bridge.{name}"] = torch.tensor(1, dtype=torch.int64)
    for name in dspine._MODEL_VERSIONS:
        tensors[name] = torch.tensor(1, dtype=torch.int64)
    tensors.update(changes)
    return _Store(tensors)


def test_bridge_tensors_as_the_reference_loader_checks_them():
    dspine.check_bridge_tensors(_bridge())
    for changes, what in [
        ({"selected_prefix_bridge.out.weight": torch.tensor([0.0, 0.5], dtype=torch.bfloat16)}, "terminal"),
        ({"selected_prefix_bridge.terminal_disabled_version": torch.tensor(2, dtype=torch.int64)}, "version"),
        ({"draft_block_causal_version": torch.tensor(0, dtype=torch.int64)}, "causal version"),
        ({"selected_prefix_bridge.prev.bias": torch.zeros(2, dtype=torch.bfloat16)}, "unread tensor"),
    ]:
        with pytest.raises(ValueError, match="DSpine drafter"):
            dspine.check_bridge_tensors(_bridge(**changes))
            pytest.fail(what)


def test_component_config_is_the_engines_dspine_config():
    config = dspine.component_config(_raw())
    assert dspine.is_dspine(config)
    assert config["rope_parameters"] == {"rope_theta": 1e7}
    assert config["dspine_config"] == {
        "target_layer_ids": [1, 16, 31, 46, 61], "mask_token_id": 248070, "code_size": 1024, "rank": 512,
        "bridge_eps": 1e-6, "head_top_k": 16}
    assert "dflash_config" not in config and "code_bridge_second_pass" not in config


def test_sender_table_is_the_rounded_fp64_product_of_bf16_codes():
    generator = torch.Generator().manual_seed(3)
    codebook = torch.randn(37, 64, generator=generator).to(torch.bfloat16)
    predecessor = torch.randn(16, 64, generator=generator).to(torch.bfloat16)
    value = torch.randn(16, 64, generator=generator).to(torch.bfloat16)
    table = dspine.sender_table(codebook, predecessor, value, 1e-6, rows_per_chunk=10)
    assert table.dtype == torch.bfloat16 and tuple(table.shape) == (37, 32)
    x = codebook.float()
    codes = ((64 ** 0.5) * x / (x.norm(dim=1, keepdim=True) + 1e-6)).to(torch.bfloat16).double()
    expected = (codes @ torch.cat([predecessor, value], 0).double().T).to(torch.bfloat16)
    assert torch.equal(table.view(torch.int16), expected.view(torch.int16))
    # Each row is its own code's: the chunking changes nothing.
    assert torch.equal(dspine.sender_table(codebook, predecessor, value, 1e-6).view(torch.int16),
                       table.view(torch.int16))
