"""The DSpine drafter's conversion (tools/convert/dspine.py): its stored config and its derived sender table."""

from types import SimpleNamespace

import pytest
import torch

from tools.convert import dspine
from tools.convert.methods import bf16_from_float64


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

    def describe(self, name):
        tensor = self.tensors[name]
        dtype = {torch.int64: "I64", torch.float32: "F32", torch.bfloat16: "BF16"}[tensor.dtype]
        return SimpleNamespace(shape=tuple(tensor.shape), dtype=dtype)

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
    expected = bf16_from_float64(codes @ torch.cat([predecessor, value], 0).double().T)
    assert torch.equal(table.view(torch.int16), expected.view(torch.int16))
    # Each row is its own code's: the chunking changes nothing.
    assert torch.equal(dspine.sender_table(codebook, predecessor, value, 1e-6).view(torch.int16),
                       table.view(torch.int16))


def test_sender_table_rounds_each_product_once():
    # RX-1380: an all-ones code against [1, 2^-8, 2^-30, 0] gives 1 + 2^-8 + 2^-30, just above a BF16 midpoint:
    # rounded once it is 1 + 2^-7; through FP32 (PyTorch's cast) the 2^-30 is lost and the tie goes to even, 1.
    codebook = torch.ones(1, 4, dtype=torch.bfloat16)
    predecessor = torch.tensor([[1.0, 2.0**-8, 2.0**-30, 0.0]]).to(torch.bfloat16)
    value = torch.zeros(1, 4, dtype=torch.bfloat16)
    table = dspine.sender_table(codebook, predecessor, value, 0.0)
    assert table[0, 0].item() == 1.0 + 2.0**-7 and table[0, 1].item() == 0.0


@pytest.mark.parametrize("change", [
    lambda r: r.update(num_hidden_layers=5.0),
    lambda r: r["dflash_config"]["selected_prefix_last_write_refine"].update(version=1.9),
    lambda r: r["dflash_config"]["selected_prefix_last_write_refine"].update(head_topk=16.9),
    lambda r: r["dflash_config"]["selected_prefix_last_write_refine"].update(head_topk=True),
    lambda r: r["code_bridge_second_pass"].update(first_exact=4.9),
    lambda r: r["code_bridge_second_pass"].update(head_topk=16.5),
], ids=["layers", "version", "width", "bool", "exact", "second"])
def test_integral_metadata_is_refused_not_truncated(change):
    raw = _raw()
    change(raw)
    with pytest.raises(ValueError, match="must be an integer"):
        dspine.component_config(raw)


@pytest.mark.parametrize("change", [
    lambda r: r["dflash_config"]["selected_prefix_code_bridge"].update(eps=0.0),
    lambda r: r["dflash_config"]["selected_prefix_code_bridge"].update(eps=-1e-6),
    lambda r: r["dflash_config"]["selected_prefix_code_bridge"].update(eps=1e-50),
    lambda r: r["dflash_config"]["selected_prefix_code_bridge"].update(eps=1e50),
    lambda r: r["dflash_config"]["selected_prefix_last_write_refine"].update(head_topk=8),
    lambda r: r["code_bridge_second_pass"].update(head_topk=8),
], ids=["zero", "negative", "underflow", "overflow", "width8", "second8"])
def test_settings_the_engine_refuses_are_refused_before_the_sender_table_is_computed(change):
    raw = _raw()
    change(raw)
    with pytest.raises(ValueError, match="DSpine drafter"):
        dspine.component_config(raw)


def test_a_version_tensor_is_one_integer_element():
    for changes in (
        {"draft_block_causal_version": torch.tensor([1.9, 999.0])},
        {"draft_block_causal_version": torch.tensor([1.0])},
        {"draft_block_causal_version": torch.tensor([1, 999], dtype=torch.int64)},
    ):
        with pytest.raises(ValueError, match="one integer element"):
            dspine.check_bridge_tensors(_bridge(**changes))
    dspine.check_bridge_tensors(_bridge(draft_block_causal_version=torch.tensor([1], dtype=torch.int64)))


def _tiny_drafter(**shapes):
    """A DSpine checkpoint at tiny widths: only what build_model reads eagerly (the layer tensors are lazy sources)."""
    raw = _raw()
    raw.update(hidden_size=8, intermediate_size=16, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
               vocab_size=6, num_target_layers=8)
    raw["dflash_config"].update(mask_token_id=5, target_layer_ids=[1, 3])
    raw["dflash_config"]["selected_prefix_code_bridge"].update(code_size=8, rank=4)
    rank, code, h, layers, vocab = 4, 8, 8, 5, 6
    prefix = "selected_prefix_bridge."
    tensors = {prefix + n: torch.zeros(2, dtype=torch.bfloat16) for n in dspine._BRIDGE_READ}
    for name in dspine._BRIDGE_VERSIONS:
        tensors[prefix + name] = torch.tensor(1, dtype=torch.int64)
    for name in dspine._MODEL_VERSIONS:
        tensors[name] = torch.tensor(1, dtype=torch.int64)
    tensors.update({
        prefix + "gate.weight": torch.zeros(rank, code, dtype=torch.bfloat16),
        prefix + "predecessor_gate.weight": torch.zeros(rank, code, dtype=torch.bfloat16),
        prefix + "prev.weight": torch.zeros(rank, code, dtype=torch.bfloat16),
        prefix + "codebook": torch.randn(vocab, code).to(torch.bfloat16),
        prefix + "early_read_weights": torch.zeros(layers - 1, code, h, dtype=torch.bfloat16),
        prefix + "feature_write_weights": torch.zeros(layers, h, rank, dtype=torch.bfloat16),
    })
    tensors.update(shapes)
    store = _Store(tensors)
    store.config, store.path = raw, "tiny"
    return store


def test_bridge_planes_must_each_have_the_declared_rank_and_width():
    from tools.convert.model import Model  # noqa: F401

    dspine.build_model(_tiny_drafter())
    prefix = "selected_prefix_bridge."
    # Row counts (2, 1, 3) of gate, predecessor and value sum to the 3 x rank rows the combined shape needs.
    bad = {prefix + "gate.weight": torch.zeros(2, 8, dtype=torch.bfloat16),
           prefix + "predecessor_gate.weight": torch.zeros(1, 8, dtype=torch.bfloat16),
           prefix + "prev.weight": torch.zeros(9, 8, dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="not \\[rank"):
        dspine.build_model(_tiny_drafter(**bad))
    with pytest.raises(ValueError, match="codebook"):
        dspine.build_model(_tiny_drafter(**{prefix + "codebook": torch.zeros(5, 8, dtype=torch.bfloat16)}))


def test_a_derived_table_cannot_take_another_checkpoint_as_its_source():
    store = _tiny_drafter()
    model = dspine.build_model(store)
    parameter = model.parameters["dspine/bridge/sender_table"]
    assert parameter.source_factory(store) is parameter.source
    with pytest.raises(ValueError, match="derived table is computed from its own checkpoint"):
        parameter.source_factory(_tiny_drafter())
