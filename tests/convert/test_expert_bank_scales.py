"""ExpertBankSource.weight_only reads every expert's matrices: a bank whose experts disagree is refused."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tools.convert.expert_banks import ExpertBankSource

_PREFIX = "model.layers.0.mlp.experts."


def _bank(scaled_experts: set[int], experts: int = 4, packed: bool = False) -> ExpertBankSource:
    field = "input_global_scale" if packed else "input_scale"
    names = {
        f"{_PREFIX}{e}.{role}_proj.{field}" for e in scaled_experts for role in ("gate", "up", "down")
    }
    store = SimpleNamespace(has=lambda name: name in names)
    return ExpertBankSource((experts, 8, 8), "layer 0 experts", store, _PREFIX, packed=packed)


@pytest.mark.parametrize("packed", [False, True])
def test_uniform_banks(packed):
    assert _bank(set(), packed=packed).weight_only
    assert not _bank({0, 1, 2, 3}, packed=packed).weight_only


def test_mixed_bank_refused():
    # Expert 0 alone has no scale: a probe of expert 0 alone would call the bank weight-only.
    with pytest.raises(ValueError, match="some experts' matrices carry an input_scale"):
        _ = _bank({1, 2, 3}).weight_only
    with pytest.raises(ValueError, match="some experts' matrices carry an input_scale"):
        _ = _bank({0}).weight_only
    with pytest.raises(ValueError, match="some experts' matrices carry an input_global_scale"):
        _ = _bank({1, 2, 3}, packed=True).weight_only


def _routed_names(layer_scaled: bool, experts: int = 2) -> tuple[set[str], dict]:
    names = {"model.layers.0.mlp.shared_expert.gate_proj.weight", "model.layers.0.mlp.experts.0.gate_proj.weight"}
    shape = {"model.layers.0.mlp.shared_expert.gate_proj.weight": "BF16", "model.layers.0.mlp.experts.0.gate_proj.weight": "U8"}
    if layer_scaled:
        names |= {f"{_PREFIX}{e}.{role}_proj.input_scale" for e in range(experts) for role in ("gate", "up", "down")}
    return names, shape


def test_a_weight_only_modelopt_qwen4_bank_binds_no_activation_scales():
    from tools.convert.model import Model
    from tools.convert.qwen4 import _Qwen4Builder

    config = {"hidden_size": 16, "num_experts": 2, "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16}
    for scaled in (False, True):
        names, dtypes = _routed_names(scaled)
        store = SimpleNamespace(
            path="checkpoint", config={}, has=lambda name, names=names: name in names,
            describe=lambda name, dtypes=dtypes: SimpleNamespace(dtype=dtypes.get(name, "U8")),
        )
        model = Model({"text": {"config": {}}})
        _Qwen4Builder(model).moe("text/layers/0/", "model.layers.0.", store, config)
        assert ("text/layers/0/moe/experts" in model.parameters)
        assert ("text/layers/0/moe/expert_input_scales" in model.parameters) is scaled


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan")])
def test_expert_activation_scales_must_be_positive_and_finite(bad):
    import torch

    from tools.convert.qwen4 import _expert_input_scales

    values = {f"{_PREFIX}{e}.{role}_proj.input_scale": torch.tensor(1.0) for e in range(2) for role in ("gate", "up", "down")}
    store = SimpleNamespace(
        path="checkpoint",
        describe=lambda name: SimpleNamespace(dtype="F32", shape=(1,)),
        read_flat=lambda name: values[name].reshape(1),
    )
    assert _expert_input_scales(store, _PREFIX, 2).values().tolist() == [1.0] * 6
    values[f"{_PREFIX}1.up_proj.input_scale"] = torch.tensor(bad)
    with pytest.raises(ValueError, match="positive and finite"):
        _expert_input_scales(store, _PREFIX, 2).values()


def test_a_compressed_tensors_w4a4_bank_binds_reciprocal_activation_scales():
    """QUASAR's export: each expert's own ``input_global_scale`` divisors, bound as FP32 multipliers."""
    import numpy as np
    import torch

    from tools.convert.model import Model
    from tools.convert.qwen4 import _Qwen4Builder

    config = {"hidden_size": 16, "num_experts": 2, "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16}
    divisors = [739.4269, 441.1584, 82.56262, 3.0, 7.0, 1.5]
    values = {f"{_PREFIX}{i // 3}.{('gate', 'up', 'down')[i % 3]}_proj.input_global_scale":
              torch.tensor([v], dtype=torch.float32) for i, v in enumerate(divisors)}
    names = {*values, "model.layers.0.mlp.shared_expert.gate_proj.weight",
             f"{_PREFIX}0.gate_proj.weight_packed"}
    store = SimpleNamespace(
        path="checkpoint", config={}, has=lambda name: name in names,
        describe=lambda name: SimpleNamespace(dtype="F32" if name in values else "BF16", shape=(1,)),
        read_flat=lambda name: values[name],
    )
    model = Model({"text": {"config": {}}})
    _Qwen4Builder(model).moe("text/layers/0/", "model.layers.0.", store, config)
    assert model.parameters["text/layers/0/moe/experts"].source.packed
    bound = model.parameters["text/layers/0/moe/expert_input_scales"].source.values()
    assert bound.flatten().tolist() == [float(np.float32(1) / np.float32(v)) for v in divisors]
