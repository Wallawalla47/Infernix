"""ExpertBankSource.weight_only reads every expert's matrices: a bank whose experts disagree is refused."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tools.convert.expert_banks import ExpertBankSource

_PREFIX = "model.layers.0.mlp.experts."


def _bank(scaled_experts: set[int], experts: int = 4) -> ExpertBankSource:
    names = {
        f"{_PREFIX}{e}.{role}_proj.input_scale" for e in scaled_experts for role in ("gate", "up", "down")
    }
    store = SimpleNamespace(has=lambda name: name in names)
    return ExpertBankSource((experts, 8, 8), "layer 0 experts", store, _PREFIX)


def test_uniform_banks():
    assert _bank(set()).weight_only
    assert not _bank({0, 1, 2, 3}).weight_only


def test_mixed_bank_refused():
    # Expert 0 alone has no scale: a probe of expert 0 alone would call the bank weight-only.
    with pytest.raises(ValueError, match="some experts' matrices carry an input_scale"):
        _ = _bank({1, 2, 3}).weight_only
    with pytest.raises(ValueError, match="some experts' matrices carry an input_scale"):
        _ = _bank({0}).weight_only
