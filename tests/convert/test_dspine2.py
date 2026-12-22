"""The DSpine2 drafter's conversion (tools/convert/dspine2.py): the configs it accepts and refuses, and its folds."""

import copy

import pytest
import torch

from tools.convert import dspine2
from tools.convert.methods import bf16_from_float64

# tencent/Qwen4-35B-A3B-DSpine2-b8's config.json (the fields the converter reads).
_PUBLISHED = {
    "architectures": ["Qwen4DSpine2DraftModel"], "model_type": "qwen3", "hidden_size": 2048, "vocab_size": 248320,
    "num_hidden_layers": 5, "intermediate_size": 6144, "hidden_act": "silu", "rms_norm_eps": 1e-06,
    "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default"},
    "dspine2_config": {
        "version": 2, "block_size": 8, "num_proposals": 7, "target_layer_ids": [19, 23, 27, 31, 35],
        "qsa_target_layers": [23, 27, 31, 35, 39], "qsa_head_dim": 256, "qsa_rotary_dim": 64, "qsa_num_heads": 16,
        "qsa_num_kv_heads": 2, "qsa_use_qo_adapter": True, "lexval_layers": [], "use_sublayer_conv": True,
        "conv_kernel_size": 2, "conv_group_size": 16, "aux_fusion_rank": 512, "ctx_slot_rank": 512,
        "enable_clsm_gdn": True, "gdn_layer_map": [None, None, 34, 34, 38],
        "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"], "gdn_use_conv_silu": True,
        "clsm_use_sink_gate": True, "clsm_gate_base_init": 0.15, "enable_qsp_bridge": True, "qsp_core_k": 8192,
        "qsp_num_clusters": 1024, "qsp_cluster_cap": 256, "qsp_top_clusters": 2, "qsp_translator_rank": 384,
        "qsp_spine_dim": 512, "qsp_num_heads": 8, "qsp_enable_dynamic_clusters": True, "qsp_enable_query_steer": True,
        "qsp_enable_tail_innovation": True, "tail_mode": "causal_dual", "tail_intermediate_size": 2048,
        "tail_num_heads": 16, "k_sel": 2048, "w_loc": 512, "pass1_topk_cand": 1024, "use_fp8_weights": True,
    },
}


def test_the_published_config_is_stored_as_the_engine_reads_it():
    stored = dspine2.component_config(copy.deepcopy(_PUBLISHED))
    assert stored["architectures"] == ["Qwen4DSpine2DraftModel"]
    assert (stored["hidden_size"], stored["vocab_size"], stored["num_hidden_layers"]) == (2048, 248320, 5)
    assert stored["rope_theta"] == 1.0e7
    d = stored["dspine2_config"]
    assert d["qsa_target_layers"] == [23, 27, 31, 35, 39] and d["gdn_modes"][3] == "inblock_wy"
    assert d["pass1_topk_cand"] == 1024
    # Training-only settings are not stored.
    assert "clsm_gate_base_init" not in d and "use_fp8_weights" not in d


@pytest.mark.parametrize("change", [
    lambda r: r["dspine2_config"].update(version=3),
    lambda r: r["dspine2_config"].update(block_size=16),
    lambda r: r["dspine2_config"].update(qsa_target_layers=[3, 7, 11, 15, 19]),
    lambda r: r["dspine2_config"].update(gdn_modes=["none", "none", "readonly", "readonly", "inblock_wy"]),
    lambda r: r["dspine2_config"].update(tail_mode="parallel"),
    lambda r: r["dspine2_config"].update(k_sel=4096),
    lambda r: r["dspine2_config"].update(qsp_enable_dynamic_clusters=False),
    lambda r: r.update(hidden_size=4096),
    lambda r: r.update(head_dim=128),
    lambda r: r.update(hidden_act="gelu"),
    lambda r: r["rope_parameters"].update(rope_type="yarn"),
    lambda r: r["rope_parameters"].update(rope_theta=1000000),
    lambda r: r.pop("dspine2_config"),
], ids=["version", "block", "qsa-layers", "gdn-modes", "tail", "k-sel", "clusters", "hidden", "head-dim", "act",
        "rope-type", "rope-theta", "no-config"])
def test_another_mathematics_is_refused(change):
    # The engine implements Tencent's reference at eeca6fc78f8f exactly; a checkpoint asking for anything else would
    # convert into an artifact whose drafts follow mathematics the engine does not run.
    raw = copy.deepcopy(_PUBLISHED)
    change(raw)
    with pytest.raises(ValueError, match="DSpine2 drafter"):
        dspine2.component_config(raw)


def test_acceptance_replays_dumps_of_one_target_only():
    # RX-1445: the reference holds one target's embedding and head, so another target's dump is refused.
    from types import SimpleNamespace

    from tools.dspine2.accept import require_same_target

    torch.manual_seed(5)
    embed, head = (torch.randn(6, 4).to(torch.bfloat16) for _ in range(2))
    held = SimpleNamespace(embed=embed, head=head)
    require_same_target(held, embed.clone(), head.clone(), "second")
    for name, tables in (("embedding", (embed + 1, head)), ("output head", (embed, head + 1)), ("output head", (embed, head[:3]))):
        with pytest.raises(ValueError, match=f"second: its {name} is not the first dump's"):
            require_same_target(held, *tables, "second")


def test_a_row_fold_scales_each_output_row_by_its_own_scale_and_rounds_once():
    torch.manual_seed(7)
    weight = torch.randn(5, 9).to(torch.bfloat16)
    scale = torch.randn(5).to(torch.bfloat16)
    folded = dspine2._fold_rows(weight, scale)
    assert folded.dtype == torch.bfloat16 and folded.shape == (5, 9)
    expected = bf16_from_float64(weight.double() * scale.double()[:, None])
    assert torch.equal(folded.view(torch.int16), expected.view(torch.int16))
    # Rows, not columns: element (2, 3) takes row 2's scale.
    assert folded[2, 3].item() == bf16_from_float64(weight[2, 3].double() * scale[2].double()).item()
