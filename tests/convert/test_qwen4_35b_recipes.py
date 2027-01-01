"""Qwen4-35B-A3B conversion (docs/maintainer/qwen4_35b_a3b-design.md §6): the two RadixArk recipes are Qwen3.8-Flash-Next's
recipes A and B (the same mathematics at other widths) with 16-bit expert activations by default; Qwen4's
`Qwen4MoeForConditionalGeneration` config becomes the `Qwen4MoeForCausalLM` artifact architecture (read by the Qwen4
implementation); and Qwen4's official
layout supplies the tokenizer resources from tokenizer-compat/."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools.convert import qwen4, qwen4_gguf
from tools.convert.methods import cast_direct, grouped_absmax, grouped_mse, nvfp4_mse
from tools.convert.model import Parameter
from tools.convert.official_recipes import (
    Q8,
    qwen3_8_flash_next_nvfp4,
    qwen3_8_flash_next_nvfp4_dense8,
    qwen4_35b_a3b_fp8,
    qwen4_35b_a3b_nvfp4,
    qwen4_35b_a3b_nvfp4_dense8,
)
from tools.convert.qwen4 import (
    QWEN4_COMPAT_RESOURCES,
    Fp8ExpertBankSource,
    import_fp8_expert_bank,
    qwen4_resource_overrides,
    text_config,
)
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source

from .test_flash_next_recipes import BANK, DENSE8, DRAFTER_EXPERTS, DRAFTER_KEPT, DRAFTER_Q8, KEPT, _model


def _qwen4_model(ngram_format: str = "fp8_e4m3fn"):
    model = _model()
    model.config["architectures"] = ["Qwen4MoeForCausalLM"]  # the 35B's own artifact architecture
    model.config["model_type"]    = "qwen4_moe_text"
    model.config["ngram_table"] = {"format": ngram_format}
    return model


def _selections(recipe_function, model) -> dict:
    recipe = Recipe(model)
    recipe_function(model, recipe, {})
    return {name: [(s.format, s.layout, s.method) for s in chosen] for name, chosen in recipe.selections.items()}


@pytest.mark.parametrize(
    ("qwen4_recipe", "flash_next_recipe"),
    [(qwen4_35b_a3b_nvfp4, qwen3_8_flash_next_nvfp4), (qwen4_35b_a3b_nvfp4_dense8, qwen3_8_flash_next_nvfp4_dense8)],
)
def test_radix_recipes_are_flash_next_recipes_with_a16_expert_activations(qwen4_recipe, flash_next_recipe) -> None:
    model = _qwen4_model()
    assert _selections(qwen4_recipe, model) == _selections(flash_next_recipe, _qwen4_model())
    # The banks keep their activation scales (4-bit activations permitted) but run 16-bit by default.
    assert model.config["expert_a4_activations"] == "optional"


@pytest.mark.parametrize("qwen4_recipe", [qwen4_35b_a3b_nvfp4, qwen4_35b_a3b_nvfp4_dense8])
def test_radix_recipes_store_the_bundled_dflash2_mlp_as_nvfp4(qwen4_recipe) -> None:
    """The bundled drafter as Inkling 2 Mini's recommended companion: the MLP (gate/up and down) NVFP4 at 16-bit
    activations, the attention projections Q8."""
    model = _qwen4_model()
    model.components["dflash2"] = {"config": {"num_hidden_layers": 1}}
    for name in ("attention/key", "attention/value", "attention/context_key", "attention/context_value",
                 "attention/output", "mlp/gate", "mlp/up", "mlp/down"):
        name   = "dflash2/layers/0/" + name
        source = array_source(torch.ones((128, 64), dtype=torch.bfloat16), name)
        model.add(Parameter(name, (128, 64), source, source_factory=lambda store, fmt, _source=source: _source,
                            inputs=("input",)))
    recipe = Recipe(model)
    qwen4_recipe(model, recipe, {})
    for role in ("gate", "up", "down"):
        selection = recipe.selections[f"dflash2/layers/0/mlp/{role}"][0]
        assert (selection.format, selection.method) == ("nvfp4", nvfp4_mse)
        assert recipe.policies[(f"dflash2/layers/0/mlp/{role}", "input")] == "A16Only"
    output = recipe.selections["dflash2/layers/0/attention/output"][0]
    assert (output.format, output.method) == (Q8, grouped_absmax)


@pytest.mark.parametrize("qwen4_recipe", [qwen4_35b_a3b_nvfp4, qwen4_35b_a3b_nvfp4_dense8])
def test_radix_recipes_bind_only_the_checkpoints_fp8_table(qwen4_recipe) -> None:
    model = _qwen4_model("bf16")
    with pytest.raises(ValueError, match="FP8 n-gram table"):
        qwen4_recipe(model, Recipe(model), {})


def _qwen4_fp8_model(ngram_format: str = "fp8_e4m3fn"):
    model = _qwen4_model(ngram_format)
    del model.parameters[BANK]
    bank = Fp8ExpertBankSource((2, 128, 128), BANK, None, "experts.")
    model.add(Parameter(BANK, (2, 128, 128), bank, inputs=("input",)))
    return model


def test_fp8_recipe_keeps_the_block_fp8_banks_and_every_bf16_tensor() -> None:
    """Qwen/Qwen4-35B-A3B-FP8 bit-exact: the experts as fp8_e4m3fn_b128 records, every main tensor as stored (BF16);
    only the drafters are re-quantized, the MTP experts q4_g64_fp16 with MSE scales (the RadixArk 35B artifacts'
    drafter) and its projections Q8."""
    model  = _qwen4_fp8_model()
    recipe = Recipe(model)
    qwen4_35b_a3b_fp8(model, recipe, {})
    bank = recipe.selections[BANK]
    assert [(s.format, s.layout, s.method) for s in bank] == [
        ("fp8_e4m3fn_b128", "fp8_expert_b128_v1", import_fp8_expert_bank)]
    for name in (*DENSE8, *KEPT, *DRAFTER_KEPT):
        assert [(s.format, s.method) for s in recipe.selections[name]] == [("bf16", cast_direct)], name
    for name in DRAFTER_Q8:
        assert [(s.format, s.method) for s in recipe.selections[name]] == [(Q8, grouped_absmax)], name
    for name in DRAFTER_EXPERTS:
        assert [(s.format, s.method) for s in recipe.selections[name]] == [("q4_g64_fp16", grouped_mse)], name
    assert "expert_a4_activations" not in model.config  # exact A16: the banks have no activation scales


def test_fp8_recipe_refuses_other_banks_tables_and_models() -> None:
    model = _qwen4_model()  # NVFP4 bank
    with pytest.raises(ValueError, match="block-FP8"):
        qwen4_35b_a3b_fp8(model, Recipe(model), {})
    model = _qwen4_fp8_model("bf16")
    with pytest.raises(ValueError, match="FP8 n-gram table"):
        qwen4_35b_a3b_fp8(model, Recipe(model), {})
    model = _qwen4_fp8_model()
    model.config["architectures"] = ["Qwen4ExpForCausalLM"]  # Flash-Next takes qwen3_8_flash_next_fp8
    with pytest.raises(ValueError, match="Qwen4MoeForCausalLM"):
        qwen4_35b_a3b_fp8(model, Recipe(model), {})


def test_fp8_recipe_stores_the_bundled_dflash2_mlp_as_nvfp4() -> None:
    model = _qwen4_fp8_model()
    model.components["dflash2"] = {"config": {"num_hidden_layers": 1}}
    for name in ("attention/key", "attention/value", "attention/context_key", "attention/context_value",
                 "attention/output", "mlp/gate", "mlp/up", "mlp/down"):
        name   = "dflash2/layers/0/" + name
        source = array_source(torch.ones((128, 64), dtype=torch.bfloat16), name)
        model.add(Parameter(name, (128, 64), source, source_factory=lambda store, fmt, _source=source: _source,
                            inputs=("input",)))
    recipe = Recipe(model)
    qwen4_35b_a3b_fp8(model, recipe, {})
    for role in ("gate", "up", "down"):
        selection = recipe.selections[f"dflash2/layers/0/mlp/{role}"][0]
        assert (selection.format, selection.method) == ("nvfp4", nvfp4_mse)
    output = recipe.selections["dflash2/layers/0/attention/output"][0]
    assert (output.format, output.method) == (Q8, grouped_absmax)


def _write_compat(root: Path) -> None:
    compat = root / "tokenizer-compat"
    compat.mkdir()
    for role in QWEN4_COMPAT_RESOURCES:
        (compat / role).write_text("{}" if role.endswith(".json") else "template", encoding="utf-8")


def test_qwen4_layout_takes_its_tokenizer_resources_from_tokenizer_compat(tmp_path) -> None:
    _write_compat(tmp_path)
    overrides = qwen4_resource_overrides(tmp_path, None)
    assert overrides == {role: tmp_path / "tokenizer-compat" / role for role in QWEN4_COMPAT_RESOURCES}
    # An explicit override wins over the compat default.
    mine = tmp_path / "mine.jinja"
    assert qwen4_resource_overrides(tmp_path, {"chat_template.jinja": mine})["chat_template.jinja"] == mine


def test_a_root_tokenizer_keeps_the_root_resources(tmp_path) -> None:
    _write_compat(tmp_path)
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert qwen4_resource_overrides(tmp_path, None) == {}


class _Asked(Exception):
    """Ends a build at its resources."""


def _asked_video_processor(monkeypatch, module, build) -> str:
    """The processor_class a build with vision asks its checkpoint's video_preprocessor_config.json for."""
    asked = []

    def load_resources(root, *, video_processor_class, **_):
        asked.append(video_processor_class)
        raise _Asked

    monkeypatch.setattr(module, "vision_config", lambda base, text: {})
    monkeypatch.setattr(module, "load_resources", load_resources)
    with pytest.raises(_Asked):
        build()
    return asked[0]


@pytest.mark.parametrize(
    ("architecture", "processor"),
    # As the releases' own files name it: Qwen3.8-Flash-Next's processor is the Qwen3-VL one.
    [("Qwen4ExpForCausalLM", "Qwen3VLProcessor"), ("Qwen4MoeForCausalLM", "Qwen4VLProcessor")],
)
def test_a_vision_conversion_asks_for_its_own_checkpoints_video_processor(monkeypatch, tmp_path, architecture, processor):
    config = {"architectures": [architecture], "ple_layer_ids": [1], "vocab_size": 2}
    monkeypatch.setattr(qwen4, "text_config", lambda base, mtp: dict(config))
    monkeypatch.setattr(qwen4, "_check_ngram_buffers", lambda *_: 100)
    monkeypatch.setattr(qwen4, "NgramTable", lambda *_, p12=False: SimpleNamespace(
        volume_format="fp8_e4m3fn", nvfp4=False, width=160, row_bytes=160))
    base = SimpleNamespace(root=tmp_path, config={})
    assert _asked_video_processor(
        monkeypatch, qwen4, lambda: qwen4.build_model(base, components=("text", "vision"))) == processor


def test_a_gguf_vision_import_asks_for_flash_nexts_video_processor(monkeypatch, tmp_path):
    config = {"architectures": ["Qwen4ExpForCausalLM"], "vocab_size": 2, "ple_embed_dim": 160, "ngram_size": 2,
              "heads_per_ngram": 1}
    monkeypatch.setattr(qwen4, "text_config", lambda base, mtp: dict(config))
    monkeypatch.setattr(qwen4_gguf, "_metadata_checks", lambda *_: None)
    monkeypatch.setattr(qwen4_gguf, "_mmproj_checks", lambda *_: None)
    table = SimpleNamespace(ggml_type=8, row_elems=160, rows=100, row_bytes=170)
    store = SimpleNamespace(path=tmp_path / "x.gguf", metadata={}, tensor=lambda name: table)
    base = SimpleNamespace(root=tmp_path, config={})
    assert _asked_video_processor(monkeypatch, qwen4_gguf, lambda: qwen4_gguf.build_model(
        base, store, components=("text", "vision"), mmproj=object())) == "Qwen3VLProcessor"


def _qwen4_35b_config() -> dict:
    """The text keys the adapter reads, as Qwen/Qwen4-35B-A3B's config.json gives them."""
    layers = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "hidden_act": "silu", "attention_bias": False, "mamba_ssm_dtype": "float32", "tie_word_embeddings": False,
            "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 40, "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-6, "layer_types": layers, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "partial_rotary_factor": 0.25,
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
                                "rope_theta": 10000000, "rope_type": "default"},
            "linear_num_key_heads": 16, "linear_key_head_dim": 128, "linear_num_value_heads": 32,
            "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "hc_count": 4, "hc_lowrank": 256,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_budget": 2048,
            "indexer_compress_ratio": 4, "ple_layer_ids": [2], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128, "eos_token_id": 248044,
            "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
            "mtp": {"layer_types": ["full_attention"], "num_hidden_layers": 1},
        },
    }


@pytest.mark.parametrize("name", ["indexed_attention", "qwen_sparse_attention"])
def test_the_other_names_of_the_attention_layer_are_read_as_full_attention(name) -> None:
    # IC-D187: transformers saves the attention layers of this family as `indexed_attention`, the MTP block's included.
    source = _qwen4_35b_config()
    text = source["text_config"]
    text["layer_types"] = [name if kind == "full_attention" else kind for kind in text["layer_types"]]
    text["mtp"]["layer_types"] = [name]
    assert text_config(source, mtp=True) == text_config(_qwen4_35b_config(), mtp=True)
    text["mtp"]["layer_types"] = ["linear_attention"]
    with pytest.raises(ValueError, match="MTP block"):
        text_config(source, mtp=True)


def test_qwen4_moe_config_keeps_its_architecture_with_its_own_geometry() -> None:
    config = text_config(_qwen4_35b_config(), mtp=True)
    assert config["architectures"] == ["Qwen4MoeForCausalLM"]
    assert config["model_type"] == "qwen4_moe_text"
    expected = {"hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
                "linear_num_value_heads": 32, "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                "hc_lowrank": 256, "ngram_vocab_size_base": 10000000, "make_ngram_vocab_size_divisible_by": 512,
                "split_ngram_parts": 128, "seed": 1234, "norm_topk_prob": True}
    assert {key: config[key] for key in expected} == expected


_TARGET_35B = {"architectures": ["Qwen4MoeForCausalLM"], "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 40}


def _radix_dflash2() -> dict:
    """RadixArk/Qwen4-35B-A3B-Dflash2's config.json (the keys the converter reads or checks)."""
    return {
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_act": "silu", "attention_bias": False,
        "is_causal": True, "hidden_size": 2048, "vocab_size": 248320, "num_target_layers": None,
        "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
        "num_hidden_layers": 5, "max_position_embeddings": 1048576, "rms_norm_eps": 1e-6,
        "layer_types": ["sliding_attention"] * 5, "sliding_window": 2048, "use_sliding_window": True,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}, "block_size": 8, "use_gemma_norm": False,
        "attention_sink_bias": False, "has_embed_tokens": False, "final_logit_softcapping": None,
        "dflash_config": {
            "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "num_target_layers": None,
            "mask_token_id": 248077, "attention_mode": "gqa", "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_rank": 256, "selector_top_k": 16, "output_multiplier": 1.0, "final_logit_softcapping": None,
            "projector_type": None, "attention_sink_bias": False, "attention_value_scale": None,
        },
    }


def test_dflash2_companion_geometry_the_engine_cannot_instantiate_is_refused_early() -> None:
    """RX-1155, RX-1362: tap order, mixer-input boundaries and the fused drafter's fixed widths."""
    from tools.convert.qwen4 import dflash2_config

    def convert(edit=None, target=_TARGET_35B):
        raw = _radix_dflash2()
        if edit:
            edit(raw, raw["dflash_config"])
        return dflash2_config(raw, target)

    convert()  # the published drafter
    cases = (
        (lambda raw, d: d.update(target_layer_ids=[35, 31, 27, 23, 19]), "ascending"),  # reversed: never reordered
        (lambda raw, d: d.update(target_layer_ids=[19, 23, 23, 31, 35]), "target_layer_ids"),
        (lambda raw, d: d.update(target_layer_ids=[19, 23, 27, 31, 39]), "next layer"),  # no layer after the final one
        (lambda raw, d: d.update(selector_top_k=8), "selector_top_k"),
        (lambda raw, d: d.update(conv_group_size=8), "conv_group_size"),
        (lambda raw, d: raw.update(rms_norm_eps=1e-5), "rms_norm_eps"),
    )
    for edit, message in cases:
        with pytest.raises(ValueError, match=message):
            convert(edit)
    # A tap whose next layer carries the PLE injection (layer 24 of a target whose PLE layer id is 26).
    with pytest.raises(ValueError, match="PLE"):
        convert(lambda raw, d: d.update(target_layer_ids=[19, 24, 27, 31, 35]), _TARGET_35B | {"ple_layer_ids": [26]})


def test_radix_dflash2_is_a_causal_qwen4_drafter() -> None:
    from tools.convert.qwen4 import dflash2_config

    config = dflash2_config(_radix_dflash2(), _TARGET_35B)
    assert config["causal"] is True
    assert config["dflash_config"]["target_layer_ids"] == [19, 23, 27, 31, 35]
    assert (config["num_attention_heads"], config["num_key_value_heads"], config["intermediate_size"]) == (16, 2, 6144)
    # Its tap is the hyper-connection mix of the next layer (measured acceptance); Flash-Next's drafters keep the stream
    # mean, so a Qwen4 target records none.
    assert config["feature_tap"] == "mixer_input"
    assert "feature_tap" not in dflash2_config(_radix_dflash2(), _TARGET_35B | {"architectures": ["Qwen4ExpForCausalLM"]})
    # The bidirectional form (incoai's Flash-Next drafter) records nothing: its published companion has no key.
    bidirectional = _radix_dflash2() | {"is_causal": False, "num_target_layers": 40}
    assert "causal" not in dflash2_config(bidirectional, _TARGET_35B)


@pytest.mark.parametrize(
    ("scope", "key", "value"),
    [("draft", "attention_sink_bias", True), ("draft", "projector_type", "mlp"), ("draft", "attention_value_scale", 2.0),
     ("draft", "attention_mode", "mha"), ("raw", "use_gemma_norm", True), ("raw", "has_embed_tokens", True),
     ("draft", "block_size", 16), ("raw", "is_causal", 1)],
)
def test_dflash2_options_the_drafter_does_not_implement_are_refused(scope, key, value) -> None:
    from tools.convert.qwen4 import dflash2_config

    raw = _radix_dflash2()
    (raw if scope == "raw" else raw["dflash_config"])[key] = value
    with pytest.raises(ValueError):
        dflash2_config(raw, _TARGET_35B)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda t: t.update(eos_token_id=248320), "outside the vocabulary"),
        (lambda t: t["rope_parameters"].update(mrope_section=[0, 32, 0]), "interleaved axis ranges"),
        (lambda t: t["rope_parameters"].update(mrope_section=[11, 10, 11]), "interleaved axis ranges"),
        (lambda t: t.update(partial_rotary_factor=1.5) or t["rope_parameters"].update(partial_rotary_factor=1.5), "disagree"),
    ],
)
def test_qwen4_config_values_the_runtime_would_refuse_are_refused_at_conversion(edit, match) -> None:
    source = _qwen4_35b_config()
    edit(source["text_config"])
    with pytest.raises(ValueError, match=match):
        text_config(source, mtp=True)
    last = _qwen4_35b_config()
    last["text_config"]["eos_token_id"] = 248319  # the last token of the vocabulary is valid
    assert text_config(last, mtp=True)["eos_token_id"] == 248319
