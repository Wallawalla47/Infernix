"""M0 tools of the Flash-Next design: the source-fact inspector, the A4 reference quantizer and the FP64
reference's MXFP8 weight decoding."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from tools.flash_next import reference
from tools.flash_next.a4_reference import a4_dequantize, a4_quantize, modelopt_rule, synthetic_activations
from tools.flash_next.inspect_checkpoint import inspect, tensor_class
from tools.flash_next.reference import Weights


def _checkpoint(tmp_path):
    t = {}
    prefix = "model.language_model.layers.0.mlp.experts."
    for e in range(3):
        for role in ("gate", "up", "down"):
            leaf = f"{prefix}{e}.{role}_proj"
            t[leaf + ".weight"] = torch.zeros(32, 32, dtype=torch.uint8)
            t[leaf + ".weight_scale"] = torch.zeros(32, 4, dtype=torch.uint8).view(torch.float8_e4m3fn)
            t[leaf + ".weight_scale_2"] = torch.tensor([0.25 if e == 0 else 1 / 3], dtype=torch.float32)
            t[leaf + ".input_scale"] = torch.tensor([0.02 if (e == 2 and role == "up") else 0.01], dtype=torch.float32)
    for e in range(2):
        for role in ("gate", "up", "down"):
            leaf = f"mtp.layers.0.mlp.experts.{e}.{role}_proj"
            t[leaf + ".weight"] = torch.zeros(128, 128, dtype=torch.uint8).view(torch.float8_e4m3fn)
            t[leaf + ".weight_scale_inv"] = torch.ones(1, 1)
    for s in range(2):
        t[f"model.language_model.ple.ngram_embedding.shard_{s}.weight"] = torch.zeros(8, 16, dtype=torch.uint8).view(torch.float8_e4m3fn)
        t[f"model.language_model.ple.ngram_embedding.shard_{s}.weight_scale"] = torch.ones((), dtype=torch.bfloat16)
    t["model.language_model.embed_tokens.weight"] = torch.zeros(10, 64, dtype=torch.bfloat16)
    save_file(t, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(
        {"architectures": ["Qwen4ExpForCausalLM"], "text_config": {"num_experts": 3, "hidden_size": 64}}))
    (tmp_path / "hf_quant_config.json").write_text(json.dumps(
        {"quantization": {"quant_algo": "NVFP4", "group_size": 16, "exclude_modules": ["lm_head"]}}))


def test_inspector_records_the_m0_source_facts(tmp_path):
    _checkpoint(tmp_path)
    facts = inspect(tmp_path / "model.safetensors")
    assert facts["model"]["num_experts"] == 3 and facts["model"]["architectures"] == ["Qwen4ExpForCausalLM"]
    assert facts["quantization"]["quantization"]["quant_algo"] == "NVFP4"
    bank = facts["expert_banks"]["model.language_model.layers.0.mlp.experts"]
    assert bank["experts"] == 3 and bank["expert_ids_contiguous"]
    assert bank["weight_scale_2"]["scalar_fp32_matrices"] == 9
    assert bank["weight_scale_2"]["powers_of_two"] == 3
    assert bank["gate_up_input_scale"]["equal_words"] == 2
    assert bank["gate_up_input_scale"]["different"] == 1
    assert bank["gate_up_input_scale"]["examples"][0]["expert"] == 2
    mtp = facts["expert_banks"]["mtp.layers.0.mlp.experts"]
    assert mtp["dtypes"] == {"weight": ["F8_E4M3"], "weight_scale_inv": ["F32"]}
    assert "input_scale" not in mtp  # weight-only FP8: the drafter's activations stay BF16
    ngram = facts["ngram"]["model.language_model.ple.ngram_embedding.shard_*.weight"]
    assert ngram["count"] == 2 and ngram["dtypes"] == ["F8_E4M3"]


def test_tensor_class_hides_indices():
    assert tensor_class("model.layers.12.mlp.experts.300.up_proj.weight") == "model.layers.*.mlp.experts.*.up_proj.weight"
    assert tensor_class("a.ngram.shard_17.weight") == "a.ngram.shard_*.weight"


def _bf16(values):
    return torch.tensor(values, dtype=torch.float32).to(torch.bfloat16)


def test_a4_rounds_ties_to_even_and_saturates():
    # g = 1/2688 and amax = 6 give s = e4m3(6 / (6 g)) = 448, d = 448 g = 1/6.
    g = torch.tensor(1 / 2688, dtype=torch.float32).item()
    c2, s = a4_quantize(_bf16([6.0] + [0.0] * 15), g)
    assert int(s) == 0x7E and c2[0] == 12
    # With g = 2^-10 and amax = 6 * 224 g, s = 224 and d = 224 g = 7/32: every tie value t * d is
    # exact in BF16, so each element divides to exactly the tie.
    g = 2.0**-10
    d = 224 * g
    ties = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    expect = [0, 2, 2, 4, 4, 8, 8]  # doubled E2M1, ties to even
    v = [6 * d] + [t * d for t in ties] + [-t * d for t in ties] + [0.0]
    c2, s = a4_quantize(_bf16(v), g)
    assert float(s.view(torch.float8_e4m3fn).float()) * g == d
    assert c2[0] == 12
    assert c2[1:8].tolist() == expect and c2[8:15].tolist() == [-e for e in expect]


def test_a4_zero_scale_block_is_zero():
    c2, s = a4_quantize(_bf16([1e-30] * 16), 0.05)
    assert int(s) == 0 and not c2.any()


def test_a4_agrees_with_modelopt_outside_its_scale_guard():
    for _, v, g in synthetic_activations(seed=5):
        v = v[:32]
        c2, s = a4_quantize(v, g)
        ours = a4_dequantize(c2, s, g).reshape(*v.shape[:-1], -1, 16)
        theirs, guard = modelopt_rule(v, g)
        theirs = theirs.reshape(ours.shape)
        same = ((ours == theirs) | ((ours == 0) & (theirs == 0))).all(dim=-1)
        assert bool((same | guard).all())


def _mxfp8_checkpoint(tmp_path, exponents):
    codes = torch.arange(128, dtype=torch.uint8).reshape(2, 64)  # every positive E4M3FN code
    codes[1, 63] = 0x7E  # but NaN (0x7F)
    codes[1] |= 0x80  # the second row negated
    save_file({"a.weight": codes.view(torch.float8_e4m3fn), "a.weight_scale": exponents}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {}}))
    return Weights(tmp_path / "model.safetensors"), codes


def test_reference_reads_the_other_names_of_the_attention_layer_as_attention(monkeypatch):
    # IC-D187: an unknown name counts as linear attention, so `indexed_attention` ran the wrong mixer in the oracle.
    class Weights:
        def __init__(self, root):
            self.config = {"rms_norm_eps": 1e-6, "hc_count": 4, "hidden_size": 8, "head_dim": 8, "eos_token_id": 1,
                           "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
                           "layer_types": ["full_attention", "indexed_attention", "qwen_sparse_attention",
                                           "linear_attention"]}

    monkeypatch.setattr(reference, "Weights", Weights)
    monkeypatch.setattr(reference, "Experts", lambda *args, **kwargs: None)
    assert reference.Reference("unused").layer_types == ["full", "full", "full", "linear"]


def test_reference_decodes_mxfp8_matrices_exactly(tmp_path):
    exponents = torch.tensor([[0, 127], [131, 254]], dtype=torch.uint8)
    weights, codes = _mxfp8_checkpoint(tmp_path, exponents)
    value = codes.view(torch.float8_e4m3fn).to(torch.float64)
    scale = torch.tensor([[2.0**-127, 1.0], [16.0, 2.0**127]], dtype=torch.float64).repeat_interleave(32, dim=-1)
    assert torch.equal(weights.get("a.weight"), value * scale)


def test_reference_refuses_a_nan_mxfp8_scale(tmp_path):
    weights, _ = _mxfp8_checkpoint(tmp_path, torch.tensor([[127, 255], [127, 127]], dtype=torch.uint8))
    with pytest.raises(ValueError, match="NaN UE8M0"):
        weights.get("a.weight")


def test_summary_survives_a_group_that_mixes_missing_and_present_scale_ranges():
    # RX-574
    from tools.flash_next.inspect_checkpoint import _summary

    def bank(low, high):
        stats = {"scalar_fp32_matrices": 3, "non_scalar_or_non_fp32": {}, "min": low, "max": high, "powers_of_two": 0}
        return {"experts": 3, "dtypes": {"weight_scale_2": ["float32"]}, "weight_scale_2": stats}

    facts = {"path": "p", "tensors": 1, "bytes": 1, "quantization": {"source": "x"}, "ngram": {}, "classes": [],
             "expert_banks": {"layers.0.mlp.experts": bank(None, None), "layers.1.mlp.experts": bank(0.25, 1.0)}}
    text = _summary(facts)
    assert "range [0.25, 1.0]" in text and "1 of 2 banks have no range" in text


def test_logit_comparison_refuses_nonfinite_values_and_damaged_files(tmp_path):
    # RX-573, RX-621
    import numpy as np
    from tools.flash_next import compare_logits as cl

    good = np.arange(8, dtype=np.float32)
    bad = good.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        cl.compare(good.astype(np.float64), bad)
    path = tmp_path / "logits.bin"
    path.write_bytes(good.tobytes())
    assert cl.read_raw(path, np.float32, 8).tolist() == good.tolist()
    path.write_bytes(good.tobytes() + b"\x00")  # a stray byte after the last whole float
    with pytest.raises(ValueError, match="expected"):
        cl.read_raw(path, np.float32, 8)
    with pytest.raises(ValueError, match="multiple"):
        cl.read_raw(path, np.float32)


def test_block_errors_keep_full_precision():
    # DR-562: 1.000002 against 1 is a nonzero error, not exact agreement.
    from tools.flash_next.block_check import relative

    got = torch.tensor([[1.000002]], dtype=torch.float64)
    assert relative(got, torch.ones(1, 1, dtype=torch.float64))[0] == pytest.approx(2e-6, rel=1e-3)


def test_a4_refuses_scales_that_are_not_scales():
    # DR-563
    v = torch.ones(1, 16, dtype=torch.bfloat16)
    for g in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            a4_quantize(v, g)
        with pytest.raises(ValueError, match="finite and positive"):
            modelopt_rule(v, g)
    assert a4_quantize(v, 0.01)[0].shape == v.shape


def test_strata_comparison_needs_complete_distinct_top_k_and_survives_underflow():
    # RX-599, RX-600, DR-310, DR-490
    import numpy as np
    from tools.flash_next.strata_compare import compare

    ids = [5, 1, 0]
    logits = np.array([[0.0, -1000.0], [0.0, -1000.0]], np.float32)  # two positions over a 2-token vocabulary

    def row(pos, target, topk, top=0):
        return {"pos": pos, "target": target, "logprob": -0.0, "top": top, "topk": topk}

    identical = [row(0, 1, [(0, 0.0), (1, -1000.0)]), row(1, 0, [(0, 0.0), (1, -1000.0)])]
    result = compare(ids, logits, identical)
    assert np.isfinite(result["kl_mean"]) and result["kl_mean"] == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="no top-k"):
        compare(ids, logits, [row(0, 1, []), row(1, 0, [(0, 0.0)])])
    with pytest.raises(ValueError, match="repeated"):
        compare(ids, logits, [row(0, 1, [(0, -0.5), (0, -0.5)]), row(1, 0, [(0, 0.0)])])
    with pytest.raises(ValueError, match="targets at 0"):  # only the first of two target positions scored
        compare(ids, logits, identical[:1])


def test_inspection_reports_text_geometry_and_never_overwrites_its_checkpoint(tmp_path):
    # DR-799, DR-798
    _checkpoint(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(
        {"architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4_exp", "hidden_size": 1, "vocab_size": 1,
         "text_config": {"model_type": "qwen4_exp_text", "hidden_size": 64, "vocab_size": 10, "num_experts": 3}}))
    facts = inspect(tmp_path / "model.safetensors")
    assert facts["model"]["hidden_size"] == 64 and facts["model"]["vocab_size"] == 10
    assert facts["model"]["model_type"] == "qwen4_exp" and facts["model"]["text_model_type"] == "qwen4_exp_text"
    from tools.flash_next.inspect_checkpoint import main
    for target in (tmp_path / "model.safetensors", tmp_path / "config.json"):
        before = target.read_bytes()
        with pytest.raises(SystemExit, match="would overwrite"):
            main([str(tmp_path / "model.safetensors"), "--json", str(target)])
        assert target.read_bytes() == before
    report = tmp_path / "facts.json"
    assert main([str(tmp_path / "model.safetensors"), "--json", str(report)]) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["model"]["hidden_size"] == 64


def test_fp64_reference_output_may_not_be_its_token_windows(tmp_path, monkeypatch):
    # DR-489
    import sys
    from tools.flash_next import fp64_kl_reference as fk

    tokens = tmp_path / "windows.json"
    tokens.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["fk", "--model", str(tmp_path), "--tokens", str(tokens), "--out", str(tokens)])
    with pytest.raises(SystemExit, match="would overwrite"):
        fk.main()
    assert tokens.read_text(encoding="utf-8") == "{}"


def test_fp64_reference_records_the_save_tokens_vocabulary():
    # RX-1255: the header is version 2 and carries the vocabulary the windows were tokenized under; a --save-tokens
    # file without one (an older perplexity) is refused before the oracle runs.
    import struct
    from tools.flash_next import fp64_kl_reference as fk

    saved = {"corpus_id": "c", "mode": "m", "context": 128, "stride": 128, "vocabulary": "0123456789abcdef"}
    out = bytes(fk.header(saved))
    assert out[:8] == b"NINFTOPK" and struct.unpack_from("<I", out, 8)[0] == 2
    assert out.endswith(struct.pack("<I", 16) + b"0123456789abcdef")
    with pytest.raises(SystemExit, match="no vocabulary"):
        fk.header({k: v for k, v in saved.items() if k != "vocabulary"})


def test_equal_zero_residuals_are_exact_agreement_not_nan(tmp_path):
    # DR-921
    import numpy as np
    from tools.flash_next import compare_logits as cl

    reference = {"layer_residuals": np.zeros((1, 2, 4), np.float32), "routed": np.zeros((1, 2, 1), np.int32)}
    path = tmp_path / "res.bin"
    path.write_bytes(np.zeros(8, np.uint16).tobytes())
    rows = cl.compare_blocks(reference, path, None)
    assert rows[0]["residual_rel_error"] == [0.0, 0.0]
    json.dumps(rows, allow_nan=False)
    path.write_bytes(np.array([0, 0, 0, 0, 0x3F80, 0, 0, 0], np.uint16).tobytes())  # position 1 differs from a zero reference
    assert cl.compare_blocks(reference, path, None)[0]["residual_rel_error"] == [0.0, None]
