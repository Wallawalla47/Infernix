"""Recipe mistral5_nano end to end on a tiny consolidated checkpoint (tools/convert/mistral5.py, python -m
tools.convert): every stored word bound as the checkpoint holds it, the MXFP4 experts exact, each projection's Use
declaring the design's load-time forms (§6.1-6.3) with the scaled matrices' BF16 scale planes, and the tokenizer
resource."""

from __future__ import annotations

import copy
import json
from math import prod
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.codecs.mxfp4_expert import decode_mxfp4_expert_bank_words
from tools.artifact.reader import Artifact
from tools.convert.__main__ import main
from tools.artifact.codecs.mxfp4_expert import decode_mxfp4
from tools.convert.mistral5 import (expert_shape, mtp_entries, mxfp4_matrix_values, text_entries, validate_params,
                                     vision_entries)
from tools.convert.sources.safetensors import SafetensorsSource

FIXTURE = Path(__file__).parents[1] / "fixtures" / "mistral5" / "params.json"
PATTERN = "M-*EME"  # GDP + dense FFN, sparse MQA + MoE, GDP + MoE


def _params(pattern=PATTERN) -> dict:
    p = copy.deepcopy(json.loads(FIXTURE.read_text(encoding="utf-8")))
    p.update(dim=64, head_dim=32, hidden_dim=128, n_heads=2, vocab_size=64, hybrid_layer_pattern=pattern,
             n_layers=len(pattern))
    p["dsa"].update(n_heads=2, head_dim=32, sharing=",".join("full" if c == "*" else "off" for c in pattern))
    # The latent width is a whole q2_g64_fp16 group: the MTP experts' drafting form needs K in groups of 64.
    p["moe"].update(num_experts=4, num_experts_per_tok=2, expert_hidden_dim=64, expert_latent_dim=64)
    p["gdp"].update(n_qk_heads=2, n_v_heads=2, qk_head_dim=32, v_head_dim=32)
    p["mtp"]["dsa"].update(n_heads=2, head_dim=32)
    p["vision_encoder"].update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2)
    validate_params(p)
    return p


def _checkpoint(root: Path, *, scale=None, pattern=PATTERN) -> dict:
    params = _params(pattern)
    g = torch.Generator().manual_seed(11)
    tensors = {}
    entries = text_entries(params)[0] + mtp_entries(params)[0] + vision_entries(params)[0]
    for entry in entries:
        dtype = torch.float32 if entry.dtype == "F32" else torch.bfloat16
        tensors[entry.tensor] = torch.randn(entry.stored or entry.shape, generator=g).to(dtype)
        if entry.qscale:
            exponents = torch.randint(-9, -5, (entry.shape[0], entry.shape[1] // 32), generator=g)
            tensors[entry.qscale] = torch.ldexp(torch.ones(exponents.shape), exponents).to(torch.float32)
    e, h, i = expert_shape(params)
    banks = [f"layers.{b.ffn_position}.experts." for b in validate_params(params) if b.ffn == "moe"]
    for bank in banks + ["mtp_layers.0.experts."]:
        for expert in range(e):
            for matrix, rows, k in (("w1", i, h), ("w2", h, i)):
                prefix = f"{bank}{expert}.{matrix}."
                tensors[prefix + "weight"] = torch.randint(0, 256, (rows, k // 2), generator=g, dtype=torch.uint8)
                tensors[prefix + "weight_scale"] = torch.randint(110, 125, (rows, k // 32), generator=g,
                                                                 dtype=torch.uint8)
    if scale is not None:
        scale(tensors)
    root.mkdir()
    shard = "consolidated-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard))
    index = {"metadata": {}, "weight_map": {name: shard for name in tensors}}
    (root / "consolidated.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    (root / "params.json").write_text(json.dumps(params), encoding="utf-8")
    tekken = {"config": {"pattern": "", "default_vocab_size": 64, "default_num_special_tokens": 8, "version": "v15"},
              "vocab": [], "special_tokens": []}
    (root / "tekken.json").write_text(json.dumps(tekken), encoding="utf-8")
    return tensors


def _bound(artifact: Artifact, binding: dict) -> bytes:
    if "object" in binding:
        return artifact.read_object(binding["object"])
    parts = []
    for part in binding["parts"]:
        obj = artifact.object(part["object"])
        width = len(artifact.read_object(obj.id)) // prod(obj.shape)
        first, last = part["range"]
        parts.append(artifact.read_object(obj.id)[first * width:last * width])
    return b"".join(parts)


def _words(tensor: torch.Tensor) -> bytes:
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def _convert(tmp_path, components="text", **kwargs):
    tensors = _checkpoint(tmp_path / "source", **kwargs)
    out = tmp_path / "tiny.infernix"
    main(["--model", str(tmp_path / "source"), "--recipe", "mistral5_nano", "--components", components, "--out",
          str(out), "--device", "cpu"])
    return tensors, out


@pytest.mark.parametrize(("args", "pattern", "positions"), [
    ([], "M*E", {4: 0, 5: 1}),  # M1 defaults
    (["--positions", "2,4,5"], "M-M*E", {2: 0, 3: 1, 4: 2, 5: 3}),  # dense FFN moves from 3 to 1
    (["--positions", "5,0"], "*EM-", {5: 0, 0: 2, 1: 3}),  # MoE consumes two pattern slots
])
def test_reference_slices_preserve_complete_blocks_and_convert(tmp_path, args, pattern, positions):
    from safetensors.torch import load_file

    from tools.convert.verify_mistral5 import verify
    from tools.mistral5.reference.build_slices import main as slice_checkpoint

    source = tmp_path / "source"
    tensors = _checkpoint(source, pattern="M-M-M*E")
    slice_checkpoint([str(source), str(tmp_path), "--source", str(source), *args])
    expected = {name: tensors[name] for name in ("tok_embeddings.weight", "output.weight", "norm.weight",
                                                  "wide_residual_readout.read_logit")}
    for old, new in positions.items():
        for name, value in tensors.items():
            if name.startswith(f"layers.{old}."):
                expected[f"layers.{new}." + name.split(".", 2)[2]] = value

    for layout in ("served", "exact"):
        root = tmp_path / layout
        params = json.loads((root / "params.json").read_text(encoding="utf-8"))
        assert params["hybrid_layer_pattern"] == pattern and params["n_layers"] == len(pattern)
        assert params["dsa"]["sharing"] == ",".join("full" if c == "*" else "off" for c in pattern)
        assert params["vocab_size"] == 64
        assert (root / "tekken.json").read_bytes() == (source / "tekken.json").read_bytes()
        kept = {k: v for k, v in expected.items() if layout == "served" or not k.endswith(".qscale_weight")}
        actual = load_file(str(root / "consolidated.safetensors"))
        index = json.loads((root / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
        assert index["weight_map"] == {name: "consolidated.safetensors" for name in kept}
        assert actual.keys() == kept.keys()
        for name, tensor in kept.items():
            assert (actual[name].shape, actual[name].dtype) == (tensor.shape, tensor.dtype)
            assert _words(actual[name]) == _words(tensor), name

    out = tmp_path / "text.infernix"
    main(["--model", str(tmp_path / "served"), "--recipe", "mistral5_nano", "--components", "text",
          "--out", str(out), "--device", "cpu"])
    assert verify(tmp_path / "served", out)["unconverted"] == {}


def test_reference_vocabulary_prefix_is_for_the_fork_only(tmp_path):
    from safetensors.torch import load_file

    from tools.mistral5.reference.build_slices import main as slice_checkpoint

    source = tmp_path / "source"
    tensors = _checkpoint(source, pattern="M-M-M*E")
    slice_checkpoint([str(source), str(tmp_path), "--source", str(source), "--vocab", "32"])
    for layout in ("served", "exact"):
        root = tmp_path / layout
        assert not (root / "tekken.json").exists()
        assert json.loads((root / "params.json").read_text(encoding="utf-8"))["vocab_size"] == 32
        actual = load_file(str(root / "consolidated.safetensors"))
        for name in ("tok_embeddings.weight", "output.weight"):
            assert torch.equal(actual[name], tensors[name][:32])


def test_every_word_converts_and_every_use_declares_its_load_forms(tmp_path):
    tensors, out = _convert(tmp_path)
    params = _params()
    entries, _ = text_entries(params)
    with Artifact(out) as artifact:
        directory = artifact.directory
        config = directory.components["text"]["config"]
        assert config["architectures"] == ["MistralLarge5ForCausalLM"] and config["params"] == params
        tekken = directory.components["text"]["resources"]["tekken.json"]
        assert json.loads(artifact.read_object(tekken))["config"]["default_vocab_size"] == 64
        uses = {use["parameter"]: use for use in directory.uses}
        for entry in entries:
            assert _bound(artifact, directory.bindings[entry.name]) == _words(tensors[entry.tensor]), entry.name
            if not entry.inputs:
                continue
            use = uses[entry.name]
            if entry.qscale:
                assert use["activation_policy"] == "AllowA8" and use["load_forms"] == ["mxfp8_stored_v1"]
                plane = artifact.read_object(use["auxiliaries"]["weight_scale"]["object"])
                assert plane == _words(tensors[entry.qscale].to(torch.bfloat16)), entry.name  # exact powers of two
            elif entry.name == "text/output_head" or "/gdp/" in entry.name and not entry.name.endswith(
                    ("/decay", "/beta")) or entry.name.endswith(("/latent_down", "/latent_up")):
                assert use["load_forms"] == ["q8_g32_canonical_v1"] and "auxiliaries" not in use, entry.name
            else:
                assert "load_forms" not in use, entry.name  # router, decay/beta, indexer key/weights: as stored
        e, h, i = expert_shape(params)
        for index, position in ((1, 2), (2, 4)):  # the MoEs of blocks 1 (*E at 2) and 2 (ME at 4)
            name = f"text/blocks/{index}/moe/experts"
            assert uses[name]["activation_policy"] == "AllowA8"
            words = decode_mxfp4_expert_bank_words(_bound(artifact, directory.bindings[name]), (e, h, i))
            for expert in range(e):
                prefix = f"layers.{position}.experts.{expert}."
                assert torch.equal(words["up_codes"][expert], tensors[prefix + "w1.weight"])
                assert torch.equal(words["down_scales"][expert], tensors[prefix + "w2.weight_scale"])


@pytest.mark.parametrize("value", [
    0.75,                       # a mantissa
    -0.0078125,                 # a negative power of two: the sign bit
    0.0,                        # zero
    float(2.0 ** -125),         # UE8M0 word 2, below 3
    float(2.0 ** 120),          # UE8M0 word 247, above 246
    float("inf"),
])
def test_a_scale_that_is_not_an_admissible_power_of_two_is_refused(tmp_path, value):
    def break_scale(tensors):
        name = next(k for k in tensors if k.endswith("attention.wq.qscale_weight"))
        tensors[name][0, 0] = value

    with pytest.raises(ValueError, match="power of two"):
        _convert(tmp_path, scale=break_scale)


@pytest.mark.parametrize("exponent", [-124, 119])  # UE8M0 words 3 and 246, the admissible ends
def test_scales_at_the_ends_of_the_range_convert(tmp_path, exponent):
    def edge_scale(tensors):
        name = next(k for k in tensors if k.endswith("attention.wq.qscale_weight"))
        tensors[name][0, 0] = float(2.0 ** exponent)

    _convert(tmp_path, scale=edge_scale)


def test_other_options_are_refused_until_built(tmp_path):
    _checkpoint(tmp_path / "source")
    with pytest.raises(ValueError, match="Mistral 5"):
        main(["--model", str(tmp_path / "source"), "--recipe", "mistral5_nano", "--components", "text,dflash2",
              "--out", str(tmp_path / "x.infernix"), "--device", "cpu"])


def test_the_independent_verifier_accepts_the_artifact(tmp_path):
    from tools.convert.verify_mistral5 import verify

    _, out = _convert(tmp_path)
    result = verify(tmp_path / "source", out)
    # Two MoEs; scaled: the dense FFN's up|down, q|k|v|o and wq_b, and the two shared experts' up|down.
    assert (result["mxfp4_banks"], result["mxfp8_stored"]) == (2, 2 + 5 + 4)
    # The MTP's 25 tensors, its 8 scales and 4 experts' codes and scales; the vision tower's 6 and 9 a layer.
    assert result["unconverted"] == {"mtp": 25 + 8 + 4 * 4, "vision": 6 + 2 * 9}


def test_the_mtp_converts_to_its_drafting_forms(tmp_path):
    from tools.convert.verify_mistral5 import verify

    tensors, out = _convert(tmp_path, components="text,mtp")
    result = verify(tmp_path / "source", out)
    # Q8: stem, q|k|v|o, wq_b, indexer key, latent down|up, shared up|down; Q2: 4 experts' up and down. The router,
    # the indexer's head weights and the norms are bound as stored.
    assert result["mtp_drafting"] == 11 + 8 and "mtp" not in result["unconverted"]
    with Artifact(out) as artifact:
        directory = artifact.directory
        assert directory.components["mtp"]["config"] == {"architectures": ["MistralLarge5MTP"]}
        formats = {name: {artifact.object(p["object"]).format for p in b.get("parts", [b])}
                   for name, b in directory.bindings.items() if name.startswith("mtp/")}
        assert formats["mtp/stem"] == {"q8_g32_fp16"} and formats["mtp/moe/experts/3/down"] == {"q2_g64_fp16"}
        assert formats["mtp/moe/router"] == {"bf16"} and formats["mtp/attention/indexer/weights"] == {"bf16"}
        assert _bound(artifact, directory.bindings["mtp/moe/router"]) == _words(tensors["mtp_layers.0.gate.weight"])
        # The drafter reads the trunk's head through its own Use, with the head's load form.
        head = {u["input"]: u.get("load_forms") for u in directory.uses if u["parameter"] == "text/output_head"}
        assert head == {"text/final_hidden": ["q8_g32_canonical_v1"], "mtp/final_hidden": ["q8_g32_canonical_v1"]}


def test_the_verifier_judges_the_drafter_against_its_scaled_values(tmp_path):
    # A scaled projection's values are its words times their blocks' scales: the verifier accepts the drafter converted
    # from them and refuses it once the checkpoint's stem scales differ.
    from tools.convert.verify_mistral5 import verify

    _, out = _convert(tmp_path, components="text,mtp")
    assert set(verify(tmp_path / "source", out)["unconverted"]) == {"vision"}  # the tower is not converted
    _rewrite(tmp_path / "source",
             lambda t: t.__setitem__("mtp_linear.qscale_weight", t["mtp_linear.qscale_weight"] * 2))
    with pytest.raises(AssertionError, match="mtp/stem: decoded values differ"):
        verify(tmp_path / "source", out)


def test_an_mtp_expert_reads_as_its_exact_values(tmp_path):
    # Any element range, row-aligned or not, is the FP64 decode of the stored words.
    tensors = _checkpoint(tmp_path / "source")
    prefix = "mtp_layers.0.experts.2.w2."
    with SafetensorsSource(tmp_path / "source") as store:
        source = mxfp4_matrix_values(store, prefix, (64, 64))
        whole = decode_mxfp4(tensors[prefix + "weight"], tensors[prefix + "weight_scale"]).reshape(-1)
        for begin, end in ((0, 4096), (37, 1000), (64, 128), (4000, 4096), (5, 5)):
            assert torch.equal(source.read_values(begin, end), whole[begin:end])


def test_the_vision_tower_converts_bit_for_bit(tmp_path):
    from tools.convert.verify_mistral5 import verify

    tensors, out = _convert(tmp_path, components="text,mtp,vision")
    result = verify(tmp_path / "source", out)
    assert result["unconverted"] == {}
    with Artifact(out) as artifact:
        directory = artifact.directory
        assert directory.components["vision"]["config"] == {"model_type": "pixtral",
                                                            "vision_encoder": _params()["vision_encoder"]}
        binding = directory.bindings["vision/patch_embedding"]
        # The convolution's own bytes, viewed as the [hidden, 3 x 14 x 14] matrix the 14 x 14 patches feed.
        assert artifact.object(binding["object"]).shape == (64, 588)
        assert _bound(artifact, binding) == _words(tensors["vision_encoder.patch_conv.weight"])
        assert {artifact.object(p["object"]).format for p in directory.bindings["vision/layers/1/ffn/up"].get(
            "parts", [directory.bindings["vision/layers/1/ffn/up"]])} == {"bf16"}


def test_the_verifier_refuses_a_changed_vision_word(tmp_path):
    from tools.convert.verify_mistral5 import verify

    _, out = _convert(tmp_path, components="text,vision")
    _rewrite(tmp_path / "source", lambda t: _bump(t, "layers.1.feed_forward.w3.weight"))
    with pytest.raises(AssertionError, match="differ"):
        verify(tmp_path / "source", out)


def test_the_verifier_refuses_swapped_mtp_experts(tmp_path):
    # Two same-shape experts exchanged in the source after conversion: each stored payload now meets the other's
    # values, which no drafting format reproduces.
    from tools.convert.verify_mistral5 import verify

    _, out = _convert(tmp_path, components="text,mtp")

    def swap(tensors):
        a, b = "mtp_layers.0.experts.1.w2.", "mtp_layers.0.experts.2.w2."
        for leaf in ("weight", "weight_scale"):
            tensors[a + leaf], tensors[b + leaf] = tensors[b + leaf], tensors[a + leaf]

    _rewrite(tmp_path / "source", swap)
    with pytest.raises(AssertionError, match="decoded values differ"):
        verify(tmp_path / "source", out)


def test_the_verifier_refuses_a_changed_mtp_router(tmp_path):
    from tools.convert.verify_mistral5 import verify

    _, out = _convert(tmp_path, components="text,mtp")
    _rewrite(tmp_path / "source", lambda t: _bump(t, "mtp_layers.0.gate.weight"))
    with pytest.raises(AssertionError, match="differ"):
        verify(tmp_path / "source", out)


def _rewrite(source, change):
    from safetensors.torch import load_file

    shard = source / "consolidated-00001-of-00001.safetensors"
    tensors = load_file(str(shard))
    change(tensors)
    save_file(tensors, str(shard))
    index = {"metadata": {}, "weight_map": {name: shard.name for name in tensors}}
    (source / "consolidated.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")


def _bump(tensors, suffix, delta=1):
    name = next(n for n in sorted(tensors) if n.endswith(suffix))
    tensors[name] = tensors[name].clone()
    flat = tensors[name].view(-1)
    flat[0] = flat[0] * 2 if tensors[name].dtype == torch.float32 else flat[0] + delta


@pytest.mark.parametrize(("change", "message"), [
    (lambda t: _bump(t, "attention_norm.weight"), "differ"),            # a weight word
    (lambda t: _bump(t, "experts.3.w2.weight_scale"), "down_scales"),  # an expert's scale word
    (lambda t: _bump(t, "experts.0.w1.weight"), "up_codes"),            # an expert's codes
    (lambda t: _bump(t, "attention.wq.qscale_weight"), "weight_scale"),  # a scale plane
    # A GDP matrix with a scale: the design would give its Use mxfp8_stored_v1, the artifact declares Q8.
    (lambda t: t.__setitem__("layers.0.attention.wq.qscale_weight", torch.ones(64, 2)), "scaled matrix"),
    (lambda t: t.__setitem__("layers.0.unused_probe.weight", torch.zeros(4, dtype=torch.bfloat16)),
     "not in the artifact"),
])
def test_the_independent_verifier_refuses_what_differs(tmp_path, change, message):
    from tools.convert.verify_mistral5 import verify

    _, out = _convert(tmp_path)
    _rewrite(tmp_path / "source", change)
    with pytest.raises(AssertionError, match=message):
        verify(tmp_path / "source", out)
