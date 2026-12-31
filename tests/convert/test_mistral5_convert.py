"""Recipe mistral5_nano end to end on a tiny consolidated checkpoint (tools/convert/mistral5.py, python -m
tools.convert): every stored word bound as the checkpoint holds it, the MXFP4 experts exact, each projection's Use
declaring the design's load-time forms (§6.1-6.3) with the scaled matrices' BF16 scale planes, the tokenizer
resource, and the drafting resources (the MTP's proposal head over a tekken ranking, the heads' 2-bit screens)."""

from __future__ import annotations

import base64
import copy
from dataclasses import replace
import json
import hashlib
from math import prod
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.codecs.mxfp4_expert import decode_mxfp4_expert_bank_words
from tools.artifact.layouts import row_split_geometry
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


def _checkpoint(root: Path, *, scale=None, pattern=PATTERN, whole_tiles=False) -> dict:
    params = _params(pattern)
    if whole_tiles:
        params.update(dim=128, head_dim=128)
        params["moe"].update(expert_hidden_dim=128, expert_latent_dim=128)
        params["mtp"]["dsa"].update(head_dim=128)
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
    # 8 specials (rank 3 unnamed: the engine spells it <SPECIAL_3>), then 56 single-byte ordinary tokens.
    specials = [{"rank": r, "token_str": name, "is_control": True}
                for r, name in enumerate(["<unk>", "<s>", "</s>", None, "[INST]", "[/INST]", "[THINK]", "[/THINK]"])
                if name is not None]
    vocab = [{"rank": r, "token_bytes": base64.b64encode(bytes([r])).decode(), "token_str": None} for r in range(56)]
    tekken = {"config": {"pattern": "", "default_vocab_size": 64, "default_num_special_tokens": 8, "version": "v15"},
              "vocab": vocab, "special_tokens": specials}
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
                assert use["activation_policy"] == "AllowA8"
                assert use["load_forms"] == ["q8_g32_canonical_v1", "mxfp8_stored_v1"]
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
            assert uses[name]["activation_policy"] == "AllowA4"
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
    assert result["mx4_permitted"] == result["mxfp4_banks"]
    # The MTP's 25 tensors, its 8 scales and 4 experts' codes and scales; the vision tower's 6 and 9 a layer.
    assert result["unconverted"] == {"mtp": 25 + 8 + 4 * 4, "vision": 6 + 2 * 9}


def test_verifier_bounds_bank_reads_and_checks_the_last_expert(tmp_path, monkeypatch):
    from tools.convert.verify_mistral5 import verify

    _, out = _convert(tmp_path)
    with Artifact(out) as artifact:
        bank = artifact.object(artifact.directory.bindings["text/blocks/1/moe/experts"]["object"])
    stride = bank.bytes // bank.shape[0]
    read_range = Artifact.read_range
    seen = []

    def bounded(self, offset, length):
        if bank.offset <= offset < bank.offset + bank.bytes:
            assert length <= stride
            seen.append((offset, length))
        return read_range(self, offset, length)

    monkeypatch.setattr(Artifact, "read_range", bounded)
    verify(tmp_path / "source", out)
    assert seen == [(bank.offset + i * stride, stride) for i in range(bank.shape[0])]

    def corrupt(tensors):
        tensors["layers.2.experts.3.w2.weight_scale"].view(-1)[-1] ^= 1

    _rewrite(tmp_path / "source", corrupt)
    with pytest.raises(AssertionError, match=r"down_scales differs.*layers\.2\.experts\.3\.w2\.weight_scale"):
        verify(tmp_path / "source", out)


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


def _object(artifact: Artifact, name: str):
    return artifact.object(artifact.directory.bindings[name]["object"])


def _tekken_ranking(tmp_path: Path, counts, *, change: str | None = None) -> Path:
    """PREFIX.counts.i64 with the manifest tekken_counts writes for the source's tekken.json, or for a tekken.json that
    differs in one special token's name ("special") or swaps two ordinary tokens' bytes ("ordinary")."""
    from tools.convert.proposal import tekken_vocabulary_fingerprint

    tekken = tmp_path / "source" / "tekken.json"
    if change is not None:
        other = json.loads(tekken.read_text(encoding="utf-8"))
        if change == "special":
            other["special_tokens"][-1]["token_str"] = "<renamed>"
        else:
            vocab = other["vocab"]
            vocab[10]["token_bytes"], vocab[11]["token_bytes"] = vocab[11]["token_bytes"], vocab[10]["token_bytes"]
        tekken = tmp_path / "other" / "tekken.json"
        tekken.parent.mkdir()
        tekken.write_text(json.dumps(other), encoding="utf-8")
    ranking = tmp_path / "ranking.counts.i64"
    np.array([counts], dtype="<i8").tofile(ranking)
    vocabulary = tekken_vocabulary_fingerprint(json.loads(tekken.read_text(encoding="utf-8")))
    (tmp_path / "ranking.manifest.json").write_text(
        json.dumps({"vocabulary_fingerprint": vocabulary, "vocabulary_evidence": "measured",
                    "counts_version": 1, "vocab": len(counts), "counts_rows": 1,
                    "counts_sha256": hashlib.sha256(ranking.read_bytes()).hexdigest()}), encoding="utf-8")
    return ranking


def test_the_proposal_head_and_the_screens_convert(tmp_path):
    _checkpoint(tmp_path / "source")
    # Token t counts (37 t) mod 64 (a permutation, so no ties): the shortlist is not the ids' order.
    counts = [(37 * t) % 64 for t in range(64)]
    ranking = _tekken_ranking(tmp_path, counts)
    out = tmp_path / "tiny.infernix"
    main(["--model", str(tmp_path / "source"), "--recipe", "mistral5_nano", "--components", "text,mtp", "--proposal",
          "--proposal-rows", "16", "--ranking", str(ranking), "--screen-heads", "--out", str(out), "--device", "cpu"])
    # The tiny tekken's 8 specials forced in, then the 8 most frequent other tokens, all by count.
    rest = sorted(range(8, 64), key=lambda t: -counts[t])[:8]
    want = sorted([*range(8), *rest], key=lambda t: -counts[t])
    with Artifact(out) as artifact:
        directory = artifact.directory
        ids = np.frombuffer(_bound(artifact, directory.bindings["proposal/token_ids"]), dtype="<i4").tolist()
        assert ids == want
        proposal = _object(artifact, "proposal/head")
        assert (proposal.format, proposal.shape) == ("q4_g64_fp16", (16, 64))
        assert directory.components["text"]["proposal"] == {"domain": "indexed", "rows": 16}
        uses = {u["parameter"]: u["input"] for u in directory.uses if u["parameter"].startswith(("proposal/", "screen/"))}
        assert uses == {"proposal/head": "mtp/final_hidden"}  # the drafter reads it; nothing computes a screen
        screens = [_object(artifact, name) for name in ("screen/output_head", "screen/proposal_head")]
        assert [(s.format, s.layout, s.shape) for s in screens] == [
            ("q2_g64_fp16", "row_split_k128_v1", (64, 64)), ("q2_g64_fp16", "row_split_k128_v1", (16, 64))]
        weights = [obj.id for obj in artifact.objects if obj.id.startswith("weight/")]
        assert weights[-2:] == [s.id for s in screens]  # the last weight objects (the Uses' auxiliaries follow)
        # The tiny fixture fits in one file. Object offsets are
        # relative to the payload, after the file header.
        offsets = [artifact.payload_offset + _object(artifact, n).offset for n in (
            "proposal/token_ids", "proposal/head", "screen/output_head", "screen/proposal_head")]
    from tools.convert.verify_mistral5 import verify

    result = verify(tmp_path / "source", out)
    assert result["heads"]["proposal_rows"] == 16
    assert 0 < result["heads"]["screen_max_relative_l2"] < .75
    original = out.read_bytes()
    for offset, error in zip(offsets, ["token map", "Q4 codes", "screen/output_head", "screen/proposal_head"]):
        changed = bytearray(original)
        if offset == offsets[0]:
            changed[offset:offset + 4] = changed[offset + 4:offset + 8]
        elif offset == offsets[2]:
            # Replace the entire first Q2 row, including its logical 64 codes.
            changed[offset:offset + 16] = bytes(16)
        else:
            changed[offset] ^= 1
        out.write_bytes(changed)
        with pytest.raises(AssertionError, match=error):
            verify(tmp_path / "source", out)


@pytest.mark.parametrize(("components", "ranking", "message"), [
    ("text", "bound", "MTP drafter"),
    # The default ranking counts Qwen's vocabulary; another tekken vocabulary differs in one special token's name or
    # in the order of two ordinary tokens.
    ("text,mtp", "default", "another vocabulary"),
    ("text,mtp", "special", "another vocabulary"),
    ("text,mtp", "ordinary", "another vocabulary"),
])
def test_a_proposal_without_its_drafter_or_with_another_vocabularys_ranking_is_refused(tmp_path, components, ranking,
                                                                                     message):
    _checkpoint(tmp_path / "source")
    args = ["--model", str(tmp_path / "source"), "--recipe", "mistral5_nano", "--components", components,
            "--proposal", "--out", str(tmp_path / "x.infernix"), "--device", "cpu"]
    if ranking != "default":
        path = _tekken_ranking(tmp_path, range(64), change=None if ranking == "bound" else ranking)
        args += ["--ranking", str(path)]
    with pytest.raises(ValueError, match=message):
        main(args)
    assert not (tmp_path / "x.infernix").exists()


@pytest.mark.parametrize(("component", "tensor", "parameter"), [
    ("mtp", "mtp_layers.0.gate.weight", "mtp/moe/router"),
    ("vision", "vision_language_adapter.w_in.weight", "vision/adapter/in"),
])
def test_a_refresh_converts_one_component_again_and_copies_the_rest(tmp_path, component, tensor, parameter):
    _, out = _convert(tmp_path, components="text,mtp,vision")
    _rewrite(tmp_path / "source", lambda t: _bump(t, tensor))
    refreshed = tmp_path / "refreshed.infernix"
    main(["--model", str(tmp_path / "source"), "--recipe", "mistral5_nano", "--components", "text,mtp,vision",
          "--refresh", f"{component}={out}", "--out", str(refreshed), "--device", "cpu"])
    with Artifact(out) as old, Artifact(refreshed) as new:
        owners: dict[str, set[str]] = {}
        for name, binding in old.directory.bindings.items():
            for part in binding.get("parts", [binding]):
                owners.setdefault(part["object"], set()).add(name)
        assert [o.id for o in new.objects] == [o.id for o in old.objects]
        changed = [o.id for o in old.objects if old.read_object(o.id) != new.read_object(o.id)]
        assert changed and all(name.startswith(component + "/") for o in changed for name in owners[o])
        assert any(parameter in owners[o] for o in changed)
        assert new.directory.bindings == old.directory.bindings and new.directory.uses == old.directory.uses
    # A kept bank keeps its report entry.
    prefix = _first_bank()
    assert _bank_record(_report(refreshed), prefix) == _bank_record(_report(out), prefix)


@pytest.mark.parametrize("option", ["--refresh", "--rebuild-component"])
def test_a_text_refresh_converts_the_heads_copies_again(tmp_path, option):
    """IC-D29: the screens and the proposal head kept the old head's values beside the new LM head, so a screened head
    never considered a row that only the new head ranks high."""
    copies = ("screen/output_head", "screen/proposal_head", "proposal/head")
    _checkpoint(tmp_path / "source")
    old, again, full = (tmp_path / f"{name}.infernix" for name in ("old", "again", "full"))
    heads = ["--proposal", "--proposal-rows", "16", "--screen-heads", "--ranking",
             str(_tekken_ranking(tmp_path, [(37 * t) % 64 for t in range(64)]))]
    _main(tmp_path, old, *heads)

    def new_head(tensors):
        tensors["output.weight"] = tensors["output.weight"].flip(0).clone()

    _rewrite(tmp_path / "source", new_head)
    _main(tmp_path, again, *heads, option, f"text={old}")
    _main(tmp_path, full, *heads)
    with Artifact(old) as before, Artifact(again) as new, Artifact(full) as oracle:
        for name in ("text/output_head", *copies):
            assert _bound(new, new.directory.bindings[name]) == _bound(oracle, oracle.directory.bindings[name]), name
            assert _bound(new, new.directory.bindings[name]) != _bound(before, before.directory.bindings[name]), name
        # Everything else is what it was, and the whole artifact holds a full conversion's bytes.
        assert new.directory.bindings == oracle.directory.bindings and new.directory.uses == oracle.directory.uses
        assert all(new.read_object(o.id) == oracle.read_object(o.id) for o in oracle.objects)
        changed = {o.id for o in before.objects if before.read_object(o.id) != new.read_object(o.id)}
        assert changed == {new.directory.bindings[n]["object"] for n in ("text/output_head", *copies)}


def test_a_text_refresh_without_the_heads_options_is_refused(tmp_path):
    _checkpoint(tmp_path / "source")
    old, out = tmp_path / "old.infernix", tmp_path / "out.infernix"
    _main(tmp_path, old, "--screen-heads")
    with pytest.raises(ValueError, match="screen/output_head.*--screen-heads as the artifact was converted"):
        _main(tmp_path, out, "--refresh", f"text={old}")
    assert not out.exists()


def test_a_refresh_of_another_component_keeps_the_heads_copies(tmp_path):
    _checkpoint(tmp_path / "source")
    old, out = tmp_path / "old.infernix", tmp_path / "out.infernix"
    heads = ["--proposal", "--proposal-rows", "16", "--screen-heads", "--ranking",
             str(_tekken_ranking(tmp_path, [(37 * t) % 64 for t in range(64)]))]
    _main(tmp_path, old, *heads)
    _rewrite(tmp_path / "source", lambda t: _bump(t, "mtp_layers.0.gate.weight"))
    _main(tmp_path, out, *heads, "--refresh", f"mtp={old}")
    with Artifact(old) as before, Artifact(out) as new:
        owners = {}
        for name, binding in before.directory.bindings.items():
            for part in binding.get("parts", [binding]):
                owners.setdefault(part["object"], set()).add(name)
        changed = [o.id for o in before.objects if before.read_object(o.id) != new.read_object(o.id)]
        assert changed and all(name.startswith("mtp/") for o in changed for name in owners[o])


def _report(out: Path) -> dict:
    return json.loads(Path(str(out) + ".conversion.json").read_text(encoding="utf-8"))


def _bank_record(report: dict, prefix: str) -> dict:
    (entry,) = [m for m in report["methods"] if m["sources"] and m["sources"][0].endswith(prefix + "*")]
    return entry["report"]["row_exponent_spread"]


def _first_bank() -> str:
    return f"layers.{next(b.ffn_position for b in validate_params(_params()) if b.ffn == 'moe')}.experts."


def _known_spreads(tensors):
    # The first text bank: expert 1's up matrix spans 5 binades and its down matrix 7; expert 2's matrices span none,
    # its one outlying scale (200) in a block whose codes are all zero (a dead block, which no row's sums read).
    prefix = _first_bank()
    for expert, matrix, base, outlier in ((1, "w1", 120, (0, 0, 125)), (1, "w2", 120, (2, 1, 127)),
                                          (2, "w1", 118, None), (2, "w2", 118, None)):
        codes = tensors[f"{prefix}{expert}.{matrix}.weight"]
        scales = tensors[f"{prefix}{expert}.{matrix}.weight_scale"]
        codes.fill_(0x11)
        scales.fill_(base)
        if outlier is not None:
            scales[outlier[0], outlier[1]] = outlier[2]
    dead = tensors[f"{prefix}2.w1.weight"]
    dead[0, :16] = 0
    tensors[f"{prefix}2.w1.weight_scale"][0, 0] = 200
    return prefix


@pytest.mark.parametrize("workers", [1, 2])
def test_the_report_records_each_expert_matrix_spread(tmp_path, workers):
    prefixes = []
    _checkpoint(tmp_path / "source", scale=lambda t: prefixes.append(_known_spreads(t)))
    out = tmp_path / "tiny.infernix"
    _main(tmp_path, out, "--workers", str(workers), components="text")
    record = _bank_record(_report(out), prefixes[0])
    e = expert_shape(_params())[0]
    assert len(record["up"]) == len(record["down"]) == e
    assert all(type(v) is int for v in record["up"] + record["down"])
    assert (record["up"][1], record["down"][1], record["up"][2], record["down"][2]) == (5, 7, 0, 0)


def _main(tmp_path, out, *extra, components="text,mtp,vision", recipe="mistral5_nano"):
    main(["--model", str(tmp_path / "source"), "--recipe", recipe, "--components", components, "--out", str(out),
          "--device", "cpu", *extra])


def test_rebuild_heads_without_reencoding_mtp(tmp_path):
    from tools.convert.verify_mistral5 import verify

    _checkpoint(tmp_path / "source")
    start, added, direct, changed = (tmp_path / f"{name}.infernix" for name in ("start", "added", "direct", "changed"))
    _main(tmp_path, start)
    ranking = _tekken_ranking(tmp_path, [(37 * t) % 64 for t in range(64)])
    choices = ["--proposal", "--ranking", str(ranking), "--screen-heads"]
    _main(tmp_path, added, *choices, "--proposal-rows", "16", "--rebuild-heads", str(start))
    _main(tmp_path, direct, *choices, "--proposal-rows", "16")
    _main(tmp_path, changed, *choices, "--proposal-rows", "32", "--rebuild-heads", str(added))
    with Artifact(added) as new, Artifact(direct) as full:
        assert new.directory.components == full.directory.components
        assert new.directory.bindings == full.directory.bindings and new.directory.uses == full.directory.uses
        assert all(new.read_object(o.id) == full.read_object(o.id) for o in full.objects)
    original = verify(tmp_path / "source", start)
    info = verify(tmp_path / "source", changed)
    assert info["mtp_trial"] == original["mtp_trial"]
    assert info["heads"]["proposal_rows"] == 32
    assert _report(changed)["components"]["text"]["proposal"]["rows"] == 32
    refused = tmp_path / "refused.infernix"
    with pytest.raises(ValueError, match="all existing heads"):
        _main(tmp_path, refused, "--screen-heads", "--rebuild-heads", str(added))
    _rewrite(tmp_path / "source", lambda t: t["output.weight"].zero_())
    with pytest.raises(ValueError, match="source differs from retained text head"):
        _main(tmp_path, refused, *choices, "--proposal-rows", "16", "--rebuild-heads", str(start))
    assert not refused.exists()


def test_a_rebuild_onto_a_drive_without_hard_links_is_refused_before_any_work(tmp_path, monkeypatch):
    # IC-D369: it copied 62 GB first, then could not publish them.
    import os

    from tools.convert import rebuild

    _checkpoint(tmp_path / "source")
    start = tmp_path / "start.infernix"
    _main(tmp_path, start)

    def refused(*_, **__):
        raise OSError("no hard links here")

    monkeypatch.setattr(os, "link", refused)
    monkeypatch.setattr(rebuild, "ArtifactWriter", lambda *_, **__: pytest.fail("the rebuild began to write"))
    with pytest.raises(OSError, match="hard links artifact publication needs"):
        _main(tmp_path, tmp_path / "rebuilt.infernix", "--rebuild-component", f"mtp={start}")


def test_a_rebuild_says_which_options_it_does_not_use(tmp_path, capsys):
    # IC-D370: another --name was accepted and ignored, and so were the workers.
    _checkpoint(tmp_path / "source")
    start = tmp_path / "start.infernix"
    _main(tmp_path, start, "--name", "The Name")
    with pytest.raises(ValueError, match="keeps the artifact's name"):
        _main(tmp_path, tmp_path / "renamed.infernix", "--name", "Another", "--rebuild-component", f"mtp={start}")
    with pytest.raises(ValueError, match="keeps the artifact's name"):
        _main(tmp_path, tmp_path / "renamed.infernix", "--name", "Another", "--refresh", f"mtp={start}")
    capsys.readouterr()
    _main(tmp_path, tmp_path / "again.infernix", "--name", "The Name", "--workers", "2", "--refresh", f"mtp={start}")
    assert "not used by a refresh" in capsys.readouterr().out


def test_a_rebuild_without_a_device_takes_the_default(tmp_path, monkeypatch):
    # The rebuild gets the device the option's default stands for, as a conversion does, not the unset option.
    import importlib

    command = importlib.import_module("tools.convert.__main__")
    _checkpoint(tmp_path / "source")
    start = tmp_path / "start.infernix"
    _main(tmp_path, start)
    seen = {}

    def rebuild(*_, device, **__):
        seen["device"] = device
        return {"rebuild": {"objects": [], "formats": {}, "seconds": 0.0}}

    monkeypatch.setattr(command, "rebuild_component", rebuild)
    command.main(["--model", str(tmp_path / "source"), "--recipe", "mistral5_nano", "--components", "text,mtp,vision", "--out",
                  str(tmp_path / "rebuilt.infernix"), "--rebuild-component", f"mtp={start}"])
    assert seen == {"device": "cuda"}


def test_a_component_rebuild_changes_the_mtp_forms_alone(tmp_path):
    # Gate 1 (design §6.2): a cross-format rebuild, Q2 to Q4 experts and Q8 to Q4 projections.
    _checkpoint(tmp_path / "source")
    start, rebuilt, direct = (tmp_path / f"{n}.infernix" for n in ("start", "rebuilt", "direct"))
    _main(tmp_path, start)
    forms = "projections=q4_g64_fp16,experts=q4_g64_fp16"
    _main(tmp_path, rebuilt, "--mtp-forms", forms, "--rebuild-component", f"mtp={start}")
    _main(tmp_path, direct, "--mtp-forms", forms)
    with Artifact(start) as old, Artifact(rebuilt) as new, Artifact(direct) as full:
        # What a full conversion in the new forms writes, object for object, apart from the provenance.
        assert [(o.id, o.format, o.layout, tuple(o.shape)) for o in new.objects if o.kind == "tensor"] == \
               [(o.id, o.format, o.layout, tuple(o.shape)) for o in full.objects if o.kind == "tensor"]
        assert all(new.read_object(o.id) == full.read_object(o.id) for o in full.objects)
        assert new.directory.bindings == full.directory.bindings and new.directory.uses == full.directory.uses
        assert new.directory.provenance["rebuilt"][0]["component"] == "mtp"
        # Every kept parameter's bytes are the start artifact's; every rebuilt matrix took the new form.
        for name, binding in old.directory.bindings.items():
            if not name.startswith("mtp/"):
                assert _bound(new, new.directory.bindings[name]) == _bound(old, binding), name
        mtp = {name: {new.object(p["object"]).format for p in binding.get("parts", [binding])}.pop()
               for name, binding in new.directory.bindings.items() if name.startswith("mtp/")}
        assert mtp["mtp/stem"] == "q4_g64_fp16" and mtp["mtp/moe/experts/3/down"] == "q4_g64_fp16"
        assert mtp["mtp/moe/router"] == "bf16"
    # The kept text bank keeps its report entry, and the variant records the forms it holds.
    report = _report(rebuilt)
    assert _bank_record(report, _first_bank()) == _bank_record(_report(start), _first_bank())
    assert report["provenance"]["mtp_forms"] == {"projections": "q4_g64_fp16", "experts": "q4_g64_fp16"}
    assert _report(start)["provenance"]["mtp_forms"] == {"projections": "q8_g32_fp16", "experts": "q2_g64_fp16"}

    from tools.convert.verify_mistral5 import verify

    initial, changed, fresh = (verify(tmp_path / "source", path)["mtp_trial"] for path in (start, rebuilt, direct))
    assert changed == fresh
    assert changed["source_sha256"] == initial["source_sha256"]
    assert changed["encoding"] == {
        "recipe_version": 1,
        "projections": {"method": "grouped_absmax", "version": 1},
        "experts": {"method": "grouped_mse", "version": 1},
    }
    assert set(initial["payload_sha256"]) == {"bf16", "fp32", "q8_g32_fp16", "q2_g64_fp16"}
    assert set(changed["payload_sha256"]) == {"bf16", "fp32", "q4_g64_fp16"}
    for form in ("bf16", "fp32"):
        assert changed["payload_sha256"][form] == initial["payload_sha256"][form]


def test_mtp_packed_bank_rebuild_is_exact_in_both_directions(tmp_path):
    from tools.convert.verify_mistral5 import verify

    _checkpoint(tmp_path / "source")
    start, packed, direct, back = (tmp_path / f"{s}.infernix" for s in ("q2", "rebuilt", "direct", "back"))
    args = ("--mtp-forms", "projections=bf16,experts=mxfp4_e2m1_g32_e8m0")
    _main(tmp_path, start, components="text,mtp")
    _main(tmp_path, packed, *args, "--rebuild-component", f"mtp={start}", components="text,mtp")
    _main(tmp_path, direct, *args, components="text,mtp")
    _main(tmp_path, back, "--rebuild-component", f"mtp={packed}", components="text,mtp")
    initial, rebuilt, fresh, reverted = (verify(tmp_path / "source", f) for f in (start, packed, direct, back))
    assert initial["mtp_trial"] == reverted["mtp_trial"]
    assert rebuilt["mtp_trial"] == fresh["mtp_trial"]
    assert rebuilt["mtp_mxfp4_records"] == 4
    with Artifact(packed) as written:
        assert rebuilt["artifact_id"] == written.artifact_id.hex()
    trial = rebuilt["mtp_trial"]
    assert trial["source_sha256"] == initial["mtp_trial"]["source_sha256"]
    assert trial["encoding"]["experts"]["method"] == "import_mxfp4_bank"
    assert "mxfp4_e2m1_g32_e8m0" in trial["payload_sha256"]
    # A single source nibble or scale byte must invalidate the
    # packed control, even on the last expert's down matrix.
    for suffix, field in (("weight", "down_codes"), ("weight_scale", "down_scales")):
        def change(tensors):
            tensors[f"mtp_layers.0.experts.3.w2.{suffix}"].view(torch.uint8).reshape(-1)[-1] ^= 1

        _rewrite(tmp_path / "source", change)
        with pytest.raises(AssertionError, match=field):
            verify(tmp_path / "source", packed)
        _rewrite(tmp_path / "source", change)


def test_the_bf16_mtp_forms_are_the_drafters_exact_values(tmp_path):
    from tools.convert.verify_mistral5 import verify

    # An expert's exact MXFP4 values, and a scaled projection's BF16 words as stored: the words are the weights, and
    # the scale beside them is the step MXFP8 would quantize them with (on the real checkpoint every scale is
    # 2^ceil(log2(amax/448)) of its block's words), which no drafting form applies.
    tensors = _checkpoint(tmp_path / "source")
    out = tmp_path / "control.infernix"
    _main(tmp_path, out, "--mtp-forms", "projections=bf16,experts=bf16", components="text,mtp")
    params = _params()
    e, h, i = expert_shape(params)
    stem = next(entry for entry in mtp_entries(params)[0] if entry.name == "mtp/stem")
    assert stem.qscale is not None and not torch.all(tensors[stem.qscale] == 1)
    with SafetensorsSource(str(tmp_path / "source")) as store, Artifact(out) as artifact:
        exact = mxfp4_matrix_values(store, "mtp_layers.0.experts.2.w2.", (h, i)).values().to(torch.bfloat16)
        assert _bound(artifact, artifact.directory.bindings["mtp/moe/experts/2/down"]) == _words(exact)
        assert _bound(artifact, artifact.directory.bindings["mtp/stem"]) == _words(tensors[stem.tensor])

    before = verify(tmp_path / "source", out)["mtp_trial"]
    # An unused source scale changes the source identity only. Changing a
    # retained word and rebuilding must also change its format's digest.
    _rewrite(tmp_path / "source", lambda t: _bump(t, stem.qscale))
    rescaled = verify(tmp_path / "source", out)["mtp_trial"]
    assert rescaled["source_sha256"] != before["source_sha256"]
    assert rescaled["payload_sha256"] == before["payload_sha256"]
    _rewrite(tmp_path / "source", lambda t: _bump(t, stem.tensor))
    other = tmp_path / "updated.infernix"
    _main(tmp_path, other, "--mtp-forms", "projections=bf16,experts=bf16", components="text,mtp")
    updated = verify(tmp_path / "source", other)["mtp_trial"]
    assert updated["source_sha256"] != rescaled["source_sha256"]
    assert updated["payload_sha256"]["bf16"] != rescaled["payload_sha256"]["bf16"]
    assert updated["payload_sha256"]["fp32"] == rescaled["payload_sha256"]["fp32"]


def _changed_use_recipe(tmp_path, parameter, source_input):
    recipe = tmp_path / "changed_use.py"
    recipe.write_text(
        "from tools.convert.official_recipes import mistral5_nano\n\n\n"
        "def recipe(model, recipe, sources):\n"
        "    mistral5_nano(model, recipe, sources)\n"
        f"    recipe.use({parameter!r}, {source_input!r}, activation_policy='AllowA8')\n",
        encoding="utf-8")
    return f"{recipe}:recipe"


@pytest.mark.parametrize(("extra", "recipe", "message"), [
    # Gate 3: a retained Use that would change (the artifact's vision adapter Use differs from the recipe's now).
    ([], ("vision/adapter/in", "vision/merger_output"), "kept Use would change"),
    # Kept parameters the artifact does not hold: screens it was converted without.
    (["--screen-heads"], None, "binds no such parameter"),
    # A kept object in a new form: rebuilding text while the MTP forms change.
    (["--rebuild-component", "text={start}"], None, "not the artifact's object"),
])
def test_a_rebuild_that_would_change_what_it_keeps_is_refused(tmp_path, extra, recipe, message):
    _checkpoint(tmp_path / "source")
    start, out = tmp_path / "start.infernix", tmp_path / "out.infernix"
    _main(tmp_path, start, recipe=_changed_use_recipe(tmp_path, *recipe) if recipe else "mistral5_nano")
    extra = [a.replace("{start}", str(start)) for a in extra]
    if "--rebuild-component" not in extra:
        extra += ["--rebuild-component", f"mtp={start}"]
    with pytest.raises(ValueError, match=message):
        _main(tmp_path, out, "--mtp-forms", "experts=q4_g64_fp16", *extra)
    assert not out.exists()


@pytest.mark.parametrize(("components", "tekken_note", "message"), [
    # Another component set: the artifact's records carry each component's configuration.
    ("text,mtp", False, "component records differ"),
    # A tokenizer resource that changed since the artifact was converted (still a valid tekken.json).
    ("text,mtp,vision", True, "resource .* differs"),
])
def test_a_rebuild_refuses_other_component_records_or_resources(tmp_path, components, tekken_note, message):
    _checkpoint(tmp_path / "source")
    start, out = tmp_path / "start.infernix", tmp_path / "out.infernix"
    _main(tmp_path, start)
    if tekken_note:
        path = tmp_path / "source" / "tekken.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "note": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _main(tmp_path, out, "--rebuild-component", f"mtp={start}", components=components)
    assert not out.exists()


@pytest.mark.parametrize(("projections", "experts"), [
    ("bf16", "bf16"), ("q8_g32_fp16", "q4_g64_fp16"), ("q4_g64_fp16", "q2_g64_fp16"), ("q2_g64_fp16", "q2_g64_fp16"),
])
def test_every_offered_mtp_form_converts_and_verifies(tmp_path, projections, experts):
    from tools.convert.verify_mistral5 import verify

    _checkpoint(tmp_path / "source")
    out = tmp_path / "variant.infernix"
    _main(tmp_path, out, "--mtp-forms", f"projections={projections},experts={experts}", components="text,mtp")
    result = verify(tmp_path / "source", out)
    assert set(result["unconverted"]) == {"vision"} and result["mtp_drafting"] > 0
    with Artifact(out) as artifact:
        assert artifact.directory.provenance["mtp_forms"] == {"projections": projections, "experts": experts}
        bindings = artifact.directory.bindings
        formats = {name: {artifact.object(p["object"]).format for p in bindings[name].get("parts", [bindings[name]])}
                   for name in ("mtp/stem", "mtp/moe/experts/0/up")}
        assert formats == {"mtp/stem": {projections}, "mtp/moe/experts/0/up": {experts}}


def test_nvfp4_draft_has_one_parent_divisor_and_aligned_kv(tmp_path):
    from tools.convert.verify_mistral5 import verify

    root = tmp_path / "source"
    _checkpoint(root, whole_tiles=True)
    out = tmp_path / "nv.infernix"
    _main(tmp_path, out, "--mtp-forms", "projections=nvfp4,experts=mxfp4_e2m1_g32_e8m0", components="text,mtp")
    with Artifact(out) as a:
        b = a.directory.bindings
        parts = [b[f"mtp/attention/{p}"]["parts"] for p in ("query", "key", "value")]
        assert all(len(group) == 1 for group in parts)
        parents = [group[0]["object"] for group in parts]
        assert len(set(parents)) == 1 and a.object(parents[0]).format == "nvfp4"
        assert [group[0]["range"] for group in parts] == [
            [0, 256 * 128], [256 * 128, 384 * 128], [384 * 128, 512 * 128]]
        assert a.object(b["mtp/moe/router"]["object"]).format == "bf16"
        assert a.object(b["mtp/attention/indexer/weights"]["object"]).format == "bf16"
    result = verify(root, out)
    assert result["mtp_trial"]["encoding"]["projections"]["method"] == "nvfp4_mse"
    assert 0 < result["mtp_draft_error"]["nvfp4"] < .25
    _rewrite(root, lambda t: t["mtp_layers.0.attention.wv.weight"].neg_())
    with pytest.raises(AssertionError, match="decoded values differ"):
        verify(root, out)


@pytest.mark.parametrize("forms", ["experts=mxfp4", "experts=nvfp4", "projections=q8_g32_fp16,projections=bf16",
                                   "experts", "heads=bf16"])
def test_unknown_or_repeated_mtp_forms_are_refused(tmp_path, forms):
    _checkpoint(tmp_path / "source")
    with pytest.raises(ValueError, match="--mtp-forms"):
        _main(tmp_path, tmp_path / "x.infernix", "--mtp-forms", forms, components="text,mtp")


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


def _verify_with_uses(monkeypatch, source, out, change):
    """The verifier's result on the artifact `out` read with its Uses changed by `change`."""
    from tools.convert import verify_mistral5 as verifier

    class Changed(Artifact):
        def __init__(self, path):
            super().__init__(path)
            uses = [dict(use) for use in self.directory.uses]
            change(uses)
            self.directory = replace(self.directory, uses=tuple(uses))

    with monkeypatch.context() as patch:
        patch.setattr(verifier, "Artifact", Changed)
        return verifier.verify(source, out)


def _use(uses, parameter, source_input=None):
    return next(u for u in uses if u["parameter"] == parameter and source_input in (None, u["input"]))


@pytest.mark.parametrize("experts", ["q2_g64_fp16", "mxfp4_e2m1_g32_e8m0"])
def test_the_verifier_refuses_missing_and_unknown_uses_and_policies(tmp_path, monkeypatch, experts):
    _checkpoint(tmp_path / "source")
    out = tmp_path / "tiny.infernix"
    _main(tmp_path, out, "--mtp-forms", f"experts={experts}", components="text,mtp")
    packed = experts.startswith("mxfp4")
    expert = "mtp/moe/experts" if packed else "mtp/moe/experts/0/up"

    def omit(parameter, source_input=None):
        return lambda uses: uses.remove(_use(uses, parameter, source_input))

    cases = [(omit(*pair), "Uses differ") for pair in (
        ("mtp/stem",), ("text/output_head", "text/final_hidden"), ("text/output_head", "mtp/final_hidden"),
        ("text/blocks/0/gdp/query",), (expert,))]
    cases += [
        (lambda uses: _use(uses, "text/output_head", "text/final_hidden").update(input="text/other"), "Uses differ"),
        (lambda uses: uses.append({**_use(uses, "mtp/stem"), "input": "mtp/other"}), "Uses differ"),
        (lambda uses: _use(uses, "mtp/stem").pop("activation_policy"), "A16Only"),
        (lambda uses: _use(uses, "text/blocks/0/gdp/query").pop("activation_policy"), "missing activation policy"),
    ]
    assert _verify_with_uses(monkeypatch, tmp_path / "source", out, lambda uses: None)["mtp_a16"] > 0
    for change, message in cases:
        with pytest.raises(AssertionError, match=message):
            _verify_with_uses(monkeypatch, tmp_path / "source", out, change)


def test_the_verifier_refuses_non_finite_drafting_values(tmp_path):
    from tools.convert.verify_mistral5 import verify

    _, out = _convert(tmp_path, components="text,mtp")
    with Artifact(out) as artifact:
        obj = _object(artifact, "mtp/stem")
        geometry = row_split_geometry(obj.format, obj.shape)
        begin = artifact.payload_offset + obj.offset + geometry.scale_offset
    original = out.read_bytes()
    # FP16 NaN and infinity: in one group's scale, and in every group's.
    for word, count in [(b"\x00\x7e", 1), (b"\x00\x7c", 1), (b"\x00\x7e", geometry.scale_bytes // 2),
                        (b"\x00\x7c", geometry.scale_bytes // 2)]:
        changed = bytearray(original)
        changed[begin:begin + 2 * count] = word * count
        out.write_bytes(changed)
        with pytest.raises(AssertionError, match="mtp/stem.*not finite"):
            verify(tmp_path / "source", out)
    out.write_bytes(original)
    verify(tmp_path / "source", out)

    def poison(tensors):
        tensors["mtp_linear.weight"] = tensors["mtp_linear.weight"].clone()
        tensors["mtp_linear.weight"][0, 0] = float("inf")

    _rewrite(tmp_path / "source", poison)
    with pytest.raises(AssertionError, match="mtp/stem.*mtp_linear.weight holds non-finite"):
        verify(tmp_path / "source", out)


# 2^-30 is above and 2^-50 below the cutoff the verifier once had; both decode to zero, within the rescue scale.
@pytest.mark.parametrize("factor", [0.0, 2.0 ** -50, 2.0 ** -30])
def test_the_verifier_bounds_a_zero_or_tiny_drafting_matrix(tmp_path, factor):
    from tools.convert.verify_mistral5 import verify

    def shrink(tensors):
        tensors["mtp_linear.weight"] = tensors["mtp_linear.weight"] * factor

    right = tmp_path / "right"
    right.mkdir()
    _, out = _convert(right, components="text,mtp", scale=shrink)
    assert verify(right / "source", out)["mtp_draft_error"]["near_dead"] == 1
    # An artifact of the unshrunk matrix is not this checkpoint's.
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    _, other = _convert(wrong, components="text,mtp")
    with pytest.raises(AssertionError, match="mtp/stem: decoded values differ"):
        verify(right / "source", other)


def test_the_verifiers_report_may_not_replace_what_it_read(tmp_path, monkeypatch):
    from tools.convert.verify_mistral5 import main as verify_main

    _, out = _convert(tmp_path)
    source = tmp_path / "source"
    linked = tmp_path / "linked.json"
    os.link(out, linked)
    arguments = ["--model", str(source), "--artifact", str(out), "--report"]
    for target in (out, linked, source / "params.json", source / "consolidated-00001-of-00001.safetensors"):
        before = target.read_bytes()
        with pytest.raises(SystemExit, match="would overwrite an input"):
            verify_main([*arguments, str(target)])
        assert target.read_bytes() == before

    report = tmp_path / "report.json"
    report.write_text("old", encoding="utf-8")

    def refuse(*_):
        raise OSError("injected")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", refuse)
        with pytest.raises(OSError, match="injected"):
            verify_main([*arguments, str(report)])
    assert report.read_text(encoding="utf-8") == "old" and not list(tmp_path.glob(".report.json.*"))
    verify_main([*arguments, str(report)])
    assert json.loads(report.read_text(encoding="utf-8"))["direct"] > 0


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
    # A GDP matrix with a scale: the design would give its Use mxfp8_stored_v1 too, the artifact declares Q8 alone.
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
