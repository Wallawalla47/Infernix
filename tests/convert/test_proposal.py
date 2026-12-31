from __future__ import annotations

import json
import hashlib

import numpy as np
import pytest
import torch

from tools.convert.model import Model, Parameter
from tools.convert.proposal import add_proposal, vocabulary_fingerprint
from tools.convert.recipe import Recipe
from tools.convert.resources import token_domain
from tools.convert.sources.logical import array_source


_TOKENIZER = {
    "model": {"vocab": {str(i): i for i in range(5)}},
    "added_tokens": [{"id": 5, "content": "<eos>", "special": True}],
}
_CONFIG = {"added_tokens_decoder": {}}


def _resources(tokenizer=_TOKENIZER):
    return {"resource/text/tokenizer.json": json.dumps(tokenizer).encode(),
            "resource/text/tokenizer_config.json": json.dumps(_CONFIG).encode()}


def _sub(path, name):
    (path / name).mkdir()
    return path / name


def _ranking(tmp_path, tokenizer=_TOKENIZER, *, fingerprint=True):
    """ranking.counts.i64 with the manifest the measuring tool writes beside it (bind_ranking adds the fingerprint)."""
    ranking = tmp_path / "ranking.counts.i64"
    np.array([[9, 5, 9, 5, 0, 0, 999, 999], [999] * 8], dtype="<i8").tofile(ranking)
    manifest = {"counts_file": ranking.name}
    if fingerprint:
        manifest["vocabulary_fingerprint"] = vocabulary_fingerprint(tokenizer, _CONFIG)
    (tmp_path / "ranking.manifest.json").write_text(json.dumps(manifest))
    return ranking


def test_proposal_rows_ids_and_uses_follow_final_token_domain(tmp_path):
    head = torch.arange(8 * 4).reshape(8, 4).to(torch.bfloat16)
    count, special = token_domain(_TOKENIZER, _CONFIG, vocab_size=8)
    model = Model(
        {
            "text": {"config": {"vocab_size": 8}},
            "mtp": {"config": {}, "target": "text"},
        },
        resources=_resources(),
        token_count=count,
        special_token_ids=special,
    )
    model.add(Parameter("text/output_head", (8, 4), array_source(head, "head")))
    ranking = _ranking(tmp_path)
    recipe = Recipe(model)
    add_proposal(recipe, ranking=ranking, rows=3)
    ids = model.parameters["proposal/token_ids"].source.values()
    selected = model.parameters["proposal/head"].source.values().reshape(3, 4)
    assert ids.dtype == torch.int32 and ids.tolist() == [0, 2, 5]
    assert torch.equal(selected, head[[0, 2, 5]])
    assert model.parameters["proposal/head"].inputs == ("mtp/final_hidden",)
    assert model.components["text"]["proposal"] == {"domain": "indexed", "rows": 3}


def _proposal_model(head, tokenizer=_TOKENIZER):
    count, special = token_domain(_TOKENIZER, _CONFIG, vocab_size=8)
    model = Model({"text": {"config": {"vocab_size": 8}}, "mtp": {"config": {}, "target": "text"}},
                  resources=_resources(tokenizer), token_count=count, special_token_ids=special)
    model.add(Parameter("text/output_head", (8, 4), array_source(head, "head")))
    return model


def test_ranking_must_record_the_final_tokenizers_vocabulary(tmp_path):
    """RX-746: a tokenizer revision that swapped two ordinary ids keeps every size and permutation check satisfied."""
    head = torch.zeros(8, 4, dtype=torch.bfloat16)
    swapped = {**_TOKENIZER, "model": {"vocab": {**{str(i): i for i in range(5)}, "1": 2, "2": 1}}}
    for ranking, model, message in (
        (_ranking(_sub(tmp_path, "a")), _proposal_model(head, swapped), "another vocabulary"),
        (_ranking(_sub(tmp_path, "b"), fingerprint=False), _proposal_model(head), "records no vocabulary_fingerprint"),
    ):
        with pytest.raises(ValueError, match=message):
            add_proposal(Recipe(model), ranking=ranking, rows=3)
    add_proposal(Recipe(_proposal_model(head)), ranking=_ranking(tmp_path), rows=3)


# Two vocabularies of one size whose sampled tokens (0 and 1) agree and whose tail does not.
_TAIL_SWAPPED = {**_TOKENIZER, "model": {"vocab": {**{str(i): i for i in range(5)}, "3": 4, "4": 3}}}


def _unbound(tmp_path, **record):
    ranking = _ranking(tmp_path, fingerprint=False)
    manifest = tmp_path / "ranking.manifest.json"
    record.update(vocab=8, counts_rows=2, counts_version=1, counts_sha256=hashlib.sha256(ranking.read_bytes()).hexdigest())
    manifest.write_text(json.dumps(record), encoding="utf-8")
    return ranking, manifest


def _tokenizer_file(directory, tokenizer):
    directory.mkdir()
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(json.dumps(_CONFIG), encoding="utf-8")
    return directory / "tokenizer.json"


def test_a_ranking_bound_by_its_top_tokens_is_unverified_and_never_rebound(tmp_path, capsys):
    """RX-746: two vocabularies that agree on the sampled tokens both passed the binding, and the second one replaced
    the first one's fingerprint."""
    from tools.freq_corpus.bind_ranking import bind

    ranking, manifest = _unbound(tmp_path, top_tokens=[{"id": 0, "token": "0"}, {"id": 1, "token": "1"}])
    own, other = _tokenizer_file(tmp_path / "own", _TOKENIZER), _tokenizer_file(tmp_path / "other", _TAIL_SWAPPED)
    bound = bind(manifest, own)
    before = manifest.read_bytes()
    with pytest.raises(ValueError, match="already records vocabulary " + bound):
        bind(manifest, other)
    assert json.loads(before)["vocabulary_evidence"] == "top_tokens"
    assert bind(manifest, own) == bound and manifest.read_bytes() == before
    head = torch.zeros(8, 4, dtype=torch.bfloat16)
    add_proposal(Recipe(_proposal_model(head)), ranking=ranking, rows=3)
    assert "its vocabulary is unverified" in capsys.readouterr().err
    # A manifest that lists nothing to compare is not bound by assertion alone.
    _, empty = _unbound(_sub(tmp_path, "empty"), counts_file="x")
    with pytest.raises(ValueError, match="nothing ties its counts to a tokenizer"):
        bind(empty, own)


def test_a_ranking_is_bound_to_the_tokenizer_of_the_artifact_it_was_measured_with(tmp_path, capsys):
    from tools.artifact.schema import ResourceSpec, TensorSpec
    from tools.artifact.writer import ArtifactWriter
    from tools.freq_corpus.bind_ranking import _head_hash, bind_artifact

    def artifact(name, tokenizer):
        resources = _resources(tokenizer)
        path = tmp_path / name
        with ArtifactWriter(
                path, [*(ResourceSpec(key, len(data)) for key, data in resources.items()),
                       TensorSpec("w", (1, 1), "bf16", "contiguous_le_v1")],
                components={"text": {"config": {}, "resources": {key.rsplit("/", 1)[1]: key for key in resources}}},
                bindings={"text/w": {"object": "w"}}, uses=[]) as writer:
            for key, data in resources.items():
                writer.write_object(key, data)
            writer.write_object("w", bytes(2))
        return path

    model, other = artifact("m.infernix", _TOKENIZER), artifact("other.infernix", _TAIL_SWAPPED)
    # As infernix_token_ranking records it.
    source = {"artifact": model.name, "artifact_bytes": model.stat().st_size, "artifact_head_hash": _head_hash(model)}
    ranking, manifest = _unbound(tmp_path, measured_from=source)
    with pytest.raises(ValueError, match="measured from another file"):
        bind_artifact(manifest, other)
    assert bind_artifact(manifest, model) == vocabulary_fingerprint(_TOKENIZER, _CONFIG)
    assert json.loads(manifest.read_text(encoding="utf-8"))["vocabulary_evidence"] == "measured"
    head = torch.zeros(8, 4, dtype=torch.bfloat16)
    add_proposal(Recipe(_proposal_model(head)), ranking=ranking, rows=3)
    assert "unverified" not in capsys.readouterr().err
    with pytest.raises(ValueError, match="another vocabulary"):
        add_proposal(Recipe(_proposal_model(head, _TAIL_SWAPPED)), ranking=ranking, rows=3)
    ranking.write_bytes(bytes(ranking.stat().st_size))
    with pytest.raises(ValueError, match="counts disagree"):
        add_proposal(Recipe(_proposal_model(head)), ranking=ranking, rows=3)
    _, unnamed = _unbound(_sub(tmp_path, "unnamed"), top_tokens=[])
    with pytest.raises(ValueError, match="does not record the artifact"):
        bind_artifact(unnamed, model)


def test_official_proposal_follows_the_head_the_recipe_finally_has(tmp_path):
    from tools.convert.proposal import add_official_proposal

    head = torch.arange(8 * 4).reshape(8, 4).to(torch.bfloat16)
    replacement = (head + 100).to(torch.bfloat16)
    ranking = _ranking(tmp_path)
    model = _proposal_model(head)
    recipe = Recipe(model)
    recipe.assign("text/output_head", source=array_source(replacement, "replacement"))
    add_official_proposal(recipe, ranking=ranking, rows=3)
    assert torch.equal(model.parameters["proposal/head"].source.values().reshape(3, 4), replacement[[0, 2, 5]])
    # A change after the proposal is added is followed too (an --override runs after it).
    later = (head + 7).to(torch.bfloat16)
    recipe.assign("text/output_head", source=array_source(later, "later"))
    assert torch.equal(model.parameters["proposal/head"].source.values().reshape(3, 4), later[[0, 2, 5]])


def test_shortlist_refuses_negative_counts_and_one_too_small_for_its_required_ids():
    from tools.convert.proposal import select_shortlist

    with pytest.raises(ValueError, match="negative"):
        select_shortlist(np.array([1, np.iinfo(np.int64).min, 999], dtype=np.int64), 1)
    counts = np.array([5, 9, 1, 7], dtype=np.int64)
    with pytest.raises(ValueError, match="required token ids"):
        select_shortlist(counts, 1, force_include=(0, 2))
    assert select_shortlist(counts, 2, force_include=(0, 2)).tolist() == [0, 2]
    assert select_shortlist(counts, 3, force_include=(0, 2)).tolist() == [1, 0, 2]


@pytest.mark.parametrize("extra, missing", [(b"\x00", False), (b"", True)])
def test_token_rank_file_must_be_whole_int32_words(tmp_path, extra, missing):
    from tools.convert.proposal import add_token_rank

    model = _proposal_model(torch.zeros(8, 4, dtype=torch.bfloat16))
    order = tmp_path / "rank.i32"
    data = np.array([5, 0, 1, 2, 3, 4], dtype="<i4").tobytes()
    order.write_bytes(data[:-1] if missing else data + extra)
    with pytest.raises(ValueError, match="whole number of int32"):
        add_token_rank(Recipe(model), order)
    order.write_bytes(data)
    add_token_rank(Recipe(model), order)
