"""Use auxiliaries in refresh and graft: shared divisors, and sliced (parts) bindings."""

from __future__ import annotations

from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec, binding_parts
from tools.artifact.writer import ArtifactWriter
from tools.convert.graft import Graft
from tools.convert.refresh import refresh

BF16 = ("bf16", "contiguous_le_v1")
OLD_WEIGHT = struct.pack("<4H", 1, 2, 3, 4)
NEW_WEIGHT = struct.pack("<4H", 5, 6, 7, 8)


def _scalar(artifact: Artifact, binding: dict) -> float:
    ((object_id, begin, end),) = binding_parts(binding, artifact.by_id)
    assert end == begin + 1
    return struct.unpack_from("<f", artifact.read_object(object_id), begin * 4)[0]


def _write(path: Path, *, text_binding: dict, mtp_binding: dict) -> None:
    """text and mtp each bind a 2x2 weight; each has one Use with an FP32 activation input divisor."""
    specs = [
        TensorSpec("w_text", (2, 2), *BF16),
        TensorSpec("w_mtp", (2, 2), *BF16),
        TensorSpec("div_a", (2,), "fp32", "contiguous_le_v1"),
        TensorSpec("div_b", (2,), "fp32", "contiguous_le_v1"),
    ]
    uses = [
        {"parameter": "text/w", "input": "text/x", "auxiliaries": {"activation_input_divisor": text_binding}},
        {"parameter": "mtp/w", "input": "text/x", "auxiliaries": {"activation_input_divisor": mtp_binding}},
    ]
    with ArtifactWriter(
        path,
        specs,
        components={"text": {"config": {}}, "mtp": {"config": {}}},
        bindings={"text/w": {"object": "w_text"}, "mtp/w": {"object": "w_mtp"}},
        uses=uses,
    ) as writer:
        writer.write_object("w_text", OLD_WEIGHT)
        writer.write_object("w_mtp", OLD_WEIGHT)
        writer.write_object("div_a", struct.pack("<2f", 1.0, 3.0))
        writer.write_object("div_b", struct.pack("<2f", 5.0, 7.0))


def _refresh(existing: Artifact, output: Path) -> dict:
    """Refresh mtp with a stub recipe that converts w_mtp and re-prepares the divisors with new values."""

    class Produce:
        def produce(self, out):
            out.write_bytes(0, NEW_WEIGHT)

    job = SimpleNamespace(
        spec=TensorSpec("w_mtp", (2, 2), *BF16),
        prepared=Produce(),
        parameters=("mtp/w",),
        sources=(),
        method_name="stub",
        method_parameters={},
    )
    prepared = SimpleNamespace(
        weights=(job,),
        bindings={"mtp/w": {"object": "w_mtp"}, "text/w": {"object": "w_text"}},
        uses=tuple(existing.directory.uses),
        auxiliaries=tuple(
            (TensorSpec(name, (2,), "fp32", "contiguous_le_v1"), struct.pack("<2f", *values))
            for name, values in (("div_a", (2.0, 6.0)), ("div_b", (10.0, 14.0)))
        ),
    )
    recipe = SimpleNamespace(prepare=lambda **_: prepared)
    model = SimpleNamespace(components=existing.directory.components, parameters={"mtp/w": 0, "text/w": 0})
    return refresh(model, recipe, existing, output, components=["mtp"], sources={})


def test_refresh_refuses_a_divisor_a_kept_use_shares(tmp_path):
    existing_path = tmp_path / "existing.infernix"
    _write(existing_path, text_binding={"parts": [{"object": "div_a", "range": [0, 1]}]}, mtp_binding={"parts": [{"object": "div_a", "range": [1, 2]}]})
    with Artifact(existing_path) as existing:
        with pytest.raises(ValueError, match="shares a refreshed auxiliary"):
            _refresh(existing, tmp_path / "refreshed.infernix")
    assert not (tmp_path / "refreshed.infernix").exists()


def test_refresh_replaces_a_sliced_divisor_only_the_refreshed_use_reads(tmp_path):
    existing_path = tmp_path / "existing.infernix"
    sliced = {"parts": [{"object": "div_b", "range": [1, 2]}]}
    _write(existing_path, text_binding={"parts": [{"object": "div_a", "range": [0, 1]}]}, mtp_binding=sliced)
    output = tmp_path / "refreshed.infernix"
    # A file at the report's old fixed staging name is not this invocation's: it stays, and the report appears.
    foreign = tmp_path / "refreshed.infernix.conversion.json.tmp"
    foreign.write_text("someone else's")
    with Artifact(existing_path) as existing:
        _refresh(existing, output)
    assert foreign.read_text() == "someone else's"
    assert (tmp_path / "refreshed.infernix.conversion.json").is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "existing.infernix",
        "refreshed.infernix",
        "refreshed.infernix.conversion.json",
        "refreshed.infernix.conversion.json.tmp",
    ]
    with Artifact(existing_path) as old, Artifact(output) as new:
        text_use, mtp_use = new.directory.uses
        # The kept text Use still resolves to the existing artifact's divisor...
        assert _scalar(new, text_use["auxiliaries"]["activation_input_divisor"]) == 1.0
        assert new.read_object("div_a") == old.read_object("div_a")
        assert new.read_object("w_text") == OLD_WEIGHT
        # ...and the refreshed Use's sliced divisor takes the recipe's new value.
        assert _scalar(new, mtp_use["auxiliaries"]["activation_input_divisor"]) == 14.0
        assert new.read_object("w_mtp") == NEW_WEIGHT


def _check_graft(tmp_path, monkeypatch, stored_shape, *, sliced_weight=False):
    """Graft.check of a dflash2/w stored with ``stored_shape`` against a (2, 4) parameter."""
    elements = stored_shape[0] * stored_shape[1]
    path = tmp_path / "source.infernix"
    binding = {"parts": [{"object": "w", "range": [0, elements]}]} if sliced_weight else {"object": "w"}
    with ArtifactWriter(
        path,
        [TensorSpec("w", stored_shape, *BF16)],
        components={"text": {"config": {}}, "dflash2": {"config": {}}},
        bindings={"dflash2/w": binding},
        uses=[{"parameter": "dflash2/w", "input": "dflash2/x"}],
    ) as writer:
        writer.write_object("w", bytes(2 * elements))
    parameter = SimpleNamespace(shape=(2, 4), inputs=("dflash2/x",))
    monkeypatch.setattr("tools.convert.graft.draft_parameters", lambda *_: {"dflash2/w": parameter})
    model = SimpleNamespace(grafted={"dflash2"}, components={"dflash2": {"config": {}}}, config={})
    with Artifact(path) as source:
        Graft.read(source, "dflash2").check(model)


def test_graft_check_accepts_the_stored_shape(tmp_path, monkeypatch):
    _check_graft(tmp_path, monkeypatch, (2, 4))


def test_graft_check_refuses_a_whole_object_of_equal_elements_and_another_shape(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r"grafted dflash2/w: stored shape \(4, 2\)"):
        _check_graft(tmp_path, monkeypatch, (4, 2))


def test_graft_check_accepts_a_sliced_binding_of_another_object_shape(tmp_path, monkeypatch):
    _check_graft(tmp_path, monkeypatch, (4, 2), sliced_weight=True)


def test_graft_remaps_a_sliced_auxiliary_and_keeps_its_range(tmp_path):
    source_path = tmp_path / "source.infernix"
    sliced = {"parts": [{"object": "div_b", "range": [1, 2]}]}
    # The drafter (here "dflash2" in the place of "mtp") has its own divisor object.
    specs = [
        TensorSpec("w", (2, 2), *BF16),
        TensorSpec("div_b", (2,), "fp32", "contiguous_le_v1"),
    ]
    with ArtifactWriter(
        source_path,
        specs,
        components={"text": {"config": {}}, "dflash2": {"config": {}}},
        bindings={"dflash2/w": {"object": "w"}},
        uses=[
            {
                "parameter": "dflash2/w",
                "input": "dflash2/x",
                "auxiliaries": {"activation_input_divisor": sliced},
            }
        ],
    ) as writer:
        writer.write_object("w", OLD_WEIGHT)
        writer.write_object("div_b", struct.pack("<2f", 5.0, 7.0))

    with Artifact(source_path) as source:
        graft = Graft.read(source, "dflash2")
        assert graft.objects == ("div_b", "w")
        specs, bindings, uses, copies = graft.place(10)
        new_ids = {old: new for new, old in copies}
        binding = uses[0]["auxiliaries"]["activation_input_divisor"]
        assert binding == {"parts": [{"object": new_ids["div_b"], "range": [1, 2]}]}
        assert bindings["dflash2/w"] == {"object": new_ids["w"]}

        grafted_path = tmp_path / "grafted.infernix"
        with ArtifactWriter(
            grafted_path,
            specs,
            components={"text": {"config": {}}, "dflash2": {"config": {}}},
            bindings=bindings,
            uses=uses,
        ) as writer:
            for new, old in copies:
                writer.write_object(new, source.iter_object(old))
        with Artifact(grafted_path) as grafted:
            original = source.directory.uses[0]["auxiliaries"]["activation_input_divisor"]
            assert _scalar(grafted, binding) == _scalar(source, original) == 7.0


def _refresh_with(existing: Artifact, output: Path, model, *, overrides=None, recipe=None) -> dict:
    class Produce:
        def produce(self, out):
            out.write_bytes(0, NEW_WEIGHT)

    job = SimpleNamespace(
        spec=TensorSpec("w_mtp", (2, 2), *BF16), prepared=Produce(), parameters=("mtp/w",), sources=(),
        method_name="stub", method_parameters={},
    )
    prepared = SimpleNamespace(
        weights=(job,), bindings={"mtp/w": {"object": "w_mtp"}, "text/w": {"object": "w_text"}},
        uses=tuple(existing.directory.uses),
        auxiliaries=tuple(
            (TensorSpec(name, (2,), "fp32", "contiguous_le_v1"), struct.pack("<2f", *values))
            for name, values in (("div_a", (2.0, 6.0)), ("div_b", (10.0, 14.0)))
        ),
    )
    recipe = recipe or SimpleNamespace(prepare=lambda **_: prepared)
    return refresh(model, recipe, existing, output, components=["mtp"], sources={}, resource_overrides=overrides)


def _existing(tmp_path, *, mtp_config=None, text_config=None, resources=None) -> Path:
    path = tmp_path / "existing.infernix"
    specs = [TensorSpec("w_text", (2, 2), *BF16), TensorSpec("w_mtp", (2, 2), *BF16)]
    components = {"text": {"config": text_config or {}}, "mtp": {"config": mtp_config or {}}}
    if resources:
        from tools.artifact.schema import ResourceSpec

        specs.append(ResourceSpec("r_template", len(resources)))
        components["text"]["resources"] = {"chat_template.jinja": "r_template"}
    with ArtifactWriter(path, specs, components=components,
                        bindings={"text/w": {"object": "w_text"}, "mtp/w": {"object": "w_mtp"}}, uses=[]) as writer:
        writer.write_object("w_text", OLD_WEIGHT)
        writer.write_object("w_mtp", OLD_WEIGHT)
        if resources:
            writer.write_object("r_template", resources)
    return path


def _model(existing: Artifact, changes=None):
    components = {name: {**record, "config": dict(record.get("config", {}))} for name, record in existing.directory.components.items()}
    for (component, key), value in (changes or {}).items():
        components[component]["config"][key] = value
    return SimpleNamespace(components=components, parameters={"mtp/w": 0, "text/w": 0}, resources={})


def test_refresh_refuses_a_refreshed_component_whose_configuration_changed(tmp_path):
    path = _existing(tmp_path, mtp_config={"rms_norm_eps": 1e-6})
    with Artifact(path) as existing:
        with pytest.raises(ValueError, match="rms_norm_eps"):
            _refresh_with(existing, tmp_path / "out.infernix", _model(existing, {("mtp", "rms_norm_eps"): 1e-4}))
        assert not (tmp_path / "out.infernix").exists()
        _refresh_with(existing, tmp_path / "out.infernix", _model(existing))  # the same configuration refreshes


def test_refresh_compares_uses_as_records_not_as_member_order(tmp_path):
    """RX-771: the same Use records with their members in another order are equal, whatever order sorts them."""
    path = tmp_path / "existing.infernix"
    specs = [TensorSpec("w_text", (2, 2), *BF16), TensorSpec("w_mtp", (2, 2), *BF16),
             TensorSpec("div_a", (2,), "fp32", "contiguous_le_v1"), TensorSpec("div_b", (2,), "fp32", "contiguous_le_v1")]
    uses = [
        {"parameter": "mtp/w", "input": "mtp/x1", "auxiliaries": {"activation_input_divisor": {"object": "div_b"}}},
        {"parameter": "mtp/w", "input": "mtp/x2", "auxiliaries": {"activation_input_divisor": {"object": "div_a"}}},
    ]
    with ArtifactWriter(path, specs, components={"text": {"config": {}}, "mtp": {"config": {}}},
                        bindings={"text/w": {"object": "w_text"}, "mtp/w": {"object": "w_mtp"}}, uses=uses) as writer:
        for name in ("w_text", "w_mtp"):
            writer.write_object(name, OLD_WEIGHT)
        writer.write_object("div_a", struct.pack("<2f", 1.0, 3.0))
        writer.write_object("div_b", struct.pack("<2f", 5.0, 7.0))
    with Artifact(path) as existing:
        reordered = [{key: use[key] for key in ("auxiliaries", "input", "parameter")} for use in existing.directory.uses]

        class Produce:
            def produce(self, out):
                out.write_bytes(0, NEW_WEIGHT)

        job = SimpleNamespace(spec=TensorSpec("w_mtp", (2, 2), *BF16), prepared=Produce(), parameters=("mtp/w",),
                              sources=(), method_name="stub", method_parameters={})
        prepared = SimpleNamespace(
            weights=(job,), bindings={"mtp/w": {"object": "w_mtp"}, "text/w": {"object": "w_text"}}, uses=tuple(reordered),
            auxiliaries=tuple((TensorSpec(n, (2,), "fp32", "contiguous_le_v1"), struct.pack("<2f", 0.0, 0.0))
                              for n in ("div_a", "div_b")))
        model = SimpleNamespace(components=existing.directory.components, parameters={"mtp/w": 0, "text/w": 0}, resources={})
        refresh(model, SimpleNamespace(prepare=lambda **_: prepared), existing, tmp_path / "out.infernix",
                components=["mtp"], sources={})


def test_refresh_refuses_one_side_of_the_text_head_and_the_fold_derived_from_it(tmp_path):
    """RX-1386: DSpark's Fold and FoldBias are derived from the text unembedding."""
    old = SimpleNamespace(components={"text": {}, "dspark": {}}, bindings={"dspark/markov/fold": {}, "text/w": {}},
                          uses=[])
    existing = SimpleNamespace(directory=old)
    model = SimpleNamespace(components=old.components)
    for components in (["text"], ["dspark"]):
        with pytest.raises(ValueError, match="derive from the text head"):
            refresh(model, None, existing, tmp_path / "out.infernix", components=components, sources={})
    # Both together pass this check (and then fail later, on what this stub lacks); an artifact without the Fold does
    # not care.
    with pytest.raises(Exception) as raised:
        refresh(model, None, existing, tmp_path / "out.infernix", components=["text", "dspark"], sources={})
    assert "derive from the text head" not in str(raised.value)
    plain = SimpleNamespace(directory=SimpleNamespace(components={"text": {}, "dspark": {}}, bindings={}, uses=[]))
    with pytest.raises(Exception) as raised:
        refresh(model, None, plain, tmp_path / "out.infernix", components=["text"], sources={})
    assert "derive from the text head" not in str(raised.value)


def test_refresh_refuses_a_one_sided_execution_setting(tmp_path):
    """RX-770: an expert_a4_activations only one side states changes the runtime's activation default."""
    path = _existing(tmp_path, text_config={"ngram_table": {"rows": 4, "volume_id": "aa" * 16}})
    with Artifact(path) as existing:
        model = _model(existing, {("text", "expert_a4_activations"): "optional"})
        with pytest.raises(ValueError, match="expert_a4_activations"):
            _refresh_with(existing, tmp_path / "out.infernix", model)
        assert not (tmp_path / "out.infernix").exists()
    other = tmp_path / "other"
    other.mkdir()
    path = _existing(other, text_config={"expert_a4_activations": "optional"})
    with Artifact(path) as existing:
        with pytest.raises(ValueError, match="expert_a4_activations"):
            _refresh_with(existing, other / "out.infernix", _model(existing, {("text", "expert_a4_activations"): None}))
        _refresh_with(existing, other / "out.infernix", _model(existing))  # both state it: refreshes


def test_refresh_keeps_a_configuration_the_converter_has_since_extended(tmp_path, capsys):
    """A field the current converter adds (an artifact converted before it existed) is not a changed value: the
    refresh keeps the artifact's record and says so (the Qwen4-35B MTP refresh route)."""
    path = _existing(tmp_path, mtp_config={"rms_norm_eps": 1e-6})
    with Artifact(path) as existing:
        _refresh_with(existing, tmp_path / "out.infernix", _model(existing, {("mtp", "added_since"): 3}))
    assert (tmp_path / "out.infernix").exists()
    assert "added_since" in capsys.readouterr().out


def test_refresh_keeps_the_artifacts_ngram_volume_and_refuses_another_reuse(tmp_path):
    path = _existing(tmp_path, text_config={"ngram_table": {"rows": 4, "volume_id": "aa" * 16}})
    with Artifact(path) as existing:
        other = {"rows": 4, "volume_id": "bb" * 16}
        with pytest.raises(ValueError, match="keeps the artifact's n-gram volume"):
            _refresh_with(existing, tmp_path / "out.infernix", _model(existing, {("text", "ngram_table"): other}))
        same = {"rows": 4, "volume_id": "aa" * 16}
        _refresh_with(existing, tmp_path / "out.infernix", _model(existing, {("text", "ngram_table"): same}))


def test_refresh_refuses_a_resource_override_it_would_ignore(tmp_path):
    path = _existing(tmp_path, resources=b"old template")
    with Artifact(path) as existing:
        model = _model(existing)
        model.components["text"]["resources"] = {"chat_template.jinja": "resource/text/chat_template.jinja"}
        model.resources = {"resource/text/chat_template.jinja": b"new template"}
        with pytest.raises(ValueError, match="chat_template.jinja"):
            _refresh_with(existing, tmp_path / "out.infernix", model, overrides={"chat_template.jinja": "x"})
        _refresh_with(existing, tmp_path / "unused.infernix", model)  # no override requested: nothing to compare
        model.resources = {"resource/text/chat_template.jinja": b"old template"}
        _refresh_with(existing, tmp_path / "same.infernix", model, overrides={"chat_template.jinja": "x"})


def test_refresh_prepares_only_the_refreshed_jobs(tmp_path):
    path = _existing(tmp_path)
    seen = []

    def prepare(**kwargs):
        seen.append(kwargs["only"])
        raise StopIteration

    with Artifact(path) as existing:
        with pytest.raises(StopIteration):
            _refresh_with(existing, tmp_path / "out.infernix", _model(existing), recipe=SimpleNamespace(prepare=prepare))
    only = seen[0]
    assert only(["mtp/w"]) and only(["text/w", "mtp/x"]) and not only(["text/w"])


def test_the_quasar_graft_keeps_sliced_auxiliary_bindings(tmp_path):
    from tools.convert.quasar_nvfp4 import _collect_dflash2

    path = tmp_path / "donor.infernix"
    specs = [TensorSpec("w", (2, 2), *BF16), TensorSpec("div", (2,), "fp32", "contiguous_le_v1")]
    sliced = {"parts": [{"object": "div", "range": [1, 2]}]}
    with ArtifactWriter(
        path, specs,
        components={"text": {"config": {}}, "dflash2": {"config": {}}},
        bindings={"dflash2/w": {"object": "w"}},
        uses=[{"parameter": "dflash2/w", "input": "dflash2/x", "auxiliaries": {"activation_input_divisor": sliced}}],
    ) as writer:
        writer.write_object("w", OLD_WEIGHT)
        writer.write_object("div", struct.pack("<2f", 1.0, 3.0))
    with Artifact(path) as donor:
        graft = _collect_dflash2(donor)
        new_div = graft["id_map"]["div"]
        assert graft["old_ids"] == ["div", "w"]
        (use,) = graft["uses"]
        # The slice keeps its range; only the object id moves, and the copied object is the one it names.
        assert use["auxiliaries"]["activation_input_divisor"] == {"parts": [{"object": new_div, "range": [1, 2]}]}
        assert {spec.id for spec in graft["specs"]} == set(graft["id_map"].values())
