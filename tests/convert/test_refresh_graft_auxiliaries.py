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
