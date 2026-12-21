from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import warnings

import pytest

from tools.artifact.reader import Artifact
from tools.artifact.framing import HEADER, MAGIC, PART_MAGIC
from tools.artifact.schema import (
    ArtifactError,
    ResourceSpec,
    TensorSpec,
    encode_directory,
    parse_directory,
)
from tools.artifact.writer import ArtifactWriter, layout_directory


def _small(path: Path) -> dict:
    specs = [
        TensorSpec("w", (2, 2), "bf16", "contiguous_le_v1"),
        TensorSpec("scale", (), "fp32", "contiguous_le_v1"),
        ResourceSpec("template", 5),
    ]
    components = {
        "text": {
            "config": {"architectures": ["Qwen3_5ForCausalLM"], "hidden_size": 2},
            "resources": {"chat_template.jinja": "template"},
        }
    }
    bindings = {
        "text/weight": {"object": "w"},
        "text/reordered": {
            "parts": [
                {"object": "w", "range": [2, 4]},
                {"object": "w", "range": [0, 2]},
            ]
        },
    }
    uses = [
        {
            "parameter": "text/weight",
            "input": "text/input",
            "activation_policy": "AllowA4",
            "auxiliaries": {"activation_input_divisor": {"object": "scale"}},
        }
    ]
    with ArtifactWriter(
        path, specs, components=components, bindings=bindings, uses=uses
    ) as writer:
        writer.write_object("w", struct.pack("<4H", 0, 0x8000, 0x3F80, 0x7FC1))
        writer.write_object("scale", struct.pack("<f", 2.0))
        writer.write_object("template", b"hello")
        return writer.directory.to_json()


def _rewrite(path: Path, directory: dict) -> None:
    with path.open("r+b") as stream:
        magic, reserve, identity = HEADER.unpack(stream.read(HEADER.size))
        data = encode_directory(directory)
        assert len(data) <= reserve
        stream.seek(HEADER.size)
        stream.write(data + b" " * (reserve - len(data)))


def test_single_file_known_header_payload_and_refs(tmp_path):
    path = tmp_path / "test.ninfer"
    directory = _small(path)
    raw = path.read_bytes()
    magic, json_bytes, identity = HEADER.unpack(raw[:32])
    assert magic == b"NINFER\0\3" and len(identity) == 16
    payload_offset = (32 + json_bytes + 4095) // 4096 * 4096
    assert payload_offset == 4096
    assert raw[payload_offset : payload_offset + 8] == struct.pack(
        "<4H", 0, 0x8000, 0x3F80, 0x7FC1
    )
    assert raw[payload_offset + 8 : payload_offset + 256] == bytes(248)
    assert raw[payload_offset + 256 : payload_offset + 260] == struct.pack("<f", 2)
    assert raw[-5:] == b"hello"
    with Artifact(path) as reader:
        assert reader.directory.to_json() == directory
        assert reader.read_object("template") == b"hello"
        assert reader.read_range(reader.payload_bytes, 0) == b""
        with pytest.raises(ArtifactError, match="exceeds payload"):
            reader.read_range(reader.payload_bytes, 1)


def test_sibling_name_the_platform_reads_as_a_path_is_refused(tmp_path):
    path = tmp_path / "large.ninfer"
    payload = bytes(range(251)) * 110
    with ArtifactWriter(
        path,
        [ResourceSpec("data", len(payload))],
        components={"text": {"config": {}, "resources": {"data": "data"}}},
        bindings={},
        max_file_bytes=12288,
    ) as writer:
        writer.write_object("data", (payload,))
        directory = writer.directory.to_json()
    directory["files"][1]["path"] = "C:large.ninfer.part-0001"
    if os.name == "nt":  # the C: drive's current folder there, not the entry's
        with pytest.raises(ArtifactError, match="sibling filename"):
            parse_directory(directory, entry_name=path.name)
    else:  # a file name like any other
        parse_directory(directory, entry_name=path.name)


def test_shards_use_recorded_names_and_open_only_when_needed(tmp_path):
    path = tmp_path / "large.ninfer"
    payload = bytes(range(251)) * 110
    specs = [ResourceSpec("data", len(payload))]
    with ArtifactWriter(
        path,
        specs,
        components={"text": {"config": {}, "resources": {"data": "data"}}},
        bindings={},
        max_file_bytes=12288,
    ) as writer:
        writer.write_object(
            "data", (payload[:5000], payload[5000:9000], payload[9000:])
        )
        directory = writer.directory.to_json()
        identity = writer.artifact_id
    assert [f["path"] for f in directory["files"]] == [
        None,
        "large.ninfer.part-0001",
        "large.ninfer.part-0002",
        "large.ninfer.part-0003",
    ]
    for index in range(1, 4):
        part = tmp_path / directory["files"][index]["path"]
        assert HEADER.unpack(part.read_bytes()[:32]) == (PART_MAGIC, index, identity)
        assert part.stat().st_size <= 12288
    renamed = tmp_path / "user-chosen-part"
    (tmp_path / directory["files"][1]["path"]).rename(renamed)
    directory["files"][1]["path"] = renamed.name
    _rewrite(path, directory)
    with Artifact(path) as reader:
        assert reader.read_object("data") == payload
        assert (
            b"".join(reader.iter_range(8120, 17300, chunk_bytes=503))
            == payload[8120:25420]
        )

    renamed.unlink()
    with Artifact(path) as reader:
        assert reader.read_range(0, 100) == payload[:100]
        with pytest.raises(FileNotFoundError):
            reader.read_range(8200, 10)


@pytest.mark.parametrize("failure", ["missing", "producer"])
def test_incomplete_or_failed_output_is_not_published(tmp_path, failure):
    path = tmp_path / "failed.ninfer"
    with pytest.raises((ArtifactError, RuntimeError)):
        with ArtifactWriter(
            path,
            [ResourceSpec("r", 20000)],
            components={"text": {"config": {}}},
            bindings={},
            max_file_bytes=12288,
        ) as writer:
            writer.write_region("r", 0, b"abc")
            if failure == "producer":
                raise RuntimeError("source failed")
    assert list(tmp_path.iterdir()) == []


def test_existing_output_is_preserved(tmp_path):
    path = tmp_path / "existing.ninfer"
    path.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        _small(path)
    assert path.read_bytes() == b"old"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda d: d["objects"][1].update(offset=1), id="overlapping-objects"
        ),
        pytest.param(
            lambda d: d["bindings"]["text/reordered"]["parts"][0].update(range=[0, 5]),
            id="binding-outside-parent",
        ),
    ],
)
def test_directory_rejects_invalid_structure(tmp_path, change):
    directory = _small(tmp_path / "base.ninfer")
    change(directory)
    with pytest.raises(ArtifactError):
        parse_directory(directory)


def _load_forms(path: Path) -> dict:
    """A 2 x 64 BF16 weight whose Use permits both load forms, its scale plane one BF16 word a 32 weights."""
    specs = [
        TensorSpec("w", (2, 64), "bf16", "contiguous_le_v1"),
        TensorSpec("w_scale", (2, 2), "bf16", "contiguous_le_v1"),
        TensorSpec("f", (2, 64), "fp32", "contiguous_le_v1"),
    ]
    components = {"text": {"config": {"architectures": ["MistralLarge5ForCausalLM"], "hidden_size": 64}}}
    bindings = {"text/weight": {"object": "w"}, "text/float": {"object": "f"},
                "text/half": {"parts": [{"object": "w", "range": [64, 128]}]}}
    uses = [{"parameter": "text/weight", "input": "text/input", "activation_policy": "A16Only",
             "load_forms": ["q8_g32_canonical_v1", "mxfp8_stored_v1"],
             "auxiliaries": {"weight_scale": {"object": "w_scale"}}}]
    with ArtifactWriter(path, specs, components=components, bindings=bindings, uses=uses) as writer:
        writer.write_object("w", bytes(256))
        writer.write_object("w_scale", struct.pack("<4H", 0x3F80, 0x3F80, 0x4000, 0x3F00))
        writer.write_object("f", bytes(512))
        return writer.directory.to_json()


def test_load_forms_are_declared_per_use(tmp_path):
    directory = _load_forms(tmp_path / "forms.infernix")
    parsed = parse_directory(directory)
    assert parsed.uses[0]["load_forms"] == ["q8_g32_canonical_v1", "mxfp8_stored_v1"]
    # Q8 alone needs no scale plane, and a binding of whole 32-element groups inside an object may take it.
    directory["uses"].append({"parameter": "text/half", "input": "text/input", "load_forms": ["q8_g32_canonical_v1"]})
    parse_directory(directory)
    # A second Use of a parameter (a head read by two inputs) must declare the same forms: they convert its words.
    second = {"parameter": "text/half", "input": "mtp/input", "load_forms": ["q8_g32_canonical_v1"]}
    directory["uses"].append(second)
    parse_directory(directory)
    for forms in (None, ["mxfp8_stored_v1"]):
        if forms is None:
            second.pop("load_forms")
        else:  # valid on its own (its 64 weights' two scale words), but not the first Use's forms
            second["load_forms"] = forms
            second["auxiliaries"] = {"weight_scale": {"parts": [{"object": "w_scale", "range": [2, 4]}]}}
        with pytest.raises(ArtifactError, match="different load forms"):
            parse_directory(directory)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda u: u.update(load_forms=["q4_g64"]), id="unknown-form"),
        pytest.param(lambda u: u.update(load_forms=[]), id="empty"),
        pytest.param(lambda u: u.update(load_forms=["q8_g32_canonical_v1"] * 2), id="duplicate"),
        pytest.param(lambda u: u.pop("auxiliaries"), id="mxfp8-without-scales"),
        pytest.param(lambda u: u["auxiliaries"].update(weight_scale={"parts": [{"object": "w_scale", "range": [0, 3]}]}),
                     id="scale-count"),
        pytest.param(lambda u: u.update(parameter="text/float"), id="fp32-weight"),
        pytest.param(lambda u: u.update(parameter="text/half", load_forms=["q8_g32_canonical_v1"]), id="half-ok"),
    ],
)
def test_load_forms_refuse_what_the_loader_cannot_convert(tmp_path, change):
    directory = _load_forms(tmp_path / "forms.infernix")
    change(directory["uses"][0])
    if directory["uses"][0]["parameter"] == "text/half":
        parse_directory(directory)  # the control: whole groups of a BF16 object
        directory["bindings"]["text/half"] = {"parts": [{"object": "w", "range": [48, 112]}]}
    with pytest.raises(ArtifactError):
        parse_directory(directory)


def test_unknown_codec_is_deferred_until_object_is_consumed(tmp_path):
    path = tmp_path / "future.ninfer"
    directory = _small(path)
    directory["objects"][0]["format"] = "future_codec"
    _rewrite(path, directory)
    with Artifact(path) as reader:
        assert reader.read_object("template") == b"hello"
        with pytest.raises(ArtifactError, match="future_codec"):
            reader.read_object("w")


def test_default_file_limit_accounts_for_framing():
    size = 32_000_000_000
    description = {
        "components": {"text": {"config": {}}},
        "bindings": {},
        "uses": [],
        "objects": [
            {
                "id": "r",
                "kind": "resource",
                "encoding": "raw_bytes_v1",
                "offset": 0,
                "bytes": size,
            }
        ],
    }
    directory, _, start = layout_directory("large.ninfer", description, size)
    assert len(directory.files) == 2
    assert start + directory.files[0].payload_bytes <= size
    assert 4096 + directory.files[1].payload_bytes <= size
    description["objects"][0]["bytes"] = size - start
    directory, _, same_start = layout_directory(
        "small.ninfer", description, size - start
    )
    assert same_start == start and len(directory.files) == 1
    with pytest.raises(ArtifactError):
        layout_directory("small.ninfer", description, 1 << 64)


def _companion_directory(path: Path, *, target: str | None = "text", uses=None) -> dict:
    component = {"config": {"architectures": ["Qwen4ExpDFlash2"]}}
    if target is not None:
        component["target"] = target
    uses = [{"parameter": "text/output_head", "input": "dflash2/final_hidden"}] if uses is None else uses
    with ArtifactWriter(
        path,
        [TensorSpec("w", (2, 2), "bf16", "contiguous_le_v1")],
        components={"dflash2": component},
        bindings={"dflash2/feature_projection": {"object": "w"}},
        uses=uses,
    ) as writer:
        writer.write_object("w", struct.pack("<4H", 0, 0x8000, 0x3F80, 0x7FC1))
        return writer.directory.to_json()


def test_companion_artifact_targets_the_text_it_is_loaded_beside(tmp_path):
    # No text component: its component targets the main artifact's text, and its Uses may name the
    # target's parameters (the loader checks them against that artifact).
    directory = _companion_directory(tmp_path / "drafter.infernix")
    parse_directory(directory)
    with Artifact(tmp_path / "drafter.infernix") as reader:
        assert reader.read_object("w") == struct.pack("<4H", 0, 0x8000, 0x3F80, 0x7FC1)
    # No component declaring a target makes a standalone artifact (a DSpine drafter), checked as a main artifact:
    # its Uses may name only its own parameters.
    without_target = dict(directory, components={"dflash2": {"config": {}}})
    with pytest.raises(ArtifactError, match="missing parameter"):
        parse_directory(without_target)
    standalone = dict(without_target, uses=[])
    parse_directory(standalone)
    # A component that targets anything but text, with no text, is still a broken companion.
    with pytest.raises(ArtifactError, match="companion"):
        parse_directory(dict(directory, components={"dflash2": {"config": {}, "target": "vision"}}))


def test_main_artifact_uses_name_only_its_own_parameters(tmp_path):
    directory = _small(tmp_path / "base.ninfer")
    directory["uses"].append({"parameter": "text/output_head", "input": "dflash2/final_hidden"})
    with pytest.raises(ArtifactError, match="missing parameter"):
        parse_directory(directory)


def test_compare_matches_bindings_by_name_and_bytes(tmp_path):
    # A reconversion that changes one parameter and adds another: tools.artifact.inspect --compare
    # names exactly those, while an object that only moved (a new object precedes it) compares equal.
    from tools.artifact.inspect import compare_artifacts

    def write(path: Path, *, word: int, added: bool) -> None:
        specs = [TensorSpec("added", (128,), "bf16", "contiguous_le_v1")] if added else []
        specs += [
            TensorSpec("a", (2, 2), "bf16", "contiguous_le_v1"),
            TensorSpec("b", (4,), "bf16", "contiguous_le_v1"),
            ResourceSpec("template", 5),
        ]
        components = {"text": {"config": {"hidden_size": 2}, "resources": {"chat_template.jinja": "template"}}}
        bindings = {"text/a": {"object": "a"}, "text/b": {"object": "b"}}
        if added:
            bindings["text/added"] = {"object": "added"}
        uses = [{"parameter": "text/a", "input": "text/input", "activation_policy": "A16Only"}]
        with ArtifactWriter(path, specs, components=components, bindings=bindings, uses=uses) as writer:
            if added:
                writer.write_object("added", bytes(256))
            writer.write_object("a", struct.pack("<4H", 1, 2, 3, 4))
            writer.write_object("b", struct.pack("<4H", word, 6, 7, 8))
            writer.write_object("template", b"hello")

    write(tmp_path / "old.infernix", word=5, added=False)
    write(tmp_path / "new.infernix", word=9, added=True)
    with Artifact(tmp_path / "new.infernix") as new, Artifact(tmp_path / "old.infernix") as old:
        assert new.object("a").offset != old.object("a").offset
        report = compare_artifacts(new, old)
    assert report["differing_bindings"] == ["text/b"] and report["identical_bindings"] == 1
    assert report["only_in_first"] == ["text/added"] and report["only_in_second"] == []
    assert report["components_equal"] and report["metadata_equal"]
    assert report["differing_uses"] == [] and report["differing_resources"] == []
    assert report["resources_only_in_one"] == []


def test_compare_uses_without_activation_policy(tmp_path):
    # activation_policy is optional in a use: --compare reads an absent one as absent, equal to another
    # absent one and different from a present one.
    from tools.artifact.inspect import compare_artifacts

    def write(path: Path, policy: str | None) -> None:
        specs = [TensorSpec("a", (2, 2), "bf16", "contiguous_le_v1"), ResourceSpec("template", 5)]
        components = {"text": {"config": {"hidden_size": 2}, "resources": {"chat_template.jinja": "template"}}}
        use = {"parameter": "text/a", "input": "text/input"}
        if policy is not None:
            use["activation_policy"] = policy
        with ArtifactWriter(path, specs, components=components, bindings={"text/a": {"object": "a"}}, uses=[use]) as writer:
            writer.write_object("a", struct.pack("<4H", 1, 2, 3, 4))
            writer.write_object("template", b"hello")

    write(tmp_path / "bare.infernix", None)
    write(tmp_path / "bare2.infernix", None)
    write(tmp_path / "policy.infernix", "A16Only")
    with Artifact(tmp_path / "bare.infernix") as bare, Artifact(tmp_path / "bare2.infernix") as bare2:
        assert compare_artifacts(bare, bare2)["differing_uses"] == []
    with Artifact(tmp_path / "bare.infernix") as bare, Artifact(tmp_path / "policy.infernix") as policy:
        assert compare_artifacts(bare, policy)["differing_uses"] == ["text/a@text/input"]
        assert compare_artifacts(policy, bare)["differing_uses"] == ["text/a@text/input"]


def test_compare_names_a_use_whose_load_forms_differ(tmp_path):
    from tools.artifact.inspect import compare_artifacts

    directory = _load_forms(tmp_path / "both.infernix")
    _load_forms(tmp_path / "same.infernix")
    with Artifact(tmp_path / "both.infernix") as both, Artifact(tmp_path / "same.infernix") as same:
        assert compare_artifacts(both, same)["differing_uses"] == []
    directory["uses"][0]["load_forms"] = ["mxfp8_stored_v1"]
    _rewrite(tmp_path / "same.infernix", directory)
    with Artifact(tmp_path / "both.infernix") as both, Artifact(tmp_path / "same.infernix") as one:
        assert compare_artifacts(both, one)["differing_uses"] == ["text/weight@text/input"]


def _sharded_writer(path: Path) -> ArtifactWriter:
    payload = bytes(range(251)) * 110
    writer = ArtifactWriter(
        path,
        [ResourceSpec("data", len(payload))],
        components={"text": {"config": {}, "resources": {"data": "data"}}},
        bindings={},
        max_file_bytes=12288,
    )
    writer.write_object("data", payload)
    return writer


def _locked_unlink(monkeypatch, locked):
    """Path.unlink refuses the names ``locked`` accepts, like a scanner holding them open."""
    real = Path.unlink

    def unlink(self, *args, **kwargs):
        if locked(self):
            raise PermissionError(13, "locked", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)


def test_a_blocked_staging_deletion_after_publication_keeps_the_published_artifact(tmp_path, monkeypatch, capsys):
    path = tmp_path / "large.ninfer"
    writer = _sharded_writer(path)
    _locked_unlink(monkeypatch, lambda p: p.name.endswith(".tmp"))

    # Reporting is independent of the warnings filter: even warnings-as-errors must not fail a published artifact.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        writer.finish()
    assert "staging file" in capsys.readouterr().err
    assert writer.committed
    writer.abort()  # a later cleanup (the with block's, a caller's) must not remove what is published

    monkeypatch.undo()
    with Artifact(path) as reader:
        assert reader.read_object("data") == bytes(range(251)) * 110
    assert len(list(tmp_path.glob("*.tmp"))) == 4  # only the hidden staging names remain, reported above


def test_a_failure_before_publication_removes_every_owned_file_and_keeps_the_error(tmp_path, monkeypatch, capsys):
    path = tmp_path / "large.ninfer"
    writer = _sharded_writer(path)
    real_link = os.link
    links = []

    def link(source, target, *args, **kwargs):
        if len(links) == 2:  # the entry file, linked last
            raise OSError("no more links")
        links.append(target)
        return real_link(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "link", link)
    first = writer._temporary[0]
    _locked_unlink(monkeypatch, lambda p: p == first)

    # Under warnings-as-errors the cleanup report must neither replace the publication error nor stop the removal
    # of the files after the one that is locked.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(OSError, match="no more links"):
            writer.finish()
    assert "was not removed" in capsys.readouterr().err
    assert not writer.committed

    # Everything but the locked staging name is gone, the published shards included.
    assert sorted(p.name for p in tmp_path.iterdir()) == [first.name]
    monkeypatch.undo()
    first.unlink()
