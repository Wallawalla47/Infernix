"""The 8-bit text with the NVFP4 release's vision tower and drafter: the components' words are the ones beside the NVFP4 text."""

import hashlib
import json

import pytest

from tests.convert.test_muse_glimmer import _raw, _weights
from tests.convert.test_muse_glimmer_assistant import _fixture as _drafter_fixture
from tests.convert.test_muse_glimmer_vision import _fixture as _vision_fixture
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import muse_glimmer as m, muse_glimmer_assistant as a, muse_glimmer_nvfp4 as nvfp4, muse_glimmer_vision as v
from tools.convert.__main__ import main

_COMPONENTS = "text,vision,dflash2"


def _sources(tmp_path, monkeypatch):
    """The BF16 release, the NVFP4 one with its tower, and the drafter, each small and pinned, of one geometry."""
    bf16, release = tmp_path / "bf16", tmp_path / "nvfp4"
    bf16.mkdir()
    release.mkdir()
    _, draft, _ = _drafter_fixture(tmp_path, monkeypatch, whole=True)
    _vision_fixture(release, monkeypatch)
    raw = _raw()
    raw["text_config"].update({key: m._FIELDS[key] for key in raw["text_config"].keys() & m._FIELDS.keys()})
    config = m.text_config(raw)
    _weights(bf16, config)
    name = m._shard_name(1)
    shard = bf16 / name
    (bf16 / "model.safetensors").rename(shard)
    index = {"weight_map": dict.fromkeys((stored for _, stored, _, _ in m._text_specs(config)), name)}
    files = {"config.json": json.dumps(raw).encode(), "model.safetensors.index.json": json.dumps(index).encode()}
    for leaf, data in files.items():
        (bf16 / leaf).write_bytes(data)
    monkeypatch.setattr(m, "_SMALL_FILES", {leaf: hashlib.sha256(data).hexdigest() for leaf, data in files.items()})
    monkeypatch.setattr(m, "_SHARDS", ((shard.stat().st_size, hashlib.sha256(shard.read_bytes()).hexdigest()),))
    monkeypatch.setattr(m, "_load_resources", lambda root, config: ({}, {}, config["vocab_size"], ()))
    return bf16, release, draft


def _convert(model, out, recipe, components, **sources):
    named = [word for name, path in sources.items() for word in ("--source", f"{name}={path}")]
    main(["--model", str(model), *named, "--out", str(out), "--components", components, "--recipe", recipe, "--rows-per-chunk", "64"])


def test_tower_and_drafter_beside_the_8_bit_text(tmp_path, monkeypatch):
    bf16, release, draft = _sources(tmp_path, monkeypatch)
    eight, four = tmp_path / "int8.infernix", tmp_path / "nvfp4.infernix"
    _convert(bf16, eight, m.RECIPE, _COMPONENTS, vision=release, dflash2=draft)
    _convert(release, four, nvfp4.RECIPE, _COMPONENTS, dflash2=draft)
    with Artifact(eight) as ours, Artifact(four) as theirs:
        assert set(ours.directory.components) == {"text", "vision", "dflash2"}
        for component in ("vision", "dflash2"):
            config, other = (artifact.directory.components[component]["config"] for artifact in (ours, theirs))
            target = config["target_config"]
            assert (target["weight_precision"], target["source_revision"]) == (m.PRECISION, m.SOURCE_REVISION)
            # The rest is that of the release the component comes from, but for the source of words an 8-bit text's drafter does not borrow.
            changed = {"target_config", "external_weight_lineage"}
            assert {k: x for k, x in config.items() if k not in changed} == {k: x for k, x in other.items() if k not in changed}
        assert "external_weight_lineage" not in ours.directory.components["dflash2"]["config"]
        names = [name for name in theirs.directory.bindings if not name.startswith("text/")]
        assert names == [name for name in ours.directory.bindings if not name.startswith("text/")] and len(names) > 40
        for name in names:
            (mine, *rows), = binding_parts(ours.directory.bindings[name], ours.by_id)
            (other, *other_rows), = binding_parts(theirs.directory.bindings[name], theirs.by_id)
            assert rows == other_rows and ours.read_object(mine) == theirs.read_object(other)
            assert (ours.by_id[mine].format, ours.by_id[mine].layout) == (theirs.by_id[other].format, theirs.by_id[other].layout)
        policies = {(u["parameter"], u["input"]): u["activation_policy"] for u in ours.directory.uses}
        assert all(policy == ("AllowA8" if name.startswith("text/") else "A16Only") for (name, _), policy in policies.items())
        assert {("text/output_head", "text/final_hidden"), ("text/output_head", "dflash2/final_hidden")} <= policies.keys()
    sources = json.loads((tmp_path / "int8.infernix.conversion.json").read_bytes())["provenance"]["sources"]
    assert {name: record["revision"] for name, record in sources.items()} == {
        "base": m.SOURCE_REVISION, "vision": nvfp4.SOURCE_REVISION, "dflash2": a.SOURCE_REVISION}
    # Of the NVFP4 release only the tower's shard was read.
    assert v._SHARD in sources["vision"]["files"] and not set(nvfp4._SHARDS) - {v._SHARD} & set(sources["vision"]["files"])


@pytest.mark.parametrize("components,sources", [
    ("text,vision", {}), ("text", {"vision"}), ("text,dflash2", {"dflash2", "vision"}), ("vision", {"vision"}),
])
def test_components_and_their_sources_go_together(tmp_path, monkeypatch, components, sources):
    bf16, release, draft = _sources(tmp_path, monkeypatch)
    paths = {name: path for name, path in (("vision", release), ("dflash2", draft)) if name in sources}
    with pytest.raises(ValueError, match="Muse Glimmer"):
        _convert(bf16, tmp_path / "out.infernix", m.RECIPE, components, **paths)
    assert not (tmp_path / "out.infernix").exists()
