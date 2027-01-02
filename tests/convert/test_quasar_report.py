"""The QUASAR 27B converter's report records the digest of the ranking that chose the proposal shortlist
(tools/freq_corpus/README.md). Everything that reads the checkpoint or writes the artifact is a stub."""
import contextlib
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from tools.convert import quasar_nvfp4  # noqa: E402


class Reported(Exception):
    pass


def test_the_report_records_the_ranking_digest(tmp_path, monkeypatch):
    model = SimpleNamespace(parameters=[], resources={}, components={}, bindings={})
    recipe = SimpleNamespace(prepare=lambda **kwargs: SimpleNamespace(weights=[], auxiliaries=[], bindings={}, uses=[]))
    graft = {"id_map": {}, "old_ids": [], "specs": [], "component": {}, "bindings": {}, "uses": []}
    donor = SimpleNamespace(artifact_id=b"\1")
    seen = {}

    @contextlib.contextmanager
    def writer(out, specs, **options):
        seen.update(options["provenance"])
        raise Reported
        yield

    for name, stub in {
            "SafetensorsSource": lambda path: SimpleNamespace(),
            "build_model": lambda base, components: model,
            "Recipe": lambda m: recipe,
            "apply_quasar_recipe": lambda *args: None,
            "add_official_proposal": lambda recipe, ranking, rows: "ab" * 32,
            "Artifact": lambda path: contextlib.nullcontext(donor),
            "_reference_head_policies": lambda official: {},
            "_collect_dflash2": lambda official: graft,
            "_add_dflash2_head_uses": lambda *args: None,
            "ArtifactWriter": writer}.items():
        monkeypatch.setattr(quasar_nvfp4, name, stub)
    monkeypatch.setattr(sys, "argv", ["quasar_nvfp4", "--model", "m", "--dflash2", "d", "--out",
                                      str(tmp_path / "out.ninfer"), "--proposal"])
    with pytest.raises(Reported):
        quasar_nvfp4.main()
    assert seen["proposal"]["ranking_sha256"] == "ab" * 32
