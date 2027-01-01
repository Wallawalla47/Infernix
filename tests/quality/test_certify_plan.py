"""The IQS-2 run plan (tools/quality/certify.py): every reference a step reads is made by an earlier step, every
decision has its arm and noise twin planned, and the declared designs use their design references."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from tools.quality import certify, iqs
from tools.quality.shadow.files import capture_digest


@pytest.fixture(autouse=True)
def mock_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))


def plan(tmp_path: Path, keys: tuple[str, ...], mode: str = "full", extra: tuple[str, ...] = (),
         out: str = "run") -> tuple[list[dict], dict]:
    local = {k: {"path": f"/models/{k}.infernix", "ngram_volume": f"/models/{k}.ngram",
                 "draft_model": "/models/dflash2.infernix"} for k in keys}
    (tmp_path / "local.json").write_text(json.dumps(local), encoding="utf-8")
    run = tmp_path / out
    assert certify.main(["plan", "--artifacts", str(tmp_path / "local.json"), "--build", str(tmp_path / "build"),
                         "--store", str(tmp_path / "store"), "--out", str(run), "--mode", mode, *extra]) == 0
    return (json.loads((run / "steps.json").read_text(encoding="utf-8")),
            json.loads((run / "plan.json").read_text(encoding="utf-8")))


def write_capture(prefix: Path, logits: bytes = b"\0" * 32) -> Path:
    """A complete G1 capture at a prefix: two rows of a four-token vocabulary, the metadata written last."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(str(prefix) + ".f32").write_bytes(logits)
    Path(str(prefix) + ".json").write_text(json.dumps({"vocab": 4, "sequences": [{"positions": [15, 31]}]}),
                                           encoding="utf-8")
    return prefix


def write_arm(prefix: Path, windows, positions: int = 4) -> Path:
    """A finished prefill arm as infernix-certify writes it, over these windows."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    rows = [f"{w},-1,{p + 1},0.001,0.95,0,0.001" for w in windows for p in range(positions)]
    Path(str(prefix) + ".positions.csv").write_text(
        "\n".join(["window,segment,position,kl,top_mass,flip,dnll", *rows]) + "\n", encoding="utf-8")
    Path(str(prefix) + ".json").write_text(json.dumps(
        {"route": "default", "kv_dtype": "bf16", "arm": "prefill", "rows": len(rows), "nonfinite": 0, "reference": [],
         "window_identity": [{"index": w, "id": f"doc{w}", "domain": "prose"} for w in windows]}), encoding="utf-8")
    return prefix


def finished(run: Path) -> None:
    """What `run` records for the steps of RUN whose results a test wrote by hand."""
    steps, plan_json = certify.load_plan(run)
    build = certify.planned_build(plan_json)
    certify.write_stamps(run, {s.name: certify.step_fingerprint(s, build) for s in steps
                               if all(certify.complete(Path(o)) for o in s.outputs)})


def test_every_input_is_made_before_it_is_read(tmp_path: Path) -> None:
    steps, decisions = plan(tmp_path, ("q27", "q27gw", "rc", "fp4l", "d8"), mode="release")
    made: set[str] = set()
    for step in steps:
        argv = step["argv"]
        for i, arg in enumerate(argv[:-1]):
            if arg == "--reference":
                assert argv[i + 1] + ".json" in made, f"{step['name']} reads {argv[i + 1]} before it is made"
        made.update(step["outputs"])
    for d in decisions["decisions"]:
        assert all(p + ".json" in made for p in d["arm"] + d["twin"]), d["label"]
    for d in decisions["disclosures"]:
        assert all(p + ".json" in made for p in d["arm"]), d["label"]


def test_mistral5_preserves_reference_coverage_and_operand_selection(tmp_path: Path, monkeypatch) -> None:
    # Exercise the file planner without probing a workstation or loading a model.
    monkeypatch.setattr(certify, "provenance", lambda build, mode: {"mode": mode, "build": str(build)})
    local = tmp_path / "nano.json"
    model = str(tmp_path / "nano.infernix")
    local.write_text(json.dumps({"mistral5": {"path": model}}), encoding="utf-8")
    run = tmp_path / "run"
    args = ["plan", "--artifacts", str(local), "--build", str(tmp_path / "build"), "--store", str(tmp_path / "store"),
            "--out", str(run), "--mode", "release", "--reference-windows", "8"]
    assert certify.main(args) == 0
    steps, decisions = certify.load_plan(run)
    commands = {s.name: s.argv for s in steps}
    made = set()
    for s in steps:
        for i, arg in enumerate(s.argv):
            if arg == "--reference":
                assert s.argv[i + 1] + ".json" in made, s.name
        made.update(s.outputs)
    for d in decisions["decisions"]:
        assert all(p + ".json" in made for p in d["arm"] + d["twin"]), d["label"]
    for d in decisions["disclosures"]:
        assert all(p + ".json" in made for p in d["arm"]), d["label"]
    assert "capture-mistral5" in commands and "--weights" not in commands["capture-mistral5"]
    assert any(s.startswith("verify-mistral5-") for s in commands)
    assert any(c.get("require") == {"complete": True} and "G1" in c["name"] for c in decisions["checks"])
    assert any(s.name == "functional-mistral5-generation" and s.env["INFERNIX_TEST_MISTRAL5_FULL"] == model
               for s in steps)
    assert "e2e-mistral5-specdist" in commands
    for check in ("identity", "specdist", "tasks"):
        assert "--mistral5" in commands[f"e2e-mistral5-{check}"]

    def value(argv, option):
        return argv[argv.index(option) + 1]

    for name in ("ref-mistral5-lossless", "ref-mistral5-design-bf16", "ref-mistral5-design-fp8-blocked",
                 "twin-mistral5", "twin-mistral5-fp8-blocked", "twin-mistral5-exact", "twin-mistral5-q8"):
        windows = []
        for key, argv in commands.items():
            if key == name or key.startswith(name + "-L"):
                part = [int(w) for w in value(argv, "--windows").split(",")]
                assert len(part) == 8 and f".w{part[0]}-{part[-1]}" in value(argv, "--out")
                windows.extend(part)
        assert windows == list(range(certify.main_windows()))
    assert "--weights" not in commands["ref-mistral5-lossless"]
    assert "--design" not in commands["twin-mistral5-exact"]
    for key, weights in (("mistral5", "mixed8"), ("mistral5-exact", "exact"), ("mistral5-q8", "dense8")):
        native = commands[f"arm-{key}-main-bf16-prefill-default"]
        assert value(native, "--weights") == weights
        assert value(commands["twin-" + key], "--weights") == weights
        assert value(native, "--reference") == value(commands["twin-" + key], "--reference")
    codec = commands["ref-mistral5-design-fp8-blocked"]
    assert "design-bf16" in value(codec, "--reference")
    assert value(codec, "--weights") == "mixed8" and value(codec, "--reference-experts") == "mxfp8"
    for arm in ("prefill", "decode-one", "decode-stress"):
        argv = commands["arm-mistral5-main-int8-" + arm]
        assert value(argv, "--kv-dtype") == "int8" and "design-fp8-blocked" in value(argv, "--reference")
        if arm.startswith("decode"):
            assert value(argv, "--spec") == "mtp" and value(argv, "--draft-tokens") == "auto"
        d = next(d for d in decisions["decisions"] if d["label"] == f"mistral5 main int8 {arm} vs fp8-blocked")
        assert d["twin"] and all("twin-fp8-blocked" in p for p in d["twin"])
    import pytest
    with pytest.raises(SystemExit, match="fp8-blocked"):
        certify.main(args + ["--kv-cell", "mistral5:nvfp4"])
    with pytest.raises(SystemExit, match="lossless BF16"):
        certify.main(args + ["--kv-cell", "mistral5-exact:fp8-blocked"])
    for key in ("mistral5-exact", "mistral5-q8"):
        assert certify.main(args + ["--only", key]) == 0
        steps, _ = certify.load_plan(run)
        assert sum(s.name == "capture-mistral5" for s in steps) == 1
        assert sum(s.name.startswith("verify-mistral5-") for s in steps) == 1
        assert all("--weights" not in s.argv for s in steps if len(s.argv) > 1 and s.argv[1] in ("capture", "verify", "mask"))


def test_the_35b_is_certified_with_its_conformance_capture(tmp_path: Path) -> None:
    """Qwen4-35B-A3B (candidates QV-01): its Dense8 design is judged against its design reference, and its lossless
    capture is planned for the shadow's G1 comparison."""
    steps, decisions = plan(tmp_path, ("q4m",), mode="release")
    names = [s["name"] for s in steps]
    assert "capture-q4m" in names and "ref-q4m-lossless" in names
    g1 = next(c for c in decisions["checks"] if c["name"] == "B q4m reference conformance (G1)")
    assert g1["require"] == {"complete": True}, "a G1 result without whole coverage would stand for conformance"
    default = next(s for s in steps if s["name"] == "arm-q4m-main-bf16-prefill-default")
    assert any(a.endswith("main-design-bf16.ref") or "main-design-bf16" in a for a in default["argv"])


def test_reuse_needs_the_files_the_earlier_result_was_made_from(tmp_path: Path) -> None:
    """RX-139: an artifact replaced under its key (here the same path, new content) takes no earlier result: its G1
    conformance and end-to-end checks and its single-request arm are made again. Unchanged files are reused."""
    models = tmp_path / "models"
    models.mkdir()
    local = {"q27gw": {"path": str(models / "q27gw.infernix"), "ngram_volume": str(models / "q27gw.ngram")}}
    for f in local["q27gw"].values():
        Path(f).write_bytes(b"weights")
    (tmp_path / "local.json").write_text(json.dumps(local), encoding="utf-8")

    def planned(out: str, *extra: str) -> tuple[set[str], dict]:
        assert certify.main(["plan", "--artifacts", str(tmp_path / "local.json"), "--build", str(tmp_path / "build"),
                             "--store", str(tmp_path / "store"), "--out", str(tmp_path / out), "--mode", "release",
                             *extra]) == 0
        steps = json.loads((tmp_path / out / "steps.json").read_text(encoding="utf-8"))
        return {s["name"] for s in steps}, json.loads((tmp_path / out / "plan.json").read_text(encoding="utf-8"))

    planned("earlier")
    earlier = tmp_path / "earlier"
    capture = write_capture(earlier / "conformance" / "q27gw")
    (earlier / "checks" / "shadow-q27gw.json").write_text(
        json.dumps({"passed": True, "capture_sha256": capture_digest(capture)}), encoding="utf-8")
    (earlier / "checks" / "e2e-q27gw-identity.json").write_text('{"passed": true}', encoding="utf-8")
    write_arm(earlier / "arms" / "q27gw-main-bf16-prefill-default", range(certify.main_windows()))
    finished(earlier)
    names, same = planned("same", "--reuse", str(earlier))
    assert "e2e-q27gw-identity" not in names and "arm-q27gw-main-bf16-prefill-default" not in names
    reused = next(c for c in same["checks"] if c["name"].startswith("B q27gw reference conformance (G1, from"))
    assert reused["require"] == {"complete": True}, "a reused G1 result is not held to whole coverage"
    assert reused["capture"] == str(capture)
    # A result that does not say it compared the earlier run's own capture is not reused (IC-D25).
    (earlier / "checks" / "shadow-q27gw.json").write_text('{"passed": true}', encoding="utf-8")
    _, unbound = planned("unbound", "--reuse", str(earlier))
    assert any(c["name"] == "B q27gw reference conformance (G1)" for c in unbound["checks"])
    Path(local["q27gw"]["path"]).write_bytes(b"other weights")
    names, replaced = planned("replaced", "--reuse", str(earlier))
    assert "e2e-q27gw-identity" in names, "an end-to-end result of the replaced artifact was reused"
    assert "arm-q27gw-main-bf16-prefill-default" in names, "an arm of the replaced artifact was reused"
    assert not any("from earlier" in c["name"] for c in replaced["checks"]), "a result of the replaced artifact was reused"


def test_an_identity_result_against_another_golden_is_made_again(tmp_path: Path) -> None:
    # RX-1328: the identity check compares with the store's golden; an earlier pass against another golden (or none)
    # is not this run's, while an unchanged golden still reuses it.
    golden = tmp_path / "store" / "q27gw" / "golden.json"
    golden.parent.mkdir(parents=True)
    golden.write_text('{"tokens": [1, 2, 3]}', encoding="utf-8")
    earlier = tmp_path / "earlier"
    plan(tmp_path, ("q27gw",), mode="release", out="earlier")
    (earlier / "checks" / "e2e-q27gw-identity.json").write_text('{"passed": true}', encoding="utf-8")
    finished(earlier)
    steps, _ = plan(tmp_path, ("q27gw",), mode="release", extra=("--reuse", str(earlier)), out="same")
    assert "e2e-q27gw-identity" not in {s["name"] for s in steps}, "an unchanged golden did not reuse the result"
    golden.write_text('{"tokens": [1, 2, 4]}', encoding="utf-8")
    steps, _ = plan(tmp_path, ("q27gw",), mode="release", extra=("--reuse", str(earlier)), out="changed")
    assert "e2e-q27gw-identity" in {s["name"] for s in steps}, "a result against another golden was reused"


def test_specdist_samples_reach_the_step_and_a_smaller_result_is_not_reused_for_them(tmp_path: Path) -> None:
    # IC-D191: how large an error specdist notices is set by its samples a prompt.
    earlier = tmp_path / "earlier"
    steps, _ = plan(tmp_path, ("q35",), out="earlier")
    default = next(s for s in steps if s["name"] == "e2e-q35-specdist")
    assert default["argv"][default["argv"].index("--samples") + 1] == str(certify.SPECDIST_SAMPLES)
    assert default["minutes"] == 80
    (earlier / "checks" / "e2e-q35-specdist.json").write_text('{"passed": true}', encoding="utf-8")
    finished(earlier)
    steps, _ = plan(tmp_path, ("q35",), extra=("--reuse", str(earlier)), out="missing-exposure")
    assert "e2e-q35-specdist" in {s["name"] for s in steps}
    from tools.quality.iqs_e2e import SPECDIST_PROMPTS, exposure_profile
    exposure = {arm: [{"prompt": p, "drafted": n, "accepted": n, "acceptance": 1 if n else None}
                      for p in SPECDIST_PROMPTS] for arm, n in (("speculative", 1600), ("plain", 0))}
    receipt = {"passed": True, "exposure": exposure, "exposure_profile": exposure_profile(certify.SPECDIST_SAMPLES)}
    (earlier / "checks" / "e2e-q35-specdist.json").write_text(json.dumps(receipt), encoding="utf-8")
    steps, _ = plan(tmp_path, ("q35",), extra=("--reuse", str(earlier)), out="same")
    assert "e2e-q35-specdist" not in {s["name"] for s in steps}
    # A result from before the default grew says nothing about its samples: made again.
    saved = json.loads((earlier / "plan.json").read_text(encoding="utf-8"))
    assert saved["inputs"]["e2e-q35-specdist"].pop("samples") == certify.SPECDIST_SAMPLES
    (earlier / "plan.json").write_text(json.dumps(saved), encoding="utf-8")
    steps, _ = plan(tmp_path, ("q35",), extra=("--reuse", str(earlier)), out="before")
    assert "e2e-q35-specdist" in {s["name"] for s in steps}
    steps, _ = plan(tmp_path, ("q35",), extra=("--reuse", str(earlier), "--specdist-samples", "16000"), out="more")
    larger = next(s for s in steps if s["name"] == "e2e-q35-specdist")
    assert larger["argv"][larger["argv"].index("--samples") + 1] == "16000"
    assert larger["minutes"] == 800, "the watchdog grows with the requests"
    for refused in ("0", "500000"):  # the check would only find out hours into the run
        with pytest.raises(SystemExit):
            plan(tmp_path, ("q35",), extra=("--specdist-samples", refused), out="refused")


def test_a_reference_of_an_earlier_scoring_generation_is_made_again(tmp_path: Path) -> None:
    """RX-141: the stored references carry their scoring generation. One made before RX-109's log-sum (the old name) is
    neither read nor overwritten; the run makes the current generation's beside it."""
    old = tmp_path / "store" / "q27gw" / "main-lossless.ref"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"old scores")
    Path(str(old) + ".json").write_text("{}", encoding="utf-8")
    steps, _ = plan(tmp_path, ("q27gw",), mode="release")
    reference = next(s for s in steps if s["name"] == "ref-q27gw-lossless")
    assert all(f"-s{certify.SCORING}" in o for o in reference["outputs"])
    assert not any(str(old) in a for s in steps for a in s["argv"]), "a step reads the earlier generation's reference"
    assert old.read_bytes() == b"old scores"


def test_an_interrupted_capture_is_run_again(tmp_path: Path) -> None:
    """RX-138: the capture's logits are part of its output. Metadata beside missing or short logits leaves the step to
    run again; the whole pair completes it."""
    steps, _ = plan(tmp_path, ("q4m",), mode="release")
    capture = next(s for s in steps if s["name"] == "capture-q4m")
    meta, logits = (Path(o) for o in capture["outputs"])
    assert meta.suffix == ".json" and logits.suffix == ".f32"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"vocab": 4, "sequences": [{"positions": [15, 31]}, {"positions": [15]}]}),
                    encoding="utf-8")
    assert not certify.complete(logits), "metadata without its logits completed the capture"
    logits.write_bytes(b"\0" * (4 * 4 * 3 - 4))
    assert not certify.complete(logits), "logits a row short completed the capture"
    logits.write_bytes(b"\0" * (4 * 4 * 3))
    os.utime(meta, ns=(1_000_000_000, 1_000_000_000))
    os.utime(logits, ns=(2_000_000_000, 2_000_000_000))
    assert not certify.complete(logits), "logits newer than their metadata (an old metadata beside new logits)"
    os.utime(logits, ns=(500_000_000, 500_000_000))
    assert certify.complete(logits) and certify.complete(meta)


def test_declared_designs_use_their_design_reference(tmp_path: Path) -> None:
    steps, _ = plan(tmp_path, ("q27", "q27gw", "fp4l"))
    by_name = {s["name"]: s["argv"] for s in steps}
    reference = lambda name: by_name[name][by_name[name].index("--reference") + 1]
    assert reference("arm-q27-main-bf16-prefill-default").endswith(f"main-design-bf16-s{certify.SCORING}.ref")
    assert reference("arm-q27gw-main-bf16-prefill-default").endswith(f"main-lossless-s{certify.SCORING}.ref")
    assert reference("arm-q27gw-main-int8-prefill-default").endswith(f"main-design-int8-s{certify.SCORING}.ref")
    assert "--expert-a4-activations" in by_name["arm-fp4l-a4-main-bf16-prefill-default"]
    assert Path(reference("arm-fp4l-a4-main-bf16-prefill-default")).parts[-2:] == ("fp4l-a4", f"main-design-bf16-s{certify.SCORING}.ref")
    # fp4l and fp4l-a4 share one lossless reference
    assert sum(1 for s in steps if s["name"] == "ref-fp4l-lossless") == 1


def test_missing_artifacts_are_left_out_and_said(tmp_path: Path) -> None:
    _, decisions = plan(tmp_path, ("q27gw",))
    assert "rc" in decisions["provenance"]["left_out"]
    assert all(d["label"].startswith("q27gw") for d in decisions["decisions"])


def test_a_step_finds_its_output_directory_made(tmp_path: Path) -> None:
    (tmp_path / "logs").mkdir()
    output = tmp_path / "store" / "key" / "made.ref"
    step = certify.Step(block="C1", name="probe", outputs=[str(output)], minutes=1,
                        argv=[sys.executable, "-c", "import sys, pathlib; pathlib.Path(sys.argv[1]).write_text('x')",
                              str(output)])
    code, _ = certify.run_step(step, tmp_path)
    assert code == 0 and output.exists()


def test_every_decision_names_its_scored_positions_and_they_are_made_first(tmp_path: Path) -> None:
    steps, plan_json = plan(tmp_path, ("q27gw", "rc"))
    made = {out for s in steps for out in s["outputs"]}
    names = [s["name"] for s in steps]
    for item in plan_json["decisions"] + plan_json["disclosures"]:
        assert item["scored"] in made, f"{item['label']} reads {item['scored']} that no step makes"
    assert names.index("mask-q27gw-main") < names.index("ref-q27gw-lossless")
    assert "mask-q27gw-long" in names and "mask-rc-long" in names
    assert any(i["scored"].endswith("long-scored.json") for i in plan_json["decisions"])
    assert "e2e-sensitivity" in names  # the identity comparison's sensitivity is a check of its own


def windows_of(argv: list[str]) -> set[int]:
    return set(map(int, argv[argv.index("--windows") + 1].split(",")))


def test_stored_items_are_made_a_layer_at_a_time_and_cover_the_main_set(tmp_path: Path) -> None:
    # References and noise twins are stored per 32-window layer, so a larger corpus makes only its new layers;
    # the arms run on every window.
    steps, plan_json = plan(tmp_path, ("q27gw",))
    by_name = {s["name"]: s for s in steps}
    count = certify.main_windows()
    layers = count // certify.LAYER
    assert layers >= 2
    for stem in ("ref-q27gw-lossless", "twin-q27gw", "twin-q27gw-int8", "ref-q27gw-design-nvfp4"):
        names = [stem] + [f"{stem}-L{k}" for k in range(1, layers)]
        covered = [windows_of(by_name[n]["argv"]) for n in names]
        assert set().union(*covered) == set(range(count)) and sum(map(len, covered)) == count, stem
    store = str(tmp_path / "store")
    default = by_name["arm-q27gw-main-bf16-prefill-default"]
    assert not default["outputs"][0].startswith(store) and "--windows" not in default["argv"]
    # every part of the reference is passed to an arm, layer 0 under its old name
    references = [a for i, a in enumerate(default["argv"][1:]) if default["argv"][i] == "--reference"]
    assert len(references) == layers and references[0].endswith(f"main-lossless-s{certify.SCORING}.ref")


def test_a_kv_format_is_judged_against_the_twin_of_its_own_design(tmp_path: Path) -> None:
    _, plan_json = plan(tmp_path, ("q27gw",))
    by_label = {d["label"]: d for d in plan_json["decisions"]}
    assert all("main-twin-nvfp4" in t for t in by_label["q27gw main nvfp4 prefill-default"]["twin"])
    assert all(f"main-twin-s{certify.SCORING}.w" in t for t in by_label["q27gw main bf16 prefill-default"]["twin"])
    assert all(f"main-twin-s{certify.SCORING}.w" in t for t in by_label["q27gw long bf16 prefill-default"]["twin"])


def test_only_the_default_route_is_measured_and_one_request_decode_arms_chain_their_segments(tmp_path: Path) -> None:
    steps, plan_json = plan(tmp_path, ("q27", "q27gw"))
    by_name = {s["name"]: s["argv"] for s in steps}
    assert not any("--reproducible" in argv for argv in by_name.values())
    assert not any("reproducible" in d["label"] for d in plan_json["decisions"] + plan_json["disclosures"])
    for name in ("arm-q27gw-main-bf16-decode-default-one", "arm-q27-main-bf16-decode-default-tree",
                 "arm-q27gw-long-bf16-decode-default-one"):
        argv = by_name[name]
        assert "--prefix-reuse" in argv and argv[argv.index("--concurrency") + 1] == "1", name


def test_reuse_takes_the_unchanged_checks_and_the_single_request_arms_earlier_windows(tmp_path: Path) -> None:
    earlier = tmp_path / "earlier"
    plan(tmp_path, ("q27gw",), mode="release", out="earlier")  # records its inputs
    for name in ("q27gw-main-bf16-prefill-default", "q27gw-main-bf16-decode-default-one",
                 "q27gw-main-bf16-decode-default-stress"):
        write_arm(earlier / "arms" / name, range(32))  # a run from before the corpus grew
    (earlier / "checks" / "e2e-q27gw-identity.json").write_text('{"passed": true}', encoding="utf-8")
    finished(earlier)
    steps, plan_json = plan(tmp_path, ("q27gw",), mode="release", extra=("--reuse", str(earlier)))
    by_name = {s["name"]: s for s in steps}
    decisions = {d["label"]: d for d in plan_json["decisions"]}
    # a single-request default arm: windows 0-31 from the earlier run, 32 onwards made here
    arm = decisions["q27gw main bf16 prefill-default"]["arm"]
    assert arm[0] == str(earlier / "arms" / "q27gw-main-bf16-prefill-default") and len(arm) == certify.main_windows() // 32
    assert "arm-q27gw-main-bf16-prefill-default" not in by_name
    assert min(windows_of(by_name["arm-q27gw-main-bf16-prefill-default-L1"]["argv"])) == 32
    # the stress arm always runs on every window
    assert decisions["q27gw main bf16 decode-default-stress"]["arm"] == [
        str(tmp_path / "run" / "arms" / "q27gw-main-bf16-decode-default-stress")]
    assert "--windows" not in by_name["arm-q27gw-main-bf16-decode-default-stress"]["argv"]
    # a check whose result the earlier run holds is read from there, and says so
    assert "e2e-q27gw-identity" not in by_name
    names = {c["name"]: c["result"] for c in plan_json["checks"]}
    assert names["F q27gw identity (from earlier)"] == str(earlier / "checks" / "e2e-q27gw-identity.json")
    # release spot checks: one lossless reference per attention family
    assert [n for n in by_name if n.startswith("verify-")] == [f"verify-q27gw-main-lossless-s{certify.SCORING}"]


@pytest.mark.parametrize("held, made", [
    (range(64), []),                                                       # an ordinary run: every window in one arm
    (range(32), [list(range(32, 64))]),                                    # from before the corpus grew
    (range(4, 60), [[0, 1, 2, 3], [60, 61, 62, 63]]),                      # any other share
])
def test_a_reused_arm_and_its_new_parts_hold_every_window_once(tmp_path: Path, held, made) -> None:
    """IC-D30: the plan took a 64-window arm for windows 0 to 31 and scored 32 to 63 again; load_arm then refused the
    repeated windows and the certificate could never pass."""
    plan(tmp_path, ("q27gw",), out="earlier")
    write_arm(tmp_path / "earlier" / "arms" / "q27gw-main-bf16-prefill-default", held)
    finished(tmp_path / "earlier")
    steps, plan_json = plan(tmp_path, ("q27gw",), extra=("--reuse", str(tmp_path / "earlier")))
    parts = next(d for d in plan_json["decisions"] if d["label"] == "q27gw main bf16 prefill-default")["arm"]
    planned = [s["argv"] for s in steps if s["name"].startswith("arm-q27gw-main-bf16-prefill-default")]
    assert [sorted(windows_of(argv)) for argv in planned] == made
    for argv in planned:  # what the run would then measure
        write_arm(Path(argv[argv.index("--out") + 1]), sorted(windows_of(argv)))
    arm = iqs.load_arm([Path(p) for p in parts])
    assert sorted(set(arm.window.tolist())) == list(range(certify.main_windows()))


def test_an_earlier_arm_that_does_not_say_its_windows_is_measured_again(tmp_path: Path) -> None:
    plan(tmp_path, ("q27gw",), out="earlier")
    arm = write_arm(tmp_path / "earlier" / "arms" / "q27gw-main-bf16-prefill-default", range(64))
    finished(tmp_path / "earlier")
    Path(str(arm) + ".positions.csv").unlink()  # an interrupted arm: metadata alone is no measurement either
    steps, _ = plan(tmp_path, ("q27gw",), extra=("--reuse", str(tmp_path / "earlier")))
    argv = next(s["argv"] for s in steps if s["name"] == "arm-q27gw-main-bf16-prefill-default")
    assert "--windows" not in argv


def measured_on_build_a(tmp_path: Path) -> tuple[Path, list[str]]:
    """A release run that build A finished, as far as the next plan reads it, and the steps it can take from there."""
    planned_steps(tmp_path, out="earlier", mode="release")
    earlier = tmp_path / "earlier"
    write_arm(earlier / "arms" / "q27gw-main-bf16-prefill-default", range(certify.main_windows()))
    capture = write_capture(earlier / "conformance" / "q27gw")
    (earlier / "checks" / "shadow-q27gw.json").write_text(
        json.dumps({"passed": True, "capture_sha256": capture_digest(capture)}), encoding="utf-8")
    (earlier / "checks" / "e2e-q27gw-identity.json").write_text('{"passed": true}', encoding="utf-8")
    finished(earlier)
    return earlier, ["arm-q27gw-main-bf16-prefill-default", "e2e-q27gw-identity"]


def taken(tmp_path: Path, out: str, names: list[str]) -> list[bool]:
    """Whether a plan of build C with --reuse takes each of the earlier run's results, the G1 comparison last."""
    steps = {s.name for s in planned_steps(tmp_path, "build-c", out, "release",
                                           ("--reuse", str(tmp_path / "earlier")))}
    checks = certify.load_plan((tmp_path / out).resolve())[1]["checks"]
    return [n not in steps for n in names] + [any(c["name"].startswith("B q27gw reference conformance (G1, from")
                                                  for c in checks)]


def test_reuse_takes_nothing_the_earlier_runs_own_certificate_would_refuse(tmp_path: Path) -> None:
    """IC-D189: the run that --reuse names was planned again on another build and not run; its plan then named build B
    and its results were build A's."""
    _, names = measured_on_build_a(tmp_path)
    assert taken(tmp_path, "next", names) == [True, True, True]
    planned_steps(tmp_path, "build-b", "earlier", "release")
    assert taken(tmp_path, "after-b", names) == [False, False, False]


def test_reuse_takes_nothing_of_a_step_that_failed_after_it_wrote(tmp_path: Path, monkeypatch) -> None:
    """IC-D189: the arm was run again and ended with an error beside whole rows."""
    earlier, names = measured_on_build_a(tmp_path)
    (earlier / "stamps.json").unlink()  # nothing counts as done, so `run` takes the arm up again

    def failing(step, folder):
        if step.name == names[0]:
            write_arm(earlier / "arms" / "q27gw-main-bf16-prefill-default", range(certify.main_windows()))
        return 1, 1.0

    monkeypatch.setattr(certify, "run_step", failing)
    certify.main(["run", str(earlier), "--blocks", "D"])
    assert taken(tmp_path, "next", names)[0] is False


def test_reuse_takes_the_earlier_results_after_a_rebuild_and_a_larger_corpus(tmp_path: Path, monkeypatch) -> None:
    """What --reuse is for: the earlier build's folder now holds another build, and the corpus grew a layer."""
    corpus = tmp_path / "manifest.json"
    manifest = json.loads(certify.CORPUS.read_text(encoding="utf-8"))
    corpus.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(certify, "CORPUS", corpus)
    old_windows = certify.main_windows()
    earlier, names = measured_on_build_a(tmp_path)
    (tmp_path / "build" / "apps" / "Release" / "infernix-certify.exe").write_bytes(b"build C, in place of A")
    documents = manifest["sets"]["main"]["documents"]
    documents += [dict(document) for document in documents[:certify.LAYER]]
    corpus.write_text(json.dumps(manifest), encoding="utf-8")
    steps = planned_steps(tmp_path, out="next", mode="release", extra=("--reuse", str(earlier)))
    by_name = {s.name: s for s in steps}
    assert names[0] not in by_name and names[1] not in by_name
    assert min(windows_of(by_name[f"{names[0]}-L{old_windows // certify.LAYER}"].argv)) == old_windows


def test_reuse_refuses_a_folder_that_holds_no_plan(tmp_path: Path, capsys) -> None:
    (tmp_path / "earlier").mkdir()
    assert planned_steps(tmp_path, extra=("--reuse", str(tmp_path / "earlier"))) == 2
    assert "the plan is unreadable" in capsys.readouterr().err


def planned_steps(tmp_path: Path, build: str = "build", out: str = "run", mode: str = "full",
                  extra: tuple[str, ...] = ()):
    """A plan over a q27gw artifact and a build that exist as (small) files, or the exit code of a refused one."""
    model = tmp_path / "models" / "q27gw.infernix"
    model.parent.mkdir(exist_ok=True)
    if not model.exists():
        model.write_bytes(b"weights")
    exe = tmp_path / build / "apps" / "Release" / "infernix-certify.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    if not exe.exists():
        exe.write_bytes(build.encode())
    (tmp_path / "local.json").write_text(json.dumps({"q27gw": {"path": str(model)}}), encoding="utf-8")
    code = certify.main(["plan", "--artifacts", str(tmp_path / "local.json"), "--build", str(tmp_path / build), "--store",
                         str(tmp_path / "store"), "--out", str(tmp_path / out), "--mode", mode, *extra])
    return code or certify.load_plan((tmp_path / out).resolve())[0]


def would_run(tmp_path: Path, capsys, out: str = "run") -> set[str]:
    capsys.readouterr()
    assert certify.main(["run", str(tmp_path / out), "--dry-run"]) == 0
    return {line.split("] ", 1)[1].split(":", 1)[0] for line in capsys.readouterr().out.splitlines() if "] " in line}


def test_a_new_build_makes_its_own_conformance_capture(tmp_path: Path, monkeypatch, capsys) -> None:
    """IC-D25: the capture lay in the store under the artifact's name, so a second build's certificate took the first
    one's logits for its own lossless route."""
    from types import SimpleNamespace

    monkeypatch.setattr(certify, "certificate_command", lambda args: 0)

    def measure(step, run):
        if step.name.startswith("capture-"):
            write_capture(Path(step.outputs[0][:-len(".json")]), Path(step.argv[0]).read_bytes().ljust(32)[:32])
        return 0, 1.0

    monkeypatch.setattr(certify, "run_step", measure)
    for build in ("first", "second"):
        planned_steps(tmp_path, build, out=f"run-{build}")
        assert "capture-q27gw" in would_run(tmp_path, capsys, f"run-{build}"), build
        certify.run_command(SimpleNamespace(run=str(tmp_path / f"run-{build}"), blocks="B", dry_run=False,
                                            retry_failed=False))
        assert "capture-q27gw" not in would_run(tmp_path, capsys, f"run-{build}"), "the same build does not resume"
    # The same run folder with its build rebuilt in place.
    (tmp_path / "second" / "apps" / "Release" / "infernix-certify.exe").write_bytes(b"rebuilt binary")
    assert "capture-q27gw" in would_run(tmp_path, capsys, "run-second")


def test_every_conformance_artifact_is_held_to_its_stored_reference_in_both_modes(tmp_path: Path) -> None:
    keys = ("q27gw", "q35", "fp8", "q4m", "rc")
    for mode, expected in (("full", {"q27gw", "q35", "fp8", "q4m"}), ("release", set(keys))):
        steps, plan_json = plan(tmp_path, keys, mode=mode, out=mode)
        assert {s["name"].split("-")[1] for s in steps if s["block"] == "C0" and s["name"].startswith("verify-")} == expected
        assert {c["name"].split()[1] for c in plan_json["checks"] if c["name"].startswith("C0 ")} == expected


def test_a_conformance_result_counts_only_for_the_capture_it_compared(tmp_path: Path) -> None:
    capture = write_capture(tmp_path / "conformance" / "q27gw")
    result = tmp_path / "shadow.json"
    result.write_text(json.dumps({"passed": True, "complete": True, "detail": "equal",
                                  "capture_sha256": capture_digest(capture)}), encoding="utf-8")
    (tmp_path / "plan.json").write_text(json.dumps({"checks": [
        {"name": "G1", "result": "shadow.json", "require": {"complete": True}, "capture": str(capture)}]}), encoding="utf-8")

    def decide() -> tuple[int, dict]:
        code = iqs.run_certificate(tmp_path / "plan.json", tmp_path / "certificate", iqs.POLICY)
        return code, json.loads((tmp_path / "certificate" / "certificate.json").read_text(encoding="utf-8"))["checks"][0]

    assert decide()[0] == 0
    write_capture(capture, b"\1" * 32)  # another build captured since
    code, check = decide()
    assert code == 1 and not check["passed"] and "run the shadow on it again" in check["detail"]


def stored(step, tmp_path: Path, *, artifact: Path, record: bool = True) -> None:
    """The store's item of a reference or twin step, recording its artifact as infernix-certify does."""
    out = Path(step.argv[step.argv.index("--out") + 1])
    out.parent.mkdir(parents=True, exist_ok=True)
    stat = artifact.stat()
    modified = max(certify.recorded_time(stat.st_mtime_ns)) if os.name != "nt" else \
        next(iter(certify.recorded_time(stat.st_mtime_ns)))
    files = {"artifact": [{"name": artifact.name, "bytes": stat.st_size, "modified": modified}], "ngram_volume": None}
    references = [step.argv[i + 1] for i, a in enumerate(step.argv) if a == "--reference"]
    for output in step.outputs:
        text = json.dumps({"artifact": str(artifact), "reference": references, **({"files": files} if record else {})})
        Path(output).write_text(text if output.endswith(".json") else "payload", encoding="utf-8")
    assert out.parent.is_dir()


def test_a_store_made_from_another_artifact_is_refused_and_left_alone(tmp_path: Path, capsys) -> None:
    """IC-D57: an artifact converted again under its path was judged by the old one's references."""
    steps = {s.name: s for s in planned_steps(tmp_path)}
    model = tmp_path / "models" / "q27gw.infernix"
    stored(steps["ref-q27gw-lossless"], tmp_path, artifact=model)
    # The same files: the reference is done and the plan, the run and a second plan go on.
    assert "ref-q27gw-lossless" not in would_run(tmp_path, capsys)
    assert isinstance(planned_steps(tmp_path, out="again"), list)
    before = {p: p.read_bytes() for p in (tmp_path / "store").rglob("*") if p.is_file()}
    model.write_bytes(b"weights converted again")
    capsys.readouterr()
    assert planned_steps(tmp_path, out="third") == 2
    message = capsys.readouterr().err
    assert "main-lossless" in message and "other artifact files" in message and "--store" in message
    assert certify.main(["run", str(tmp_path / "run")]) == 2 and certify.main(["certificate", str(tmp_path / "run")]) == 2
    assert not (tmp_path / "third").exists()
    assert {p: p.read_bytes() for p in (tmp_path / "store").rglob("*") if p.is_file()} == before


def test_a_twin_that_records_no_files_is_judged_by_its_references(tmp_path: Path, capsys) -> None:
    steps = {s.name: s for s in planned_steps(tmp_path)}
    model = tmp_path / "models" / "q27gw.infernix"
    reference, twin = steps["ref-q27gw-lossless"], steps["twin-q27gw"]
    stored(reference, tmp_path, artifact=model)
    stored(twin, tmp_path, artifact=model, record=False)
    made = Path(reference.outputs[-1]).stat().st_mtime_ns
    for output in twin.outputs:
        os.utime(output, ns=(made + 10**9, made + 10**9))
    assert "twin-q27gw" not in would_run(tmp_path, capsys)
    for output in twin.outputs:  # the reference was made again after it
        os.utime(output, ns=(made - 10**9, made - 10**9))
    assert certify.main(["run", str(tmp_path / "run"), "--dry-run"]) == 2
    assert "measured against an earlier" in capsys.readouterr().err


def test_a_run_planned_with_the_capture_in_the_store_is_refused_and_left_alone(tmp_path: Path, capsys) -> None:
    """A run folder of an earlier version: its certificate says nothing about a build, and planning over it would
    have its finished arms measured again in place."""
    planned_steps(tmp_path)
    run = tmp_path / "run"
    steps = json.loads((run / "steps.json").read_text(encoding="utf-8"))
    for step in steps:
        if step["name"] == "capture-q27gw":
            step["outputs"] = [str(tmp_path / "store" / "q27gw" / f"conformance{s}") for s in (".json", ".f32")]
    certify.publish_plan(run, [{k: v for k, v in s.items() if k not in ("junit", "may_skip")} for s in steps],
                         json.loads((run / "plan.json").read_text(encoding="utf-8")))
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    capsys.readouterr()
    assert certify.main(["run", str(run)]) == 2 and certify.main(["certificate", str(run)]) == 2
    assert planned_steps(tmp_path) == 2
    assert capsys.readouterr().err.count("new --out folder") == 3
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before


def test_an_arm_is_measured_again_when_its_artifact_or_build_changed(tmp_path: Path) -> None:
    build = (tmp_path / "build").resolve()
    (build / "tests").mkdir(parents=True)
    program = build / "tests" / "infernix_qwen4_real_cases.exe"
    program.write_bytes(b"one")
    model = tmp_path / "m.infernix"
    model.write_bytes(b"weights")
    corpus = tmp_path / "manifest.json"
    corpus.write_text("{}", encoding="utf-8")
    arm = certify.Step("D", "arm", ["certify", "prefill", str(model), "--corpus", str(corpus)], ["o"], 1)
    suite = certify.Step("F", "suite", ["ctest", "--test-dir", str(build)], ["o"], 1,
                         env={"INFERNIX_QWEN4_ARTIFACT": str(model)})
    first = [certify.step_fingerprint(s, build) for s in (arm, suite)]
    os.utime(corpus, ns=(1, 1))  # a checkout touches the corpus and changes nothing
    assert [certify.step_fingerprint(s, build) for s in (arm, suite)] == first
    program.write_bytes(b"rebuilt")
    assert certify.step_fingerprint(arm, build) == first[0] and certify.step_fingerprint(suite, build) != first[1]
    model.write_bytes(b"converted again")
    assert certify.step_fingerprint(arm, build) != first[0]


def test_the_recorded_time_is_the_file_clocks() -> None:
    # 2026-01-01T00:00:00Z on each implementation's clock.
    ns = 1_767_225_600 * 10**9
    if os.name == "nt":
        assert certify.recorded_time(ns) == {134_116_992_000_000_000}
    else:
        assert certify.recorded_time(ns) == {-4_670_438_400 * 10**9, ns}


def test_the_group_pattern_takes_exactly_the_group_entries(tmp_path: Path) -> None:
    import re

    root = Path(__file__).resolve().parents[2] / "tests" / "models"
    text = "".join((root / family / "tests.cmake").read_text(encoding="utf-8") for family in ("qwen3_5", "qwen4"))
    groups = [n for n in re.findall(r"infernix_add_real_group\((\S+)", text) if "_artifact_pass_" not in n]
    cases = re.findall(r"infernix_add_real_case\((\S+)", text)
    assert len(groups) >= 9 and len(cases) > 60
    assert [n for n in groups if not re.search(certify.GROUPED, n)] == []
    assert [n for n in cases if re.search(certify.GROUPED, n)] == []
    # Each pattern of tests allowed to skip names tests that exist, apart from the ones a suite leaves out anyway.
    names = cases + re.findall(r"infernix_add_test\((\S+)", text)
    for suite, pattern in certify.MAY_SKIP.items():
        family = "infernix_qwen4_" if "qwen4" in suite else "infernix_qwen3_5_"
        assert [n for n in names if n.startswith(family) and re.search(pattern, n)], suite
    assert len([n for n in cases if n.startswith("infernix_qwen4_") and re.search(certify.NO_DRAFTER, n)]) == 5


def ctest_suite(tmp_path: Path, tests: dict[str, int], may_skip: str) -> dict:
    """The result certify records for a CTest suite whose tests exit with these codes (77 skips)."""
    from types import SimpleNamespace

    build = tmp_path / "suite"
    build.mkdir()
    python = Path(sys.executable).as_posix()
    (build / "exit.py").write_text("import sys\nsys.exit(int(sys.argv[1]))\n", encoding="utf-8")
    (build / "CTestTestfile.cmake").write_text("".join(
        f'add_test({name} "{python}" "{(build / "exit.py").as_posix()}" "{code}")\n'
        f"set_tests_properties({name} PROPERTIES SKIP_RETURN_CODE 77)\n" for name, code in tests.items()), encoding="utf-8")
    run = tmp_path / "suite-run"
    (run / "logs").mkdir(parents=True)
    result, junit = run / "checks" / "f.json", run / "checks" / "f.junit.xml"
    step = certify.Step("F", "f", [certify.ctest_exe(), "--test-dir", str(build), "--no-tests=error", "--output-junit",
                                   str(junit)], [str(result)], 2, check=str(result), junit=str(junit), may_skip=may_skip)
    certify.publish_plan(run, [certify.asdict(step)], {"provenance": {}})
    certify.run_command(SimpleNamespace(run=str(run), blocks=None, dry_run=False, retry_failed=False))
    return json.loads(result.read_text(encoding="utf-8"))


@pytest.mark.skipif(not Path(certify.ctest_exe()).is_file(), reason="needs ctest")
@pytest.mark.parametrize("tests, passed, unexpected", [
    ({"a_plain_test": 0, "a_dflash2_test": 77}, False, ["a_dflash2_test"]),
    ({"a_plain_test": 0, "a_golden_test": 77}, True, []),
    ({"a_plain_test": 1, "a_golden_test": 77}, False, []),
])
def test_a_suite_whose_test_skipped_passes_only_where_the_skip_is_expected(tmp_path: Path, monkeypatch, tests, passed,
                                                                           unexpected) -> None:
    """IC-D54: CTest exits 0 when a test skips, and the certificate counted the suite as passed."""
    monkeypatch.setattr(certify, "certificate_command", lambda args: 0)
    result = ctest_suite(tmp_path, tests, "_golden_")
    assert result["passed"] is passed and result["unexpected_skips"] == unexpected
    assert all(name in result["detail"] for name, code in tests.items() if code == 77)


def test_the_rc_suite_without_a_drafter_says_what_it_leaves_out(tmp_path: Path) -> None:
    (tmp_path / "local.json").write_text(json.dumps({"rc": {"path": "/m/rc.infernix"}}), encoding="utf-8")
    assert certify.main(["plan", "--artifacts", str(tmp_path / "local.json"), "--build", str(tmp_path / "b"),
                         "--store", str(tmp_path / "s"), "--out", str(tmp_path / "r"), "--only", "rc"]) == 0
    plan_json = json.loads((tmp_path / "r" / "plan.json").read_text(encoding="utf-8"))
    assert any("functional-qwen4-rc without its DFlash2 cases" in c["name"] for c in plan_json["checks"])
    step = next(s for s in certify.load_plan(tmp_path / "r")[0] if s.name == "functional-qwen4-rc")
    assert "_dflash2_" in step.may_skip and "_group_" in step.argv[step.argv.index("-E") + 1]
    _, with_drafter = plan(tmp_path, ("rc",), out="with")
    assert any(c["name"] == "F functional-qwen4-rc" for c in with_drafter["checks"])
    step = next(s for s in certify.load_plan(tmp_path / "with")[0] if s.name == "functional-qwen4-rc")
    assert "_dflash2_" not in step.may_skip


def test_a_declared_design_discloses_its_shipped_routes_against_lossless(tmp_path: Path) -> None:
    steps, plan_json = plan(tmp_path, ("q27", "q27gw"))
    by_name = {s["name"]: s["argv"] for s in steps}
    disclosures = {d["label"]: d for d in plan_json["disclosures"]}
    item = disclosures["q27 default route against lossless (engine and design error)"]
    assert "kv" not in item  # reported, no ceiling
    argv = by_name["arm-q27-main-bf16-prefill-default-vs-lossless"]
    assert argv[argv.index("--reference") + 1].endswith(f"main-lossless-s{certify.SCORING}.ref")
    assert not any(label.startswith("q27gw") and "against lossless" in label for label in disclosures)


def test_a_step_is_done_only_with_its_payload_beside_the_metadata(tmp_path: Path) -> None:
    # DR-669: a reference's scores and an arm's rows are outputs, not only the JSON sidecar
    steps, _ = plan(tmp_path, ("q27gw", "q27"))
    by_name = {s["name"]: s["outputs"] for s in steps}
    reference = by_name["ref-q27gw-lossless"]
    assert reference[0].endswith(".ref") and reference[1] == reference[0] + ".json"
    assert any(o.endswith(".positions.csv") for o in by_name["arm-q27gw-main-bf16-prefill-default"])
    assert any(o.endswith(".positions.csv") for o in by_name["arm-q27gw-main-bf16-decode-default-one"])
    design = by_name["ref-q27-design-bf16"]
    assert design[0].endswith(".ref") and any(o.endswith(".compare.positions.csv") for o in design)


def test_the_functional_suites_select_exactly_their_cases_and_artifacts(tmp_path: Path) -> None:
    # DR-667, DR-980, DR-981, DR-990, DR-674
    build = tmp_path / "build"
    (build / "tests").mkdir(parents=True)
    (build / "tests" / "infernix_qwen3_5_real_cases").write_bytes(b"")       # a single-config tree: no Release, no .exe
    steps, _ = plan(tmp_path, ("q27", "q35"))
    by_name = {s["name"]: s for s in steps}
    for name in ("functional-qwen3_5-q27", "functional-qwen3_5-q35"):
        argv = by_name[name]["argv"]
        assert "--no-tests=error" in argv
        assert argv[argv.index("-L") + 1] == "^(real|real_case)$"          # not -L real, which also takes real_case
        assert "_group_" in argv[argv.index("-E") + 1]                      # a group runs cases whatever -E names
    q27, q35 = by_name["functional-qwen3_5-q27"]["env"], by_name["functional-qwen3_5-q35"]["env"]
    assert q27["INFERNIX_TEST_ARTIFACT"].endswith("q27.infernix")
    assert q27["INFERNIX_TEST_MOE_ARTIFACT"] == "" and q27["INFERNIX_TEST_OFFLOADED_ARTIFACT"] == ""
    assert q35["INFERNIX_TEST_MOE_ARTIFACT"].endswith("q35.infernix") and q35["INFERNIX_TEST_OFFLOADED_ARTIFACT"] == ""
    prefill = by_name["functional-qwen3_5-q35-dflash-prefill"]["argv"]
    assert Path(prefill[0]) == build.resolve() / "tests" / "infernix_qwen3_5_real_cases"   # found, not a Release .exe
    assert prefill[1:] == ["dflash_prefill", "dflash"]


def test_the_rc_suite_takes_its_own_families_drafter(tmp_path: Path) -> None:
    # DR-668: the first LOCAL entry with a drafter is another family's
    local = {"q27": {"path": "/m/q27.infernix", "draft_model": "/m/q27-dflash2.infernix"},
             "rc": {"path": "/m/rc.infernix"}, "d8": {"path": "/m/d8.infernix", "draft_model": "/m/fn-dflash2.infernix"}}
    (tmp_path / "local.json").write_text(json.dumps(local), encoding="utf-8")
    assert certify.main(["plan", "--artifacts", str(tmp_path / "local.json"), "--build", str(tmp_path / "b"),
                         "--store", str(tmp_path / "s"), "--out", str(tmp_path / "r"), "--only", "rc,d8"]) == 0
    steps = json.loads((tmp_path / "r" / "steps.json").read_text(encoding="utf-8"))
    env = next(s for s in steps if s["name"] == "functional-qwen4-rc")["env"]
    assert env["INFERNIX_QWEN4_DFLASH2"] == "/m/fn-dflash2.infernix"
    local["rc"]["draft_model"] = "/m/rc-dflash2.infernix"
    (tmp_path / "local.json").write_text(json.dumps(local), encoding="utf-8")
    assert certify.main(["plan", "--artifacts", str(tmp_path / "local.json"), "--build", str(tmp_path / "b"),
                         "--store", str(tmp_path / "s"), "--out", str(tmp_path / "r2"), "--only", "rc,d8"]) == 0
    steps = json.loads((tmp_path / "r2" / "steps.json").read_text(encoding="utf-8"))
    assert next(s for s in steps if s["name"] == "functional-qwen4-rc")["env"]["INFERNIX_QWEN4_DFLASH2"] == \
        "/m/rc-dflash2.infernix"


def test_the_rc_suite_without_a_drafter_does_not_inherit_one(tmp_path: Path, monkeypatch) -> None:
    # RX-719: a drafter in certify's own environment would reach the suite unrecorded by its reuse identity.
    monkeypatch.setenv("INFERNIX_QWEN4_DFLASH2", "/ambient/dflash2.infernix")
    (tmp_path / "local.json").write_text(json.dumps({"rc": {"path": "/m/rc.infernix"}}), encoding="utf-8")
    assert certify.main(["plan", "--artifacts", str(tmp_path / "local.json"), "--build", str(tmp_path / "b"),
                         "--store", str(tmp_path / "s"), "--out", str(tmp_path / "r"), "--only", "rc"]) == 0
    steps = json.loads((tmp_path / "r" / "steps.json").read_text(encoding="utf-8"))
    step = next(s for s in steps if s["name"] == "functional-qwen4-rc")
    assert step["env"]["INFERNIX_QWEN4_DFLASH2"] == ""  # blank: the real tests read it as no drafter
    assert dict(certify.os.environ, **step["env"])["INFERNIX_QWEN4_DFLASH2"] == ""  # what run_step hands the child


def test_an_interrupted_step_leaves_no_child_running(tmp_path: Path, monkeypatch) -> None:
    # DR-675
    (tmp_path / "logs").mkdir()
    started = []

    class Interrupted(certify.subprocess.Popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)
            self.first = True

        def wait(self, timeout=None):
            if self.first:
                self.first = False
                raise KeyboardInterrupt
            return super().wait(timeout)

    monkeypatch.setattr(certify.subprocess, "Popen", Interrupted)
    step = certify.Step(block="F", name="sleepy", outputs=[str(tmp_path / "o.json")], minutes=1,
                        argv=[sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        certify.run_step(step, tmp_path)
        raised = False
    except KeyboardInterrupt:
        raised = True
    assert raised and started and started[0].poll() is not None, "the interrupted step's process is still running"


def test_a_check_whose_reference_is_missing_waits_for_it(tmp_path: Path, monkeypatch) -> None:
    # RX-1327: C0 re-scores a C1 reference; with the reference missing (its step failed) the check is not run and not
    # recorded as a failure, so the run after the reference is made judges it.
    reference = tmp_path / "store" / "a" / "main-lossless.ref"
    result = tmp_path / "checks" / "verify.json"
    (tmp_path / "logs").mkdir()
    step = certify.Step(block="C0", name="verify", argv=["x"], outputs=[str(result)], minutes=1, check=str(result),
                        needs=[str(reference)])
    certify.publish_plan(tmp_path, [certify.asdict(step)], {"provenance": {}})
    ran = []

    def fake_run_step(s, run):
        ran.append(1)
        (Path(run) / "logs" / f"{s.name}.log").write_text("verified\n", encoding="utf-8")
        return 0, 1.0

    monkeypatch.setattr(certify, "run_step", fake_run_step)
    monkeypatch.setattr(certify, "certificate_command", lambda args: 0)
    from types import SimpleNamespace

    def go():
        certify.run_command(SimpleNamespace(run=str(tmp_path), blocks=None, dry_run=False, retry_failed=False))

    go()
    blocked = json.loads(result.read_text(encoding="utf-8"))
    assert not ran and blocked["passed"] is False and blocked["retryable"] is True and blocked.get("blocked") is True
    reference.parent.mkdir(parents=True)
    reference.write_bytes(b"reference")
    go()
    assert ran == [1] and json.loads(result.read_text(encoding="utf-8"))["passed"] is True


def test_a_result_of_another_build_is_made_again(tmp_path: Path, monkeypatch) -> None:
    # RX-1334: a run folder planned again on a rebuilt binary keeps its old results under the same names; a step whose
    # build file changed runs again, and an unchanged one resumes.
    build = tmp_path / "build"
    build.mkdir()
    exe = build / "infernix-certify.exe"
    exe.write_bytes(b"build A")
    run = tmp_path / "run"
    result = run / "arms" / "a.json"
    result.parent.mkdir(parents=True)
    (run / "logs").mkdir()
    step = certify.Step(block="C", name="a", argv=[str(exe), "measure"], outputs=[str(result)], minutes=1)
    certify.publish_plan(run, [certify.asdict(step)], {"provenance": {"build": str(build)}})
    ran = []

    def fake_run_step(s, folder):
        ran.append(exe.read_bytes())
        result.write_text(json.dumps({"by": exe.read_bytes().decode()}), encoding="utf-8")
        return 0, 1.0

    monkeypatch.setattr(certify, "run_step", fake_run_step)
    monkeypatch.setattr(certify, "certificate_command", lambda args: 0)
    from types import SimpleNamespace

    def go():
        certify.run_command(SimpleNamespace(run=str(run), blocks=None, dry_run=False, retry_failed=False))

    go()
    go()                                      # the same build resumes: nothing runs again
    assert ran == [b"build A"]
    exe.write_bytes(b"build B, rebuilt")
    go()                                      # another build: its result is made again
    assert ran == [b"build A", b"build B, rebuilt"]
    assert json.loads(result.read_text(encoding="utf-8"))["by"] == "build B, rebuilt"


class FinishedRun:
    """A run folder that build A finished: a measured arm (block D) and an end-to-end check (block F), which the
    certificate passes. `fail` maps a step to the exit code it then ends with and whether it wrote its results first."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.build, self.folder = tmp_path / "build", tmp_path / "run"
        self.build.mkdir()
        self.exe = self.build / "infernix-certify.exe"
        self.exe.write_bytes(b"build A")
        (self.folder / "logs").mkdir(parents=True)
        self.arm, self.check = self.folder / "arms" / "a", self.folder / "checks" / "f.json"
        self.ran: list[str] = []
        self.fail: dict[str, tuple[int, bool]] = {}
        steps = [certify.Step(block="D", name="arm", argv=[str(self.exe), "prefill"],
                              outputs=[f"{self.arm}.positions.csv", f"{self.arm}.json"], minutes=1),
                 certify.Step(block="F", name="check", argv=[str(self.exe), "check"], outputs=[str(self.check)], minutes=1)]
        plan = {"provenance": {"build": str(self.build)}, "disclosures": [{"label": "arm", "arm": str(self.arm)}],
                "checks": [{"name": "check", "result": str(self.check)}]}
        certify.publish_plan(self.folder, [certify.asdict(s) for s in steps], plan)
        monkeypatch.setattr(certify, "run_step", self.measure)
        assert self.run() == 0 and self.ran == ["arm", "check"]
        self.ran.clear()

    def measure(self, step, folder) -> tuple[int, float]:
        self.ran.append(step.name)
        code, writes = self.fail.get(step.name, (0, True))
        if writes and step.name == "arm":
            write_arm(self.arm, range(16))
        elif writes:  # as tools.quality.iqs_e2e does, which exits 1 beside a failing result
            self.check.parent.mkdir(exist_ok=True)
            self.check.write_text(json.dumps({"passed": code == 0, "detail": "measured"}), encoding="utf-8")
        return code, 1.0

    def run(self, *options: str) -> int:
        return certify.main(["run", str(self.folder), *options])

    def certificate(self) -> dict:
        return json.loads((self.folder / "certificate" / "certificate.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("code", [1, certify.TIMED_OUT])
def test_a_step_that_fails_leaves_no_earlier_builds_result(tmp_path: Path, monkeypatch, code) -> None:
    """The new build refuses an arm before it writes a row: the old build's complete rows stood for it."""
    run = FinishedRun(tmp_path, monkeypatch)
    assert run.run() == 0 and not run.ran  # the same build: every finished step is skipped
    run.exe.write_bytes(b"build B, rebuilt")
    run.fail = {"arm": (code, False)}
    assert run.run() == 2 and run.ran == ["arm", "check"]
    assert not list((run.folder / "arms").iterdir()), "the failed step left the earlier build's rows"
    assert not run.certificate()["passed"]
    run.ran.clear()
    run.fail = {}
    assert run.run() == 0 and run.ran == ["arm"], "the failed step was not run again, or a finished one was"


def test_the_certificate_refuses_results_the_plans_build_did_not_make(tmp_path: Path, monkeypatch) -> None:
    run = FinishedRun(tmp_path, monkeypatch)
    run.exe.write_bytes(b"build B, rebuilt")
    assert certify.main(["certificate", str(run.folder)]) == 2
    assert [item["label"] for item in run.certificate()["unusable"]] == ["arm", "check"]
    # Only some blocks made again: the others' results are still the earlier build's.
    assert run.run("--blocks", "F") == 2 and run.ran == ["check"]
    assert [item["label"] for item in run.certificate()["unusable"]] == ["arm"]
    assert set(certify.read_stamps(run.folder)) == {"check"}, "--reuse would take the arm the certificate refuses"
    assert run.run() == 0 and run.ran == ["check", "arm"]
    assert run.certificate()["unusable"] == []


def test_a_measurement_that_ends_with_an_error_is_not_finished_and_a_failing_check_is(tmp_path: Path, monkeypatch) -> None:
    run = FinishedRun(tmp_path, monkeypatch)
    run.exe.write_bytes(b"build B, rebuilt")
    run.fail = {"arm": (1, True), "check": (1, True)}
    assert run.run() == 2
    certificate = run.certificate()
    assert [item["label"] for item in certificate["unusable"]] == ["arm"]
    assert [(c["name"], c["passed"]) for c in certificate["checks"]] == [("check", False)]
    run.ran.clear()
    run.fail = {}
    assert run.run() == 1 and run.ran == ["arm"], "a check that ran and failed was run again"


def test_a_run_stopped_in_a_step_keeps_no_stamp_for_it(tmp_path: Path, monkeypatch) -> None:
    """Build B is stopped after the arm wrote its rows and before the step ended; build A, back in its place, must not
    take them for its own."""
    run = FinishedRun(tmp_path, monkeypatch)
    built = os.stat(run.exe)
    run.exe.write_bytes(b"build B, rebuilt")

    def stopped(step, folder):
        run.measure(step, folder)
        raise KeyboardInterrupt

    monkeypatch.setattr(certify, "run_step", stopped)
    with pytest.raises(KeyboardInterrupt):
        run.run()
    monkeypatch.setattr(certify, "run_step", run.measure)
    run.ran.clear()
    run.exe.write_bytes(b"build A")
    os.utime(run.exe, ns=(built.st_atime_ns, built.st_mtime_ns))
    assert run.run() == 0 and run.ran == ["arm"]


def test_a_check_the_watchdog_killed_runs_again_and_a_real_failure_only_on_request(tmp_path: Path, monkeypatch) -> None:
    # DR-955
    result = tmp_path / "checks" / "f.json"
    result.parent.mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "f.log").write_text("log\n", encoding="utf-8")
    step = certify.Step(block="F", name="f", argv=["x"], outputs=[str(result)], minutes=1, check=str(result))
    certify.publish_plan(tmp_path, [certify.asdict(step)], {"provenance": {}})
    exits = [certify.TIMED_OUT, 1, 1]
    ran = []

    def fake_run_step(s, run):
        ran.append(1)
        return exits[len(ran) - 1], 1.0

    monkeypatch.setattr(certify, "run_step", fake_run_step)
    monkeypatch.setattr(certify, "certificate_command", lambda args: 0)
    from types import SimpleNamespace

    def go(retry_failed=False):
        certify.run_command(SimpleNamespace(run=str(tmp_path), blocks=None, dry_run=False, retry_failed=retry_failed))

    go()
    assert json.loads(result.read_text(encoding="utf-8"))["retryable"] is True
    go()                                      # killed by the watchdog: run again, and it failed on its own now
    assert len(ran) == 2 and json.loads(result.read_text(encoding="utf-8"))["retryable"] is False
    go()                                      # a real failure stays recorded
    assert len(ran) == 2
    go(retry_failed=True)
    assert len(ran) == 3
    history = (tmp_path / "status.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["exit"] for line in history] == [certify.TIMED_OUT, 1, 1]


def test_a_misspelled_block_or_key_is_an_error_not_a_quiet_success(tmp_path: Path, monkeypatch, capsys) -> None:
    # RX-830
    from types import SimpleNamespace

    result = tmp_path / "checks" / "f.json"
    step = certify.Step(block="F", name="f", argv=["x"], outputs=[str(result)], minutes=1, check=str(result))
    certify.publish_plan(tmp_path, [certify.asdict(step)], {"provenance": {}})
    ran = []
    monkeypatch.setattr(certify, "run_step", lambda s, run: ran.append(1) or (0, 1.0))
    monkeypatch.setattr(certify, "certificate_command", lambda args: ran.append("certificate") or 0)
    for dry_run in (False, True):
        code = certify.run_command(SimpleNamespace(run=str(tmp_path), blocks="F,Q", dry_run=dry_run, retry_failed=False))
        assert code == 2 and not ran
        assert "unknown block(s) in --blocks: Q" in capsys.readouterr().err
    local = tmp_path / "local.json"
    local.write_text("{}", encoding="utf-8")
    assert certify.main(["plan", "--artifacts", str(local), "--build", str(tmp_path / "b"), "--store",
                         str(tmp_path / "s"), "--out", str(tmp_path / "r"), "--only", "q27,nonesuch"]) == 2
    assert "nonesuch" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()


def test_a_run_whose_plan_files_come_from_two_plannings_is_refused(tmp_path: Path, monkeypatch, capsys) -> None:
    # RX-831
    from types import SimpleNamespace

    old = certify.Step(block="F", name="old", argv=["x"], outputs=[str(tmp_path / "old.json")], minutes=1)
    new = certify.Step(block="F", name="new", argv=["y"], outputs=[str(tmp_path / "new.json")], minutes=1)
    certify.publish_plan(tmp_path, [certify.asdict(old)], {"provenance": {}, "decisions": ["old"]})
    plan_before = (tmp_path / "plan.json").read_text(encoding="utf-8")
    # the second planning stopped after its first file: new steps beside the old decisions
    (tmp_path / "steps.json").write_text(json.dumps([certify.asdict(new)]), encoding="utf-8")
    assert (tmp_path / "plan.json").read_text(encoding="utf-8") == plan_before
    ran = []
    monkeypatch.setattr(certify, "run_step", lambda s, run: ran.append(s.name) or (0, 1.0))
    monkeypatch.setattr(certify, "certificate_command", lambda args: ran.append("certificate") or 0)
    code = certify.run_command(SimpleNamespace(run=str(tmp_path), blocks=None, dry_run=False, retry_failed=False))
    assert code == 2 and not ran
    assert "not from one planning" in capsys.readouterr().err


def test_a_nonzero_exit_cannot_stamp_a_passing_check(tmp_path):
    output = tmp_path / "check.json"
    step = certify.Step("F", "check", [], [str(output)], 1)
    for passed in (True, False):
        output.write_text(json.dumps({"passed": passed}))
        for code in (1, 2, -9, 124):
            assert certify.finished(step, code) == (not passed and code == 1)
