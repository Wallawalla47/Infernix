"""The IQS-2 run plan (tools/quality/certify.py): every reference a step reads is made by an earlier step, every
decision has its arm and noise twin planned, and the declared designs use their design references."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from tools.quality import certify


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
    for key, weights in (("mistral5", "served"), ("mistral5-exact", "exact"), ("mistral5-q8", "default")):
        native = commands[f"arm-{key}-main-bf16-prefill-default"]
        assert value(native, "--weights") == weights
        assert value(commands["twin-" + key], "--weights") == weights
        assert value(native, "--reference") == value(commands["twin-" + key], "--reference")
    codec = commands["ref-mistral5-design-fp8-blocked"]
    assert "design-bf16" in value(codec, "--reference")
    assert value(codec, "--weights") == "served" and value(codec, "--reference-experts") == "mxfp8"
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
    (earlier / "checks" / "shadow-q27gw.json").write_text('{"passed": true}', encoding="utf-8")
    (earlier / "checks" / "e2e-q27gw-identity.json").write_text('{"passed": true}', encoding="utf-8")
    (earlier / "arms" / "q27gw-main-bf16-prefill-default.json").write_text("{}", encoding="utf-8")
    names, same = planned("same", "--reuse", str(earlier))
    assert "e2e-q27gw-identity" not in names and "arm-q27gw-main-bf16-prefill-default" not in names
    reused = next(c for c in same["checks"] if c["name"].startswith("B q27gw reference conformance (G1, from"))
    assert reused["require"] == {"complete": True}, "a reused G1 result is not held to whole coverage"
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
    steps, _ = plan(tmp_path, ("q27gw",), mode="release", extra=("--reuse", str(earlier)), out="same")
    assert "e2e-q27gw-identity" not in {s["name"] for s in steps}, "an unchanged golden did not reuse the result"
    golden.write_text('{"tokens": [1, 2, 4]}', encoding="utf-8")
    steps, _ = plan(tmp_path, ("q27gw",), mode="release", extra=("--reuse", str(earlier)), out="changed")
    assert "e2e-q27gw-identity" in {s["name"] for s in steps}, "a result against another golden was reused"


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
        (earlier / "arms" / f"{name}.json").write_text("{}", encoding="utf-8")
    (earlier / "checks" / "e2e-q27gw-identity.json").write_text('{"passed": true}', encoding="utf-8")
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
