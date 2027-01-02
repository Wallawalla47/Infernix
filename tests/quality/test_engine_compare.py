"""The engine comparison's plan and report (tools/quality/engine_compare.py): which arms a weight set takes, how
the fast-path arms follow the default arms' selection, and the decision rule's labels on synthetic arms."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools.quality import engine_compare, llama_kld


@pytest.fixture(autouse=True)
def private_gpu_lock(tmp_path, monkeypatch):
    """`run` reserves the GPU; the steps here are stubs, so on a lock of their own."""
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))
    monkeypatch.delenv("INFERNIX_GPU_SESSION", raising=False)


def _config(tmp_path, **extra):
    config = {"name": "test", "certify": "certify.exe", "artifact": "model.infernix", "text": "wiki.test.raw",
              "work": str(tmp_path), "kv": "int8", "route_args": ["--ngram-volume", "v.ngram"],
              "spec": ["--spec", "mtp", "--draft-tokens", "auto"], **extra}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return engine_compare._load_config(path)


def _meta(tmp_path, arm_id, **meta):
    (tmp_path / f"{arm_id}.json").write_text(json.dumps(meta), encoding="utf-8")


def _ids(steps):
    return [s.id for s in steps]


def _sealed(config):
    """What run writes as its steps finish: the work directory's manifest and every finished step's identity."""
    work = Path(config["work"])
    (work / "manifest.json").write_text(json.dumps(engine_compare.manifest(config)), encoding="utf-8")
    (work / "identity").mkdir(exist_ok=True)
    for step in engine_compare.plan(config)[0]:
        if engine_compare._payload(config, step):
            (work / "identity" / f"{step.id}.json").write_text(
                json.dumps(engine_compare.step_identity(config, step)), encoding="utf-8")
    return config


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_killed_adapter_takes_its_engine_with_it(tmp_path):
    # RX-1373: the adapter starts its own engine; killing the adapter alone left the engine running into the next arm.
    import subprocess
    import sys
    import time

    pid_file = tmp_path / "grandchild.pid"
    script = ("import subprocess, sys, time, pathlib\n"
              "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
              f"pathlib.Path({str(pid_file)!r}).write_text(str(g.pid))\n"
              "time.sleep(120)\n")
    child = subprocess.Popen([sys.executable, "-c", script], start_new_session=os.name != "nt")
    try:
        until = time.monotonic() + 30
        while not pid_file.exists() and time.monotonic() < until:
            time.sleep(0.1)
        grandchild = int(pid_file.read_text())
        assert _alive(grandchild)
        engine_compare._kill_tree(child)
        child.wait(timeout=30)
        until = time.monotonic() + 10
        while _alive(grandchild) and time.monotonic() < until:
            time.sleep(0.1)
        assert not _alive(grandchild)
    finally:
        if child.poll() is None:
            child.kill()


def test_the_static_arms_and_the_reference(tmp_path):
    config = _config(tmp_path, arms="split")
    steps, notes = engine_compare.plan(config)
    assert _ids(steps) == ["reference", "P-twin-s1", "P-twin-s2", "P-reproducible-bf16", "P-reproducible-int8",
                           "P-default-int8", "D-reproducible-int8-c8", "D-reproducible-int8-c1-check", "D-default-int8-c1",
                           "D-default-int8-c8", "D-reproducible-int8-spec-c1", "D-default-int8-spec-c1"]
    reference = steps[0].argv
    assert reference[1:3] == ["reference", "model.infernix"] and "--ngram-volume" in reference
    assert reference[reference.index("--chunks") + 1] == "0"
    assert reference[reference.index("--logits-dtype") + 1] == "bf16"
    # One logits precision for every arm: each Infernix arm's head writes it (a softcap after the head stays FP32).
    twin = steps[1].argv
    assert twin[1] == "prefill" and twin[-5:] == ["--lossless", "--noise-seed", "1", "--logits-dtype", "bf16"]
    by_id = {s.id: s.argv for s in steps}
    assert by_id["P-default-int8"][-2:] == ["--logits-dtype", "bf16"]
    assert by_id["D-default-int8-c1"][-2:] == ["--logits-dtype", "bf16"]
    assert "--no-cuda-graph" not in by_id["D-default-int8-c1"] and "D-default-int8-c1-graphs" not in by_id
    assert any("follow once" in note for note in notes)
    fp32 = engine_compare.plan(_config(tmp_path, arms="split", logits="fp32"))[0]
    assert fp32[0].argv[fp32[0].argv.index("--logits-dtype") + 1] == "fp32"
    assert all("--round-logits" not in s.argv and "--logits-dtype" not in s.argv for s in fp32[1:])


def test_eager_capture_takes_a_graph_check(tmp_path):
    steps, _ = engine_compare.plan(_config(tmp_path, arms="split", decode_cuda_graph=False))
    by_id = {s.id: s for s in steps}
    assert "--no-cuda-graph" in by_id["D-default-int8-c1"].argv
    graphs, eager = by_id["D-default-int8-c1-graphs"], by_id["D-default-int8-c1-eager"]
    assert "--no-cuda-graph" not in graphs.argv and "--no-cuda-graph" in eager.argv and graphs.base == eager.id
    for step in (graphs, eager):
        # The observed form reads the head's own log-probabilities, so the head writes the precision.
        assert "--observed-only" in step.argv and step.argv[-2:] == ["--logits-dtype", "bf16"]
        assert step.argv[step.argv.index("--chunks") + 1] == "40"


def test_paths_follow_the_default_arms(tmp_path):
    config = _config(tmp_path, arms="split")
    _meta(tmp_path, "P-default-int8", load={"fast_paths": ["prompt-pv8", "fp16-gdn-state"]})
    _meta(tmp_path, "D-default-int8-c1", load={"fast_paths": ["prompt-pv8", "batched-decode", "batched-a4-decode",
                                                              "preemption", "fp16-gdn-state"]})
    _meta(tmp_path, "D-default-int8-spec-c1", load={"fast_paths": ["batched-decode", "adaptive-speculation", "adaptive-mtp"]})
    steps, notes = engine_compare.plan(config)
    by_id = {s.id: s for s in steps}
    assert "P-path-prompt-pv8" in by_id and "D-path-prompt-pv8" not in by_id  # prompt only
    assert by_id["P-path-prompt-pv8"].base == "P-reproducible-int8"
    assert {"P-path-fp16-gdn-state", "D-path-fp16-gdn-state"} <= set(by_id)
    assert by_id["D-path-batched-decode"].base == "D-reproducible-int8-c8"
    a4 = by_id["D-path-batched-a4-decode"]
    assert a4.base == "D-path-batched-decode"
    flags = [a4.argv[i + 1] for i, part in enumerate(a4.argv) if part == "--fast-path"]
    assert flags == ["batched-decode", "batched-a4-decode"] and "--reproducible" in a4.argv
    mtp = by_id["D-path-adaptive-mtp"]
    assert mtp.base == "D-path-adaptive-speculation" and "--spec" in mtp.argv
    assert mtp.argv[mtp.argv.index("--concurrency") + 1] == "1"
    assert by_id["D-path-adaptive-speculation"].base == "D-reproducible-int8-spec-c1"
    assert any(note.startswith("preemption: not measured") for note in notes)
    assert not any("follow once" in note for note in notes)


def test_the_default_plan_measures_the_shipped_configuration(tmp_path):
    # The configuration as shipped against the floor: the prompt path and drafting decode at one request and at the
    # concurrency; no control, no plain decode, no path-by-path arms, whatever the default arms report.
    _meta(tmp_path, "P-default-int8", load={"fast_paths": ["prompt-pv8"]})
    steps, notes = engine_compare.plan(_config(tmp_path))
    assert _ids(steps) == ["reference", "P-twin-s1", "P-twin-s2", "P-default-int8", "D-default-int8-spec-c1",
                           "D-default-int8-spec-c8"]
    by_id = {s.id: s.argv for s in steps}
    for arm_id in ("D-default-int8-spec-c1", "D-default-int8-spec-c8"):
        argv = by_id[arm_id]
        assert argv[argv.index("--spec") + 1] == "mtp" and "--reproducible" not in argv and "--fast-path" not in argv
    assert by_id["D-default-int8-spec-c8"][by_id["D-default-int8-spec-c8"].index("--concurrency") + 1] == "8"
    assert notes == []
    eager = {s.id: s for s in engine_compare.plan(_config(tmp_path, decode_cuda_graph=False))[0]}
    graphs = eager["D-default-int8-spec-c1-graphs"]
    assert graphs.base == "D-default-int8-spec-c1-eager" and "--spec" in graphs.argv and "--observed-only" in graphs.argv
    assert "--no-cuda-graph" in eager["D-default-int8-spec-c1"].argv
    assert [s.id for s in engine_compare.plan(_config(tmp_path, spec=[]))[0]][-1] == "P-default-int8"
    # Concurrency 1: the one-request arm is the concurrency arm, listed (and reported) once.
    single = _ids(engine_compare.plan(_config(tmp_path, concurrency=1))[0])
    assert single.count("D-default-int8-spec-c1") == 1 and len(single) == len(set(single))


def test_the_report_divides_the_defaults_by_the_floor(tmp_path):
    config = _config(tmp_path, decode=False, spec=[])
    rng = np.random.default_rng(7)
    n = 8000
    _meta(tmp_path, "reference.kld", chunks=40)
    floor = rng.exponential(2e-3, n)
    for seed in (1, 2):
        _arm(tmp_path, f"P-twin-s{seed}", rng.permutation(floor), rng.random(n) > 0.01)
    _arm(tmp_path, "P-default-int8", 3.0 * floor, rng.random(n) > 0.02)
    result = engine_compare.report(_sealed(config), resamples=200)
    ratios = result["default_ratios"]["P-default-int8"]
    assert abs(ratios["mean_kld"][0] - 3.0) < 1e-6 and ratios["mean_kld"][1] < 3.0 < ratios["mean_kld"][2]
    assert 1.5 < ratios["disagreement"][0] < 2.5 and ratios["disagreement"][1] <= ratios["disagreement"][2]
    assert "## Every row against honest rounding" in result["markdown"]
    # Perplexity as a change from the reference's on the same positions, not as two absolute columns.
    assert "| Mean KLD | KLD 99.9% | Top-1 agreement | PPL vs reference |" in result["markdown"]
    assert "The reference's perplexity on the scored positions is" in result["markdown"]
    assert "## Checks" not in result["markdown"]  # no checks ran, no empty heading


def _arm(tmp_path, arm_id, kld, same_top, chunks=40, nll_shift=0.0, digests="values", **meta):
    """An arm; its chunk digests (infernix-certify's) stand for its values ("values"), are given, or absent (None)."""
    n = len(kld)
    chunk = np.repeat(np.arange(chunks), n // chunks)
    llama_kld.write_positions(tmp_path / arm_id, chunk, np.arange(n), kld, np.zeros(n), same_top, 2.0 + nll_shift + kld,
                              np.full(n, 2.0), 0.95 * kld)
    if digests == "values":
        digests = [str(hash((tuple(kld[chunk == c]), tuple(same_top[chunk == c])))) for c in range(chunks)]
    if digests is not None:
        meta |= {"chunk_digests": digests, "digest_of": "each scored row's FP32 logits"}
    _meta(tmp_path, arm_id, arm="llama_prefill", seconds=1.0, **meta)


def test_the_report_labels_each_path(tmp_path):
    config = _config(tmp_path, arms="split", decode=False, spec=[], paths=["prompt-pv8", "fp16-gdn-state", "router-mma"])
    rng = np.random.default_rng(5)
    n = 8000
    _meta(tmp_path, "reference.kld", chunks=40)
    floor = rng.exponential(2e-3, n)
    for seed in (1, 2):
        _arm(tmp_path, f"P-twin-s{seed}", rng.permutation(floor), rng.random(n) > 0.01)
    base = rng.exponential(1e-3, n)
    same = rng.random(n) > 0.005
    for arm_id in ("P-reproducible-bf16", "P-reproducible-int8", "P-default-int8"):
        _arm(tmp_path, arm_id, base, same)
    _arm(tmp_path, "P-path-prompt-pv8", base, same)                       # the same outputs: no effect
    _arm(tmp_path, "P-path-fp16-gdn-state", base * 1.01, same)            # +1 % of 1e-3: within 0.25 x 2e-3
    flipped = same.copy()
    flipped[: n // 20] = False
    _arm(tmp_path, "P-path-router-mma", base * 3.0, flipped)              # far beyond
    result = engine_compare.report(_sealed(config), resamples=400)
    labels = {p["path"]: p["verdict"]["label"] for p in result["paths"]}
    assert labels == {"prompt-pv8": "no effect", "fp16-gdn-state": "rounding-level", "router-mma": "changes outputs"}
    # Candidates RX-77: the same statistics with other outputs (swapped winners) are not "no effect", and without
    # recorded outputs they are reported as the same statistics only.
    _arm(tmp_path, "P-path-prompt-pv8", base, same, digests=["swapped"] * 40)
    swapped = {p["path"]: p["verdict"]["label"] for p in engine_compare.report(_sealed(config), resamples=400)["paths"]}
    assert swapped["prompt-pv8"] == "rounding-level"
    _arm(tmp_path, "P-path-prompt-pv8", base, same, digests=None)
    unrecorded = {p["path"]: p["verdict"]["label"] for p in engine_compare.report(_sealed(config), resamples=400)["paths"]}
    assert unrecorded["prompt-pv8"] == "same statistics (outputs not recorded)"
    assert result["floor"]["mean_kld"] > 1.5e-3
    md = result["markdown"]
    assert "Rounding floor (noise twin, seed 1)" in md and "Infernix default (int8 KV)" in md
    assert "Fast paths, one at a time" in md


def test_a_strided_engine_compares_on_its_own_positions(tmp_path):
    # An adapter's every 4th position (llama-rows --stride 4): its row, and every other arm restricted to its positions
    # with the twin's ratio there; a patched llama-perplexity's positions are bootstrapped instead of its printout.
    config = _config(tmp_path, decode=False, spec=[], paths=[],
                     engines=[{"name": "Basalt first token", "kind": "rows-command", "argv": ["b"], "protocol": "P",
                               "scorer_args": ["--softcap", "30", "--stride", "4"]},
                              {"name": "llama.cpp b12844", "kind": "llama-perplexity", "binary": "lp.exe", "model": "m.gguf",
                               "positions": True}])
    rng = np.random.default_rng(3)
    n = 8000
    _meta(tmp_path, "reference.kld", chunks=40)
    floor = rng.exponential(2e-3, n)
    for seed in (1, 2):
        _arm(tmp_path, f"P-twin-s{seed}", floor, rng.random(n) > 0.01)
    _arm(tmp_path, "P-default-int8", floor, rng.random(n) > 0.01)
    steps, _ = engine_compare.plan(config)
    basalt, llama = steps[-2], steps[-1]
    keep = np.arange(n) % 4 == 0
    chunk = np.repeat(np.arange(40), n // 40)
    llama_kld.write_positions(tmp_path / (basalt.id + ".rows"), chunk[keep], np.arange(n)[keep], 2.0 * floor[keep],
                              np.zeros(keep.sum()), np.ones(keep.sum(), dtype=bool), np.full(keep.sum(), 2.0),
                              np.full(keep.sum(), 2.0))
    _meta(tmp_path, basalt.id + ".rows", arm="llama_rows", stride=4)
    _meta(tmp_path, basalt.id, arm="engine", engine="Basalt first token", positions=str(tmp_path / (basalt.id + ".rows")))
    _arm(tmp_path, llama.id, 1.5 * floor, np.ones(n, dtype=bool))
    printout = tmp_path / "llama.txt"
    printout.write_text("====== KL divergence statistics ======\nMean    KLD:   9.000000 ± 0.1\n", encoding="utf-8")
    _meta(tmp_path, llama.id, arm="engine", engine="llama.cpp b12844", printout=str(printout), positions=str(tmp_path / llama.id))
    result = engine_compare.report(_sealed(config), resamples=50)
    assert abs(result["arms"][llama.id]["stats"]["mean_kld"]["value"] - 1.5 * floor.mean()) < 1e-9  # not the printout's 9
    subset = result["subsets"][basalt.id]
    assert abs(subset[basalt.id]["mean_kld"]["value"] - 2.0 * floor[keep].mean()) < 1e-9
    assert abs(subset["P-default-int8"]["mean_kld"]["value"] - floor[keep].mean()) < 1e-9
    assert abs(subset[llama.id]["mean_kld"]["value"] - 1.5 * floor[keep].mean()) < 1e-9
    assert f"## On the positions of Basalt first token" in result["markdown"]
    assert "| 2.00 [" in result["markdown"]  # Basalt's mean KLD over the twin's on the same positions


def test_an_engine_printout_joins_the_table(tmp_path):
    printout = (tmp_path / "llama.txt")
    config = _config(tmp_path, decode=False, spec=[], paths=[],
                     engines=[{"name": "llama.cpp b10221", "kind": "llama-perplexity", "binary": "lp.exe", "model": "m.gguf",
                               "args": ["-ngl", "99"], "settings": "-b 512"}])
    steps, _ = engine_compare.plan(config)
    engine = steps[-1]
    assert engine.id == "E-llama.cpp-b10221" and "--kl-divergence" in engine.argv and "-ngl" in engine.argv
    printout.write_text("====== Perplexity statistics ======\n"
                        "Mean PPL(Q)                   :   6.123400 ±   0.300000\n"
                        "Mean ln(PPL(Q)/PPL(base))     :   0.001230 ±   0.000450\n"
                        "====== KL divergence statistics ======\n"
                        "Mean    KLD:   0.001000 ±   0.000100\n"
                        "99.9%   KLD:   0.300000\n"
                        "====== Token probability statistics ======\n"
                        "Same top p: 99.000 ± 0.500 %\n", encoding="utf-8")
    _meta(tmp_path, engine.id, arm="engine", engine="llama.cpp b10221", printout=str(printout))
    _meta(tmp_path, "reference.kld", chunks=40)
    result = engine_compare.report(_sealed(config), resamples=50)
    assert "llama.cpp b10221 (-b 512)" in result["markdown"]
    assert result["arms"][engine.id]["stats"]["mean_kld"]["value"] == 0.001


def test_infernix_on_another_artifact_is_an_engine(tmp_path):
    # Qwen4-35B-A3B: the bit-exact artifact writes the reference and the twin, Dense8's arms run as engines against it.
    config = _config(tmp_path, decode=False, spec=[], paths=[], threads=8,
                     engines=[{"name": "Infernix Dense8 decode", "kind": "infernix", "protocol": "D",
                               "artifact": "dense8.infernix", "args": ["--kv-dtype", "int8", "--concurrency", "1"]}])
    steps, _ = engine_compare.plan(config)
    engine = steps[-1]
    assert engine.id == "E-Infernix-Dense8-decode"
    argv = engine.argv
    assert argv[:3] == ["certify.exe", "decode", "dense8.infernix"]
    assert argv[argv.index("--llama-base") + 1] == str(tmp_path / "reference.kld")
    assert argv[argv.index("--out") + 1] == str(tmp_path / "E-Infernix-Dense8-decode.arm")  # IC-D432
    assert argv[argv.index("--threads") + 1] == "8" and "--kv-dtype" in argv
    assert argv[argv.index("--logits-dtype") + 1] == "bf16"
    # The prompt protocol runs certify's prefill arm.
    prompt = dict(config, engines=[{"name": "Infernix Dense8 prompt", "kind": "infernix", "protocol": "P",
                                    "artifact": "dense8.infernix"}])
    assert engine_compare.plan(prompt)[0][-1].argv[1] == "prefill"


# Candidates RX-78: a work directory's measurements stand only for the inputs that produced them.
def _measured(tmp_path, **extra):
    """A sealed run of the reference, one twin and the default prompt arm on a real (small) artifact and text."""
    (tmp_path / "model.infernix").write_bytes(b"weights")
    (tmp_path / "wiki.test.raw").write_text("text", encoding="utf-8")
    config = _config(tmp_path, artifact=str(tmp_path / "model.infernix"), text=str(tmp_path / "wiki.test.raw"),
                     twin_seeds=[1], **({"decode": False} | extra))
    _meta(tmp_path, "reference.kld", chunks=40)
    rng = np.random.default_rng(9)
    _arm(tmp_path, "P-twin-s1", rng.exponential(2e-3, 800), rng.random(800) > 0.01)
    _arm(tmp_path, "P-default-int8", rng.exponential(1e-3, 800), np.ones(800, dtype=bool))
    return _sealed(config)


def test_a_same_name_artifact_replacement_is_refused(tmp_path):
    config = _measured(tmp_path)
    assert engine_compare.report(config, resamples=50)["arms"]
    (tmp_path / "model.infernix").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="artifact differ"):
        engine_compare.report(config, resamples=50)
    assert engine_compare.run(config) == 2  # refused before any step runs; the earlier run stays
    assert (tmp_path / "P-default-int8.json").exists()


def test_a_different_context_is_refused_and_a_different_budget_is_not(tmp_path):
    _measured(tmp_path)
    assert engine_compare.report(_config(tmp_path, artifact=str(tmp_path / "model.infernix"),
                                         text=str(tmp_path / "wiki.test.raw"), twin_seeds=[1], decode=False,
                                         budget=0.5), resamples=50)["budget"] == 0.5
    with pytest.raises(ValueError, match="context differ"):
        engine_compare.report(_config(tmp_path, artifact=str(tmp_path / "model.infernix"),
                                      text=str(tmp_path / "wiki.test.raw"), twin_seeds=[1], decode=False,
                                      context=4096), resamples=50)


def test_a_step_measured_with_other_arguments_is_refused(tmp_path):
    # Changed draft options: the steps that take them were measured with other arguments.
    config = _measured(tmp_path, arms="default", spec=["--spec", "mtp", "--draft-tokens", "auto"], decode=True,
                       concurrency=1)
    _arm(tmp_path, "D-default-int8-spec-c1", np.full(800, 1e-3), np.ones(800, dtype=bool))
    config = _sealed(config)
    changed = _config(tmp_path, artifact=config["artifact"], text=config["text"], twin_seeds=[1], arms="default",
                      decode=True, concurrency=1, spec=["--spec", "mtp", "--draft-tokens", "3"])
    with pytest.raises(ValueError, match="D-default-int8-spec-c1: measured with other argv"):
        engine_compare.report(changed, resamples=50)


def test_a_missing_payload_is_measured_again(tmp_path):
    config = _measured(tmp_path)
    (tmp_path / "P-default-int8.positions.csv").unlink()
    steps = engine_compare.plan(config)[0]
    assert not engine_compare._done(config, next(s for s in steps if s.id == "P-default-int8"))
    assert "P-default-int8" not in engine_compare.report(config, resamples=50)["arms"]


def _declare_continuations(monkeypatch, declared: dict[str, list[str]]) -> None:
    """Make the entries named in `declared` v3 artifacts whose directories declare those continuation files (the
    fixture files are not real containers); any other file is no artifact."""
    from types import SimpleNamespace

    from tools.artifact import reader
    from tools.artifact.schema import ArtifactError

    class Opened:
        def __init__(self, path):
            names = declared.get(Path(path).name)
            if names is None:
                raise ArtifactError("not a v3 entry")
            self.directory = SimpleNamespace(files=[SimpleNamespace(path=None)] + [SimpleNamespace(path=n) for n in names])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(reader, "Artifact", Opened)


def test_a_replaced_later_shard_or_imported_rows_change_the_identity(tmp_path, monkeypatch):
    # RX-142: an alternate artifact named by its first part, and an imported positions arm (an empty argv).
    _declare_continuations(monkeypatch, {"alt-00001-of-00002.infernix": ["alt-00002-of-00002.infernix"]})
    (tmp_path / "work").mkdir()
    config = _config(tmp_path, work=str(tmp_path / "work"))  # the models lie outside the work directory
    models = tmp_path / "models"
    models.mkdir()
    for i in (1, 2):
        (models / f"alt-0000{i}-of-00002.infernix").write_bytes(b"part")
    alt = engine_compare.Step("E-alt", "engine", "P", ["certify.exe", "prefill", str(models / "alt-00001-of-00002.infernix")],
                              1, engine={"kind": "certify"})
    imported = tmp_path / "imported"
    (tmp_path / "imported.positions.csv").write_text("chunk,kld\n0,0.1\n", encoding="utf-8")
    (tmp_path / "imported.json").write_text('{"rows": 1}', encoding="utf-8")
    rows = engine_compare.Step("E-rows", "engine", "D", [], 1, engine={"kind": "positions", "prefix": str(imported)})
    before = [engine_compare.step_identity(config, s) for s in (alt, rows)]
    (models / "alt-00002-of-00002.infernix").write_bytes(b"another part")
    (tmp_path / "imported.positions.csv").write_text("chunk,kld\n0,0.25\n", encoding="utf-8")
    after = [engine_compare.step_identity(config, s) for s in (alt, rows)]
    assert before[0] != after[0], "a replaced second shard left the step's identity unchanged"
    assert before[1] != after[1], "replaced imported rows left the step's identity unchanged"
    # The primary's parts are the manifest's: a step naming it keeps the identity sealed before RX-142, so an existing
    # work directory still resumes.
    for i in (1, 2):
        (models / f"main-0000{i}-of-00002.infernix").write_bytes(b"main part")
    primary = models / "main-00001-of-00002.infernix"
    config = _config(tmp_path, work=str(tmp_path / "work"), artifact=str(primary))
    arm = engine_compare.Step("P-arm", "default", "P", ["certify.exe", "prefill", str(primary)], 1)
    sealed_before = [{"path": str(primary.resolve()), "size": primary.stat().st_size,
                      "mtime_ns": primary.stat().st_mtime_ns}]
    assert engine_compare.step_identity(config, arm)["files"] == sealed_before


def test_a_twin_without_top_flips_leaves_the_other_ratios(tmp_path):
    # RX-143: the twin flips no top-1 prediction (positive KLD): its disagreement floor is 0. The report finishes, the
    # disagreement ratio is +inf for an arm that flips and the KLD ratios stay finite.
    (tmp_path / "model.infernix").write_bytes(b"weights")
    (tmp_path / "wiki.test.raw").write_text("text", encoding="utf-8")
    config = _config(tmp_path, artifact=str(tmp_path / "model.infernix"), text=str(tmp_path / "wiki.test.raw"),
                     twin_seeds=[1], decode=False)
    _meta(tmp_path, "reference.kld", chunks=40)
    rng = np.random.default_rng(9)
    _arm(tmp_path, "P-twin-s1", rng.exponential(2e-3, 800), np.ones(800, dtype=bool))
    _arm(tmp_path, "P-default-int8", rng.exponential(1e-3, 800), rng.random(800) > 0.01)
    ratios = engine_compare.report(_sealed(config), resamples=50)["default_ratios"]["P-default-int8"]
    assert np.isinf(ratios["disagreement"][0]) and np.isfinite(ratios["mean_kld"][0])
    assert engine_compare._over_floor(0.0, 0.0) != engine_compare._over_floor(0.0, 0.0)  # 0 over 0: NaN


def test_a_payload_short_of_its_declared_rows_is_measured_again(tmp_path):
    # RX-131: a positions CSV cut short beside metadata that declares every row is not a finished step.
    config = _measured(tmp_path)
    meta = json.loads((tmp_path / "P-default-int8.json").read_text(encoding="utf-8"))
    (tmp_path / "P-default-int8.json").write_text(json.dumps(meta | {"rows": 800}), encoding="utf-8")
    step = next(s for s in engine_compare.plan(config)[0] if s.id == "P-default-int8")
    assert engine_compare._payload(config, step)
    path = tmp_path / "P-default-int8.positions.csv"
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8")
    assert not engine_compare._payload(config, step)


def test_a_run_from_before_run_identities_is_refused(tmp_path):
    config = _measured(tmp_path)
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(ValueError, match="without a manifest.json"):
        engine_compare.report(config, resamples=50)
    # ... unless asked to report it unverified, which the report says.
    unverified = engine_compare.report(config, resamples=50, unverified=True)
    assert unverified["arms"] and any(n.startswith("unverified:") for n in unverified["notes"])
    assert engine_compare.run(config) == 2  # and it never resumes


def test_a_replaced_reference_makes_the_measurements_against_it_stale(tmp_path):
    # RX-704: the reference base or its metadata regenerated with other content after the arms were measured.
    (tmp_path / "reference.kld").write_bytes(b"base")
    config = _measured(tmp_path)
    assert engine_compare.report(config, resamples=50)["arms"]
    (tmp_path / "reference.kld").write_bytes(b"another base")
    with pytest.raises(ValueError, match="measured with other reference"):
        engine_compare.report(config, resamples=50)
    assert engine_compare.run(config) == 2  # refused before any step runs
    (tmp_path / "reference.kld").unlink()  # the base gone, its metadata regenerated: still another reference
    _meta(tmp_path, "reference.kld", chunks=41)
    with pytest.raises(ValueError, match="measured with other reference"):
        engine_compare.report(config, resamples=50)


def test_an_archived_run_reports_but_does_not_resume(tmp_path):
    # Measured with its reference base, then the base removed to save space: the arms still report.
    (tmp_path / "reference.kld").write_bytes(b"base")
    config = _measured(tmp_path)
    (tmp_path / "reference.kld").unlink()
    assert engine_compare.report(config, resamples=50)["arms"]
    assert engine_compare.resume_problems(config, engine_compare.plan(config)[0], resuming=True) == [
        f"the reference base {tmp_path / 'reference.kld'} was removed: the run is archived (it reports) and does not "
        f"resume"]


# Defect-fix round 2026-12-16 -------------------------------------------------------------------------------------

def _engine_meta_step(config, **engine):
    return engine_compare.Step("E-x", "engine", "P", [], 1, engine={"name": "x", **engine}, meta={"prefix": "x"})


def test_an_engine_step_with_only_metadata_is_not_finished_and_a_zero_exit_without_output_fails(tmp_path, monkeypatch):
    # DR-276, DR-954
    config = _config(tmp_path, decode=False, spec=[], paths=[],
                     engines=[{"name": "e", "kind": "rows-command", "argv": ["x"], "protocol": "P"}])
    step = engine_compare.plan(config)[0][-1]
    _meta(tmp_path, step.id, arm="engine", positions=str(tmp_path / "missing"))
    assert not engine_compare._payload(config, step)
    _meta(tmp_path, step.id, arm="engine", printout=str(tmp_path / "absent.txt"))
    assert not engine_compare._payload(config, step)
    (tmp_path / "absent.txt").write_text("x", encoding="utf-8")
    assert engine_compare._payload(config, step)

    calls = []

    def fake_run(argv, **kwargs):
        if argv[1:] == ["--version"]:
            return type("Result", (), {"returncode": 0, "stdout": "v1\n"})()
        calls.append(argv)
        assert len(calls) < 5, "the same step was run again and again"
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(engine_compare.subprocess, "run", fake_run)
    work = tmp_path / "w"
    work.mkdir()
    assert engine_compare.run(_config(tmp_path, work=str(work), decode=False, spec=[])) == 1   # reference "ran", wrote nothing
    assert len(calls) == 1 and not (work / "identity" / "reference.json").exists()


def test_two_engine_names_that_resolve_to_one_id_are_refused_before_any_run(tmp_path):
    # DR-277
    engines = [{"name": "Engine A", "kind": "positions", "prefix": "a"}, {"name": "Engine/A", "kind": "positions",
                                                                         "prefix": "b"}]
    with pytest.raises(ValueError, match="E-Engine-A"):
        engine_compare.plan(_config(tmp_path, engines=engines))


def test_a_companion_model_inside_the_work_directory_is_part_of_a_steps_identity(tmp_path, monkeypatch):
    # DR-278, DR-666
    _declare_continuations(monkeypatch, {"m.infernix": ["m.infernix.part-0001"]})
    draft = tmp_path / "draft.infernix"
    draft.write_bytes(b"one")
    step = engine_compare.Step("P-x", "default", "P", ["certify.exe", "prefill", "--draft-model", str(draft)], 1)
    config = _config(tmp_path)
    before = engine_compare.step_identity(config, step)
    draft.write_bytes(b"another draft")
    assert engine_compare.step_identity(config, step) != before
    # the run's own outputs stay excluded
    out = tmp_path / "reference.kld"
    out.write_bytes(b"x")
    generated = engine_compare.Step("P-y", "default", "P", ["certify.exe", "--llama-base", str(out)], 1)
    first = engine_compare.step_identity(config, generated)["files"]
    out.write_bytes(b"yy")
    assert engine_compare.step_identity(config, generated)["files"] == first  # (the reference fingerprint is RX-704's)
    # a writer's continuation volume
    artifact = tmp_path / "models" / "m.infernix"
    artifact.parent.mkdir()
    artifact.write_bytes(b"entry")
    (artifact.parent / "m.infernix.part-0001").write_bytes(b"volume")
    cfg = _config(tmp_path, work=str(tmp_path / "work"), artifact=str(artifact))
    one = engine_compare.manifest(cfg)["artifact"]
    (artifact.parent / "m.infernix.part-0001").write_bytes(b"a longer volume")
    assert engine_compare.manifest(cfg)["artifact"] != one and len(one) == 2


def test_a_failed_version_command_is_no_build_id(tmp_path, monkeypatch):
    # DR-279
    exe = tmp_path / "certify.exe"
    exe.write_bytes(b"x")

    def failing(*args, **kwargs):
        return type("R", (), {"returncode": 2, "stdout": "usage: certify ..."})()

    monkeypatch.setattr(engine_compare.subprocess, "run", failing)
    identity = engine_compare._certify_identity(str(exe))
    assert identity["path"] == str(exe.resolve()) and "build" not in identity


def test_a_producer_is_reaped_when_its_scorer_cannot_start(tmp_path, monkeypatch):
    # DR-280, DR-745
    events = []

    class Pipe:
        def close(self):
            events.append("pipe closed")

    class Producer:
        stdout = Pipe()
        returncode = None

        def poll(self):
            return self.returncode

        def kill(self):
            events.append("producer killed")
            self.returncode = -9

        def wait(self, timeout=None):
            events.append("producer reaped")
            return self.returncode

    calls = []

    def popen(argv, **kwargs):
        calls.append(argv)
        if len(calls) == 2:
            raise FileNotFoundError("no scorer")
        return Producer()

    monkeypatch.setattr(engine_compare.subprocess, "Popen", popen)
    config = _config(tmp_path, decode=False, spec=[], paths=[],
                     engines=[{"name": "e", "kind": "rows-command", "argv": ["x"], "protocol": "P"}])
    step = engine_compare.plan(config)[0][-1]
    with open(tmp_path / "log", "wb") as log, pytest.raises(FileNotFoundError):
        engine_compare._run_engine(config, step, log)
    assert "producer killed" in events and "producer reaped" in events


def test_a_stale_rows_file_is_not_the_new_attempts_evidence(tmp_path, monkeypatch):
    # DR-731: a fresh successful summary but no new rows must not publish the previous attempt's CSV
    config = _config(tmp_path, decode=False, spec=[], paths=[],
                     engines=[{"name": "ll", "kind": "llama-perplexity", "binary": "lp.exe", "model": "m.gguf",
                               "positions": True}])
    step = engine_compare.plan(config)[0][-1]
    stale = tmp_path / f"{step.id}.positions.csv"
    stale.write_text("old rows\n", encoding="utf-8")

    def fake_run(argv, stdout, **kwargs):
        stdout.write(b"====== Perplexity statistics ======\nMean KLD: 1 +- 1\n")
        stdout.flush()
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(engine_compare.subprocess, "run", fake_run)
    with open(tmp_path / "log", "w+b") as log:
        assert engine_compare._run_engine(config, step, log) == 3
    assert not stale.exists() and not (tmp_path / f"{step.id}.json").exists()


def test_json_in_an_engine_argument_is_not_a_placeholder(tmp_path):
    # DR-732
    kwargs = '{"gpu_memory_utilization": 0.8}'
    config = _config(tmp_path, engines=[{"name": "v", "kind": "rows-command", "protocol": "P",
                                         "argv": ["py", "--base", "{base}", "--engine-kwargs", kwargs, "--n", "{chunks}"]}])
    argv = engine_compare.plan(config)[0][-1].argv
    assert argv[argv.index("--engine-kwargs") + 1] == kwargs
    assert argv[argv.index("--base") + 1] == str(tmp_path / "reference.kld") and argv[-1] == "0"


def test_the_report_survives_arms_on_incompatible_subsets_and_writes_strict_json(tmp_path):
    # DR-739, DR-740
    (tmp_path / "model.infernix").write_bytes(b"weights")
    (tmp_path / "wiki.test.raw").write_text("text", encoding="utf-8")
    config = _config(tmp_path, artifact=str(tmp_path / "model.infernix"), text=str(tmp_path / "wiki.test.raw"),
                     twin_seeds=[1], decode=False, spec=[], paths=[],
                     engines=[{"name": "s4", "kind": "rows-command", "argv": ["b"], "protocol": "P"},
                              {"name": "s3", "kind": "rows-command", "argv": ["b"], "protocol": "P"}])
    rng = np.random.default_rng(3)
    n = 800
    _meta(tmp_path, "reference.kld", chunks=40)
    floor = rng.exponential(2e-3, n)
    _arm(tmp_path, "P-twin-s1", floor, np.ones(n, dtype=bool))           # no top-1 flip: a floor of zero disagreement
    _arm(tmp_path, "P-default-int8", floor, rng.random(n) > 0.01)
    chunk = np.repeat(np.arange(40), n // 40)
    for name, stride in (("E-s4", 4), ("E-s3", 3)):
        keep = np.arange(n) % stride == 0
        llama_kld.write_positions(tmp_path / (name + ".rows"), chunk[keep], np.arange(n)[keep], floor[keep],
                                  np.zeros(keep.sum()), np.ones(keep.sum(), dtype=bool), np.full(keep.sum(), 2.0),
                                  np.full(keep.sum(), 2.0))
        _meta(tmp_path, name + ".rows", arm="llama_rows")
        _meta(tmp_path, name, arm="engine", engine=name, positions=str(tmp_path / (name + ".rows")))
    config = _sealed(config)
    result = engine_compare.report(config, resamples=50)
    assert "E-s4" in result["subsets"] and result["arms"]["E-s3"]
    assert any("not compared on them" in note for note in result["notes"])
    assert engine_compare.main(["report", str(tmp_path / "config.json"), "--resamples", "50"]) == 0

    def refuse(constant):
        raise ValueError(constant)

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"), parse_constant=refuse)
    status = report["default_ratio_status"]["P-default-int8"]["disagreement"]
    assert status == "above_zero_floor" and report["default_ratios"]["P-default-int8"]["disagreement"][0] is None


def test_a_sparse_engine_gets_no_ratio_to_the_full_corpus_floor(tmp_path):
    # RX-1374: a strided engine row divided by the twin's full-corpus floor compared different positions; it is left
    # without a ratio (its own section compares it), while full-coverage rows keep theirs.
    (tmp_path / "model.infernix").write_bytes(b"weights")
    (tmp_path / "wiki.test.raw").write_text("text", encoding="utf-8")
    config = _config(tmp_path, artifact=str(tmp_path / "model.infernix"), text=str(tmp_path / "wiki.test.raw"),
                     twin_seeds=[1], decode=False, spec=[], paths=[],
                     engines=[{"name": "s4", "kind": "rows-command", "argv": ["b"], "protocol": "P"}])
    rng = np.random.default_rng(5)
    n = 800
    _meta(tmp_path, "reference.kld", chunks=40)
    floor = rng.exponential(2e-3, n)
    _arm(tmp_path, "P-twin-s1", floor, rng.random(n) > 0.01)
    _arm(tmp_path, "P-default-int8", floor, rng.random(n) > 0.01)
    chunk = np.repeat(np.arange(40), n // 40)
    keep = np.arange(n) % 4 == 0
    llama_kld.write_positions(tmp_path / "E-s4.rows", chunk[keep], np.arange(n)[keep], floor[keep] * 3,
                              np.zeros(keep.sum()), np.ones(keep.sum(), dtype=bool), np.full(keep.sum(), 2.0),
                              np.full(keep.sum(), 2.0))
    _meta(tmp_path, "E-s4.rows", arm="llama_rows")
    _meta(tmp_path, "E-s4", arm="engine", engine="E-s4", positions=str(tmp_path / "E-s4.rows"))
    result = engine_compare.report(_sealed(config), resamples=50)
    assert result["default_ratio_status"]["E-s4"]["mean_kld"] == "other positions"
    assert "E-s4" not in result.get("default_ratios", {}) and "P-default-int8" in result["default_ratios"]


def test_the_check_mode_of_report_exits_nonzero_on_a_failed_invariance_check(tmp_path):
    # DR-741
    (tmp_path / "model.infernix").write_bytes(b"weights")
    (tmp_path / "wiki.test.raw").write_text("text", encoding="utf-8")
    config = _config(tmp_path, artifact=str(tmp_path / "model.infernix"), text=str(tmp_path / "wiki.test.raw"),
                     twin_seeds=[1], arms="split", spec=[], paths=[])
    rng = np.random.default_rng(4)
    kld = rng.exponential(1e-3, 800)
    same = np.ones(800, dtype=bool)
    _meta(tmp_path, "reference.kld", chunks=40)
    _arm(tmp_path, "P-twin-s1", kld, same)
    _arm(tmp_path, "D-reproducible-int8-c8", kld, same, digests=["a"] * 40)
    _arm(tmp_path, "D-reproducible-int8-c1-check", kld, same, digests=["b"] * 40)
    _sealed(config)
    assert engine_compare.main(["report", str(tmp_path / "config.json")]) == 0
    assert engine_compare.main(["report", str(tmp_path / "config.json"), "--check"]) == 1


def test_an_artifacts_files_are_the_ones_its_directory_declares(tmp_path, monkeypatch) -> None:
    # RX-1089: continuation names are not guessed from a pattern
    from types import SimpleNamespace

    from tools.artifact import reader

    class Opened:
        directory = SimpleNamespace(files=[SimpleNamespace(path=None), SimpleNamespace(path="model-tail.bin"),
                                           SimpleNamespace(path="other.vol")])

        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(reader, "Artifact", Opened)
    entry = tmp_path / "m.infernix"
    assert engine_compare._artifact_files(str(entry)) == [entry, tmp_path / "model-tail.bin", tmp_path / "other.vol"]
    monkeypatch.undo()
    text = tmp_path / "corpus.txt"
    text.write_text("not an artifact", encoding="utf-8")
    assert engine_compare._artifact_files(str(text)) == [text]       # a file that is no v3 entry is itself


def test_a_selection_naming_no_step_is_refused_not_reported_as_success(tmp_path, capsys) -> None:
    # RX-920
    config = _config(tmp_path)
    known = engine_compare.plan(config)[0][0].id
    assert engine_compare.run(config, only={"no-such-step"}) == 2
    assert engine_compare.run(config, dry_run=True, only={known, "typo"}) == 2
    assert "typo" in capsys.readouterr().err


@pytest.mark.parametrize("graphs", [True, False])
@pytest.mark.parametrize("matching", [True, False])
@pytest.mark.parametrize("chunks", [40, 41])
def test_a_shorter_check_run_has_no_table_of_its_own(tmp_path, chunks, matching, graphs):
    # IC-D431: beyond 40 chunks the concurrency and graph checks hold a subset of the positions, and their roles have no
    # row name. A strided engine beside them keeps its own section.
    config = _config(tmp_path, arms="split", spec=[], paths=[], decode_cuda_graph=graphs,
                     engines=[{"name": "s4", "kind": "rows-command", "argv": ["b"], "protocol": "P"}])
    rng = np.random.default_rng(11)
    kld = rng.exponential(1e-3, chunks * 100)
    _meta(tmp_path, "reference.kld", chunks=chunks)
    steps = engine_compare.plan(config)[0]
    for step in steps:
        if step.role in ("reference", "engine"):
            continue
        short = step.role in ("invariance", "graphs")
        n = 4000 if short else kld.size
        digests = "values"
        if not matching and (step.role == "invariance" or step.id.endswith("-graphs")):
            digests = ["other"] * 40
        _arm(tmp_path, step.id, kld[:n], np.ones(n, dtype=bool), chunks=40 if short else chunks, digests=digests)
    keep = np.arange(kld.size) % 4 == 0
    chunk = np.repeat(np.arange(chunks), 100)
    llama_kld.write_positions(tmp_path / "E-s4.rows", chunk[keep], np.arange(kld.size)[keep], kld[keep],
                              np.zeros(keep.sum()), np.ones(keep.sum(), dtype=bool), np.full(keep.sum(), 2.0),
                              np.full(keep.sum(), 2.0))
    _meta(tmp_path, "E-s4.rows", arm="llama_rows")
    _meta(tmp_path, "E-s4", arm="engine", engine="s4", positions=str(tmp_path / "E-s4.rows"))
    _sealed(config)
    result = engine_compare.report(config, resamples=50)
    assert list(result["subsets"]) == ["E-s4"] and "## On the positions of s4" in result["markdown"]
    assert [c["passed"] for c in result["checks"]] == [matching] * (1 if graphs else 2)
    check = engine_compare.main(["report", str(tmp_path / "config.json"), "--resamples", "50", "--check"])
    assert check == (0 if matching else 1)


def _scorer(rows=2, logits="fp32", reference="1;1"):
    """A stand-in for infernix-certify's prefill/decode: its rows and metadata at --out."""
    def run(argv, **kwargs):
        if argv[1:] == ["--version"]:
            return type("R", (), {"returncode": 0, "stdout": "v1\n"})()
        out = argv[argv.index("--out") + 1]
        llama_kld.write_positions(out, np.zeros(rows), np.arange(rows), np.full(rows, 1e-3), np.zeros(rows),
                                  np.ones(rows), np.full(rows, 2.0), np.full(rows, 2.0))
        meta = {"arm": "llama_decode", "rows": rows, "logits_dtype": logits, "round_logits": "none",
                "kld_definition": "full", "llama_base_identity": reference}
        Path(out + ".json").write_text(json.dumps(meta), encoding="utf-8")
        return type("R", (), {"returncode": 0})()
    return run


@pytest.mark.parametrize("logits", ["bf16", "fp32"])
def test_an_infernix_engine_keeps_its_scorers_record(tmp_path, monkeypatch, logits):
    # IC-D432: the wrapper's E-q.json replaced the scorer's, so a cut CSV passed and a BF16 run was labelled FP32.
    config = _config(tmp_path, decode=False, spec=[], paths=[], logits="fp32",
                     engines=[{"name": "q", "kind": "infernix", "protocol": "D", "artifact": "q.infernix",
                               "args": ["--logits-dtype", logits]}])
    step = engine_compare.plan(config)[0][-1]
    monkeypatch.setattr(engine_compare.subprocess, "run", _scorer(logits=logits))
    with open(tmp_path / "log", "wb") as log:
        assert engine_compare._run_engine(config, step, log) == 0
    wrapper = json.loads((tmp_path / "E-q.json").read_text(encoding="utf-8"))
    assert wrapper["logits"] == logits
    assert json.loads((tmp_path / "E-q.arm.json").read_text(encoding="utf-8"))["kld_definition"] == "full"
    assert engine_compare._payload(config, step)
    assert engine_compare._arm_stats(config, step.id, 10)[0].kld.size == 2
    path = tmp_path / "E-q.arm.positions.csv"
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8")
    assert not engine_compare._payload(config, step)
    with pytest.raises(ValueError, match="declares 2"):
        engine_compare._arm_stats(config, step.id, 10)
    # An earlier attempt's record is not this one's.
    monkeypatch.setattr(engine_compare.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})())
    with open(tmp_path / "log", "wb") as log:
        assert engine_compare._run_engine(config, step, log) != 0
    assert not (tmp_path / "E-q.arm.json").exists() and not (tmp_path / "E-q.json").exists()


def test_an_engine_with_an_observed_kl_is_refused(tmp_path):
    # IC-D433: in the plan where its arguments ask for it, in the report where its rows say so.
    engine = {"name": "q", "kind": "infernix", "artifact": "q.infernix", "args": ["--observed-only"]}
    with pytest.raises(ValueError, match="engine q: a KL over the observed tokens"):
        engine_compare.plan(_config(tmp_path, engines=[engine]))
    config = _config(tmp_path, engines=[{"name": "q", "kind": "positions", "prefix": str(tmp_path / "q")}])
    rows = 2
    llama_kld.write_positions(str(tmp_path / "q"), np.zeros(rows), np.arange(rows), np.full(rows, 1e-3), np.zeros(rows),
                              np.ones(rows), np.full(rows, 2.0), np.full(rows, 2.0))
    _meta(tmp_path, "q", rows=rows, kld_definition="observed_bucket")
    _meta(tmp_path, "E-q", arm="engine", positions=str(tmp_path / "q"))
    with pytest.raises(ValueError, match="E-q: a KL over the observed tokens"):
        engine_compare._arm_stats(config, "E-q", 50)


def test_an_engine_scored_against_another_reference_is_not_set_beside_the_floor(tmp_path, monkeypatch):
    # IC-D432: the scorer's record names the reference file it read.
    config = _config(tmp_path, decode=False, spec=[], paths=[], twin_seeds=[1],
                     engines=[{"name": "q", "kind": "infernix", "artifact": "q.infernix"}])
    _meta(tmp_path, "reference.kld", chunks=1)
    for arm_id in ("P-twin-s1", "P-default-int8"):
        _arm(tmp_path, arm_id, np.full(2, 1e-3), np.ones(2, dtype=bool), chunks=1, llama_base_identity="1;1")
    step = engine_compare.plan(config)[0][-1]
    monkeypatch.setattr(engine_compare.subprocess, "run", _scorer(reference="2;2"))
    with open(tmp_path / "log", "wb") as log:
        assert engine_compare._run_engine(config, step, log) == 0
    with pytest.raises(ValueError, match="another reference"):
        engine_compare.report(_sealed(config), resamples=10)


@pytest.mark.parametrize("engines", [
    [("Demo", "positions"), ("demo", "positions")],          # one file on Windows
    [("Engine A", "positions"), ("engine/a", "positions")],  # one after formatting, but for the case
    [("a", "rows-command"), ("a.rows", "positions")],        # a's scorer writes the other's record
    [("q", "infernix"), ("Q.ARM", "positions")],
])
def test_two_engines_that_would_write_one_file_are_refused(tmp_path, engines):
    # IC-D435
    entries = [{"name": name, "kind": kind, "argv": ["x"], "prefix": "p", "artifact": "q.infernix"}
               for name, kind in engines]
    with pytest.raises(ValueError, match="(?i)" + "E-" + engines[0][0].replace(" ", "-")) as refused:
        engine_compare.plan(_config(tmp_path, engines=entries))
    assert all(name in str(refused.value) for name, _ in engines)


def test_engine_names_that_share_a_beginning_are_distinct(tmp_path):
    entries = [{"name": name, "kind": "rows-command", "argv": ["x"]} for name in ("Demo", "Demo2", "Demo.b")]
    assert _ids(engine_compare.plan(_config(tmp_path, engines=entries))[0])[-3:] == ["E-Demo", "E-Demo2", "E-Demo.b"]


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -0.01])
def test_noise_floor_requires_finite_nonnegative_twins(bad):
    with pytest.raises(ValueError, match="noise twin"):
        engine_compare._floor([{"mean_kld": {"value": bad}, "p999_kld": {"value": 1.0}, "same_top": {"value": 1.0}}])
