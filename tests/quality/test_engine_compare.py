"""The engine comparison's plan and report (tools/quality/engine_compare.py): which arms a weight set takes, how
the fast-path arms follow the default arms' selection, and the decision rule's labels on synthetic arms."""

from __future__ import annotations

import json

import numpy as np

from tools.quality import engine_compare, llama_kld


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
    result = engine_compare.report(config, resamples=200)
    ratios = result["default_ratios"]["P-default-int8"]
    assert abs(ratios["mean_kld"][0] - 3.0) < 1e-6 and ratios["mean_kld"][1] < 3.0 < ratios["mean_kld"][2]
    assert 1.5 < ratios["disagreement"][0] < 2.5 and ratios["disagreement"][1] <= ratios["disagreement"][2]
    assert "## Every row against honest rounding" in result["markdown"]
    # Perplexity as a change from the reference's on the same positions, not as two absolute columns.
    assert "| Mean KLD | KLD 99.9% | Top-1 agreement | PPL vs reference |" in result["markdown"]
    assert "The reference's perplexity on the scored positions is" in result["markdown"]
    assert "## Checks" not in result["markdown"]  # no checks ran, no empty heading


def _arm(tmp_path, arm_id, kld, same_top, chunks=40, nll_shift=0.0, **meta):
    n = len(kld)
    chunk = np.repeat(np.arange(chunks), n // chunks)
    llama_kld.write_positions(tmp_path / arm_id, chunk, np.arange(n), kld, np.zeros(n), same_top, 2.0 + nll_shift + kld,
                              np.full(n, 2.0), 0.95 * kld)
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
    _arm(tmp_path, "P-path-prompt-pv8", base, same)                       # bit-identical: no effect
    _arm(tmp_path, "P-path-fp16-gdn-state", base * 1.01, same)            # +1 % of 1e-3: within 0.25 x 2e-3
    flipped = same.copy()
    flipped[: n // 20] = False
    _arm(tmp_path, "P-path-router-mma", base * 3.0, flipped)              # far beyond
    result = engine_compare.report(config, resamples=400)
    labels = {p["path"]: p["verdict"]["label"] for p in result["paths"]}
    assert labels == {"prompt-pv8": "no effect", "fp16-gdn-state": "rounding-level", "router-mma": "changes outputs"}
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
    result = engine_compare.report(config, resamples=50)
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
    result = engine_compare.report(config, resamples=50)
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
    assert argv[argv.index("--out") + 1] == str(tmp_path / "E-Infernix-Dense8-decode")
    assert argv[argv.index("--threads") + 1] == "8" and "--kv-dtype" in argv
    assert argv[argv.index("--logits-dtype") + 1] == "bf16"
    # The prompt protocol runs certify's prefill arm.
    prompt = dict(config, engines=[{"name": "Infernix Dense8 prompt", "kind": "infernix", "protocol": "P",
                                    "artifact": "dense8.infernix"}])
    assert engine_compare.plan(prompt)[0][-1].argv[1] == "prefill"
