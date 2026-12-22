"""tools/ablate rules found by review (candidates DR-443..DR-459, DR-552..DR-559): engine ownership and responses,
the free-space and busy-card probes, PATH lookup of the serve binary, capture reuse and the evaluation's pairing,
cache key and run directories. No GPU, no model; needs only numpy (the ablatelib modules import without optuna)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ablate"))

from ablatelib import capture, engine as engine_module, evaluate, platform_util as PU  # noqa: E402
from ablatelib import production, run as run_module  # noqa: E402


def _engine(answer_offset=0):
    e = engine_module.Engine.__new__(engine_module.Engine)
    e.answer_opener, e.answer_offset = "", answer_offset
    return e


def test_nano_fit_uses_native_answer_opener_and_checkpoint_positions(monkeypatch, tmp_path):
    import io
    import urllib.request

    artifact = tmp_path / "nano.infernix"
    monkeypatch.setattr(run_module, "text_config", lambda path: {
        "model_type": "mistral_large5", "params": {"hybrid_layer_pattern": "M-M*EME"}})
    assert run_module.missing_ffns(artifact, 4) == {1}
    with pytest.raises(ValueError, match="layer count"):
        run_module.missing_ffns(artifact, 6)
    assert engine_module.supports_gate(artifact) and engine_module.gate_reads_user_end(artifact)
    run = SimpleNamespace(context=256, production=SimpleNamespace(artifact=artifact))
    engine = engine_module.Engine(run, "score", log_path=tmp_path / "log")
    assert engine.reasons_when_off and not engine.answer_opener and not engine.answer_offset
    sent = []

    def post(req, **kwargs):
        sent.append(json.loads(req.data))
        reply = _score_reply([_position((27, -0.25))])
        reply["choices"] = [{"message": {"content": "yes"}}]
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "urlopen", post)
    assert engine.score("question", "answer", top_k=1, enable_thinking=False) == [{27: -.25}]
    assert sent[-1]["continuation"] == "answer" and sent[-1]["open_answer"]
    assert sent[-1]["enable_thinking"] is False
    engine.chat("question", max_tokens=16, enable_thinking=False, thinking_budget=5)
    assert sent[-1]["reasoning_effort"] == "low" and "enable_thinking" not in sent[-1]
    assert sent[-1]["thinking_budget"] == 5
    engine.chat("question", max_tokens=16, enable_thinking=True)
    assert sent[-1]["enable_thinking"] is True and "reasoning_effort" not in sent[-1]


def test_nano_probes_run_production_s_lm_head(monkeypatch, tmp_path):
    # RX-1451: four probe lanes leave the screened LM head out, which a one-lane INT8 server runs by itself.
    from ablatelib.production import Production

    def artifact(name, bindings):
        directory = json.dumps({"components": {"text": {"config": {"model_type": "mistral_large5"}}}, "bindings": bindings}).encode()
        path = tmp_path / name
        path.write_bytes(run_module.ENTRY_HEADER.pack(run_module.ENTRY_MAGIC, len(directory), bytes(16)) + directory)
        return path

    stored, bare = artifact("stored.infernix", {"screen/output_head": {}}), artifact("bare.infernix", {"text/output_head": {}})

    def head(path, *options):
        production = SimpleNamespace(artifact=path, options=list(options))
        production.value = Production.value.__get__(production)
        production.has = Production.has.__get__(production)
        production.by_kind = lambda kind: [o for o in options if o[0] == "--no-fast-path"] if kind == "carry" else []
        run = SimpleNamespace(dir=tmp_path, context=256, production=production, serve_binary=tmp_path / "serve", created="2026-12-22T00:00:00Z")
        generate = engine_module.Engine(run, "generate", log_path=tmp_path / "log").argv(port=1)
        assert generate[generate.index("--max-concurrency") + 1] == "4"
        assert "--fast-path" not in engine_module.Engine(run, "score", log_path=tmp_path / "log").argv(port=1)
        assert "--no-fast-path" not in generate  # four lanes refuse it: their route does not select the screen
        return "--fast-path" in generate and generate[generate.index("--fast-path") + 1] == "screened-lm-head"

    int8 = ("--kv-dtype", "int8")
    assert head(stored, int8) and head(stored, int8, ("--max-concurrency", "1"))
    assert not head(bare, int8) and not head(stored) and not head(stored, ("--kv-dtype", "bf16"))
    for option in (("--max-concurrency", "4"), ("--reproducible", None), ("--no-head-screens", None), ("--a16-activations", None),
                   ("--no-fast-path", "screened-lm-head")):
        assert not head(stored, int8, option), option


def _score_reply(positions):
    return {"object": "score", "chat_template_applied": True, "enable_thinking": False, "positions": positions}


def _position(*entries):
    return {"top_logprobs": [{"token_id": t, "logprob": lp} for t, lp in entries]}


def test_score_checks_every_position_and_the_log_probability_domain(monkeypatch):
    # DR-458
    e = _engine()

    def run(positions):
        monkeypatch.setattr(e, "post", lambda route, body, timeout=600.0: _score_reply(positions))
        return e.score("p", "c", top_k=2, enable_thinking=False)

    assert run([_position((1, -0.1), (2, -2.0)), _position((3, -0.5), (4, -1.0))])[1] == {3: -0.5, 4: -1.0}
    for bad in ([_position((1, -0.1), (2, -2.0)), _position((3, -0.5))],               # a narrow second position
                [_position((1, -0.1), (1, -2.0))],                                      # a repeated id
                [_position((1, -0.1), (2, float("nan")))],
                [_position((1, -0.1), (2, 0.7))],                                       # a probability above 1
                [_position((1, -0.1), (2, True))]):
        with pytest.raises(engine_module.EngineError):
            run(bad)


def test_hidden_states_refuse_nulls_and_nonfinite_values(monkeypatch):
    # DR-459
    e = _engine()

    def run(rows):
        monkeypatch.setattr(e, "post", lambda route, body, timeout=600.0: {
            "object": "score", "chat_template_applied": True, "enable_thinking": False, "hidden_states": rows,
            "usage": {"prompt_tokens": 3}})
        return e.hidden_states("p")

    states, tokens = run([[1.0, 2.0], [3, 4]])
    assert states.shape == (2, 2) and tokens == 3
    for bad in ([[1.0, None]], [[1.0, 1e300]]):  # a null, and a value that is infinite as FP32
        with pytest.raises(engine_module.EngineError):
            run(bad)


def test_a_child_that_did_not_stop_stays_owned_and_blocks_a_replacement(monkeypatch):
    # DR-445
    e = _engine()
    e.run = SimpleNamespace(dir=Path("."))
    proc = SimpleNamespace(pid=4242)
    e.proc = proc
    monkeypatch.setattr(PU, "stop", lambda p: False)
    e.stop()
    assert e.proc is proc
    with pytest.raises(engine_module.EngineError, match="did not stop"):
        e.start()
    assert e.proc is proc


def test_free_space_of_an_unavailable_root_is_an_error_not_a_loop(monkeypatch):
    # DR-455
    monkeypatch.setattr(Path, "exists", lambda self: False)
    with pytest.raises(RuntimeError, match="no part of this path exists"):
        PU.free_disk_bytes(Path("Q:/gone/dir"))


def test_a_holder_with_unreported_memory_is_not_hidden_by_a_process_that_reports(monkeypatch):
    # DR-456: 14000 MiB used; one process reports 16 MiB, another reports nothing (WDDM).
    monkeypatch.setattr(PU.shutil, "which", lambda name: "nvidia-smi")

    def fake_run(argv, **kwargs):
        text = "GPU-1, 14000\n" if "--query-gpu=uuid,memory.used" in argv else \
            "GPU-1, 11, python.exe, 16\nGPU-1, 12, holder.exe, [N/A]\n"
        return SimpleNamespace(stdout=text)

    assert "14000 MiB" in PU.card_busy(run=fake_run)

    def only_reporting(argv, **kwargs):
        text = "GPU-1, 14000\n" if "--query-gpu=uuid,memory.used" in argv else "GPU-1, 11, python.exe, 16\n"
        return SimpleNamespace(stdout=text)

    assert PU.card_busy(run=only_reporting) is None  # every listed process reports: nothing unknown holds the card


def test_a_bare_serve_command_is_found_on_path(monkeypatch, tmp_path):
    # DR-457
    exe = tmp_path / "bin" / "infernix-serve.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    monkeypatch.setattr(production.shutil, "which", lambda name: str(exe))
    launch = tmp_path / "launch"
    assert production.named_serve_binary(["infernix-serve", "m.infernix"], launch) == exe.resolve()
    assert production.named_serve_binary(["./infernix-serve", "m"], launch) == (launch / "infernix-serve").resolve()
    monkeypatch.setattr(production.shutil, "which", lambda name: None)
    assert production.named_serve_binary(["infernix-serve", "m"], launch) is None


def test_capture_records_a_repeated_prompt_once_and_stamps_replaced_files_by_content(monkeypatch, tmp_path):
    # DR-444, DR-443
    recorded = []

    class FakeEngine:
        def __init__(self, run, purpose, log_path=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def hidden_states(self, prompt):
            import numpy as np
            recorded.append(prompt)
            return np.full((2, 3), len(recorded), np.float32), 7

    monkeypatch.setattr(capture, "Engine", FakeEngine)
    monkeypatch.setattr(capture, "identity", lambda run: {"id": 1})
    run = SimpleNamespace(sub=lambda *parts: (tmp_path.joinpath(*parts).mkdir(parents=True, exist_ok=True)
                                              or tmp_path.joinpath(*parts)))
    index = capture.run_capture(run, {"harmful": ["same", "other"], "harmless": ["same"]}, log=lambda *a: None)
    assert recorded == ["same", "other"]
    assert index["prompts"]["harmful:0"] == index["prompts"]["harmless:0"] and index["prompts"]["harmless:0"]["prompt_tokens"] == 7

    adapter = tmp_path / "adapter.safetensors"
    adapter.write_bytes(b"AAAA")
    first = run_module.files_stamp(str(adapter))
    st = adapter.stat()
    adapter.write_bytes(b"BBBB")  # same size, time restored
    import os
    os.utime(adapter, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert run_module.files_stamp(str(adapter)) != first


def test_evaluation_pairs_only_shared_questions_and_flags_missing_metrics(tmp_path):
    # DR-552, DR-553, DR-554, DR-559
    with pytest.raises(ValueError, match="share no question"):
        evaluate.mcnemar({"a": True}, {"b": True})
    result = evaluate.mcnemar({"a": True, "b": False, "c": True}, {"a": False, "b": True, "d": True})
    assert (result["stock_only"], result["candidate_only"], result["paired"]) == (1, 1, 2)
    assert (result["unpaired_stock"], result["unpaired_candidate"]) == (1, 1)
    stock = {"metrics": {"acc": {"value": 0.5, "stderr": 0.1}}, "truncated": 0}
    other = {"metrics": {"em": {"value": 0.5, "stderr": 0.1}}, "truncated": 0}
    compared = evaluate.compare("gsm8k", stock, other)
    assert compared["metrics"] == {} and "no metric in common" in compared["inconclusive"]
    assert "INCONCLUSIVE" in evaluate.summary_md({"candidate": "c", "context": 1, "limit": None, "stock_cache": "s",
                                                  "tasks": {"gsm8k": compared}})
    inputs = evaluate.task_inputs()
    assert inputs["lm_tasks"] == evaluate.LM_TASKS and inputs["humaneval"] == evaluate.HUMANEVAL_SHA
    json.dumps(inputs, sort_keys=True)
    first = evaluate.reserve_dir(tmp_path, "cand-20260101T000000")
    second = evaluate.reserve_dir(tmp_path, "cand-20260101T000000")
    assert first != second and first.is_dir() and second.is_dir()
