"""Engine adapters (tools/quality/engines): the base header they read, and Strata's row dump and arguments."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from tools.quality.engines import base_file, basalt, strata
from tools.quality.engines.child import Child, ChildFailed


def test_the_base_header_gives_each_chunk(tmp_path):
    tokens = np.arange(16, dtype="<i4")
    path = tmp_path / "b.kld"
    path.write_bytes(b"_logits_" + np.array([8, 5, 2], "<i4").tobytes() + tokens.tobytes() + b"\0" * 64)
    header = base_file.read_header(path)
    assert (header.context, header.vocab, header.chunks, header.first_row, header.rows_per_chunk) == (8, 5, 2, 4, 3)
    assert header.chunk(1).tolist() == list(range(8, 16))


def _record(position, logits):
    return np.array([position, len(logits)], "<i8").tobytes() + np.asarray(logits, "<f4").tobytes()


def test_strata_rows_are_read_by_position(tmp_path):
    path = tmp_path / "rows.bin"
    path.write_bytes(_record(5, [1, 2, 3]) + _record(4, [4, 5, 6]))
    rows = strata.read_rows(path, 3)
    assert sorted(rows) == [4, 5] and rows[4].tolist() == [4, 5, 6]
    path.write_bytes(_record(4, [1, 2, 3]) + _record(4, [1, 2, 3]))
    with pytest.raises(ValueError):
        strata.read_rows(path, 3)
    path.write_bytes(_record(4, [1, 2]))
    with pytest.raises(ValueError):
        strata.read_rows(path, 3)
    assert strata.read_rows(tmp_path / "absent.bin", 3) == {}


def test_basalt_runs_its_quality_protocol_in_wsl():
    assert basalt.wsl_path(r"E:\Infernix\x y\b.kld") == "/mnt/e/Infernix/x y/b.kld"
    assert basalt.wsl_path("/already/linux") == "/already/linux"
    command = basalt.engine_command("/opt/basalt/bin/basalt", "/mnt/c/p.basalt", "/mnt/d/b.kld", "/mnt/d/w/rows.tsv",
                                    ["--kv", "int8"], True, "/mnt/d/w/rows.bin")
    assert command[:4] == ["wsl.exe", "-e", "env", "BASALT_PPL_ROWS=/mnt/d/w/rows.bin"]
    tail = command[4:]
    assert tail[:2] == ["/opt/basalt/bin/basalt", "--serve"]
    assert tail[tail.index("--ppl-base") + 1] == "/mnt/d/b.kld" and tail[-2:] == ["--kv", "int8"]
    assert tail[tail.index("--spec") + 1] == "5" and tail[tail.index("--max-context") + 1] == "4096"


def test_strata_keeps_the_configuration_and_reads_every_token_through_decode():
    config = {"args": ["--pack", "p", "--serve", "--kv", "int8", "--max-context", "262144", "--spec", "4", "--vision"]}
    args = strata.engine_args(config, "patched.exe", 512)
    assert args[:2] == ["patched.exe", "--serve"] and args.count("--serve") == 1 and "--vision" not in args
    assert args[args.index("--kv") + 1] == "int8" and args[args.index("--spec") + 1] == "4"
    assert args[args.index("--max-context") + 1] == "1024" and args[args.index("--short-read") + 1] == "576"


FAKE = str(Path(__file__).with_name("fake_engine.py"))


def _base(path, context=6, vocab=3, chunks=2):
    tokens = np.arange(context * chunks, dtype="<i4")
    path.write_bytes(b"_logits_" + np.array([context, vocab, chunks], "<i4").tobytes() + tokens.tobytes())
    return path


def _run_strata(tmp_path, monkeypatch, capsysbinary, mode="ok", work="work", extra=(), chunks=2):
    base = _base(tmp_path / "b.kld")
    cwd = tmp_path / "child-cwd"
    cwd.mkdir(exist_ok=True)
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"args": [], "cwd": str(cwd)}), encoding="utf-8")
    monkeypatch.setattr(strata, "engine_args", lambda config, exe, context: [sys.executable, FAKE])
    monkeypatch.chdir(tmp_path)
    return strata.main(["--base", str(base), "--config", str(config), "--exe", "x", "--work", work, "--chunks",
                        str(chunks), "--env", f"FAKE_MODE={mode}", "--env", "FAKE_VOCAB=3", "--env",
                        "FAKE_POSITIONS=3,4", *extra])


def test_strata_finds_a_relative_work_folder_rows_and_keeps_two_runs_apart(tmp_path, monkeypatch, capsysbinary):
    # RX-607: the child runs in its own cwd, the rows path it receives must not depend on it; DR-311: a second run
    # in the same --work has its own directory; RX-826: a successful run removes it, its logits dumps included.
    for _ in range(2):
        assert _run_strata(tmp_path, monkeypatch, capsysbinary) == 0
        out = capsysbinary.readouterr().out
        assert len(out) == 2 * 2 * 3 * 4
    assert list((tmp_path / "work").glob("run-*")) == []


def test_strata_fails_when_the_child_exits_badly_or_stalls(tmp_path, monkeypatch, capsysbinary):
    # RX-608: a nonzero exit after QUIT is a failed run; DR-312: a silent child fails its phase.
    with pytest.raises(SystemExit, match="exited 7"):
        _run_strata(tmp_path, monkeypatch, capsysbinary, mode="exit7")
    with pytest.raises(SystemExit, match="answered nothing for 1 s during startup"):
        _run_strata(tmp_path, monkeypatch, capsysbinary, mode="silent", extra=["--startup-timeout", "1"])
    with pytest.raises(SystemExit, match="answered nothing for 1 s during chunk 0"):
        _run_strata(tmp_path, monkeypatch, capsysbinary, mode="stall", extra=["--request-timeout", "1"])


def test_a_phase_has_one_deadline_for_writing_and_reading(tmp_path):
    # RX-718: other lines do not extend a phase; RX-824: a child that stops reading fails its phase (not a hang).
    def child(mode):
        return Child([sys.executable, FAKE], tmp_path / f"{mode}.txt", "fake",
                     env=dict(os.environ, FAKE_MODE=mode, FAKE_VOCAB="3", FAKE_POSITIONS="3",
                              STRATA_LOGPOS_ROWS=str(tmp_path / "r.bin")))

    import time

    chatty = child("chatty")
    try:
        chatty.read_until(("READY",), "startup", 30)
        started = time.monotonic()
        with pytest.raises(ChildFailed, match="answered nothing for 1 s"):
            chatty.request("GEN 1 1,2", ("DONE", "ERR"), "chunk 0", 1)
        assert time.monotonic() - started < 10
    finally:
        chatty.stop()
    deaf = child("deaf")
    try:
        deaf.read_until(("READY",), "startup", 30)
        deaf.send("GEN 1 1")  # the child reads this line, then no more
        started = time.monotonic()
        with pytest.raises(ChildFailed, match="took no input for 1 s"):
            deaf.request("GEN 1 " + "7," * 4_000_000, ("DONE", "ERR"), "chunk 1", 1)
        assert time.monotonic() - started < 10 and deaf.process.poll() is not None
    finally:
        deaf.stop()


def test_chunk_counts_the_base_cannot_supply_are_refused_before_start(tmp_path, monkeypatch, capsysbinary):
    # RX-825: the base holds 2 chunks; no engine starts for -1 or 3.
    for bad in (-1, 3):
        with pytest.raises(SystemExit, match="the base holds 2 chunks"):
            _run_strata(tmp_path, monkeypatch, capsysbinary, chunks=bad)
        assert not (tmp_path / "work").exists() or not list((tmp_path / "work").glob("run-*"))


def test_a_failed_run_keeps_its_logs_but_not_the_logits_dump(tmp_path, monkeypatch, capsysbinary):
    # RX-826
    with pytest.raises(SystemExit):
        _run_strata(tmp_path, monkeypatch, capsysbinary, mode="exit7")
    (run,) = (tmp_path / "work").glob("run-*")
    assert (run / "strata.stderr.txt").exists() and not (run / "rows.bin").exists()


def test_a_child_that_ignores_quit_is_killed_and_reaped(tmp_path):
    child = Child([sys.executable, FAKE], tmp_path / "e.txt", "fake",
                  env=dict(os.environ, FAKE_MODE="silent", FAKE_VOCAB="3", FAKE_POSITIONS="3",
                           STRATA_LOGPOS_ROWS=str(tmp_path / "r.bin")))
    try:
        with pytest.raises(ChildFailed, match="did not exit"):
            child.finish(grace=0.5)
        assert child.process.poll() is not None
    finally:
        child.stop()


def test_a_child_that_closes_its_input_and_exits_cleanly_finishes(tmp_path):
    # RX-1383: QUIT cannot be written to a child that closed its input after its last answer; its clean exit within
    # the grace is a finished run, not a failure (and nothing waits past the grace).
    import time

    child = Child([sys.executable, FAKE], tmp_path / "c.txt", "fake",
                  env=dict(os.environ, FAKE_MODE="closer", FAKE_VOCAB="3", FAKE_POSITIONS="3",
                           STRATA_LOGPOS_ROWS=str(tmp_path / "r.bin")))
    try:
        child.read_until(("READY",), "startup", 30)
        time.sleep(0.3)  # its input is closed by now
        started = time.monotonic()
        child.finish(grace=20)
        assert child.process.returncode == 0 and time.monotonic() - started < 15
    finally:
        child.stop()


def test_base_headers_that_cannot_be_scored_are_refused(tmp_path):
    for context, vocab, chunks in ((8, 0, 2), (2, 5, 2), (8, 5, 0)):
        path = _base(tmp_path / f"{context}-{vocab}-{chunks}.kld", context, vocab, max(chunks, 1))
        raw = bytearray(path.read_bytes())
        raw[8:20] = np.array([context, vocab, chunks], "<i4").tobytes()
        path.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="cannot be scored"):
            base_file.read_header(path)
    short = _base(tmp_path / "short.kld")
    short.write_bytes(short.read_bytes()[:-4])
    with pytest.raises(ValueError, match="token bytes"):
        base_file.read_header(short)


def test_vllm_adapter_refuses_overridden_identity_and_bad_counts(tmp_path):
    from types import SimpleNamespace
    from tools.quality.engines import vllm_rows

    def args(**kw):
        base = dict(model="m", max_model_len=1024, decode=False, mtp=0, engine_kwargs="{}")
        base.update(kw)
        return SimpleNamespace(**base)

    assert vllm_rows.engine_kwargs(args(engine_kwargs='{"gpu_memory_utilization": 0.8}'))["gpu_memory_utilization"] == 0.8
    for override in ('{"model": "other"}', '{"speculative_config": {}}', '{"max_model_len": 9}', "[1]"):
        with pytest.raises(SystemExit):
            vllm_rows.engine_kwargs(args(engine_kwargs=override))
    base = _base(tmp_path / "b.kld")
    for chunks in ("-1", "3"):
        with pytest.raises(SystemExit, match="the base holds 2"):
            vllm_rows.main(["--base", str(base), "--model", "m", "--chunks", chunks])
    zero = _base(tmp_path / "z.kld", vocab=3)
    raw = bytearray(zero.read_bytes())
    raw[12:16] = np.array([0], "<i4").tobytes()
    zero.write_bytes(bytes(raw))
    with pytest.raises(SystemExit, match="cannot be scored"):
        vllm_rows.read_base(str(zero))


def test_vllm_adapter_refuses_a_multiprocess_engine(monkeypatch, tmp_path):
    # RX-1401
    from tools.quality.engines import vllm_rows

    vllm_rows.require_in_process({})                                              # unset: the adapter runs it in process
    vllm_rows.require_in_process({"VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    for value in ("1", "true", ""):
        with pytest.raises(SystemExit, match="in this process"):
            vllm_rows.require_in_process({"VLLM_ENABLE_V1_MULTIPROCESSING": value})
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with pytest.raises(SystemExit, match="in this process"):
        vllm_rows.main(["--base", str(_base(tmp_path / "b.kld")), "--model", "m"])


def test_prompt_logit_selection_tracks_split_and_gathered_positions():
    import torch
    from tools.quality.engines.vllm_rows import prompt_positions

    x = torch.arange(24).reshape(6, 4)
    positions = torch.arange(5, 11)
    assert prompt_positions(x, x[2:3], positions) == [7]
    assert prompt_positions(x, x[[5, 0, 3]], positions) == [10, 5, 8]
    x[1] = x[2]
    with pytest.raises(ValueError, match="ambiguous"):
        prompt_positions(x, x[[2]], positions)
