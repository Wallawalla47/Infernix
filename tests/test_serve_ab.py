"""Tests of bench/serve_ab.py, the served A/B comparison.

CPU only: the servers are a small Python HTTP server written here, and the CPU and GPU readings are
scripted. Nothing starts infernix-serve, runs nvidia-smi or depends on the machine's load. The fake
server handles the Windows runner's Ctrl+Break so the tests can check shutdown.
"""
from __future__ import annotations

import json
import math
import random
import socket
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import serve_ab  # noqa: E402

windows = pytest.mark.skipif(sys.platform != "win32", reason="the fake server uses Windows Ctrl+Break")

FAKE_SERVER = r'''
import json, signal, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

flags = dict(zip(sys.argv[1::2], sys.argv[2::2]))
if flags.get("--fail"):
    sys.exit(3)
log_path, count_path = flags["--request-log-jsonl"], flags["--count"]
try:
    start_index = len(open(count_path).read())
except OSError:
    start_index = 0
open(count_path, "a").write("x")
noise = (1.000, 1.004, 0.997, 1.002, 0.996, 1.003, 0.999)[start_index % 7]
factor = float(flags.get("--scale", "1")) * noise
lock, served = threading.Lock(), [0]


def record(row):
    with lock, open(log_path, "a") as f:
        f.write(json.dumps(row) + "\n")


record({"event": "server_start", "server": {"port": int(flags["--port"]), "request_log_jsonl": log_path},
        "artifact": {"load_seconds": noise}, "engine": {"option": flags.get("--option", "x")},
        "environment": {"gpu_uuid": "GPU-fake"}})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data):
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(json.dumps({"data": [{"id": "fake"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with lock:
            served[0] += 1
            name = "r%d-%d" % (start_index, served[0])
        rounds = 100
        record({"event": "request_done", "request": {"response_id": name},
                "timings_seconds": {"decode": rounds * 0.005 * factor, "ttft": 0.1 * factor},
                "engine_timing": {"decode": {"rounds": rounds, "host_exposed_seconds": 9.0}},
                "result": {"completion_tokens": 201, "computed_prefill_tokens": 50,
                           "prompt_tokens": len(body["messages"][0]["content"])}})
        self.reply(("data: %s\n\ndata: [DONE]\n\n" % json.dumps({"id": name})).encode())


def stop(*args):
    print("orderly stop", flush=True)
    sys.exit(0)


signal.signal(signal.SIGBREAK, stop)
ThreadingHTTPServer((flags["--host"], int(flags["--port"])), Handler).serve_forever(poll_interval=0.02)
'''


class Machine:
    """Scripted readings. `busy` holds the numbers (from 0) of the starts during which others use the CPU."""

    def __init__(self, busy=(), before=None):
        self.busy, self.pids, self.before = set(busy), [], before

    def other_cpu(self, proc, seconds, stop):
        if proc is None:
            if self.before:
                self.before()
            return 0.0
        if proc.pid not in self.pids:
            self.pids.append(proc.pid)
        stop.wait(0.01)
        return 80.0 if self.pids.index(proc.pid) in self.busy else 1.0

    def gpu(self, uuid):
        return {"sm_mhz": 2800.0, "mem_mhz": 15801.0, "power_w": 400.0, "load": 90.0}

    def wait_gpu_idle(self, env, device):
        pass


def fast_time():
    """`time` with short sleeps: the ready poll and the lock poll."""
    proxy = types.SimpleNamespace(**{k: getattr(time, k) for k in ("time", "monotonic", "perf_counter", "strftime")})
    proxy.sleep = lambda seconds: time.sleep(min(seconds, 0.05))
    return proxy


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))
    monkeypatch.setattr(serve_ab.runner, "time", fast_time())
    monkeypatch.setattr(serve_ab.runner, "wait_ram_released", lambda: None)
    # Windows takes a full second to give up on a closed port; the test's port is a free one.
    monkeypatch.setattr(serve_ab.runner, "port_open", lambda: False)
    server = tmp_path / "fake_server.py"
    server.write_text(FAKE_SERVER, encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    body = {"messages": [{"role": "user", "content": "hello"}], "temperature": 0}
    work = {"requests": [{"label": "one", "body": body}, {"label": "w1", "group": "w", "body": body},
                         {"label": "w2", "group": "w", "body": dict(body, temperature=0.7, seed=3)}],
            "loops": [{"clients": 2, "requests": [{"label": "l%d" % i, "body": body} for i in range(3)]}]}
    (tmp_path / "work.json").write_text(json.dumps(work), encoding="utf-8")

    def run(*extra, b=(), machine=None, starts=2, out="out"):
        common = [str(server), "--count", str(tmp_path / "count")]
        arms = {"A": {"exe": sys.executable, "args": common},
                "B": {"exe": sys.executable, "args": common + list(b)}}
        (tmp_path / "arms.json").write_text(json.dumps(arms), encoding="utf-8")
        serve_ab.main(["--arms", str(tmp_path / "arms.json"), "--workload", str(tmp_path / "work.json"),
                       "--out", str(tmp_path / out), "--starts", str(starts), "--port", str(port),
                       "--sample-seconds", "0.01", "--quiet-window", "0", *extra], machine=machine or Machine())

    run.dir = tmp_path
    return run


def records(path):
    return [json.loads(line) for line in (path / "runs.jsonl").read_text(encoding="utf-8").splitlines()]


def slots(path):
    return [(r["block"], r["arm"], r["status"], r["dir"]) for r in records(path)]


def metric(path, key):
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    return next(m for m in summary["comparison"]["metrics"] if m["metric"] == key)


@windows
def test_a_slower_build_is_resolved_from_the_server_logs(rig):
    lock = rig.dir / "gpu.lock"
    held = []
    rig("--expect-difference", "engine.option", "--lock", str(lock), b=["--scale", "1.03", "--option", "y"],
        machine=Machine(before=lambda: held.append(lock.exists())), starts=5)
    out = rig.dir / "out"
    assert [(r["block"], r["arm"]) for r in records(out)] == [
        (b, a) for b in range(1, 6) for a in (("A", "B", "C") if b % 2 else ("C", "B", "A"))]
    assert all(set(r["requests"]) == {"one", "w1", "w2", "l0", "l1", "l2"} for r in records(out))
    row = metric(out, "ms_round")
    assert row["verdict"].startswith("B is worse by ") and 2.0 < float(row["verdict"].split()[-2]) < 4.0
    assert metric(out, "ttft")["verdict"].startswith("B is worse")
    assert metric(out, "tokens_round")["B"][0] == pytest.approx(0.0)
    assert held and all(held) and not lock.exists()
    report = (out / "report.md").read_text(encoding="utf-8")
    assert serve_ab.VERDICT_RULE in report and "15801" in report
    assert (out / "1-A" / "request_log.jsonl").exists() and (out / "1-A" / "serve.log").exists()
    for run in records(out):
        assert "orderly stop" in (out / run["dir"] / "serve.log").read_text(encoding="utf-8")


@windows
def test_an_undeclared_difference_stops_the_run_and_stays_refused(rig):
    with pytest.raises(SystemExit, match="engine.option"):
        rig(b=["--option", "y"])
    out = rig.dir / "out"
    assert len(records(out)) == 2
    assert "Refused to pool" in (out / "report.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="refused to pool"):
        rig(b=["--option", "y"])
    assert len(records(out)) == 2


@windows
def test_a_disturbed_start_is_kept_and_repeated(rig):
    rig(machine=Machine(busy=[1]), starts=1)
    assert slots(rig.dir / "out") == [(1, "A", "ok", "1-A"), (1, "B", "disturbed", "1-B"),
                                      (1, "B", "ok", "1-B.2"), (1, "C", "ok", "1-C")]
    assert "disturbed" in (rig.dir / "out" / "report.md").read_text(encoding="utf-8")


@windows
def test_a_stopped_run_resumes_at_the_missing_start(rig):
    lock = rig.dir / "gpu.lock"
    with pytest.raises(SystemExit, match="disturbed 1 times"):
        rig("--retries", "0", "--lock", str(lock), machine=Machine(busy=[2]))
    assert not lock.exists()
    rig("--retries", "0")
    out = rig.dir / "out"
    assert [s[:3] for s in slots(out)] == [(1, "A", "ok"), (1, "B", "ok"), (1, "C", "disturbed"), (1, "C", "ok"),
                                          (2, "C", "ok"), (2, "B", "ok"), (2, "A", "ok")]
    with pytest.raises(SystemExit, match="another configuration"):
        rig("--retries", "0", starts=3)


@windows
def test_locks_are_released_after_a_failure_and_a_foreign_one_survives(rig):
    mine, theirs = rig.dir / "gpu.lock", rig.dir / "quiet.lock"
    with pytest.raises(SystemExit, match="failed"):
        rig("--lock", str(mine), b=["--fail", "1"])
    assert not mine.exists()
    assert slots(rig.dir / "out")[-1][1:3] == ("B", "failed")

    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        rig("--lock", str(mine), machine=Machine(before=interrupt), out="interrupted")
    assert not mine.exists()

    theirs.write_text("owner=someone else", encoding="utf-8")
    with pytest.raises(SystemExit, match="lock is held"):
        rig("--lock", str(mine), "--lock", str(theirs), "--lock-wait", "0", out="held")
    assert theirs.read_text(encoding="utf-8") == "owner=someone else" and not mine.exists()


@windows
def test_locks_are_free_while_yielding_between_blocks(rig, monkeypatch):
    lock, during_yield = rig.dir / "gpu.lock", []
    proxy = fast_time()

    def sleep(seconds):
        if seconds == 77:
            during_yield.append(lock.exists())
        else:
            time.sleep(min(seconds, 0.05))

    proxy.sleep = sleep
    monkeypatch.setattr(serve_ab, "time", proxy)
    rig("--lock", str(lock), "--yield-seconds", "77")
    assert during_yield == [False]


# ---------------------------------------------------------------------------------------
# Statistics and pooling on synthetic logs
# ---------------------------------------------------------------------------------------

def synthetic_starts(factor, blocks=8, spread=0.015):
    """Accepted starts whose request logs have decode times `factor(arm, block)` times a common cost,
    with noise between starts (shared by a start's requests) and very little within one."""
    rng = random.Random(1)
    starts = []
    for block in range(1, blocks + 1):
        for arm in serve_ab.ARMS:
            start_noise = 1.0 + rng.gauss(0.0, spread)
            log, ids = [], {}
            for i in range(40):
                cost = factor(arm, block) * start_noise * (1.0 + rng.gauss(0.0, 0.0005))
                ids["id%d" % i] = "q%d" % i
                log.append({"event": "request_done", "request": {"response_id": "id%d" % i},
                            "timings_seconds": {"decode": 0.5 * cost, "ttft": 0.2 * cost},
                            "engine_timing": {"decode": {"rounds": 100}},
                            "result": {"completion_tokens": 201, "computed_prefill_tokens": 10,
                                       "prompt_tokens": 100 + i}})
            starts.append({"block": block, "arm": arm, "status": "ok", "wall_seconds": 20.0,
                           "requests": serve_ab.request_metrics(log, ids), "gpu": {"mem_mhz": 15801.0},
                           "options": {"environment.gpu_uuid": "g", "engine.option": "y" if arm == "B" else "x"}})
    return starts


def ms_round(starts):
    return next(m for m in serve_ab.compare(starts)["metrics"] if m["metric"] == "ms_round")


def test_three_percent_is_resolved_through_noise_between_starts():
    starts = synthetic_starts(lambda arm, block: 1.03 if arm == "B" else 1.0, spread=0.008)
    assert starts[0]["requests"]["q0"]["ms_round"] == pytest.approx(5.0, rel=0.05)
    assert starts[0]["requests"]["q0"]["tokens_round"] == 2.01
    assert ms_round(starts)["verdict"].startswith("B is worse")
    faster = synthetic_starts(lambda arm, block: 0.97 if arm == "B" else 1.0, spread=0.008)
    assert ms_round(faster)["verdict"].startswith("B is better")


def text_starts(seeded, blocks=8):
    """Equal builds whose numerics differ: a reply's tokens a round follow its text alone, which the seed and
    the rounding choose. `seeded`: every block has seeds of its own."""
    starts = []
    for block in range(1, blocks + 1):
        for arm in serve_ab.ARMS:
            requests, total, wall = {}, 0, 0.0
            for i in range(6):
                body = {"seed": i}
                seed = serve_ab.body_of_block(body, block)["seed"] if seeded else body["seed"]
                draw = random.Random("%d %s" % (seed, "B" if arm == "B" else "A"))
                rounds = round(900 / draw.lognormvariate(math.log(2.2), 0.05))
                requests["q%d" % i] = {"rounds": rounds, "ms_round": 5.0, "tokens_round": 900 / rounds, "ttft": 0.1,
                                       "computed": 1, "prompt": 1, "completion": 900, "text": str(draw.random())}
                total += 900
                wall += rounds * 0.005
            starts.append({"block": block, "arm": arm, "status": "ok", "requests": requests, "wall_seconds": wall})
    return starts


def test_other_texts_are_not_another_speed():  # IC-D348
    def judged(starts, greedy=()):
        return next(m for m in serve_ab.compare(starts, greedy)["metrics"] if m["metric"] == "tok_s")

    # One seed for all blocks: eight repeats of one pair of texts, which the old tool called a difference.
    repeated = judged(text_starts(seeded=False))
    assert repeated["verdict"].startswith("B is ")
    drawn = judged(text_starts(seeded=True))
    assert drawn["verdict"].startswith("not resolved")
    assert drawn["B"][2] - drawn["B"][1] > 0.02
    # A greedy request cannot be drawn again.
    assert judged(text_starts(seeded=False), ["q0"])["verdict"].startswith("no verdict")
    assert serve_ab.compare(text_starts(seeded=True))["same_texts"] == {"B": (0, 48), "C": (48, 48)}


def test_every_block_has_its_own_seeds():
    body = {"messages": [], "temperature": 0.7, "seed": 3}
    assert len({serve_ab.body_of_block(body, block)["seed"] for block in range(1, 9)}) == 8
    assert body["seed"] == 3 and serve_ab.body_of_block({"temperature": 0}, 5) == {"temperature": 0}


def test_equal_arms_are_not_resolved():
    row = ms_round(synthetic_starts(lambda arm, block: 1.0))
    assert row["verdict"].startswith("not resolved")
    # The interval is as wide as the noise between starts, not as narrow as 320 requests would give.
    assert row["B"][2] - row["B"][1] > 0.008


def test_a_control_that_differs_or_is_noisy_resolves_nothing():
    shifted = synthetic_starts(lambda arm, block: {"A": 1.0, "B": 1.08, "C": 1.04}[arm], spread=0.004)
    assert "control differs" in ms_round(shifted)["verdict"]
    noisy = synthetic_starts(lambda arm, block: {"A": 1.0, "B": 1.012, "C": 1.05 if block % 2 else 0.95}[arm],
                             spread=0.001)
    assert "control's spread" in ms_round(noisy)["verdict"]


def test_a_tight_control_does_not_resolve_an_interval_that_includes_zero():
    uneven = synthetic_starts(lambda arm, block: (1.10 if block % 2 else 0.93) if arm == "B" else 1.0, spread=0.0)
    assert "includes zero" in ms_round(uneven)["verdict"]


def test_requests_are_paired_by_label_within_a_block():
    def start(arm, costs, order):
        return {"block": 1, "arm": arm, "status": "ok", "wall_seconds": 1.0,
                "requests": {label: {"ms_round": costs[label], "tokens_round": 1.0, "ttft": costs[label],
                                     "computed": 1, "completion": 1, "rounds": {"small": 10, "large": 30}[label]}
                             for label in order}}

    base = {"small": 1.0, "large": 100.0}
    other = {"small": 1.5, "large": 50.0}
    starts = [start("A", base, ["small", "large"]), start("B", other, ["large", "small"]),
              start("C", base, ["large", "small"])]
    row = ms_round(starts)
    # Each request's own log ratio, weighted by its rounds, whatever order they finished in.
    assert row["B"][0] == pytest.approx((10 * math.log(1.5) + 30 * math.log(0.5)) / 40)
    assert row["C"][0] == pytest.approx(0.0)


def test_few_blocks_or_a_missing_arm_are_not_resolved():
    def slower(arm, block):
        return 1.2 if arm == "B" else 1.0

    assert "complete blocks" in ms_round(synthetic_starts(slower, blocks=serve_ab.MIN_BLOCKS - 1))["verdict"]
    starts = synthetic_starts(slower, blocks=serve_ab.MIN_BLOCKS)
    starts[0]["status"] = "disturbed"
    assert serve_ab.compare(starts)["complete_blocks"] == serve_ab.MIN_BLOCKS - 1


@pytest.mark.parametrize("change, message", [
    (lambda s: s["requests"].pop("q0"), "other requests"),
    (lambda s: s["requests"]["q0"].update(prompt=7), "prompt token counts"),
    (lambda s: s["gpu"].update(mem_mhz=13801.0), "memory clock"),
    (lambda s: s["options"].update({"environment.gpu_uuid": "h"}), "another GPU"),
    (lambda s: s["options"].update({"engine.other": 1}), "engine.other"),
])
def test_starts_that_differ_are_not_pooled(change, message):
    for arm in ("B", "C"):
        starts = synthetic_starts(lambda arm, block: 1.0, blocks=2)
        serve_ab.check_pooling(starts, ["engine.option"])
        change(next(s for s in starts if s["block"] == 2 and s["arm"] == arm))
        with pytest.raises(serve_ab.Refused, match=message):
            serve_ab.check_pooling(starts, ["engine.option"])


def test_auto_kv_capacity_may_differ_between_starts_and_a_given_one_may_not():
    def options(mode, capacity):
        return serve_ab.server_options({"engine": {"kv_capacity_mode": mode, "kv_capacity": capacity},
                                        "server": {"port": capacity}})

    assert options("auto", 778944) == options("auto", 784448)
    assert options("explicit", 778944) != options("explicit", 784448)


def test_an_expected_difference_must_show_and_the_control_has_none():
    starts = synthetic_starts(lambda arm, block: 1.0, blocks=2)
    with pytest.raises(serve_ab.Refused, match="do not differ"):
        serve_ab.check_pooling(starts, ["engine.option", "engine.window"])
    for s in starts:
        if s["arm"] == "C":
            s["options"]["engine.option"] = "z"
    with pytest.raises(serve_ab.Refused, match="engine.option"):
        serve_ab.check_pooling(starts, ["engine.option"])


def test_sustained_load_disturbs_and_a_lone_spike_does_not():
    assert not serve_ab.disturbed([1.0, 60.0, 1.0, 60.0, 1.0], 5.0)
    assert serve_ab.disturbed([1.0, 60.0, 60.0, 1.0], 5.0)
    assert serve_ab.disturbed([60.0], 5.0)


def test_a_sampled_request_needs_a_seed_and_server_flags_keep_their_words(tmp_path):
    path = tmp_path / "w.json"
    path.write_text(json.dumps({"requests": [{"label": "a", "body": {"messages": [], "temperature": 0.7}}]}),
                    encoding="utf-8")
    with pytest.raises(SystemExit, match="seed"):
        serve_ab.load_workload(str(path))
    words = ["--a", "--b", "1", "--fast-path", "x", "--fast-path", "y", "tail"]
    pairs = serve_ab.flag_pairs(words)
    assert [w for pair in pairs for w in pair if w is not None] == words
    assert dict(pairs)["--b"] == "1"
