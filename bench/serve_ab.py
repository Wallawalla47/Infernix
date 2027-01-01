#!/usr/bin/env python3
"""Compare two infernix-serve builds or option sets on a fixed served workload.

Arm A is the base, arm B the change, arm C a second run of A (the control). Every start is a
fresh server that gets the same requests. A block holds one start of each arm; the order is
A B C, then C B A, and so on. A sampled request's seed is the block's own (its `seed` plus the
block's number times a stride, the same for A, B and C), so blocks are draws of texts as well as
of starts. All numbers come from the server's request log
(--request-log-jsonl). Requests are paired by label within a block, each block gives one number
per metric, and the bootstrap resamples blocks. See bench/README.md.

  python bench/serve_ab.py --arms arms.json --workload requests.json --starts 8 --out DIR

arms.json: {"A": {"exe": "...", "args": ["model", "--flag", "value"], "env": {}}, "B": {...}}
requests.json: {"requests": [{"label": "x", "group": "w", "body": {...}}],
                "loops": [{"clients": 4, "requests": [{"label": "y", "body": {...}}]}],
                "warmup": {...}}
Paths in arms.json are best absolute: each server runs in its start's own directory.

The server lifecycle (launch, readiness, orderly shutdown, GPU idle, host RAM settled,
expert state reset) is bench/agentic_ab/runner.py's.
"""
import argparse
import collections
import contextlib
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentic_ab"))

import analyze  # noqa: E402
import runner  # noqa: E402
from tools import gpu_session  # noqa: E402

ARMS = ("A", "B", "C")
MIN_BLOCKS = analyze.BOOTSTRAP_MIN_BLOCKS
RESAMPLES = 20000
# Two-sided 95 % Student t quantiles by degrees of freedom.
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
        2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042)
# (key, name, sign of "better": -1 lower, +1 higher, 0 no verdict)
METRICS = (("ms_round", "decode ms a round", -1), ("ttft", "first token time", -1),
           ("tok_s", "output tokens a second", 1), ("tokens_round", "tokens a round", 0),
           ("computed", "prompt tokens computed", 0))
VERDICT_RULE = (
    "Verdict rule (fixed): a metric is 'not resolved' if there are fewer than %d complete blocks, "
    "or the 95 %% interval of C against A excludes zero, or half that interval is wider than the "
    "B against A effect, or the interval of B against A includes zero. Otherwise B is better or "
    "worse by the effect shown." % MIN_BLOCKS)
# server_start fields that differ between two starts of one build and options.
VOLATILE = {"server.host", "server.port", "server.request_log_jsonl", "server.route_trace",
            "artifact.load_seconds", "artifact.upload_seconds"}
# What --kv-capacity auto sizes from the VRAM free at each start; reported, not compared.
AUTO_KV = ("engine.kv_capacity", "engine.kv_capacity_page_groups", "engine.kv_capacity_max_page_groups")
MEMORY_CLOCK_TOLERANCE_MHZ = 200
LOADED_UTILIZATION = 50
LOCK_POLL_S = 1.0


class Refused(Exception):
    """The starts must not be pooled; the message says why."""


# ---------------------------------------------------------------------------------------
# The machine: other processes' CPU use and the GPU's clocks
# ---------------------------------------------------------------------------------------

def _cpu_times(proc):
    """(busy, total) CPU time of the machine and the CPU time of this process and `proc`, in 100 ns."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    def read(function, count, *handle):
        times = [wintypes.FILETIME() for _ in range(count)]
        if not function(*handle, *[ctypes.byref(t) for t in times]):
            raise OSError("cannot read CPU times")
        return [(t.dwHighDateTime << 32) | t.dwLowDateTime for t in times]

    idle, kernel, user = read(kernel32.GetSystemTimes, 3)
    own = 0
    handles = [wintypes.HANDLE(kernel32.GetCurrentProcess())]
    if proc is not None:
        handles.append(wintypes.HANDLE(int(proc._handle)))
    for handle in handles:
        own += sum(read(kernel32.GetProcessTimes, 4, handle)[2:])
    return kernel + user - idle, kernel + user, own


class Machine:
    def other_cpu(self, proc, seconds, stop):
        """Percent of the machine's CPU that processes other than this one and `proc` used over the
        next `seconds`, or until `stop` is set."""
        busy0, total0, own0 = _cpu_times(proc)
        stop.wait(seconds)
        busy1, total1, own1 = _cpu_times(proc)
        if total1 <= total0:
            return None
        return max(0.0, 100.0 * ((busy1 - busy0) - (own1 - own0)) / (total1 - total0))

    def gpu(self, uuid):
        out = subprocess.run(["nvidia-smi", "-i", uuid,
                              "--query-gpu=clocks.sm,clocks.mem,power.draw,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        try:
            sm, mem, power, load = [float(v) for v in out.stdout.strip().split(",")]
        except ValueError:
            return None
        return {"sm_mhz": sm, "mem_mhz": mem, "power_w": power, "load": load}

    def wait_gpu_idle(self, env, device):
        runner.wait_gpu_idle(env=env, device=device)


class Server(runner.Serve):
    def before_launch(self):
        write_atomic(os.path.join(runner.STATE_DIR, "expert_state.json"),
                     json.dumps(runner._expert_state_snapshots, sort_keys=True))

    def __init__(self, machine, *args):
        super().__init__(*args)
        self.machine = machine

    def wait_idle(self):
        self.machine.wait_gpu_idle(self.env, runner.flag_device(self.flags))


# ---------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------

def flag_pairs(words):
    """[(flag, value|None)] in order, so that Serve rebuilds exactly these words."""
    pairs, i = [], 0
    while i < len(words):
        value = None
        if words[i].startswith("--") and i + 1 < len(words) and not words[i + 1].startswith("--"):
            value = words[i + 1]
        pairs.append((words[i], value))
        i += 1 if value is None else 2
    return pairs


def load_arms(path):
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    if set(spec) != {"A", "B"}:
        raise SystemExit("%s must name exactly the arms A and B (C is a second run of A)" % path)
    arms = {}
    for name, arm in spec.items():
        unknown = set(arm) - {"exe", "args", "env"}
        if unknown or "exe" not in arm or not arm.get("args"):
            raise SystemExit("arm %s needs exe and args (the model first), and may have env; got %s"
                             % (name, sorted(arm)))
        args = [str(a) for a in arm["args"]]
        taken = {"--host", "--port", "--request-log-jsonl"} & set(args)
        if taken:
            raise SystemExit("arm %s must not set %s: the tool sets it" % (name, ", ".join(sorted(taken))))
        exe = os.path.abspath(arm["exe"])
        if not os.path.exists(exe):
            raise SystemExit("arm %s: no executable %s" % (name, exe))
        arms[name] = {"exe": exe, "args": args, "env": {k: str(v) for k, v in (arm.get("env") or {}).items()}}
    arms["C"] = arms["A"]
    return arms


def load_workload(path):
    with open(path, encoding="utf-8") as f:
        work = json.load(f)
    if set(work) - {"requests", "loops", "warmup"}:
        raise SystemExit("%s: only requests, loops and warmup are known" % path)
    items = list(work.get("requests") or [])
    closed = set()
    for i, item in enumerate(items):
        group = item.get("group")
        if group is not None:
            if group in closed:
                raise SystemExit("group %r is not contiguous" % group)
            if i + 1 == len(items) or items[i + 1].get("group") != group:
                closed.add(group)
    for loop in work.get("loops") or []:
        if not isinstance(loop.get("clients"), int) or loop["clients"] < 1 or not loop.get("requests"):
            raise SystemExit("a loop needs clients (at least 1) and requests")
        items += loop["requests"]
    if not items:
        raise SystemExit("%s has no requests" % path)
    labels = [item.get("label") for item in items]
    if None in labels or len(set(labels)) != len(labels):
        raise SystemExit("every request needs its own label")
    for item in items:
        body = item.get("body") or {}
        if "messages" not in body:
            raise SystemExit("request %s has no chat body" % item["label"])
        if body.get("temperature") != 0 and "seed" not in body:
            raise SystemExit("request %s is sampled and has no seed" % item["label"])
    return work


# ---------------------------------------------------------------------------------------
# One start
# ---------------------------------------------------------------------------------------

def post(port, model_id, body, timeout):
    """One streamed chat request; returns the response id, which the request log also records."""
    body = dict(body, model=model_id, stream=True, stream_options={"include_usage": True})
    connection = http.client.HTTPConnection(runner.HOST, port, timeout=timeout)
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError("HTTP %d: %r" % (response.status, response.read()[:300]))
        response_id, done = None, False
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            frame = json.loads(payload)
            if frame.get("error"):
                raise RuntimeError("stream error: %s" % frame["error"])
            response_id = frame.get("id") or response_id
        if not done or response_id is None:
            raise RuntimeError("the stream ended early")
        return response_id
    finally:
        connection.close()


def at_once(callables):
    errors = []

    def guarded(call):
        try:
            call()
        except Exception as e:  # noqa: BLE001 - re-raised on the main thread
            errors.append(e)

    threads = [threading.Thread(target=guarded, args=(c,), daemon=True) for c in callables]
    for t in threads:
        t.start()
    for t in threads:
        while t.is_alive():   # a plain join cannot be interrupted on Windows
            t.join(0.2)
    if errors:
        raise errors[0]


def run_workload(work, send):
    """Sends the whole workload; `send(item)` sends one request."""
    items, i = work.get("requests") or [], 0
    while i < len(items):
        j = i + 1
        if items[i].get("group") is not None:
            while j < len(items) and items[j].get("group") == items[i]["group"]:
                j += 1
        if j == i + 1:
            send(items[i])
        else:
            at_once([lambda item=item: send(item) for item in items[i:j]])
        i = j
    for loop in work.get("loops") or []:
        left = collections.deque(loop["requests"])

        def client():
            while True:
                try:
                    item = left.popleft()
                except IndexError:
                    return
                send(item)

        at_once([client] * loop["clients"])


def request_metrics(records, ids):
    """{label: metrics} from the request log's records, `ids` being {response id: label}."""
    out = {}
    for record in records:
        response_id = (record.get("request") or {}).get("response_id")
        if response_id not in ids:
            continue
        if record.get("event") in ("request_error", "request_rejected"):
            raise RuntimeError("request %s failed in the server" % ids[response_id])
        if record.get("event") != "request_done":
            continue
        result, timing = record["result"], record["timings_seconds"]
        rounds = record["engine_timing"]["decode"]["rounds"]
        out[ids[response_id]] = {
            "rounds": rounds,
            "ms_round": 1000.0 * timing["decode"] / rounds if rounds else None,
            "tokens_round": result["completion_tokens"] / rounds if rounds else None,
            "ttft": timing["ttft"],
            "computed": result["computed_prefill_tokens"],
            "prompt": result["prompt_tokens"],
            "completion": result["completion_tokens"],
            # Whether two replies are one text (same_texts); None in a log without the ids.
            "text": hashlib.sha256(json.dumps(result["generated_token_ids"]).encode()).hexdigest()[:16]
            if result.get("generated_token_ids") is not None else None,
        }
    return out


def flatten(value, prefix=""):
    if not isinstance(value, dict):
        return {prefix: value}
    out = {}
    for key, item in value.items():
        out.update(flatten(item, prefix + "." + key if prefix else key))
    return out


def server_options(start):
    """The server_start fields that describe what was run, as dotted names."""
    kept = {k: start.get(k) or {} for k in ("server", "artifact", "engine", "environment")}
    skip = VOLATILE.union(AUTO_KV if kept["engine"].get("kv_capacity_mode") == "auto" else ())
    return {k: v for k, v in flatten(kept).items() if k not in skip}


class Sampler:
    """Other processes' CPU use and the GPU's state while the workload runs."""

    def __init__(self, machine, proc, uuid, interval):
        self.cpu, self.gpu, self.error = [], [], None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(machine, proc, uuid, interval), daemon=True)

    def _run(self, machine, proc, uuid, interval):
        try:
            while True:
                other = machine.other_cpu(proc, interval, self._stop)
                if other is not None:
                    self.cpu.append(other)
                state = machine.gpu(uuid)
                if state is not None:
                    self.gpu.append(state)
                if self._stop.is_set():
                    return
        except Exception as e:  # noqa: BLE001 - re-raised by finish()
            self.error = e

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(60)

    def finish(self):
        if self.error:
            raise self.error
        if not self.cpu or not self.gpu:
            raise RuntimeError("no CPU or GPU reading during the workload")
        loaded = [s for s in self.gpu if s["load"] >= LOADED_UTILIZATION]
        used = loaded or self.gpu
        clocks = {k: statistics.median(s[k] for s in used) for k in ("sm_mhz", "mem_mhz", "power_w")}
        clocks.update(samples=len(self.gpu), loaded_samples=len(loaded))
        cpu = {"mean": sum(self.cpu) / len(self.cpu), "max": max(self.cpu), "samples": list(self.cpu)}
        return cpu, clocks


def disturbed(samples, threshold):
    """Two samples in a row above the threshold (one, when there is only one): a lone spike passes."""
    if len(samples) == 1:
        return samples[0] > threshold
    return any(min(pair) > threshold for pair in zip(samples, samples[1:]))


def wait_quiet(machine, args):
    deadline = time.monotonic() + args.quiet_timeout
    while True:
        other = machine.other_cpu(None, args.quiet_window, threading.Event())
        if other is not None and other <= args.max_other_cpu:
            return
        if time.monotonic() >= deadline:
            raise SystemExit("other processes still use %.1f %% of the CPU after %.0f s; run the same command "
                             "again when the machine is quiet" % (other or 0.0, args.quiet_timeout))


SEED_STRIDE = 1000003


def body_of_block(body, block):
    """The request as block `block` sends it. With one seed for all blocks an arm repeats one text, and
    what its texts happen to accept looks like the build's own speed, with an interval that more starts
    only narrow (IC-D348). A greedy request has no seed: its text is one draw however many blocks run."""
    return dict(body, seed=body["seed"] + SEED_STRIDE * block) if "seed" in body else body


def one_start(machine, args, arm, work, directory, block):
    """A fresh server, the warm-up, the workload; returns the start's record."""
    os.makedirs(directory)
    request_log = os.path.join(directory, "request_log.jsonl")
    server = Server(machine, arm["exe"], arm["args"][0],
                    flag_pairs(arm["args"][1:]) + [("--host", runner.HOST), ("--port", str(args.port))],
                    request_log, os.path.join(directory, "serve.log"), arm["env"])
    wait_quiet(machine, args)
    ids, client_lock = {}, threading.Lock()
    try:
        server.start(args.load_timeout)
        start = runner.read_server_start(request_log)
        if start is None:
            raise RuntimeError("the server logged no server_start record")
        uuid = start["environment"]["gpu_uuid"]
        post(args.port, server.model_id, work.get("warmup") or {
            "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
            "temperature": 0, "max_tokens": 8}, args.request_timeout)

        def send(item):
            response_id = post(args.port, server.model_id, body_of_block(item["body"], block), args.request_timeout)
            with client_lock:
                ids[response_id] = item["label"]
                with open(os.path.join(directory, "client.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps({"label": item["label"], "response_id": response_id}) + "\n")

        with Sampler(machine, server.proc, uuid, args.sample_seconds) as sampler:
            began = time.perf_counter()
            run_workload(work, send)
            wall = time.perf_counter() - began
        cpu, clocks = sampler.finish()
        deadline = time.monotonic() + 30
        while True:   # the server may write a record just after it closed the stream
            requests = request_metrics(analyze.load_jsonl(request_log), ids)
            if len(requests) == len(ids):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("the request log holds %d of %d requests" % (len(requests), len(ids)))
            time.sleep(0.1)
    finally:
        if server.proc is not None:
            server.stop()   # returns once the process has exited
    return {"wall_seconds": wall, "requests": requests, "options": server_options(start),
            "expert_state": server.state_key,
            "calibration": {k: v for k, v in flatten(start).items() if "cpu" in k and "rate" in k},
            "kv_capacity": start["engine"].get("kv_capacity"),
            "cpu": cpu, "gpu": clocks,
            "status": "disturbed" if disturbed(cpu["samples"], args.max_other_cpu) else "ok"}


# ---------------------------------------------------------------------------------------
# Pooling and statistics
# ---------------------------------------------------------------------------------------

def differing(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def under(name, field):
    return name == field or name.startswith(field + ".")


def check_pooling(starts, expected):
    """Raises Refused unless the accepted starts may be pooled: every arm sent the same requests
    with the same prompts, on one GPU at one memory clock; C runs with A's options; B differs from A
    in the --expect-difference fields and in no other."""
    ok = [s for s in starts if s["status"] == "ok"]
    if not ok:
        return
    first = {}
    for s in ok:
        first.setdefault("B" if s["arm"] == "B" else "A", s)
    reference = ok[0]
    for s in ok:
        name = "block %d arm %s" % (s["block"], s["arm"])
        if set(s["requests"]) != set(reference["requests"]):
            raise Refused("%s matched other requests: %s" % (name, ", ".join(sorted(
                set(s["requests"]) ^ set(reference["requests"])))))
        prompts = [k for k in s["requests"] if s["requests"][k]["prompt"] != reference["requests"][k]["prompt"]]
        if prompts:
            raise Refused("%s: prompt token counts differ for %s" % (name, ", ".join(sorted(prompts))))
        if s["options"].get("environment.gpu_uuid") != reference["options"].get("environment.gpu_uuid"):
            raise Refused("%s ran on another GPU" % name)
        if abs(s["gpu"]["mem_mhz"] - reference["gpu"]["mem_mhz"]) > MEMORY_CLOCK_TOLERANCE_MHZ:
            raise Refused("%s: memory clock under load %.0f MHz, block %d arm %s had %.0f MHz"
                          % (name, s["gpu"]["mem_mhz"], reference["block"], reference["arm"],
                             reference["gpu"]["mem_mhz"]))
        same = first["B" if s["arm"] == "B" else "A"]
        changed = differing(s["options"], same["options"])
        if changed:
            raise Refused("%s: effective options differ from block %d arm %s: %s"
                          % (name, same["block"], same["arm"], ", ".join(changed)))
    if "A" in first and "B" in first:
        changed = differing(first["A"]["options"], first["B"]["options"])
        for field in expected:
            if not any(under(name, field) for name in changed):
                raise Refused("--expect-difference %s: the logs of A and B do not differ in it" % field)
        other = [name for name in changed if not any(under(name, field) for field in expected)]
        if other:
            raise Refused("A and B also differ in: %s (name each with --expect-difference if it is meant)"
                          % ", ".join(other))


def block_effect(base, other, metric):
    """log(other / base) of one block for one metric, or None."""
    a, b = base["requests"], other["requests"]
    if metric == "tok_s":
        rate = [sum(r["completion"] for r in s["requests"].values()) / s["wall_seconds"] for s in (base, other)]
        return math.log(rate[1] / rate[0])
    if metric == "computed":
        totals = [sum(r["computed"] for r in s.values()) for s in (a, b)]
        return math.log(totals[1] / totals[0]) if all(totals) else None
    total = weight_sum = 0.0
    for label in a:
        x, y = a[label][metric], b[label][metric]
        if not x or not y:
            continue
        # A per-round number weighs as much as the fewer rounds behind it.
        weight = 1.0 if metric == "ttft" else min(a[label]["rounds"], b[label]["rounds"])
        total += weight * math.log(y / x)
        weight_sum += weight
    return total / weight_sum if weight_sum else None


def interval(effects):
    """(mean, lo, hi) of the per-block effects: a percentile bootstrap over blocks, widened for a small
    number of blocks (Hesterberg's expanded percentile interval)."""
    n = len(effects)
    mean = sum(effects) / n
    if n < 2:
        return mean, None, None
    t = T975[n - 2] if n - 2 < len(T975) else 1.96 + 2.4 / (n - 1)
    tail = statistics.NormalDist().cdf(-math.sqrt(n / (n - 1)) * t)
    rng = random.Random(0)
    means = sorted(sum(rng.choices(effects, k=n)) / n for _ in range(RESAMPLES))
    return mean, analyze.pct(means, tail), analyze.pct(means, 1.0 - tail)


def verdict(better, change, control, blocks):
    if blocks < MIN_BLOCKS:
        return "not resolved (%d complete blocks, %d needed)" % (blocks, MIN_BLOCKS)
    mean, lo, hi = change
    _, control_lo, control_hi = control
    if control_lo > 0 or control_hi < 0:
        return "not resolved (the control differs from A)"
    if (control_hi - control_lo) / 2 > abs(mean):
        return "not resolved (the control's spread is wider than the effect)"
    if lo <= 0 <= hi:
        return "not resolved (B's interval includes zero)"
    return "B is %s by %.2f %%" % ("better" if mean * better > 0 else "worse", abs(math.expm1(mean)) * 100)


def same_texts(complete, arm):
    """(replies of `arm` with the text A wrote for that request in that block, replies compared)."""
    pairs = [(block["A"]["requests"][label].get("text"), block[arm]["requests"][label].get("text"))
             for block in complete for label in block["A"]["requests"]]
    known = [(a, b) for a, b in pairs if a is not None and b is not None]
    return sum(a == b for a, b in known), len(known)


def greedy_labels(work):
    items = list(work.get("requests") or []) + [r for loop in work.get("loops") or [] for r in loop["requests"]]
    return [item["label"] for item in items if "seed" not in item["body"]]


def compare(starts, greedy=()):
    """Every metric's B and C against A over the blocks that have an accepted start of each arm. `greedy`:
    the requests whose text every block repeats, with which tokens a second gets no verdict."""
    blocks = collections.defaultdict(dict)
    for s in starts:
        if s["status"] == "ok":
            blocks[s["block"]][s["arm"]] = s
    complete = [blocks[b] for b in sorted(blocks) if len(blocks[b]) == len(ARMS)]
    out = []
    for key, name, better in METRICS:
        effects = {}
        for arm in ("B", "C"):
            values = [block_effect(block["A"], block[arm], key) for block in complete]
            effects[arm] = [v for v in values if v is not None]
        row = {"metric": key, "name": name, "blocks": min(len(v) for v in effects.values())}
        for arm, values in effects.items():
            row[arm] = interval(values) if values else None
        if better:
            row["verdict"] = verdict(better, row["B"], row["C"], row["blocks"])
            if key == "tok_s" and greedy and same_texts(complete, "B") != same_texts(complete, "C"):
                row["verdict"] = ("no verdict: B writes other texts than A, and %d greedy requests repeat theirs in "
                                  "every block, so more blocks are no more texts" % len(greedy))
        out.append(row)
    return {"complete_blocks": len(complete), "metrics": out,
            "same_texts": {arm: same_texts(complete, arm) for arm in ("B", "C")}}


# ---------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------

def write_atomic(path, text):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def percent(value):
    if not value:
        return "n/a"
    mean, lo, hi = [None if v is None else 100 * math.expm1(v) for v in value]
    return "%+.2f %%" % mean if lo is None else "%+.2f %% [%+.2f, %+.2f]" % (mean, lo, hi)


def write_report(out, config, starts, refused):
    result = None if refused else compare(starts, config.get("greedy", ()))
    lines = ["# Served A/B", "", VERDICT_RULE, ""]
    for name, arm in config["arms"].items():
        lines.append("- %s: `%s %s`%s" % (name, arm["exe"], " ".join(arm["args"]),
                                          " env %s" % arm["env"] if arm["env"] else ""))
    lines += ["- C: a second run of A", ""]
    if refused:
        lines += ["**Refused to pool: %s**" % refused, ""]
    else:
        lines += ["Complete blocks: %d of %d." % (result["complete_blocks"], config["starts"]),
                  "Changes are against A, with 95 % intervals over blocks. For times, below zero is faster.", "",
                  "| metric | B against A | C against A | verdict |", "|---|---|---|---|"]
        texts = result["same_texts"]
        if texts["B"][1]:
            lines[-2:-2] = ["Replies with A's text: B %d of %d, C %d of %d." % (*texts["B"], *texts["C"]), ""]
        for row in result["metrics"]:
            lines.append("| %s | %s | %s | %s |" % (row["name"], percent(row["B"]), percent(row["C"]),
                                                  row.get("verdict", "no verdict: follows the text or the cache")))
    lines += ["", "## Starts", "",
              "| block | arm | status | ms a round (median) | tokens a round (median) | output tok/s | other CPU mean / max % "
              "| core MHz | memory MHz | power W | KV capacity |", "|" + "---|" * 11]
    for s in starts:
        if "requests" not in s:
            lines.append("| %d | %s | %s: %s |" % (s["block"], s["arm"], s["status"], s["error"]) + " |" * 8)
            continue
        requests = s["requests"].values()
        medians = [analyze.median([r[k] for r in requests]) for k in ("ms_round", "tokens_round")]
        lines.append("| %d | %s | %s | %s | %s | %.1f | %.1f / %.1f | %.0f | %.0f | %.0f | %s |" % (
            s["block"], s["arm"], s["status"], *["n/a" if m is None else "%.3f" % m for m in medians],
            sum(r["completion"] for r in requests) / s["wall_seconds"], s["cpu"]["mean"], s["cpu"]["max"],
            s["gpu"]["sm_mhz"], s["gpu"]["mem_mhz"], s["gpu"]["power_w"], s["kv_capacity"]))
    write_atomic(os.path.join(out, "report.md"), "\n".join(lines) + "\n")
    write_atomic(os.path.join(out, "summary.json"), json.dumps(
        {"config": config, "verdict_rule": VERDICT_RULE, "refused": refused, "comparison": result,
         "starts": starts}, indent=1))
    return result


# ---------------------------------------------------------------------------------------
# Locks
# ---------------------------------------------------------------------------------------

class Locks:
    """Lock files taken all or none, created exclusively; only our own are removed."""

    def __init__(self, paths):
        self.paths = [p for p in paths if os.path.realpath(p) != str(gpu_session.lock_path())]
        self.gpu = contextlib.ExitStack()
        self.text = "owner=serve_ab pid=%d token=%08x" % (os.getpid(), random.getrandbits(32))

    def acquire(self, wait_seconds):
        """Waits up to `wait_seconds` (None: without limit) for every lock."""
        deadline = None if wait_seconds is None else time.monotonic() + wait_seconds
        while True:
            busy = self._try()
            if busy is None:
                try:
                    self.gpu.enter_context(gpu_session.session(timeout=0))
                    return
                except TimeoutError:
                    self.release()
                    busy = gpu_session.lock_path()
            if deadline is not None and time.monotonic() >= deadline:
                raise SystemExit("lock is held: %s" % busy)
            time.sleep(LOCK_POLL_S)

    def _try(self):
        for path in self.paths:
            try:
                with open(path, "x", encoding="utf-8") as f:
                    f.write(self.text)
            except (FileExistsError, PermissionError):   # PermissionError: its holder is deleting it
                self.release()
                return path
        return None

    def release(self):
        self.gpu.close()
        for path in self.paths:
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    ours = f.read() == self.text
                if ours:
                    os.remove(path)
            except OSError:
                pass


# ---------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------

def block_order(block):
    return ARMS if block % 2 == 1 else ARMS[::-1]


def run(args, machine, config, arms, work):
    runs_path = os.path.join(args.out, "runs.jsonl")
    starts = analyze.load_jsonl(runs_path)
    locks = Locks(args.lock)

    def check():
        try:
            check_pooling(starts, args.expect_difference)
        except Refused as e:
            write_report(args.out, config, starts, str(e))
            raise SystemExit("refused to pool: %s" % e)

    def done(block, arm):
        return any(s["block"] == block and s["arm"] == arm and s["status"] == "ok" for s in starts)

    check()
    try:
        locks.acquire(None if args.lock_wait is None else args.lock_wait * 60)
        ran_block = False
        for block in range(1, args.starts + 1):
            missing = [a for a in block_order(block) if not done(block, a)]
            if not missing:
                continue
            if ran_block and args.yield_seconds is not None:
                locks.release()
                time.sleep(args.yield_seconds)
                locks.acquire(None)
            ran_block = True
            for arm in missing:
                for retry in range(args.retries + 1):
                    attempt = 1
                    name = "%d-%s" % (block, arm)
                    while os.path.exists(os.path.join(args.out, name)):
                        attempt += 1
                        name = "%d-%s.%d" % (block, arm, attempt)
                    runner.log("=== block %d arm %s (%s)" % (block, arm, name))
                    record = {"block": block, "arm": arm, "dir": name}
                    try:
                        record.update(one_start(machine, args, arms[arm], work, os.path.join(args.out, name), block))
                    except Exception as e:  # noqa: BLE001 - recorded, then the run stops
                        record.update(status="failed", error="%s: %s" % (type(e).__name__, e))
                    starts.append(record)
                    write_atomic(runs_path, "".join(json.dumps(s) + "\n" for s in starts))
                    if record["status"] == "failed":
                        write_report(args.out, config, starts, None)
                        raise SystemExit("start %s failed: %s" % (name, record["error"]))
                    if record["status"] == "ok":
                        break
                    runner.log("start %s was disturbed by other processes" % name)
                else:
                    write_report(args.out, config, starts, None)
                    raise SystemExit("block %d arm %s was disturbed %d times; run the same command again when the "
                                     "machine is quiet" % (block, arm, args.retries + 1))
                check()
    finally:
        locks.release()
    return write_report(args.out, config, starts, None)


def main(argv=None, machine=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", required=True, help="JSON file with the arms A and B")
    ap.add_argument("--workload", required=True, help="JSON file of requests")
    ap.add_argument("--out", required=True, help="run directory; the same command resumes it")
    ap.add_argument("--starts", type=int, default=8, help="blocks: starts of each arm (default 8)")
    ap.add_argument("--expect-difference", action="append", default=[], metavar="FIELD",
                    help="a server_start field in which B must differ from A, such as engine.max_concurrency")
    ap.add_argument("--lock", action="append", default=[], metavar="FILE", help="held for the run")
    ap.add_argument("--lock-wait", type=float, metavar="MINUTES", help="0 exits if a lock is held (default: wait)")
    ap.add_argument("--yield-seconds", type=float, help="release the locks this long between blocks")
    ap.add_argument("--max-other-cpu", type=float, default=5.0, help="percent of the machine (default 5)")
    ap.add_argument("--quiet-timeout", type=float, default=900.0)
    ap.add_argument("--quiet-window", type=float, default=3.0)
    ap.add_argument("--sample-seconds", type=float, default=2.0)
    ap.add_argument("--retries", type=int, default=2, help="repeats of a disturbed start (default 2)")
    ap.add_argument("--port", type=int, default=runner.PORT)
    ap.add_argument("--load-timeout", type=float, default=600.0)
    ap.add_argument("--request-timeout", type=float, default=float(runner.REQUEST_TIMEOUT_S))
    args = ap.parse_args(argv)
    if args.starts < 1 or args.retries < 0:
        raise SystemExit("--starts must be at least 1 and --retries at least 0")
    args.out = os.path.abspath(args.out)
    arms, work = load_arms(args.arms), load_workload(args.workload)
    exes = {name: os.stat(arms[name]["exe"]) for name in ("A", "B")}
    config = {"expert_state_reset": runner.EXPERT_STATE_RESET, "expert_snapshot_version": 2,
              "greedy": greedy_labels(work), "arms": {name: arms[name] for name in ("A", "B")},
              "executables": {name: [s.st_size, s.st_mtime_ns] for name, s in exes.items()},
              "workload": work, "starts": args.starts, "expect_difference": args.expect_difference,
              "max_other_cpu": args.max_other_cpu}
    os.makedirs(args.out, exist_ok=True)
    config_path = os.path.join(args.out, "config.json")
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            kept = json.load(f)
        changed = differing(kept, config)
        if changed:
            raise SystemExit("%s holds a run with another configuration (%s); use a new --out"
                             % (args.out, ", ".join(changed)))
    else:
        write_atomic(config_path, json.dumps(config, indent=1))
    state_path = os.path.join(args.out, "expert_state.json")
    runner._expert_state_snapshots.clear()
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as f:
            snapshots = json.load(f)
        for entry in snapshots.values():
            runner._initial_files(Path(args.out), entry)
        runner._expert_state_snapshots.update(snapshots)
    for prior in analyze.load_jsonl(os.path.join(args.out, "runs.jsonl")):
        if prior.get("expert_state") is not None and prior["expert_state"] not in runner._expert_state_snapshots:
            raise SystemExit("missing initial expert-state snapshot for " + prior["expert_state"])
    saved = runner.PORT, runner.STATE_DIR
    runner.PORT, runner.STATE_DIR = args.port, args.out
    try:
        result = run(args, machine or Machine(), config, arms, work)
    finally:
        runner.PORT, runner.STATE_DIR = saved
    print(VERDICT_RULE)
    for row in result["metrics"]:
        print("%-24s B %s | C %s | %s" % (row["name"], percent(row["B"]), percent(row["C"]),
                                          row.get("verdict", "no verdict")))


if __name__ == "__main__":
    main()
