"""Cross-process digest check of the reproducible route (candidates WD-02; FlashInfer #8567's method).

The route promises a request the same output whatever else the process did (docs/cli.md, --reproducible). The
in-process real tests compare requests inside one Engine; this tool compares two processes whose launch-time state
differs. It starts infernix-serve twice on one artifact with --reproducible and a request log, each with its own
launch arguments (A, B), sends the same requests to both, and compares the SHA-256 digest of every request's
committed output token ids (request_done.result.generated_token_ids of --request-log-jsonl). Process B first serves
other requests (--b-warmup), so its prefix cache, captured graphs, expert placement and learned draft policies
differ, and B may also run with fewer expert frames (--vram-headroom-mib), another RAM tier, another expert state
and its requests at once (--b-concurrent, which needs --max-concurrency in B's arguments and two or more compared
requests; they are released together, and the run fails unless B's own log shows two of them in flight at once).
A process counts as started only once its own request log holds its `server_start` record for its port. Each process gets its
own copy of --expert-state (or `off`; --b-cold: B always `off`), so no sidecar of the artifact is written; an Inkling 2
artifact, whose experts stay in VRAM, and a Muse Glimmer one, which has none, get none (infernix-serve refuses the option there).

Two builds: --b-serve gives process B another infernix-serve (an engine-wide refactor, build flag or toolchain change
against the build before it), with the same --a/--b arguments or none. --route lossless runs both processes on the
lossless route instead (--lossless; its bits never change between builds), reproducible (default) on --reproducible
(its bits may change between engine versions, so a difference there is a finding to explain, not by itself a defect),
both on each in turn. --models FILE compares several artifacts in one run, each in <out>/<label>/<route>: a JSON list
of {"label": str, "model": str, "args": [str, ...]}, args (optional) both processes' arguments for that artifact,
one list item per argument. --a and --b are repeatable, one argument each (--a=--draft-model --a "E:/My Models/d.ninfer").

A saved baseline: --record FILE runs process A alone and writes its digests, --against FILE runs process A alone, of a later
build, and compares it with them. Only for --route lossless, whose bits no build may change, or to explain a difference on
--reproducible. The file names what they were made from (the requests' digest, the arguments, the artifact id and part sizes,
and the full content digests of the selected adapters and their configurations):
against another set it is refused, not compared. An artifact or route it does not hold is a failure to run.

Before anything starts, a run whose request log, server output, expert-state copy or --record file is a file the check
reads (or another of these) is refused; an earlier run's own logs are replaced.

Requests file: a JSON list of {"label": str, "body": {...}}, each body an OpenAI Chat Completions request (give
sampled requests a "seed"); "stream" is forced off and "model" set to the server's own id (GET /v1/models). Exit
status: 0 when every digest matches, 1 on a difference (in any run), else 2 on a failure to run.

python3.11 -I tools/reproducible_digest.py --serve <infernix-serve> [--record FILE | --against FILE] (--model <artifact> | --models <file.json>)
    --requests <file.json> --out <dir> [--a=ARG ...] [--b=ARG ...] [--b-serve <infernix-serve>]
    [--route reproducible|lossless|both] [--b-warmup <file.json>] [--b-concurrent] [--expert-state FILE] [--b-cold]
    [--port 18431] [--timeout 1800]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

sys.path.append(str(Path(__file__).resolve().parents[1]))  # the repository root (a -I run adds no script directory)
from tools import gpu_session, serve_process  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402
from tools.file_set import refuse_collisions  # noqa: E402


def read_requests(path: Path) -> list[dict]:
    requests = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(requests, list) or not requests:
        raise ValueError(f"{path}: expected a non-empty JSON list")
    labels = set()
    for item in requests:
        if not isinstance(item, dict) or not isinstance(item.get("label"), str) or not isinstance(item.get("body"), dict):
            raise ValueError(f"{path}: every request needs a string label and an object body")
        label = item["label"]
        # The label travels as the X-Infernix-Request-Label header and comes back in the request log: a blank one
        # is logged as null, and spaces around one are trimmed from the header, so neither could be found again.
        if not label or label != label.strip() or not (label.isascii() and label.isprintable()):
            raise ValueError(f"{path}: label {label!r} must be non-blank printable ASCII without outer spaces")
        if label in labels:
            raise ValueError(f"{path}: label {label!r} repeats")
        labels.add(label)
    return requests


# Termination modes of a request that ran to a result (request_events.h finish_reason_name); a cancelled request's
# partial tokens are no verified output.
FINISHED = ("output_limit", "context_capacity", "stop_token", "stop_string")
# What this tool sets itself on every process: a further argument must not override it.
OWNED_OPTIONS = ("--port", "--host", "--request-log-jsonl", "--request-log-max-mib", "--request-log-keep",
                 "--reproducible", "--lossless", "--expert-state")


def check_owned_options(extra: Sequence[str]) -> None:
    for token in extra:
        if token.split("=", 1)[0] in OWNED_OPTIONS:
            raise ValueError(f"{token}: the digest check sets this itself (the port, the request log and its rotation, "
                             "the route and the expert state), so a further argument may not override it")


def prefix_hits_from_log(path: Path, labels: list[str]) -> dict[str, int]:
    """Each label's prompt tokens restored from the prefix cache (request_done.result.prefix_cache_hit_tokens): what
    says whether a warm-up actually gave a compared request a warm prefix (RX-1402)."""
    out: dict[str, int] = {}
    wanted = set(labels)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        label = (record.get("request") or {}).get("label")
        if record.get("event") == "request_done" and label in wanted:
            hits = (record.get("result") or {}).get("prefix_cache_hit_tokens", 0)
            out[label] = hits if type(hits) is int and hits >= 0 else 0
    return out


def digests_from_log(path: Path, labels: list[str]) -> dict[str, tuple[str, int, str]]:
    """Each label's (SHA-256 of its generated token ids, token count, finish reason), from one server's request
    log. A label must finish exactly once."""
    out: dict[str, tuple[str, int, str]] = {}
    wanted = set(labels)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        label = (record.get("request") or {}).get("label")
        if record.get("event") == "request_done" and label in wanted:
            ids = (record.get("result") or {}).get("generated_token_ids")
            if not isinstance(ids, list):
                raise ValueError(f"{path}: request {label!r} has no generated_token_ids")
            if not all(type(token) is int and 0 <= token < 1 << 31 for token in ids):
                raise ValueError(f"{path}: request {label!r}: generated_token_ids are not non-negative token ids")
            reason = (record.get("result") or {}).get("finish_reason")
            if reason not in FINISHED:
                raise ValueError(f"{path}: request {label!r} did not finish normally (finish_reason {reason!r})")
            if label in out:
                raise ValueError(f"{path}: request {label!r} finished twice")
            payload = json.dumps(ids, separators=(",", ":")).encode()
            out[label] = (hashlib.sha256(payload).hexdigest(), len(ids), reason)
    missing = [label for label in labels if label not in out]
    if missing:
        raise ValueError(f"{path}: no request_done for {missing}")
    return out


def compare(a: dict[str, tuple[str, int, str]], b: dict[str, tuple[str, int, str]], labels: list[str]) -> list[str]:
    """The labels whose digests or finish reasons differ."""
    return [label for label in labels if (a[label][0], a[label][2]) != (b[label][0], b[label][2])]


def served_model(port: int) -> str:
    """The server's public model id (the requests' "model" is replaced by it)."""
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as response:
        payload = json.loads(response.read())
    try:
        return str(payload["data"][0]["id"])
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"GET /v1/models on port {port} names no model ({error!r})") from error


def require_free(port: int) -> None:
    """Refuses a port something already listens on: its /health would answer for the process started here, and
    the compared requests would reach that server."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"port {port} is in use: give --port a pair of free ports")


def post(port: int, item: dict, timeout: float, model: str) -> None:
    body = dict(item["body"])
    body["stream"] = False
    body["model"] = model
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "X-Infernix-Request-Label": item["label"]})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"{item['label']}: HTTP {response.status}")
        response.read()


def child_started(log: Path, port: int) -> bool:
    """Whether the process this tool launched has written its `server_start` record, naming `port`, to its own request
    log (the file was removed before the launch, and only that child writes to it): a different listener that took the
    port in the meantime cannot produce it, so a healthy answer after it is the child's (RX-815)."""
    try:
        text = log.read_text(encoding="utf-8")
    except OSError:
        return False
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except ValueError:  # a line still being written
            continue
        if isinstance(record, dict) and record.get("event") == "server_start":
            server = record.get("server")
            if isinstance(server, dict) and server.get("port") == port:
                return True
    return False


def wait_ready(port: int, process: subprocess.Popen, timeout: float, log: Path) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"infernix-serve exited with {process.returncode} before it was ready")
        if child_started(log, port):  # before any /health answer is believed
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
        time.sleep(2)
    raise RuntimeError("infernix-serve was not ready in time")


def post_at_once(port: int, items: list[dict], timeout: float, model: str) -> None:
    """Sends every item from its own thread, released together once all threads are running (a pool starts its workers
    as work arrives, so a short request could otherwise finish before the next one was sent)."""
    release = threading.Barrier(len(items))

    def send(item: dict) -> None:
        release.wait(timeout=60)
        post(port, item, timeout, model)

    with concurrent.futures.ThreadPoolExecutor(len(items)) as pool:
        for future in [pool.submit(send, item) for item in items]:
            future.result()


def overlapped(path: Path, labels: list[str]) -> bool:
    """Whether the server's own log shows two of the labelled requests in flight together (request_start to
    request_done of one reaching into another's): what says the concurrent case was exercised (RX-814)."""
    starts: dict[str, int] = {}
    ends: dict[str, int] = {}
    wanted = set(labels)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        label = (record.get("request") or {}).get("label")
        stamp = record.get("timestamp_unix_ms")
        if label not in wanted or type(stamp) is not int:
            continue
        if record.get("event") == "request_start":
            starts[label] = stamp
        elif record.get("event") == "request_done":
            ends[label] = stamp
    spans = [(starts[label], ends[label]) for label in labels if label in starts and label in ends]
    return any(a[0] < b[1] and b[0] < a[1] for i, a in enumerate(spans) for b in spans[i + 1:])


def takes_expert_state(model: str) -> bool:
    """Whether infernix-serve takes --expert-state for the artifact: Inkling 2 keeps its experts in VRAM, Muse Glimmer
    has none, and both refuse it (read from the entry's directory, not its payload)."""
    with Artifact(model) as artifact:
        config = artifact.directory.components.get("text", {}).get("config", {})
    return config.get("architectures") not in (["Inkling2LoopForCausalLM"], ["MuseGlimmerForConditionalGeneration"])


def serve_argv(serve: str, model: str, route: str, port: int, log: Path, state: str | None,
               extra: Sequence[str]) -> list[str]:
    """One process's command line: the route's flag, the request log, the expert state (None: none), then its own
    arguments, one list item per argument (a path with spaces stays one)."""
    return [serve, model, f"--{route}", "--port", str(port), "--request-log-jsonl", str(log),
            *(["--expert-state", state] if state is not None else []), *extra]


def read_models(path: Path) -> list[dict]:
    """--models: a JSON list of {"label": str, "model": str, "args": [str, ...]}, args (optional) both processes'
    further infernix-serve arguments for that artifact (an n-gram volume, a drafter), one argument per item."""
    models = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(models, list) or not models:
        raise ValueError(f"{path}: expected a non-empty JSON list")
    labels = set()
    for item in models:
        if (not isinstance(item, dict) or not isinstance(item.get("label"), str) or not item["label"]
                or not isinstance(item.get("model"), str)
                or not isinstance(item.get("args", []), list)
                or not all(isinstance(token, str) for token in item.get("args", []))):
            raise ValueError(f"{path}: every model needs a label and a model path (args, if given, a list of strings)")
        # The label names the run's directory under --out: one safe path component, distinct from the others even
        # where the file system ignores case (Windows), or two runs would share logs.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", item["label"]) or item["label"].endswith("."):
            raise ValueError(f"{path}: model label {item['label']!r} must be letters, digits, '.', '_' or '-' "
                             "(it names a directory)")
        if item["label"].casefold() in labels:
            raise ValueError(f"{path}: label {item['label']!r} repeats (labels differing only in case name one "
                             "directory)")
        labels.add(item["label"].casefold())
    return models


def run_process(tag: str, args: argparse.Namespace, out: Path, model: str, route: str, serve: str,
                extra: Sequence[str], port: int, warmup: list[dict], requests: list[dict], at_once: bool, cold: bool) -> Path:
    log = out / f"{tag}.jsonl"
    log.unlink(missing_ok=True)
    state = "off" if takes_expert_state(model) else None
    if args.expert_state and not cold and state is not None:
        state = str(out / f"{tag}.expert-state")
        shutil.copyfile(args.expert_state, state)
    argv = serve_argv(serve, model, route, port, log, state, extra)
    require_free(port)
    with open(out / f"{tag}.serve.log", "w", encoding="utf-8") as stream:
        process = serve_process.start(argv, stdout=stream, stderr=subprocess.STDOUT)
        try:
            wait_ready(port, process, args.timeout, log)
            model = served_model(port)
            for item in warmup:
                post(port, item, args.timeout, model)
            if at_once:
                post_at_once(port, requests, args.timeout, model)
            else:
                for item in requests:
                    post(port, item, args.timeout, model)
        finally:
            serve_process.stop(process, timeout=120, log=log, require_clean=True)
    return log


def run_directory(args: argparse.Namespace, models: list[dict], routes: Sequence[str], label: str, route: str) -> Path:
    """One run alone writes into --out; several each into <out>/<label>/<route>."""
    return Path(args.out) if len(models) * len(routes) == 1 else Path(args.out, label or "model", route)


def artifact_paths(path: Path) -> list[Path]:
    """Account for the entire declared set before opening any output, even a part not yet read."""
    if not path.exists():
        return [path]
    with Artifact(path) as opened:
        return [path, *(path.parent / f.path for f in opened.directory.files[1:])]


def adapter_files(flag: str, path: Path) -> tuple[Path, Path]:
    if flag == "--loop-adapter":
        if path.is_dir():
            files = [f for f in path.iterdir() if f.is_file() and f.name.startswith("ckpt_") and f.suffix == ".safetensors"]
            if len(files) != 1:
                raise ValueError(f"{path}: expected a single ckpt_*.safetensors")
            path = files[0]
        return path, path.with_suffix(".json")
    weights = path / "adapter_model.safetensors" if path.is_dir() else path
    return weights, weights.parent / "adapter_config.json"


def argument_inputs(extra: Sequence[str]):
    """Yield (option or literal, files). A bound pair is one option for both collision and identity checks."""
    args = iter(extra)
    for token in args:
        flag, equals, value = token.partition("=")
        if flag in ("--lora", "--dynamic-lora", "--loop-adapter", "--draft-model"):
            if not equals:
                value = next(args, "")
            if not value:
                raise ValueError(f"{flag} needs a path")
            path = Path(value)
            yield flag, artifact_paths(path) if flag == "--draft-model" else adapter_files(flag, path)
        else:
            path = Path(value if equals and token.startswith("--") else token)
            if not str(path).startswith("--") and path.is_file():
                yield flag if equals and token.startswith("--") else "", [path]
            else:
                yield token, []


def check_destinations(args: argparse.Namespace, models: list[dict], routes: Sequence[str]) -> None:
    """Refuses, before any process starts, a file some run would remove or write (its request log, server output and
    expert-state copy, and --record) that is a file the check reads, or another such file."""
    outputs: list[tuple[str, Path]] = [("--record", args.record)] if args.record else []
    for entry in models:
        for route in routes:
            out = run_directory(args, models, routes, entry["label"], route)
            for tag in ("a",) if args.record or args.against else ("a", "b"):
                outputs.append((f"process {tag}'s request log", out / f"{tag}.jsonl"))
                outputs.append((f"process {tag}'s server output", out / f"{tag}.serve.log"))
                if args.expert_state and not (tag == "b" and args.b_cold):
                    outputs.append((f"process {tag}'s expert state", out / f"{tag}.expert-state"))
    named = [("--serve", args.serve), ("--b-serve", args.b_serve), ("--requests", args.requests),
             ("--b-warmup", args.b_warmup), ("--against", args.against), ("--expert-state", args.expert_state),
             ("--models", args.models)]
    for entry in models:
        named.extend(("the artifact", path) for path in artifact_paths(Path(entry["model"])))
        for extra in (args.a, args.b):
            for flag, files in argument_inputs([*entry.get("args", []), *extra]):
                named.extend((flag or "the argument", path) for path in files)
    refuse_collisions(outputs, [(role, Path(path)) for role, path in named if path])


def file_identity(path: Path) -> list:
    """A loose companion can change in the middle, including a large PEFT weights file."""
    with path.open("rb") as stream:
        return [path.name, hashlib.file_digest(stream, "sha256").hexdigest()]


def baseline_key(entry: dict, route: str, extra: Sequence[str]) -> dict:
    """What a saved run's digests depend on besides the requests and the build. Paths are left out: an artifact may move. Its id tells
    it from another of the same sizes."""
    with Artifact(entry["model"]) as artifact:
        content = [artifact.artifact_id.hex(), [file.payload_bytes for file in artifact.directory.files], len(artifact.directory.objects)]
    arguments = []
    for flag, files in argument_inputs(extra):
        if flag == "--draft-model":
            with Artifact(files[0]) as draft:
                arguments.append([flag, draft.artifact_id.hex(), [file.payload_bytes for file in draft.directory.files]])
        elif files:
            arguments.append([flag, *map(file_identity, files)])
        else:
            arguments.append(flag)
    return {"route": route, "artifact": content, "args": arguments}


def read_baseline(path: Path, requests: str) -> dict:
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("kind") != "infernix_digest_baseline" or not isinstance(saved.get("runs"), dict):
        raise ValueError(f"{path}: not a baseline of this tool (--record)")
    if saved.get("requests_sha256") != requests:
        raise ValueError(f"{path}: recorded with another requests file")
    return saved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--serve", required=True, help="the infernix-serve executable")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", help="the artifact (its first part)")
    which.add_argument("--models", type=Path, help="artifacts compared in turn (JSON list of label, model, args)")
    ap.add_argument("--requests", required=True, type=Path, help="the compared requests (JSON list)")
    ap.add_argument("--out", required=True, help="an existing directory for the logs")
    ap.add_argument("--a", action="append", default=[], metavar="ARG",
                    help="one further infernix-serve argument of process A; repeat it (--a=--flag --a VALUE)")
    ap.add_argument("--b", action="append", default=[], metavar="ARG",
                    help="one further infernix-serve argument of process B; repeat it (--b=--flag --b VALUE)")
    ap.add_argument("--b-serve", help="process B's infernix-serve (another build); default --serve")
    ap.add_argument("--route", choices=("reproducible", "lossless", "both"), default="reproducible",
                    help="the route both processes run on (both: each artifact on each route)")
    ap.add_argument("--b-warmup", type=Path, help="requests process B serves first (JSON list)")
    ap.add_argument("--b-require-warm-prefix", action="store_true",
                    help="fail a run in which a compared request of B restored no prefix from the cache (with "
                         "--b-warmup: the warm-prefix case was not exercised)")
    ap.add_argument("--b-concurrent", action="store_true", help="B sends the compared requests at once")
    ap.add_argument("--expert-state", help="a state file each process starts from (a copy); default off")
    ap.add_argument("--b-cold", action="store_true", help="process B starts without the expert state")
    saved = ap.add_mutually_exclusive_group()
    saved.add_argument("--record", type=Path, metavar="FILE", help="run process A alone and save its digests")
    saved.add_argument("--against", type=Path, metavar="FILE", help="run process A alone and compare it with saved digests")
    ap.add_argument("--port", type=int, default=18431,
                    help="the first of two ports, this and the next (never 8080 or 8081, the servers' own)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="seconds for start-up and each request")
    args = ap.parse_args()
    if {args.port, args.port + 1} & {8080, 8081}:
        ap.error("--port must leave 8080 and 8081 alone (the tool uses --port and --port + 1)")
    alone = args.record or args.against
    if alone and (args.b or args.b_serve or args.b_warmup or args.b_concurrent or args.b_cold):
        ap.error("--record and --against run process A alone: no --b option applies")
    if args.b_require_warm_prefix and not args.b_warmup:
        ap.error("--b-require-warm-prefix needs --b-warmup (the requests that warm B's prefix cache)")
    try:
        requests = read_requests(args.requests)
        if args.b_concurrent and len(requests) < 2:
            raise ValueError("--b-concurrent needs at least two compared requests to overlap")
        warmup = read_requests(args.b_warmup) if args.b_warmup else []
        labels = [item["label"] for item in requests]
        if set(labels) & {item["label"] for item in warmup}:
            raise ValueError("a warm-up label repeats a compared label")
        models = read_models(args.models) if args.models else [{"label": "", "model": args.model}]
        for entry in models:
            for extra in (args.a, args.b, entry.get("args", [])):
                check_owned_options(extra)
        sent = hashlib.sha256(args.requests.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        baseline = read_baseline(args.against, sent) if args.against else {}
        if args.record and args.record.exists():
            raise ValueError(f"{args.record}: exists already (a baseline is not written over)")
        routes = ("reproducible", "lossless") if args.route == "both" else (args.route,)
        check_destinations(args, models, routes)
    except (OSError, ValueError) as error:
        print(f"reproducible_digest: {error}", file=sys.stderr)
        return 2
    with gpu_session.session():
        return compare_runs(args, alone, requests, warmup, models, sent, baseline, routes)


def compare_runs(args, alone, requests, warmup, models, sent, baseline, routes) -> int:
    labels = [item["label"] for item in requests]
    differed, failed = [], []
    recorded: dict[str, dict] = {}
    for entry in models:
        for route in routes:
            title = " ".join(part for part in (entry["label"], route) if part)
            out = run_directory(args, models, routes, entry["label"], route)
            both = entry.get("args", [])
            try:
                out.mkdir(parents=True, exist_ok=True)
                if alone:
                    key = baseline_key(entry, route, [*both, *args.a])
                    kept = baseline.get("runs", {}).get(title)
                    if args.against and (kept is None or kept["key"] != key):
                        raise ValueError("the baseline holds no such run" if kept is None else
                                         f"the baseline is of {kept['key']}, this run of {key}")
                log_a = run_process("a", args, out, entry["model"], route, args.serve, [*both, *args.a], args.port,
                                    [], requests, False, False)
                if alone:
                    now = digests_from_log(log_a, labels)
                    recorded[title] = {"key": key, "digests": {label: list(now[label]) for label in labels}}
                    if args.against:
                        before = {label: tuple(kept["digests"][label]) for label in labels}
                        changed = compare(before, now, labels)
                        differed += [title] if changed else []
                        for label in labels:
                            print(f"{title}  {label:24s} {before[label][1]:5d} / {now[label][1]:5d} tokens  {before[label][0][:16]}  "
                                  f"{now[label][0][:16]}  {'DIFFERENT' if label in changed else 'same'}")
                    print(f"{title}: {len(labels) - len(changed)} of {len(labels)} requests as saved" if args.against else
                          f"{title}: {len(labels)} digests")
                    continue
                log_b = run_process("b", args, out, entry["model"], route, args.b_serve or args.serve,
                                    [*both, *args.b], args.port + 1, warmup, requests, args.b_concurrent, args.b_cold)
                a = digests_from_log(log_a, labels)
                b = digests_from_log(log_b, labels)
                b_hits = prefix_hits_from_log(log_b, labels)
                b_overlapped = overlapped(log_b, labels) if args.b_concurrent else True
            except (OSError, ValueError, RuntimeError) as error:
                print(f"reproducible_digest: {title or 'run'}: {error}", file=sys.stderr)
                failed.append(title)
                continue
            differ = compare(a, b, labels)
            if differ:
                differed.append(title)
            for label in labels:
                mark = "DIFFERENT" if label in differ else "same"
                print(f"{title + '  ' if title else ''}{label:24s} {a[label][1]:5d} / {b[label][1]:5d} tokens  "
                      f"{a[label][0][:16]}  {b[label][0][:16]}  B reused {b_hits.get(label, 0):6d}  {mark}")
            print(f"{title + ': ' if title else ''}{len(labels) - len(differ)} of {len(labels)} requests give the same "
                  "digest in both processes")
            cold = [label for label in labels if b_hits.get(label, 0) == 0]
            if warmup and cold:
                # The same digest from a request that restored nothing did not test the warm prefix (RX-1402).
                print(f"{title + ': ' if title else ''}B restored no cached prefix for {len(cold)} of {len(labels)} "
                      f"compared requests ({', '.join(cold[:5])}{', ...' if len(cold) > 5 else ''}): those checked "
                      "no warm prefix")
                if args.b_require_warm_prefix:
                    failed.append(title or "run")
            if not b_overlapped:
                # Equal digests from requests that never ran together did not check the concurrent case (RX-814).
                print(f"{title + ': ' if title else ''}no two of B's compared requests were in flight together "
                      "(request_start to request_done in its log): --b-concurrent was not exercised",
                      file=sys.stderr)
                failed.append(title or "run")
    if args.record and not failed:
        args.record.write_text(json.dumps({"kind": "infernix_digest_baseline", "requests_sha256": sent, "runs": recorded}, indent=1) + "\n",
                               encoding="utf-8")
        print(f"saved {args.record}")
    runs = len(models) * len(routes)
    if runs > 1:
        # A run that differed and failed a condition, or failed two, is one run.
        failed_runs = list(dict.fromkeys(failed))
        good = runs - len({*differed, *failed_runs})
        if args.record:  # a recording compares nothing
            print(f"{good} of {runs} runs gave their digests; failed: {', '.join(failed_runs) or '-'}")
        else:
            print(f"{good} of {runs} runs the same; different: {', '.join(differed) or '-'}; "
                  f"failed: {', '.join(failed_runs) or '-'}")
    return 1 if differed else 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
