#!/usr/bin/env python3
"""Agentic A/B benchmark runner: NInfer + Windows port, Strata or Basalt (control) vs Infernix (treatment).

Serves each build in turn on the same GPU with the same model, replays the closed-loop
agentic workload from workload.py against it over the OpenAI chat-completions API, and
writes a comparison report (analyze.py). Metrics come from each serve's own request log
(--request-log-jsonl); every request carries a per-request `seed` that is identical in
every arm, which is how client requests and log records are joined.

Sequence:
  1. calibrate: the largest --max-context (starting at the launch bat's own value) at which
     the control serve starts; every arm runs at it;
  2. treatment arm: the launch bat's flags plus AB_TREATMENT_EXTRA_FLAGS;
  3. optional alt arm: AB_ALT_EXE (default the treatment build) with the treatment's flags plus
     AB_ALT_EXTRA_FLAGS (default none), so one run compares two fork configurations, or two
     fork builds, with the control;
  4. control arm: the same flags minus those the control's --help does not advertise; both
     builds size their pinned Host tier with --host-context-mib, so the arms get the same
     pinned host RAM;
  5. analyze.py writes report.md / summary.json into the run directory. With several --seeds,
     each seed runs every arm into <out>/seed-<n> in turn, and analyze.py adds a combined
     report over the seeds in <out>.

Every request goes out in its place in the plan's fixed send order (see Sequencer and
workload.assign_send_order), so every arm, and every repeat of a seed, sends the same requests in
the same order whatever its speed.

Usage: python runner.py [--arms treatment,alt,control] [--seeds 42,43,44] [--ctx N] [--scale F]
                        [--out DIR] [--dry-run]
Paths come from AB_* environment variables (see README.md). The runner never starts or
stops a production server; stop it before running.
"""
import argparse
import copy
import datetime
import hashlib
import http.client
from pathlib import Path
import tempfile
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

import workload

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
from tools import gpu_session, serve_process  # noqa: E402

# Machine-specific locations come from the environment (main() refuses to start without them).
DEPLOY = os.environ.get("AB_DEPLOY")
LAUNCH_BAT = os.environ.get("AB_LAUNCH_BAT") or (
    os.path.join(DEPLOY, "LaunchQwen3.8-27B-official-dflash2-ngram.bat") if DEPLOY else None)
MODEL = os.environ.get("AB_MODEL")  # default: the model path in the launch bat
# The control arm's model file, when the control engine reads its own artifact of the same model (NInfer's
# Inkling 2 conversion): default, the treatment's.
CONTROL_MODEL = os.environ.get("AB_CONTROL_MODEL")
TREATMENT_EXE = os.environ.get("AB_TREATMENT_EXE",
                               os.path.join(REPO, "build-windows", "apps", "Release",
                                            "infernix-serve.exe"))
CONTROL_EXE = os.environ.get("AB_CONTROL_EXE",
                             os.path.join(HERE, "control", "build", "apps", "Release",
                                          "ninfer-serve.exe"))
def split_args(text):
    """The words of a command-line string: whitespace separates them, a double-quoted run keeps its
    spaces (a model path such as "D:\\Model Library\\x.infernix", or --name="a b"), and backslashes are
    literal (Windows paths)."""
    words = []
    for w in re.findall(r'(?:[^\s"]|"[^"]*")+', text or ""):
        words.append(w.replace('"', ""))
    return words


# Flags one arm adds to (or, with a value, sets over) the launch bat's: "--switch --name=value ...".
def _extra_flags(name):
    return [(item.partition("=")[0], item.partition("=")[2] if "=" in item else None)
            for item in split_args(os.environ.get(name, ""))]


# The serve options that repeat (src/serve/serve_options.cpp's table): each value counts, none replaces another.
REPEATABLE_FLAGS = ("--fast-path", "--no-fast-path")


def apply_extras(flags, extras):
    for flag, value in extras:
        if flag in REPEATABLE_FLAGS:
            if (flag, value) not in flags:
                flags = flags + [(flag, value)]
        elif value is not None:
            flags = set_flag(flags, flag, value)
        elif flag not in dict(flags):
            flags = flags + [(flag, None)]
    return flags


# Infernix flags the launch bat does not already carry.
TREATMENT_EXTRA_FLAGS = _extra_flags("AB_TREATMENT_EXTRA_FLAGS")
# What the alt arm adds to the treatment's flags, and the build it runs (default the treatment's).
ALT_EXTRA_FLAGS = _extra_flags("AB_ALT_EXTRA_FLAGS")
# The control's own flags over the shared ones (an NInfer control whose drafter or flag names differ).
CONTROL_EXTRA_FLAGS = _extra_flags("AB_CONTROL_EXTRA_FLAGS")
ALT_EXE = os.environ.get("AB_ALT_EXE") or TREATMENT_EXE
# Environment variables set for one arm's serve only ("NAME=VALUE NAME=VALUE"), e.g. a temporary
# INFERNIX_TMP_* switch; every arm's serve starts without the INFERNIX_TMP_* variables it does not set.
def _arm_env(name):
    pairs = {}
    for item in split_args(os.environ.get(name, "")):
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit("%s entries must be NAME=VALUE: %r" % (name, item))
        pairs[key] = value
    return pairs


ARM_ENV = {"treatment": _arm_env("AB_TREATMENT_ENV"), "alt": _arm_env("AB_ALT_ENV"),
           "control": _arm_env("AB_CONTROL_ENV")}
# How the report names the alt arm.
ALT_LABEL = os.environ.get("AB_ALT_LABEL", "")
CONTROL_LABEL = os.environ.get("AB_CONTROL_LABEL", "")
# AB_CONTROL_KIND=strata, basalt, ignis, llama or sglang runs the control arm as that engine's own server
# (ExternalServe) instead of a serve build.
CONTROL_KIND = os.environ.get("AB_CONTROL_KIND", "serve")
EXTERNAL = CONTROL_KIND in ("strata", "basalt", "ignis", "llama", "sglang")
# SGLang (in WSL2): `AB_SGLANG_CMD`, the whole command line (whitespace-separated, e.g. `wsl -d Ubuntu -e bash
# serve.sh sglang-replay`), whose server must listen on AB_PORT (SGLang's usage reports the cached prompt tokens
# with --enable-cache-report). Stopping it runs `wsl -d Ubuntu -e pkill -TERM -f AB_SGLANG_STOP` (default
# `sglang.launch_server`) first, as killing the wsl.exe client leaves the server running.
SGLANG_CMD = split_args(os.environ.get("AB_SGLANG_CMD", ""))
SGLANG_STOP = os.environ.get("AB_SGLANG_STOP", "sglang.launch_server")
# llama.cpp: `AB_LLAMA_EXE` (llama-server) with AB_LLAMA_ARGS (whitespace-separated flags) and `--host HOST --port PORT`.
LLAMA_EXE = os.environ.get("AB_LLAMA_EXE")
LLAMA_ARGS = split_args(os.environ.get("AB_LLAMA_ARGS", ""))
# Ignis: `AB_IGNIS_EXE` with AB_IGNIS_ARGS (whitespace-separated flags) and `--server-bind HOST:PORT`.
IGNIS_EXE = os.environ.get("AB_IGNIS_EXE")
IGNIS_ARGS = split_args(os.environ.get("AB_IGNIS_ARGS", ""))
# Ignis's refusal of prompt + max_tokens past its context: "request needs N tokens (prompt + max_tokens), over the
# model's M-token context".
CONTEXT_OVERFLOW = re.compile(r"request needs (\d+) tokens \(prompt \+ max_tokens\), over the model's (\d+)-token context")
STRATA_DIR = os.environ.get("AB_STRATA_DIR")
STRATA_CONFIG = os.environ.get("AB_STRATA_CONFIG") or (
    os.path.join(STRATA_DIR, "strata-unsloth-ud-q4_k_xl.json") if STRATA_DIR else None)
STRATA_EXTRA_ARGS = split_args(os.environ.get("AB_STRATA_EXTRA_ARGS", ""))
# The checkout's .venv Python unless AB_STRATA_PYTHON names another (a release's bundled interpreter).
STRATA_PYTHON = os.environ.get("AB_STRATA_PYTHON") or (
    os.path.join(STRATA_DIR, ".venv", "Scripts", "python.exe") if STRATA_DIR else None)
# Basalt: `AB_BASALT_EXE serve --config` with a copy of AB_BASALT_CONFIG (its basalt_config.json).
BASALT_EXE = os.environ.get("AB_BASALT_EXE")
BASALT_CONFIG = os.environ.get("AB_BASALT_CONFIG")
# Every serve arm starts from the same expert cache state (Qwen3.8-Flash-Next's warm start), whatever the
# arm before it learned and saved at its stop. AB_EXPERT_STATE_RESET: "auto" (default) snapshots the state
# file each serve would load (its --expert-state FILE, else <model>.expert-state) before the first serve
# starts, and puts it back (or removes the file, when there was none) before every later one; "SAVED|TARGET"
# uses SAVED for TARGET's ranks. Both modes restore TARGET's original CPU rate files.
# "off" leaves all three files to the arms.
EXPERT_STATE_RESET = os.environ.get("AB_EXPERT_STATE_RESET", "auto")
if EXPERT_STATE_RESET not in ("auto", "off") and EXPERT_STATE_RESET.count("|") != 1:
    raise SystemExit("AB_EXPERT_STATE_RESET must be auto, off or SAVED|TARGET: %r" % EXPERT_STATE_RESET)
TREATMENT_LABEL = os.environ.get("AB_TREATMENT_LABEL", "")
HOST = os.environ.get("AB_HOST", "127.0.0.1")
# Not 8080, where a server of your own usually listens: the runner refuses a port already in use.
PORT = int(os.environ.get("AB_PORT", "18080"))
OUT_ROOT = os.environ.get("AB_OUT", os.path.join(REPO, "profiles", "bench", "agentic_ab"))
# Context candidates below the bat's own value, tried in order when the control cannot start.
CTX_FALLBACKS = [200000, 180000, 170000, 160000, 150000, 140000, 131072]
AGENT_MAX_TOKENS = 64000   # what the production clients request on every agent turn
# Per-request client timeout; a one-request-at-a-time engine queues the workload's concurrent requests.
REQUEST_TIMEOUT_S = int(os.environ.get("AB_REQUEST_TIMEOUT_S", "1200"))
CONTEXT_GUARD_TOKENS = 24000  # keep prompts this far below --max-context
CREATE_NEW_PROCESS_GROUP = 0x00000200
# What 97 % of the production requests the workload is modelled on sent. AB_TEMPERATURE overrides the temperature:
# 0 makes every arm generate the same replies (greedy), so the arms queue alike and their TTFT pairs per request.
SAMPLING = {"temperature": float(os.environ.get("AB_TEMPERATURE", "1.0")), "top_p": 0.95, "top_k": 20}

_log_lock = threading.Lock()
_log_path = None


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    with _log_lock:
        print(line, flush=True)
        if _log_path:
            with open(_log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


# ---------------------------------------------------------------------------------------
# Launch flags
# ---------------------------------------------------------------------------------------

def parse_bat(path):
    """(model_path, [(flag, value|None), ...]) from the serve line of a launch bat (deploy folders
    from before the Infernix rename still start ninfer-serve)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    # A command continued over lines with a trailing caret is one command line.
    for line in re.sub(r"\^[ \t]*\r?\n", " ", text).splitlines():
        if re.search(r"(?:infernix|ninfer)-serve", line) and not line.lstrip().lower().startswith("rem"):
            toks = [a if a else b for a, b in re.findall(r'"([^"]*)"|(\S+)', line)]
            model = toks[1]
            flags, i = [], 2
            while i < len(toks):
                name = toks[i]
                val = None
                if i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                    val = toks[i + 1]
                    i += 1
                flags.append((name, val))
                i += 1
            return model, flags
    raise SystemExit("no serve command line in %s" % path)


def help_flags(exe):
    if not os.path.exists(exe):
        raise SystemExit("missing serve executable: %s (set AB_CONTROL_EXE / AB_TREATMENT_EXE)"
                         % exe)
    out = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        # A failing executable's message must not be read as a supported subset of flags.
        raise SystemExit("%s --help failed (exit %s); the arm's flags cannot be derived from it"
                         % (exe, out.returncode))
    return set(re.findall(r"--[A-Za-z0-9][A-Za-z0-9-]*", (out.stdout or "") + (out.stderr or "")))


def set_flag(flags, name, value):
    out = [f for f in flags if f[0] != name]
    out.append((name, value))
    return out


def without(flags, names):
    return [f for f in flags if f[0] not in names]


def flag_str(flags):
    return " ".join(n + ("" if v is None else " " + (('"%s"' % v) if " " in v else v))
                    for n, v in flags)


# ---------------------------------------------------------------------------------------
# Serve lifecycle
# ---------------------------------------------------------------------------------------

def port_open():
    try:
        with socket.create_connection((HOST, PORT), timeout=1):
            return True
    except OSError:
        return False


def select_gpu_row(rows, visible=None, device=0):
    """The nvidia-smi row (index, uuid, memory.used MiB) of the card an arm runs on: the `device`-th of
    CUDA_VISIBLE_DEVICES when it is set (indices or GPU-/MIG- uuids), else the `device`-th card."""
    if visible is not None and visible.strip():
        ids = [v.strip() for v in visible.split(",") if v.strip()]
        if device >= len(ids):
            return None
        want = ids[device]
        for index, uuid, used in rows:
            if want == str(index) or (want.startswith(("GPU-", "MIG-")) and uuid.startswith(want)):
                return used
        return None
    return rows[device][2] if device < len(rows) else None


def gpu_memory_mib(env=None, device=0):
    """Memory in use on the card the serve will use (None when it cannot be read)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=15)
        rows = []
        for ln in out.stdout.strip().splitlines():
            index, uuid, used = [x.strip() for x in ln.split(",")]
            rows.append((int(index), uuid, int(used)))
        visible = (env if env is not None else os.environ).get("CUDA_VISIBLE_DEVICES")
        return select_gpu_row(rows, visible, device)
    except Exception:
        return None


def flag_device(flags):
    """The --device a serve's flags select (0 when absent)."""
    value = dict(flags or []).get("--device")
    return int(value) if value and value.isdigit() else 0


def wait_gpu_idle(timeout=240, threshold=1500, env=None, device=0):
    """Until the previous server's VRAM is released (the display keeps a few hundred MiB): a server
    started earlier sizes itself against the leftover, and NInfer's minimum reservation then fails
    (2026-10-11: 9.5 GB free 13 s after an Infernix arm stopped)."""
    deadline = time.time() + timeout
    mib = None
    while time.time() < deadline:
        mib = gpu_memory_mib(env, device)
        if mib is not None and mib < threshold:
            return
        time.sleep(3)
    raise SystemExit("GPU still busy (%s MiB in use); stop the other server first" % mib)


def available_ram_bytes():
    """Physical memory available to a new process (None where it cannot be read)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                            ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                            ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                            ("avail_extended", ctypes.c_ulonglong)]

            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return status.avail_phys
        with open("/proc/meminfo", encoding="ascii") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) * 1024
    except Exception:
        return None
    return None


def wait_ram_released(timeout=300, settle_seconds=10, step_bytes=256 << 20):
    """After a server stops: wait until available host RAM stops rising. A stopped engine releases
    its pinned memory (tens of GiB for Qwen3.8-Flash-Next's experts) seconds after its process
    exits; an arm started meanwhile sizes its RAM tiers against the leftover and runs in another
    regime (the SSD expert tier instead of every expert in RAM)."""
    deadline = time.time() + timeout
    last, stable_since = available_ram_bytes(), time.time()
    if last is None:
        return
    while time.time() < deadline:
        time.sleep(2)
        now = available_ram_bytes()
        if now is None:
            return
        if now > last + step_bytes:
            last, stable_since = now, time.time()
        elif time.time() - stable_since >= settle_seconds:
            log("host RAM settled at %.1f GiB available" % (now / 2 ** 30))
            return
    log("host RAM still changing after %ds; continuing" % timeout)


def read_server_start(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            try:
                o = json.loads(ln)
            except ValueError:
                continue
            if isinstance(o, dict) and o.get("event") == "server_start":
                return o
    return None


# Where "auto" keeps its expert-state snapshots: the run's output directory (main() sets it).
STATE_DIR = None
# Each expert-state file a serve loads -> its snapshot, or None when it did not exist before the first serve.
_expert_state_snapshots = {}


_STATE_SUFFIXES = ("", ".cpu-rates", ".cpu-rates-decode")


def _initial_files(directory, entry):
    """Validate the whole bundle before touching the next arm's startup files."""
    if not isinstance(entry, dict) or set(entry) != set(_STATE_SUFFIXES):
        raise ValueError("incomplete expert-state snapshot, start a new campaign")
    data = {}
    for suffix, receipt in entry.items():
        if receipt is None:
            data[suffix] = None
            continue
        digest = receipt["sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid expert-state snapshot digest")
        contents = (directory / ("expert-state-" + digest + ".snapshot")).read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError("expert-state snapshot changed: " + digest)
        data[suffix] = contents
    return data


def _replace_state(path, data):
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with output:
            output.write(data)
        os.replace(output.name, path)
    finally:
        Path(output.name).unlink(missing_ok=True)


def reset_expert_state(model, flags, cwd):
    """Freeze ranks and both CPU calibrations together before the first process can write any of them."""
    value = dict(flags).get("--expert-state")
    if EXPERT_STATE_RESET == "off" or value == "off":
        return
    directory = Path(STATE_DIR or cwd)
    target = Path(cwd, value or str(model) + ".expert-state").resolve()
    source = target
    if EXPERT_STATE_RESET != "auto":
        saved, explicit = EXPERT_STATE_RESET.split("|")
        if Path(explicit).resolve() != target:
            raise ValueError("AB_EXPERT_STATE_RESET target does not match the server's expert-state path")
        source = Path(saved).resolve()
    key = os.path.normcase(str(target))
    if key not in _expert_state_snapshots:
        bundle = {}
        for suffix in _STATE_SUFFIXES:
            # An explicit SAVED overrides ranks only. Rates are those of the actual server path.
            path = Path(str(target) + suffix) if suffix else source
            try:
                contents = path.read_bytes()
            except FileNotFoundError:
                if not suffix and EXPERT_STATE_RESET != "auto":
                    raise
                bundle[suffix] = None
                continue
            digest = hashlib.sha256(contents).hexdigest()
            snapshot = directory / ("expert-state-" + digest + ".snapshot")
            if not snapshot.exists():
                _replace_state(snapshot, contents)
            bundle[suffix] = {"sha256": digest}
        _expert_state_snapshots[key] = bundle
    entry = _expert_state_snapshots[key]
    data = _initial_files(directory, entry)
    for suffix, contents in data.items():
        path = Path(str(target) + suffix)
        if contents is None:
            path.unlink(missing_ok=True)
        elif not path.exists() or path.read_bytes() != contents:
            _replace_state(path, contents)
    log("expert state: %s %s" % (target, json.dumps(entry, sort_keys=True)))
    return key


class Serve:
    def __init__(self, exe, model, flags, request_log, serve_log, env=None):
        self.exe, self.model, self.flags = exe, model, flags
        self.request_log, self.serve_log = request_log, serve_log
        self.env = {k: v for k, v in os.environ.items() if not k.upper().startswith("INFERNIX_TMP_")}
        self.env.update(env or {})
        self.proc = None

    def before_launch(self):
        """Resumable campaigns persist the initial files here, before Popen."""

    def wait_idle(self):
        """Until the card this serve runs on (its CUDA_VISIBLE_DEVICES and --device) is idle."""
        wait_gpu_idle(env=getattr(self, "env", None), device=flag_device(getattr(self, "flags", None)))

    def start(self, load_timeout=600):
        if port_open():
            raise SystemExit("port %d is already in use; stop the other server first" % PORT)
        self.wait_idle()
        if os.path.exists(self.request_log):
            os.remove(self.request_log)
        self.state_key = reset_expert_state(self.model, self.flags, os.path.dirname(self.request_log))
        self.before_launch()
        args = [self.exe, self.model]
        for n, v in self.flags:
            args += [n] if v is None else [n, v]
        args += ["--request-log-jsonl", self.request_log]
        switches = " ".join("%s=%s" % kv for kv in sorted(self.env.items())
                            if kv[0].upper().startswith("INFERNIX_TMP_"))
        log("launch: %s%s" % (subprocess.list2cmdline(args), " (env %s)" % switches if switches else ""))
        with open(self.serve_log, "w", encoding="utf-8") as sf:
            self.proc = serve_process.start(args, cwd=os.path.dirname(self.request_log), stdout=sf,
                                            stderr=subprocess.STDOUT, env=self.env)
        deadline = time.time() + load_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                # A rejected flag is a configuration error, not a context that does not fit:
                # stop instead of letting calibration retry smaller contexts.
                with open(self.serve_log, encoding="utf-8", errors="replace") as sf:
                    rejected = [ln.strip() for ln in sf if "unknown argument" in ln]
                if rejected:
                    raise SystemExit("serve rejected its launch flags: %s (see %s)"
                                     % (rejected[0], self.serve_log))
                raise RuntimeError("serve exited during startup (rc=%s); see %s"
                                   % (self.proc.returncode, self.serve_log))
            try:
                with urllib.request.urlopen("http://%s:%d/v1/models" % (HOST, PORT), timeout=5) as r:
                    data = json.loads(r.read().decode("utf-8"))
                if data.get("data"):
                    self.model_id = data["data"][0]["id"]
                    log("serve ready (pid %d, model %s)" % (self.proc.pid, self.model_id))
                    return self
            except Exception:
                pass
            time.sleep(2)
        self.stop()
        raise RuntimeError("serve not ready within %ds; see %s" % (load_timeout, self.serve_log))

    def stop(self):
        if self.proc:
            serve_process.stop(self.proc)
        self.wait_idle()
        wait_ram_released()


class ExternalServe:
    """The control arm as another engine's own server (AB_CONTROL_KIND): Strata's Python front end
    with its engine config (AB_STRATA_CONFIG) plus AB_STRATA_EXTRA_ARGS, or `basalt serve` with its
    config (AB_BASALT_CONFIG). Neither writes a request log of this kind, so after the arm the
    client's own rows (usage, the engine's per-request `timings`, the client clock) are written into
    request_log.jsonl in the serve's format (write_client_log)."""

    wait_idle = Serve.wait_idle

    def __init__(self, arm_dir):
        self.arm_dir = arm_dir
        self.request_log = os.path.join(arm_dir, "request_log.jsonl")
        self.serve_log = os.path.join(arm_dir, "serve.log")
        self.proc = None
        self.engine_config = None

    def command(self):
        """The server's command line and working directory; records the engine settings in self.flags and, for an
        engine that reads a configuration file, its contents in self.engine_config."""
        if CONTROL_KIND == "sglang":
            self.flags = [(a, None) for a in SGLANG_CMD[1:]]
            return list(SGLANG_CMD), os.getcwd()
        if CONTROL_KIND == "llama":
            args = [LLAMA_EXE, *LLAMA_ARGS, "--host", HOST, "--port", str(PORT)]
            self.flags = [(a, None) for a in args[1:]]
            return args, os.path.dirname(LLAMA_EXE)
        if CONTROL_KIND == "ignis":
            args = [IGNIS_EXE, *IGNIS_ARGS, "--server-bind", "%s:%d" % (HOST, PORT)]
            self.flags = [(a, None) for a in args[1:]]
            return args, os.path.dirname(IGNIS_EXE)
        if CONTROL_KIND == "basalt":
            with open(BASALT_CONFIG, encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["server"].update(host=HOST, port=PORT)
            path = os.path.join(self.arm_dir, "basalt_config.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=1)
            self.flags = [("%s.%s" % (section, k), str(v)) for section in ("server", "engine")
                          for k, v in cfg[section].items()]
            self.engine_config = cfg
            return [BASALT_EXE, "serve", "--config", path], os.path.dirname(os.path.dirname(BASALT_EXE))
        with open(STRATA_CONFIG, encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["args"] = list(cfg["args"]) + STRATA_EXTRA_ARGS
        cfg["log"] = os.path.join(self.arm_dir, "strata_engine.log")
        path = os.path.join(self.arm_dir, "strata_config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=1)
        self.flags = [(a, None) for a in cfg["args"]]
        self.engine_config = cfg
        return [STRATA_PYTHON, os.path.join(STRATA_DIR, "serve", "server.py"), "--engine", "strata",
                "--config", path, "--host", HOST, "--port", str(PORT)], STRATA_DIR

    def start(self, load_timeout=1800):
        if port_open():
            raise SystemExit("port %d is already in use; stop the other server first" % PORT)
        self.wait_idle()
        args, cwd = self.command()
        log("launch: %s" % subprocess.list2cmdline(args))
        with open(self.serve_log, "w", encoding="utf-8") as sf:
            with gpu_session.child_options() as lease:
                self.proc = subprocess.Popen(args, cwd=cwd, stdout=sf, stderr=subprocess.STDOUT,
                                             creationflags=CREATE_NEW_PROCESS_GROUP, **lease)
        # These servers answer HTTP while their engine starts (503 until it is ready): wait for a
        # 200 to a one-token request for the served model (Basalt refuses another model name).
        deadline = time.time() + load_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("%s exited during startup (rc=%s); see %s"
                                   % (CONTROL_KIND, self.proc.returncode, self.serve_log))
            try:
                with urllib.request.urlopen("http://%s:%d/v1/models" % (HOST, PORT), timeout=5) as r:
                    self.model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
                probe = json.dumps({"model": self.model_id, "messages": [{"role": "user", "content": "ok"}],
                                    "max_tokens": 1}).encode("utf-8")
                req = urllib.request.Request("http://%s:%d/v1/chat/completions" % (HOST, PORT), probe,
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    if r.status == 200:
                        log("%s ready (pid %d, model %s)" % (CONTROL_KIND, self.proc.pid, self.model_id))
                        return self
            except Exception:
                pass
            time.sleep(5)
        self.stop()
        raise RuntimeError("%s not ready within %ds; see %s" % (CONTROL_KIND, load_timeout, self.serve_log))

    def stop(self):
        if CONTROL_KIND == "sglang":
            subprocess.run(["wsl", "-d", "Ubuntu", "-e", "pkill", "-TERM", "-f", SGLANG_STOP], capture_output=True)
            try:
                self.proc.wait(timeout=90)
            except Exception:
                pass
        if self.proc and self.proc.poll() is None:
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                           capture_output=True)
            try:
                self.proc.wait(timeout=90)
            except Exception:
                self.proc.kill()
        self.wait_idle()
        wait_ram_released()


def write_client_log(arm_dir):
    """request_log.jsonl in the serve's format from an external arm's client rows: the engine's own
    per-request counters in llama.cpp's `timings` names, which Strata and Basalt both return (cache_n =
    prompt tokens it reused, prompt_n the tokens it prefilled, draft_n / draft_n_accepted its drafts).
    Only counts are taken: the analysis times every engine on the client clock. A request's rounds are
    its committed tokens less the accepted drafts and the first token, which comes from the prompt (one
    committed token per round besides the accepted ones, solo or in a batch slot). An engine without `timings` (Ignis) gives its usage instead: the
    cached prompt tokens from `prompt_tokens_details.cached_tokens`, the rest of the prompt as
    prefilled; its draft counts and rounds come from its own log (ignis_done_events), matched to the
    client row with the same completion length that finished nearest in time."""
    rows = []
    with open(os.path.join(arm_dir, "client.jsonl"), encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            if "event" not in o and o.get("status") == "ok" and (o.get("timings") or o.get("usage")):
                rows.append(o)
    done = ignis_done_events(os.path.join(arm_dir, "serve.log")) if CONTROL_KIND == "ignis" else []
    out = [{"event": "server_start", "server": {}, "engine": {}, "memory": {},
            "environment": {"gpu_name": None}, "source": "%s client rows" % CONTROL_KIND}]
    matched = 0
    pairing = pair_ignis_events(rows, done) if not all(o.get("timings") for o in rows) else {}
    for n, o in enumerate(rows):
        u = o.get("usage") or {}
        t = o.get("timings")
        rounds_known = bool(t)
        if not t:
            prompt = u.get("prompt_tokens") or 0
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            t = {"cache_n": cached, "prompt_n": max(0, prompt - cached)}
            e = pairing.get(n)
            if e is not None:
                matched += 1
                t.update(draft_n=e["drafted"], draft_n_accepted=e["accepted"])
                rounds_known = True
        completion = u.get("completion_tokens") or t.get("predicted_n") or 0
        accepted = t.get("draft_n_accepted") or 0
        # A round count the engine did not report is left out (None), not written as zero rounds.
        rounds = max(0, completion - accepted - 1) if rounds_known else None
        # Prompt size: the usage's, else the engine's own cached + prefilled counters.
        prompt_tokens = u.get("prompt_tokens")
        if not prompt_tokens and o.get("timings") and t.get("cache_n") is not None \
                and t.get("prompt_n") is not None:
            prompt_tokens = t["cache_n"] + t["prompt_n"]
        stamp = int(o["t_done"] * 1000)
        out.append({"event": "request_done", "timestamp_unix_ms": stamp,
                    "request": {"sampling": {"seed": o["seed"]}},
                    "result": {"prompt_tokens": prompt_tokens or 0,
                               "prefix_cache_hit_tokens": t.get("cache_n") or 0,
                               "computed_prefill_tokens": t.get("prompt_n") or 0,
                               "completion_tokens": completion,
                               "model_thinking_tokens": (u.get("completion_tokens_details") or {})
                               .get("reasoning_tokens") or 0,
                               "prefix_reuse_path": CONTROL_KIND, "finish_reason": o.get("finish")},
                    "speculative": ({"accepted_tokens": accepted, "drafted_tokens": t.get("draft_n") or 0,
                                     "rounds": rounds} if rounds_known else {})})
    with open(os.path.join(arm_dir, "request_log.jsonl"), "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    log("%s request log: %d requests from the client rows%s" % (
        CONTROL_KIND, len(rows),
        ", %d of %d eligible requests matched to draft counts" % (matched, sum(not r.get("timings") for r in rows))
        if CONTROL_KIND == "ignis" else ""))


def pair_ignis_events(rows, done, window=10.0):
    """Row index -> the Ignis done event of that request, for the rows that pair unambiguously: the event has
    the row's completion length, finished within `window` seconds of the row's end, and no other row or
    event is a candidate for either. Equal-length requests that finish together stay unpaired (their
    draft counts are unknown) rather than taking each other's observations."""
    cand = {}
    for n, o in enumerate(rows):
        if o.get("timings"):
            continue
        tokens = (o.get("usage") or {}).get("completion_tokens") or 0
        cand[n] = [k for k, e in enumerate(done) if e["tokens"] == tokens and abs(e["t"] - o["t_done"]) < window]
    taken = {}
    for n, ks in cand.items():
        # Even a row with several candidates competes for every one of them.
        for k in ks:
            taken.setdefault(k, []).append(n)
    out = {}
    for k, ns in taken.items():
        if len(ns) == 1 and len(cand[ns[0]]) == 1 and not done[k]["used"]:
            done[k]["used"] = True
            out[ns[0]] = done[k]
    return out


def ignis_done_events(serve_log):
    """Ignis's `ignis.request.done` log events (one JSON object a line): completion time (epoch seconds),
    completion tokens and its speculative counters (no `spec.*` fields: no drafting, one token a round)."""
    events = []
    if not os.path.exists(serve_log):
        return events
    with open(serve_log, encoding="utf-8", errors="replace") as f:
        for ln in f:
            if '"ignis.request.done"' not in ln:
                continue
            try:
                o = json.loads(ln)
                a = o["attributes"]
                stamp = datetime.datetime.fromisoformat(o["timestamp"].replace("Z", "+00:00")).timestamp()
            except (ValueError, KeyError):
                continue
            tokens = int(a.get("tokens") or 0)
            accepted = int(a.get("spec.accepted") or 0)
            events.append({"t": stamp, "tokens": tokens, "accepted": accepted,
                           "drafted": int(a.get("spec.drafted") or 0), "used": False})
    return events


# ---------------------------------------------------------------------------------------
# Client: one closed-loop agent per actor, as an agent client drives the API.
# ---------------------------------------------------------------------------------------

class Sequencer:
    """Sends the plan's requests in its fixed global order (workload.assign_send_order).

    A request waits until every request before it in the order has reached the server, which a
    streamed request has once its response headers arrive: the server writes them right before it
    queues the request. A request that will never be sent (an actor that crashed or skipped a
    step) is released without sending."""

    def __init__(self):
        self._cv = threading.Condition()
        self._next = 0
        self._released = set()

    def await_turn(self, order):
        with self._cv:
            while self._next != order:
                self._cv.wait()

    def release(self, order):
        with self._cv:
            self._released.add(order)
            while self._next in self._released:
                self._next += 1
            self._cv.notify_all()


def ignis_lanes():
    """AB_IGNIS_LANES, the places of the Ignis arm's client queue: a whole number, at least 1 (a gate with
    no place could never admit a request)."""
    text = os.environ.get("AB_IGNIS_LANES", "2")
    try:
        lanes = int(text)
    except ValueError:
        lanes = 0
    if lanes < 1:
        raise SystemExit("AB_IGNIS_LANES must be a whole number of at least 1: %r" % text)
    return lanes


class FifoGate:
    """A first-come queue of `slots` places, for an engine that refuses a request when its lanes are full (Ignis:
    503 engine_full) instead of queueing it as the other servers do: the client holds the request here in arrival
    order until a place frees, which is what a server queue does."""

    def __init__(self, slots):
        self._cv = threading.Condition()
        self._slots = slots
        self._busy = 0
        self._next_ticket = 0
        self._serving = 0

    def enter(self):
        with self._cv:
            ticket = self._next_ticket
            self._next_ticket += 1
            return ticket

    def wait(self, ticket):
        with self._cv:
            while ticket != self._serving or self._busy >= self._slots:
                self._cv.wait()
            self._busy += 1
            self._serving += 1
            self._cv.notify_all()

    def leave(self):
        with self._cv:
            self._busy -= 1
            self._cv.notify_all()


def flatten(history):
    """The conversation as text, as compaction and loop-check side calls send it."""
    out = []
    for m in history[1:]:
        role = m["role"]
        if m.get("content"):
            out.append("[%s]\n%s" % (role, m["content"]))
        for tc in m.get("tool_calls") or []:
            out.append("[%s -> %s]\n%s" % (role, tc["function"]["name"], tc["function"]["arguments"]))
    return "\n\n".join(out)


COMPACT_INSTRUCTION = (
    "\n\nYour task is to create a detailed summary of the conversation above so the agent can "
    "continue in a fresh context. Cover: the user's requests and intent, key technical concepts, "
    "files and code sections examined or changed (with paths), errors and how they were fixed, "
    "problem solving so far, pending tasks, the current work, and the next step. Keep it under "
    "700 words and use headings.")

CHECK_INSTRUCTION = (
    "\n\nAnalyze the conversation above. Is the agent in an unproductive loop, and who should "
    "speak next? Respond with the JSON object only.")

RESUME_AFTER_COMPACT = (
    "This session is being continued from a previous conversation that ran out of context. "
    "The conversation is summarized below:\n\n%s\n\nPlease continue the conversation from where "
    "we left it off without asking the user any further questions. Continue with the last task "
    "that you were asked to work on.")


class Result:
    def __init__(self):
        self.status = "error"
        self.content, self.reasoning = "", ""
        self.tool_calls = []
        self.finish = None
        self.usage = None
        self.timings = None  # llama.cpp-style per-request timings (Strata)
        self.error = None
        self.t_send = self.t_first = self.t_done = None   # wall clock (matches external logs)
        # The same instants on the monotonic clock, which the analysis uses for every duration, and the
        # last model-bearing frame (the end of the stream, before any trailing usage/terminal frame).
        self.m_send = self.m_first = self.m_done = self.m_last = None
        self.max_tokens_retry = None  # the lowered max_tokens of a retry after a context-overflow 400

    def assistant_message(self):
        msg = {"role": "assistant", "content": self.content}
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        if self.tool_calls:
            msg["tool_calls"] = [{"id": tc["id"], "type": "function",
                                  "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                                 for tc in self.tool_calls]
        return msg


class ArmClient:
    def __init__(self, arm, plan, model_id, out_dir, max_context):
        self.arm, self.plan, self.model_id = arm, plan, model_id
        self.max_context = max_context
        self.personas = plan["personas"]
        self.actors = {a["name"]: a for a in plan["actors"]}
        self.signals = {}
        self.sig_lock = threading.Lock()
        self.client_log = os.path.join(out_dir, "client.jsonl")
        self.write_lock = threading.Lock()
        self.failures = []
        self.sequencer = Sequencer()
        # Ignis refuses a request beyond its lanes (503 engine_full): its arm queues in the client instead, as many
        # places as its lanes (AB_IGNIS_LANES, default 2: the other engines' two lanes).
        self.gate = FifoGate(ignis_lanes()) if arm == "control" and CONTROL_KIND == "ignis" else None

    def signal(self, name):
        with self.sig_lock:
            return self.signals.setdefault(name, threading.Event())

    def record(self, row):
        with self.write_lock:
            with open(self.client_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    # -- HTTP --------------------------------------------------------------------------
    def post(self, messages, tools, max_tokens, seed, abort_after=None, order=None):
        """One streamed request. With `order`, it is sent in its place in the plan's send order
        and releases the next request once the server has it (or once it has failed)."""
        if order is not None:
            self.sequencer.await_turn(order)
        body ={"model": self.model_id, "messages": messages, "max_tokens": max_tokens,
                "temperature": SAMPLING["temperature"], "top_p": SAMPLING["top_p"],
                "top_k": SAMPLING["top_k"], "seed": seed, "stream": True,
                "stream_options": {"include_usage": True}}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        data = json.dumps(body).encode("utf-8")
        r = Result()
        conn = http.client.HTTPConnection(HOST, PORT, timeout=REQUEST_TIMEOUT_S)
        timer = None
        cut_fired = threading.Event()   # the planned abort actually cut the connection
        calls = {}
        gated = False
        terminal = False                # [DONE] or a finish_reason arrived
        try:
            r.t_send, r.m_send = time.time(), time.monotonic()
            if self.gate is not None:
                # Queued in arrival order as a server queue holds it: the next request in the send order may follow
                # now, and this one's clock (TTFT, abort) runs from here, the wait included.
                ticket = self.gate.enter()
                if order is not None:
                    self.sequencer.release(order)
                self.gate.wait(ticket)
                gated = True
            waited = time.monotonic() - r.m_send
            if abort_after and waited >= abort_after:
                r.status, r.error = "aborted", "aborted by the client while queued"
                return r
            conn.request("POST", "/v1/chat/completions", body=data,
                         headers={"Content-Type": "application/json"})
            if abort_after:
                def cut():
                    cut_fired.set()
                    try:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    except Exception:
                        pass
                timer = threading.Timer(abort_after - waited, cut)
                timer.start()
            resp = conn.getresponse()
            for _ in range(3000):
                # A lane is freed a moment after its stream ends: 503 engine_full then means "in a moment".
                if self.gate is None or resp.status != 503:
                    break
                resp.read()
                conn.close()
                time.sleep(0.2)
                conn = http.client.HTTPConnection(HOST, PORT, timeout=REQUEST_TIMEOUT_S)
                conn.request("POST", "/v1/chat/completions", body=data,
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
            if order is not None:
                self.sequencer.release(order)
            if resp.status == 400:
                # An engine that refuses prompt + max_tokens past its context instead of clamping (Ignis) and says by
                # how much: the client asks again at once with max_tokens lowered by the excess, as an agent client
                # does; the request's clock keeps the first send, and the row records the retry.
                text = resp.read()[:600].decode("utf-8", "replace")
                m = CONTEXT_OVERFLOW.search(text)
                lowered = max_tokens - (int(m.group(1)) - int(m.group(2))) if m else 0
                if lowered < 1:
                    r.error = "HTTP 400: %s" % text
                    return r
                conn.close()
                body["max_tokens"] = lowered
                r.max_tokens_retry = lowered
                conn = http.client.HTTPConnection(HOST, PORT, timeout=REQUEST_TIMEOUT_S)
                conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode("utf-8"),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
            if resp.status != 200:
                r.error = "HTTP %d: %s" % (resp.status, resp.read()[:600].decode("utf-8", "replace"))
                return r
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    terminal = True
                    break
                ev = json.loads(payload)
                if ev.get("usage"):
                    r.usage = ev["usage"]
                if ev.get("timings"):
                    r.timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                        r.m_last = time.monotonic()
                        if r.t_first is None:
                            r.t_first, r.m_first = time.time(), r.m_last
                    r.content += d.get("content") or ""
                    r.reasoning += d.get("reasoning_content") or ""
                    for tc in d.get("tool_calls") or []:
                        e = calls.setdefault(tc.get("index", len(calls)),
                                             {"id": None, "name": "", "arguments": ""})
                        e["id"] = tc.get("id") or e["id"]
                        fn = tc.get("function") or {}
                        e["name"] += fn.get("name") or ""
                        e["arguments"] += fn.get("arguments") or ""
                    if ch.get("finish_reason"):
                        r.finish = ch["finish_reason"]
                        terminal = True
            r.tool_calls = [calls[k] for k in sorted(calls)]
            if terminal:
                r.status = "ok"
            elif cut_fired.is_set():
                r.status, r.error = "aborted", "stream cut by the planned abort"
            else:
                # The stream ended with neither [DONE] nor a finish reason: a cut connection, not an answer.
                r.status, r.error = "error", "stream ended without a terminal event"
        except Exception as e:  # noqa: BLE001 - every failure is recorded, never raised
            # Only the abort that fired is an abort; any other failure of an abort-planned request is a real one.
            r.status = "aborted" if cut_fired.is_set() else "error"
            r.error = "%s: %s" % (type(e).__name__, e)
        finally:
            r.t_done, r.m_done = time.time(), time.monotonic()
            if timer:
                timer.cancel()
            conn.close()
            if gated:
                self.gate.leave()
            if order is not None:
                self.sequencer.release(order)
        return r

    def request(self, actor, step, messages, tools, max_tokens, seed, cls, abort_after=None,
                order=None):
        res = self.post(messages, tools, max_tokens, seed, abort_after,
                        step["order"] if order is None else order)
        row = {"arm": self.arm, "actor": actor["name"], "tag": step.get("tag"), "cls": cls,
               "copy": bool(step.get("copy")), "seed": seed, "status": res.status,
               "error": res.error, "finish": res.finish, "usage": res.usage, "timings": res.timings,
               "t_send": res.t_send, "t_first": res.t_first, "t_done": res.t_done,
               "m_send": res.m_send, "m_first": res.m_first, "m_done": res.m_done, "m_last": res.m_last,
               "messages": len(messages), "tool_calls": len(res.tool_calls),
               "content_chars": len(res.content), "reasoning_chars": len(res.reasoning),
               "tool_argument_chars": sum(len(t["arguments"]) for t in res.tool_calls)}
        if res.max_tokens_retry is not None:
            row["max_tokens_retry"] = res.max_tokens_retry
        self.record(row)
        wall = (res.t_done - res.t_send) if res.t_send else 0
        if res.status == "ok":
            u = res.usage or {}
            log("  [%s] %-11s %-14s ok  %5.1fs prompt=%s out=%s calls=%d finish=%s"
                % (self.arm[0], step.get("tag"), cls, wall, u.get("prompt_tokens"),
                   u.get("completion_tokens"), len(res.tool_calls), res.finish))
        else:
            log("  [%s] %-11s %-14s %s %5.1fs %s" % (self.arm[0], step.get("tag"), cls,
                                                      res.status.upper(), wall, res.error))
            if res.status == "error":
                self.failures.append((step.get("tag"), res.error))
        return res

    # -- conversation handling -----------------------------------------------------------
    @staticmethod
    def deliver(hist, last_calls, obs, user):
        """Append the next observation the way an agent client does."""
        if last_calls:
            for i, tc in enumerate(last_calls):
                hist.append({"role": "tool", "tool_call_id": tc["id"] or "call_missing",
                             "content": (obs if obs is not None else "(no output)") if i == 0
                             else "(no additional output)"})
            if user:
                hist.append({"role": "user", "content": user})
        else:
            text = "\n\n".join(t for t in (obs, user) if t)
            if text:
                hist.append({"role": "user", "content": text})
            elif hist[-1]["role"] == "assistant":
                hist.append({"role": "user", "content": "Continue."})

    def guard(self, actor, hist, calib):
        """Clear old tool results if the next prompt would come too close to --max-context,
        as agent clients do on their own; logged so a run that needed it is visible."""
        limit = self.max_context - CONTEXT_GUARD_TOKENS
        est = int((workload.messages_tokens(hist) +
                   workload.tools_tokens(self.personas[actor["persona"]]["tools"])) * calib)
        if est > limit:
            n = clear_old_tool_results(hist, 6)
            log("  [%s] %s context guard: ~%d tokens > %d, cleared %d old tool results"
                % (self.arm[0], actor["name"], est, limit, n))
            self.record({"arm": self.arm, "actor": actor["name"], "event": "context_guard",
                         "estimate": est, "cleared": n})

    def run_actor(self, actor):
        try:
            self._run_actor(actor)
        except Exception:
            self.failures.append((actor["name"], traceback.format_exc()))
            log("actor %s crashed:\n%s" % (actor["name"], traceback.format_exc()))

    def _run_actor(self, actor):
        spawned = set()
        try:
            self._run_steps(actor, spawned)
        finally:
            self._give_up(actor, spawned)

    def _give_up(self, actor, spawned=()):
        """Whatever this actor did not send (a crash, a skipped retry) must not hold up the requests after it
        in the send order, and a signal it never reached must not leave the actors waiting for it blocked for
        ever (the run is marked failed by the crash itself). The same goes for the subagents it never
        started, and for theirs; a started one gives up its own."""
        for step in actor["steps"]:
            for key in ("order", "abort_order"):
                if key in step:
                    self.sequencer.release(step[key])
            if step["op"] == "signal":
                self.signal(step["name"]).set()
            elif step["op"] == "spawn":
                for name in step["actors"]:
                    if name not in spawned:
                        self._give_up(self.actors[name])

    def _run_steps(self, actor, spawned):
        persona = self.personas[actor["persona"]]
        tools = persona["tools"]
        hist = copy.deepcopy(actor["initial"])
        last_calls = []
        last_sent = None
        calib = 1.0
        for step in actor["steps"]:
            op = step["op"]
            if op == "signal":
                self.signal(step["name"]).set()
            elif op == "wait":
                self.signal(step["signal"]).wait()
            elif op == "spawn":
                subs = [threading.Thread(target=self.run_actor, args=(self.actors[n],), daemon=True)
                        for n in step["actors"]]
                for name, t in zip(step["actors"], subs):
                    t.start()
                    spawned.add(name)
                for t in subs:
                    t.join()
            elif op == "request":
                self.deliver(hist, last_calls, step.get("obs"), step.get("user"))
                time.sleep(step.get("delay", 0) + step.get("user_delay", 0))
                self.guard(actor, hist, calib)
                cls = step["cls"]
                if step.get("abort_after"):
                    self.request(actor, step, hist, tools, AGENT_MAX_TOKENS, step["abort_seed"],
                                 "aborted", abort_after=step["abort_after"],
                                 order=step["abort_order"])
                    time.sleep(step.get("retry_delay", 3.0))
                    cls = "abort_retry"
                last_sent = copy.deepcopy(hist)
                res = self.request(actor, step, hist, tools, step.get("max_tokens", AGENT_MAX_TOKENS),
                                   step["seed"], cls)
                if res.status == "ok":
                    hist.append(res.assistant_message())
                    last_calls = res.tool_calls
                    if res.usage and res.usage.get("prompt_tokens"):
                        est = (workload.messages_tokens(last_sent) +
                               workload.tools_tokens(tools))
                        calib = max(0.5, min(2.0, res.usage["prompt_tokens"] / max(1, est)))
                else:
                    last_calls = []
            elif op == "retry":
                # The user retries the previous turn: the identical prompt is sent again and
                # the new answer replaces the old one.
                if last_sent is None:
                    self.sequencer.release(step["order"])
                    continue
                time.sleep(step.get("delay", 0))
                res = self.request(actor, step, last_sent, tools, AGENT_MAX_TOKENS, step["seed"],
                                   step["cls"])
                if res.status == "ok":
                    hist = copy.deepcopy(last_sent)
                    hist.append(res.assistant_message())
                    last_calls = res.tool_calls
            elif op == "side_call":
                p = self.personas[step["persona"]]
                msgs = [{"role": "system", "content": p["system"]},
                        {"role": "user", "content": flatten(hist) + CHECK_INSTRUCTION}]
                self.request(actor, step, msgs, p["tools"], step["max_tokens"], step["seed"],
                             step["cls"])
            elif op == "compact":
                p = self.personas["compact"]
                msgs = [{"role": "system", "content": p["system"]},
                        {"role": "user", "content": flatten(hist) + COMPACT_INSTRUCTION}]
                self.request(actor, step, msgs, p["tools"], step["max_tokens"], step["seed"],
                             step["cls"])
                # The scripted summary (identical in every arm) seeds the fresh context.
                hist = [hist[0], {"role": "user", "content": RESUME_AFTER_COMPACT % step["summary"]}]
                last_calls = []
            elif op == "clear_old_tool_results":
                n = clear_old_tool_results(hist, step["keep_last"])
                self.record({"arm": self.arm, "actor": actor["name"], "event": "history_edit",
                             "cleared": n})
            else:
                raise ValueError("unknown op %r" % op)

    def run(self):
        tops = [a for a in self.plan["actors"] if a.get("top")]
        threads = [threading.Thread(target=self.run_actor, args=(a,), daemon=True) for a in tops]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return time.time() - t0


def clear_old_tool_results(hist, keep_last):
    idx = [i for i, m in enumerate(hist) if m["role"] == "tool"]
    n = 0
    for i in idx[:-keep_last] if keep_last else idx:
        if hist[i]["content"] != "[Old tool result content cleared]":
            hist[i] = dict(hist[i], content="[Old tool result content cleared]")
            n += 1
    return n


# ---------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------

def calibrate_ctx(model, ctrl_flags, bat_ctx, run_dir):
    """Largest context (bat value first) at which the control starts; every arm uses it."""
    for ctx in [bat_ctx] + [c for c in CTX_FALLBACKS if c < bat_ctx]:
        probe = Serve(CONTROL_EXE, model, set_flag(ctrl_flags, "--max-context", str(ctx)),
                      os.path.join(run_dir, "calibration_%d.jsonl" % ctx),
                      os.path.join(run_dir, "calibration_%d_serve.log" % ctx), ARM_ENV["control"])
        log("calibration: control at --max-context %d" % ctx)
        try:
            probe.start()
        except RuntimeError as e:
            log("  control does not start at %d: %s" % (ctx, e))
            continue
        probe.stop()
        log("  control starts at %d; every arm runs at this context" % ctx)
        return ctx
    raise SystemExit("control failed to start at every candidate context")


def run_arm(name, exe, model, flags, plan, run_dir, ctx):
    arm_dir = os.path.join(run_dir, name)
    claim_arm_dir(arm_dir)
    external = name == "control" and EXTERNAL
    label = "%s %s" % (CONTROL_KIND, {"strata": STRATA_CONFIG, "ignis": IGNIS_EXE,
                                      "llama": LLAMA_EXE, "sglang": " ".join(SGLANG_CMD)}.get(CONTROL_KIND, BASALT_CONFIG))
    log("=== arm %s: %s" % (name, label if external else exe))
    if external:
        serve = ExternalServe(arm_dir).start()
        flags, exe = serve.flags, label
    else:
        serve = Serve(exe, model, flags, os.path.join(arm_dir, "request_log.jsonl"),
                      os.path.join(arm_dir, "serve.log"), ARM_ENV[name]).start()
    wall, client, start, prime = None, None, None, None
    try:
        start = read_server_start(serve.request_log)
        client = ArmClient(name, plan, serve.model_id, arm_dir, ctx)
        # One trivial request primes the arm (CUDA graphs, allocator); it is excluded from
        # the metrics because it carries no workload seed. A prime that did not complete leaves the
        # arm cold, so the arm is refused instead of entering the comparison.
        res = client.post([{"role": "user", "content": "Reply with the single word: ok"}], [], 8, 1)
        prime = {"status": res.status, "finish": res.finish, "error": res.error}
        if res.status != "ok":
            raise RuntimeError("arm %s: the priming request failed (%s)" % (name, res.error))
        wall = client.run()
        log("=== arm %s: workload finished in %.0fs (%d client failures)"
            % (name, wall, len(client.failures)))
    finally:
        serve.stop()
    if external:
        write_client_log(arm_dir)
    with open(os.path.join(arm_dir, "arm.json"), "w", encoding="utf-8") as f:
        json.dump({"arm": name, "exe": exe, "flags": flags, "env": ARM_ENV[name], "wall_seconds": wall,
                   "engine_config": serve.engine_config if external else None,
                   "prime": prime, "failures": client.failures if client else []}, f, indent=1)
    return start, (client.failures if client else [("arm", "did not run")])


def run_seed(seed, plan, run_dir, arms, model, flags, config, ctx):
    """Every selected arm on one workload seed, then that seed's report."""
    with open(os.path.join(run_dir, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f)
    log("=== seed %d: %s" % (seed, workload.summarize(plan).splitlines()[-1]))   # logical turns, sends, planned aborts
    config = dict(config, seed=seed, corpus_commit=plan["corpus_commit"], max_context=ctx)
    t0 = time.time()
    failures = []
    starts = {}
    if "treatment" in arms:
        config["treatment_flags"] = set_flag(flags["treatment"], "--max-context", str(ctx))
        starts["treatment"], f = run_arm("treatment", TREATMENT_EXE, model,
                                         config["treatment_flags"], plan, run_dir, ctx)
        failures += f
    if "alt" in arms:
        config["alt_flags"] = set_flag(flags["alt"], "--max-context", str(ctx))
        starts["alt"], f = run_arm("alt", ALT_EXE, model, config["alt_flags"], plan, run_dir,
                                   ctx)
        failures += f
    if "control" in arms:
        ctrl = set_flag(flags["control"], "--max-context", str(ctx))
        config["control_flags"] = ctrl
        starts["control"], f = run_arm("control", CONTROL_EXE, CONTROL_MODEL or model, ctrl, plan, run_dir, ctx)
        failures += f
    config["total_seconds"] = time.time() - t0
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=1)
    log("=== seed %d: all arms finished in %.1f min" % (seed, config["total_seconds"] / 60))
    if failures:
        # An invalid run gets no headline report: its raw logs stay for diagnosis (python analyze.py
        # <run_dir> still reads them), but nothing comparable is published.
        log("no report: seed %d is invalid (%d client request failure(s)); the raw logs are in %s"
            % (seed, len(failures), run_dir))
    elif "control" in arms and len(arms) > 1:
        import analyze
        analyze.main([run_dir])
    else:
        log("no report: analyze.py compares arms with a control arm in the same run directory")
    return failures


def claim_arm_dir(arm_dir):
    """Creates an arm's directory for a fresh run. An arm directory that already holds a client log is
    refused: the client log is appended to and the server log truncated, so a rerun would pair old client
    rows with new server observations. (Arms may still be run one at a time into one run directory.)"""
    if os.path.exists(os.path.join(arm_dir, "client.jsonl")):
        raise SystemExit("%s already holds a client log: use a new --out directory" % arm_dir)
    os.makedirs(arm_dir, exist_ok=True)


def main():
    global _log_path, STATE_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="treatment,control",
                    help="any of treatment, alt, control; they run in that order")
    ap.add_argument("--ctx", type=int, help="skip calibration and run every arm at this context")
    ap.add_argument("--scale", type=float, default=1.0, help="stretch the session loop lengths")
    ap.add_argument("--seeds", default="42",
                    help="comma-separated workload seeds; with more than one, each seed runs "
                         "every arm into <out>/seed-<n> and a combined report is written to <out>")
    ap.add_argument("--out", help="run directory (default: AB_OUT/<timestamp>)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and flags only")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = set(arms) - {"treatment", "alt", "control"}
    if unknown:
        raise SystemExit("unknown arm(s): %s" % ", ".join(sorted(unknown)))
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise SystemExit("--seeds needs distinct integers")
    if not LAUNCH_BAT:
        raise SystemExit("set AB_LAUNCH_BAT (the launch .bat whose model and flags the arms use) or AB_DEPLOY")
    if CONTROL_KIND == "strata" and "control" in arms and not STRATA_DIR:
        raise SystemExit("AB_CONTROL_KIND=strata needs AB_STRATA_DIR (the Strata checkout)")
    if CONTROL_KIND == "basalt" and "control" in arms and not (BASALT_EXE and BASALT_CONFIG):
        raise SystemExit("AB_CONTROL_KIND=basalt needs AB_BASALT_EXE and AB_BASALT_CONFIG")
    if CONTROL_KIND == "ignis" and "control" in arms and not IGNIS_EXE:
        raise SystemExit("AB_CONTROL_KIND=ignis needs AB_IGNIS_EXE (and its flags in AB_IGNIS_ARGS)")
    if CONTROL_KIND == "llama" and "control" in arms and not LLAMA_EXE:
        raise SystemExit("AB_CONTROL_KIND=llama needs AB_LLAMA_EXE (llama-server, its flags in AB_LLAMA_ARGS)")
    if CONTROL_KIND == "sglang" and "control" in arms and not SGLANG_CMD:
        raise SystemExit("AB_CONTROL_KIND=sglang needs AB_SGLANG_CMD (the whole command line, listening on AB_PORT)")

    out_dir = args.out or os.path.join(OUT_ROOT, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    STATE_DIR = out_dir
    _expert_state_snapshots.clear()
    _log_path = os.path.join(out_dir, "runner.log")

    bat_model, bat_flags = parse_bat(LAUNCH_BAT)
    model = MODEL or bat_model
    bat_ctx = int(dict(bat_flags).get("--max-context") or 220000)
    base = without(bat_flags, {"--request-log-jsonl"})
    base = set_flag(set_flag(base, "--host", HOST), "--port", str(PORT))
    treat_flags = apply_extras(list(base), TREATMENT_EXTRA_FLAGS)
    alt_flags = apply_extras(list(treat_flags), ALT_EXTRA_FLAGS)
    if EXTERNAL:  # these engines take their own config, not serve flags
        ctrl_flags, dropped = [], []
        if not args.ctx:
            raise SystemExit("AB_CONTROL_KIND=%s needs --ctx (no calibration against it)" % CONTROL_KIND)
    elif "control" not in arms:  # a treatment-only run needs no control engine
        ctrl_flags, dropped = [], []
    else:
        ctrl_supported = help_flags(CONTROL_EXE)
        ctrl_flags = apply_extras([f for f in base if f[0] in ctrl_supported], CONTROL_EXTRA_FLAGS)
        dropped = [f[0] for f in treat_flags if f[0] not in ctrl_supported]
        unknown = [f for f, _ in CONTROL_EXTRA_FLAGS if f not in ctrl_supported]
        if unknown:
            raise SystemExit("AB_CONTROL_EXTRA_FLAGS names flags the control's --help does not advertise: %s"
                             % ", ".join(unknown))

    plans = {seed: workload.build_plan(seed=seed, scale=args.scale) for seed in seeds}
    log("model: %s" % model)
    log("treatment flags: %s" % flag_str(treat_flags))
    if "alt" in arms:
        log("alt flags: treatment + %s" % flag_str(ALT_EXTRA_FLAGS))
    log("control drops (not in its --help): %s" % ", ".join(dropped))
    if CONTROL_KIND == "strata":
        log("control: Strata %s + %s" % (STRATA_CONFIG, " ".join(STRATA_EXTRA_ARGS)))
    elif CONTROL_KIND == "basalt":
        log("control: Basalt %s serve --config %s" % (BASALT_EXE, BASALT_CONFIG))
    elif CONTROL_KIND == "ignis":
        log("control: Ignis %s %s" % (IGNIS_EXE, " ".join(IGNIS_ARGS)))
    elif CONTROL_KIND == "llama":
        log("control: llama.cpp %s %s" % (LLAMA_EXE, " ".join(LLAMA_ARGS)))
    if args.dry_run:
        for seed in seeds:
            print("seed %d:\n%s" % (seed, workload.summarize(plans[seed])))
        print("control flags:", flag_str(ctrl_flags))
        return
    for exe in ([TREATMENT_EXE] if "treatment" in arms else []) + \
               ([ALT_EXE] if "alt" in arms else []) + \
               ({"strata": [STRATA_CONFIG, STRATA_PYTHON], "basalt": [BASALT_EXE, BASALT_CONFIG], "ignis": [IGNIS_EXE],
                 "llama": [LLAMA_EXE], "sglang": []}.get(CONTROL_KIND, [CONTROL_EXE]) if "control" in arms else []):
        if not os.path.exists(exe):
            raise SystemExit("missing serve executable or engine config: %s" % exe)

    with gpu_session.session():
        run_comparison(args, arms, seeds, plans, out_dir, model, bat_ctx, treat_flags, ctrl_flags, alt_flags, dropped)


def run_comparison(args, arms, seeds, plans, out_dir, model, bat_ctx, treat_flags, ctrl_flags, alt_flags, dropped):
    t0 = time.time()
    ctx = args.ctx or (calibrate_ctx(CONTROL_MODEL or model, without(ctrl_flags, {"--max-context"}), bat_ctx, out_dir)
                       if "control" in arms else bat_ctx)
    config = {"launch_bat": LAUNCH_BAT, "model": model, "control_model": CONTROL_MODEL or model,
              "treatment_exe": TREATMENT_EXE,
              "control_exe": CONTROL_EXE, "treatment_flags": treat_flags,
              "alt_extra_flags": ALT_EXTRA_FLAGS if "alt" in arms else None,
              "alt_exe": ALT_EXE if "alt" in arms else None,
              "alt_label": ALT_LABEL or None, "control_label": CONTROL_LABEL or None,
              "treatment_label": TREATMENT_LABEL or None,
              "control_flags_base": ctrl_flags, "dropped_for_control": dropped,
              "control_extra_flags": CONTROL_EXTRA_FLAGS, "expert_state_reset": EXPERT_STATE_RESET,
              "scale": args.scale, "agent_max_tokens": AGENT_MAX_TOKENS, "sampling": SAMPLING,
              "bat_max_context": bat_ctx, "control_kind": CONTROL_KIND,
              "strata_config": STRATA_CONFIG if CONTROL_KIND == "strata" else None,
              "strata_extra_args": STRATA_EXTRA_ARGS if CONTROL_KIND == "strata" else None,
              "strata_python": STRATA_PYTHON if CONTROL_KIND == "strata" else None,
              "basalt_exe": BASALT_EXE if CONTROL_KIND == "basalt" else None,
              "basalt_config": BASALT_CONFIG if CONTROL_KIND == "basalt" else None,
              "ignis_exe": IGNIS_EXE if CONTROL_KIND == "ignis" else None,
              "ignis_args": IGNIS_ARGS if CONTROL_KIND == "ignis" else None,
              "llama_exe": LLAMA_EXE if CONTROL_KIND == "llama" else None,
              "llama_args": LLAMA_ARGS if CONTROL_KIND == "llama" else None,
              "sglang_cmd": SGLANG_CMD if CONTROL_KIND == "sglang" else None,
              # An external engine's TTFT can only come from the client clock, so every arm uses it.
              "request_timeout_s": REQUEST_TIMEOUT_S}
    flags = {"treatment": treat_flags, "alt": alt_flags, "control": ctrl_flags}
    failures = []
    run_dirs = []
    for seed in seeds:
        run_dir = out_dir if len(seeds) == 1 else os.path.join(out_dir, "seed-%d" % seed)
        os.makedirs(run_dir, exist_ok=True)
        failures += run_seed(seed, plans[seed], run_dir, arms, model, flags,
                             config, ctx)
        run_dirs.append(run_dir)
    log("all seeds finished in %.1f min" % ((time.time() - t0) / 60))
    if len(seeds) > 1 and "control" in arms and len(arms) > 1 and not failures:
        import analyze
        analyze.aggregate(out_dir, run_dirs)
    if failures:
        log("RUN INVALID: %d client request failure(s): %s" % (len(failures), failures[:5]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
