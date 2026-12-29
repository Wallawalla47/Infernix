"""The launcher against the stand-in server (no GPU): its features and its watchdog.

python -I tools/launcher/launcher_check.py --launcher <infernix-launcher> --fake <infernix_launcher_fake_serve>
    --models <dir> [--groups features,watchdog,windowless,autoload,cutoff,attach,takeover]
Runs on Windows and Linux. An unknown or empty --groups is refused, the port must be free (the harness starts its own
launcher and never tests one already listening), and a run in which no check ran (only `windowless` selected off
Windows) fails. <dir> holds at least one supported artifact (only its header is read;
nothing in it is changed). The groups configure its first Qwen3.8-27B, for which every check was written, else
its first supported model, on which a check of an option that model does not take is skipped by name. Each group starts its own launcher with its memory and logs in a fresh
folder. Every folder a run makes is under one temporary folder (printed), removed at the end unless --keep; a
removal that fails is reported with the folder's path.

features: model ids, the folder and file picker, named configurations, environment, the memory breakdown, script export and
          import, the fit plan, keep-alive streams while a model loads (OpenAI and Anthropic, a
          failed load, and the server's error answer after the load), model
          routes and the pin, prompt progress, request labels, usage, API keys and sign-in, chats,
          a configuration's idle unload, LoRA adapter folders, and Recent requests' prefilled tokens and ablation
          gate (the stand-in's gate cuts a request that says "fake-cut") (about four minutes).
watchdog: crash, lock-up, stall, the restart limit, idle servers, loads that do not fit, the RAM
          floor (about 6 GiB of RAM for a few seconds; --skip-ram leaves it out), the event log and
          the request-content log (about three minutes).
windowless: (Windows) a launcher started on a console without a window stops its server in order.
autoload: the default model loads by itself after a slow first scan (about 20 s).
cutoff: a server that crashes in the middle of a stream: the client's stream ends with an error event
          (about 10 s).
attach: a stand-in server the launcher did not start, attached read-only: its refusals (the launcher's own port,
          nothing listening, a model of its own loaded), its requests, model list, metrics and log file, other
          models' loads, and restarts refused while it is attached, Unload detaching it (the server
          keeps running), a lock-up detaching it with no restart (about 40 s).
takeover: an outside server taken over in place through the dashboard API and at launcher startup,
          exclusive control, request routing, restart, watchdog recovery, switching and orderly stops.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from contextlib import contextmanager
from pathlib import Path


def sidecar_config(path: Path) -> dict:
    """An ablation sidecar's config: the JSON object its safetensors header's metadata holds (docs/ablate.md)."""
    data = path.read_bytes()
    header = json.loads(data[8:8 + int.from_bytes(data[:8], "little")])
    return json.loads(header["__metadata__"]["config"])


WINDOWS = os.name == "nt"
results: list[tuple[str, bool, str]] = []
skipped: list[tuple[str, str]] = []
t0 = time.monotonic()
run_root: Path | None = None   # the one temporary folder of a run: every folder it makes is inside it


def log(text: str) -> None:
    print(f"[{time.monotonic() - t0:7.1f}s] {text}", flush=True)


def scratch(prefix: str) -> Path:
    """A new folder inside the run's temporary folder."""
    return Path(tempfile.mkdtemp(prefix=prefix, dir=run_root))


def remove_tree(path: Path) -> bool:
    """Removes a folder, waiting a few seconds for a process that has just ended to let go of its files (Windows
    refuses to delete an open file)."""
    for _ in range(20):
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return True
        time.sleep(0.5)
    return False


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    log(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    return ok


def skip(name: str, reason: str) -> None:
    """A check that cannot run on these models: reported by name in the summary, neither passed nor failed."""
    skipped.append((name, reason))
    log(f"SKIP  {name}  ({reason})")


def call(port: int, method: str, path: str, body=None, timeout: float = 600.0, headers: dict | None = None,
         full: bool = False):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    sent = dict(headers or {})
    if body is not None:
        sent["Content-Type"] = "application/json"
    conn.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=sent)
    response = conn.getresponse()
    raw = response.read()
    conn.close()
    try:
        value = json.loads(raw) if raw else None
    except ValueError:
        value = raw.decode("utf-8", "replace")
    return (response.status, value, response) if full else (response.status, value)


def stream(port: int, path: str, body: dict, headers: dict | None = None, timeout: float = 120.0):
    """A streamed POST: (status, content type, seconds to the headers, [(seconds, text)])."""
    started = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", path, body=json.dumps(body).encode(),
                 headers={"Content-Type": "application/json", **(headers or {})})
    response = conn.getresponse()
    headers_at = time.monotonic() - started
    pieces: list[tuple[float, str]] = []
    while True:
        data = response.read1(65536)
        if not data:
            break
        pieces.append((time.monotonic() - started, data.decode("utf-8", "replace")))
    conn.close()
    return response.status, response.getheader("Content-Type", ""), headers_at, pieces


def chat(model: str, tokens: int, stream: bool = False) -> dict:
    return {"model": model, "stream": stream, "max_tokens": tokens, "messages": [{"role": "user", "content": "Hi"}]}


def wait_for(predicate, timeout: float, step: float = 0.5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(step)
    return None


class Launcher:
    def __init__(self, exe: Path, fake: Path, data: Path, port: int, windowless: bool = False,
                 extra: tuple[str, ...] = ()) -> None:
        self.exe, self.fake, self.data, self.port = exe, fake, data, port
        self.windowless = windowless  # Windows: a console without a window, as some programs start it
        self.extra = list(extra)
        self.proc: subprocess.Popen | None = None
        self.out = None

    def start(self) -> None:
        # The tests change launcher settings: they must reach the launcher this starts, never one already listening.
        if self._listening():
            raise RuntimeError(f"port {self.port} is already in use: not starting (and not testing) another launcher")
        kwargs = {}
        if WINDOWS and self.windowless:
            kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        elif WINDOWS:
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = 0
            kwargs = {"startupinfo": startup,
                      "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NEW_CONSOLE}
        self.out = open(self.data / "launcher-console.log", "ab")
        # stdin=DEVNULL: stop() attaches to a launcher's console and frees it, which leaves this process's standard
        # input handle closed when it was a console; a child inheriting it would fail to start ("The handle is
        # invalid") in every later group of a harness started on a console.
        self.proc = subprocess.Popen([str(self.exe), "--port", str(self.port), "--data-dir", str(self.data),
                                      "--serve", str(self.fake), "--no-browser", *self.extra],
                                     stdin=subprocess.DEVNULL, stdout=self.out, stderr=subprocess.STDOUT, **kwargs)
        # Healthy only counts while the child is alive: with the port free beforehand, its answer is the child's.
        if not wait_for(lambda: self.proc.poll() is not None or self._healthy(), 20, 0.1):
            raise RuntimeError("the launcher did not start")
        if self.proc.poll() is not None:
            raise RuntimeError(f"the launcher exited with {self.proc.returncode} before it served (see "
                               f"{self.data / 'launcher-console.log'})")

    def _listening(self) -> bool:
        with socket.socket() as probe:
            probe.settimeout(2)
            return probe.connect_ex(("127.0.0.1", self.port)) == 0

    def _healthy(self) -> bool:
        try:
            return call(self.port, "GET", "/health", timeout=2)[0] == 200
        except OSError:
            return False

    def stop(self) -> int | None:
        """The orderly stop a person gives it (Ctrl+Break / SIGTERM)."""
        assert self.proc
        if WINDOWS:
            import ctypes
            kernel = ctypes.WinDLL("kernel32")
            kernel.FreeConsole()
            kernel.AttachConsole(self.proc.pid)
            kernel.SetConsoleCtrlHandler(None, True)
            kernel.GenerateConsoleCtrlEvent(1, self.proc.pid)
            time.sleep(0.5)
            kernel.FreeConsole()
            kernel.SetConsoleCtrlHandler(None, False)
        else:
            self.proc.send_signal(signal.SIGTERM)
        try:
            return self.proc.wait(60)
        except subprocess.TimeoutExpired:
            return None

    def kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(30)
        if self.out:
            self.out.close()
            self.out = None


def instance(port: int) -> dict:
    return call(port, "GET", "/launcher/api/instance")[1]


def events(port: int) -> list[dict]:
    return call(port, "GET", "/launcher/api/eventlog?limit=5000")[1]["lines"]


def activity(port: int) -> list[dict]:
    return call(port, "GET", "/launcher/api/activity")[1]["recent"]


def serve_log(port: int) -> str:
    return "\n".join(line["text"] for line in call(port, "GET", "/launcher/api/logs?limit=20000")[1]["lines"])


# The launcher's families (src/launcher/artifact_scan.cpp) that take --ngram-native-sessions: the Qwen3.5 models.
QWEN35 = {"qwen3.8-27b", "qwen3.6-27b", "qwen3.5", "qwen3.6-35b-a3b", "qwen3.5-122b-a10b"}


def takes_lora(model: dict) -> bool:
    """Whether the server's option table gives the model --lora."""
    return "--lora" not in model["option_support"]["unsupported"]



def first_model(port: int) -> dict:
    """The model the groups configure: the first Qwen3.8-27B in --models (every check was written for it), else the
    first model of a known family, on which the checks of options it does not take are skipped by name."""
    library = wait_for(lambda: (lambda l: l if l.get("models") else None)(call(port, "GET", "/launcher/api/library")[1]), 30)
    if not library:
        raise RuntimeError("no model found in --models")
    known = [m for m in library["models"] if m["family"] != "unknown"]
    if not known:
        raise RuntimeError("no model of a supported family found in --models")
    return next((m for m in known if m["family"] == "qwen3.8-27b"), known[0])


def run_group(name: str, options, settings: dict, body, windowless: bool = False, extra: tuple[str, ...] = ()) -> None:
    """Starts a launcher on a fresh data folder and runs `body(launcher, port)` against it."""
    data = scratch(f"{name}-")
    log(f"== {name}: data folder {data}")
    (data / "infernix-launcher.json").write_text(json.dumps({"schema": 1, "settings": {
        "model_dirs": [options.models], "open_browser": False, **settings}}), encoding="utf-8")
    launcher = Launcher(Path(options.launcher), Path(options.fake), data, options.port, windowless, extra)
    try:
        launcher.start()
        check(f"{name}: the launcher starts with the stand-in server", True)
        body(launcher, options.port, data)
    except Exception as error:  # noqa: BLE001
        check(f"{name}: harness", False, repr(error))
    finally:
        launcher.kill()


# ---------------------------------------------------------------------------------------------
# Features


@contextmanager
def section(name: str):
    """A part of a group: an exception fails it and the group goes on."""
    try:
        yield
    except Exception as error:  # noqa: BLE001
        check(f"{name}: harness", False, repr(error))


def features(launcher: Launcher, port: int, data: Path) -> None:
    model = first_model(port)
    key = model["key"]
    default_alias = model["config"]["alias"]
    base = list(model["config"]["default_args"])
    fast = base + ["--fake-load-ms", "500"]
    cfg = f"/launcher/api/models/{key}"
    served = 0  # generation requests the server completed

    with section("The listen address"):
        # --port overrides the saved port (1234), and the web UI quotes the address actually in use.
        listen = call(port, "GET", "/launcher/api/state")[1].get("listen", {})
        check("the state names the address in use", listen == {"host": "127.0.0.1", "port": port, "address_missing": False},
              str(listen))

    with section("The folder and file picker"):
        # Browse beside a path box: POST fs lists folders, with files the files after them, and a file's path (one
        # not written yet too) lists its folder with the file's name as `selected`.
        picker = data / "picker"
        (picker / "sub").mkdir(parents=True, exist_ok=True)
        (picker / "a.json").write_bytes(b"{}\n")
        (picker / ".hidden.json").write_bytes(b"{}")

        def listing(path: Path, files: bool) -> dict:
            return call(port, "POST", "/launcher/api/fs", {"path": str(path), "files": files})[1] or {}

        def shown(found: dict) -> list:
            return [(entry["kind"], entry["name"], entry.get("size_bytes")) for entry in found.get("entries", [])]

        folders = listing(picker, False)
        check("a folder listing shows its folders only", shown(folders) == [("dir", "sub", None)], str(shown(folders)))
        both = listing(picker, True)
        check("...and with files its files after them, with their sizes (dot files left out)",
              shown(both) == [("dir", "sub", None), ("file", "a.json", 3)] and both.get("selected") is None,
              str(shown(both)))
        chosen = listing(picker / "a.json", True)
        check("a file's path lists its folder with the file selected",
              Path(chosen.get("path", "")) == picker and chosen.get("selected") == "a.json" and not chosen.get("error"),
              str(chosen)[:200])
        new = listing(picker / "requests.jsonl", True)
        check("...and so does a file not written yet",
              Path(new.get("path", "")) == picker and new.get("selected") == "requests.jsonl", str(new)[:200])
        missing = listing(picker / "no-such-folder" / "a.json", True)
        check("a path in a folder that does not exist is an error", bool(missing.get("error")) and
              missing.get("selected") is None, str(missing)[:200])

    with section("CORS preflight"):
        # A page on another origin that sends an API key asks for Authorization in its preflight, and a wildcard
        # Access-Control-Allow-Headers does not cover Authorization (Fetch), so it is named (audit 2026-11-18 F-2).
        status, _, response = call(port, "OPTIONS", "/v1/chat/completions", full=True,
                                   headers={"Origin": "http://example.com", "Access-Control-Request-Method": "POST",
                                            "Access-Control-Request-Headers": "authorization, content-type"})
        allowed = [h.strip().lower() for h in (response.getheader("Access-Control-Allow-Headers") or "").split(",")]
        check("a preflight asking for Authorization and Content-Type is allowed both",
              status == 204 and "authorization" in allowed and "content-type" in allowed, f"{status} {allowed}")

    with section("Model listing for coding tools"):
        # The fields other servers' clients read (llama.cpp, llama-swap, vLLM, LM Studio, OpenRouter).
        status, listed = call(port, "GET", "/v1/models")
        ids = [m["id"] for m in listed["data"]] if status == 200 else []
        entry = next((m for m in listed["data"] if m["id"] == default_alias), {}) if status == 200 else {}
        wanted = ["name", "display_name", "description", "context_length", "context_window", "max_model_len",
                  "max_context_length", "max_input_tokens", "max_tokens", "state", "capabilities",
                  "supported_parameters", "created_at"]
        architecture = entry.get("architecture")
        check("/v1/models carries the fields other servers' clients read",
              all(k in entry for k in wanted) and entry.get("status", {}).get("value") in ("loaded", "loading", "unloaded")
              and isinstance(architecture, dict) and "text" in architecture.get("input_modalities", [])
              and entry.get("meta", {}).get("n_ctx") == entry.get("context_length"), json.dumps(entry)[:240])
        status, bare = call(port, "GET", "/models")
        check("/models answers without /v1", status == 200 and [m["id"] for m in bare["data"]] == ids, str(status))
        anthropic = {"anthropic-version": "2023-06-01"}
        status, page = call(port, "GET", "/v1/models?limit=1", headers=anthropic)
        _, after = call(port, "GET", f"/v1/models?limit=1&after_id={ids[0]}", headers=anthropic) if ids else (0, {})
        _, before = call(port, "GET", f"/v1/models?before_id={ids[-1]}", headers=anthropic) if ids else (0, {})
        if len(ids) >= 2:
            check("Anthropic paging: limit, after_id, before_id, has_more, first_id and last_id",
                  status == 200 and [m["id"] for m in page["data"]] == ids[:1] and page["has_more"]
                  and page["first_id"] == page["last_id"] == ids[0] and [m["id"] for m in after["data"]] == ids[1:2]
                  and [m["id"] for m in before["data"]] == ids[:-1][-20:], f"{len(ids)} models")
        else:
            skip("Anthropic paging: limit, after_id, before_id, has_more, first_id and last_id",
                 f"paging needs two listed models; --models lists {len(ids)}")
        # Claude Code lists only ids containing "claude" or "anthropic".
        claude = {"User-Agent": "claude-cli/2.1.300 (external, cli)", **anthropic}
        status, seen = call(port, "GET", "/v1/models?limit=1000", headers=claude)
        seen_ids = [m["id"] for m in seen.get("data", [])] if status == 200 else []
        check("Claude Code sees every model under an id it keeps",
              len(seen_ids) == len(ids) and all("claude" in i.lower() or "anthropic" in i.lower() for i in seen_ids)
              and [m["display_name"] for m in seen["data"]] == ids, str(seen_ids[:2]))
        spelled = f"{default_alias}:claude-code"
        status, one = call(port, "GET", f"/v1/models/{spelled}", headers=anthropic)
        check("...which /v1/models/{id} answers", status == 200 and one.get("id") == spelled, str(status))
        status, _ = call(port, "POST", "/v1/messages", chat(spelled, 8), headers=anthropic)
        served += status == 200
        last = activity(port)[-1]
        check("...and a request may name", status == 200 and last.get("routed_by") == "name"
              and last.get("model_key") == key, f"{status} {last.get('routed_by')} {last.get('model_key')}")
        check("/v1/health answers", call(port, "GET", "/v1/health")[0] == 200)
        # Nothing stays loaded: the next section starts the model with its own configuration.
        call(port, "POST", "/launcher/api/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 30)

    with section("A route that never streams, asked to stream while its model loads"):
        # count_tokens answers JSON whatever `stream` says: the launcher used to start an event stream for the load
        # and relay only stream chunks, so the client got an empty stream (audit 2026-11-18 F-8).
        status, counted, response = call(port, "POST", "/v1/messages/count_tokens",
                                         {"model": default_alias, "stream": True,
                                          "messages": [{"role": "user", "content": "hi"}]},
                                         headers={"anthropic-version": "2023-06-01"}, full=True)
        check("count_tokens with stream true during a load answers its JSON",
              status == 200 and "application/json" in (response.getheader("Content-Type") or "")
              and isinstance(counted, dict) and counted.get("input_tokens") == 56,
              f"{status} {response.getheader('Content-Type')} {str(counted)[:120]}")
        # /v1/score (a --causal-scoring server) is proxied as a JSON-only route too.
        status, scored, response = call(port, "POST", "/v1/score",
                                        {"model": default_alias, "stream": True, "apply_chat_template": False,
                                         "prompt": "The capital of France is", "continuation": " Paris"},
                                        full=True)
        check("/v1/score is proxied and answers its JSON",
              status == 200 and "application/json" in (response.getheader("Content-Type") or "")
              and isinstance(scored, dict) and scored.get("object") == "score",
              f"{status} {response.getheader('Content-Type')} {str(scored)[:120]}")
        call(port, "POST", "/launcher/api/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 30)

    with section("llama.cpp endpoints (opt-in)"):
        check("off by default: /props, /models/load and /models/sse are not answered",
              call(port, "GET", "/props")[0] == 404 and call(port, "GET", "/models/sse")[0] == 404
              and call(port, "POST", "/models/load", {"model": default_alias})[0] == 404)
        call(port, "PUT", "/launcher/api/settings", {"llamacpp_api": True})
        entry = next(m for m in call(port, "GET", "/v1/models")[1]["data"] if m["id"] == default_alias)
        status, props = call(port, "GET", "/props?" + urllib.parse.urlencode({"model": default_alias}))
        settings = (props or {}).get("default_generation_settings", {}) if status == 200 else {}
        check("/props?model= describes a configuration as llama-server does, without loading it",
              status == 200 and settings.get("n_ctx") == entry["context_length"] and isinstance(props.get("total_slots"), int)
              and props.get("modalities", {}).get("vision") is False
              and props.get("chat_template_caps", {}).get("supports_tool_calls") is True
              and instance(port)["state"] == "idle", json.dumps(props)[:200])
        status, unknown = call(port, "GET", "/props?model=no-such-model")
        check("...and refuses an unknown id like llama-server (400)", status == 400 and "not found" in json.dumps(unknown),
              str(status))
        seen: list[dict] = []

        def watch() -> None:
            # /models/sse: one `data:` line per event, until a failed load's exit code arrives.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            conn.request("GET", "/models/sse")
            response, buffer, deadline = conn.getresponse(), "", time.monotonic() + 60
            while time.monotonic() < deadline and not any((e.get("data") or {}).get("exit_code") for e in seen):
                data = response.read1(65536)
                if not data:
                    break
                buffer += data.decode("utf-8", "replace")
                while "\n\n" in buffer:
                    block, buffer = buffer.split("\n\n", 1)
                    seen.extend(json.loads(line[6:]) for line in block.splitlines() if line.startswith("data: "))
            conn.close()

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        time.sleep(0.5)
        status, loaded = call(port, "POST", "/models/load", {"model": default_alias})
        ready = wait_for(lambda: instance(port)["state"] == "ready", 60)
        again, _ = call(port, "POST", "/models/load", {"model": default_alias})
        check("/models/load loads it, answering at once; a second load is refused (400)",
              status == 200 and loaded == {"success": True} and bool(ready) and again == 400, f"{status} {loaded} {again}")
        _, current = call(port, "GET", "/props")
        check("/props without a model describes the loaded one", (current or {}).get("model_alias") == default_alias,
              str((current or {}).get("model_alias")))
        status, unloaded = call(port, "POST", "/models/unload", {"model": default_alias})
        idle = wait_for(lambda: instance(port)["state"] == "idle", 30)
        again, _ = call(port, "POST", "/models/unload", {"model": default_alias})
        check("/models/unload stops it; unloading it again is refused (400)",
              status == 200 and unloaded == {"success": True} and bool(idle) and again == 400, f"{status} {again}")
        # A failed load reaches the stream as `unloaded` with a non-zero exit code.
        call(port, "PUT", f"{cfg}/config", {"args": base + ["--fake-load-ms", "300", "--fake-fail-load",
                                                               "cudaMalloc failed: out of memory"]})
        call(port, "POST", "/models/load", {"model": default_alias})
        watcher.join(40)
        statuses = [(e.get("data") or {}).get("status") for e in seen
                    if e.get("event") == "model_status" and e.get("model") == default_alias]
        check("/models/sse reports loading, loaded, unloaded and a failed load's exit code, and list changes",
              statuses[:3] == ["loading", "loaded", "unloaded"]
              and any((e.get("data") or {}).get("exit_code") for e in seen)
              and any(e.get("event") == "models_reload" and e.get("model") == "*" for e in seen), str(statuses))
        call(port, "POST", f"{cfg}/config/reset", {})
        wait_for(lambda: instance(port)["state"] in ("idle", "failed"), 30)
        call(port, "PUT", "/launcher/api/settings", {"llamacpp_api": False})
        check("...and turned off, the paths are not answered again", call(port, "GET", "/props")[0] == 404)

    with section("The model id, the environment"):
        # The model id, the environment.
        status, config = call(port, "PUT", f"{cfg}/config", {"args": fast, "alias": "fake-main",
                                                              "env": [{"name": "INFERNIX_FAKE_PROBE", "value": "main config"}]})
        check("the model id can be set", status == 200 and config["alias"] == "fake-main", str(config)[:160])
        ids = [m["id"] for m in call(port, "GET", "/v1/models")[1]["data"]]
        check("/v1/models lists it by that id", "fake-main" in ids and default_alias not in ids, str(ids))

    with section("A named configuration of the same artifact"):
        # A named configuration of the same artifact.
        status, named = call(port, "POST", f"{cfg}/configs", {"name": "Long context", "args": fast + ["--max-context", "65536"]})
        named_id, named_alias = named.get("id", ""), named.get("alias", "")
        check("a named configuration is created", status == 200 and named_id.startswith(key + "@") and
              named_alias == default_alias + "-long-context" and not named["is_default"], str(named)[:200])
        status, clash = call(port, "PUT", f"/launcher/api/models/{named_id}/config", {"alias": "FAKE-MAIN"})
        check("two configurations cannot share a model id", status == 400, str(clash)[:120])
        # The default configuration's own model id (fake-main) freed its derived id; a named one may take it, and
        # restoring the default must then be refused rather than make two configurations share an id (RX-918).
        status, taken = call(port, "PUT", f"/launcher/api/models/{named_id}/config", {"alias": default_alias})
        status_reset, refused = call(port, "POST", f"{cfg}/config/reset", {})
        check("restoring the default is refused while another configuration holds its derived id",
              status == 200 and status_reset == 400, f"{status}/{status_reset} {str(refused)[:120]}")
        call(port, "PUT", f"/launcher/api/models/{named_id}/config", {"alias": ""})
        ids = [m["id"] for m in call(port, "GET", "/v1/models")[1]["data"]]
        check("both configurations are listed", "fake-main" in ids and named_alias in ids, str(ids))

        status, body, response = call(port, "POST", "/v1/chat/completions", chat("fake-main", 8), full=True)
        served += status == 200
        check("a request by model id loads that configuration", status == 200 and instance(port)["model_key"] == key,
              str(body)[:120])
        check("...and is answered with X-Infernix-Request-Id", (response.getheader("X-Infernix-Request-Id") or "").isdigit())
        check("...with the configuration's environment", "INFERNIX_FAKE_PROBE=main config" in serve_log(port))
        status, body = call(port, "POST", "/v1/chat/completions", chat(named_alias.upper(), 8))
        served += status == 200
        now = instance(port)
        check("a request for the named configuration switches to it", status == 200 and now["model_key"] == named_id and
              "65536" in now["argv"] and now["config_name"] == "Long context", f"{now['model_key']} {now['config_name']}")
        last = activity(port)[-1]
        check("...routed by its name", last["routed_by"] == "name" and last["model_key"] == named_id, str(last)[:160])

    with section("Memory breakdown"):
        # The server's memory by part reaches the dashboard unchanged (the stand-in reports a dense model's).
        def memory() -> dict | None:
            status, metrics = call(port, "GET", "/launcher/api/metrics")
            return metrics.get("memory") if status == 200 and isinstance(metrics, dict) else None

        held = wait_for(memory, 10) or {}
        device = held.get("device") or {}
        parts = device.get("parts") or []
        keys = [part.get("key") for part in parts]
        check("/launcher/api/metrics carries the server's memory by part",
              {"weights", "kv_cache", "mtp_kv", "workspace", "cuda_graphs"} <= set(keys) and device.get("total_bytes", 0) > 0
              # `reserved` is free on the card (the plan's unallocated share), outside the process's memory.
              and (device.get("process_bytes") or 0) >= sum(part.get("bytes", 0) for part in parts
                                                            if part.get("key") != "reserved")
              and bool((held.get("host") or {}).get("parts")) and "ssd" in held and held["ssd"] is None, str(keys))

    with section("Script export and import, both shells"):
        # Script export and import, both shells.
        for shell in ("cmd", "sh"):
            status, script = call(port, "GET", f"{cfg}/script?shell={shell}")
            text = script.get("text", "") if isinstance(script, dict) else ""
            check(f"export as {shell}", status == 200 and "fake-main" in text and "INFERNIX_FAKE_PROBE" in text,
                  script.get("file_name", "") if isinstance(script, dict) else str(script)[:100])
            status, imported = call(port, "POST", "/launcher/api/scripts/import", {"text": text, "file_name": script["file_name"]})
            command = (imported or {}).get("commands", [{}])[0]
            check(f"...and imported back unchanged ({shell})",
                  status == 200 and (command.get("model") or {}).get("key") == key and command.get("alias") == "fake-main"
                  and command.get("args") == fast
                  and command.get("env") == [{"name": "INFERNIX_FAKE_PROBE", "value": "main config"}],
                  json.dumps(command)[:240])

    with section("Will it fit?"):
        # Will it fit? (The stand-in's plan fits up to 225,280 tokens of context.)
        status, plan = call(port, "POST", f"{cfg}/plan", {"args": fast + ["--max-context", "65536"]})
        check("a plan that fits", status == 200 and plan.get("fits") is True and plan.get("max_context") and
              plan.get("vram") and plan["vram"]["parts"], str(plan)[:200])
        # A LoRA adapter's factors are a part of the plan beside the weights, and count in what it plans.
        adapter_dir = scratch("lora-")
        status, plain = call(port, "POST", f"{cfg}/plan", {"args": fast + ["--max-context", "65536"]})
        status_lora, adapted = call(port, "POST", f"{cfg}/plan",
                                    {"args": fast + ["--max-context", "65536", "--lora", str(adapter_dir)]})
        labels = [part.get("label") for part in (adapted.get("vram") or {}).get("parts", [])]
        # The launcher leaves --lora out for a model that does not take it: there the LoRA checks are skipped by name, and
        # so is the sidecar's, whose 20 KiB is checked on the same models.
        lora = takes_lora(model)
        no_lora = f"{model['family']} does not take --lora"
        if lora:
            check("a LoRA adapter's VRAM is a part of the plan and of what it plans",
                  status == 200 and status_lora == 200 and "Adapters" in labels
                  and (adapted.get("vram") or {}).get("planned", 0) - (plain.get("vram") or {}).get("planned", 0)
                  == 318767104, str(labels))
        else:
            skip("a LoRA adapter's VRAM is a part of the plan and of what it plans", no_lora)
        # So is an ablation sidecar's direction (a dense 27B's 20 KiB), alone and beside a LoRA adapter's factors.
        sidecar = scratch("ablate-") / "cut.safetensors"
        sidecar.write_text("{}", encoding="utf-8")
        status_cut, cut = call(port, "POST", f"{cfg}/plan",
                               {"args": fast + ["--max-context", "65536", "--ablate", str(sidecar)]})
        status_both, both = call(port, "POST", f"{cfg}/plan", {"args": fast + [
            "--max-context", "65536", "--lora", str(adapter_dir), "--ablate", str(sidecar)]})

        def adapters(plan: dict) -> int | None:
            found = [part for part in (plan.get("vram") or {}).get("parts", []) if part.get("label") == "Adapters"]
            return found[0].get("bytes") if found else None

        planned = lambda plan: (plan.get("vram") or {}).get("planned", 0)  # noqa: E731
        if lora:
            check("an ablation sidecar's direction is the plan's Adapters part and counts in what it plans",
                  status_cut == 200 and status_both == 200 and adapters(cut) == 20480 and adapters(both) == 318767104 + 20480
                  and planned(cut) - planned(plain) == 20480 and planned(both) - planned(adapted) == 20480,
                  f"{adapters(cut)} {adapters(both)} {planned(cut) - planned(plain)} {planned(both) - planned(adapted)}")
        else:
            skip("an ablation sidecar's direction is the plan's Adapters part and counts in what it plans",
                 f"checked on the models that take --lora; {model['family']} does not")
        status, plan = call(port, "POST", f"{cfg}/plan", {"args": fast + ["--max-context", "250000"]})
        suggestions = plan.get("suggestions", [])
        first = suggestions[0] if suggestions and isinstance(suggestions[0], dict) else {}
        check("a plan that does not fit, with the largest context that fits first",
              status == 200 and plan.get("fits") is False and all(isinstance(s, dict) for s in suggestions)
              and f"{plan.get('max_context'):,}" in first.get("title", "")
              and first.get("changes") == [{"flag": "--max-context", "value": str(plan.get("max_context"))}],
              "; ".join(str(s.get("title") if isinstance(s, dict) else s) for s in suggestions))

    with section("Launch preview: an option given without the one it needs"):
        # infernix-serve refuses these pairs at startup; the preview says so while the form is edited.
        def warned(extra: list[str]) -> list[str]:
            status, preview = call(port, "POST", f"{cfg}/preview", {"args": base + extra})
            return preview.get("warnings", []) if status == 200 else [f"HTTP {status}"]

        alone = [
            (["--ssd-context-gib", "64"], "--ssd-context-gib needs --ssd-context-dir"),
            (["--ssd-context-dir", str(data)], "--ssd-context-dir needs --ssd-context-gib"),
            (["--ssd-context-gib-per-hour", "4"], "--ssd-context-gib-per-hour needs --ssd-context-gib"),
            (["--prefix-cache-save-mins", "30"], "--prefix-cache-save-mins needs a prefix cache file"),
            (["--ngram-native-sessions"], "--ngram-native-sessions needs --ngram-archive-mib"),
            (["--request-log-max-mib", "8"], "--request-log-max-mib needs --request-log-jsonl"),
            (["--request-log-keep", "2"], "--request-log-keep needs --request-log-max-mib"),
            (["--vision-offload", "on"], "--vision-offload on needs --vision"),
            (["--causal-scoring", "--max-context", "auto"], "--causal-scoring needs --max-context N"),
        ]
        if model["family"] not in QWEN35:
            # The preview leaves an option the model does not take out (named in its warnings) instead.
            alone = [(extra, want) for extra, want in alone if extra[0] != "--ngram-native-sessions"]
            skip("the preview names --ngram-native-sessions alone", f"{model['family']} does not take it")
        if any("does not take" in w and "--max-context" in w for w in warned(["--max-context", "auto"])):
            # A model that does not take --max-context auto (an offloaded Qwen4-35B-A3B) leaves it out, so a scoring
            # launch takes the server's default context and the pair has nothing to name.
            alone = [(extra, want) for extra, want in alone if extra[0] != "--causal-scoring"]
            skip("the preview names --causal-scoring with --max-context auto",
                 f"{model['family']} does not take --max-context auto here")
        if "--dynamic-ablation" in model["option_support"]["unsupported"]:
            # A model without the refusal gate (all but Inkling 2, Qwen4-35B-A3B and Qwen3.8-Flash-Next) leaves the
            # option out.
            left_out = warned(["--dynamic-ablation", "on"])
            check("the preview leaves --dynamic-ablation out where the gate does not run",
                  any("does not take these options" in w and "--dynamic-ablation" in w for w in left_out),
                  "; ".join(left_out))
        else:
            alone.append((["--dynamic-ablation", "on"], "--dynamic-ablation on needs --ablate"))
        unnamed = [want for extra, want in alone if not any(w.startswith(want) for w in warned(extra))]
        check("the preview names each", not unnamed, "; ".join(unnamed))
        together = warned(["--ssd-context-gib", "64", "--ssd-context-dir", str(data), "--ssd-context-gib-per-hour", "4",
                           "--prefix-cache-file", str(data / "prefix.cache"), "--prefix-cache-save-mins", "30",
                           "--ngram-archive-mib", "64", "--ngram-native-sessions",
                           "--request-log-jsonl", str(data / "requests.jsonl"), "--request-log-max-mib", "8",
                           "--request-log-keep", "2", "--vision", "--vision-offload", "on",
                           "--causal-scoring", "--max-context", "8192"])
        # Only the pairs' own warnings: a model's other needs (a Qwen4 model's n-gram volume) are not theirs.
        paired = [w for w in together if any(w.startswith(want) for _, want in alone)]
        check("...and none of them when both are given", not paired, "; ".join(paired))
        # An expert offload option keeps a resident model's experts offloaded (Qwen4-35B-A3B's NVFP4 artifacts), where the
        # server refuses --max-context auto: the preview says the launch leaves auto out, and why.
        if "--max-context" in base and base[base.index("--max-context") + 1] == "auto" and \
                model["family"] == "qwen4-35b-a3b" and not model.get("offloaded_experts"):
            offload = warned(["--expert-ram-mib", "20000"])
            check("an expert offload option leaves --max-context auto out, said as such",
                  any(w.startswith("--max-context auto is left out") for w in offload)
                  and not any("does not take" in w and "--max-context" in w for w in offload), "; ".join(offload))
        else:
            skip("an expert offload option leaves --max-context auto out", "not a resident Qwen4-35B-A3B")
        absent = warned(["--ssd-context-gib", "64", "--ssd-context-dir", str(data / "no-such-folder")])
        check("...and an SSD prefix cache folder that does not exist",
              any(w.startswith("--ssd-context-dir: folder not found") for w in absent), "; ".join(absent))

    with section("A server started above info is taken from /health at once"):
        # infernix-serve logs its "listening on" line at Info, so one started with --log-level warning never shows
        # it: the launcher then takes /health at once, not after the 30 s it gives a server without the line.
        call(port, "POST", "/launcher/api/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 30)
        call(port, "PUT", f"{cfg}/config", {"args": fast + ["--log-level", "warning"]})
        started = time.monotonic()
        status, _ = call(port, "POST", "/v1/chat/completions", chat("fake-main", 8))
        took = time.monotonic() - started
        served += status == 200
        check("a server started with --log-level warning is answered without the 30 s wait for its ready line",
              status == 200 and took < 15, f"{status} after {took:.1f} s")
        call(port, "POST", "/launcher/api/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 30)

    with section("Keep-alive while a model loads"):
        # Keep-alive while a model loads (the main configuration now takes 12 s to load).
        slow = base + ["--fake-load-ms", "12000"]
        call(port, "PUT", f"{cfg}/config", {"args": slow})
        status, kind, headers_at, pieces = stream(port, "/v1/chat/completions", chat("fake-main", 16, True))
        text = "".join(piece for _, piece in pieces)
        alive = [at for at, piece in pieces if ": loading" in piece]
        first_data = next((at for at, piece in pieces if "data: {" in piece), None)
        served += "[DONE]" in text
        check("a stream that waits for a load is answered at once", status == 200 and "text/event-stream" in kind and
              headers_at < 2.0, f"{status} {kind} after {headers_at:.1f} s")
        gaps = [b - a for a, b in zip([0.0] + alive, alive)]
        check("...with keep-alives every 5 s while it loads", len(alive) >= 2 and max(gaps) < 7.0,
              f"at {[round(a, 1) for a in alive]}")
        check("...then the model's stream", first_data is not None and first_data > 10 and "[DONE]" in text,
              f"first data at {first_data}")
        call(port, "POST", "/launcher/api/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 30)
        status, kind, headers_at, pieces = stream(port, "/v1/messages", {**chat("fake-main", 16, True)},
                                                  headers={"anthropic-version": "2023-06-01"})
        text = "".join(piece for _, piece in pieces)
        served += "message_stop" in text
        check("an Anthropic stream gets ping events while it loads", status == 200 and "event: ping" in text and
              text.index("event: ping") < text.find("message_start") and "message_stop" in text, text[:160])
        # The server answers a stream that waited for the load with a JSON error (it refuses a negative output
        # limit): the error event carries the server's message, not only its status.
        call(port, "POST", "/launcher/api/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 30)
        status, kind, headers_at, pieces = stream(port, "/v1/chat/completions", chat("fake-main", -1, True))
        text = "".join(piece for _, piece in pieces)
        check("a server's error answer to a stream that waited for the load keeps its message",
              status == 200 and '"error"' in text and "max_tokens must be at least 1" in text, text[:200])
        # ...and its class: Claude Code compacts for an invalid request, but retries an overloaded server.
        call(port, "POST", "/launcher/api/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 30)
        status, kind, headers_at, pieces = stream(port, "/v1/messages", chat("fake-main", -1, True),
                                                  headers={"anthropic-version": "2023-06-01"})
        text = "".join(piece for _, piece in pieces)
        check("...and its type, to an Anthropic client too",
              status == 200 and "event: error" in text and "invalid_request_error" in text and
              "overloaded_error" not in text, text[:200])
        # Compaction never streams (the server refuses it): asked to stream during a load, it gets the server's
        # own answer, its status and message, not a stream.
        call(port, "POST", "/launcher/api/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 30)
        status, kind, headers_at, pieces = stream(port, "/v1/responses/compact",
                                                  {"model": "fake-main", "input": "hello", "stream": True})
        text = "".join(piece for _, piece in pieces)
        check("compaction asked to stream during a load gets the server's own error answer",
              status == 400 and "text/event-stream" not in kind and "compaction is not supported" in text,
              f"{status} {kind} {text[:160]}")
        call(port, "PUT", f"{cfg}/config", {"args": base + ["--fake-load-ms", "300", "--fake-fail-load",
                                                               "cudaMalloc failed: out of memory"]})
        call(port, "POST", "/launcher/api/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 30)
        status, kind, headers_at, pieces = stream(port, "/v1/chat/completions", chat("fake-main", 16, True))
        text = "".join(piece for _, piece in pieces)
        check("a failed load ends the stream with an error event", status == 200 and '"error"' in text and
              "out of memory" in text, text[:200])

        # The failed load holds the model: coding tools' retries are refused at once, not loaded again.
        def loads() -> int:
            return sum(1 for e in events(port) if e["category"] == "model" and e["message"].startswith("loading "))

        loads_before = loads()
        started = time.monotonic()
        status, body, response = call(port, "POST", "/v1/chat/completions", chat("fake-main", 8), full=True)
        took, retry = time.monotonic() - started, response.getheader("Retry-After") or ""
        check("a model whose load failed is refused at once, with Retry-After over 60 s",
              status == 503 and took < 2.0 and retry.isdigit() and 60 < int(retry) <= 120 and
              "out of memory" in json.dumps(body), f"{status} after {took:.1f} s, Retry-After {retry!r}")
        status, kind, _, _ = stream(port, "/v1/messages", {**chat("fake-main", 16, True)},
                                    headers={"anthropic-version": "2023-06-01"})
        check("...a stream with an HTTP error (Anthropic 529), not an event stream",
              status == 529 and "text/event-stream" not in kind, f"{status} {kind}")
        check("...without loading it again", loads() == loads_before, f"{loads() - loads_before} more loads")
        call(port, "PUT", f"{cfg}/config", {"args": fast})
        status, _ = call(port, "POST", "/v1/chat/completions", chat("fake-main", 8))
        served += status == 200
        check("a changed configuration ends the hold", status == 200, str(status))

    with section("Responses compaction and cancel reach the server"):
        # The stand-in answers both as infernix-serve does; the launcher's own 404 has another code.
        status, body = call(port, "POST", "/v1/responses/compact", {"model": "fake-main", "input": "Hi"})
        check("/v1/responses/compact gets the server's refusal", status == 400 and
              ((body or {}).get("error") or {}).get("code") == "compaction_not_supported", str(body)[:160])
        status, body = call(port, "POST", "/v1/responses/resp_unknown/cancel", {})
        check("/v1/responses/{id}/cancel reaches the loaded server", status == 404 and
              ((body or {}).get("error") or {}).get("code") == "response_not_found", str(body)[:160])

    with section("Routes and the pin"):
        # Routes and the pin.
        call(port, "PUT", "/launcher/api/settings", {"model_routes": [{"pattern": "claude-*", "target": named_id}]})
        status, _ = call(port, "POST", "/v1/chat/completions", chat("claude-sonnet-4-5", 8))
        served += status == 200
        last = activity(port)[-1]
        check("a model route sends claude-* to its configuration", status == 200 and last["routed_by"] == "route" and
              last["model_key"] == named_id, str(last)[:160])
        # A route to a configuration that was deleted is skipped: the next matching route serves the name.
        call(port, "PUT", "/launcher/api/settings", {"model_routes": [{"pattern": "claude-*", "target": "gone@00000001"},
                                                                      {"pattern": "claude-*", "target": named_id}]})
        status, _ = call(port, "POST", "/v1/chat/completions", chat("claude-sonnet-4-5", 8))
        served += status == 200
        last = activity(port)[-1]
        check("a route to a deleted configuration is skipped for the next matching route",
              status == 200 and last["routed_by"] == "route" and last["model_key"] == named_id, str(last)[:160])
        call(port, "PUT", "/launcher/api/settings", {"model_routes": [{"pattern": "claude-*", "target": named_id}]})
        status, _ = call(port, "POST", "/v1/chat/completions", chat("gpt-4o", 8))
        served += status == 200
        last = activity(port)[-1]
        check("an unknown name goes to the loaded model", status == 200 and last["routed_by"] == "loaded" and
              last["model_key"] == named_id, str(last)[:160])
        # The web UI's chat names no model for "the loaded model"; the stand-in, as infernix-serve,
        # refuses a request without one.
        nameless = {key: value for key, value in chat("", 8, True).items() if key != "model"}
        status, _, _, pieces = stream(port, "/v1/chat/completions", nameless)
        text = "".join(piece for _, piece in pieces)
        served += "[DONE]" in text
        last = activity(port)[-1]
        check("a request that names no model goes to the loaded model, sent with its id",
              status == 200 and "[DONE]" in text and last["routed_by"] == "loaded" and last["model_key"] == named_id,
              f"{status} {text[:160]}")
        nameless = {key: value for key, value in chat("", 8).items() if key != "model"}
        status, body = call(port, "POST", "/v1/messages", nameless, headers={"anthropic-version": "2023-06-01"})
        served += status == 200
        check("...an Anthropic one too", status == 200 and (body or {}).get("model") == named_alias, str(body)[:160])
        # Rejecting names the launcher does not know leaves a request without a name to the loaded model.
        call(port, "PUT", "/launcher/api/settings", {"unknown_model": "reject"})
        status, body = call(port, "POST", "/v1/messages", nameless, headers={"anthropic-version": "2023-06-01"})
        served += status == 200
        check("...also while unknown names are rejected", status == 200 and (body or {}).get("model") == named_alias, str(body)[:160])
        status, _ = call(port, "POST", "/v1/chat/completions", chat("gpt-4o", 8))
        check("...which refuses the names", status == 404, str(status))
        call(port, "PUT", "/launcher/api/settings", {"unknown_model": "loaded"})
        # Settings saved while the model runs apply from its next load: until then the list says what the server runs with.
        named_config = f"/launcher/api/models/{named_id}/config"
        args_before = call(port, "GET", named_config)[1]["args"]
        entry = lambda: call(port, "GET", f"/v1/models/{named_alias}")[1]  # noqa: E731
        before = entry()
        plain = [a for i, a in enumerate(args_before) if a != "--max-context" and args_before[max(i - 1, 0)] != "--max-context"]
        call(port, "PUT", named_config, {"args": plain + ["--max-context", "4096"]})
        now = entry()
        check("/v1/models describes the running server, not settings saved since",
              before["state"] == now["state"] == "loaded" and now["context_length"] == before["context_length"] != 4096,
              f"{before['context_length']} then {now['context_length']}")
        call(port, "PUT", named_config, {"args": args_before})
        call(port, "PUT", "/launcher/api/settings", {"pin_loaded": True})
        status, _ = call(port, "POST", "/v1/chat/completions", chat("fake-main", 8))
        served += status == 200
        last = activity(port)[-1]
        check("the pin keeps the loaded model whatever a request names", status == 200 and last["routed_by"] == "pinned"
              and instance(port)["model_key"] == named_id and instance(port)["pinned"], str(last)[:160])
        call(port, "PUT", "/launcher/api/settings", {"pin_loaded": False, "model_routes": []})

    with section("Prompt progress"):
        # Prompt progress: a long prompt (about 100,000 tokens to the stand-in) takes seconds.
        long_prompt = {"model": named_alias, "stream": True, "max_tokens": 8, "return_progress": True,
                       "messages": [{"role": "user", "content": "word " * 80000}]}
        seen: list[dict] = []
        finished = threading.Event()

        def watch() -> None:
            while not finished.is_set():
                for record in activity(port):
                    if record["state"] == "running" and record["progress"]:
                        seen.append(record["progress"])
                time.sleep(0.3)

        watcher = threading.Thread(target=watch)
        watcher.start()
        status, kind, _, pieces = stream(port, "/v1/chat/completions", long_prompt)
        finished.set()
        watcher.join()
        text = "".join(piece for _, piece in pieces)
        served += "[DONE]" in text
        chunks = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
        progress = [c["prompt_progress"]["processed"] for c in chunks if "prompt_progress" in c]
        timings = [c["timings"] for c in chunks if "timings" in c]
        check("the server's prompt progress reaches the client", len(progress) >= 3 and progress == sorted(progress),
              f"{len(progress)} events")
        check("...and its timings", bool(timings) and timings[-1].get("predicted_n") == 8, str(timings[-1:])[:160])
        prefill = [p for p in seen if p["phase"] == "prefill" and p["processed_tokens"] < p["prompt_tokens"]]
        check("the dashboard sees the prompt's progress", len(prefill) >= 2 and prefill[-1]["processed_tokens"] >
              prefill[0]["processed_tokens"], f"{len(prefill)} readings")

    with section("API keys and sign-in"):
        # API keys and sign-in.
        status, api_key = call(port, "POST", "/launcher/api/keys", {"name": "check", "scope": "api"})
        secret = api_key.get("secret", "")
        check("an API key is created and shown once", status == 200 and secret.startswith("inx-") and len(secret) == 36 and
              "hash" not in json.dumps(call(port, "GET", "/launcher/api/settings")[1]["api_keys"]), secret[:8])
        check("with a key, /v1 needs one", call(port, "GET", "/v1/models")[0] == 401)
        check("...as a Bearer token", call(port, "GET", "/v1/models", headers={"Authorization": f"Bearer {secret}"})[0] == 200)
        check("...or as x-api-key", call(port, "GET", "/v1/models", headers={"x-api-key": secret})[0] == 200)
        check("the web UI still answers this computer", call(port, "GET", "/launcher/api/state")[0] == 200)
        # The client's own label, which the next request (without the key) repeats: Usage must still credit this one
        # to the key (DR-502: the launcher matches the server's rows by its own proxy id, not by label).
        status, _ = call(port, "POST", "/v1/chat/completions", chat(named_alias, 8),
                         headers={"x-api-key": secret, "X-Infernix-Request-Label": "check-shared-label"})
        served += status == 200
        check("requests are recorded with the key's name", status == 200 and activity(port)[-1]["key_name"] == "check")
        status, admin_key = call(port, "POST", "/launcher/api/keys", {"name": "admin", "scope": "admin"})
        nested = None
        for _ in range(256):
            nested = [nested]
        status, _ = call(port, "POST", "/launcher/api/session", {"key": admin_key["secret"], "extra": nested})
        check("sign-in applies the launcher JSON depth limit", status == 401)
        status, _ = call(port, "POST", "/v1/chat/completions", {**chat(named_alias, 8), "extra": nested},
                         headers={"x-api-key": secret})
        check("generation applies the launcher JSON depth limit before forwarding", status == 400)
        status, refused = call(port, "POST", "/launcher/api/session", {"key": secret})
        check("signing in needs an admin key", status == 401, str(refused)[:100])
        status, session, response = call(port, "POST", "/launcher/api/session", {"key": admin_key["secret"]}, full=True)
        cookie = response.getheader("Set-Cookie") or ""
        check("an admin key signs in with an HttpOnly cookie", status == 200 and session["signed_in"] and
              "HttpOnly" in cookie and "SameSite=Strict" in cookie, cookie[:60])
        for created in (api_key, admin_key):
            call(port, "DELETE", f"/launcher/api/keys/{created['key']['id']}")
        check("without keys, /v1 is open again", call(port, "GET", "/v1/models")[0] == 200)
        status, _ = call(port, "POST", "/v1/chat/completions", chat(named_alias, 8),
                         headers={"X-Infernix-Request-Label": "check-shared-label"})
        served += status == 200

    with section("Usage"):
        # Usage: every completed request once, by configuration and client.
        def usage_rows():
            return call(port, "GET", "/launcher/api/usage")[1]["rows"]

        counted = wait_for(lambda: (lambda rows: rows if sum(r["requests"] for r in rows) >= served else None)(usage_rows()), 10)
        rows = counted or usage_rows()
        total = sum(r["requests"] for r in rows)
        check("usage counts every request once", total == served, f"{total} counted, {served} served")
        check("a nonexistent or reversed date range is refused (RX-829)",
              call(port, "GET", "/launcher/api/usage?from=2026-02-30&to=2026-03-01")[0] == 400 and
              call(port, "GET", "/launcher/api/usage?from=2026-03-02&to=2026-03-01")[0] == 400)
        by_key = {r["client"] for r in rows if r["config_id"] == named_id}
        check("...by configuration and client", {r["config_id"] for r in rows} == {key, named_id} and "check" in by_key and
              all(r["prompt_tokens"] > 0 and r["output_tokens"] > 0 for r in rows), str(sorted(by_key)))
        keyed = sum(r["requests"] for r in rows if r["client"] == "check")
        check("...crediting a request to its own key when another shares its label", keyed == 1, f"{keyed} for the key")
        # The fake serve's requests are one generation each: decode produced every token after the first.
        check("...with the server's decode tokens", all(r["decode_tokens"] == r["output_tokens"] - r["requests"]
                                                        for r in rows),
              str([(r["output_tokens"], r["decode_tokens"], r["requests"]) for r in rows]))

    with section("Chats"):
        # Chats.
        chat_doc = {"title": "Check", "model": named_id, "options": {"temperature": None, "max_tokens": None,
                                                                     "thinking": True},
                    "messages": [{"id": "m1", "role": "user", "content": "Hi", "images": [], "reasoning": None,
                                  "stats": None, "model": None, "error": None, "t": 1}]}
        status, _ = call(port, "PUT", "/launcher/api/chats/check-1", chat_doc)
        listed = [c["id"] for c in call(port, "GET", "/launcher/api/chats")[1]]
        stored = call(port, "GET", "/launcher/api/chats/check-1")[1]
        check("a chat is stored and listed", status == 200 and "check-1" in listed and stored["messages"][0]["content"] == "Hi")
        check("...at revision 1", stored.get("revision") == 1 and
              next(c for c in call(port, "GET", "/launcher/api/chats")[1] if c["id"] == "check-1")["revision"] == 1)
        # A save made from an older copy is refused; a rename changes only the title.
        second = dict(stored, messages=stored["messages"] + [dict(stored["messages"][0], id="m2", content="More")])
        status, saved = call(port, "PUT", "/launcher/api/chats/check-1", second)
        check("a save of the stored revision is stored, one revision on", status == 200 and saved.get("revision") == 2,
              str(saved)[:160])
        status, refused = call(port, "PUT", "/launcher/api/chats/check-1", dict(stored, title="older copy"))
        check("a save made from an older revision is refused (409 chat_changed)",
              status == 409 and ((refused or {}).get("error") or {}).get("code") == "chat_changed", f"{status} {refused}")
        status, renamed = call(port, "POST", "/launcher/api/chats/check-1/rename", {"title": "Renamed"})
        now_stored = call(port, "GET", "/launcher/api/chats/check-1")[1]
        check("a rename keeps the stored turns", status == 200 and renamed.get("revision") == 3 and
              now_stored["title"] == "Renamed" and len(now_stored["messages"]) == 2, f"{status} {now_stored}"[:200])
        check("renaming a chat that is not stored is a 404",
              call(port, "POST", "/launcher/api/chats/check-none/rename", {"title": "x"})[0] == 404)
        status, rejected = call(port, "PUT", "/launcher/api/chats/check-1", dict(now_stored, title=None))
        check("a save with a title that is not text is refused and changes nothing",
              status == 400 and call(port, "GET", "/launcher/api/chats/check-1")[1]["title"] == "Renamed" and
              "check-1" in [c["id"] for c in call(port, "GET", "/launcher/api/chats")[1]], f"{status} {rejected}")
        call(port, "DELETE", "/launcher/api/chats/check-1")
        check("...and deleted", call(port, "GET", "/launcher/api/chats/check-1")[0] == 404)
        check("deleting a chat that is not there succeeds", call(port, "DELETE", "/launcher/api/chats/check-1")[0] == 200)

    with section("A configuration's idle unload"):
        # A configuration's idle unload (1 minute; the global setting is off).
        call(port, "PUT", f"/launcher/api/models/{named_id}/config", {"idle_unload_min": 1})
        status, _ = call(port, "POST", "/v1/chat/completions", chat(named_alias, 8))
        now = instance(port)
        planned = (now["idle_unload_at"] or 0) - (now["last_request_at"] or 0)
        check("the dashboard shows when the model unloads", status == 200 and 59000 <= planned <= 61000, str(planned))
        unloaded = wait_for(lambda: instance(port)["state"] == "idle", 150, 2)
        check("an idle configuration unloads after its minutes", bool(unloaded),
              next((e["message"] for e in reversed(events(port)) if "idle" in e["message"]), "no event"))
        call(port, "PUT", f"/launcher/api/models/{named_id}/config", {"idle_unload_min": None})

    with section("Deleting a named configuration; the default one stays"):
        # Deleting a named configuration; the default one stays.
        check("the default configuration cannot be deleted", call(port, "DELETE", f"{cfg}/config")[0] == 400)
        check("a named configuration can", call(port, "DELETE", f"/launcher/api/models/{named_id}/config")[0] == 200 and
              named_alias not in [m["id"] for m in call(port, "GET", "/v1/models")[1]["data"]])

    with section("LoRA adapters in a model folder"):
        # A folder with adapter_config.json and adapter_model.safetensors joins the library, matched to the dense
        # models of the base its config names, and its files can be deleted; a folder without the weights is none.
        folder = data / "adapters"
        adapter = folder / "Qwen3.8-27B-check-adapted"
        adapter.mkdir(parents=True)
        config = {"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3.8-27B", "r": 16, "lora_alpha": 32,
                  "target_modules": ["q_proj", "v_proj"]}
        (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
        (adapter / "adapter_model.safetensors").write_bytes(b"\0" * 4096)
        (folder / "no-weights").mkdir()
        (folder / "no-weights" / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
        dirs = call(port, "GET", "/launcher/api/settings")[1]["model_dirs"]
        call(port, "PUT", "/launcher/api/settings", {"model_dirs": dirs + [str(folder)]})

        def listed():
            return [a for a in call(port, "GET", "/launcher/api/library")[1].get("adapters", []) if a["name"] == adapter.name]

        found = (wait_for(listed, 30) or [None])[0]
        check("an adapter folder joins the library with its config",
              bool(found) and found["bytes"] == 4096 and found["config"]["rank"] == 16 and
              found["config"]["base_model"] == "Qwen/Qwen3.8-27B" and found["config"]["target_modules"] == ["q_proj", "v_proj"],
              str(found)[:200])
        library = call(port, "GET", "/launcher/api/library")[1]
        dense = sorted(m["key"] for m in library["models"] if m["family"] == "qwen3.8-27b" and not m.get("num_experts"))
        check("it fits the Qwen3.8-27B models in the folders", bool(found) and sorted(found["compatible_models"]) == dense,
              f"{found and found['compatible_models']} vs {dense}")
        check("a folder without the weights is no adapter", all(a["name"] != "no-weights" for a in library["adapters"]))
        if found:
            status, _ = call(port, "DELETE", f"/launcher/api/adapters/{found['key']}", {"confirm": "wrong"})
            check("deleting an adapter needs its folder name", status == 400 and (adapter / "adapter_model.safetensors").exists(),
                  str(status))
            status, _ = call(port, "DELETE", f"/launcher/api/adapters/{found['key']}", {"confirm": adapter.name})
            check("deleting it removes its files and its emptied folder", status == 200 and not adapter.exists(), str(status))
            check("and the library drops it", wait_for(lambda: not listed(), 30) is True)
        call(port, "PUT", "/launcher/api/settings", {"model_dirs": dirs})

    with section("Recent requests: filled tokens and the ablation gate"):
        # The server's request rows reach the dashboard unchanged: each one's prefilled tokens and, with an ablation
        # sidecar, the mode and which requests ran cut. The stand-in's gate cuts a prompt that says "fake-cut" (a
        # stock pass past the cache, then a cut pass from the root); Usage counts the server's prefilled tokens.
        name = "an ablation sidecar's gate on the dashboard"
        # The gate runs on Inkling 2, Qwen4-35B-A3B and Qwen3.8-Flash-Next only (the launcher leaves --dynamic-ablation
        # out elsewhere): the configured model when it takes it, else the first library model that does.
        library_models = call(port, "GET", "/launcher/api/library")[1].get("models", [])
        gate_model = next((m for m in [model] + library_models if m["family"] != "unknown"
                           and "--dynamic-ablation" not in m["option_support"]["unsupported"]), None)
        if gate_model is None:
            skip(name, "no model in --models takes --dynamic-ablation (Inkling 2, Qwen4-35B-A3B, Qwen3.8-Flash-Next)")
        else:
            sidecar = scratch("gate-") / "gated.safetensors"
            sidecar.write_text("{}", encoding="utf-8")
            gate_fast = list(gate_model["config"]["default_args"]) + ["--fake-load-ms", "500"]
            status, gated = call(port, "POST", f"/launcher/api/models/{gate_model['key']}/configs",
                                 {"name": "Gated", "args": gate_fast + ["--ablate", str(sidecar), "--dynamic-ablation", "on"]})
            gated_id, gated_alias = gated.get("id", ""), gated.get("alias", "")
            plain = call(port, "POST", "/v1/chat/completions", chat(gated_alias, 8))[0]
            cut_request = chat(gated_alias, 8)
            cut_request["messages"][0]["content"] = "fake-cut"
            cut_status = call(port, "POST", "/v1/chat/completions", cut_request)[0]

            def settled() -> dict | None:
                status, metrics = call(port, "GET", "/launcher/api/metrics")
                rows = metrics.get("requests", []) if status == 200 and isinstance(metrics, dict) else []
                return metrics if len(rows) >= 2 and rows[-1].get("ablated") is True else None

            metrics = wait_for(settled, 15) or {}
            stock_row, cut_row = (metrics.get("requests") or [{}, {}])[-2:]
            gate = cut_row.get("ablation_gate") or {}
            check("the server's ablation mode reaches the dashboard",
                  status == 200 and plain == 200 and cut_status == 200 and (metrics.get("engine") or {}).get("ablation") == "dynamic",
                  f"{status} {plain} {cut_status} {(metrics.get('engine') or {}).get('ablation')}")
            check("...a request the gate let through ran stock, its prefilled tokens the prompt past the cache",
                  stock_row.get("ablated") is False and (stock_row.get("ablation_gate") or {}).get("cut") is False
                  and stock_row.get("prefilled_tokens") == stock_row.get("prompt_tokens", 0) - stock_row.get("reused", 0),
                  str(stock_row)[:240])
            check("...one it cut ran cut, both passes counted",
                  cut_row.get("ablated") is True and gate.get("cut") is True
                  and gate.get("cut_prefill_tokens") == cut_row.get("prompt_tokens")
                  and cut_row.get("prefilled_tokens") == gate.get("stock_prefill_tokens", 0) + gate.get("cut_prefill_tokens", 0),
                  str(cut_row)[:240])
            filled = sum(row.get("prefilled_tokens", 0) for row in (stock_row, cut_row))
            counted = wait_for(lambda: [r for r in call(port, "GET", "/launcher/api/usage")[1]["rows"]
                                        if r["config_id"] == gated_id and r["requests"] >= 2], 10) or []
            check("...and Usage counts the server's prefilled tokens",
                  len(counted) == 1 and counted[0]["prefill_tokens"] == filled, f"{counted} vs {filled}")
            call(port, "POST", "/launcher/api/unload", {})
            wait_for(lambda: instance(port)["state"] == "idle", 30)
            call(port, "DELETE", f"/launcher/api/models/{gated_id}/config")

    code = launcher.stop()
    check("features: an orderly stop", code == 0, str(code))
    saved = json.loads((data / "infernix-launcher-usage.json").read_text(encoding="utf-8"))
    check("usage is saved when the launcher stops", bool(saved), str(saved)[:120])


# ---------------------------------------------------------------------------------------------
# Watchdog


def watchdog(launcher: Launcher, port: int, data: Path, skip_ram: bool) -> None:
    model = first_model(port)
    key, alias = model["key"], model["config"]["alias"]
    base_args = list(model["config"]["default_args"])
    status, _ = call(port, "PUT", f"/launcher/api/models/{key}/config", {"args": base_args + ["--fake-load-ms", "500"]})
    check("stand-in configuration saved", status == 200)

    status, body = call(port, "POST", "/v1/chat/completions", chat(alias, 16))
    check("a request loads the model", status == 200, str(body)[:100])
    lines = events(port)
    check("the event log records the load", any(e["category"] == "model" and "is ready" in e["message"] for e in lines))
    api = [e for e in lines if e["category"] == "api" and e["fields"]["path"] == "/v1/chat/completions"]
    check("the event log records the request's metadata",
          bool(api) and api[-1]["fields"]["status"] == 200 and api[-1]["fields"]["model_key"] == key
          and api[-1]["fields"]["bytes_out"] > 0, json.dumps(api[-1]["fields"]) if api else "none")
    events_file = Path(call(port, "GET", "/launcher/api/state")[1]["logs"]["events_file"])
    check("the event log file is beside the memory file", events_file.parent == data and events_file.exists(),
          str(events_file))

    def incident_after(first: int, kind: str, timeout: float):
        return wait_for(lambda: (lambda i: i if i["incident"] and i["incident"]["kind"] == kind and
                                 i["instance"] > first and i["state"] == "ready" else None)(instance(port)), timeout)

    # A crash: restarted automatically.
    before = instance(port)
    try:
        call(before["port"], "POST", "/fake/crash", {}, timeout=5)
    except OSError:
        pass
    after = incident_after(before["instance"], "crash", 30)
    check("a crash is detected and the model restarted", bool(after) and after["incident"]["restarted"],
          (after or instance(port))["incident"] and (after or instance(port))["incident"]["message"])

    # An idle server is left alone, however long it waits (both timeouts are 10 s here).
    before = instance(port)
    time.sleep(15)
    now = instance(port)
    check("an idle server keeps running past the timeouts",
          now["instance"] == before["instance"] and now["state"] == "ready", f"instance {now['instance']}")

    # A lock-up while idle is only noted; a request that then waits on it ends it.
    call(before["port"], "POST", "/fake/hang", {}, timeout=5)
    time.sleep(24)  # three unanswered polls, each up to its 5 s read timeout
    now = instance(port)
    noted = [e for e in events(port) if e["category"] == "watchdog" and "while idle" in e["message"]]
    check("an idle server that stops answering is noted and left running",
          now["instance"] == before["instance"] and now["state"] == "ready" and bool(noted),
          noted[-1]["message"] if noted else "no notice")
    waiting = {}

    def waits_on_it():
        try:
            waiting["status"] = call(port, "POST", "/v1/chat/completions", chat(alias, 8), timeout=120)[0]
        except OSError as error:
            waiting["status"] = repr(error)

    started = time.monotonic()
    waiter = threading.Thread(target=waits_on_it)
    waiter.start()
    after = incident_after(before["instance"], "hang", 60)
    waiter.join(60)
    check("a request waiting on a locked-up server gets it ended and the model restarted", bool(after),
          f"{time.monotonic() - started:.0f} s; {after and after['incident']['message']}")
    check("...and that request fails rather than hangs", waiting.get("status") not in (None, 200), str(waiting))

    # A stall: requests running, no tokens.
    before = instance(port)
    stream_result = {}

    def long_stream():
        try:
            stream_result["status"] = call(port, "POST", "/v1/chat/completions", chat(alias, 4000, True), timeout=120)[0]
        except OSError as error:
            stream_result["status"] = repr(error)

    thread = threading.Thread(target=long_stream)
    thread.start()
    time.sleep(1.5)
    call(before["port"], "POST", "/fake/stall", {}, timeout=5)
    after = incident_after(before["instance"], "stall", 60)
    check("a stall is detected and the model restarted", bool(after), after and after["incident"]["message"])
    thread.join(30)

    # The fourth failure within 15 minutes is not restarted.
    before = instance(port)
    try:
        call(before["port"], "POST", "/fake/crash", {}, timeout=5)
    except OSError:
        pass
    failed = wait_for(lambda: (lambda i: i if i["state"] == "failed" and i["instance"] == before["instance"] else None)(
        instance(port)), 30)
    time.sleep(2)
    now = instance(port)
    check("the restart limit holds (3 in 15 minutes)",
          bool(failed) and now["state"] == "failed" and not now["incident"]["restarted"], now["incident"]["action"])
    status, _ = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
    check("the next request loads it again", status == 200, str(status))
    # Incidents carry their kind; notices (an idle server not answering) have none.
    kinds = [e["fields"]["kind"] for e in events(port)
             if e["category"] == "watchdog" and isinstance(e.get("fields"), dict) and "kind" in e["fields"]]
    check("every incident is in the event log", kinds == ["crash", "hang", "stall", "crash"], str(kinds))

    # The limit is each configuration's own: another one that crashes now is restarted.
    status, other = call(port, "POST", f"/launcher/api/models/{key}/configs",
                         {"name": "Other", "args": base_args + ["--fake-load-ms", "300"]})
    status, _ = call(port, "POST", "/v1/chat/completions", chat(other["alias"], 8))
    before = instance(port)
    try:
        call(before["port"], "POST", "/fake/crash", {}, timeout=5)
    except OSError:
        pass
    after = incident_after(before["instance"], "crash", 30)
    check("another configuration's crash is restarted after the first one's limit",
          status == 200 and bool(after) and after["incident"]["restarted"], str(after and after["incident"]["action"]))

    # A load that does not fit in VRAM: the server's own message, and suggestions.
    kv = ("automatic KV capacity requires 11215218944 bytes total (10141477120 bytes minimum Engine runtime "
          "reservation + 1073741824 bytes automatic headroom), but only 9738125312 bytes are available after weights")
    # A fixed context above what the stand-in's plan fits (225,280 tokens): the 27B's default `--max-context auto`
    # leaves the server to size the context, and then no lower one is suggested (launch_plan.cpp, the plan's fit).
    failing = [a for a in base_args] + ["--fake-load-ms", "300", "--fake-fail-load", kv]
    if "--max-context" in failing:
        failing[failing.index("--max-context") + 1] = "262144"
    else:
        failing += ["--max-context", "262144"]
    call(port, "PUT", f"/launcher/api/models/{key}/config", {"args": failing})
    call(port, "POST", "/launcher/api/unload", {})
    wait_for(lambda: instance(port)["state"] in ("idle", "failed"), 30)
    status, body = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
    # The suggestions come from the server's plan, made after the refusal (a second or so).
    incident = wait_for(lambda: (lambda i: i if i and i.get("kind") == "vram" and i.get("phase") == "load" else None)(
        instance(port)["incident"]), 15, 0.2) or {}
    suggestions = incident.get("suggestions", [])
    check("a VRAM shortfall refuses the request with the server's reason", status == 503 and "KV capacity" in json.dumps(body),
          str(body)[:160])
    check("...and is reported with suggested changes", len(suggestions) >= 2, "; ".join(s["title"] for s in suggestions))
    lower = next((s for s in suggestions if any(c["flag"] == "--max-context" for c in s["changes"])), None)
    check("one suggestion lowers the context to what the server's plan fits",
          bool(lower) and lower is suggestions[0] and "225,280" in lower["title"], lower and lower["title"])
    # IC-D20: applied one after the other, as the banner's Apply does, every suggestion holds, and so does an edit saved
    # since the failure.
    call(port, "PUT", f"/launcher/api/models/{key}/config", {"args": failing + ["--log-level", "debug"]})
    wanted = [c for s in suggestions for c in s["changes"]]
    saved: dict = {}
    for suggestion in suggestions:
        if suggestion["changes"]:
            status, saved = call(port, "PUT", f"/launcher/api/models/{key}/config", {"changes": suggestion["changes"]})
    args = saved.get("args", [])
    held = [args[i + 1] == c["value"] for c in wanted for i, a in enumerate(args[:-1]) if a == c["flag"]]
    check("the suggestions applied one after the other all hold, with an edit saved since the failure",
          status == 200 and len(wanted) >= 2 and len(held) == len(wanted) and all(held) and "--log-level" in args,
          f"{wanted} in {args}")

    # infernix-serve binds its port exclusively. An automatic port another program takes in the
    # moment before the server binds it (the stand-in refuses its port once) is retried, unreported.
    marker = data / "port-taken-once"
    call(port, "PUT", f"/launcher/api/models/{key}/config",
         {"args": base_args + ["--fake-load-ms", "300"],
          "env": [{"name": "INFERNIX_FAKE_BIND_FAIL_ONCE", "value": str(marker)}]})
    call(port, "POST", "/launcher/api/unload", {})
    wait_for(lambda: instance(port)["state"] in ("idle", "failed"), 30)
    status, _ = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
    retried = [e["message"] for e in events(port) if e["category"] == "model" and "was taken by another program" in e["message"]]
    now = instance(port)
    check("an automatic port taken before the server bound it is retried on another, unreported",
          status == 200 and marker.exists() and len(retried) == 1 and now["state"] == "ready" and not now["incident"],
          retried[-1] if retried else f"{status}, no retry")
    # A fixed port another program holds: refused with the server's words and advice.
    holder = socket.socket()
    if WINDOWS:
        holder.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    call(port, "PUT", f"/launcher/api/models/{key}/config", {"args": base_args + ["--fake-load-ms", "300"], "env": []})
    call(port, "PUT", "/launcher/api/settings", {"child_port": holder.getsockname()[1]})
    call(port, "POST", "/launcher/api/unload", {})
    wait_for(lambda: instance(port)["state"] in ("idle", "failed"), 30)
    status, body = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
    incident = wait_for(lambda: (lambda i: i if i and i.get("kind") == "port" else None)(instance(port)["incident"]),
                        10, 0.2) or {}
    titles = [s["title"] for s in incident.get("suggestions", [])]
    check("a fixed port another program holds is refused with the server's reason and advice",
          status == 503 and "port is in use" in json.dumps(body)
          and titles[:1] == ["Let the launcher choose the server's port"], f"{status} {titles}")
    call(port, "PUT", "/launcher/api/settings", {"child_port": 0})
    status, _ = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
    check("...and back on the automatic port it loads at once (changed settings end the hold)", status == 200, str(status))
    holder.close()

    # RAM floor: the launcher ends a load that eats the computer's RAM.
    if not skip_ram:
        _, telemetry = call(port, "GET", "/launcher/api/telemetry")
        samples = telemetry.get("samples", []) if isinstance(telemetry, dict) else []
        available_mib = samples[-1]["ram"]["available"] >> 20 if samples else 0
        if available_mib > 16384:
            floor = available_mib - 2048
            call(port, "PUT", "/launcher/api/settings", {"load_ram_floor_mib": floor})
            hogging = [a for a in base_args] + ["--fake-load-ms", "15000", "--fake-hog-mib", "6144"]
            call(port, "PUT", f"/launcher/api/models/{key}/config", {"args": hogging})
            # A saved configuration applies at the next load.
            call(port, "POST", "/launcher/api/unload", {})
            wait_for(lambda: instance(port)["state"] in ("idle", "failed"), 30)
            status, body = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
            # The incident is recorded once the server's fit plan answers (up to 20 s, on the supervisor's thread),
            # after the client's 503, as for a VRAM shortfall above.
            incident = wait_for(lambda: (lambda i: i if i and i.get("kind") == "ram" else None)(
                instance(port)["incident"]), 25, 0.2) or {}
            check("the RAM floor ends a load and suggests changes",
                  status == 503 and incident.get("kind") == "ram" and bool(incident.get("suggestions")),
                  f"{status} {incident.get('message')}")
            call(port, "PUT", "/launcher/api/settings", {"load_ram_floor_mib": 2048})
        else:
            check("RAM floor (skipped: under 16 GiB free)", True)

    # Request contents, off by default.
    call(port, "PUT", f"/launcher/api/models/{key}/config", {"args": base_args + ["--fake-load-ms", "300"]})
    requests_file = Path(call(port, "GET", "/launcher/api/state")[1]["logs"]["requests_file"])
    check("no request contents by default", not requests_file.exists())
    call(port, "PUT", "/launcher/api/settings", {"log_bodies": True})
    status, _ = call(port, "POST", "/v1/chat/completions", chat(alias, 12, True))
    # The record is written as the exchange is released, just after the client's last byte.
    wait_for(lambda: requests_file.exists() and requests_file.stat().st_size > 0, 10, 0.2)
    record = json.loads(requests_file.read_text(encoding="utf-8").splitlines()[-1]) if requests_file.exists() else {}
    check("request contents when asked", status == 200 and record.get("request", {}).get("max_tokens") == 12
          and "data:" in record.get("response", ""), str(record)[:160])
    call(port, "PUT", "/launcher/api/settings", {"log_bodies": False})

    # The log folder moves at once.
    moved = data / "moved-logs"
    call(port, "PUT", "/launcher/api/settings", {"log_dir": str(moved)})
    call(port, "GET", "/v1/models")
    logs = call(port, "GET", "/launcher/api/state")[1]["logs"]
    check("the log folder can be changed", Path(logs["events_file"]).parent == moved and
          (moved / "infernix-launcher.log").exists(), logs["events_file"])

    code = launcher.stop()
    check("watchdog: an orderly stop", code == 0, str(code))
    text = (moved / "infernix-launcher.log").read_text(encoding="utf-8")
    check("the stop is in the event log", "shutting down" in text)


# ---------------------------------------------------------------------------------------------
# A console without a window (Windows)


def windowless(launcher: Launcher, port: int, data: Path) -> None:
    """Started by a program that gives it a console without a window, the launcher still shares its
    console with the server, so an unload stops the server in order instead of at the stop timeout."""
    model = first_model(port)
    key, alias = model["key"], model["config"]["alias"]
    call(port, "PUT", f"/launcher/api/models/{key}/config",
         {"args": list(model["config"]["default_args"]) + ["--fake-load-ms", "300"]})
    status, _ = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
    check("windowless: a request loads the model", status == 200, str(status))
    started = time.monotonic()
    call(port, "POST", "/launcher/api/unload", {})
    idle = wait_for(lambda: instance(port)["state"] == "idle", 30, 0.1)
    seconds = time.monotonic() - started
    # The stand-in writes "server stopped" only when the stop signal reaches it (not when ended).
    check("windowless: an unload stops the server in order", bool(idle) and "server stopped" in serve_log(port),
          f"idle after {seconds:.1f} s (stop timeout 10 s)")
    code = launcher.stop()
    check("windowless: an orderly stop", code == 0, str(code))


def cutoff(launcher: Launcher, port: int, data: Path) -> None:
    """A server that crashes in the middle of an answer: the client's stream ends with the protocol's error event,
    not as a complete answer (its own group: the crash counts toward the watchdog's restart limit)."""
    model = first_model(port)
    key, alias = model["key"], model["config"]["alias"]
    call(port, "PUT", f"/launcher/api/models/{key}/config", {"args": list(model["config"]["default_args"]) +
                                                              ["--fake-load-ms", "500"]})
    status, _ = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
    check("cutoff: a request loads the model", status == 200, str(status))
    before = instance(port)
    cut: dict = {}
    reader = threading.Thread(target=lambda: cut.update(
        result=stream(port, "/v1/chat/completions", chat(alias, 4000, True))), daemon=True)
    reader.start()
    time.sleep(2.0)  # the stream is under way (a token every 6.7 ms)
    try:
        call(before["port"], "POST", "/fake/crash", {}, timeout=5)
    except OSError:
        pass
    reader.join(60)
    status, _, _, pieces = cut.get("result", (0, "", 0.0, []))
    text = "".join(piece for _, piece in pieces)
    check("cutoff: a stream the server's crash cut off ends with an error event, not [DONE]",
          status == 200 and '"error"' in text and "ended the stream early" in text and "[DONE]" not in text,
          f"{status} ...{text[-200:]!r}")
    code = launcher.stop()
    check("cutoff: an orderly stop", code == 0, str(code))


def autoload(launcher: Launcher, port: int, data: Path) -> None:
    """With autoload on, the launcher loads the default model by itself once its first scan has found
    it, however long the server's --help takes before that scan (12 s here: a cold first start)."""
    model = first_model(port)
    key = model["key"]
    code = launcher.stop()
    launcher.kill()
    check("autoload: the first launcher stops", code == 0, str(code))
    memory = json.loads((data / "infernix-launcher.json").read_text(encoding="utf-8"))
    memory["settings"].update({"autoload": True, "default_model": key})
    (data / "infernix-launcher.json").write_text(json.dumps(memory), encoding="utf-8")
    os.environ["INFERNIX_FAKE_HELP_DELAY_MS"] = "12000"
    try:
        launcher.start()
    finally:
        del os.environ["INFERNIX_FAKE_HELP_DELAY_MS"]
    ready = wait_for(lambda: (lambda i: i if i["state"] == "ready" else None)(instance(port)), 60)
    failed = [e["message"] for e in events(port) if e.get("level") == "error"]
    check("autoload: the default model loads after a slow first scan",
          bool(ready) and ready["model_key"] == key and not failed,
          f"instance {ready}, errors {failed}")
    code = launcher.stop()
    check("autoload: an orderly stop", code == 0, str(code))


# ---------------------------------------------------------------------------------------------


def attach(launcher: Launcher, port: int, data: Path) -> None:
    """An infernix-serve the launcher did not start, attached read-only (docs/launcher.md, "Attach to a running
    server")."""
    model = first_model(port)
    key, alias = model["key"], model["config"]["alias"]
    call(port, "PUT", f"/launcher/api/models/{key}/config",
         {"args": list(model["config"]["default_args"]) + ["--fake-load-ms", "300"]})
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    free = holder.getsockname()[1]
    holder.close()
    outside_log = data / "outside-serve.log"
    outside_out = open(outside_log, "ab")
    outside = subprocess.Popen([str(launcher.fake), "artifact.infernix", "--host", "127.0.0.1", "--port", str(free),
                                "--model-id", "outside-model"],
                               stdin=subprocess.DEVNULL, stdout=outside_out, stderr=subprocess.STDOUT)
    api = "/launcher/api"
    try:
        up = wait_for(lambda: _answers(free), 30, 0.2)
        check("attach: the outside server starts", bool(up))
        with section("attach: refusals"):
            status, body = call(port, "POST", f"{api}/attach", {"port": port})
            check("attach: the launcher's own port is refused", status == 400 and "own port" in str(body), str(body))
            holder = socket.socket()
            holder.bind(("127.0.0.1", 0))
            silent = holder.getsockname()[1]
            holder.close()
            status, body = call(port, "POST", f"{api}/attach", {"port": silent})
            check("attach: a port nothing answers on is refused", status == 400 and "nothing answers" in str(body),
                  str(body))
            status, _ = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
            status, body = call(port, "POST", f"{api}/attach", {"port": free})
            check("attach: refused while a model of its own runs", status == 400 and "unload" in str(body), str(body))
            call(port, "POST", f"{api}/unload", {})
            wait_for(lambda: instance(port)["state"] in ("idle", "failed"), 30)
        with section("attach: attached"):
            for _ in range(3):  # served before the attach: not the launcher's
                call(free, "POST", "/v1/chat/completions", chat("outside-model", 8))
            status, body = call(port, "POST", f"{api}/attach", {"port": free, "log_file": str(outside_log)})
            now = wait_for(lambda: (lambda i: i if i["state"] == "ready" else None)(instance(port)), 40, 0.2) or {}
            check("attach: the outside server is attached and ready",
                  status == 200 and now.get("attached") is True and now.get("alias") == "outside-model" and
                  now.get("pid") is None and now.get("port") == free, json.dumps(now)[:300])
            first = now.get("instance")
            _, models = call(port, "GET", "/v1/models")
            ids = [m.get("id") for m in (models or {}).get("data", [])]
            check("attach: /v1/models lists the attached model first", ids[:1] == ["outside-model"], str(ids[:4]))
            status, _ = call(port, "POST", "/v1/chat/completions", chat("outside-model", 8))
            check("attach: a request naming its model is served", status == 200, str(status))
            body = chat("", 8)
            del body["model"]
            status, _ = call(port, "POST", "/v1/chat/completions", body)
            routed = [a.get("routed_by") for a in activity(port)]
            check("attach: a request naming no model is served by it", status == 200 and "attached" in routed,
                  f"{status} {routed[:4]}")

            def counted() -> int:
                rows = call(port, "GET", f"{api}/usage")[1]["rows"]
                return sum(row["requests"] for row in rows if row["config_id"] == f"attached:{free}")

            wait_for(lambda: counted() >= 2, 10, 0.3)
            time.sleep(1.5)  # another reading of its rows
            check("attach: Usage counts the two requests of the launcher, not the three before the attach",
                  counted() == 2, str(counted()))
            metrics = wait_for(lambda: (lambda m: m if isinstance(m, dict) and m.get("live") else None)(
                call(port, "GET", f"{api}/metrics")[1]), 10, 0.3)
            check("attach: its metrics reach the dashboard", bool(metrics))
            log_text = wait_for(lambda: (lambda t: t if "listening on" in t else None)(serve_log(port)), 10, 0.3)
            check("attach: its log file is followed", bool(log_text))
            status, body = call(port, "POST", "/v1/chat/completions", chat(alias, 8))
            check("attach: a request for another model is refused (409), not loaded",
                  status == 409 and "attached" in json.dumps(body), f"{status} {str(body)[:200]}")
            status, body = call(port, "POST", f"{api}/models/{key}/load", {})
            check("attach: a load of another model is refused", status == 400 and "attached" in str(body), str(body))
            status, body = call(port, "POST", f"{api}/restart", {})
            check("attach: a restart is refused", status == 400 and "did not start" in str(body), str(body))
            time.sleep(1.0)
            after = instance(port)
            check("attach: still attached, the same instance",
                  after.get("state") == "ready" and after.get("attached") and after.get("instance") == first,
                  json.dumps(after)[:200])
        with section("attach: detach"):
            call(port, "POST", f"{api}/unload", {})
            idle = wait_for(lambda: instance(port)["state"] == "idle", 20, 0.2)
            check("attach: Unload detaches it, and the server keeps running", bool(idle) and outside.poll() is None and
                  _answers(free), f"idle {bool(idle)}, exit {outside.poll()}")
        with section("attach: a lock-up detaches it"):
            status, _ = call(port, "POST", f"{api}/attach", {"port": free})
            wait_for(lambda: instance(port)["state"] == "ready", 40, 0.2)
            try:
                call(free, "POST", "/fake/hang", {}, timeout=3)
            except OSError:
                pass
            failed = wait_for(lambda: (lambda i: i if i["state"] == "failed" else None)(instance(port)), 40, 0.5) or {}
            time.sleep(3.0)
            later = instance(port)
            messages = [e["message"] for e in events(port)]
            check("attach: a server that stops answering is detached, not restarted",
                  failed.get("incident", {}) is not None and later.get("state") == "failed" and
                  outside.poll() is None and any("does not restart a server it did not start" in m for m in messages),
                  json.dumps(later)[:300])
    finally:
        if outside.poll() is None:
            outside.kill()
            outside.wait(30)
        outside_out.close()
    code = launcher.stop()
    check("attach: an orderly stop", code == 0, str(code))


def _answers(port: int) -> bool:
    try:
        return call(port, "GET", "/health", timeout=2)[0] == 200
    except OSError:
        return False


def takeover(launcher: Launcher, port: int, data: Path) -> None:
    """Take control in place, restart, switch, unload, and take over directly at startup."""
    model = first_model(port)
    api = "/launcher/api"

    def free_port() -> int:
        with socket.socket() as holder:
            holder.bind(("127.0.0.1", 0))
            return holder.getsockname()[1]

    def ready(target: int, previous: int = 0) -> dict:
        def current():
            row = instance(target)
            return row if row["state"] == "ready" and row["pid"] != previous else None
        return wait_for(current, 20, 0.2) or {}

    def outside(server_port: int) -> subprocess.Popen:
        output = data / f"outside-{server_port}.log"
        with output.open("wb") as log_file:
            process = subprocess.Popen([str(launcher.fake.resolve()), "relative model.infernix", "--port", str(server_port),
                                        "--model-id", "outside-model", "--fake-load-ms", "150"], cwd=data,
                                       stdin=subprocess.DEVNULL, stdout=log_file, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0)
        last = ""

        def started():
            nonlocal last
            if process.poll() is not None:
                return True
            try:
                status, body = call(server_port, "GET", "/health", timeout=2)
                last = f"HTTP {status} {body}"
                return status == 200
            except OSError as error:
                last = repr(error)
                return False

        if not wait_for(started, 10, 0.2) or process.poll() is not None:
            last += f" (exit {process.poll()})"
            if process.poll() is None:
                process.kill()
            process.wait(10)
            raise RuntimeError(f"outside server did not start: {last}, {output.read_text(errors='replace')[-500:]}")
        return process

    server_port = free_port()
    args = {"port": server_port, "take_control": True}
    original = outside(server_port)
    other = Launcher(launcher.exe, launcher.fake, scratch("other-owner-"), free_port())
    try:
        other.start()
        status, _ = call(port, "POST", f"{api}/attach", {**args, "take_control": "true"})
        check("takeover: only an explicit boolean grants control", status == 400 and original.poll() is None)
        status, body = call(port, "POST", f"{api}/attach", args)
        first = ready(port) if status == 200 else {}
        check("takeover: same live PID and original command", first.get("controlled") and
              first.get("pid") == original.pid and first["argv"][1] == "relative model.infernix",
              str(first or body)[:300])
        if not first:
            return
        status, _ = call(other.port, "POST", f"{api}/attach", args)
        check("takeover: no second owner", status == 400 and original.poll() is None)
        status, _ = call(port, "POST", "/v1/chat/completions", chat("outside-model", 8))
        check("takeover: serves requests in place", status == 200 and original.poll() is None)
        status, _ = call(port, "POST", f"{api}/restart", {})
        after = ready(port, original.pid)
        check("takeover: orderly restart replays original command and port", status == 200 and
              original.poll() == 0 and after.get("controlled") and after.get("argv") == first["argv"] and
              after.get("port") == server_port and after.get("alias") == "outside-model", str(after)[:300])
        status, _ = call(other.port, "POST", f"{api}/attach", args)
        check("takeover: launcher children cannot be claimed", status == 400 and _answers(server_port))
        try:
            call(server_port, "POST", "/fake/crash", {}, timeout=5)
        except OSError:
            pass  # the server closes the connection while exiting
        recovered = ready(port, after["pid"])
        check("takeover: watchdog recovers the same invocation", recovered.get("controlled") and
              recovered.get("argv") == first["argv"] and (recovered.get("incident") or {}).get("restarted"),
              str(recovered)[:300])
        status, _ = call(port, "POST", "/v1/chat/completions", chat(model["config"]["alias"], 8))
        check("takeover: switching to a library model releases the original port",
              status == 200 and instance(port)["model_key"] == model["key"] and not _answers(server_port))
        call(port, "POST", f"{api}/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 15)
        check("takeover: second launcher exits", other.stop() == 0)
    finally:
        other.kill()
        if original.poll() is None:
            original.kill()
            original.wait(10)

    server_port = free_port()
    original = outside(server_port)
    try:
        status, _ = call(port, "POST", f"{api}/attach", {"port": server_port, "take_control": True})
        if status == 200 and ready(port).get("pid") == original.pid:
            call(port, "POST", f"{api}/unload", {})
        check("takeover: Unload stops the original cleanly",
              bool(wait_for(lambda: original.poll() == 0 and instance(port)["state"] == "idle", 15)))
        # What a taken-over server writes to its log just before it ends is why it ended.
        crashing = outside(crash_port := free_port())
        crash_log = data / "outside-crash.log"
        crash_log.write_text("", encoding="utf-8")
        status, _ = call(port, "POST", f"{api}/attach", {"port": crash_port, "take_control": True, "log_file": str(crash_log)})
        held = ready(port)
        time.sleep(1.2)  # the log is read once a second: the line below comes between two readings
        with crash_log.open("a", encoding="utf-8") as lines:
            lines.write(time.strftime("%Y-%m-%d %H:%M:%S") + ".000  ERROR  engine  the last words of this server\n")
        try:
            call(crash_port, "POST", "/fake/crash", {}, timeout=5)
        except OSError:
            pass
        told = wait_for(lambda: (lambda i: i if i and str(crash_port) in i["model_key"] else None)(instance(port).get("incident")),
                        20, 0.2) or {}
        check("takeover: a crash names the last error of the server's log", status == 200 and bool(held) and
              crashing.wait(10) != 0 and "the last words of this server" in told.get("message", ""), str(told)[:240])
        ready(port, held.get("pid", 0))
        call(port, "POST", f"{api}/unload", {})
        wait_for(lambda: instance(port)["state"] == "idle", 15)
        check("takeover: launcher exits", launcher.stop() == 0)
    finally:
        if original.poll() is None:
            original.kill()
            original.wait(10)

    server_port = free_port()
    original = outside(server_port)
    startup = Launcher(launcher.exe, launcher.fake, data, port, extra=("--take-over", str(server_port)))
    try:
        memory = data / "infernix-launcher.json"
        saved = json.loads(memory.read_text(encoding="utf-8"))
        saved["settings"]["autoload"] = True
        saved["settings"]["default_model"] = model["key"]
        memory.write_text(json.dumps(saved), encoding="utf-8")
        startup.start()
        check("takeover: startup serves the running process ahead of autoload", instance(port).get("pid") == original.pid)
        check("takeover: launcher shutdown stops that process cleanly", startup.stop() == 0 and original.poll() == 0)
    finally:
        startup.kill()
        if original.poll() is None:
            original.kill()
            original.wait(10)


GROUPS = ("features", "watchdog", "windowless", "autoload", "cutoff", "attach", "takeover")


def selected_groups(text: str) -> list[str]:
    """The groups --groups names, or an argument error for an unknown name or an empty selection."""
    groups = [g.strip() for g in text.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise SystemExit(f"launcher_check.py: unknown group(s) {', '.join(unknown)}; the groups are {', '.join(GROUPS)}")
    if not groups:
        raise SystemExit(f"launcher_check.py: no group selected; the groups are {', '.join(GROUPS)}")
    return groups


def run_groups(options: argparse.Namespace, groups: list[str]) -> None:
    if "windowless" in groups and not WINDOWS:
        skip("windowless", "runs on Windows only")
    if "features" in groups:
        run_group("features", options, {"load_timeout_s": 60, "drain_timeout_s": 5, "stop_timeout_s": 10}, features)
    if "watchdog" in groups:
        run_group("watchdog", options, {"hang_timeout_s": 10, "stall_timeout_s": 10, "load_timeout_s": 60,
                                        "drain_timeout_s": 5, "stop_timeout_s": 10},
                  lambda launcher, port, data: watchdog(launcher, port, data, options.skip_ram))
    if "windowless" in groups and WINDOWS:
        run_group("windowless", options, {"load_timeout_s": 60, "stop_timeout_s": 10}, windowless, windowless=True)
    if "autoload" in groups:
        run_group("autoload", options, {"load_timeout_s": 60, "stop_timeout_s": 10}, autoload)
    if "cutoff" in groups:
        run_group("cutoff", options, {"load_timeout_s": 60, "stop_timeout_s": 10}, cutoff)
    if "attach" in groups:
        run_group("attach", options, {"load_timeout_s": 60, "stop_timeout_s": 10, "hang_timeout_s": 10}, attach)
    if "takeover" in groups:
        run_group("takeover", options, {"load_timeout_s": 60, "stop_timeout_s": 10}, takeover)


def main() -> int:
    global run_root
    parser = argparse.ArgumentParser()
    parser.add_argument("--launcher", required=True)
    parser.add_argument("--fake", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--port", type=int, default=1238)
    parser.add_argument("--groups", default=",".join(GROUPS))
    parser.add_argument("--skip-ram", action="store_true")
    parser.add_argument("--keep", action="store_true", help="keep the run's temporary folder")
    options = parser.parse_args()
    groups = selected_groups(options.groups)   # before anything is created or started
    run_root = Path(tempfile.mkdtemp(prefix="infernix-launcher-check-"))
    log(f"temporary folder {run_root}")
    try:
        run_groups(options, groups)
    finally:
        if options.keep:
            log(f"kept {run_root}")
        else:
            # A file still held after the launchers were killed means a process the run started outlived them.
            check("the run's temporary folder is removed", remove_tree(run_root), str(run_root))
    failed = [r for r in results if not r[1]]
    log(f"SUMMARY: {len(results) - len(failed)} passed, {len(failed)} failed, {len(skipped)} skipped")
    for name, _, detail in failed:
        log(f"  FAILED {name}: {detail}")
    for name, reason in skipped:
        log(f"  SKIPPED {name}: {reason}")
    if not [r for r in results if not r[0].startswith("the run's temporary folder")]:
        log(f"nothing ran for --groups {options.groups}: that is not a pass")
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
