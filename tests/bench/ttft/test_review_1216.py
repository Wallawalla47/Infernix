"""Regression tests for the 16 December defect review of the TTFT campaign, report and fixtures."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.artifact.schema import ResourceSpec
from tools.artifact.writer import ArtifactWriter
from tools.bench import run_serve_ttft_campaign as campaign
from tools.bench.artifact_parts import declared_parts
from tools.bench.ttft.execution import RequestHandle
from tools.bench.ttft.report import CampaignData, load_campaign, summarize_campaign
from tools.infernix_serve.client import ProtocolEvent, ProtocolRequest, ServeExchangeResult
from tools.streaming_http.client import HttpExchangeResult, HttpResponseHead


@pytest.fixture
def ram(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private tmpfs stand-in: dd is a file copy and symlinks are copies (Windows has no dd or symlinks)."""
    root = tmp_path / "ram"
    monkeypatch.setattr(campaign, "RAM_WEIGHTS_ROOT", root)
    monkeypatch.setattr(os, "statvfs",
                        lambda _path: SimpleNamespace(f_bavail=10**9, f_frsize=4096), raising=False)

    def dd(command: list[str], **_kwargs: object) -> SimpleNamespace:
        fields = dict(item.split("=", 1) for item in command[1:] if "=" in item)
        shutil.copyfile(fields["if"], fields["of"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(campaign.subprocess, "run", dd)
    monkeypatch.setattr(os, "symlink", lambda target, link, *a, **k: shutil.copyfile(target, link))
    return root


PAYLOAD = bytes(range(251)) * 110


class PreparedResponse:
    """A streaming exchange that replays the given protocol events."""

    body_bytes = 20
    body = b"{}"
    cancel_ns = None

    def __init__(self, events, *, protocol="openai_chat"):
        self.request = ProtocolRequest(protocol, "/test", {})
        self.events = events

    def execute(self, *, on_sent, on_body_sent, on_event, on_headers=None):
        on_sent(1_000_000)
        on_body_sent(2_000_000)
        if on_headers is not None:
            on_headers(HttpResponseHead(200, "OK", {}, 2_500_000))
        for event in self.events:
            on_event(event)
        return ServeExchangeResult(
            protocol=self.request.protocol, body_bytes=self.body_bytes,
            http=HttpExchangeResult(sent_ns=1_000_000, body_sent_ns=2_000_000, ended_ns=20_000_000, status=200),
            events=self.events)


def sharded_artifact(path: Path) -> list[str]:
    """A real four-file v3 artifact: the entry and three declared continuation parts."""
    with ArtifactWriter(
        path, [ResourceSpec("data", len(PAYLOAD))],
        components={"text": {"config": {}, "resources": {"data": "data"}}}, bindings={}, max_file_bytes=12288,
    ) as writer:
        writer.write_object("data", PAYLOAD)
    return [f"{path.name}.part-{index:04d}" for index in (1, 2, 3)]


def test_staging_copies_every_declared_continuation_part(tmp_path: Path, ram: Path) -> None:
    """RX-497: only the entry was copied, and the engine then failed on the missing .part-0001."""
    source = tmp_path / "models" / "sharded.infernix"
    source.parent.mkdir()
    parts = sharded_artifact(source)
    assert [path.name for path in declared_parts(source)] == parts

    staged, record = campaign._stage_weights(source)

    assert record["parts"] == parts
    assert [path.name for path in declared_parts(staged)] == parts
    assert all((staged.parent / name).is_file() for name in parts)
    assert record["total_bytes"] == source.stat().st_size + sum((source.parent / name).stat().st_size for name in parts)
    # Reuse needs every file: a missing part is staged again, not trusted.
    (staged.parent / parts[1]).unlink()
    campaign._stage_weights(source)
    assert (staged.parent / parts[1]).is_file()


def test_staging_preflights_the_whole_set(tmp_path: Path, ram: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "sharded.infernix"
    sharded_artifact(source)
    monkeypatch.setattr(os, "statvfs", lambda _path: SimpleNamespace(f_bavail=5, f_frsize=4096), raising=False)  # room for the entry, not the set
    with pytest.raises(campaign.CampaignError, match="insufficient /dev/shm"):
        campaign._stage_weights(source)


def test_a_companion_removed_from_the_source_leaves_the_stage(tmp_path: Path, ram: Path) -> None:
    """DR-470: stale companion links kept a drafter the source no longer has beside it."""
    source = tmp_path / "models" / "flash.infernix"
    source.parent.mkdir()
    source.write_bytes(b"primary")
    drafter = source.parent / "drafter.infernix"
    drafter.write_bytes(b"drafter")
    staged, _ = campaign._stage_weights(source)
    assert (staged.parent / "drafter.infernix").is_file()

    drafter.unlink()
    campaign._stage_weights(source)

    assert not (staged.parent / "drafter.infernix").exists()
    assert staged.read_bytes() == b"primary"


def test_a_wedged_runner_is_killed_at_the_case_deadline(tmp_path: Path) -> None:
    """DR-439: the per-request timeout cannot interrupt a runner that is itself stuck."""
    command = [sys.executable, "-c", "import time; time.sleep(120)"]
    with pytest.raises(campaign.CampaignError, match="case deadline"):
        campaign._run_client(command, tmp_path / "progress.log", 1.0)


def run_artifact(case: str, ttft_ns: int) -> dict:
    return {
        "artifact_type": "infernix_serve_ttft_run", "schema_version": 1, "case": case, "profile_label": "p",
        "status": "constructed", "constructed": True, "server": {"model": "m"}, "notes": {},
        "requests": [{"role": "resume", "outcome": "success", "ttft_ns": ttft_ns}],
    }


def test_attempts_the_campaign_rejected_do_not_enter_the_statistics(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """DR-438: a nonzero runner's artifact still read as a constructed run with a successful request."""
    from tools.bench.ttft import report

    raws = []
    plans = []
    for sample, ttft in ((1, 1_000_000), (2, 900_000_000)):
        raw = tmp_path / "raw" / f"s{sample}.json"
        raw.parent.mkdir(exist_ok=True)
        raw.write_text(json.dumps(run_artifact("c", ttft)))
        raws.append(raw)
        plans.append({"case": "c", "profile": "p", "sample": sample, "raw": str(raw),
                      "progress": str(tmp_path / f"p{sample}"), "serve_log": str(tmp_path / f"l{sample}")})
    (tmp_path / "manifest.json").write_text(json.dumps({
        "artifact_type": "infernix_serve_ttft_campaign", "schema_version": 2,
        "run_count": 2, "case_count": 1, "plans": plans}))
    (tmp_path / "failures.json").write_text(json.dumps([{"case": "c", "profile": "p", "sample": 2,
                                                         "phase": "request_outcome", "raw": str(raws[1])}]))
    monkeypatch.setattr(report, "_validate_run_artifact", lambda *_a: None)
    monkeypatch.setattr(report, "attach_generation_diagnostics", lambda *_a: None)

    data = load_campaign(tmp_path)
    by_sample = {run["_sample"]: run for run in data.runs}
    assert by_sample[1]["constructed"] is True
    assert by_sample[2]["constructed"] is False and by_sample[2]["_campaign_rejected"] is True
    summary = summarize_campaign(data)
    assert [group["median_ttft_ns"] for group in summary["ttft_groups"]] == [1_000_000]


def test_a_baseline_with_other_serve_options_is_disclosed_by_option(tmp_path: Path) -> None:
    """DR-429: same profile name, another context length and prefill chunk."""
    def data(common: list[str], profile: list[str]) -> CampaignData:
        manifest = {"model_profile": "m", "kv_dtype": None, "profile_kv_dtypes": {"p": "fp8"},
                    "common_args": common, "profile_args": {"p": profile}}
        return CampaignData(tmp_path, manifest, [], [], [], [])

    summary = summarize_campaign(
        data(["--kv-dtype", "fp8"], ["--max-context", "65536", "--prefill-chunk=2048"]),
        data(["--kv-dtype", "fp8", "--log-stats-interval-ms", "0"], ["--max-context", "8192"]))
    (difference,) = summary["comparison_qualification"]["profile_argument_differences"]
    assert difference["profile_label"] == "p"
    assert difference["options"] == {
        "--max-context": {"current": "65536", "baseline": "8192"},
        "--prefill-chunk": {"current": "2048", "baseline": None},
    }
    same = summarize_campaign(data(["--kv-dtype", "fp8"], ["--max-context", "8192"]),
                              data(["--kv-dtype=fp8"], ["--max-context=8192"]))
    assert same["comparison_qualification"]["profile_argument_differences"] == []


def test_media_sidecar_reuse_requires_the_complete_bytes(tmp_path: Path) -> None:
    """DR-863: a short file left by an interrupted write was kept under the digest of the full data URL."""
    import hashlib

    from tools.bench import run_serve_ttft

    url = "data:image/png;base64," + "A" * 200
    digest = hashlib.sha256(url.encode()).hexdigest()
    directory = tmp_path / "run-media"
    directory.mkdir()
    (directory / f"{digest}.data-url").write_bytes(url.encode()[:20])  # torn

    stored = run_serve_ttft._externalize_media({"image": url}, directory)

    assert stored["image"]["sha256"] == digest
    assert (directory / f"{digest}.data-url").read_bytes() == url.encode()
    assert not list(directory.glob("*.tmp-*"))
    again = run_serve_ttft._externalize_media({"image": url}, directory)  # an intact file is reused as is
    assert again == stored


def test_the_report_cannot_overwrite_the_request_log_it_reads(tmp_path: Path) -> None:
    """DR-872: a run with the same --output and --request-log-jsonl replaced the log with its failure report."""
    from tools.bench import run_serve_ttft

    log = tmp_path / "requests.jsonl"
    log.write_text('{"event": "kept"}\n', encoding="utf-8")
    for output in (log, tmp_path / "requests.jsonl.2", tmp_path / "." / "requests.jsonl"):
        with pytest.raises(SystemExit):
            run_serve_ttft.main(["--base-url", "http://127.0.0.1:1", "--case", "cold-short",
                                 "--profile-label", "wrong", "--output", str(output),
                                 "--request-log-jsonl", str(log)])
    assert log.read_text(encoding="utf-8") == '{"event": "kept"}\n'
    assert not (tmp_path / "requests.jsonl.2").exists()


def test_optional_telemetry_cannot_stop_the_report_and_log_discovery_is_literal(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DR-881, DR-873, DR-440."""
    from tools.bench.ttft.diagnostics import REQUEST_LOG_SCHEMA_VERSION, _log_segments, attach_generation_diagnostics

    def event(name: str, **fields) -> dict:
        return {"artifact_type": "infernix_serve_request_log", "schema_version": REQUEST_LOG_SCHEMA_VERSION,
                "event": name, **fields}

    log = tmp_path / "run[2].jsonl"
    log.write_text(json.dumps(event("throughput", server_instance_id=["not", "a", "string"])) + "\n")
    run = {"requests": [{"role": "a"}]}
    assert attach_generation_diagnostics(run, log) is None  # no TypeError: the telemetry is ambiguous, not fatal
    assert run["global_diagnostics"]["reason"] == "ambiguous_server_instance"

    (tmp_path / "run[2].jsonl.1").write_text("")
    (tmp_path / "run[2].jsonl.\u00b2").write_text("")  # a superscript two is not a rotation number
    (tmp_path / "run[2].jsonl.2").write_text("")
    assert [p.name for p in _log_segments(log)] == ["run[2].jsonl.2", "run[2].jsonl.1", "run[2].jsonl"]

    failing = {"requests": [{"role": "a"}]}
    log.write_text(json.dumps(event("throughput", server_instance_id="s", host_work=5)) + "\n")
    from tools.bench.ttft import diagnostics

    def explode(_events):
        raise TypeError("unhashable type")

    monkeypatch.setattr(diagnostics, "_global_runtime_observations", explode)
    error = attach_generation_diagnostics(failing, log)
    assert failing["requests"][0]["diagnostics"]["status"] == "unavailable"
    assert "analysis failed: TypeError" in error


def test_scheduling_transitions_of_another_schema_are_discarded_and_counted() -> None:
    """DR-440."""
    from tools.bench.ttft.diagnostics import REQUEST_LOG_SCHEMA_VERSION, _scheduling_observations

    identity = {"server_instance_id": "s", "engine_request_id": 7, "request": {"request_id": 3}}
    request = {"role": "a", "diagnostics": {"status": "available", "server_instance_id": "s", "engine_request_id": 7,
                                            "service_request_id": 3, "scheduling": {"replay_restores": 0}}}
    events = [
        {"event": "request_scheduling", "schema_version": REQUEST_LOG_SCHEMA_VERSION, "steady_ns": 2, **identity},
        {"event": "request_scheduling", "schema_version": REQUEST_LOG_SCHEMA_VERSION - 1, "steady_ns": 1, **identity},
    ]
    result = _scheduling_observations([request], events)
    assert result["incompatible_scheduling_events"] == 1
    assert [e["steady_ns"] for e in request["diagnostics"]["scheduling_transitions"]] == [2]


class NonStreamExchange:
    body_bytes = 20
    body = b"{}"
    cancel_ns = None

    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.request = ProtocolRequest("openai_chat", "/test", {}, stream=False)
        self.status, self.headers, self.response_body = status, headers, body

    def execute(self, *, on_sent, on_body_sent, on_event, on_headers=None):
        on_sent(1_000_000)
        on_body_sent(2_000_000)
        return ServeExchangeResult(
            protocol="openai_chat", body_bytes=20,
            http=HttpExchangeResult(sent_ns=1_000_000, body_sent_ns=2_000_000, ended_ns=9_000_000,
                                    status=self.status, headers=self.headers, body=self.response_body))


def nonstream_record(status: int, headers: dict[str, str], body: bytes) -> dict:
    handle = RequestHandle("subject", 0, NonStreamExchange(status, headers, body), None)
    handle.start()
    handle.wait_done(2)
    return handle.as_record()


def test_a_nonstream_response_must_be_the_protocols_json_envelope() -> None:
    """DR-327: a 200 HTML proxy page, a 204 and a foreign JSON object are not generations."""
    json_type = {"content-type": "application/json; charset=utf-8"}
    ok = nonstream_record(200, json_type, b'{"choices": [{"message": {"content": "x"}}]}')
    assert ok["outcome"] == "nonstream_success" and ok["protocol_error"] is None
    for status, headers, body in (
        (200, {"content-type": "text/html"}, b"<html>sign in</html>"),
        (204, {}, b""),
        (200, json_type, b"not json"),
        (200, json_type, b'{"choices": []}'),
        (200, json_type, b'["choices"]'),
    ):
        bad = nonstream_record(status, headers, body)
        assert bad["outcome"] == "protocol_error", (status, body)
        assert bad["protocol_error"]


def test_anthropic_prompt_size_counts_every_cache_class() -> None:
    """DR-328: input_tokens excludes the cache reads and creations, so a warm and a cold prompt differed."""
    def usage(**counters):
        events = [
            ProtocolEvent("accepted", "message_start", 3_000_000,
                          payload={"message": {"usage": {"output_tokens": 0, **counters}}}),
            ProtocolEvent("model_output", "delta", 5_000_000, output="x"),
            ProtocolEvent("metadata", "message_delta", 12_000_000, payload={"usage": {"output_tokens": 4}}),
            ProtocolEvent("terminal", "message_stop", 15_000_000),
        ]
        handle = RequestHandle("subject", 0, PreparedResponse(events, protocol="anthropic_messages"), None)
        handle.start()
        handle.wait_done(2)
        return handle.as_record()["usage"]

    cold = usage(input_tokens=100, cache_creation_input_tokens=900, cache_read_input_tokens=0)
    warm = usage(input_tokens=100, cache_creation_input_tokens=0, cache_read_input_tokens=900)
    assert cold["input_tokens"] == warm["input_tokens"] == 1000
    assert (cold["uncached_input_tokens"], warm["cache_read_input_tokens"]) == (100, 900)
    assert usage(input_tokens=20) == {"input_tokens": 20, "output_tokens": 4}


def test_a_failing_progress_callback_cannot_strand_a_request() -> None:
    """DR-344: a callback exception before the worker started left cancel() waiting on a thread that never ran."""
    import socket
    import threading

    from tools.infernix_serve.client import PreparedServeExchange
    from tools.streaming_http.client import PreparedExchange
    import http.client

    def handle_with(callback):
        transport, peer = socket.socketpair()
        connection = http.client.HTTPConnection("test")
        connection.sock = transport
        raw = PreparedExchange(connection, "POST", "/test", b"{}", {"Content-Length": "2"})
        prepared = PreparedServeExchange(ProtocolRequest("openai_chat", "/test", {}), b"{}", raw)
        return RequestHandle("gated", 0, prepared, callback), peer, connection

    for failing_stage in ("request.started", "request.gate_wait"):
        def callback(stage, _ns, _fields, failing_stage=failing_stage):
            if stage == failing_stage:
                raise RuntimeError("diagnostic sink failed")

        handle, peer, connection = handle_with(callback)
        gate = threading.Event()
        try:
            handle.start(gate)  # did not raise
            handle.cancel()
            handle.wait_done(2)  # settles: the worker was started and saw the cancellation
            assert handle.as_record()["outcome"] == "cancelled"
            assert handle.progress_error == "RuntimeError: diagnostic sink failed"
        finally:
            gate.set()
            peer.close()
            connection.close()


def test_the_live_watcher_survives_log_rotation(tmp_path: Path) -> None:
    """DR-428: after rotation the watcher kept its offset into a file that was now shorter, and read nothing."""
    from tools.bench.ttft.cases import _LiveRequestLog

    def interval(sequence: int) -> str:
        return json.dumps({"event": "throughput", "sequence": sequence}) + "\n"

    log = tmp_path / "requests.jsonl"
    log.write_text(interval(0), encoding="utf-8", newline="")
    tail = _LiveRequestLog(SimpleNamespace(notes={"request_log_jsonl": str(log)}))
    with log.open("a", encoding="utf-8", newline="") as sink:
        sink.write(interval(1) + interval(2))  # written, not yet polled, when Serve rotates
    os.replace(log, tmp_path / "requests.jsonl.1")
    log.write_text(interval(3), encoding="utf-8", newline="")  # the new generation is shorter

    seen = [sample["event"]["sequence"] for sample in tail.poll()]

    assert seen == [1, 2, 3] and tail.error is None
    with log.open("a", encoding="utf-8", newline="") as sink:
        sink.write(interval(4))
    assert [sample["event"]["sequence"] for sample in tail.poll()] == [4]


def test_media_fixtures_keep_their_request_fields_and_only_listed_verified_bytes_are_embedded() -> None:
    """DR-441, DR-442."""
    from tools.bench.ttft.corpus import Corpus, CorpusError

    corpus = Corpus()
    first = corpus.manifest["media"]["load-images"][0]["path"]
    message = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": first, "detail": "low"}},
        {"type": "text", "text": "which?"}]}
    (inlined,) = corpus._inline_messages([message])
    image = inlined["content"][0]["image_url"]
    assert image["detail"] == "low" and image["url"].startswith("data:image/png;base64,")
    assert corpus.data_url(first) == image["url"]

    digests = corpus._verified_media()
    path = corpus._path(first)
    fresh = Corpus()
    fresh._verified_media().pop(path)  # an asset the verified manifest does not list
    with pytest.raises(CorpusError, match="not listed"):
        fresh.data_url(first)
    changed = Corpus()
    changed._verified_media()[path] = "0" * 64  # an asset whose bytes are not the verified ones
    with pytest.raises(CorpusError, match="changed since"):
        changed.data_url(first)
    assert digests[path] != "0" * 64


def test_fixture_rebuild_counts_the_tokens_of_existing_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    """DR-725: an edited example used to be rehashed under its old exact token count."""
    from tools.bench.ttft import build_fixtures

    monkeypatch.setattr(build_fixtures, "_prompt_tokens", lambda _tokenizer, _messages: 31)
    with pytest.raises(RuntimeError, match="renders 31 prompt tokens, but its fixture shape claims 30"):
        build_fixtures._existing_case(object(), "text_smoke_zh", 30, 32)
    monkeypatch.setattr(build_fixtures, "_prompt_tokens", lambda _tokenizer, _messages: 30)
    assert build_fixtures._existing_case(object(), "text_smoke_zh", 30, 32)["prompt_tokens"] == 30


def test_a_late_fixture_failure_leaves_the_published_corpus_untouched(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """DR-726: files were replaced in place before the shape checks ran and the manifest was published."""
    from tools.bench.ttft import build_fixtures as fixtures

    final = tmp_path / "bench" / "fixtures" / "ttft"
    (final / "text").mkdir(parents=True)
    (final / "text" / "a.json").write_text("old a")
    (final / "manifest.json").write_text("old manifest")
    monkeypatch.setattr(fixtures, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fixtures, "FIXTURE_ROOT", final)
    monkeypatch.setattr(fixtures, "TEXT_ROOT", final / "text")
    monkeypatch.setattr(fixtures, "MEDIA_ROOT", final / "media")

    def write_new(_tokenizer_path: Path) -> None:
        fixtures.TEXT_ROOT.mkdir(parents=True, exist_ok=True)
        (fixtures.TEXT_ROOT / "a.json").write_text("new a")
        (fixtures.FIXTURE_ROOT / "manifest.json").write_text("new manifest")

    monkeypatch.setattr(fixtures, "_build", write_new)

    def refuse() -> None:
        raise RuntimeError("late shape check failed")

    monkeypatch.setattr(fixtures, "check", refuse)
    with pytest.raises(RuntimeError, match="late shape check"):
        fixtures.build(Path("tokenizer"))
    assert (final / "text" / "a.json").read_text() == "old a"
    assert (final / "manifest.json").read_text() == "old manifest"
    assert fixtures.FIXTURE_ROOT == final and not list(final.parent.glob(".ttft-stage-*"))

    monkeypatch.setattr(fixtures, "check", lambda: None)
    fixtures.build(Path("tokenizer"))
    assert (final / "text" / "a.json").read_text() == "new a"
    assert (final / "manifest.json").read_text() == "new manifest"
    assert not list(final.parent.glob(".ttft-stage-*"))


def run_with(profile: str, tokens: int, duration_ns: int) -> dict:
    return {
        "case": "c", "profile_label": profile, "_sample": 1, "server": {"model": "m"}, "constructed": True,
        "status": "constructed", "notes": {}, "_source": f"raw/{profile}.json",
        "requests": [{"role": "r", "outcome": "success", "sent_ns": 0, "ended_ns": duration_ns,
                      "ttft_ns": 1_000_000, "usage": {"output_tokens": tokens}}],
    }


def test_whole_workload_rows_name_their_profile_and_reject_impossible_usage(tmp_path: Path) -> None:
    """DR-545, DR-546."""
    from tools.bench.ttft.render import render_markdown

    data = CampaignData(tmp_path, {"status": "complete"}, [],
                        [run_with("fast", 20, 1_000_000_000), run_with("slow", 20, 4_000_000_000),
                         run_with("broken", -20, 1_000_000_000)], [], [])
    summary = summarize_campaign(data)
    by_profile = {row["profile_label"]: row for row in summary["workload_metrics"]}
    assert by_profile["fast"]["observed_completed_output_tokens_per_second"] == pytest.approx(20.0)
    assert by_profile["slow"]["observed_completed_output_tokens_per_second"] == pytest.approx(5.0)
    assert by_profile["broken"]["observed_completed_output_tokens_per_second"] is None
    assert by_profile["broken"]["missing_success_usage"] == 1
    assert by_profile["broken"]["raw"] == "raw/broken.json"
    markdown = render_markdown(summary)
    assert "| c | fast | 1 |" in markdown and "| c | slow | 1 |" in markdown


def test_a_real_nonstream_exchange_over_loopback_is_judged_by_its_envelope() -> None:
    """DR-327 through the real HTTP client: the body and lower-cased headers reach the outcome check."""
    import http.server
    import threading

    from tools.infernix_serve.client import InfernixServeClient

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path.endswith("/proxy"):
                body, kind = b"<html>captive portal</html>", "text/html"
            else:
                body, kind = b'{"id": "chatcmpl-1", "choices": [{"message": {"content": "hi"}}]}', "application/json"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args) -> None:
            return None

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = InfernixServeClient(f"http://127.0.0.1:{server.server_address[1]}", 5.0)
        outcomes = []
        for path in ("/v1/chat/completions", "/proxy"):
            prepared = client.prepare(ProtocolRequest("openai_chat", path, {"model": "m"}, stream=False))
            handle = RequestHandle("subject", 0, prepared, None)
            handle.start()
            handle.wait_done(5)
            outcomes.append(handle.as_record()["outcome"])
    finally:
        server.shutdown()
        server.server_close()
    assert outcomes == ["nonstream_success", "protocol_error"]
