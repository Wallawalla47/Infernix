"""Regression tests for the 14 December TTFT campaign review (RX-231..238, RX-246, RX-247)."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.bench import run_serve_ttft_campaign as campaign
from tools.bench.ttft.cases import _LiveRequestLog
from tools.bench.ttft.diagnostics import REQUEST_LOG_SCHEMA_VERSION, attach_generation_diagnostics
from tools.bench.ttft.execution import RequestHandle
from tools.bench.ttft.report import CampaignData, ReportError, load_campaign, summarize_campaign
from tools.infernix_serve.client import PreparedServeExchange, ProtocolRequest
from tools.streaming_http.client import PreparedExchange


# --- campaign controller -------------------------------------------------------------------------


@pytest.fixture
def ram(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private tmpfs stand-in: dd is a file copy and symlinks are copies (Windows has no dd)."""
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


def test_same_named_artifacts_keep_each_campaigns_staged_copy(tmp_path: Path, ram: Path) -> None:
    first = tmp_path / "a" / "same.ninfer"
    second = tmp_path / "b" / "same.ninfer"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"first artifact")
    second.write_bytes(b"second artifact, longer")

    first_staged, _ = campaign._stage_weights(first)
    second_staged, _ = campaign._stage_weights(second)

    assert first_staged != second_staged
    assert first_staged.read_bytes() == b"first artifact"
    assert second_staged.read_bytes() == b"second artifact, longer"


def test_staging_preserves_the_artifacts_companions(tmp_path: Path, ram: Path) -> None:
    source = tmp_path / "models" / "flash.infernix"
    source.parent.mkdir()
    source.write_bytes(b"primary")
    (source.parent / "flash.infernix.ngram").write_bytes(b"table")
    (source.parent / "drafter.infernix").write_bytes(b"drafter")

    staged, _ = campaign._stage_weights(source)

    # Serve derives the default n-gram volume from the artifact path and scans beside it for drafters.
    assert staged.name == source.name
    assert Path(str(staged) + ".ngram").read_bytes() == b"table"
    assert (staged.parent / "drafter.infernix").read_bytes() == b"drafter"


def _run_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artifact: dict | None, returncode: int, clean=True,
) -> tuple[int, dict]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))
    (tmp_path / "serve").touch()
    (tmp_path / "custom.ninfer").touch()
    monkeypatch.setattr(campaign, "_stage_weights",
                        lambda source, *, direct=False: (tmp_path / "staged.ninfer", {"source": str(source)}))
    monkeypatch.setattr(campaign, "RunningServe", lambda *_a: nullcontext(SimpleNamespace(shutdown={"clean": clean})))

    def run_client(command: list[str], _progress: Path, _deadline: float | None = None) -> int:
        raw = Path(command[command.index("--output") + 1])
        raw.parent.mkdir(parents=True, exist_ok=True)
        if artifact is not None:
            raw.write_text(json.dumps({"artifact_type": "infernix_serve_ttft_run", **artifact}))
        return returncode

    monkeypatch.setattr(campaign, "_run_client", run_client)
    monkeypatch.setattr(campaign, "write_campaign_summary",
                        lambda output: ({}, {"markdown": output / "summary.md"}))
    status = campaign.main(["--case", "cold-short", "--serve", "serve",
                            "--artifact", "custom.ninfer", "--output-dir", "out"])
    return status, json.loads((tmp_path / "out/manifest.json").read_text())


def test_shutdown_failure_retains_diagnostics_without_qualifying(tmp_path, monkeypatch):
    status, manifest = _run_main(tmp_path, monkeypatch,
                                 {"server": {"model": "m"}, "constructed": True, "requests": []}, 0, False)
    assert status == 1 and manifest["completed_runs"] == 0 and manifest["valid_artifact_count"] == 1
    failed, = json.loads((tmp_path / "out/failures.json").read_text())
    assert failed["phase"] == "server_shutdown"
    raw = json.loads(Path(failed["raw"]).read_text())
    assert raw["constructed"] and not raw["server_shutdown"]["clean"]


def test_failed_attempt_is_not_a_completed_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    status, manifest = _run_main(
        tmp_path, monkeypatch,
        {"server": {"model": "m"}, "constructed": False, "requests": []}, returncode=2,
    )
    assert status == 1
    assert manifest["status"] == "failed" and manifest["failure_count"] == 1
    assert manifest["completed_runs"] == 0


def test_malformed_artifact_is_an_ordinary_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    status, manifest = _run_main(
        tmp_path, monkeypatch,
        {"server": {"model": "m"}, "constructed": True, "requests": None}, returncode=0,
    )
    assert status == 1
    assert manifest["status"] == "failed" and manifest["failure_count"] == 1
    assert manifest["completed_runs"] == 0
    assert json.loads((tmp_path / "out/failures.json").read_text())[0]["phase"] == "artifact"


@pytest.mark.parametrize("owned", [
    ["--port", "18081"], ["--port=18081"], ["--host", "0.0.0.0"],
    ["--request-log-jsonl", "elsewhere.jsonl"], ["--request-log-jsonl=elsewhere.jsonl"],
    ["--log-file", "elsewhere.log"],
])
def test_profile_cannot_override_controller_owned_options(tmp_path: Path, owned: list[str]) -> None:
    config = tmp_path / "profiles.json"
    config.write_text(json.dumps({"profiles": {"p": ["--max-context", "8192", *owned]}}))
    with pytest.raises(campaign.CampaignError, match="controller"):
        campaign._load_profiles(config)
    with pytest.raises(campaign.CampaignError, match="controller"):
        campaign._server_command(Path("serve"), Path("w"), tmp_path / "log.jsonl", (), owned)


# --- report -------------------------------------------------------------------------------------


def _manifest(root: Path, plans: list[dict]) -> None:
    (root / "manifest.json").write_text(json.dumps({
        "artifact_type": "infernix_serve_ttft_campaign", "schema_version": 2,
        "run_count": len(plans), "case_count": 1, "plans": plans,
    }))


def test_one_raw_artifact_cannot_back_two_samples(tmp_path: Path) -> None:
    raw = tmp_path / "run.json"
    raw.write_text("{}")
    plans = [{"case": "c", "profile": "p", "sample": sample, "raw": str(raw),
              "progress": str(tmp_path / f"p{sample}"), "serve_log": str(tmp_path / f"s{sample}")}
             for sample in (1, 2)]
    _manifest(tmp_path, plans)
    with pytest.raises(ReportError, match="raw"):
        load_campaign(tmp_path)


def test_baseline_refuses_swapped_per_profile_kv_types(tmp_path: Path) -> None:
    def data(kv: dict[str, str]) -> CampaignData:
        manifest = {"model_profile": "m", "kv_dtype": None, "profile_kv_dtypes": kv}
        return CampaignData(tmp_path, manifest, [], [], [], [])

    current = data({"short": "bf16", "long": "fp8"})
    with pytest.raises(ReportError, match="kv_dtype"):
        summarize_campaign(current, data({"short": "fp8", "long": "bf16"}))


# --- request workers and logs --------------------------------------------------------------------


def test_cancelling_a_gated_worker_releases_it() -> None:
    transport, peer = socket.socketpair()
    connection = http.client.HTTPConnection("test")
    connection.sock = transport
    raw = PreparedExchange(connection, "POST", "/test", b"{}", {"Content-Length": "2"})
    handle = RequestHandle(
        "gated", 0, PreparedServeExchange(ProtocolRequest("openai_chat", "/test", {}), b"{}", raw), None,
    )
    gate = threading.Event()
    try:
        handle.start(gate)
        handle.cancel()
        handle.wait_done(2)  # the gate is never signalled: cancellation alone must end the worker
        assert handle.as_record()["outcome"] == "cancelled"
    finally:
        gate.set()
        handle.wait_done(3)
        peer.close()
        connection.close()


def _interval(sequence: int) -> str:
    return json.dumps({"event": "throughput", "sequence": sequence}) + "\n"


def test_live_log_attached_mid_record_keeps_later_intervals(tmp_path: Path) -> None:
    log = tmp_path / "requests.jsonl"
    straddling = _interval(1)
    log.write_text(_interval(0) + straddling[:12], encoding="utf-8", newline="")
    tail = _LiveRequestLog(SimpleNamespace(notes={"request_log_jsonl": str(log)}))
    with log.open("a", encoding="utf-8", newline="") as sink:
        sink.write(straddling[12:] + _interval(2))
    samples = tail.poll()
    assert tail.error is None
    assert [item["event"]["sequence"] for item in samples][-1] == 2
    assert 0 not in [item["event"]["sequence"] for item in samples]


def _done(service_id: int, wire: str, response: str) -> dict:
    return {
        "artifact_type": "infernix_serve_request_log", "schema_version": REQUEST_LOG_SCHEMA_VERSION,
        "event": "request_done", "server_instance_id": "serve-test",
        "request": {"request_id": service_id, "http_request_id": wire, "response_id": response},
        "result": {"completion_tokens": 8, "finish_reason": "output_limit"},
        "generation": {"engine_request_id": service_id + 10, "scheduling": {
            "preemptions": 0, "snapshot_restores": 0, "replay_restores": 0,
            "replayed_tokens": 0, "paused_ns": 0}},
    }


def test_diagnostics_read_retained_rotated_segments(tmp_path: Path) -> None:
    log = tmp_path / "requests.jsonl"
    log.write_text(json.dumps(_done(2, "wire-b", "response-b")) + "\n")
    (tmp_path / "requests.jsonl.1").write_text(json.dumps(_done(1, "wire-a", "response-a")) + "\n")
    run = {"requests": [{"role": "a", "wire_request_id": "wire-a", "response_id": "response-a"}]}
    assert attach_generation_diagnostics(run, log) is None
    assert run["requests"][0]["diagnostics"]["status"] == "available"
