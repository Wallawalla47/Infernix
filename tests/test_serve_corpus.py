from __future__ import annotations

from pathlib import Path
from argparse import Namespace
import json

import pytest

from tools.bench.run_serve_corpus import (
    Fixture,
    RunSpec,
    build_result_record,
    parse_artifacts,
)
from tools.bench.run_serve_concurrency import build_points
from tools.bench import run_serve_corpus as corpus
from tools.bench import run_serve_concurrency as concurrency


@pytest.mark.parametrize(
    "section,field",
    [
        ("scheduling", "preemptions"),
        ("scheduling", "snapshot_restores"),
        ("scheduling", "replay_restores"),
        ("scheduling", "replayed_tokens"),
        ("scheduler", "paused"),
        ("scheduler", "replaying"),
    ],
)
def test_steady_throughput_excludes_recovery(section: str, field: str) -> None:
    steady = {
        "interval_seconds": 1.0,
        "tokens": {"computed_prefill": 0, "committed_decode": 400},
        "decode_batch": {"rounds": 50, "row_rounds": 400},
        "scheduler": {
            "running": 8,
            "prefilling": 0,
            "decode_ready": 8,
            "paused": 0,
            "replaying": 0,
        },
        "scheduling": {
            "preemptions": 0,
            "snapshot_restores": 0,
            "replay_restores": 0,
            "replayed_tokens": 0,
        },
    }
    recovery = {
        **steady,
        "interval_seconds": 10.0,
        section: {**steady[section], field: 1},
    }
    resumed = {
        **steady,
        "tokens": {"computed_prefill": 0, "committed_decode": 800},
        "decode_batch": {"rounds": 100, "row_rounds": 800},
    }

    assert concurrency.steady_metrics([steady, recovery, resumed], 8) == {
        "intervals": 2,
        "seconds": 2.0,
        "committed_decode_tokens": 1200,
        "decode_rounds": 150,
        "decode_row_rounds": 1200,
        "average_decode_batch": 8.0,
        "decode_tokens_per_second": 600.0,
    }
    with pytest.raises(corpus.CampaignError, match="no recovery-free full-batch"):
        concurrency.steady_metrics([recovery], 8)


def test_result_record_parses_request_host_exposure() -> None:
    fixture = Fixture(
        name="fixture",
        messages=[],
        thinking=True,
        max_new=8,
        suite="test",
    )
    spec = RunSpec(
        target="qwen3_6_27b",
        model_id="qwen3.6-27b",
        artifact=Path("/tmp/model.ninfer"),
        speculative_mode="mtp3",
        speculative_backend="mtp",
        draft_tokens=3,
        sampling_mode="greedy",
        kv_dtype="fp8",
        fixture=fixture,
        seed=7,
    )
    payload = {"model": spec.model_id}
    response = {
        "id": "chatcmpl-1",
        "model": spec.model_id,
        "choices": [{"message": {"role": "assistant", "content": "x"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    event = {
        "artifact_type": "infernix_serve_request_log",
        "schema_version": corpus.SERVER_LOG_SCHEMA_VERSION,
        "event": "request_done",
        "request": {
            "response_id": "chatcmpl-1",
            "model": spec.model_id,
            "requested_output_tokens": 8,
            "enable_thinking": True,
            "sampling": {"seed": 7},
        },
        "result": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "finish_reason": "output_limit",
        },
        "timings_seconds": {
            "prepare": 0.1,
            "ttft": 0.35,
            "vision": 0.0,
            "prefill": 0.2,
            "decode": 0.4,
            "total": 0.7,
        },
        "speculative": {
            "backend": "mtp",
            "rounds": 2,
            "drafted_tokens": 6,
            "accepted_tokens": 3,
            "fallback_steps": 0,
        },
        "engine_timing": {
            "queue_wait_seconds": 0.001,
            "host_exposed_seconds": {
                "engine_boundary": 0.001,
                "program_submit": 0.002,
                "program_post": 0.003,
                "engine_commit_output": 0.004,
                "engine_maintenance": 0.005,
                "total": 0.015,
            },
            "device_wait_exposed_seconds": 0.3,
            "decode": {
                "host_exposed_seconds": 0.01,
                "device_wait_exposed_seconds": 0.2,
                "rounds": 2,
            },
        },
    }

    record = build_result_record(
        spec, "measured-prefill-bindings", payload, response, event
    )
    assert record["schema_version"] == 9
    assert record["kv_dtype"] == "fp8"
    # Server TTFT is the server's logged first-token time, not the phase sum (0.3 s here).
    assert record["metrics"]["server_ttft_ms"] == pytest.approx(350.0)
    assert record["metrics"]["engine_host_exposed_ms"] == pytest.approx(15.0)
    assert record["metrics"]["decode_host_us_per_round"] == pytest.approx(5000.0)
    assert record["metrics"]["decode_device_wait_us_per_round"] == pytest.approx(
        100000.0
    )


def test_arbitrary_artifact_labels_reach_the_requested_backend(tmp_path: Path) -> None:
    artifact = tmp_path / "custom.ninfer"
    artifact.touch()
    artifacts = parse_artifacts([f"org/custom={artifact}", f"org%2Fcustom={artifact}"])
    points = build_points(
        artifacts,
        Namespace(
            mode=["dflash7", "dflash2_7"],
            suite=["decode-saturation"],
            concurrency=[1],
            sampling="greedy",
            kv_dtype="fp8",
        ),
    )
    assert [(point.target, point.speculative_backend) for point in points] == [
        ("org/custom", "dflash"),
        ("org/custom", "dflash2"),
        ("org%2Fcustom", "dflash"),
        ("org%2Fcustom", "dflash2"),
    ]
    assert all(
        point.artifact == artifact and point.model_id == point.target
        for point in points
    )
    assert len({point.key for point in points}) == len(points)
    for point in points:
        (tmp_path / f"{point.key}.json").write_text("{}")


def test_case_only_artifact_aliases_do_not_share_a_file_on_a_case_insensitive_filesystem(
    tmp_path: Path,
) -> None:
    from tools.bench.run_serve_corpus import filename_label

    artifact = tmp_path / "custom.ninfer"
    artifact.touch()
    artifacts = parse_artifacts([f"Fixture={artifact}", f"fixture={artifact}"])
    points = build_points(
        artifacts,
        Namespace(
            mode=["mtp0"],
            suite=["decode-saturation"],
            concurrency=[1],
            sampling="greedy",
            kv_dtype="fp8",
        ),
    )
    assert len(points) == 2
    # Windows and macOS resolve names case-insensitively: compare the files' folded names.
    assert len({point.key.casefold() for point in points}) == 2
    assert len({filename_label(point.target).casefold() for point in points}) == 2
    # The exact alias stays readable in the name and in the point's metadata.
    assert all(point.key.startswith(point.target) for point in points)


@pytest.mark.parametrize(
    "kv_dtype,cache_name", [("int8", "int8-group64"), ("fp8", "fp8-e4m3-row256")]
)
@pytest.mark.parametrize("concurrent", [False, True])
def test_selected_kv_reaches_server_and_is_verified(
    tmp_path, kv_dtype, cache_name, concurrent
):
    artifact = tmp_path / "model.ninfer"
    artifact.touch()
    common = [
        "--artifact",
        f"model={artifact}",
        "--output",
        str(tmp_path),
        "--mode",
        "mtp0",
        "--kv-dtype",
        kv_dtype,
    ]
    engine = {
        "device": 0,
        "max_context": 262144,
        "kv_capacity": 262144,
        "prefill_chunk": 1024,
        "kv_cache": cache_name,
        "cuda_graph": True,
        "prefix_reuse": False,
        "speculative_backend": "none",
        "speculative_draft_window": 0,
        "proposal_head": "full",
        "context_cache": {"device_snapshot_slots": 0, "host_capacity_bytes": 0},
    }
    event = {
        "artifact_type": corpus.SERVER_LOG_ARTIFACT_TYPE,
        "schema_version": corpus.SERVER_LOG_SCHEMA_VERSION,
        "event": "server_start",
        "engine": engine,
        "sampling_defaults": {"greedy": False},
        "artifact": {"path": str(artifact), "prefill_signature": "bindings"},
        "server": {"public_model_id": "model"},
        "server_instance_id": "instance",
    }
    if concurrent:
        args = concurrency.parse_args(
            common + ["--suite", "decode-saturation", "--concurrency", "1"]
        )
        point = build_points([("model", artifact)], args)[0]
        command = concurrency.server_command(
            Path("serve"), point, tmp_path / "log", args
        )
        engine.update(
            kv_capacity_mode="explicit",
            max_concurrency=1,
            max_pending_requests=1,
            pending_timeout_ms=concurrency.PENDING_TIMEOUT_MS,
            log_stats_interval_ms=concurrency.STATS_INTERVAL_MS,
        )
        validate = lambda: concurrency.validate_server_start(event, point, args)
    else:
        args = corpus.parse_args(common)
        spec = RunSpec(
            "model",
            "model",
            artifact,
            "mtp0",
            "none",
            0,
            "stochastic",
            args.kv_dtype,
            Fixture("fixture", [], False, 8, "test"),
            7,
        )
        command = corpus.server_command(
            Path("serve"), spec, tmp_path / "log", args.port, args.device
        )
        validate = lambda: corpus.validate_server_start(event, spec, args.device)
    assert command[command.index("--kv-dtype") + 1] == kv_dtype
    assert "--no-prefix-reuse" in command
    assert validate() == ("instance", "bindings")
    for field in ("device_snapshot_slots", "host_capacity_bytes"):
        engine["context_cache"][field] = 1
        with pytest.raises(corpus.CampaignError, match="context cache capacity differs"):
            validate()
        engine["context_cache"][field] = 0
    engine["kv_cache"] = "bf16"
    with pytest.raises(corpus.CampaignError, match="configuration mismatch"):
        validate()


def test_resume_rejects_different_kv_dtype(tmp_path):
    spec = RunSpec(
        "model",
        "model",
        tmp_path / "model.ninfer",
        "mtp0",
        "none",
        0,
        "stochastic",
        "fp8",
        Fixture("fixture", [], False, 8, "test"),
        7,
    )
    record = {
        "artifact_type": corpus.RUN_ARTIFACT_TYPE,
        "schema_version": corpus.RUN_SCHEMA_VERSION,
        "target": spec.target,
        "speculative_mode": spec.speculative_mode,
        "sampling_mode": spec.sampling_mode,
        "fixture": spec.fixture.name,
        "seed": spec.seed,
        "artifact_path": str(spec.artifact),
        "kv_dtype": "int8",
    }
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(corpus.CampaignError, match="KV dtype differs"):
        corpus.load_existing_records(path, {spec.key: spec})


def result_fixture(tmp_path: Path):
    """A spec, payload, response and request_done that build_result_record accepts, for the negative cases."""
    import copy

    spec = RunSpec("m", "m", tmp_path / "m.ninfer", "mtp0", "none", 0, "greedy", "fp8",
                   Fixture("f", [], True, 8, "test"), 7)
    response = {"id": "chatcmpl-1", "model": "m", "choices": [{"message": {"content": "x"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    event = {
        "artifact_type": corpus.SERVER_LOG_ARTIFACT_TYPE, "schema_version": corpus.SERVER_LOG_SCHEMA_VERSION,
        "event": "request_done",
        "request": {"response_id": "chatcmpl-1", "model": "m", "requested_output_tokens": 8,
                    "enable_thinking": True, "sampling": {"seed": 7}},
        "result": {"prompt_tokens": 10, "completion_tokens": 5, "finish_reason": "output_limit"},
        "timings_seconds": {"prepare": 0.1, "ttft": 0.35, "vision": 0.0, "prefill": 0.2, "decode": 0.4,
                            "total": 0.7},
        "speculative": {"backend": "none", "rounds": 0, "drafted_tokens": 0, "accepted_tokens": 0,
                        "fallback_steps": 0},
        "engine_timing": {"queue_wait_seconds": 0.001,
                          "host_exposed_seconds": {"engine_boundary": 0.001, "program_submit": 0.002,
                                                   "program_post": 0.003, "engine_commit_output": 0.004,
                                                   "engine_maintenance": 0.005, "total": 0.015},
                          "device_wait_exposed_seconds": 0.3,
                          "decode": {"host_exposed_seconds": 0.01, "device_wait_exposed_seconds": 0.2,
                                     "rounds": 2}},
    }
    return spec, {"model": "m"}, response, event, copy


def test_a_usage_only_response_or_another_responses_log_is_not_a_sample(tmp_path: Path) -> None:
    """DR-928."""
    spec, payload, response, event, copy = result_fixture(tmp_path)
    assert build_result_record(spec, "sig", payload, response, event)["metrics"]["completion_tokens"] == 5
    with pytest.raises(corpus.CampaignError, match="not a complete Chat Completions"):
        build_result_record(spec, "sig", payload, {"usage": response["usage"]}, event)
    other = copy.deepcopy(event)
    other["request"]["response_id"] = "chatcmpl-2"
    with pytest.raises(corpus.CampaignError, match="differs from request_done response_id"):
        build_result_record(spec, "sig", payload, response, other)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, True, "0.3"])
def test_a_nonfinite_or_mistyped_timing_is_not_stored(tmp_path: Path, bad) -> None:
    """DR-929."""
    spec, payload, response, event, _ = result_fixture(tmp_path)
    event["timings_seconds"]["ttft"] = bad
    with pytest.raises(corpus.CampaignError, match="missing required metrics"):
        build_result_record(spec, "sig", payload, response, event)


def test_a_record_with_a_nonfinite_metric_is_not_resumed_or_written(tmp_path: Path) -> None:
    """DR-929: resume rejects a stored NaN, and the writer refuses to produce one."""
    spec, payload, response, event, _ = result_fixture(tmp_path)
    record = build_result_record(spec, "sig", payload, response, event)
    record["metrics"]["server_ttft_ms"] = float("nan")
    with pytest.raises(ValueError):
        corpus.append_record(open(tmp_path / "out.jsonl", "w", encoding="utf-8"), record)
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")  # Python writes NaN: invalid strict JSON
    with pytest.raises(corpus.CampaignError, match="server_ttft_ms"):
        corpus.load_existing_records(path, {spec.key: spec})


def test_appending_after_a_final_record_without_a_newline_keeps_one_record_per_line(tmp_path: Path) -> None:
    """DR-930."""
    spec, payload, response, event, _ = result_fixture(tmp_path)
    record = build_result_record(spec, "sig", payload, response, event)
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(record), encoding="utf-8")  # complete, but no final LF
    corpus.end_open_line(path)
    with path.open("a", encoding="utf-8") as handle:
        corpus.append_record(handle, record)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all(json.loads(line)["fixture"] == "f" for line in lines)
    corpus.end_open_line(path)  # already terminated: unchanged
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_resume_refuses_to_mix_rows_of_a_replaced_artifact(tmp_path: Path, monkeypatch) -> None:
    """DR-061: the artifact at the same path now has another prefill_signature than the stored rows."""
    spec, payload, response, event, _ = result_fixture(tmp_path)
    old = build_result_record(spec, "signature-old", payload, response, event)
    other = RunSpec("m", "m", spec.artifact, "mtp0", "none", 0, "greedy", "fp8",
                    Fixture("g", [], True, 8, "test"), 7)

    class FakeServer:
        def __init__(self, *_args) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def wait_until_ready(self) -> dict:
            return {}

    monkeypatch.setattr(corpus, "RunningServer", FakeServer)
    monkeypatch.setattr(corpus, "validate_server_start", lambda *_a: ("instance", "signature-new"))
    with pytest.raises(corpus.CampaignError, match="signature-old.*new output directory"):
        corpus.run_block(Path("serve"), [other], {}, tmp_path, 1, 0, None, {spec.key: old}, 1, 2)

    # The same signature but another file size (a re-conversion of the same format at the same path).
    class SameSignature(FakeServer):
        def wait_until_ready(self) -> dict:
            return {"artifact": {"size_bytes": 2000}}

    monkeypatch.setattr(corpus, "RunningServer", SameSignature)
    monkeypatch.setattr(corpus, "validate_server_start", lambda *_a: ("instance", "signature-old"))
    old["artifact_size_bytes"] = 1000
    with pytest.raises(corpus.CampaignError, match="1000 bytes.*new output directory"):
        corpus.run_block(Path("serve"), [other], {}, tmp_path, 1, 0, None, {spec.key: old}, 1, 2)


def point_fixture(tmp_path: Path, concurrency_level: int = 2):
    return concurrency.Point("m", "m", tmp_path / "m.ninfer", "mtp0", "none", 0, "greedy", "fp8",
                             "corpus-makespan", concurrency_level)


def done_event(request_id: int, response_id: str, *, finish: str = "output_limit", completion: int = 100) -> dict:
    return {"event": "request_done",
            "request": {"request_id": request_id, "response_id": response_id},
            "result": {"prompt_tokens": 10, "completion_tokens": completion, "computed_prefill_tokens": 10,
                       "finish_reason": finish},
            "speculative": {"rounds": 0, "drafted_tokens": 0, "accepted_tokens": 0, "fallback_steps": 0}}


def analyse_two(tmp_path: Path, events: list[dict], results: list, decode: int = 198) -> dict:
    point = point_fixture(tmp_path)
    throughput = [{"event": "throughput", "tokens": {"computed_prefill": 20, "committed_decode": decode},
                   "decode_batch": {"rounds": 5, "row_rounds": 10}}]
    return concurrency.analyze_point(point, ["serve"], tmp_path / "log", {}, "sig", [*events, *throughput],
                                     results, 0.0, 2.0)


def client_result(index: int, response_id: str, *, completion: int = 100) -> "concurrency.ClientResult":
    job = concurrency.Job(index, index, Fixture("f", [], False, 100, "test"), 7, 100)
    return concurrency.ClientResult(job, 0.0, 1.0, 10, completion, "length", response_id)


def test_a_duplicated_completion_or_a_truncated_one_is_not_accepted_as_work(tmp_path: Path) -> None:
    """DR-064, DR-991."""
    good = analyse_two(tmp_path, [done_event(1, "a"), done_event(2, "b")],
                       [client_result(0, "a"), client_result(1, "b")])
    assert good["metrics"]["requests_per_second"] == 1.0
    # One completion delivered twice stands in for the second request.
    with pytest.raises(corpus.CampaignError, match="one to one"):
        analyse_two(tmp_path, [done_event(1, "a"), done_event(2, "a")],
                    [client_result(0, "a"), client_result(1, "a")])
    with pytest.raises(corpus.CampaignError, match="unique request ids"):
        analyse_two(tmp_path, [done_event(1, "a"), done_event(1, "b")],
                    [client_result(0, "a"), client_result(1, "b")])
    # Requested 100 tokens, got one: the native finish is context_capacity.
    with pytest.raises(corpus.CampaignError, match="context_capacity"):
        analyse_two(tmp_path, [done_event(1, "a", finish="context_capacity", completion=1), done_event(2, "b")],
                    [client_result(0, "a", completion=1), client_result(1, "b")], decode=99)


def test_steady_interval_durations_must_be_finite_and_positive() -> None:
    """DR-063."""
    interval = {"interval_seconds": float("nan"), "tokens": {"computed_prefill": 0, "committed_decode": 400},
                "decode_batch": {"rounds": 50, "row_rounds": 400},
                "scheduler": {"running": 8, "prefilling": 0, "decode_ready": 8, "paused": 0, "replaying": 0},
                "scheduling": {"preemptions": 0, "snapshot_restores": 0, "replay_restores": 0, "replayed_tokens": 0}}
    for bad in (float("nan"), float("inf"), -1.0, 0.0):
        with pytest.raises(corpus.CampaignError, match="duration"):
            concurrency.steady_metrics([{**interval, "interval_seconds": bad}], 8)


def test_a_serve_argument_cannot_repeat_an_option_the_point_controls() -> None:
    """DR-062: the validator only checked the capacity mode, so a later --kv-capacity won."""
    args = concurrency.parse_args(["--artifact", "m=x", "--suite", "decode-saturation", "--concurrency", "1",
                                   "--output", "o", "--serve-arg=--kv-capacity=16384"])
    with pytest.raises(corpus.CampaignError, match="repeats an option"):
        concurrency.validate_args(args)
    args.serve_arg = ["--ngram-draft-tokens", "15"]
    concurrency.validate_args(args)


def test_a_failed_worker_start_releases_the_workers_already_waiting(tmp_path: Path, monkeypatch) -> None:
    """DR-907: a second thread that cannot start used to leave the first waiting on its gate forever."""
    import threading

    point = point_fixture(tmp_path, 3)
    real_start = threading.Thread.start
    calls = []

    def flaky_start(self) -> None:
        calls.append(self.name)
        if len(calls) == 2:
            raise RuntimeError("can't start new thread")
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", flaky_start)

    import socket  # a listening socket lets the first worker connect and reach its start gate

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    try:
        with pytest.raises(RuntimeError, match="can't start"):
            concurrency.run_clients(point, [], server.getsockname()[1])
    finally:
        server.close()
    assert not [t for t in threading.enumerate() if t.name.startswith("bench-client")]
