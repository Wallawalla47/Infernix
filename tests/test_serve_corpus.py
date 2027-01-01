from __future__ import annotations

import dataclasses
import os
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
@pytest.mark.parametrize("concurrent,mode", [(False, "mtp0"), (True, "mtp0"), (True, "mtp-auto")])
def test_selected_kv_reaches_server_and_is_verified(
    tmp_path, kv_dtype, cache_name, concurrent, mode
):
    artifact = tmp_path / "model.ninfer"
    artifact.touch()
    common = [
        "--artifact",
        f"model={artifact}",
        "--output",
        str(tmp_path),
        "--mode",
        mode,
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
        if mode == "mtp-auto":
            assert command[command.index("--draft-tokens") + 1] == "auto"
            assert command[command.index("--spec") + 1] == "mtp" and "--lm-head-draft" in command
            for bad in (None, False, True, 0, -1, "1"):
                engine["speculative_draft_window"] = bad
                with pytest.raises(corpus.CampaignError, match="positive draft window"):
                    concurrency.resolved_point(event, point)
            engine.update(speculative_backend="mtp", proposal_head="optimized")
            for k in (1, 3):
                engine["speculative_draft_window"] = k
                resolved = concurrency.resolved_point(event, point)
                assert resolved.draft_tokens == k and resolved.key == point.key
                assert concurrency.validate_server_start(event, resolved, args) == ("instance", "bindings")
            point = resolved
            for field, value in (("proposal_head", "full"), ("speculative_backend", "none"),
                                 ("speculative_draft_window", 1)):
                wrong = dict(event, engine={**engine, field: value})
                with pytest.raises(corpus.CampaignError, match="configuration mismatch"):
                    concurrency.validate_server_start(wrong, point, args)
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


def test_resume_binds_the_request_and_requires_a_measurement_and_one_writer(tmp_path: Path) -> None:
    """RX-853, RX-854, RX-855."""
    root = tmp_path.resolve()
    spec, _payload, response, event, _ = result_fixture(root)
    payload = corpus.request_payload(spec.model_id, spec.fixture, spec.seed)
    record = build_result_record(spec, "sig", payload, response, event)
    path = root / "run.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert list(corpus.load_existing_records(path, {spec.key: spec})) == [spec.key]

    # RX-854: the same fixture name with other messages (or limit) is another workload.
    edited = dataclasses.replace(spec, fixture=dataclasses.replace(spec.fixture, messages=[{"role": "user", "content": "new"}]))
    with pytest.raises(corpus.CampaignError, match="stored request differs"):
        corpus.load_existing_records(path, {edited.key: edited})

    # RX-855: a row whose metrics are empty, null or text is not a measurement, and its case is not skipped as done.
    for change in ({}, {"total_seconds": None}, {"prompt_tokens": "ten"}, {"finish_reason": ""}):
        broken = json.loads(json.dumps(record))
        if change:
            broken["metrics"].update(change)
        else:
            broken["metrics"] = {}
        path.write_text(json.dumps(broken) + "\n", encoding="utf-8")
        with pytest.raises(corpus.CampaignError, match="not a measurement"):
            corpus.load_existing_records(path, {spec.key: spec})

    # RX-853: one writer on an output directory.
    with corpus.campaign_lock(root):
        with pytest.raises(corpus.CampaignError, match="another campaign"):
            with corpus.campaign_lock(root):
                pass
    with corpus.campaign_lock(root):  # released with the first holder
        pass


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


def test_an_output_directory_is_continued_only_by_the_build_and_artifact_that_filled_it(tmp_path, monkeypatch,
                                                                                       capsys) -> None:
    """IC-D27: a finished directory printed "block complete" for a new build and rewrote the summary from the old
    build's rows."""
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))
    spec, payload, response, event, _ = result_fixture(tmp_path)
    serve, artifact = tmp_path / "infernix-serve.exe", tmp_path / "m.infernix"
    serve.write_bytes(b"build one")
    artifact.write_bytes(b"weights")
    spec = dataclasses.replace(spec, artifact=artifact.resolve())
    second = dataclasses.replace(spec, seed=8)
    measured, summaries = [], []
    gpu = dict(gpu_uuid="GPU-1", gpu_name="test", cuda_runtime_version="13.4", cuda_driver_version="13.5")
    monkeypatch.setattr(corpus, "cuda_identity", lambda device: dict(gpu, device=device))
    start = dict(environment=dict(gpu, device=0),
                 engine=dict(device=0, cuda_graph=True, max_context=512, kv_cache="int8", prefill_chunk=512,
                             fast_paths=[], speculative_backend="mtp", speculative_draft_window=3, proposal_head="full"),
                 artifact=dict(fast_paths=[], fast_path_configuration="", temporary_switches="probe"))


    def run_block(serve_, block, fixtures, out, port, device, handle, records, done, total, measured_with=None):
        for item in block:
            record = build_result_record(spec, "sig", payload, response, event)
            (out / "shutdown.jsonl").write_text('{"clean":true}')
            record.update(seed=item.seed, shutdown_receipt="shutdown.jsonl",
                          measured_with=dict(measured_with, startup=corpus.startup_identity(start, measured_with["hardware"])),
                          request=corpus.request_payload(item.model_id, item.fixture, item.seed))
            if len(measured) == stop_after[0]:
                raise corpus.CampaignError("interrupted")
            measured.append(item.seed)
            corpus.append_record(handle, record)
            records[item.key] = record

    monkeypatch.setattr(corpus, "run_block", run_block)
    monkeypatch.setattr(corpus, "load_fixtures", dict)
    monkeypatch.setattr(corpus, "build_specs", lambda *_a: [spec, second])
    monkeypatch.setattr(corpus, "build_summary_rows", lambda *_a: [])
    monkeypatch.setattr(corpus, "write_summaries", lambda *_a: summaries.append(1))
    monkeypatch.setattr(corpus.os, "access", lambda *_a: True)
    out = tmp_path / "out"
    command = ["--serve", str(serve), "--artifact", f"{spec.target}={artifact}", "--output", str(out), "--mode",
               spec.speculative_mode, "--sampling", spec.sampling_mode, "--kv-dtype", spec.kv_dtype]

    stop_after = [1]
    with pytest.raises(corpus.CampaignError, match="interrupted"):
        corpus.main(command)
    stop_after[0] = -1
    partial = (out / "run.jsonl").read_bytes()
    with pytest.raises(corpus.CampaignError, match="CUDA device"):
        corpus.main(command + ["--device", "1"])
    assert (out / "run.jsonl").read_bytes() == partial
    os.utime(serve, ns=(1, 1))  # the same build, touched
    assert corpus.main(command) == 0  # resumes: only the missing request is measured
    assert measured == [spec.seed, 8] and len(summaries) == 1
    assert corpus.main(command) == 0 and measured == [spec.seed, 8]
    rows = (out / "run.jsonl").read_bytes()

    a, b = map(json.loads, rows.splitlines())
    def summarize(group):
        return corpus.summary_row("section", spec.target, "group", "example", spec.speculative_mode,
                                  spec.sampling_mode, group)

    assert summarize([a, b])["gpu_uuid"] == "GPU-1"
    b["measured_with"]["hardware"]["gpu_uuid"] = "GPU-2"
    b["measured_with"]["startup"]["environment"]["gpu_uuid"] = "GPU-2"
    assert summarize([b])["gpu_uuid"] == "GPU-2"
    with pytest.raises(corpus.CampaignError, match="GPU"):
        summarize([a, b])
    b["measured_with"].pop("hardware")
    with pytest.raises(corpus.CampaignError, match="GPU"):
        summarize([b])

    for args in [command + ["--device", "1"], command]:
        if args is command:
            gpu["gpu_uuid"] = "GPU-rebound"
        with pytest.raises(corpus.CampaignError, match="CUDA device"):
            corpus.main(args)
        assert (out / "run.jsonl").read_bytes() == rows
    gpu["gpu_uuid"] = "GPU-1"
    (out / "shutdown.jsonl").write_text('{"clean":false}')
    with pytest.raises(corpus.CampaignError, match="shutdown"):
        corpus.main(command)
    (out / "shutdown.jsonl").write_text('{"clean":true}')
    serve.write_bytes(b"build two")
    with pytest.raises(corpus.CampaignError, match="another infernix-serve.*new output directory"):
        corpus.main(command)
    serve.write_bytes(b"build one")
    artifact.write_bytes(b"weights converted again")
    with pytest.raises(corpus.CampaignError, match="other artifact files.*new output directory"):
        corpus.main(command)
    assert (out / "run.jsonl").read_bytes() == rows and len(summaries) == 2

    # A directory of an earlier version does not say what it measured.
    stripped = [{k: v for k, v in json.loads(line).items() if k != "measured_with"} for line in rows.splitlines()]
    (out / "run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stripped), encoding="utf-8")
    with pytest.raises(corpus.CampaignError, match="does not record which infernix-serve"):
        corpus.main(command)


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


def test_next_turn_prefill_is_background_work_in_the_reconciliation_only(tmp_path: Path) -> None:
    """RX-1257: the Engine's idle-time prefill is in the interval's computed prefill but is no client's work."""
    point = point_fixture(tmp_path)
    events = [done_event(1, "a"), done_event(2, "b")]
    results = [client_result(0, "a"), client_result(1, "b")]

    def analyse(prefill: int, background: int | None) -> dict:
        throughput = {"event": "throughput", "tokens": {"computed_prefill": prefill, "committed_decode": 198},
                      "decode_batch": {"rounds": 5, "row_rounds": 10}}
        if background is not None:
            throughput["context_cache"] = {"hybrid": {"next_turn_prefill": {"computed_tokens": background}}}
        return concurrency.analyze_point(point, ["serve"], tmp_path / "log", {}, "sig", [*events, throughput],
                                         results, 0.0, 2.0)

    assert analyse(27, 7)["next_turn_prefill_tokens"] == 7  # 20 of the requests' + 7 warmed, reported apart
    assert analyse(20, None)["metrics"]["requests_per_second"] == 1.0  # none: as before
    with pytest.raises(corpus.CampaignError, match="prefill token totals differ"):
        analyse(27, 5)  # two tokens nobody explains
    with pytest.raises(corpus.CampaignError, match="prefill token totals differ"):
        analyse(27, None)


def test_the_last_one_token_request_is_waited_for_by_its_prefill(tmp_path: Path, monkeypatch) -> None:
    """RX-1261: a final request that produced one token adds prefill but no decode after the first token."""
    sleeps: list[float] = []
    clock = {"now": 0.0}

    class FakeTime:
        @staticmethod
        def monotonic() -> float:
            return clock["now"]

        @staticmethod
        def sleep(seconds: float) -> None:
            sleeps.append(seconds)
            clock["now"] += seconds

    def throughput(prefill: int, decode: int, background: int = 0) -> dict:
        return {"event": "throughput", "tokens": {"computed_prefill": prefill, "committed_decode": decode},
                "decode_batch": {"rounds": 1, "row_rounds": 1},
                "context_cache": {"hybrid": {"next_turn_prefill": {"computed_tokens": background}}}}

    done = [done_event(1, "a"), done_event(2, "b", completion=1)]  # decode tokens 99 + 0, prefill 10 + 10
    seen: list[dict] = []
    monkeypatch.setattr(concurrency, "time", FakeTime)
    monkeypatch.setattr(concurrency, "load_server_events", lambda *_a: [*done, *seen])
    seen[:] = [throughput(10, 99)]  # the earlier interval: decode is complete, the last request's prefill is not
    concurrency.wait_for_final_throughput(tmp_path / "log", "id", 2)
    assert sleeps, "it returned before the last request's prefill was counted"
    sleeps.clear()
    seen[:] = [throughput(10, 99), throughput(10, 0, 5)]  # 5 of the 20 counted tokens were the Engine own warming
    concurrency.wait_for_final_throughput(tmp_path / "log", "id", 2)
    assert sleeps, "warming was taken for the request's prefill"
    sleeps.clear()
    seen[:] = [throughput(10, 99), throughput(10, 0)]
    concurrency.wait_for_final_throughput(tmp_path / "log", "id", 2)
    assert not sleeps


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


def test_a_failed_client_interrupts_a_stalled_sibling(tmp_path, monkeypatch):
    import socket
    import threading
    import time

    point = point_fixture(tmp_path)
    jobs = [concurrency.Job(i, i, Fixture("f", [], False, 100, "test"), 7, 100) for i in range(2)]
    monkeypatch.setattr(concurrency, "request_payload", lambda point, job: {"index": job.index})
    monkeypatch.setattr(corpus, "REQUEST_TIMEOUT_SECONDS", 8)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(5)
        def serve():
            with listener.accept()[0] as a, listener.accept()[0] as b:
                for peer in (a, b):
                    peer.settimeout(5)
                    peer.recv(4096)
                a.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 200\r\nConnection: close\r\n\r\n{")
                time.sleep(0.1)
                b.sendall(b"HTTP/1.1 500 Broken\r\nContent-Length: 4\r\n\r\noops")
                while a.recv(4096):
                    pass
        server = threading.Thread(target=serve)
        server.start()
        begin = time.monotonic()
        try:
            with pytest.raises(corpus.CampaignError, match="500 Broken"):
                concurrency.run_clients(point, jobs, listener.getsockname()[1])
            assert time.monotonic() - begin < 3
        finally:
            server.join(7)
        assert not server.is_alive()
