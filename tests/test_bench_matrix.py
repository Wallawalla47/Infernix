from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from tools.bench.run_infernix_bench_matrix import (
    REPORT_SCHEMA_VERSION,
    BenchCase,
    load_bench_report,
    report_rows,
)


def test_matrix_reads_the_schema_infernix_bench_writes() -> None:
    # The matrix refuses every other version, so a bump of the producer's alone breaks every matrix run.
    header = Path(__file__).resolve().parents[1] / "bench/inference/infernix_bench_support.h"
    written = re.search(r"kSchemaVersion\s*=\s*(\d+);", header.read_text(encoding="utf-8"))
    assert written is not None and int(written.group(1)) == REPORT_SCHEMA_VERSION


@pytest.mark.parametrize("ngram_enabled", [False, True])
def test_current_schema_report_is_flattened_for_matrix_summary(tmp_path, ngram_enabled) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "schema_version": REPORT_SCHEMA_VERSION,
                "artifact_type": "infernix_bench_report",
                "tool": "infernix_bench",
                "artifact": {"path": "model.ninfer"},
                "environment": {"gpu_name": "RTX 5090"},
                "machine": {"pcie_generation": 5, "pcie_width": 8, "h2d_gbps": 27.5, "ram_read_gbps": None},
                "load": {
                    "architecture": "Qwen3_5ForCausalLM",
                    "name": "Qwen3.8-27B",
                    "formats": "nvfp4",
                    "prefill_signature": "qwen3_5-nvfp4",
                    "load_seconds": 2.5,
                    "upload_seconds": 2.0,
                    "artifact_bytes_read": 17_500_000_000,
                    "host_to_device_bytes": 17_400_000_000,
                    "peak_staging_bytes": 134_217_728,
                },
                "memory": {
                    "kv_capacity": 8192,
                    "kv_payload_bytes": 123_456,
                    "weights": {"capacity_bytes": 17_400_000_000},
                    "sequence": {"capacity_bytes": 2_000_000_000},
                    "workspace": {"capacity_bytes": 100_000_000},
                    "vision_workspace": {
                        "general_capacity_bytes": 75_000_000,
                        "handoff_capacity_bytes": 50_000_000,
                    },
                    "cuda_graph_allowance_bytes": 150_000_000,
                },
                "config": {
                    "max_context": 4096,
                    "prefill_chunk": 1024,
                    "kv_cache": "int8-group64",
                    "speculative_backend": "mtp",
                    "draft_tokens": 5,
                    "ngram_draft_tokens": 31 if ngram_enabled else 0,
                    "ngram_min_match": 12,
                    "proposal_head": "optimized",
                    "decode_path": "cuda-graph",
                    "decode_graph_prime": {"primed": True, "output_tokens": 65 if ngram_enabled else 13},
                    "repetitions": 2,
                    "warmup": 1,
                },
                "tests": [
                    {
                        "label": "tg3",
                        "kind": "tg",
                        "n_prompt": 0,
                        "n_gen": 3,
                        "requested_output_tokens": 4,
                        "workspace_peak_bytes": 1_048_576,
                        "workspace_allocator_peak_bytes": 524_288,
                        "decode_output_tok_s_mean": 4.5,
                        "decode_engine_tok_s_mean": 7.5,
                        "total_seconds_mean": 0.875,
                        "speculative": {
                            "acceptance_rate": 1.0,
                            "acceptance_length": 5.0,
                            "rounds": 1,
                            "drafted_tokens": 5,
                            "accepted_tokens": 5,
                            "ngram_rounds": 1 if ngram_enabled else 0,
                            "ngram_drafted_tokens": 5 if ngram_enabled else 0,
                            "ngram_accepted_tokens": 5 if ngram_enabled else 0,
                            "fallback_steps": 3,
                            "accepted_per_position": [1, 1, 1, 1, 1],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    rows = report_rows(
        report_path,
        BenchCase("pure_decode", "tg3_k5_graph", (), repetitions=2, warmup=1),
    )

    assert len(rows) == 1
    row = rows[0]
    assert (row["suite"], row["case"], row["label"], row["kind"]) == (
        "pure_decode",
        "tg3_k5_graph",
        "tg3",
        "tg",
    )
    assert (row["architecture"], row["weight_formats"], row["artifact_path"], row["gpu_name"]) == (
        "Qwen3_5ForCausalLM",
        "nvfp4",
        "model.ninfer",
        "RTX 5090",
    )
    assert (row["decode_path"], row["decode_graph_primed"]) == (
        "cuda-graph",
        True,
    )
    assert (row["speculative_backend"], row["draft_tokens"]) == ("mtp", 5)
    assert (row["ngram_draft_tokens"], row["ngram_min_match"]) == (31 if ngram_enabled else 0, 12)
    assert (row["ngram_rounds"], row["ngram_drafted_tokens"], row["ngram_accepted_tokens"]) == (
        (1, 5, 5) if ngram_enabled else (0, 0, 0)
    )
    assert row["decode_graph_prime_output_tokens"] == (65 if ngram_enabled else 13)
    assert row["kv_capacity"] == 8192
    assert row["host_to_device_bytes"] == 17_400_000_000
    assert row["workspace_capacity_bytes"] == 100_000_000
    assert row["workspace_general_capacity_bytes"] == 75_000_000
    assert row["vision_handoff_capacity_bytes"] == 50_000_000
    assert row["cuda_graph_allowance_bytes"] == 150_000_000
    assert row["workspace_peak_bytes"] == 1_048_576
    assert row["workspace_allocator_peak_bytes"] == 524_288
    assert row["decode_output_tok_s_mean"] == 4.5
    assert row["decode_engine_tok_s_mean"] == 7.5
    assert row["spec_fallback_steps"] == 3
    assert row["spec_accepted_per_position"] == "[1,1,1,1,1]"
    assert (row["pcie_generation"], row["pcie_width"], row["h2d_gbps"], row["ram_read_gbps"]) == (
        5,
        8,
        27.5,
        None,
    )


@pytest.mark.parametrize("version", [21, 26, 31, 32])
def test_matrix_rejects_different_report_schema(tmp_path, version) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"schema_version": version,
                                       "artifact_type": "infernix_bench_report",
                                       "tool": "infernix_bench"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported benchmark report identity"):
        load_bench_report(report_path)


def fake_matrix_tree(tmp_path: Path) -> dict[str, Path]:
    bench = tmp_path / "infernix_bench.exe"
    corpus = tmp_path / "corpus.ids"
    if not bench.exists():
        bench.write_bytes(b"bench")
        corpus.write_text(" ".join(["1"] * 600), encoding="utf-8")
    return {"bench": bench, "corpus": corpus}


def run_matrix(tmp_path: Path, monkeypatch, weights: Path, *, resume: bool, returncode: int = 0,
               tests: list | None = None, expect: int = 0, out: str = "out") -> list[list[str]]:
    from tools.bench import run_infernix_bench_matrix as matrix

    tree = fake_matrix_tree(tmp_path)
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))
    executed: list[list[str]] = []

    def fake_run(command, stdout_path, stderr_path) -> int:
        executed.append(list(command))
        report = Path(command[command.index("--output-file") + 1])
        report.write_text(
            json.dumps(
                {
                    "schema_version": REPORT_SCHEMA_VERSION,
                    "artifact_type": "infernix_bench_report",
                    "tool": "infernix_bench",
                    "artifact": {"path": command[command.index("--weights") + 1]},
                    "tests": [{"label": "pp128", "prefill_tok_s_mean": 123.0}] if tests is None else tests,
                }
            ),
            encoding="utf-8",
        )
        return returncode

    monkeypatch.setattr(matrix, "run_command", fake_run)
    argv = [
        "--preset", "smoke", "--bench", str(tree["bench"]), "--weights", str(weights),
        "--corpus", str(tree["corpus"]), "--output-dir", str(tmp_path / out), "--no-build",
        "--limit", "1",
    ]
    assert matrix.main([*argv, "--resume"] if resume else argv) == expect
    return executed


def test_resume_reuses_a_report_only_for_the_same_command_and_inputs(tmp_path, monkeypatch) -> None:
    old, new = tmp_path / "old.ninfer", tmp_path / "new.ninfer"
    old.write_bytes(b"old weights")
    new.write_bytes(b"new weights")
    assert len(run_matrix(tmp_path, monkeypatch, old, resume=False)) == 1
    # Same command and unchanged files: the report is reused.
    assert run_matrix(tmp_path, monkeypatch, old, resume=True) == []
    # Another weights file: the old result must not stand in for it.
    rerun = run_matrix(tmp_path, monkeypatch, new, resume=True)
    assert len(rerun) == 1 and str(new.resolve()) in rerun[0]
    # The same path with other contents is another artifact.
    new.write_bytes(b"different weights of another size")
    assert len(run_matrix(tmp_path, monkeypatch, new, resume=True)) == 1


def weights_file(tmp_path: Path) -> Path:
    weights = tmp_path / "w.ninfer"
    weights.write_bytes(b"weights")
    return weights


def test_a_failed_child_and_an_empty_report_are_not_results(tmp_path, monkeypatch) -> None:
    """RX-563, RX-564: the failed child's valid-looking row is not summarized; an empty test array is a failure
    that is neither counted complete nor signed for reuse."""
    weights = weights_file(tmp_path)
    run_matrix(tmp_path, monkeypatch, weights, resume=False, returncode=2, expect=1, out="failed")
    assert (tmp_path / "failed" / "summary.csv").read_text(encoding="utf-8") == ""
    failures = json.loads((tmp_path / "failed" / "failures.json").read_text(encoding="utf-8"))
    assert failures[0]["returncode"] == 2

    run_matrix(tmp_path, monkeypatch, weights, resume=False, tests=[], expect=1, out="empty")
    assert not list((tmp_path / "empty" / "json").rglob("*.identity.json"))
    assert "no measurement" in (tmp_path / "empty" / "failures.json").read_text(encoding="utf-8")
    # Resuming over the schema-valid empty report runs the case again instead of reusing it.
    assert len(run_matrix(tmp_path, monkeypatch, weights, resume=True, tests=[], expect=1, out="empty")) == 1


def test_a_partial_or_metric_free_report_is_not_a_result(tmp_path, monkeypatch) -> None:
    """RX-799: the case asks for pp128 only; another test, a missing one, a row with no rate or a non-finite
    rate is not that measurement."""
    from tools.bench.run_infernix_bench_matrix import BenchCase, expected_test_labels, has_measurements

    case = BenchCase("prefill_length", "p", ("-p", "128,256", "-n", "8", "-pg", "64,4"), 1, 0)
    assert expected_test_labels(case.args) == ["pp128", "pp256", "tg8", "pp64+tg4"]
    good = [{"label": "pp128", "prefill_tok_s_mean": 1.0}, {"label": "pp256", "prefill_tok_s_mean": 1.0},
            {"label": "tg8", "decode_output_tok_s_mean": 2.0},
            {"label": "pp64+tg4", "prefill_tok_s_mean": 1.0, "decode_output_tok_s_mean": 2.0}]
    assert has_measurements({"tests": good}, case)
    assert not has_measurements({"tests": good[:2]}, case)  # an interrupted multi-test output
    assert not has_measurements({"tests": [{"label": "pp128"}, *good[1:]]}, case)  # no metrics
    assert not has_measurements({"tests": [dict(good[0], prefill_tok_s_mean=float("nan")), *good[1:]]}, case)
    assert not has_measurements({"tests": [good[0], good[1], good[2], {"label": "pp64+tg4", "prefill_tok_s_mean": 1.0}]}, case)

    weights = weights_file(tmp_path)
    run_matrix(tmp_path, monkeypatch, weights, resume=False, tests=[{"label": "pp128"}], expect=1, out="nometric")
    assert not list((tmp_path / "nometric" / "json").rglob("*.identity.json"))


def test_a_clean_rerun_removes_the_obsolete_failure_report(tmp_path, monkeypatch) -> None:
    """RX-565."""
    weights = weights_file(tmp_path)
    run_matrix(tmp_path, monkeypatch, weights, resume=False, returncode=2, expect=1)
    assert (tmp_path / "out" / "failures.json").is_file()
    run_matrix(tmp_path, monkeypatch, weights, resume=False)
    assert not (tmp_path / "out" / "failures.json").exists()


def test_resume_binds_the_report_bytes_and_the_corpus_manifest(tmp_path, monkeypatch) -> None:
    """DR-365, DR-978."""
    weights = weights_file(tmp_path)
    assert len(run_matrix(tmp_path, monkeypatch, weights, resume=False)) == 1
    assert run_matrix(tmp_path, monkeypatch, weights, resume=True) == []
    report = tmp_path / "out" / "json" / "prefill_length" / "prefill_p128_k0.json"
    # An older structurally valid report restored alone, with the newer sidecar left in place.
    report.write_text(report.read_text(encoding="utf-8").replace("123.0", "999.0"), encoding="utf-8")
    assert len(run_matrix(tmp_path, monkeypatch, weights, resume=True)) == 1
    assert run_matrix(tmp_path, monkeypatch, weights, resume=True) == []
    # The corpus provenance sidecar the bench loads appears, so the old result is not for this input.
    (tmp_path / "corpus.manifest.json").write_text("{}", encoding="utf-8")
    assert len(run_matrix(tmp_path, monkeypatch, weights, resume=True)) == 1


def test_pure_decode_needs_a_seed_token_and_the_corpus_grammar_is_the_benchs(tmp_path) -> None:
    """DR-977: an empty or unreadable token file is refused before the plan is announced."""
    from tools.bench import run_infernix_bench_matrix as matrix

    for text in ("", "7 \u0663"):
        corpus = tmp_path / "corpus.ids"
        corpus.write_text(text, encoding="utf-8")
        with pytest.raises(SystemExit):
            matrix.main(["--preset", "smoke", "--bench", str(tmp_path / "b"), "--weights",
                         str(weights_file(tmp_path)), "--corpus", str(corpus), "--output-dir",
                         str(tmp_path / "plan"), "--dry-run", "--suite", "pure_decode"])
    assert matrix.max_prompt_in_cases([BenchCase("pure_decode", "tg8", ("-n", "8"), 1, 0)]) == 1


def test_autobuild_rebuilds_the_binary_that_runs_and_refuses_an_external_one(tmp_path) -> None:
    """DR-874, DR-875."""
    from tools.bench import run_infernix_bench_matrix as matrix

    tree = tmp_path / "custom-build"
    release = tree / "bench" / "Release"
    release.mkdir(parents=True)
    (tree / "CMakeCache.txt").write_text("", encoding="utf-8")
    assert matrix.build_command(release / "infernix_bench.exe") == [
        "cmake", "--build", str(tree), "-j", "--target", "infernix_bench", "--config", "Release"]
    assert matrix.build_command(tree / "bench" / "infernix_bench")[:3] == ["cmake", "--build", str(tree)]
    with pytest.raises(SystemExit, match="--no-build"):
        matrix.build_command(tmp_path / "elsewhere" / "infernix_bench")
    assert matrix.default_bench().name == matrix.BENCH_NAME
