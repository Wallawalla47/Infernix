"""tools/reproducible_digest.py: request files, request-log digests and their comparison (no GPU)."""

import json

import pytest

from tools import reproducible_digest as rd
from tools.artifact.schema import ResourceSpec
from tools.artifact.writer import ArtifactWriter


def write_log(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def done(label, ids, request_id=1, reason="output_limit"):
    return {"event": "request_done", "server_instance_id": "s",
            "request": {"request_id": request_id, "label": label},
            "result": {"finish_reason": reason, "generated_token_ids": ids}}


def test_the_digest_needs_token_ids_a_normal_finish_and_compares_the_reason(tmp_path):
    # RX-572, DR-527
    a = tmp_path / "a.jsonl"
    for bad in ([None, "x", True, -1], [1.5], [1 << 40]):
        write_log(a, [done("greedy", bad)])
        with pytest.raises(ValueError, match="token ids"):
            rd.digests_from_log(a, ["greedy"])
    write_log(a, [done("greedy", [1, 2], reason="cancelled")])
    with pytest.raises(ValueError, match="did not finish normally"):
        rd.digests_from_log(a, ["greedy"])
    write_log(a, [done("greedy", [1, 2], reason="context_capacity")])
    first = rd.digests_from_log(a, ["greedy"])
    write_log(a, [done("greedy", [1, 2], reason="stop_token")])
    assert rd.compare(first, rd.digests_from_log(a, ["greedy"]), ["greedy"]) == ["greedy"]
    write_log(a, [done("greedy", [], reason="stop_token")])  # a genuinely empty output is still valid
    assert rd.digests_from_log(a, ["greedy"])["greedy"][1] == 0


def test_labels_must_be_findable_and_run_directories_distinct(tmp_path):
    # DR-481, DR-528
    path = tmp_path / "r.json"
    for label in ("", " ", " a", "a ", "café"):
        path.write_text(json.dumps([{"label": label, "body": {}}]))
        with pytest.raises(ValueError, match="label"):
            rd.read_requests(path)
    models = tmp_path / "m.json"
    for labels in (["A", "a"], ["x/y"], [".."], ["con."]):
        models.write_text(json.dumps([{"label": label, "model": "m"} for label in labels]))
        with pytest.raises(ValueError, match="label"):
            rd.read_models(models)


def test_further_arguments_may_not_override_what_the_check_owns():
    # DR-542 (and DR-480: a rotating request log would move earlier records out of the file read)
    for token in ("--port", "--port=1", "--request-log-jsonl", "--request-log-max-mib", "--lossless", "--expert-state"):
        with pytest.raises(ValueError, match="sets this itself"):
            rd.check_owned_options(["--max-concurrency", "2", token])
    rd.check_owned_options(["--max-concurrency", "2", "--draft-model", "d.ninfer"])


def test_digests_follow_the_ids_and_ignore_other_requests(tmp_path):
    log = tmp_path / "a.jsonl"
    write_log(log, [{"event": "server_start", "server_instance_id": "s"},
                    done("warm-1", [9, 9, 9], 1),
                    {"event": "request_start", "request": {"request_id": 2, "label": "greedy"}},
                    done("greedy", [1, 2, 3], 2),
                    done("seeded", [4, 5], 3),
                    done(None, [7], 4)])
    digests = rd.digests_from_log(log, ["greedy", "seeded"])
    assert set(digests) == {"greedy", "seeded"}
    assert digests["greedy"][1] == 3 and digests["seeded"][1] == 2
    other = tmp_path / "b.jsonl"
    write_log(other, [done("seeded", [4, 5], 8), done("greedy", [1, 2, 4], 9)])
    assert rd.compare(digests, rd.digests_from_log(other, ["greedy", "seeded"]), ["greedy", "seeded"]) == ["greedy"]


def test_a_missing_or_repeated_request_is_an_error(tmp_path):
    log = tmp_path / "a.jsonl"
    write_log(log, [done("greedy", [1])])
    with pytest.raises(ValueError, match="no request_done"):
        rd.digests_from_log(log, ["greedy", "seeded"])
    write_log(log, [done("greedy", [1], 1), done("greedy", [1], 2)])
    with pytest.raises(ValueError, match="twice"):
        rd.digests_from_log(log, ["greedy"])
    write_log(log, [{"event": "request_done", "request": {"label": "greedy"}, "result": {}}])
    with pytest.raises(ValueError, match="generated_token_ids"):
        rd.digests_from_log(log, ["greedy"])


def test_request_files_need_unique_labels_and_bodies(tmp_path):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps([{"label": "x", "body": {"messages": []}}]), encoding="utf-8")
    assert rd.read_requests(path)[0]["label"] == "x"
    for bad in ([], [{"label": "x"}], [{"label": "x", "body": {}}, {"label": "x", "body": {}}]):
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            rd.read_requests(path)


def test_each_process_runs_its_own_build_on_the_chosen_route(tmp_path):
    log = tmp_path / "b.jsonl"
    argv = rd.serve_argv("new/infernix-serve", "m.infernix", "lossless", 18432, log, "off",
                         ["--kv-dtype", "bf16", "--ngram-volume", "E:/Model Library/companion.ninfer"])
    assert argv[:3] == ["new/infernix-serve", "m.infernix", "--lossless"]
    assert "--reproducible" not in argv
    assert argv[-4:] == ["--kv-dtype", "bf16", "--ngram-volume", "E:/Model Library/companion.ninfer"]
    assert argv[argv.index("--request-log-jsonl") + 1] == str(log)


def tiny_artifact(path, architecture):
    with ArtifactWriter(path, [ResourceSpec("data", 16)],
                        components={"text": {"config": {"architectures": [architecture]}, "resources": {"data": "data"}}},
                        bindings={}) as writer:
        writer.write_object("data", bytes(16))
    return str(path)


def test_an_artifact_whose_experts_stay_in_vram_gets_no_expert_state(tmp_path):
    # infernix-serve refuses --expert-state for Inkling 2 (its experts stay in VRAM); the others take `off` or a file.
    inkling = tiny_artifact(tmp_path / "inkling.infernix", "Inkling2LoopForCausalLM")
    flash_next = tiny_artifact(tmp_path / "fn.infernix", "Qwen4ExpForCausalLM")
    assert not rd.takes_expert_state(inkling)
    assert rd.takes_expert_state(flash_next)
    log = tmp_path / "a.jsonl"
    assert "--expert-state" not in rd.serve_argv("serve", inkling, "reproducible", 18431, log, None, [])
    argv = rd.serve_argv("serve", flash_next, "reproducible", 18431, log, "off", [])
    assert argv[argv.index("--expert-state") + 1] == "off"


def test_model_files_need_unique_labels_and_paths(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(json.dumps([{"label": "27b", "model": "a.infernix"},
                                {"label": "fn", "model": "b.infernix", "args": ["--ngram-volume", "b.ngram"]}]),
                    encoding="utf-8")
    assert [m["label"] for m in rd.read_models(path)] == ["27b", "fn"]
    for bad in ([], [{"label": "x"}], [{"label": "", "model": "m"}], [{"label": "x", "model": "m", "args": "--x y"}],
                [{"label": "x", "model": "m"}, {"label": "x", "model": "n"}]):
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            rd.read_models(path)


def test_several_artifacts_and_routes_report_each_run(tmp_path, monkeypatch, capsys):
    """Each artifact runs on each route with its own arguments in its own directory; a difference in any run exits 1,
    a failure alone 2."""
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"label": "greedy", "body": {"messages": []}}]), encoding="utf-8")
    models = tmp_path / "models.json"
    models.write_text(json.dumps([{"label": "27b", "model": "a.infernix"},
                                  {"label": "fn", "model": "b.infernix", "args": ["--ngram-volume", "b.ngram"]}]),
                      encoding="utf-8")
    calls = []

    def fake(tag, args, out, model, route, serve, extra, port, warmup, reqs, at_once, cold):
        calls.append((tag, out.relative_to(tmp_path).as_posix(), model, route, serve, list(extra)))
        if model == "b.infernix" and route == "lossless" and fail:
            raise RuntimeError("infernix-serve exited")
        ids = [1, 2, 3] if not (tag == "b" and model == "b.infernix" and route == "reproducible") else [1, 2, 4]
        log = out / f"{tag}.jsonl"
        write_log(log, [done("greedy", ids)])
        return log

    monkeypatch.setattr(rd, "run_process", fake)
    argv = ["reproducible_digest.py", "--serve", "old", "--b-serve", "new", "--models", str(models), "--requests",
            str(requests), "--out", str(tmp_path / "out"), "--route", "both"]
    fail = False
    monkeypatch.setattr("sys.argv", argv)
    assert rd.main() == 1
    assert len(calls) == 8
    assert ("b", "out/fn/lossless", "b.infernix", "lossless", "new", ["--ngram-volume", "b.ngram"]) in calls
    assert ("a", "out/27b/reproducible", "a.infernix", "reproducible", "old", []) in calls
    report = capsys.readouterr().out
    assert "fn reproducible  greedy" in report and "DIFFERENT" in report
    assert "3 of 4 runs the same; different: fn reproducible; failed: -" in report
    fail = True
    calls.clear()
    assert rd.main() == 1  # the difference outranks the failure
    models.write_text(json.dumps([{"label": "fn", "model": "b.infernix"}]), encoding="utf-8")
    monkeypatch.setattr("sys.argv", argv[:-2] + ["--route", "lossless"])
    assert rd.main() == 2


def test_a_warm_up_that_gave_no_warm_prefix_is_reported_and_can_fail_the_run(tmp_path, monkeypatch, capsys):
    # RX-1402: identical digests from requests that restored nothing did not check the warm-prefix case.
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"label": "greedy", "body": {"messages": []}}]), encoding="utf-8")
    warmup = tmp_path / "warmup.json"
    warmup.write_text(json.dumps([{"label": "warm", "body": {"messages": []}}]), encoding="utf-8")
    hits = {"b": 0}

    def fake(tag, args, out, model, route, serve, extra, port, warm, reqs, at_once, cold):
        record = done("greedy", [1, 2, 3])
        record["result"]["prefix_cache_hit_tokens"] = hits.get(tag, 0)
        log = out / f"{tag}.jsonl"
        write_log(log, [record])
        return log

    monkeypatch.setattr(rd, "run_process", fake)
    argv = ["reproducible_digest.py", "--serve", "s", "--model", "m.infernix", "--requests", str(requests),
            "--out", str(tmp_path), "--b-warmup", str(warmup)]
    monkeypatch.setattr("sys.argv", argv)
    assert rd.main() == 0
    assert "B restored no cached prefix for 1 of 1" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", argv + ["--b-require-warm-prefix"])
    assert rd.main() == 2
    capsys.readouterr()
    hits["b"] = 64
    assert rd.main() == 0
    assert "B restored no cached prefix" not in capsys.readouterr().out


def test_repeatable_option_tokens_keep_a_path_with_spaces_whole(tmp_path, monkeypatch):
    """--a/--b/--models args are token lists: a companion path with a space reaches infernix-serve as one argument."""
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"label": "greedy", "body": {"messages": []}}]), encoding="utf-8")
    companion = "E:/Model Library/companion.ninfer"
    seen = {}

    def fake(tag, args, out, model, route, serve, extra, port, warmup, reqs, at_once, cold):
        seen[tag] = list(extra)
        log = out / f"{tag}.jsonl"
        write_log(log, [done("greedy", [1])])
        return log

    monkeypatch.setattr(rd, "run_process", fake)
    monkeypatch.setattr("sys.argv", ["reproducible_digest.py", "--serve", "s", "--model", "m.infernix", "--requests",
                                     str(requests), "--out", str(tmp_path), "--a=--draft-model", f"--a={companion}",
                                     "--b=--max-concurrency", "--b=2"])
    assert rd.main() == 0
    assert seen == {"a": ["--draft-model", companion], "b": ["--max-concurrency", "2"]}
