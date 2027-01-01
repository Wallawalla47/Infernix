"""tools/reproducible_digest.py: request files, request-log digests and their comparison (no GPU)."""

import json
import os
import threading
import time

import pytest

from tools import reproducible_digest as rd
from tools.artifact.framing import HEADER, MAGIC, PART_MAGIC
from tools.artifact.schema import ResourceSpec, encode_directory, plan_objects
from tools.artifact.writer import ArtifactWriter


@pytest.fixture(autouse=True)
def mock_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))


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


def test_an_artifact_without_offloaded_experts_gets_no_expert_state(tmp_path):
    # infernix-serve refuses --expert-state for Inkling 2 (its experts stay in VRAM) and Muse Glimmer (it has none); the
    # others take `off` or a file.
    inkling = tiny_artifact(tmp_path / "inkling.infernix", "Inkling2LoopForCausalLM")
    muse = tiny_artifact(tmp_path / "muse.infernix", "MuseGlimmerForConditionalGeneration")
    flash_next = tiny_artifact(tmp_path / "fn.infernix", "Qwen4ExpForCausalLM")
    assert not rd.takes_expert_state(inkling)
    assert not rd.takes_expert_state(muse)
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


def test_a_baseline_names_its_files_by_content(tmp_path):
    first = tiny_artifact(tmp_path / "a.infernix", "Inkling2LoopForCausalLM")
    again = tiny_artifact(tmp_path / "b.infernix", "Inkling2LoopForCausalLM")  # the same content converted again
    (tmp_path / "one").mkdir(), (tmp_path / "two").mkdir()
    adapters = [tmp_path / folder / "adapter_model.safetensors" for folder in ("one", "two")]
    for index, adapter in enumerate(adapters):
        adapter.write_bytes(bytes([index]) * 100)
        (adapter.parent / "adapter_config.json").write_text("{}")
    key = lambda model, *extra: rd.baseline_key({"model": model}, "lossless", [str(token) for token in extra])
    assert key(first, "--lora", adapters[0]) == key(first, "--lora", adapters[0])
    assert key(first) != key(again)
    assert key(first, "--lora", adapters[0]) != key(first, "--lora", adapters[1])


@pytest.mark.parametrize("flag", ["--lora", "--dynamic-lora", "--loop-adapter"])
def test_baseline_tracks_the_resolved_pair(tmp_path, flag):
    model = tiny_artifact(tmp_path / "model.infernix", "Inkling2LoopForCausalLM")
    folder = tmp_path / "adapter"
    folder.mkdir()
    stem = "ckpt_42" if flag == "--loop-adapter" else "adapter_model"
    weights = folder / (stem + ".safetensors")
    config = folder / ("ckpt_42.json" if flag == "--loop-adapter" else "adapter_config.json")
    with weights.open("wb") as out:
        out.truncate((32 << 20) + 1)
    config.write_text('{"alpha":1}')
    key = lambda path: rd.baseline_key({"model": model}, "reproducible", [flag, str(path)])
    before = key(folder)
    assert key(weights) == before
    config.write_text('{"alpha":2}')
    assert key(weights) != before and key(folder) != before
    config.write_text('{"alpha":1}')
    moved = folder.rename(tmp_path / "moved")
    assert key(moved) == before
    with (moved / weights.name).open("r+b") as out:
        out.seek(16 << 20)
        out.write(b"x")
    assert key(moved) != before


@pytest.mark.parametrize("secondary", [False, True])
def test_preflight_protects_continuation_files(tmp_path, monkeypatch, secondary):
    entry = tmp_path / "multi.infernix"
    part = tmp_path / "a.jsonl"
    objects = plan_objects([ResourceSpec("data", 8192)])
    directory = encode_directory(dict(
        components={"text": {"config": {}, "resources": {"data": "data"}}},
        objects=[obj.to_json() for obj in objects], bindings={}, uses=[], metadata={}, provenance={},
        files=[dict(path=None, payload_bytes=4096), dict(path=part.name, payload_bytes=4096)]))
    ident = bytes(range(16))
    entry.write_bytes((HEADER.pack(MAGIC, len(directory), ident) + directory).ljust(4096, bytes(1)) + bytes(4096))
    data = HEADER.pack(PART_MAGIC, 1, ident).ljust(4096, bytes(1)) + bytes(4096)
    part.write_bytes(data)
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"label": "x", "body": {}}]))
    model = tiny_artifact(tmp_path / "main.infernix", "Inkling2LoopForCausalLM") if secondary else str(entry)
    extra = ["--b=--draft-model", "--b", str(entry)] if secondary else []
    monkeypatch.setattr(rd, "run_process", lambda *a: pytest.fail("process started before collision check"))
    monkeypatch.setattr("sys.argv", ["digest", "--model", model, "--serve", "s", "--out", str(tmp_path),
                                     "--requests", str(requests), *extra])
    assert rd.main() == 2 and part.read_bytes() == data


def test_preflight_protects_implicit_adapter_config_alias(tmp_path, monkeypatch):
    folder = tmp_path / "adapter"
    folder.mkdir()
    cfg = folder / "adapter_config.json"
    cfg.write_text("{}")
    os.link(cfg, tmp_path / "b.serve.log")
    model = tiny_artifact(tmp_path / "model.infernix", "Inkling2LoopForCausalLM")
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"label": "x", "body": {}}]))
    monkeypatch.setattr(rd, "run_process", lambda *a: pytest.fail("process started before collision check"))
    monkeypatch.setattr("sys.argv", ["digest", "--model", model, "--serve", "s", "--out", str(tmp_path),
                                     "--requests", str(requests), "--a=--lora", "--a", str(folder)])
    assert rd.main() == 2 and cfg.read_text() == "{}"


def test_a_saved_baseline_is_compared_only_with_the_same_run(tmp_path, monkeypatch, capsys):
    model = tiny_artifact(tmp_path / "m.infernix", "Inkling2LoopForCausalLM")
    volume = tmp_path / "v.ngram"
    volume.write_bytes(b"v")
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"label": "greedy", "body": {"messages": []}}]), encoding="utf-8")
    saved = tmp_path / "base.json"
    ids, tags = [1, 2, 3], []

    def fake(tag, args, out, model, route, serve, extra, port, warmup, reqs, at_once, cold):
        tags.append(tag)
        write_log(out / f"{tag}.jsonl", [done("greedy", ids)])
        return out / f"{tag}.jsonl"

    monkeypatch.setattr(rd, "run_process", fake)

    def run(*extra, artifact=model):
        monkeypatch.setattr("sys.argv", ["reproducible_digest.py", "--serve", "s", "--model", artifact, "--requests", str(requests),
                                         "--out", str(tmp_path / "out"), "--route", "lossless", *extra])
        return rd.main()

    with_volume = ["--a=--ngram-volume", "--a", str(volume)]
    assert run("--against", str(saved), *with_volume) == 2  # no such file
    assert run("--record", str(saved), *with_volume) == 0 and tags == ["a"]  # one process
    assert run("--record", str(saved), *with_volume) == 2  # never written over
    assert run("--against", str(saved), *with_volume) == 0
    assert "1 of 1 requests as saved" in capsys.readouterr().out
    moved = tmp_path / "elsewhere"
    moved.mkdir()
    (moved / "v.ngram").write_bytes(b"v")
    assert run("--against", str(saved), "--a=--ngram-volume", "--a", str(moved / "v.ngram")) == 0  # a file may move
    ids = [1, 2, 4]
    assert run("--against", str(saved), *with_volume) == 1
    ids = [1, 2, 3]
    tags.clear()
    assert run("--against", str(saved), *with_volume, "--a=--kv-dtype", "--a", "int8") == 2  # other options
    other = ArtifactWriter(tmp_path / "o.infernix", [ResourceSpec("data", 32)],
                           components={"text": {"config": {"architectures": ["Inkling2LoopForCausalLM"]}, "resources": {"data": "data"}}},
                           bindings={})
    with other as writer:
        writer.write_object("data", bytes(32))
    assert run("--against", str(saved), *with_volume, artifact=str(tmp_path / "o.infernix")) == 2  # another artifact
    requests.write_text(json.dumps([{"label": "greedy", "body": {"messages": [], "seed": 1}}]), encoding="utf-8")
    assert run("--against", str(saved), *with_volume) == 2 and tags == []  # other requests: refused before anything runs
    with pytest.raises(SystemExit):
        run("--against", str(saved), "--b-serve", "new")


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


class FakeProcess:
    returncode = None

    def poll(self):
        return None


class Healthy:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_readiness_needs_the_launched_childs_own_server_start_record(tmp_path, monkeypatch):
    # RX-815: another listener's /health answer does not make the child ready.
    log = tmp_path / "b.jsonl"
    monkeypatch.setattr(rd.urllib.request, "urlopen", lambda *a, **k: Healthy())
    monkeypatch.setattr(rd.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="not ready"):
        rd.wait_ready(18432, FakeProcess(), 0.05, log)  # a stranger answers /health; the child wrote nothing
    write_log(log, [{"event": "server_start", "server": {"port": 18431}}])
    with pytest.raises(RuntimeError, match="not ready"):
        rd.wait_ready(18432, FakeProcess(), 0.05, log)  # a start record of another port is not this child's
    write_log(log, [{"event": "server_start", "server": {"port": 18432}}])
    rd.wait_ready(18432, FakeProcess(), 5, log)


def test_concurrent_requests_are_released_together_and_overlap_is_checked_in_the_log(tmp_path, monkeypatch):
    # RX-814
    lock = threading.Lock()
    state = {"now": 0, "most": 0}

    def post(port, item, timeout, model):
        with lock:
            state["now"] += 1
            state["most"] = max(state["most"], state["now"])
        time.sleep(0.2)
        with lock:
            state["now"] -= 1

    monkeypatch.setattr(rd, "post", post)
    rd.post_at_once(1, [{"label": f"r{i}"} for i in range(4)], 5, "m")
    assert state["most"] == 4  # all four were in flight together

    def span(label, start, end):
        return [{"event": "request_start", "timestamp_unix_ms": start, "request": {"label": label}},
                {"event": "request_done", "timestamp_unix_ms": end, "request": {"label": label}}]

    log = tmp_path / "b.jsonl"
    write_log(log, [*span("a", 1000, 1500), *span("b", 1600, 2000)])
    assert not rd.overlapped(log, ["a", "b"])  # served one after the other
    write_log(log, [*span("a", 1000, 1500), *span("b", 1400, 2000)])
    assert rd.overlapped(log, ["a", "b"])
    assert not rd.overlapped(log, ["a", "c"])  # a label without a span cannot show overlap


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


def test_no_run_starts_when_one_of_them_would_replace_an_input(tmp_path, monkeypatch, capsys):
    """IC-D429: a request file named like a process's log was removed before that process was started."""
    out = tmp_path / "out"
    body = json.dumps([{"label": "greedy", "body": {"messages": []}}, {"label": "warm", "body": {"messages": []}}])
    other = json.dumps([{"label": "other", "body": {"messages": []}}])
    plain = tmp_path / "requests.json"
    plain.write_text(body, encoding="utf-8")
    started = []
    monkeypatch.setattr(rd, "run_process", lambda *a, **k: started.append(a))

    def refused(*argv, path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["reproducible_digest.py", "--serve", "s", "--out", str(out), *argv])
        assert rd.main() == 2 and not started
        assert "same file" in capsys.readouterr().err
        assert path.read_text(encoding="utf-8") == content
        path.unlink()

    one = ["--model", "m.infernix"]
    for name in ("a.jsonl", "b.serve.log"):
        refused(*one, "--requests", str(out / name), path=out / name, content=body)
    refused(*one, "--requests", str(plain), "--b-warmup", str(out / "a.jsonl"), path=out / "a.jsonl", content=other)
    # A later run's log, and a further argument's file: the first run must not start either.
    models = tmp_path / "models.json"
    models.write_text(json.dumps([{"label": "27b", "model": "a.infernix"}, {"label": "fn", "model": "b.infernix"}]),
                      encoding="utf-8")
    nested = out / "fn" / "lossless" / "b.jsonl"
    several = ["--models", str(models), "--route", "both", "--requests", str(plain)]
    refused(*several, f"--a=--ngram-volume={nested}", path=nested, content="volume")
    refused(*several, "--expert-state", str(out / "fn" / "lossless" / "a.expert-state"),
            path=out / "fn" / "lossless" / "a.expert-state", content="state")
    # --record naming a log of the run it records: not written yet, so only the two plans can show it.
    monkeypatch.setattr("sys.argv", ["reproducible_digest.py", "--serve", "s", "--out", str(out), *one,
                                     "--requests", str(plain), "--record", str(out / "a.jsonl")])
    assert rd.main() == 2 and not started


def test_each_run_is_counted_once(tmp_path, monkeypatch, capsys):
    """IC-D436: a run that differed and failed two conditions was subtracted three times ("-4 of 2")."""
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"label": label, "body": {}} for label in ("x", "y")]), encoding="utf-8")
    warmup = tmp_path / "warmup.json"
    warmup.write_text(json.dumps([{"label": "warm", "body": {}}]), encoding="utf-8")
    state = {"differs": True}

    def fake(tag, args, out, model, route, serve, extra, port, warm, reqs, at_once, cold):
        ids = [2] if tag == "b" and state["differs"] else [1]
        write_log(out / f"{tag}.jsonl", [done(label, ids) for label in ("x", "y")])
        return out / f"{tag}.jsonl"

    monkeypatch.setattr(rd, "run_process", fake)
    base = ["reproducible_digest.py", "--serve", "s", "--model", "m.infernix", "--requests", str(requests),
            "--route", "both", "--out", str(tmp_path / "out")]

    def run(*extra):
        monkeypatch.setattr("sys.argv", [*base, *extra])
        return rd.main(), capsys.readouterr().out

    status, report = run("--b-warmup", str(warmup), "--b-require-warm-prefix", "--b-concurrent")
    assert status == 1  # the difference outranks the failed conditions
    assert ("0 of 2 runs the same; different: reproducible, lossless; failed: reproducible, lossless" in report)
    state["differs"] = False
    status, report = run("--b-warmup", str(warmup), "--b-require-warm-prefix")
    assert status == 2 and "0 of 2 runs the same; different: -; failed: reproducible, lossless" in report
    status, report = run()
    assert status == 0 and "2 of 2 runs the same; different: -; failed: -" in report
    monkeypatch.setattr(rd, "baseline_key", lambda entry, route, extra: {})
    status, report = run("--record", str(tmp_path / "base.json"))
    assert status == 0 and "2 of 2 runs gave their digests" in report and "runs the same" not in report
