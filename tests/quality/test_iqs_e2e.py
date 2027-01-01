"""The statistics and scoring behind IQS-2's end-to-end checks (tools/quality/iqs_e2e.py): the chi-square tail,
the homogeneity test speculation is judged by, loop detection and answer extraction."""

from __future__ import annotations

import json
import random

import pytest

from tools.quality import iqs_e2e


@pytest.mark.parametrize("x,k,p", [(3.841459, 1, 0.05), (18.307038, 10, 0.05), (6.634897, 1, 0.01),
                                   (0.0, 3, 1.0), (124.342113, 100, 0.05), (2.0, 4, 0.7357589)])
def test_chi2_tail_matches_tables(x, k, p):
    assert iqs_e2e.chi2_sf(x, k) == pytest.approx(p, rel=1e-5, abs=1e-12)


def test_homogeneity_accepts_one_distribution_and_rejects_two():
    rng = random.Random(5)
    words = ["blue", "red", "green", "grey", "teal"]
    weights = [0.4, 0.3, 0.15, 0.1, 0.05]
    a = rng.choices(words, weights, k=400)
    b = rng.choices(words, weights, k=400)
    assert iqs_e2e.homogeneity(a, b)[0] > 1e-3
    shifted = rng.choices(words, [0.25, 0.45, 0.15, 0.1, 0.05], k=400)
    assert iqs_e2e.homogeneity(a, shifted)[0] < 1e-3


def test_homogeneity_sees_disjoint_rare_categories():
    # RX-1341: 40 shared items and 360 in categories of each sample's own, every one rare: merging the rare ones
    # across both samples left two identical bins (p 1) though the samples share a tenth of their mass
    a = ["x"] * 40 + [f"a{i // 2}" for i in range(360)]
    b = ["x"] * 40 + [f"b{i // 2}" for i in range(360)]
    assert iqs_e2e.homogeneity(a, b, permutations=2000)[0] < 1e-3
    # one sparse distribution sampled twice still matches
    rng = random.Random(9)
    words = [f"w{i}" for i in range(300)]
    weights = [1.0 / (i + 1) for i in range(300)]
    same_a = rng.choices(words, weights, k=400)
    same_b = rng.choices(words, weights, k=400)
    assert iqs_e2e.homogeneity(same_a, same_b, permutations=2000)[0] > 1e-3
    # a single category, or categories seen once each, leave nothing to compare
    assert iqs_e2e.homogeneity(["x"] * 10, ["x"] * 10) == (1.0, 0)
    assert iqs_e2e.homogeneity(["a", "b"], ["c", "d"]) == (1.0, 0)


def test_looping_and_answers():
    assert iqs_e2e.looping(" ".join(["so the total is twelve and we check again"] * 20))
    assert not iqs_e2e.looping(" ".join(f"step {i} adds {i * 3}" for i in range(200)))
    assert iqs_e2e.gsm_answer("First 3 + 4 = 7, then $1,250.\nAnswer: 1,250.") == "1250"
    assert iqs_e2e.gsm_answer("no number here") is None
    # RX-1336: a fraction or exponent is that answer, not its leading integer; signs, commas and decimals still parse
    assert iqs_e2e.gsm_answer("Answer: 3/2") != "3" and iqs_e2e.gsm_answer("Answer: 3e2") != "3"
    assert iqs_e2e.gsm_answer("so 3/2 of them") is None
    assert iqs_e2e.gsm_answer("Answer: **-1,024**") == "-1024" and iqs_e2e.gsm_answer("Answer: 2.5.") == "2.5"


def test_the_comparison_is_proven_by_any_artifacts_negative_control(tmp_path: Path) -> None:
    from types import SimpleNamespace

    def result(name: str, control: int | None) -> str:
        path = tmp_path / f"{name}.json"
        body = {"passed": True} if control is None else {"passed": True, "negative_control": {"differences": control}}
        path.write_text(json.dumps(body), encoding="utf-8")
        return str(path)

    seen = iqs_e2e.check_sensitivity(SimpleNamespace(results=[result("q27", 5), result("q35", 0), result("fp8", None)]))
    assert seen["passed"] and seen["controls"] == {"q27": 5, "q35": 0}
    blind = iqs_e2e.check_sensitivity(SimpleNamespace(results=[result("a", 0), result("b", 0)]))
    assert not blind["passed"]
    assert not iqs_e2e.check_sensitivity(SimpleNamespace(results=[result("c", None)]))["passed"]


def test_task_audit_is_paired_non_inferiority_on_the_items_that_differ() -> None:
    # 250 items, 16 answered differently, 2 more lost than gained (the 35B run of 2026-10-24): within 5 points
    base = [True] * 200 + [False] * 50
    fast = list(base)
    for i in range(9):
        fast[i] = False           # only the reproducible route answers these
    for i in range(200, 207):
        fast[i] = True            # only the default route answers these
    result = iqs_e2e.paired_loss(base, fast, 0.05)
    assert (result["only_reproducible"], result["only_default"], result["flips"]) == (9, 7, 16)
    assert result["loss"] == pytest.approx(2 / 250) and result["passed"]
    # a route that loses 25 items it used to answer fails, whatever it gains back by chance
    worse = [False] * 25 + base[25:]
    assert not iqs_e2e.paired_loss(base, worse, 0.05)["passed"]


def test_golden_hashes_are_recorded_then_disclosed(tmp_path) -> None:
    # A build may change the reproducible route's bits by a declared numerics change (model-quality.md 6.1):
    # a changed hash is reported with the new hashes, never failed.
    store = tmp_path / "golden.json"
    first = iqs_e2e.golden(store, "digest-a", "p1", ["x", "y"])["golden"]
    assert first["recorded"] and store.is_file()
    assert iqs_e2e.golden(store, "digest-a", "p1", ["x", "y"])["golden"]["equal"]
    changed = iqs_e2e.golden(store, "digest-a", "p1", ["x", "z"])["golden"]
    assert not changed["equal"] and changed["changed"] == [1] and changed["hashes"] == ["x", "z"]
    assert "passed" not in changed


def test_golden_coverage_and_baseline_drift_is_not_a_numerics_change(tmp_path) -> None:
    store = tmp_path / "golden.json"
    iqs_e2e.golden(store, "digest-a", "p1", ["x", "y"])
    for hashes in (["x"], ["x", "y", "z"]):          # shortened and lengthened runs
        drift = iqs_e2e.golden(store, "digest-a", "p1", hashes)["golden"]
        assert not drift["equal"] and drift["incompatible"] and drift["changed"] == []
        assert "different cases" in drift["detail"]
    other_model = iqs_e2e.golden(store, "digest-b", "p1", ["x", "y"])["golden"]
    assert other_model["incompatible"] and "another artifact" in other_model["detail"]
    other_prompts = iqs_e2e.golden(store, "digest-a", "p2", ["x", "y"])["golden"]
    assert other_prompts["incompatible"] and "another request set" in other_prompts["detail"]
    legacy = tmp_path / "legacy.json"                # a baseline of the format that named the artifact by file name
    legacy.write_text(json.dumps({"artifact": "a.infernix", "prompts": "p1", "hashes": ["x", "y"]}), encoding="utf-8")
    old = iqs_e2e.golden(legacy, "digest-a", "p1", ["x", "y"])["golden"]
    assert old["incompatible"] and "older format" in old["detail"]


def test_the_golden_binds_the_artifacts_content_not_its_name_or_place(tmp_path) -> None:
    # RX-1406
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "m.infernix").write_bytes(b"model one")
    (tmp_path / "b" / "m.infernix").write_bytes(b"model TWO")          # the same name, another model
    (tmp_path / "moved.infernix").write_bytes(b"model one")            # the same model, elsewhere
    digest = iqs_e2e.artifact_digest
    assert digest(str(tmp_path / "a" / "m.infernix")) == digest(str(tmp_path / "moved.infernix"))
    assert digest(str(tmp_path / "a" / "m.infernix")) != digest(str(tmp_path / "b" / "m.infernix"))
    store = tmp_path / "golden.json"
    iqs_e2e.golden(store, digest(str(tmp_path / "a" / "m.infernix")), "p", ["x"])
    assert iqs_e2e.golden(store, digest(str(tmp_path / "moved.infernix")), "p", ["x"])["golden"]["equal"]
    assert iqs_e2e.golden(store, digest(str(tmp_path / "b" / "m.infernix")), "p", ["x"])["golden"]["incompatible"]


def test_identity_binds_the_finish_reason() -> None:
    # RX-859
    stop = {"content": "42", "reasoning": "", "finish_reason": "stop"}
    cut = dict(stop, finish_reason="length")
    assert iqs_e2e.same(stop, dict(stop)) and not iqs_e2e.same(stop, cut)
    assert iqs_e2e.response_hash(stop) != iqs_e2e.response_hash(cut)


def test_the_mmlu_grader_reads_the_answer_not_an_article() -> None:
    # RX-856
    letter = iqs_e2e.mmlu_letter
    assert [letter(t) for t in ("B", " B.\n", "(C)", "**D**", "Answer: A", "The answer is B.", "B. Paris", "C, because")] == \
        ["B", "B", "C", "D", "A", "B", "B", "C"]
    assert letter("A reasonable answer is B") is None and letter("It is B") is None and letter("") is None
    assert letter("Both A and B") is None


def test_numeric_answers_compare_as_exact_finite_decimals() -> None:
    # RX-860
    equal = iqs_e2e.gsm_equal
    assert equal("42.0", "42") and equal("42", "42.00") and equal("1250", "1,250") and equal("4.2e1", "42")
    assert not equal("42.5", "42") and not equal(None, "42") and not equal("3/2", "1.5") and not equal("Infinity", "42")
    assert not equal("0.1000000000000000000001", "0.1")           # exact, not a float comparison


def test_a_task_sample_the_file_cannot_supply_is_an_error_not_a_smaller_sample() -> None:
    # RX-861
    assert len(iqs_e2e.gsm8k(250)) == 250 and len(iqs_e2e.gsm8k(8, first=16)) == 8
    with pytest.raises(ValueError, match="234 rows after the first 16, 250 asked for"):
        iqs_e2e.gsm8k(250, first=16)
    with pytest.raises(ValueError, match="501 asked for"):
        iqs_e2e.mmlu(501)
    with pytest.raises(ValueError, match="positive"):
        iqs_e2e.gsm8k(0)


def test_a_server_option_cannot_override_what_the_check_sets() -> None:
    # RX-857
    for option in ("--max-concurrency", "--max-concurrency=1", "--port", "--port=9", "--reproducible"):
        with pytest.raises(ValueError, match="set by the check itself"):
            iqs_e2e.reject_harness_options(["--kv-dtype", "bf16", option])
    iqs_e2e.reject_harness_options(["--kv-dtype", "bf16", "--max-context", "16384", "--spec", "off"])
    with pytest.raises(SystemExit):
        iqs_e2e.main(["tasks", "--serve", "s", "--artifact", "a", "--out", "o.json", "--server-arg=--max-concurrency=1"])


def test_a_server_that_survives_the_timeout_is_killed_and_reaped(tmp_path, monkeypatch) -> None:
    # RX-858
    import io
    import subprocess
    import urllib.request

    events = []

    class Process:
        pid = 7

        def poll(self):
            return None

        def send_signal(self, sig):
            events.append(sig)

        def kill(self):
            events.append("kill")

        def wait(self, timeout=None):
            events.append(f"wait {timeout}")
            if "kill" not in events:
                raise subprocess.TimeoutExpired("serve", timeout)
            return 0

    monkeypatch.setattr(iqs_e2e.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b'{"data": [{"id": "m"}]}'))
    with pytest.raises(RuntimeError, match="unqualified server shutdown"):
        with iqs_e2e.server("exe", "art", [], tmp_path / "log"):
            pass
    receipt = json.loads((tmp_path / "log.shutdown.jsonl").read_text())
    assert receipt["forced"] and not receipt["clean"] and receipt["returncode"] == 0
    import signal
    import sys
    expected = signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGTERM
    assert events == [expected, "wait 120", "kill", "wait 60"]

    class Unkillable(Process):
        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("serve", timeout)

    monkeypatch.setattr(iqs_e2e.subprocess, "Popen", lambda *a, **k: Unkillable())
    with pytest.raises(RuntimeError, match="did not exit after being killed"):
        with iqs_e2e.server("exe", "art", [], tmp_path / "log"):
            pass


def test_sensitivity_verdict_does_not_depend_on_order_for_equal_basenames(tmp_path) -> None:
    from types import SimpleNamespace
    paths = []
    for folder, control in (("a", 3), ("b", 0)):
        (tmp_path / folder).mkdir()
        path = tmp_path / folder / "result.json"
        path.write_text(json.dumps({"negative_control": {"differences": control}}), encoding="utf-8")
        paths.append(str(path))
    forward = iqs_e2e.check_sensitivity(SimpleNamespace(results=paths))
    backward = iqs_e2e.check_sensitivity(SimpleNamespace(results=paths[::-1]))
    assert forward["passed"] and backward["passed"] and forward["controls"] == backward["controls"]
    assert sorted(forward["controls"].values()) == [0, 3]


def test_specdist_refuses_zero_samples_and_disjoint_outputs_are_inconclusive(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace
    args = SimpleNamespace(spec_args=["--spec", "x"], samples=0, serve="s", artifact="a", server_args=[], mistral5=False,
                           log=tmp_path / "log")
    started = []
    monkeypatch.setattr(iqs_e2e, "server", lambda *a, **k: started.append(1))
    with pytest.raises(ValueError, match="positive"):
        iqs_e2e.check_specdist(args)
    assert not started

    from contextlib import contextmanager

    class Arm:
        def __init__(self, spec):
            self.spec = spec
            self.cohort = 0
            self.totals = [0, 0]

        def metric(self, name):
            return self.totals[int("accepted" in name)]

        def many(self, requests, workers):
            delta = treatment[self.cohort] if self.spec else plain
            self.totals = [a + b for a, b in zip(self.totals, delta)]
            self.cohort += 1
            return [{"content": f"{self.spec}-{i}" if disjoint else str(i % 2)} for i in range(len(requests))]

    @contextmanager
    def fake_server(exe, artifact, extra, log, concurrency=4):
        yield Arm("off" not in extra)

    monkeypatch.setattr(iqs_e2e, "server", fake_server)
    args.samples = 20
    treatment = [(25, 10)] * 4
    plain = (0, 0)
    disjoint = True
    result = iqs_e2e.check_specdist(args)
    assert not result["passed"] and result["inconclusive"] and result["dof"] == [0] * 4
    disjoint = False
    result = iqs_e2e.check_specdist(args)
    assert result["passed"] and result["exposure"]["speculative"][1]["acceptance"] == 0.4
    for delta in [(1, 0), (25, 0), (25, 4), (19, 8)]:
        treatment[2] = delta
        result = iqs_e2e.check_specdist(args)
        assert not result["passed"] and result["inconclusive"]
    treatment[2] = (20, 5)
    plain = (1, 0)
    assert not iqs_e2e.check_specdist(args)["passed"]
    plain = (0, 0)
    for delta in [(-1, 0), (1, 2), (0.5, 0), (float("nan"), 0)]:
        treatment[2] = delta
        with pytest.raises(ValueError, match="counter"):
            iqs_e2e.check_specdist(args)


def test_a_counter_is_read_from_the_servers_metrics(monkeypatch) -> None:
    import io
    import urllib.request

    body = (b"# TYPE infernix_spec_decode_draft_tokens_total counter\ninfernix_spec_decode_draft_tokens_total 42\n"
            b"infernix_spec_decode_rounds_total 9\n")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(body))
    client = iqs_e2e.Client("http://x", "m")
    assert client.metric("spec_decode_draft_tokens_total") == 42.0 and client.metric("missing") is None


def test_a_failed_batch_returns_without_waiting_for_requests_in_flight(monkeypatch) -> None:
    # RX-1356: one request fails while another is blocked in its transport; the batch returns at once (so the
    # server context can stop infernix-serve) instead of waiting for the blocked one.
    import threading
    import time

    release = threading.Event()

    def chat(self, **request):
        if request["seed"] == 0:
            raise ConnectionError("refused")
        release.wait(30)
        return {"content": ""}

    monkeypatch.setattr(iqs_e2e.Client, "chat", chat)
    client = iqs_e2e.Client("http://127.0.0.1:9", "m")
    started = time.monotonic()
    try:
        with pytest.raises(ConnectionError):
            client.many([{"messages": [], "max_tokens": 1, "seed": s} for s in (1, 0, 2, 3)], workers=2)
        assert time.monotonic() - started < 10
    finally:
        release.set()


def test_nano_reasoning_is_part_of_the_short_sample_and_identity(monkeypatch):
    import io
    import urllib.request

    bodies = []

    def send(request, **kwargs):
        body = json.loads(request.data)
        bodies.append(body)
        # Same concatenated text, different boundary. The answer can be empty.
        message = {"reasoning_content": "xy", "content": None}
        if body.get("seed", 0) % 4:
            message = {"reasoning_content": "x", "content": "y"}
        return io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", send)
    client = iqs_e2e.Client("http://test", "nano")
    monkeypatch.setattr(client, "metric", lambda name: 0)
    samples, _ = iqs_e2e.sample(client, ["short"], 2, arm=0, mistral5=True)
    assert len(set(samples[0])) == 2
    assert all(b["reasoning_effort"] == "low" and "enable_thinking" not in b and b["max_tokens"] == 4
               for b in bodies)
    for group in iqs_e2e.identity_requests(True):
        assert all(row["reasoning_effort"] == "low" for row in group)
    iqs_e2e.run_tasks(client, 1, 1, True)
    assert [(b["max_tokens"], b["thinking_budget"]) for b in bodies[-2:]] == [(400, 256), (8, 1)]
    iqs_e2e.sample(client, ["other"], 1, arm=1, mistral5=False)
    assert bodies[-1]["enable_thinking"] is False and "reasoning_effort" not in bodies[-1]


def test_specdist_arms_draw_from_disjoint_seed_streams() -> None:
    # RX-1423: the homogeneity test assumes independent samples; arms paired by seed are not.
    samples, prompts = 400, 4
    seeds = [{iqs_e2e.specdist_seed(p, s, arm) for p in range(prompts) for s in range(samples)} for arm in (0, 1)]
    assert len(seeds[0]) == len(seeds[1]) == samples * prompts and not seeds[0] & seeds[1]
    assert max(map(max, seeds)) < 2**31


def test_one_way_losses_at_the_margin_do_not_pass() -> None:
    # RX-1339: seven items only the reproducible route answers of 250 (margin 0.05) and nine of 500 (0.03), none the
    # other way, passed the normal bound although such counts arise 6.5-6.7 % of the time at a true loss on the margin
    def routes(n: int, only_base: int, correct: int) -> tuple[list[bool], list[bool]]:
        base = [i < correct for i in range(n)]
        fast = [i < correct - only_base for i in range(n)]
        return base, fast

    assert not iqs_e2e.paired_loss(*routes(250, 7, 210), 0.05)["passed"]
    assert not iqs_e2e.paired_loss(*routes(500, 9, 375), 0.03)["passed"]
    # two-way flips that cancel, and a clean route, still pass
    base = [i < 210 for i in range(250)]
    fast = [(i < 205) or (210 <= i < 215) for i in range(250)]
    assert iqs_e2e.paired_loss(base, fast, 0.05)["passed"]
    assert iqs_e2e.paired_loss(*routes(500, 0, 375), 0.03)["passed"]


def test_marked_answer_wins_over_later_numbers_and_zero_discordance_needs_a_sample() -> None:
    assert iqs_e2e.gsm_answer("Work.\nAnswer: 13\nNote: this holds in 2 cases.") == "13"
    same = [True] * 5 + [False] * 5
    assert not iqs_e2e.paired_loss(same, list(same), 0.03)["passed"]            # 10 items cannot support 3 points
    big = [True] * 800 + [False] * 200
    assert iqs_e2e.paired_loss(big, list(big), 0.03)["passed"]


def test_log_directory_is_created_before_the_server_starts(tmp_path, monkeypatch) -> None:
    log = tmp_path / "fresh" / "nested" / "r.serve.log"

    class Stop(Exception):
        pass

    def popen(*a, **k):
        assert log.parent.is_dir()
        raise Stop

    monkeypatch.setattr(iqs_e2e.subprocess, "Popen", popen)
    with pytest.raises(Stop):
        with iqs_e2e.server("exe", "art", [], log):
            pass
