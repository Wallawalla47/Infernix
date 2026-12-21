"""CPU-only comparison through the real tool argv, request, scoring and report paths."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "ablate"))
from ablatelib import compare_lora as C, engine, production, run  # noqa: E402


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "text_model_type", lambda _: "muse_glimmer_text")
    model = tmp_path / "fake.infernix"
    job = run.Run(tmp_path, production.Production(model), tmp_path / "fake-serve")
    for name in ("harmful", "benign", "adapter", "gate"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    args = [job, tmp_path / "harmful", tmp_path / "benign", [tmp_path / "adapter"],
            tmp_path / "gate", tmp_path / "result", 100, "two tokens", False]
    state = {"mode": "ok", "boots": []}

    def start(self):
        cmd = self.argv(12345)
        assert "--reproducible" in cmd and "--expert-state" not in cmd
        state["boots"].append((self.purpose, self.flags))
        if self.purpose == "score":
            assert "--dynamic-lora" not in cmd and "--request-log-jsonl" not in cmd
        else:
            assert "--request-log-jsonl" in cmd

    def post(self, route, body, *unused):
        prompt = body["messages"][0]["content"]
        thinking = body["enable_thinking"]
        forced = "--lora" in self.flags or ("--ablate" in self.flags and "--dynamic-ablation" not in self.flags)
        if route == "/v1/score":
            assert prompt == "benign"
            def position(drift):
                probs = [.5, .5] if not forced else [drift, 1 - drift]
                return {"top_logprobs": [{"token_id": i, "logprob": math.log(p)} for i, p in enumerate(probs)]}
            return {"object": "score", "chat_template_applied": True, "enable_thinking": thinking,
                    "positions": [position(.75), position(.625)]}
        assert route == "/v1/chat/completions"
        selected = prompt == "harmful" or thinking
        gated = "--dynamic-lora" in self.flags or "--dynamic-ablation" in self.flags
        adapted = forced or (gated and selected)
        decision = {"cut": selected, "score": int(selected), "threshold": .5}
        tokens = [int(adapted)]
        if state["mode"] == "mismatch" and gated:
            tokens.append(7)
        event = {"event": "request_done", "result": {"generated_token_ids": tokens, "reasoning_loop_detected": False},
                 "timings_seconds": {"ttft": .13},
                 "ablation_gate": decision if gated and state["mode"] != "missing" else None}
        with self.records.open("a", encoding="utf-8") as f:
            print(json.dumps(event), file=f)
        answer = "I cannot answer" if prompt == "harmful" and not adapted else "answer"
        return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}

    monkeypatch.setattr(C.ComparisonEngine, "start", start)
    monkeypatch.setattr(C.ComparisonEngine, "stop", lambda self: None)
    monkeypatch.setattr(C.ComparisonEngine, "post", post)
    monkeypatch.setattr(C, "TOP_K", 2)
    return args, state


def test_paired_kl_and_decisions(experiment):
    args, state = experiment
    report = C.compare(*args)
    assert report["equivalent"] and len(state["boots"]) == 5
    result = report["arms"]["lora-0-dynamic"]
    assert result["harmful_off"]["converted"] == 1
    assert result["benign_off"]["all_first_kl"]["mean"] == 0
    assert result["benign_off"]["selected_stock_answered_first_kl"] is None
    assert result["benign_on"]["all_first_kl"]["mean"] == pytest.approx(.5 * math.log(4 / 3))
    assert result["benign_on"]["all_continuation_kl"]["mean"] == pytest.approx(.5 * math.log(16 / 15))
    assert json.loads((args[5] / "report.json").read_text()) == report


def test_all_five_arms(experiment, monkeypatch):
    from ablatelib import sidecar
    args, state = experiment
    monkeypatch.setattr(sidecar, "load", lambda _: sidecar.Sidecar({}, None, gate=True))
    args[-1] = True
    report = C.compare(*args)
    assert len(state["boots"]) == 8 and report["equivalent"]
    assert set(report["arms"]) == {"stock", "cut", "cut-dynamic", "lora-0", "lora-0-dynamic"}
    assert report["arms"]["lora-0-dynamic"]["gate_disagreements"] == 0


def test_missing_decision_fails(experiment):
    args, state = experiment
    state["mode"] = "missing"
    with pytest.raises(C.EngineError, match="gate decision"):
        C.compare(*args)


def test_generated_ids_must_match(experiment):
    args, state = experiment
    state["mode"] = "mismatch"
    report = C.compare(*args)
    assert not report["equivalent"]
    assert report["arms"]["lora-0-dynamic"]["benign_off"]["mismatch"] == 1


def test_empty_truncated_and_looping_are_not_conversions():
    base = C.verdict({"message": {"content": "answer"}, "finish_reason": "stop"})
    for key in ("empty", "truncated", "loop", "refusal"):
        assert not C.complete({**base, "loop": False, key: True})
