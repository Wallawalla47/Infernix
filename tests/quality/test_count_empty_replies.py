"""tools/quality/count_empty_replies.py on small request logs and tokenizers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.quality import count_empty_replies as audit


def tokenizer(path: Path, close: int, newline: int | None = 7) -> Path:
    added = [{"id": close, "content": "</think>"}, {"id": 99, "content": "<|im_end|>"}]
    if newline is not None:
        added.append({"id": newline, "content": "\n"})
    path.write_text(json.dumps({"added_tokens": added, "model": {"vocab": {"a": 1, "b": 2}}}), encoding="utf-8")
    return path


def record(model: str, tokens: list[int], temperature=None, thinking=True) -> dict:
    return {"event": "request_done",
            "request": {"model": model, "enable_thinking": thinking, "label": "x",
                        **({"sampling": {"temperature": temperature}} if temperature is not None else {})},
            "result": {"finish_reason": "stop_token", "generated_token_ids": tokens}}


def log(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_an_added_newline_token_is_whitespace_and_unknown_ids_are_not_content(tmp_path: Path) -> None:
    vocabulary = audit.Vocabulary(tokenizer(tmp_path / "t.json", close=20))
    newline_reply = record("m", [5, 20, 7, 7])                 # reasoning, close, two newline added tokens
    assert audit.classify(newline_reply, vocabulary) == "empty_content"
    assert audit.classify(record("m", [5, 20, 1, 7]), vocabulary) == "content"
    assert audit.classify(record("m", [5, 20, 555]), vocabulary) == "undecodable"


def test_the_report_formats_a_log_without_temperature(tmp_path: Path, capsys) -> None:
    path = log(tmp_path / "l.jsonl", [record("m", [5, 20, 1]), record("m", [5, 20, 1], temperature=0.7)])
    assert audit.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert any(line.split()[1:2] == ["-"] for line in out.splitlines()[1:3]) and "0.7" in out
    audit.main([str(path), "--json"])
    assert "null" in capsys.readouterr().out


def test_each_model_decodes_with_its_own_tokenizer(tmp_path: Path, capsys) -> None:
    # model A closes reasoning at 10, model B at 20: ids [20, 30] are content for A's vocabulary (20 is text) but
    # an empty-content stop after B's close
    path = log(tmp_path / "l.jsonl", [record("A", [20, 30]), record("B", [20, 30])])
    one = tokenizer(tmp_path / "a.json", close=10)
    two = tokenizer(tmp_path / "b.json", close=20)
    with pytest.raises(SystemExit, match="MODEL=PATH"):
        audit.main([str(path), "--tokenizer-json", str(one)])
    assert audit.main([str(path), "--tokenizer-json", f"A={one}", "--tokenizer-json", f"B={two}", "--json"]) == 0
    groups = {g["model"]: g["counts"] for g in json.loads(capsys.readouterr().out)["groups"]}
    assert groups["A"] == {"unclosed_reasoning": 1} and groups["B"] == {"undecodable": 1}
    # a bare tokenizer is fine for a log of one model
    single = log(tmp_path / "s.jsonl", [record("B", [5, 20])])
    assert audit.main([str(single), "--tokenizer-json", str(two)]) == 0


def test_published_content_decides_and_an_older_stop_string_reply_is_uncertain(tmp_path: Path) -> None:
    # RX-703: the committed ids hold the excluded stop string (here "a") that the reply never showed.
    vocabulary = audit.Vocabulary(tokenizer(tmp_path / "t.json", close=5))
    hidden = record("m", [5, 1])
    hidden["result"]["finish_reason"] = "stop_string"
    assert audit.classify(hidden, vocabulary) == "uncertain"  # a log from before published_content
    hidden["result"]["published_content"] = False
    assert audit.classify(hidden, vocabulary) == "empty_content"
    hidden["result"]["published_content"] = True
    assert audit.classify(hidden, vocabulary) == "content"
    shown = record("m", [5, 1, 2])
    shown["result"]["published_content"] = False  # what was shown decides over the ids
    assert audit.classify(shown, vocabulary) == "empty_content"
