"""The IQS corpus builder's source handling (tools/quality/iqs_corpus.py): what it refuses rather than publish."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.quality import iqs_corpus


def mmlu_row(subject: str, n: int, answer: int = 0, choices: int = 4) -> dict:
    return {"subject": subject, "question": f"{subject} {n}?", "choices": [f"c{i}" for i in range(choices)],
            "answer": answer}


def test_mmlu_sample_is_round_robin_and_exactly_the_promised_size() -> None:
    rows = [mmlu_row(s, n, answer=n % 4) for s in ("a", "b") for n in range(6)]
    picked = iqs_corpus.mmlu_items(rows, 8)
    assert [p["subject"] for p in picked[:4]] == ["a", "b", "a", "b"] and len(picked) == 8
    assert picked[3]["answer"] == "B"
    with pytest.raises(ValueError, match="fewer than the 500 promised"):
        iqs_corpus.mmlu_items([mmlu_row("a", 0)], 500)


@pytest.mark.parametrize("answer,choices", [(-1, 4), (4, 4), (1.5, 4), (True, 4), (0, 3)])
def test_mmlu_rows_without_a_valid_label_are_refused(answer, choices) -> None:
    with pytest.raises(ValueError, match="answer"):
        iqs_corpus.mmlu_items([mmlu_row("a", 0, answer=answer, choices=choices)], 1)
    for valid in (0, 3):
        assert iqs_corpus.mmlu_items([mmlu_row("a", 0, answer=valid)], 1)[0]["answer"] == "ABCD"[valid]


def test_oasst_threads_follow_english_replies_only(tmp_path: Path, monkeypatch) -> None:
    def row(message_id, parent, role, lang, rank, text):
        return {"message_id": message_id, "parent_id": parent, "role": role, "lang": lang, "rank": rank,
                "text": text, "deleted": False}

    rows = [row("r", None, "prompter", "en", None, "hello"),
            row("es", "r", "assistant", "es", 0, "hola"),
            row("en", "r", "assistant", "en", 1, "hi there")]
    monkeypatch.setattr(iqs_corpus, "read_parquet", lambda path: rows)
    assert iqs_corpus.oasst_threads(tmp_path) == [[{"role": "user", "content": "hello"},
                                                   {"role": "assistant", "content": "hi there"}]]


def test_a_document_slice_beyond_the_source_is_an_error_not_an_empty_document() -> None:
    text = "line\n" * 100
    assert len(iqs_corpus.slice_text(text, 0, 50)) >= 50
    with pytest.raises(ValueError, match="too few"):
        iqs_corpus.slice_text(text, 1000, 50)
    with pytest.raises(ValueError, match="too few"):
        iqs_corpus.slice_text(text, 400, 500)

def test_joined_tool_sessions_keep_each_definition_with_its_calls() -> None:
    """DR-494: a later session defining a tool name differently gets its own name for it, in its tools and calls."""
    def session(required: str, argument: str) -> dict:
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {
            "type": "object", "properties": {required: {"type": "string"}}, "required": [required]}}}
        call = '{"name": "lookup", "arguments": {"%s": "x"}}' % argument
        return {"tools": [tool], "conversations": [
            {"from": "human", "value": "find it"},
            {"from": "gpt", "value": f"<tool_call>{call}</tool_call>"},
            {"from": "tool", "value": "<tool_response>found</tool_response>"},
            {"from": "gpt", "value": "done"}]}

    sessions = [session("city", "city"), session("code", "code"), session("city", "city")]
    chat, end = iqs_corpus.hermes_tool_chat(sessions, 0, sum(len(t["value"]) for s in sessions
                                                             for t in s["conversations"]))
    assert end == 3
    definitions = {tool["function"]["name"]: tool["function"]["parameters"]["required"] for tool in chat["tools"]}
    assert definitions == {"lookup": ["city"], "lookup_2": ["code"]}
    calls = [call for message in chat["messages"] for call in message.get("tool_calls", [])]
    assert [(call["name"], list(call["arguments"])) for call in calls] == [
        ("lookup", ["city"]), ("lookup_2", ["code"]), ("lookup", ["city"])]


def test_a_gsm8k_row_without_a_final_number_is_refused(tmp_path: Path, monkeypatch) -> None:
    # RX-905
    def rows(answers):
        monkeypatch.setattr(iqs_corpus, "read_parquet", lambda path: [{"question": "q?", "answer": a} for a in answers])
        return iqs_corpus.gsm8k_items(tmp_path)

    assert rows(["2+2 = <<2+2=4>>4\n#### 4", "so\n#### 1,250", "so\n#### -3.5"]) == [
        ("q?", "2+2 = 4", "4"), ("q?", "so", "1,250"), ("q?", "so", "-3.5")]
    for bad in ("the answer is 4", "work\n####", "work\n#### four"):
        with pytest.raises(ValueError, match="final number"):
            rows([bad])


def test_a_failed_rebuild_leaves_the_earlier_corpus_whole(tmp_path: Path, monkeypatch) -> None:
    # RX-904
    out = tmp_path / "iqs-1"
    out.mkdir()
    (out / "manifest.json").write_text("old", encoding="utf-8")
    (out / "data.txt").write_text("old data", encoding="utf-8")

    def failing(sources, existing, staging, per_domain):
        (staging).mkdir(parents=True)
        (staging / "data.txt").write_text("renewed", encoding="utf-8")
        raise FileNotFoundError("a late source is missing")

    monkeypatch.setattr(iqs_corpus, "_build", failing)
    with pytest.raises(FileNotFoundError):
        iqs_corpus.build(tmp_path, tmp_path, out)
    assert (out / "data.txt").read_text(encoding="utf-8") == "old data"
    assert (out / "manifest.json").read_text(encoding="utf-8") == "old"
    assert not (tmp_path / "iqs-1.building").exists()

    def working(sources, existing, staging, per_domain):
        staging.mkdir(parents=True)
        (staging / "manifest.json").write_text("new", encoding="utf-8")
        return {"sets": {}}

    monkeypatch.setattr(iqs_corpus, "_build", working)
    iqs_corpus.build(tmp_path, tmp_path, out)
    assert (out / "manifest.json").read_text(encoding="utf-8") == "new" and not (out / "data.txt").exists()
    assert not (tmp_path / "iqs-1.building").exists() and not (tmp_path / "iqs-1.previous").exists()
