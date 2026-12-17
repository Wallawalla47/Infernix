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
