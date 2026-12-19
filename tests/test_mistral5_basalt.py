"""CPU fixtures for the two Basalt token protocols and common prompt sizes."""

import io
import time

import pytest

from tools.bench.mistral5_basalt import inputs, reply


def test_slot_admission_does_not_finish_generation():
    lines = io.StringIO("PP 97 97 2 48500\nT 123\nDONE 1 97 2 0 length 0 0 0\nBADM 0 1\n"
                        "BT 0 456 789\nBDONE 0 3 length 4 1 2 1\n")
    sample = reply(lines, True, time.perf_counter(), 97)
    assert (sample["accepted"], sample["offered"]) == (1, 2)
    assert sample["prompt_tps"] == 48500
    assert sample["decode_tps"] == 500  # first token belongs to prefill
    assert sample["generated"] == 3
    assert sample["token_ids"] == [123, 456, 789]
    with pytest.raises(RuntimeError, match="expected 3 output tokens"):
        reply(io.StringIO("T 123\nBT 0 456\nBDONE 0 3 length 4 1 2 1\n"), True, time.perf_counter(), 97)


def test_single_token_and_incomplete_responses():
    lines = io.StringIO("T 7\nDONE 1 64 2 0 length 0 0 0\nBADM 0 0\n")
    sample = reply(lines, True, time.perf_counter(), 64)
    assert sample["decode_tps"] is None and sample["prompt_tps"] == 32000
    with pytest.raises(RuntimeError, match="stopped"):
        reply(io.StringIO("T 7\nDONE 1 64 2 0 length 0 0 0\n"), True, time.perf_counter(), 64)


def test_solo_early_stop_and_cache_refusal():
    lines = "T 1\nT 2\nDONE 2 70 0.5 2.5 eos 0 1 "
    sample = reply(io.StringIO(lines + "0\n"), False, time.perf_counter(), 70)
    assert sample["decode_tps"] == 400 and sample["finish"] == "eos"
    with pytest.raises(ValueError, match="prefix reuse"):
        reply(io.StringIO(lines + "64\n"), False, time.perf_counter(), 70)
    with pytest.raises(ValueError, match="sent 71"):
        reply(io.StringIO(lines + "0\n"), False, time.perf_counter(), 71)


def test_prefill_lengths_include_wrappers(tmp_path):
    for name in ("conv", "struct", "prose"):
        (tmp_path / f"{name}.ids").write_text("4,5\n6")
    (tmp_path / "prefill.ids").write_text("1,2\n3,4,5\n6")
    cases = list(inputs(tmp_path))
    assert [len(ids) for _, ids, _ in cases] == [3, 3, 3, 4096, 16384]
    assert cases[0][1] == [4, 5, 6]
    assert cases[-1][1][:2] == [1, 2] and cases[-1][1][-1] == 6
    assert cases == list(inputs(tmp_path))
