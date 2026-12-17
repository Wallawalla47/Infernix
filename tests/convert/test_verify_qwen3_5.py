"""The word-equality verifier compares what the recipe stores as the checkpoint has it, and only that."""

from __future__ import annotations

import torch

from tools.convert.verify_qwen3_5 import requantized_by_recipe, stored_words_match


def test_a_direct_tensor_is_the_same_words_or_an_exact_widening():
    bf16 = torch.tensor([1.75, 2.5, -0.0], dtype=torch.bfloat16)
    f32 = torch.tensor([1.75, 2.5, 1e-3], dtype=torch.float32)
    assert stored_words_match(bf16, bf16.clone(), "bf16")
    assert stored_words_match(f32, f32.clone(), "fp32")
    assert stored_words_match(bf16, bf16.to(torch.float32), "fp32")  # BF16 widened exactly
    assert not stored_words_match(bf16, bf16.flip(0), "bf16")
    assert not stored_words_match(f32, f32.to(torch.bfloat16), "bf16")  # FP32 narrowed: a different tensor
    assert not stored_words_match(bf16, (bf16.to(torch.float32) + 1e-3), "fp32")


def test_fractional_reference_weights_are_not_certified_as_integers():
    reference = torch.tensor([1.75, 2.5], dtype=torch.bfloat16)
    stored = torch.tensor([1, 2], dtype=torch.int32)
    assert not stored_words_match(reference, stored, "int32")
    assert stored_words_match(stored, stored.clone(), "int32")


def test_only_a_drafter_may_be_requantized():
    assert not requantized_by_recipe("text/layers/0/attention/query")
    assert not requantized_by_recipe("vision/merger/fc1")
    assert requantized_by_recipe("mtp/layers/0/mlp/gate")
    assert requantized_by_recipe("dflash2/layers/0/attention/query")


def test_a_report_may_not_name_an_input_and_is_written_by_staged_replacement(tmp_path, monkeypatch):
    import pytest

    from tools.convert import verify_qwen3_5

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    artifact = tmp_path / "a.infernix"
    artifact.write_bytes(b"x")
    for report in (artifact, model / "config.json"):
        with pytest.raises(SystemExit, match="would overwrite an input"):
            verify_qwen3_5.main(["--model", str(model), "--artifact", str(artifact), "--report", str(report)])
    assert artifact.read_bytes() == b"x"


def test_a_packed_fp8_slice_that_crosses_a_physical_row_is_not_these_rows():
    from types import SimpleNamespace

    from tools.convert import verify_qwen3_5

    k = 4
    obj = SimpleNamespace(id="o", shape=(2, k))
    artifact = SimpleNamespace(object=lambda _id: obj, read_object=lambda _id: b"")
    parameter = SimpleNamespace(shape=(1, k), source_factory=lambda store, fmt: SimpleNamespace(
        read_encoded=lambda b, e: SimpleNamespace(codes=torch.zeros(k), scales=torch.zeros(1))))
    original = verify_qwen3_5.decode_fp8_row_scaled_words
    verify_qwen3_5.decode_fp8_row_scaled_words = lambda raw, shape, fmt: (torch.zeros(2, k, dtype=torch.uint8), torch.zeros(2))
    try:
        # [2, 6) floors to row 0 .. row 1: it starts inside a row.
        assert not verify_qwen3_5.verify_fp8_rows(artifact, None, {"parts": [{"object": "o", "range": [2, 6]}]}, parameter)
    finally:
        verify_qwen3_5.decode_fp8_row_scaled_words = original
