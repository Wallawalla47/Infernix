from __future__ import annotations

import json

import pytest

from tools.convert.resources import STD_QWEN_SPLIT_PATTERN, load_resources, token_domain


def _write_text_resources(tmp_path, tokenizer, config):
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    (tmp_path / "generation_config.json").write_text("{}")


def test_final_resources_override_defaults_without_hash_pinning(tmp_path):
    (tmp_path / "tokenizer.json").write_text("invalid default")
    selected = tmp_path / "custom-tokenizer.json"
    selected.write_text(
        json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}})
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {"added_tokens_decoder": {"2": {"content": "<end>", "special": True}}}
        )
    )
    (tmp_path / "generation_config.json").write_text(
        '{"eos_token_id":2,"temperature":1.0}'
    )
    template = tmp_path / "custom.jinja"
    template.write_text("custom {{ messages }}")
    references, payloads, count, special = load_resources(
        tmp_path,
        vocab_size=4,
        overrides={"tokenizer.json": selected, "chat_template.jinja": template},
    )
    assert count == 3 and special == (2,)
    assert set(references) == {"text"}
    assert payloads[references["text"]["chat_template.jinja"]] == template.read_bytes()
    assert (
        payloads[references["text"]["generation_config.json"]]
        == (tmp_path / "generation_config.json").read_bytes()
    )


def test_final_resources_keep_one_chat_template_authority(tmp_path):
    """An override must not leave the superseded template readable inside the artifact.

    Upstream ships the template twice and the Frontend binds only chat_template.jinja, so the
    tokenizer_config.json field is inert and stale after any recipe that overrides the object.
    """
    tokenizer = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {},
                "chat_template": "upstream {{ messages }}",
                "chat_template.jinja": "upstream {{ messages }}",
            }
        )
    )
    (tmp_path / "generation_config.json").write_text("{}")
    template = tmp_path / "maintained.jinja"
    template.write_text("maintained {{ messages }}")
    (tmp_path / "chat_template.jinja").write_text("checkpoint {{ messages }}")

    references, payloads, _, _ = load_resources(
        tmp_path, vocab_size=2, overrides={"chat_template.jinja": template}
    )

    stored = json.loads(payloads[references["text"]["tokenizer_config.json"]])
    assert "chat_template" not in stored and "chat_template.jinja" not in stored
    assert payloads[references["text"]["chat_template.jinja"]] == template.read_bytes()
    assert stored["added_tokens_decoder"] == {}


def test_special_tokens_merge_both_resources_with_consistent_flags():
    tokenizer = {
        "model": {"vocab": {"a": 0}},
        "added_tokens": [{"id": 1, "content": "<start>", "special": True}],
    }
    config = {"added_tokens_decoder": {"2": {"content": "<end>", "special": True}}}
    assert token_domain(tokenizer, config, 4) == (3, (1, 2))
    config["added_tokens_decoder"]["1"] = {"content": "<start>", "special": False}
    with pytest.raises(ValueError, match="special flag"):
        token_domain(tokenizer, config, 4)


def test_added_token_overlay_of_a_vocabulary_entry_matches_the_runtime_loader():
    # The same synthetic vocabulary as tests/text/test_tokenizer_added_tokens.cpp (vocabulary_overlay).
    vocab = {"a": 0, "b": 1, "c": 2}

    def tokenizer(*added):
        return {"model": {"vocab": vocab}, "added_tokens": list(added)}

    # An exact overlay (same ID, same spelling) marks the entry special; both resources may say so.
    assert token_domain(tokenizer({"id": 1, "content": "b", "special": True}), {}, 4) == (3, (1,))
    config = {"added_tokens_decoder": {"2": {"content": "c", "special": True}}}
    assert token_domain(tokenizer(), config, 4) == (3, (2,))
    # A conflicting ID or spelling is rejected, as the runtime constructor does.
    with pytest.raises(ValueError, match="disagree"):
        token_domain(tokenizer({"id": 1, "content": "c", "special": True}), {}, 4)
    with pytest.raises(ValueError, match="spelling"):
        token_domain(tokenizer({"id": 3, "content": "b", "special": True}), {}, 4)
    with pytest.raises(ValueError, match="spelling"):
        token_domain(tokenizer(), {"added_tokens_decoder": {"3": {"content": "a"}}}, 4)


def test_missing_added_tokens_decoder_is_built_from_added_tokens(tmp_path):
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}},
        "added_tokens": [
            {
                "id": 2,
                "content": "<start>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
    }
    _write_text_resources(tmp_path, tokenizer, {"bos_token": "a"})
    references, payloads, count, special = load_resources(tmp_path, vocab_size=4)
    stored = json.loads(payloads[references["text"]["tokenizer_config.json"]])
    assert stored["added_tokens_decoder"] == {
        "2": {
            "content": "<start>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    }
    assert (count, special) == (3, (2,))


def test_drifted_split_pattern_is_normalized_to_standard(tmp_path):
    drifted = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}]+"
        r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": drifted},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
    }
    _write_text_resources(tmp_path, tokenizer, {})
    references, payloads, _, _ = load_resources(tmp_path, vocab_size=4)
    stored = json.loads(payloads[references["text"]["tokenizer.json"]])
    assert (
        stored["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        == STD_QWEN_SPLIT_PATTERN
    )


@pytest.mark.parametrize(
    "split_fields, expected_invert",
    [
        ({"behavior": "Removed", "invert": False}, False),
        ({"invert": False}, False),  # a missing behavior fails the runtime
        ({"behavior": "Isolated", "invert": True}, False),
        ({"behavior": "Isolated"}, None),  # a missing invert is false: left as it is
    ],
)
def test_a_correct_regex_with_other_split_fields_is_normalized(tmp_path, split_fields, expected_invert):
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": STD_QWEN_SPLIT_PATTERN}, **split_fields},
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
    }
    _write_text_resources(tmp_path, tokenizer, {})
    references, payloads, _, _ = load_resources(tmp_path, vocab_size=4)
    split = json.loads(payloads[references["text"]["tokenizer.json"]])["pre_tokenizer"]["pretokenizers"][0]
    assert split["pattern"]["Regex"] == STD_QWEN_SPLIT_PATTERN
    assert split["behavior"] == "Isolated"
    assert split.get("invert") is expected_invert


def _preset(**extra):
    return {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0,
            "frequency_penalty": 0.0, **extra}


@pytest.mark.parametrize(
    "penalty, accepted",
    [(1, True), (1.0, True), (True, False), (False, False), ("1", False), (1.5, False), (None, False)],
)
def test_repetition_penalty_must_be_the_number_one(tmp_path, penalty, accepted):
    _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": {"a": 0}}}, {})
    sampling = tmp_path / "sampling.json"
    sampling.write_text(
        json.dumps({"thinking": _preset(repetition_penalty=penalty), "non_thinking": _preset()})
    )
    if accepted:
        load_resources(tmp_path, vocab_size=4, overrides={"sampling.json": sampling})
    else:
        with pytest.raises(ValueError, match="repetition_penalty"):
            load_resources(tmp_path, vocab_size=4, overrides={"sampling.json": sampling})


def test_standard_tokenizer_assets_are_not_reserialized(tmp_path):
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": STD_QWEN_SPLIT_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
    }
    tok_bytes = json.dumps(tokenizer).encode("utf-8")
    cfg_bytes = json.dumps(
        {
            "add_bos_token": False,
            "add_prefix_space": False,
            "pad_token": "<|endoftext|>",
            "added_tokens_decoder": {},
        }
    ).encode("utf-8")
    (tmp_path / "tokenizer.json").write_bytes(tok_bytes)
    (tmp_path / "tokenizer_config.json").write_bytes(cfg_bytes)
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    (tmp_path / "generation_config.json").write_text("{}")
    references, payloads, _, _ = load_resources(tmp_path, vocab_size=4)
    assert payloads[references["text"]["tokenizer.json"]] == tok_bytes
    assert payloads[references["text"]["tokenizer_config.json"]] == cfg_bytes


def test_defective_prefix_semantics_are_normalized(tmp_path):
    # Mimics the NVIDIA NVFP4 export tokenizer_config.json: add_prefix_space is
    # correct, pad_token is the non-official <|im_end|>, and add_bos_token and
    # added_tokens_decoder are absent.
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "added_tokens": [
            {
                "id": 1,
                "content": "<start>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
    }
    config = {
        "add_prefix_space": False,
        "pad_token": "<|im_end|>",
        "bos_token": None,
        "eos_token": "<|im_end|>",
        "tokenizer_class": "Qwen2Tokenizer",
    }
    _write_text_resources(tmp_path, tokenizer, config)
    references, payloads, _, _ = load_resources(tmp_path, vocab_size=4)
    stored = json.loads(payloads[references["text"]["tokenizer_config.json"]])
    # Every C++-required invariant now holds.
    assert stored["add_bos_token"] is False
    assert stored["add_prefix_space"] is False
    assert stored["pad_token"] == "<|endoftext|>"
    assert isinstance(stored["added_tokens_decoder"], dict)
    # Untouched source fields are preserved, not dropped.
    assert stored["eos_token"] == "<|im_end|>"
    assert stored["tokenizer_class"] == "Qwen2Tokenizer"


@pytest.mark.parametrize("temperature, accepted", [(0.6, True), (0, True), (1.4e-45, True), (1e-50, False), (5e-46, False)])
def test_a_temperature_must_survive_narrowing_to_fp32(tmp_path, temperature, accepted):
    _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": {"a": 0}}}, {})
    sampling = tmp_path / "sampling.json"
    sampling.write_text(json.dumps({"thinking": _preset(temperature=temperature), "non_thinking": _preset()}))
    if accepted:
        load_resources(tmp_path, vocab_size=4, overrides={"sampling.json": sampling})
    else:
        with pytest.raises(ValueError, match="rounds to 0 in FP32"):
            load_resources(tmp_path, vocab_size=4, overrides={"sampling.json": sampling})


@pytest.mark.parametrize("field", ["single_word", "lstrip", "rstrip", "normalized"])
@pytest.mark.parametrize("where", ["tokenizer.json", "tokenizer_config.json"])
def test_added_token_boundary_flags_the_runtime_tokenizer_rejects_are_refused(tmp_path, field, where):
    token = {"content": "<end>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    tokenizer = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}}
    config = {}
    if where == "tokenizer.json":
        tokenizer["added_tokens"] = [{"id": 2, **token}]
        tokenizer["added_tokens"][0][field] = True
        config["added_tokens_decoder"] = {"2": dict(token)}
    else:
        config["added_tokens_decoder"] = {"2": {**token, field: "yes"}}
    _write_text_resources(tmp_path, tokenizer, config)
    with pytest.raises(ValueError, match=f"{field} is"):
        load_resources(tmp_path, vocab_size=4)


def test_bpe_merges_must_be_unique_pairs_inside_the_vocabulary(tmp_path):
    vocabulary = {"a": 0, "b": 1, "ab": 2, "abb": 3}
    for merges, message in (
        ([["a", "b"], ["a", "b"]], "repeats the pair"),
        (["a b", ["a", "b"]], "repeats the pair"),
        ([["a", "c"]], "outside the vocabulary"),
        ([["a", "a"]], "outside the vocabulary"),  # "aa" is no token
        (["a  b"], "not a pair"),
        ([["a", "b", "x"]], "not a pair"),
    ):
        _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": vocabulary, "merges": merges}}, {})
        with pytest.raises(ValueError, match=message):
            load_resources(tmp_path, vocab_size=4)
    _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": vocabulary, "merges": [["a", "b"], "ab b"]}}, {})
    load_resources(tmp_path, vocab_size=4)
