"""A bit-exact GGUF import takes its tokenizer from ``--model`` but its embedding and head rows from the
GGUF, so row ``i`` must be the token ID ``i`` of that tokenizer. A same-size vocabulary in another ID order
passes every shape check, so the GGUF's own token list (llama.cpp: ``tokenizer.ggml.tokens``, indexed by
ID) is compared with the tokenizer's table before any row is bound."""

from __future__ import annotations

import json
import re
from typing import Mapping

from .resources import token_table

# llama.cpp token_type values.
_UNUSED, _BYTE = 5, 6
_PADDING = re.compile(r"\[PAD(\d+)\]")
_BYTE_TOKEN = re.compile(r"<0x([0-9A-Fa-f]{2})>")
_SPECIAL_IDS = (("bos", "bos_token"), ("eos", "eos_token"), ("padding", "pad_token"), ("unknown", "unk_token"))
_SHOWN = 5


def _byte_level_alphabet() -> dict[int, str]:
    """GPT-2's byte to printable-character map, the spelling ``tokenizer.json`` stores byte-level tokens in."""

    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = iter(range(256, 256 + 256 - len(printable)))
    return {b: chr(b if b in printable else next(extra)) for b in range(256)}


def _check_merges(metadata: Mapping[str, object], tokenizer: Mapping[str, object], where: object) -> None:
    """The GGUF's BPE merges in the tokenizer's rank order (RX-1347): two tokenizers with the same IDs and spellings
    but merges in another order segment the same text differently ("abc" as [ab, c] or [a, bc]). A GGUF without
    merges cannot be shown to segment as the tokenizer does (llama.cpp's BPE needs them too), unless the tokenizer
    has none either (a GGUF writer omits an empty array)."""
    model = tokenizer.get("model") if isinstance(tokenizer, Mapping) else None
    merges = model.get("merges", []) if isinstance(model, Mapping) else []
    if not isinstance(merges, list):
        raise ValueError(f"{where}: the --model tokenizer.json's BPE merges are not a list")
    # As llama.cpp's gguf-py writes them: a "a b" string as is; a [a, b] pair (transformers 4.45's form, whose parts
    # may hold spaces) joined by a space, each space inside a part written as U+0120 (chr(ord(" ") + 256)).
    expected = [m if isinstance(m, str) else " ".join(part.replace(" ", chr(ord(" ") + 256)) for part in m)
                for m in merges]
    stored = metadata.get("tokenizer.ggml.merges")
    if stored is None and not expected:
        return
    if not isinstance(stored, list) or not all(isinstance(m, str) for m in stored):
        raise ValueError(f"{where}: the GGUF has no BPE merge list (tokenizer.ggml.merges), so its segmentation "
                         "cannot be shown to be the --model tokenizer's")
    if stored != expected:
        first = next((i for i, (a, b) in enumerate(zip(stored, expected)) if a != b), min(len(stored), len(expected)))
        raise ValueError(f"{where}: the GGUF's BPE merges differ from the --model tokenizer's ({len(stored)} against "
                         f"{len(expected)}; first difference at rank {first}): the same text would be split into "
                         "other tokens")


def check_vocabulary(metadata: Mapping[str, object], resources: Mapping[str, bytes], vocab_size: int, where: object) -> None:
    """Refuse a GGUF whose token-by-ID list differs from the selected tokenizer's table.

    Every ID of the tokenizer (vocabulary and added tokens) must carry the same spelling in the GGUF. The GGUF
    may continue past the tokenizer with llama.cpp's embedding padding (``[PAD<id>]`` or token type UNUSED);
    a byte token written ``<0xNN>`` is read as that byte's byte-level character. The GGUF's bos, eos, padding
    and unknown token IDs must name the tokenizer's tokens of those roles (``tokenizer_config.json``). A GGUF
    without a ``gpt2`` token list is refused: its IDs cannot be compared, so its rows cannot be shown to match.
    """

    kind, tokens = metadata.get("tokenizer.ggml.model"), metadata.get("tokenizer.ggml.tokens")
    if kind != "gpt2" or not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise ValueError(
            f"{where}: the GGUF has no byte-level token list to compare with the --model tokenizer "
            f"(tokenizer.ggml.model = {kind!r}, tokenizer.ggml.tokens {'absent' if tokens is None else 'present'}); "
            "its embedding rows cannot be shown to follow the tokenizer's IDs. Use a GGUF written by llama.cpp's "
            "convert_hf_to_gguf.py from this checkpoint, or the Hugging Face checkpoint itself")
    types = metadata.get("tokenizer.ggml.token_type")
    if types is not None and (not isinstance(types, list) or len(types) != len(tokens)):
        raise ValueError(f"{where}: tokenizer.ggml.token_type does not give one type per token")
    table, _ = token_table(
        json.loads(resources["resource/text/tokenizer.json"]),
        json.loads(resources["resource/text/tokenizer_config.json"]),
        vocab_size,
    )
    if len(tokens) < len(table) or len(tokens) > vocab_size:
        raise ValueError(f"{where}: the GGUF lists {len(tokens)} tokens, the --model tokenizer has {len(table)} "
                         f"(embedding rows {vocab_size})")
    alphabet = _byte_level_alphabet()
    wrong: list[str] = []
    for index, token in enumerate(tokens):
        stored = types[index] if types is not None else None
        if stored == _BYTE and (match := _BYTE_TOKEN.fullmatch(token)):
            token = alphabet[int(match.group(1), 16)]
        expected = table.get(index)
        if expected is None:
            padding = _PADDING.fullmatch(token)
            if stored == _UNUSED or (padding and int(padding.group(1)) == index):
                continue
            wrong.append(f"ID {index}: GGUF {token!r}, tokenizer has no token")
        elif token != expected:
            wrong.append(f"ID {index}: GGUF {token!r}, tokenizer {expected!r}")
    if wrong:
        raise ValueError(
            f"{where}: the GGUF's token IDs differ from the --model tokenizer at {len(wrong)} IDs (first: "
            + "; ".join(wrong[:_SHOWN]) + "). Its embedding and head rows would pair with other tokens: "
            "use the tokenizer files of the checkpoint this GGUF was made from")
    _check_merges(metadata, json.loads(resources["resource/text/tokenizer.json"]), where)
    config = json.loads(resources["resource/text/tokenizer_config.json"])
    by_spelling = {spelling: index for index, spelling in table.items()}
    for role, field in _SPECIAL_IDS:
        stored = metadata.get(f"tokenizer.ggml.{role}_token_id")
        if stored is None:
            continue
        declared = config.get(field)
        declared = declared.get("content") if isinstance(declared, dict) else declared
        if isinstance(stored, bool) or not isinstance(stored, int) or stored not in table:
            raise ValueError(f"{where}: tokenizer.ggml.{role}_token_id = {stored!r} is no token of the tokenizer")
        if declared in by_spelling and by_spelling[declared] != stored:
            raise ValueError(f"{where}: tokenizer.ggml.{role}_token_id = {stored} ({table[stored]!r}), but "
                             f"tokenizer_config.json's {field} is {declared!r} (ID {by_spelling[declared]})")
