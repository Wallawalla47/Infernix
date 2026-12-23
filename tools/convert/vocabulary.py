"""A vocabulary's fingerprint and a tekken.json's spellings, without the converter's torch: the counting tool
(tools/freq_corpus/tekken_counts.py) runs in the tokenizer's own environment."""

from __future__ import annotations

import base64


def tekken_vocabulary_spellings(tekken: dict) -> list[bytes]:
    """Each public token id's bytes under a tekken.json (mistral-common's Tekkenizer), as the engine spells them
    (src/text/tokenizer.cpp load_tekken): special tokens take ids 0 .. specials-1 by rank, spelled by their names, a
    rank the file leaves out as ``<SPECIAL_rank>``; ordinary token r takes specials + r, spelled by its decoded
    ``token_bytes``."""
    config = tekken["config"]
    specials, vocab_size = config["default_num_special_tokens"], config["default_vocab_size"]
    spellings: list[bytes] = [f"<SPECIAL_{rank}>".encode() for rank in range(specials)]
    for item in tekken["special_tokens"]:
        spellings[item["rank"]] = item["token_str"].encode("utf-8")
    vocab = tekken["vocab"]
    for rank in range(vocab_size - specials):
        if vocab[rank]["rank"] != rank:
            raise ValueError(f"tekken.json vocab entry {rank} is out of rank order")
        spellings.append(base64.b64decode(vocab[rank]["token_bytes"], validate=True))
    return spellings


def fingerprint(spellings: list[bytes]) -> str:
    """FNV-1a 64 over each public token id's bytes, in id order, each preceded by its length (u32 little-endian), as 16
    hex digits: apps/perplexity vocabulary_fingerprint's rule over the token ids of the tokenizer's domain."""
    hash_value = 14695981039346656037
    for data in spellings:
        for byte in len(data).to_bytes(4, "little") + data:
            hash_value = ((hash_value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{hash_value:016x}"
