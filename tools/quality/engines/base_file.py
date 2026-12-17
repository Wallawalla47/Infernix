"""The header of llama.cpp's `_logits_` base file (apps/certify/llama_kld.h): what an engine adapter needs to feed
its engine the base's tokens and to emit its logits rows in the base's order for infernix-certify llama-rows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class BaseHeader:
    context: int
    vocab: int
    chunks: int
    tokens: np.ndarray  # chunks x context, int32

    @property
    def first_row(self) -> int:
        return self.context // 2

    @property
    def rows_per_chunk(self) -> int:
        return self.context - 1 - self.context // 2

    def chunk(self, index: int) -> np.ndarray:
        return self.tokens[index]

    def selected_chunks(self, requested: int) -> int:
        """The chunks a run scores: `requested` of the base's (0: all), checked before any engine starts (RX-825: a
        negative count would score nothing and an oversized one would fail after partial output)."""
        if requested < 0 or requested > self.chunks:
            raise SystemExit(f"--chunks {requested}: the base holds {self.chunks} chunks (0 scores all of them)")
        return requested or self.chunks


def read_header(path: Path) -> BaseHeader:
    with Path(path).open("rb") as f:
        if f.read(8) != b"_logits_":
            raise ValueError(f"{path} is not a llama.cpp _logits_ file")
        context, vocab, chunks = (int(v) for v in np.frombuffer(f.read(12), dtype="<i4"))
        # a scored position needs a window of at least three tokens and a vocabulary to hold its logits
        if context < 3 or vocab < 1 or chunks < 1:
            raise ValueError(f"{path}: header context {context}, vocabulary {vocab}, chunks {chunks} cannot be scored")
        data = f.read(4 * context * chunks)
        if len(data) != 4 * context * chunks:
            raise ValueError(f"{path}: {len(data)} token bytes, the header needs {4 * context * chunks}")
        tokens = np.frombuffer(data, dtype="<i4").reshape(chunks, context)
    return BaseHeader(context, vocab, chunks, tokens)
