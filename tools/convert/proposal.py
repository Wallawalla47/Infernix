"""The existing frequency shortlist algorithm, using the final tokenizer resources."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import Parameter
from .recipe import Recipe
from .sources.logical import LogicalSource, array_source, gather_source

DEFAULT_RANKING = (
    Path(__file__).resolve().parents[1]
    / "freq_corpus/fixtures/ranking/ranking.train.counts.i64"
)


def select_shortlist(total: np.ndarray, n: int, force_include=()) -> np.ndarray:
    counts = np.asarray(total, dtype=np.int64)
    if counts.ndim != 1 or not 0 < n <= counts.size:
        raise ValueError("shortlist size is outside the frequency domain")
    if counts.size and int(counts.min()) < 0:
        raise ValueError("token counts must not be negative")  # also keeps -counts exact (INT64_MIN would wrap)
    order = np.argsort(-counts, kind="stable")
    forced = np.array(
        sorted({int(i) for i in force_include if 0 <= int(i) < counts.size}),
        dtype=np.int64,
    )
    if forced.size > n:
        raise ValueError(f"a shortlist of {n} rows cannot hold the {forced.size} required token ids")
    if forced.size == n:
        return np.ascontiguousarray(
            forced[np.argsort(-counts[forced], kind="stable")][:n]
        )
    forced_set = set(forced.tolist())
    wanted = n - forced.size
    picked = []
    for token_id in order.tolist():
        if token_id not in forced_set:
            picked.append(token_id)
            if len(picked) == wanted:
                break
    selected = np.concatenate((np.asarray(picked, dtype=np.int64), forced))
    return np.ascontiguousarray(selected[np.argsort(-counts[selected], kind="stable")])


def add_proposal(
    recipe: Recipe,
    *,
    ranking: str | Path = DEFAULT_RANKING,
    rows: int = 131072,
    source=None,
    format="q4_g64_fp16",
) -> None:
    model = recipe.model
    if "proposal/head" in model.parameters:
        raise ValueError("proposal head already configured")
    # A ranking row covers the vocabulary the LM head scores: its rows (every family's vocab_size, whatever its
    # config record calls it).
    vocab = model.parameters["text/output_head"].shape[0]
    ranking = Path(ranking)
    if ranking.stat().st_size == 0 or ranking.stat().st_size % (vocab * 8):
        raise ValueError("ranking must contain complete int64 vocabulary rows")
    total = np.fromfile(ranking, dtype="<i8", count=vocab)
    selected = select_shortlist(
        total[: model.token_count], rows, model.special_token_ids
    )
    ids = torch.from_numpy(selected).to(torch.int32)
    if source is None:
        selections = recipe.selections["text/output_head"]
        if len(selections) != 1:
            raise ValueError(
                "provide a proposal source when the main head uses split sources"
            )
        source = selections[0].source
    head = gather_source(source, ids)
    inputs = tuple(
        component + "/final_hidden"
        for component in ("mtp", "dflash", "dflash2")
        if component in model.components
    )
    model.components["text"]["proposal"] = {"domain": "indexed", "rows": rows}
    model.add(
        Parameter(
            "proposal/head", head.shape, head, inputs=inputs, residency="proposal"
        )
    )
    model.add(
        Parameter(
            "proposal/token_ids",
            (rows,),
            array_source(ids, f"shortlist({ranking})"),
            direct_format="int32",
            residency="proposal",
        )
    )
    recipe.add_parameter("proposal/head")
    recipe.add_parameter("proposal/token_ids")
    recipe.assign("proposal/head", format=format, method="grouped_absmax")


def add_token_rank(recipe: Recipe, order: str | Path) -> None:
    """``proposal/token_rank``: the whole vocabulary in rank order (tools/freq_corpus/build_rank.py). An engine gathers
    its shortlist's rows at load, so the stored bytes do not fix the shortlist's length or format. Added after the
    other parameters: they keep their bytes and their order."""
    model = recipe.model
    if "proposal/token_rank" in model.parameters:
        raise ValueError("token rank already configured")
    size = Path(order).stat().st_size
    ids = np.fromfile(order, dtype="<i4")
    if size % 4 or ids.size * 4 != size:
        raise ValueError(f"{order}: {size} bytes is not a whole number of int32 ranks")
    if ids.size != model.token_count or not np.array_equal(np.sort(ids), np.arange(model.token_count)):
        raise ValueError("the rank order must be a permutation of the model's tokens")
    special = set(int(i) for i in model.special_token_ids)
    if set(ids[: len(special)].tolist()) != special:
        raise ValueError("the rank order must start with the tokenizer's special tokens")
    model.add(
        Parameter(
            "proposal/token_rank",
            (ids.size,),
            array_source(torch.from_numpy(ids.astype(np.int32)), f"rank({Path(order).name})"),
            direct_format="int32",
            residency="proposal",
        )
    )
    recipe.add_parameter("proposal/token_rank")


def add_official_proposal(
    recipe: Recipe, *, ranking=DEFAULT_RANKING, rows=131072
) -> None:
    # The head as the recipe finally has it (read when the proposal is converted, so a recipe change or an
    # --override of the LM head is followed): the rows are drawn from the values the engine's main head holds.
    head = recipe.model.parameters["text/output_head"]
    add_proposal(
        recipe,
        ranking=ranking,
        rows=rows,
        source=LogicalSource(
            head.source.shape,
            head.source.label,
            lambda begin, end: recipe.effective_source("text/output_head").values(begin, end),
        ),
    )
