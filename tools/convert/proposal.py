"""The existing frequency shortlist algorithm, using the final tokenizer resources."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from .model import Model, Parameter
from .recipe import Recipe
from .resources import MAX_TOKEN_ID, token_table
from .sources.logical import LogicalSource, array_source, gather_source
from .vocabulary import fingerprint, tekken_vocabulary_spellings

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


def _byte_level_decoder() -> dict[str, int]:
    """The GPT-2 byte-level alphabet's character -> byte map (src/text/tokenizer.cpp build_byte_level_decoder)."""
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    spare = (value for value in range(256) if value not in visible)
    table = {chr(byte): byte for byte in visible}
    for offset, byte in enumerate(spare):
        table[chr(256 + offset)] = byte
    return table


def vocabulary_spellings(tokenizer: dict, config: dict) -> list[bytes]:
    """Each public token id's bytes as the engine spells them (Engine::detokenize_bytes of one id): a vocabulary entry
    is its byte-level decoding; an added token's content is its own UTF-8 bytes (src/text/tokenizer.cpp)."""
    ids, _ = token_table(tokenizer, config, MAX_TOKEN_ID + 1)
    vocabulary = set(tokenizer["model"]["vocab"].values())
    decoder = _byte_level_decoder()
    return [bytes(decoder[c] for c in ids[i]) if i in vocabulary else ids[i].encode("utf-8") for i in range(len(ids))]


def is_tekken(tokenizer: dict) -> bool:
    return isinstance(tokenizer.get("special_tokens"), list) and "default_vocab_size" in tokenizer.get("config", {})


def vocabulary_fingerprint(tokenizer: dict, config: dict) -> str:
    """The vocabulary fingerprint of a Hugging Face tokenizer.json with its tokenizer_config.json."""
    return fingerprint(vocabulary_spellings(tokenizer, config))


def tekken_vocabulary_fingerprint(tekken: dict) -> str:
    """The vocabulary fingerprint of a tekken.json."""
    return fingerprint(tekken_vocabulary_spellings(tekken))


def model_vocabulary_fingerprint(model: Model) -> str:
    """The fingerprint of the final tokenizer resources the artifact will carry (Mistral 5's tekken.json, or
    tokenizer.json with tokenizer_config.json)."""
    if "resource/text/tekken.json" in model.resources:
        return tekken_vocabulary_fingerprint(json.loads(model.resources["resource/text/tekken.json"]))
    try:
        tokenizer = json.loads(model.resources["resource/text/tokenizer.json"])
        config = json.loads(model.resources["resource/text/tokenizer_config.json"])
    except KeyError:
        raise ValueError("the model carries no final tokenizer resources to bind a ranking to") from None
    return vocabulary_fingerprint(tokenizer, config)


# A manifest's ``vocabulary_evidence`` when its fingerprint comes from the tokenizer the counts were made with. Anything
# else (a manifest bound by a sample of its top tokens, or before this was recorded) is accepted with a warning.
MEASURED = "measured"


def verify_counts(content: dict, data: bytes, vocab: int) -> str:
    digest = hashlib.sha256(data).hexdigest()
    if (content.get("counts_version") != 1 or content.get("vocab") != vocab
            or content.get("counts_rows") != len(data) // (vocab * 8)
            or not data or len(data) % (vocab * 8) or content.get("counts_sha256") != digest):
        raise ValueError("measured ranking counts disagree with the manifest or lack a byte digest")
    return digest


def ranking_vocabulary(ranking: Path, data: bytes, vocab: int) -> tuple[str, bool]:
    """The vocabulary fingerprint recorded in the manifest of ``PREFIX.counts.i64`` (``PREFIX.manifest.json``), and
    whether it was taken from the tokenizer that made the counts."""
    if not ranking.name.endswith(".counts.i64"):
        raise ValueError(f"{ranking}: a ranking is PREFIX.counts.i64 with its PREFIX.manifest.json beside it")
    manifest = ranking.with_name(ranking.name[: -len(".counts.i64")] + ".manifest.json")
    try:
        content = json.loads(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{ranking}: its manifest {manifest.name} is missing") from None
    record = content.get("vocabulary_fingerprint")
    if not isinstance(record, str) or len(record) != 16:
        raise ValueError(f"{manifest}: records no vocabulary_fingerprint (python -m tools.freq_corpus.bind_ranking)")
    if content.get("vocabulary_evidence") == MEASURED or "counts_sha256" in content:
        verify_counts(content, data, vocab)
    return record, content.get("vocabulary_evidence") == MEASURED


def add_proposal(
    recipe: Recipe,
    *,
    ranking: str | Path = DEFAULT_RANKING,
    rows: int = 131072,
    source=None,
    format="q4_g64_fp16",
) -> str:
    model = recipe.model
    if "proposal/head" in model.parameters:
        raise ValueError("proposal head already configured")
    # A ranking row covers the vocabulary the LM head scores: its rows (every family's vocab_size, whatever its
    # config record calls it).
    vocab = model.parameters["text/output_head"].shape[0]
    ranking = Path(ranking)
    data = ranking.read_bytes()
    if not data or len(data) % (vocab * 8):
        raise ValueError("ranking must contain complete int64 vocabulary rows")
    # The counts belong to the token spellings they were measured under: a tokenizer revision that swapped ordinary
    # ids keeps every size and permutation check satisfied (RX-746).
    vocabulary, measured = ranking_vocabulary(ranking, data, vocab)
    if vocabulary != model_vocabulary_fingerprint(model):
        raise ValueError(f"{ranking}: measured under another vocabulary than this artifact's final tokenizer")
    if not measured:
        print(f"warning: {ranking.name}: its vocabulary is unverified: the manifest was bound to this tokenizer by its most "
              "frequent tokens, not when the counts were made, so the rarer tokens' counts may belong to other ids. A "
              "proposal head from wrong counts only lowers draft acceptance", file=sys.stderr)
    total = np.frombuffer(data, dtype="<i8", count=vocab)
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
    return hashlib.sha256(data).hexdigest()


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
) -> str:
    # The head as the recipe finally has it (read when the proposal is converted, so a recipe change or an
    # --override of the LM head is followed): the rows are drawn from the values the engine's main head holds.
    head = recipe.model.parameters["text/output_head"]
    return add_proposal(
        recipe,
        ranking=ranking,
        rows=rows,
        source=LogicalSource(
            head.source.shape,
            head.source.label,
            lambda begin, end: recipe.effective_source("text/output_head").values(begin, end),
        ),
    )
