"""The existing frequency shortlist algorithm, using the final tokenizer resources."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import torch

from .model import Model, Parameter
from .recipe import Recipe
from .resources import MAX_TOKEN_ID, token_table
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


def is_tekken(tokenizer: dict) -> bool:
    return isinstance(tokenizer.get("special_tokens"), list) and "default_vocab_size" in tokenizer.get("config", {})


def _fingerprint(spellings: list[bytes]) -> str:
    """FNV-1a 64 over each public token id's bytes, in id order, each preceded by its length (u32 little-endian), as 16
    hex digits: apps/perplexity vocabulary_fingerprint's rule over the token ids of the tokenizer's domain."""
    hash_value = 14695981039346656037
    for data in spellings:
        for byte in len(data).to_bytes(4, "little") + data:
            hash_value = ((hash_value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{hash_value:016x}"


def vocabulary_fingerprint(tokenizer: dict, config: dict) -> str:
    """The vocabulary fingerprint (``_fingerprint``) of a Hugging Face tokenizer.json with its tokenizer_config.json."""
    return _fingerprint(vocabulary_spellings(tokenizer, config))


def tekken_vocabulary_fingerprint(tekken: dict) -> str:
    """The vocabulary fingerprint (``_fingerprint``) of a tekken.json."""
    return _fingerprint(tekken_vocabulary_spellings(tekken))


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


def ranking_vocabulary(ranking: Path) -> str:
    """The vocabulary fingerprint recorded in the manifest of ``PREFIX.counts.i64`` (``PREFIX.manifest.json``)."""
    if not ranking.name.endswith(".counts.i64"):
        raise ValueError(f"{ranking}: a ranking is PREFIX.counts.i64 with its PREFIX.manifest.json beside it")
    manifest = ranking.with_name(ranking.name[: -len(".counts.i64")] + ".manifest.json")
    try:
        record = json.loads(manifest.read_text(encoding="utf-8")).get("vocabulary_fingerprint")
    except FileNotFoundError:
        raise ValueError(f"{ranking}: its manifest {manifest.name} is missing") from None
    if not isinstance(record, str) or len(record) != 16:
        raise ValueError(f"{manifest}: records no vocabulary_fingerprint (python -m tools.freq_corpus.bind_ranking)")
    return record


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
    # The counts belong to the token spellings they were measured under: a tokenizer revision that swapped ordinary
    # ids keeps every size and permutation check satisfied (RX-746).
    if ranking_vocabulary(ranking) != model_vocabulary_fingerprint(model):
        raise ValueError(f"{ranking}: measured under another vocabulary than this artifact's final tokenizer")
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
