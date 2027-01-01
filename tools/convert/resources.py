"""Select final resource bytes and derive the tokenizer's public token domain."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import re
import struct
from typing import Mapping

TEXT_RESOURCES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
VISION_RESOURCES = ("preprocessor_config.json", "video_preprocessor_config.json")
# transformers 5 writes a processor's settings into this file alone, each part under its own key.
PROCESSOR_FILE = "processor_config.json"
_PROCESSOR_PARTS = {"preprocessor_config.json": "image_processor", "video_preprocessor_config.json": "video_processor"}


@dataclass(frozen=True)
class ResourceOverride:
    path: Path
    data: bytes

    def __fspath__(self):
        return str(self.path)


def _from_processor_config(path: Path, role: str) -> bytes:
    """The resource ``role`` as ``path`` holds it, in the form of the file it stands for."""
    whole = strict_json(path.read_text(encoding="utf-8"), path, unique=False)
    part = whole.get(_PROCESSOR_PARTS[role]) if isinstance(whole, dict) else None
    if not isinstance(part, dict):
        raise ValueError(f"{path}: no {_PROCESSOR_PARTS[role]!r} settings, and {path.parent / role} does not exist")
    if "processor_class" in whole:
        part = {"processor_class": whole["processor_class"], **part}
    return json.dumps(part, indent=2).encode("utf-8")
# Optional text resources, packed only when given (--resource ROLE=PATH): sampling.json holds a
# checkpoint's recommended sampling presets (its model card's), which the runtime frontend uses in
# place of the architecture's defaults.
OPTIONAL_TEXT_RESOURCES = ("sampling.json",)
SAMPLING_FIELDS = (
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
)


def validate_sampling(value: dict, path: Path) -> None:
    """The presets src/models/qwen3_5/frontend/frontend.cpp sampling_presets accepts."""
    unknown = set(value) - {"thinking", "non_thinking", "source"}
    if unknown:
        raise ValueError(f"{path}: unknown sampling members {sorted(unknown)}")
    if "source" in value and not isinstance(value["source"], str):
        raise ValueError(f"{path}: source must be a string")
    domains = {"temperature": (0.0, 2.0), "top_p": (0.0, 1.0), "min_p": (0.0, 1.0),
               "presence_penalty": (-2.0, 2.0), "frequency_penalty": (-2.0, 2.0)}
    for mode in ("thinking", "non_thinking"):
        preset = value.get(mode)
        if not isinstance(preset, dict):
            raise ValueError(f"{path}: missing preset {mode}")
        extra = set(preset) - set(SAMPLING_FIELDS) - {"repetition_penalty"}
        if extra:
            raise ValueError(f"{path}: unknown fields {mode}.{sorted(extra)}")
        for field, (low, high) in domains.items():
            x = preset.get(field)
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not low <= x <= high:
                raise ValueError(f"{path}: {mode}.{field} must be a number in [{low},{high}]")
        temperature = preset["temperature"]
        if temperature > 0 and struct.unpack("<f", struct.pack("<f", temperature))[0] == 0.0:
            # The runtime narrows to FP32 and refuses a positive value that becomes zero (greedy) silently.
            raise ValueError(f"{path}: {mode}.temperature {temperature!r} is positive but rounds to 0 in FP32; "
                             "write 0 for greedy decoding or a value of at least 1.4e-45")
        top_k = preset.get("top_k")
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError(f"{path}: {mode}.top_k must be an integer in [1,20]")
        if "repetition_penalty" in preset:
            # As the runtime: a JSON number (not a boolean) equal to 1.
            penalty = preset["repetition_penalty"]
            if isinstance(penalty, bool) or not isinstance(penalty, (int, float)) or penalty != 1:
                raise ValueError(f"{path}: {mode}.repetition_penalty must be the number 1 (the sampler has none)")

# Must stay byte-identical to kQwenSplitPattern in
# src/models/qwen3_5/frontend/tokenizer.cpp: the runtime tokenizer validates
# tokenizer.json's Split pattern for exact equality and rejects any artifact whose
# pattern differs.
INKLING_SPLIT_PATTERN = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"

STD_QWEN_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Qwen3.5 tokenizer_config.json invariants the runtime frontend hard-requires
# (src/models/qwen3_5/frontend/frontend.cpp validate_tokenizer_config): a missing
# field defaults to the failing value, so each must be present and set to the
# official Qwen3.5 value.
KQWEN35_PAD_TOKEN = "<|endoftext|>"


def _no_constant(name: str):
    raise ValueError(f"the JSON constant {name} is not valid JSON (the native loader refuses it)")


def _unique_members(pairs: list[tuple[str, object]]) -> dict:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"repeated member {key!r}")
        result[key] = value
    return result


def strict_json(text: str | bytes, where: object, *, unique: bool = False):
    """Parse as the native loader does: NaN and Infinity are refused (RX-838), and with ``unique`` a repeated object
    member too (sampling.json, whose loader refuses it; RX-862)."""
    try:
        return json.loads(text, parse_constant=_no_constant, object_pairs_hook=_unique_members if unique else None)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error


_DECODER_KEY = re.compile(r"0|[1-9][0-9]*")
MAX_TOKEN_ID = 1_000_000  # src/text/tokenizer.cpp kMaxTokenId


def token_domain(
    tokenizer: dict, config: dict, vocab_size: int
) -> tuple[int, tuple[int, ...]]:
    ids, special = token_table(tokenizer, config, vocab_size)
    return len(ids), tuple(sorted(index for index, flag in special.items() if flag))


def token_table(tokenizer: dict, config: dict, vocab_size: int) -> tuple[dict[int, str], dict[int, bool]]:
    """The public token IDs and their spellings (the byte-level BPE form ``tokenizer.json`` stores), and the
    special flag of each added token."""

    ids: dict[int, str] = {}
    special: dict[int, bool] = {}
    spellings: dict[str, int] = {}

    # An added token may restate a vocabulary entry of the same ID and spelling (it marks the entry
    # special, as the reference tokenizer does); the runtime loader accepts exactly that overlap.
    def add(index: object, content: object) -> None:
        if (
            type(index) is not int
            or not 0 <= index < vocab_size
            or not isinstance(content, str)
        ):
            raise ValueError(
                f"invalid tokenizer entry id={index!r}, content={content!r}"
            )
        if index in ids and ids[index] != content:
            raise ValueError(f"tokenizer resources disagree about token {index}")
        if spellings.setdefault(content, index) != index:
            raise ValueError(
                f"token spelling {content!r} maps to IDs {spellings[content]} and {index}"
            )
        ids[index] = content

    def add_special(index: int, token: dict) -> None:
        flag = token.get("special", False)
        if type(flag) is not bool:
            raise ValueError(f"token {index}: special must be boolean")
        if index in special and special[index] != flag:
            raise ValueError(
                f"tokenizer resources disagree about token {index} special flag"
            )
        special[index] = flag

    model = tokenizer.get("model", {})
    vocabulary = model.get("vocab")
    if not isinstance(vocabulary, dict):
        raise ValueError("tokenizer model must provide a vocabulary mapping")
    for token, index in vocabulary.items():
        add(index, token)
    # The native loader refuses a repeated id or spelling among the added tokens, and a decoder key that is not a
    # canonical decimal id (01, +1, 1e0); the same row in the two resources is the one allowed overlap.
    seen_ids: set[object] = set()
    seen_contents: set[object] = set()
    for token in tokenizer.get("added_tokens", []):
        if not isinstance(token, dict) or "id" not in token or "content" not in token:
            raise ValueError(f"invalid added token {token!r}")
        if token["id"] in seen_ids or token["content"] in seen_contents:
            raise ValueError(f"tokenizer.json added_tokens repeats token {token['id']!r} ({token['content']!r})")
        seen_ids.add(token["id"])
        seen_contents.add(token["content"])
        add(token["id"], token["content"])
        add_special(token["id"], token)
    decoder_contents: set[object] = set()
    for raw_id, token in config.get("added_tokens_decoder", {}).items():
        if not isinstance(raw_id, str) or not _DECODER_KEY.fullmatch(raw_id) or int(raw_id) > MAX_TOKEN_ID:
            raise ValueError(f"added_tokens_decoder key {raw_id!r} is not a canonical decimal token id")
        if not isinstance(token, dict) or "content" not in token:
            raise ValueError(f"invalid added token {token!r}")
        if token["content"] in decoder_contents:
            raise ValueError(f"tokenizer_config.json added_tokens_decoder repeats the spelling {token['content']!r}")
        decoder_contents.add(token["content"])
        index = int(raw_id)
        add(index, token["content"])
        add_special(index, token)
    if not ids or set(ids) != set(range(max(ids) + 1)):
        raise ValueError("this tokenizer requires a contiguous public token ID domain")
    return ids, special


def _dump_json(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _normalize_qwen_split(tokenizer: dict) -> bool:
    """Normalize a drifted pre-tokenizer split pattern to the standard Qwen one.

    The runtime tokenizer pre-tokenizes with its own hardcoded \\p{L}\\p{M} logic
    (not the JSON regex) but validates the stored Split pattern for exact equality
    against kQwenSplitPattern, so a drifted pattern (some third-party Qwen
    checkpoints drop \\p{M}) makes the artifact unloadable without changing
    tokenization. Rewriting it to the standard pattern is safe. Returns True if the
    pattern changed.
    """
    pre = tokenizer.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        return False
    parts = pre.get("pretokenizers")
    if not isinstance(parts, list) or len(parts) != 2:
        return False
    split = parts[0]
    if not isinstance(split, dict) or split.get("type") != "Split":
        return False
    pattern = split.get("pattern")
    if not isinstance(pattern, dict):
        return False
    # The runtime (src/text/tokenizer.cpp validate_pipeline) requires the exact regex, behavior "Isolated" (a missing
    # behavior fails) and invert false (missing is false), all of which its own splitting ignores.
    changed = False
    if pattern.get("Regex") != STD_QWEN_SPLIT_PATTERN:
        pattern["Regex"] = STD_QWEN_SPLIT_PATTERN
        changed = True
    if split.get("behavior") != "Isolated":
        split["behavior"] = "Isolated"
        changed = True
    if "invert" in split and split["invert"] is not False:
        split["invert"] = False
        changed = True
    return changed


def _normalize_added_decoder(tokenizer: dict, config: dict) -> bool:
    """Ensure tokenizer_config.json carries an added_tokens_decoder object.

    The runtime tokenizer requires the field to exist as an object and
    cross-checks each entry against tokenizer.json's added_tokens for shared ids.
    Third-party Qwen checkpoints frequently omit the field; rebuild it from
    added_tokens (the canonical source) so the artifact loads and stays consistent.
    Returns True if the field was built.
    """
    if isinstance(config.get("added_tokens_decoder"), dict):
        return False
    decoder: dict[str, dict] = {}
    for token in tokenizer.get("added_tokens", []):
        raw_id = token.get("id")
        if type(raw_id) is not int:
            continue
        decoder[str(raw_id)] = {
            "content": token["content"],
            "single_word": token.get("single_word", False),
            "lstrip": token.get("lstrip", False),
            "rstrip": token.get("rstrip", False),
            "normalized": token.get("normalized", False),
            "special": token.get("special", False),
        }
    config["added_tokens_decoder"] = decoder
    return True


# The added tokens the Qwen frontend reads as text: its output markers (the reasoning close, the tool-call opener) and
# their partners. Qwen3.5/3.6/3.8 store them non-special; Qwen4's tokenizer-compat files mark them special (its encoder
# keeps data from becoming control tokens instead), with the same ids.
QWEN_TEXT_MARKERS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def _normalize_text_markers(tokenizer: dict, config: dict) -> bool:
    """Store the Qwen text markers as added non-special tokens, the form the Qwen frontend's output phases and tool
    grammars read (generation and constraints treat them as text). Returns True if a flag changed."""
    changed = False
    for token in tokenizer.get("added_tokens", []):
        if token.get("content") in QWEN_TEXT_MARKERS and token.get("special") is not False:
            token["special"] = False
            changed = True
    for token in (config.get("added_tokens_decoder") or {}).values():
        if isinstance(token, dict) and token.get("content") in QWEN_TEXT_MARKERS and token.get("special") is not False:
            token["special"] = False
            changed = True
    return changed


def _normalize_prefix_semantics(config: dict) -> bool:
    """Ensure the Qwen3.5 prefix-semantics invariants in tokenizer_config.json.

    The runtime frontend requires add_bos_token=false, add_prefix_space=false, and
    pad_token=<|endoftext|>; a missing field defaults to the failing value and a
    non-official pad token is rejected. Third-party Qwen checkpoints may omit or
    mis-set these. Returns True if any field was set.
    """
    changed = False
    if config.get("add_bos_token") is not False:
        config["add_bos_token"] = False
        changed = True
    if config.get("add_prefix_space") is not False:
        config["add_prefix_space"] = False
        changed = True
    if config.get("pad_token") != KQWEN35_PAD_TOKEN:
        config["pad_token"] = KQWEN35_PAD_TOKEN
        changed = True
    return changed


def _drop_embedded_chat_template(config: dict) -> bool:
    """Remove tokenizer_config.json's copy of the chat template.

    Upstream writes the template twice: as chat_template.jinja and as a
    chat_template field inside tokenizer_config.json. The Frontend binds only the
    separate object (src/models/qwen3_5/frontend/chat_template.h), so the embedded
    field is inert, and a recipe that overrides chat_template.jinja leaves it
    holding the superseded template permanently. Two published artifacts already
    carry a template there that differs from the one they run, and any tool
    inspecting an artifact by reading tokenizer_config.json sees that dead copy
    first. Returns True if a field was removed.
    """
    changed = False
    for field in ("chat_template", "chat_template.jinja"):
        if field in config:
            del config[field]
            changed = True
    return changed


def load_resources(
    model_dir: Path,
    *,
    vocab_size: int,
    vision_config: Mapping[str, int] | None = None,
    overrides: Mapping[str, str | Path] | None = None,
    pipeline: str = "qwen",
    required_stop_token: str | None = None,
    video_processor_class: str | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, bytes], int, tuple[int, ...]]:
    """The selected resources' bytes, the public token count and the special token ids. Qwen and Qwen4 normalize split metadata.
    Other families keep their resources byte for byte. ``required_stop_token``: a token the generation config must stop at (Inkling's
    end-of-sampling control). ``video_processor_class``: the processor_class the video preprocessor config must
    name (the Qwen4 family's, which selects the frame wrapper in the frontend: ``qwen4.video_processor_class``)."""
    overrides = {} if overrides is None else dict(overrides)
    roles = {"text": TEXT_RESOURCES + tuple(r for r in OPTIONAL_TEXT_RESOURCES if r in overrides)}
    if vision_config is not None:
        roles["vision"] = VISION_RESOURCES
    allowed = {role for names in roles.values() for role in names}
    if overrides.keys() - allowed:
        raise ValueError(
            f"resource overrides have no selected consumer: {sorted(overrides.keys()-allowed)}"
        )
    references: dict[str, dict[str, str]] = {}
    payloads: dict[str, bytes] = {}
    parsed: dict[str, dict] = {}
    for component, names in roles.items():
        references[component] = {}
        for role in names:
            path = Path(overrides[role]) if role in overrides else model_dir / role
            if role not in overrides and component == "vision" and not path.is_file() and (model_dir / PROCESSOR_FILE).is_file():
                path = model_dir / PROCESSOR_FILE
                data = _from_processor_config(path, role)
            else:
                selected = overrides.get(role)
                data = selected.data if isinstance(selected, ResourceOverride) else path.read_bytes()
            if not data:
                raise ValueError(f"{path}: resource is empty")
            text = data.decode("utf-8")
            if role.endswith(".json"):
                value = strict_json(text, path, unique=role == "sampling.json")
                if not isinstance(value, dict):
                    raise ValueError(f"{path}: resource must contain a JSON object")
                parsed[role] = value
                if role == "sampling.json":
                    validate_sampling(value, path)
                if component == "vision":
                    validate_vision_resource(value, path, video=role == "video_preprocessor_config.json")
                    if (role == "video_preprocessor_config.json" and video_processor_class is not None
                            and value.get("processor_class") != video_processor_class):
                        # The frontend selects the video wrapper from this string alone (no architecture id).
                        raise ValueError(f"{path}: processor_class must be {video_processor_class!r} for this "
                                         f"architecture (the frontend binds the video wrapper to it), found "
                                         f"{value.get('processor_class')!r}")
                    for field, config_field in (
                        ("patch_size", "patch_size"),
                        ("temporal_patch_size", "temporal_patch_size"),
                        ("merge_size", "spatial_merge_size"),
                    ):
                        if (
                            type(value.get(field)) is not int
                            or value[field] != vision_config[config_field]
                        ):
                            raise ValueError(
                                f"{path}: {field} differs from Vision config"
                            )
            object_id = f"resource/{component}/{role}"
            references[component][role] = object_id
            payloads[object_id] = data
    tokenizer_json = parsed["tokenizer.json"]
    tokenizer_config = parsed["tokenizer_config.json"]
    if pipeline not in ("qwen", "qwen4", "inkling2_loop"):
        raise ValueError(f"unknown tokenizer pipeline {pipeline}")
    if pipeline != "inkling2_loop":
        _apply_qwen_normalizers(tokenizer_json, tokenizer_config, payloads)
    _validate_structures(tokenizer_json, tokenizer_config)
    _validate_pipeline_options(tokenizer_json, pipeline)
    _validate_added_tokens(tokenizer_json, tokenizer_config)
    _validate_merges(tokenizer_json)
    count, special = token_domain(tokenizer_json, tokenizer_config, vocab_size)
    _validate_stop_tokens(parsed["generation_config.json"], tokenizer_json, tokenizer_config, count, required_stop_token)
    return references, payloads, count, special


def validate_vision_resource(config: dict, path: Path, *, video: bool) -> None:
    """The preprocessing the compiled Vision pipeline implements (src/models/qwen3_5/frontend/frontend.cpp
    validate_pixel_pipeline and processor_options): a setting it does not implement fails at load."""
    for flag in ("do_resize", "do_rescale", "do_normalize", "do_convert_rgb"):
        if flag in config and config[flag] is not True:
            raise ValueError(f"{path}: {flag} must be enabled for the compiled pixel pipeline")
    if "resample" in config and (type(config["resample"]) is not int or config["resample"] != 3):
        raise ValueError(f"{path}: resample must select bicubic interpolation (3)")
    for field in ("image_mean", "image_std"):
        values = config.get(field)
        if (not isinstance(values, list) or len(values) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v != 0.5 for v in values)):
            raise ValueError(f"{path}: {field} must be three values of 0.5 (the compiled normalization)")
    if "rescale_factor" in config and (
            isinstance(config["rescale_factor"], bool) or not isinstance(config["rescale_factor"], (int, float))
            or config["rescale_factor"] != 1.0 / 255.0):
        raise ValueError(f"{path}: rescale_factor must be 1/255 (the compiled normalization)")
    size = config.get("size")
    if not isinstance(size, dict):
        raise ValueError(f"{path}: size must be an object")
    for field in ("shortest_edge", "longest_edge"):
        if type(size.get(field)) is not int or size[field] <= 0:
            raise ValueError(f"{path}: size.{field} must be a positive integer")
    if video:
        for field, wanted in (("fps", 2.0), ("min_frames", 4), ("max_frames", 768)):
            if field in config and (isinstance(config[field], bool) or not isinstance(config[field], (int, float))
                                    or config[field] != wanted):
                raise ValueError(f"{path}: {field} must be {wanted} (the registered video sampling)")
            if field in ("min_frames", "max_frames") and field in config and type(config[field]) is not int:
                raise ValueError(f"{path}: {field} must be an integer")


def _validate_structures(tokenizer: dict, config: dict) -> None:
    """The shapes the native tokenizer loader requires (src/text/tokenizer.cpp): a model object with a vocabulary and
    a merge array, an added_tokens array, and an added_tokens_decoder object."""
    model = tokenizer.get("model")
    if not isinstance(model, dict):
        raise ValueError("tokenizer.json model must be an object")
    if not isinstance(model.get("merges"), list):
        raise ValueError("tokenizer.json model.merges must be an array (write [] for a vocabulary without merges)")
    if not isinstance(tokenizer.get("added_tokens"), list):
        raise ValueError("tokenizer.json added_tokens must be an array (write [] for none)")
    if not isinstance(config.get("added_tokens_decoder"), dict):
        raise ValueError("tokenizer_config.json added_tokens_decoder must be an object (write {} for none)")


def _validate_pipeline_options(tokenizer: dict, pipeline: str) -> None:
    """Match native validate_pipeline after supported source metadata rewrites."""
    def typed(part, name):
        return isinstance(part, dict) and part.get("type") == name

    qwen = pipeline == "qwen"
    if "normalizer" in tokenizer:
        norm = tokenizer["normalizer"]
        if not (typed(norm, "NFC") if qwen else norm is None):
            raise ValueError(f"tokenizer.json normalizer is not supported by {pipeline}")
    if "pre_tokenizer" in tokenizer:
        pre = tokenizer["pre_tokenizer"]
        parts = pre.get("pretokenizers") if typed(pre, "Sequence") else None
        if not isinstance(parts, list) or len(parts) != 2:
            raise ValueError("tokenizer.json pre_tokenizer must be Sequence(Split, ByteLevel)")
        split, byte = parts
        pattern = INKLING_SPLIT_PATTERN if pipeline == "inkling2_loop" else STD_QWEN_SPLIT_PATTERN
        if (not typed(split, "Split") or not isinstance(split.get("pattern"), dict)
                or split["pattern"].get("Regex") != pattern or split.get("behavior") != "Isolated"
                or split.get("invert", False) is not False):
            raise ValueError(f"tokenizer.json pre_tokenizer.Split is not supported by {pipeline}")
        if (not typed(byte, "ByteLevel") or byte.get("add_prefix_space") is not False
                or byte.get("use_regex") is not False):
            raise ValueError("tokenizer.json pre_tokenizer.ByteLevel requires add_prefix_space=false and use_regex=false")
    model = tokenizer["model"]
    if model.get("ignore_merges", not qwen) is not (not qwen):
        raise ValueError(f"tokenizer.json model.ignore_merges is not supported by {pipeline}")
    if model.get("byte_fallback", False) is not False:
        raise ValueError("tokenizer.json model.byte_fallback is not supported")
    dropout = model.get("dropout")
    if dropout is not None and (isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or dropout != 0):
        raise ValueError("tokenizer.json model.dropout is not supported")
    for field in ("continuing_subword_prefix", "end_of_word_suffix"):
        if model.get(field) not in (None, ""):
            raise ValueError(f"tokenizer.json model.{field} is not supported")
    for field, nullable in (("decoder", False), ("post_processor", True)):
        if field in tokenizer and not (nullable and tokenizer[field] is None):
            part = tokenizer[field]
            if not isinstance(part, dict) or part.get("type") != "ByteLevel":
                raise ValueError(f"tokenizer.json {field} is not supported (only ByteLevel)")


def _validate_stop_tokens(generation: dict, tokenizer: dict, config: dict, count: int, required: str | None) -> None:
    """generation_config.json's eos_token_id as the native loader reads it: an id or a nonempty array of ids, each a
    token of the final tokenizer; and any stop token the architecture requires."""
    stops = generation.get("eos_token_id")
    stops = [stops] if isinstance(stops, int) and not isinstance(stops, bool) else stops
    if not isinstance(stops, list) or not stops or any(type(s) is not int or not 0 <= s < count for s in stops):
        raise ValueError(f"generation_config.json eos_token_id must be a token id or a nonempty list of token ids "
                         f"below the {count} public tokens, found {generation.get('eos_token_id')!r}")
    if required is not None:
        ids, _ = token_table(tokenizer, config, count)
        wanted = [index for index, spelling in ids.items() if spelling == required]
        if not wanted or wanted[0] not in stops:
            raise ValueError(f"generation_config.json eos_token_id must include {required} for this architecture")


def _validate_merges(tokenizer: dict) -> None:
    """The BPE merge list the runtime tokenizer loads (src/text/tokenizer.cpp load_bpe_merge_rules): each entry a pair
    of two strings (or one string of two parts split by one space), both parts and their concatenation in the
    vocabulary, and no pair twice."""
    model = tokenizer.get("model", {})
    merges = model.get("merges")
    vocabulary = model.get("vocab")
    if not isinstance(merges, list) or not isinstance(vocabulary, dict):
        raise ValueError("tokenizer model merges must be a list beside a vocabulary mapping")
    seen: set[tuple[str, str]] = set()
    for rank, item in enumerate(merges):
        if isinstance(item, list) and len(item) == 2 and all(isinstance(part, str) for part in item):
            left, right = item
        elif isinstance(item, str) and item.count(" ") == 1 and not item.startswith(" ") and not item.endswith(" "):
            left, right = item.split(" ")
        else:
            raise ValueError(f"tokenizer merge {rank} is not a pair of symbols: {item!r}")
        if left not in vocabulary or right not in vocabulary or left + right not in vocabulary:
            raise ValueError(f"tokenizer merge {rank} ({left!r}, {right!r}) names a symbol outside the vocabulary")
        if (left, right) in seen:
            raise ValueError(f"tokenizer merge {rank} repeats the pair ({left!r}, {right!r})")
        seen.add((left, right))


ADDED_TOKEN_BOUNDARY_FLAGS =("single_word", "lstrip", "rstrip", "normalized")


def _validate_added_tokens(tokenizer: dict, config: dict) -> None:
    """The added-token boundary handling the runtime tokenizer loads (src/text/tokenizer.cpp
    validate_supported_added_token): a flag a resource states is the boolean false. A published tokenizer with
    single_word, lstrip, rstrip or normalized true (or not a boolean) would not load."""
    entries = [(f"tokenizer.json added_tokens[{i}]", t) for i, t in enumerate(tokenizer.get("added_tokens", []))]
    decoder = config.get("added_tokens_decoder", {})
    entries += [(f"tokenizer_config.json added_tokens_decoder[{k}]", t) for k, t in decoder.items()]
    for where, token in entries:
        for field in ADDED_TOKEN_BOUNDARY_FLAGS:
            if isinstance(token, dict) and field in token and token[field] is not False:
                raise ValueError(
                    f"{where}: {field} is {token[field]!r}; the runtime tokenizer supports only added tokens with "
                    f"{', '.join(ADDED_TOKEN_BOUNDARY_FLAGS)} all false"
                )


def _fill_empty_structures(tokenizer: dict) -> bool:
    """The native loader requires model.merges and added_tokens as arrays; a checkpoint that omits (or nulls) one has
    none, which is the empty array. Returns True if one was written."""
    changed = False
    model = tokenizer.get("model")
    if isinstance(model, dict) and model.get("merges") is None:
        model["merges"] = []
        changed = True
    if tokenizer.get("added_tokens") is None:
        tokenizer["added_tokens"] = []
        changed = True
    return changed


def _apply_qwen_normalizers(tokenizer_json: dict, tokenizer_config: dict, payloads: dict[str, bytes]) -> None:
    if _fill_empty_structures(tokenizer_json):
        payloads["resource/text/tokenizer.json"] = _dump_json(tokenizer_json)
        print("wrote the empty merges / added_tokens arrays the tokenizer loader requires", flush=True)
    if _normalize_qwen_split(tokenizer_json):
        payloads["resource/text/tokenizer.json"] = _dump_json(tokenizer_json)
        print(
            "normalized tokenizer.json split pattern to the standard Qwen pattern",
            flush=True,
        )
    config_changed = False
    if _normalize_text_markers(tokenizer_json, tokenizer_config):
        payloads["resource/text/tokenizer.json"] = _dump_json(tokenizer_json)
        print("normalized the Qwen text markers (<think>, </think>, tool tags) to added non-special tokens", flush=True)
        config_changed = True
    if _normalize_added_decoder(tokenizer_json, tokenizer_config):
        print(
            "built tokenizer_config.json added_tokens_decoder "
            f"({len(tokenizer_config['added_tokens_decoder'])} tokens)",
            flush=True,
        )
        config_changed = True
    if _normalize_prefix_semantics(tokenizer_config):
        print(
            "normalized tokenizer_config.json prefix semantics "
            "(add_bos_token/add_prefix_space=false, pad_token=<|endoftext|>)",
            flush=True,
        )
        config_changed = True
    if _drop_embedded_chat_template(tokenizer_config):
        print(
            "dropped tokenizer_config.json chat_template "
            "(inert duplicate of the chat_template.jinja resource)",
            flush=True,
        )
        config_changed = True
    if config_changed:
        payloads["resource/text/tokenizer_config.json"] = _dump_json(tokenizer_config)
