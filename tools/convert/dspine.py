"""DSpine drafters (``DSpineDraftModel``: Tencent's Qwen3.8-27B-DSpine-b16) as standalone drafter artifacts.

The artifact's only component is ``dspine`` (docs/maintainer/dspine.md, "The artifact"), named with ``--draft-model``
beside a Qwen3.5-family model: its layers bind as a DFlash drafter's do, and its code bridge as below. The two
derived tables are computed here from the checkpoint's own tensors:

- ``dspine/bridge/projection`` [3R, C]: the bridge's gate, predecessor-gate and value (``prev``) weights, one below
  the other, as stored.
- ``dspine/bridge/sender_table`` [V, 2R]: every token's predecessor-gate and value rows,
  ``bf16(codes(codebook[v])) @ [predecessor_gate; prev]^T``, where ``codes`` is the Op ``dspine_bridge_codes``'s
  normalization (sqrt(C) x / (||x|| + eps), in FP32, rounded to BF16) and the product is formed in FP64 and rounded
  to BF16 once (order-independent; NInfer's FP32 product differs from it in about 0.01 % of the words, by its own
  summation order).
- ``dspine/bridge/head_write`` [R, H]: the last layer's write, transposed.
"""

from __future__ import annotations

from math import prod

import torch

from .methods import bf16_from_float64
from .model import Model, Parameter
from .qwen3_5 import _f32
from .sources.logical import array_source

COMPONENT = "dspine"


def is_dspine(config: dict) -> bool:
    return config.get("architectures") == ["DSpineDraftModel"]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"DSpine drafter: {message}")


def _check_mathematics(raw: dict) -> int:
    """The drafter's fixed mathematics, as Tencent's reference loader requires it (github.com/Tencent/DSpine,
    dspine_mlx/config.py, at the revision docs/maintainer/dspine.md names) and as the engine's kernels implement it:
    a checkpoint that asks for another form is refused here, not converted into an artifact that drafts with the wrong
    mathematics. The refinement width (head_topk), which the engine reads, is returned. Not checked, as the reference
    reads neither at inference: the code bridge's `kappa` and the refinement's `weight` (beyond >= 0), and the
    training-only teacher fields."""
    draft = raw["dflash_config"]
    layers = _integer(raw["num_hidden_layers"], "num_hidden_layers")
    _require(raw.get("attention_bias") in (None, False), "attention_bias must be false")
    _require(raw.get("hidden_act") in (None, "silu"), f"unsupported hidden_act {raw.get('hidden_act')!r}")
    _require(draft.get("selected_prefix_terminal") is False, "selected_prefix_terminal must be false")
    _require(draft.get("selected_prefix_decode_mode") == "serial", "selected_prefix_decode_mode must be serial")
    _require(draft.get("selected_prefix_feature_write_mode") == "independent",
             "selected_prefix_feature_write_mode must be independent")
    _require(draft.get("draft_block_causal") is True, "draft_block_causal must be true")
    # The engine writes the bridge's features after every layer (dspine_path).
    _require(draft.get("selected_prefix_feature_layers") == list(range(1, layers + 1)),
             f"selected_prefix_feature_layers must name every layer 1..{layers}")
    found = []
    refine = draft.get("selected_prefix_last_write_refine")
    if refine is not None:
        _require(set(refine) == {"kind", "version", "head_topk", "weight"},
                 f"selected_prefix_last_write_refine has unexpected keys: {sorted(refine)}")
        _require(refine["kind"] == "exact_sender" and _integer(refine["version"], "refinement version") == 1,
                 "the last-write refinement must be exact_sender version 1")
        _require(float(refine["weight"]) >= 0, "the refinement weight must be >= 0")
        found.append(_integer(refine["head_topk"], "refinement head_topk"))
    second = raw.get("code_bridge_second_pass")
    if second is not None:
        _require(set(second) <= {"mode", "first_exact", "head_topk"},
                 f"code_bridge_second_pass has unexpected keys: {sorted(second)}")
        _require(second.get("mode") == "serial_table", "code_bridge_second_pass must be serial_table")
        _require(_integer(second.get("first_exact", -1), "first_exact") == layers - 1,
                 "serial_table must redo the last layer only")
        found.append(_integer(second["head_topk"], "second-pass head_topk"))
    _require(bool(found), "the checkpoint names no refinement width (head_topk)")
    _require(len(set(found)) == 1, f"refinement widths disagree: {found}")
    # The engine's refinement chains the head's top 16 (src/models/qwen3_5/config.cpp).
    _require(found[0] == 16, f"the refinement width must be 16, not {found[0]}")
    return found[0]


def _integer(value, name: str) -> int:
    """An integral metadata field: a JSON integer, never a fraction truncated by int() (1.9 is not version 1)."""
    _require(type(value) is int, f"{name} must be an integer, not {value!r}")
    return value


# The bridge tensors the artifact reads (build_model), and those the reference loader only checks: the disabled
# terminal projection (`out`, all zero) and the version scalars (each 1).
_BRIDGE_READ = {"codebook", "early_read_weights", "feature_write_weights", "gate.bias", "gate.weight",
                "predecessor_gate.weight", "prev.weight", "read_weight"}
_BRIDGE_VERSIONS = ("independent_write_version", "terminal_disabled_version")
_MODEL_VERSIONS = ("draft_block_causal_version", "last_write_refine_version")
_INTEGER_DTYPES = {"I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64"}


def component_config(raw: dict) -> dict:
    """The stored config the engine's DSpine config reads (models/qwen3_5/config.cpp)."""
    head_top_k = _check_mathematics(raw)
    draft = raw["dflash_config"]
    bridge = draft["selected_prefix_code_bridge"]
    rope = raw.get("rope_parameters") or {"rope_theta": raw["rope_theta"]}
    out = {key: raw[key] for key in (
        "architectures", "model_type", "hidden_size", "intermediate_size", "num_attention_heads",
        "num_key_value_heads", "head_dim", "num_hidden_layers", "max_position_embeddings", "vocab_size",
        "num_target_layers", "block_size", "rms_norm_eps", "layer_types", "sliding_window")}
    out["rope_parameters"] = {"rope_theta": float(rope["rope_theta"])}
    # The bridge epsilon the engine reads as a positive finite FP32 (its normalization divides by norm + eps).
    try:
        _f32(bridge["eps"], "the bridge eps")
    except ValueError as error:
        raise ValueError(f"DSpine drafter: {error}") from error
    out["dspine_config"] = {
        "target_layer_ids": list(draft["target_layer_ids"]),
        "mask_token_id": draft["mask_token_id"],
        "code_size": bridge["code_size"],
        "rank": bridge["rank"],
        "bridge_eps": bridge["eps"],
        "head_top_k": head_top_k,
    }
    return out


def check_bridge_tensors(store) -> None:
    """Refuses a checkpoint whose bridge holds a tensor the artifact does not read, a nonzero terminal projection, or
    a version scalar other than 1 (the reference loader's rules: such a checkpoint is another form of the drafter)."""
    prefix = "selected_prefix_bridge."
    names = [name for name in store.weight_map if name.startswith(prefix)]
    extra = sorted(n[len(prefix):] for n in names
                   if n[len(prefix):] not in _BRIDGE_READ | set(_BRIDGE_VERSIONS) | {"out.weight"})
    _require(not extra, f"bridge tensors the artifact would drop: {extra}")
    for name in [prefix + v for v in _BRIDGE_VERSIONS] + list(_MODEL_VERSIONS):
        _require(store.has(name), f"{name} must be 1")
        info = store.describe(name)
        # One integer element, as the reference writes it: a float, or more than one element, is another form.
        _require(prod(info.shape) == 1 and info.dtype in _INTEGER_DTYPES, f"{name} must be one integer element equal to 1")
        _require(int(store.read_flat(name).reshape(-1)[0]) == 1, f"{name} must be 1")
    if store.has(prefix + "out.weight"):
        _require(not bool(store.read_flat(prefix + "out.weight").any()),
                 "the terminal projection (out.weight) must be zero: the terminal path is disabled")


def _codes(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return (x.shape[1] ** 0.5) * x / (x.norm(dim=1, keepdim=True) + eps)


def sender_table(codebook: torch.Tensor, predecessor_gate: torch.Tensor, value: torch.Tensor, eps: float,
                 rows_per_chunk: int = 16384) -> torch.Tensor:
    """[V, 2R] BF16: each token's predecessor-gate and value rows from its code (module docstring)."""
    weight = torch.cat([predecessor_gate, value], 0).double().T  # [C, 2R]
    out = torch.empty((codebook.shape[0], weight.shape[1]), dtype=torch.bfloat16)
    for begin in range(0, codebook.shape[0], rows_per_chunk):
        end = min(begin + rows_per_chunk, codebook.shape[0])
        codes = _codes(codebook[begin:end], eps).to(torch.bfloat16).double()
        products = codes @ weight
        # Rounded to BF16 once, as docs/weight-conversion.md says: PyTorch's cast passes through FP32 and double-
        # rounds at BF16 ties (RX-1380). A product below BF16's subnormal range rounds to a signed zero either way.
        products = torch.where(products.abs() * 2.0**133 <= 0.5, products * 0.0, products)
        out[begin:end] = bf16_from_float64(products)
    return out


def _direct(model: Model, name: str, values: torch.Tensor, label: str, inputs: tuple[str, ...], store) -> None:
    source = array_source(values.to(torch.bfloat16), label)

    def factory(selected, format=None):
        if format is not None:
            raise ValueError(f"{name}: a derived table takes no encoded source")
        if selected is not store:
            # The values above were computed from this checkpoint's tensors: another checkpoint's would need them
            # recomputed, which a source selection does not do.
            raise ValueError(f"{name}: a derived table is computed from its own checkpoint, not from another source")
        return source

    model.add(Parameter(name, tuple(values.shape), source, factory, inputs, "bf16", residency=COMPONENT))


def build_model(store) -> Model:
    """A standalone DSpine drafter artifact's model from its checkpoint (``store``: its safetensors)."""
    from .qwen3_5 import _Builder

    raw = store.config
    if not is_dspine(raw):
        raise ValueError("not a DSpineDraftModel checkpoint")
    config = component_config(raw)
    check_bridge_tensors(store)
    h, vocab = config["hidden_size"], config["vocab_size"]
    bridge = config["dspine_config"]
    rank, code = bridge["rank"], bridge["code_size"]
    layers = config["num_hidden_layers"]
    # The builder's text config (the drafter binds the target's embedding and head at load) and its drafter view.
    target = {"hidden_size": h, "vocab_size": vocab}
    shim = dict(config, dflash_config={"target_layer_ids": bridge["target_layer_ids"]})
    model = Model({COMPONENT: {"config": config}}, target=target)
    builder = _Builder(model)
    builder.draft(store, shim, target, COMPONENT)

    prefix = "selected_prefix_bridge."

    def tensor(name: str) -> torch.Tensor:
        return store.read_flat(name).reshape(store.describe(name).shape)

    gate, predecessor, value = (tensor(prefix + n + ".weight") for n in ("gate", "predecessor_gate", "prev"))
    # Each plane is [rank, code] by itself: rows (2, 1, 3) sum to a valid [3R, C] projection yet would bind a value
    # row as a predecessor row.
    for plane, label in ((gate, "gate"), (predecessor, "predecessor_gate"), (value, "prev")):
        if tuple(plane.shape) != (rank, code):
            raise ValueError(f"DSpine bridge: {label}.weight is {tuple(plane.shape)}, not [rank {rank}, code {code}]")
    codebook = tensor(prefix + "codebook")
    if tuple(codebook.shape) != (vocab, code):
        raise ValueError(f"DSpine bridge: the codebook is {tuple(codebook.shape)}, not [vocab {vocab}, code {code}]")
    _direct(model, f"{COMPONENT}/bridge/projection", torch.cat([gate, predecessor, value], 0),
            "DSpine bridge projection: gate, predecessor_gate, prev", (f"{COMPONENT}/bridge/code_input",), store)
    builder.add(f"{COMPONENT}/bridge/gate_bias", store, prefix + "gate.bias", (rank,))
    early = tensor(prefix + "early_read_weights")
    writes = tensor(prefix + "feature_write_weights")
    if tuple(early.shape) != (layers - 1, code, h) or tuple(writes.shape) != (layers, h, rank):
        raise ValueError("DSpine bridge: the read and write stacks do not match the layers")
    for layer in range(layers):
        p = f"{COMPONENT}/bridge/layers/{layer}/"
        if layer + 1 < layers:
            builder.add(p + "read", store, prefix + "early_read_weights", (code, h), source_shape=tuple(early.shape),
                        offset=layer * code * h, inputs=(p + "read_input",))
        else:
            builder.add(p + "read", store, prefix + "read_weight", (code, h), inputs=(p + "read_input",))
        builder.add(p + "write", store, prefix + "feature_write_weights", (h, rank), source_shape=tuple(writes.shape),
                    offset=layer * h * rank, inputs=(p + "message",))
    _direct(model, f"{COMPONENT}/bridge/head_write", writes[layers - 1].T.contiguous(),
            "DSpine head write: the last layer's write, transposed", (), store)
    _direct(model, f"{COMPONENT}/bridge/sender_table",
            sender_table(codebook, predecessor, value, float(bridge["bridge_eps"])),
            "DSpine sender table: bf16(codes(codebook)) @ [predecessor_gate; prev]^T (FP64)", (), store)
    return model
