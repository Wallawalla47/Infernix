"""Official representation recipes built from the same public conversion functions."""

from __future__ import annotations

from . import muse_glimmer, muse_glimmer_assistant, muse_glimmer_nvfp4, muse_glimmer_vision
from .methods import (
    cast_direct,
    cast_exact,
    fp8_row_maxabs,
    grouped_absmax,
    grouped_mse,
    import_encoded,
    nvfp4_mse,
)

Q2 = "q2_g64_fp16"
Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
Q6 = "q6_g64_fp16"
Q8 = "q8_g32_fp16"
FP8 = "fp8_e4m3fn_row_bf16"


def _assign(recipe, name, format, *, source=None, method=grouped_absmax):
    method = method if format in (Q2, Q4, Q5, Q6, Q8) else cast_direct
    recipe.assign(name, format=format, method=method, source=source)


_DRAFT_BF16 = (
    "/moe/router",
    "/moe/shared_score",
    "/attention_conv/kernel_projection",
    "/mlp_conv/kernel_projection",
    "/candidate_selector/hidden_projection",
)


def _optional(model, recipe, *, method=grouped_absmax, vision=True):
    """The vision tower's grouped formats (``vision=False``: its stored values) and the drafters' Q8."""
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if name.startswith("vision/"):
            if not vision:
                continue
            if name == "vision/patch_embedding":
                format = Q6
            elif name.startswith("vision/merger/"):
                format = Q8
            elif name.endswith(
                ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
            ):
                format = Q4
            else:
                format = Q5
            _assign(recipe, name, format, method=method)
        elif name.startswith(("mtp/", "dflash/", "dflash2/")):
            if name.endswith(_DRAFT_BF16):
                continue
            _assign(recipe, name, Q8, method=method)
    _share_draft_context(model, recipe)


def _dflash_drafters(model, recipe, *, method=grouped_absmax):
    """DFlash/DFlash2 drafters as NInfer's official Qwen3.8-27B artifact stores its DFlash2: every
    projection ``q8_g32_fp16`` except the dynamic-convolution kernel projections and the selector's
    hidden projection, which stay BF16 with the norms, base kernels and codebooks; the context K/V
    roles share the query block's K/V words. A drafter only proposes tokens the model verifies, so
    its precision changes acceptance, never output."""
    for name, parameter in model.parameters.items():
        if parameter.projection and name.startswith(("dflash/", "dflash2/")) and not name.endswith(_DRAFT_BF16):
            _assign(recipe, name, Q8, method=method)
    _share_draft_context(model, recipe)


def _share_draft_context(model, recipe):
    for backend in ("dflash", "dflash2"):
        if backend not in model.components or backend in model.grafted:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _dflash2_nvfp4_gate_up(model, recipe):
    """Store each DFlash2 layer's MLP gate/up parent as NVFP4 with 16-bit activations (a grafted
    drafter keeps its stored form)."""
    if "dflash2" not in model.components or "dflash2" in model.grafted:
        return
    layers = model.components["dflash2"]["config"]["num_hidden_layers"]
    for layer in range(layers):
        recipe.assign(
            [f"dflash2/layers/{layer}/mlp/gate", f"dflash2/layers/{layer}/mlp/up"],
            format="nvfp4",
            method=nvfp4_mse,
            activation_policy="A16Only",
        )


def _dflash2_nvfp4_mlp(model, recipe):
    """Store each DFlash2 layer's whole MLP (gate/up parent and down) as NVFP4 with 16-bit activations (``nvfp4_mse``),
    as Inkling 2 Mini's recommended companion stores it (a grafted drafter keeps its stored form)."""
    if "dflash2" not in model.components or "dflash2" in model.grafted:
        return
    _dflash2_nvfp4_gate_up(model, recipe)
    layers = model.components["dflash2"]["config"]["num_hidden_layers"]
    recipe.assign([f"dflash2/layers/{layer}/mlp/down" for layer in range(layers)], format="nvfp4", method=nvfp4_mse,
                  activation_policy="A16Only")


def _dense_groupwise(model, recipe, vocabulary, gate_up=Q4, *, method=grouped_absmax):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe, method=method)
    _assign(recipe, "text/token_embedding", vocabulary, method=method)
    _assign(recipe, "text/output_head", vocabulary, method=method)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        if name.endswith(("/mlp/gate", "/mlp/up")):
            format = gate_up
        elif name.endswith(
            (
                "/attention/query",
                "/attention/key",
                "/gdn/query",
                "/gdn/key",
            )
        ):
            format = Q4
        else:
            format = Q5
        _assign(recipe, name, format, method=method)


def qwen3_6_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q6)


def qwen3_8_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q8)


def qwen3_8_27b_q6(model, recipe, sources):
    _dense_groupwise(model, recipe, Q8, gate_up=Q6)


def qwen3_5_gguf_q8_0(model, recipe, sources):
    """A llama.cpp Q8_0 GGUF of a Qwen3.5 dense model, bit-exact (``tools.convert --gguf``,
    ``qwen3_5_gguf``): every Q8_0 matrix, the token embedding and the head included, as the
    identical ``q8_g32_fp16`` words, and every other tensor as its exact BF16 or FP32 value, the GDN
    gating projections as separate BF16 parents as the official recipes keep them. llama.cpp runs
    the same weights from the GGUF, so a comparison of the two engines compares their arithmetic."""

    if "num_experts" in model.config:
        raise ValueError("this recipe requires Qwen3.5 Dense mathematics")
    for name, parameter in model.parameters.items():
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        if not (parameter.projection or name == "text/token_embedding"):
            continue
        try:
            stored = parameter.source.read_encoded(0, 1).format
        except (TypeError, ValueError):  # no encoded rows (None, or a checkpoint's BF16 matrix)
            stored = None
        if stored != Q8:
            raise ValueError(f"{name}: this recipe stores the Q8_0 matrices of a GGUF import (tools.convert --gguf)")
        recipe.assign(name, format=Q8, method=import_encoded)


def qwen3_6_35b_a3b(model, recipe, sources):
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name:
            layer = int(name.split("/")[2])
            format = (
                (Q6 if layer in (34, 38, 39) else Q5) if name.endswith("/down") else Q4
            )
        else:
            format = Q8
        _assign(recipe, name, format)


def qwen3_6_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        layer = int(name.split("/")[2])
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        direct = (
            ("/attention/" in name and not name.endswith("/output") and layer < 24)
            or (name.endswith("/attention/output") and layer in (3, 7))
            or (name.endswith("/gdn/output") and layer == 4)
        )
        if direct:
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=import_encoded,
            source=model.source(name, quantized, "nvfp4"),
            activation_policy="AllowA4",
        )


def qwen3_8_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        format = "nvfp4" if "/mlp/" in name and layer < 56 else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


# The MTP stem NVIDIA's Qwen3.8-27B-NVFP4-QAD export omits; its MTP decoder layer is byte for byte the
# one nvidia/Qwen3.8-27B-NVFP4 carries, so that checkpoint's stem completes it (``--source mtp=PATH``).
_MTP_STEM = {
    "mtp/input_projection": "mtp.fc.weight",
    "mtp/embedding_norm": "mtp.pre_fc_norm_embedding.weight",
    "mtp/hidden_norm": "mtp.pre_fc_norm_hidden.weight",
    "mtp/final_norm": "mtp.norm.weight",
}


def _stored_modelopt_format(model, name, store) -> str:
    """A text projection's stored ModelOpt encoding: ``nvfp4`` (E2M1 codes, E4M3 block scales, FP32 global
    and input scales) or per-tensor FP8 (``fp8_e4m3fn_row_bf16``), read from its first row."""
    try:
        stored = model.source(name, store).read_encoded(0, 1).format
    except (TypeError, ValueError):  # no encoded rows: an unquantized matrix
        stored = None
    if stored not in ("nvfp4", FP8):
        raise ValueError(f"{name}: expected a ModelOpt NVFP4 or per-tensor FP8 matrix, not {stored or 'values'}")
    return stored


def qwen3_8_27b_nvfp4_nvidia(model, recipe, sources):
    """NVIDIA's ModelOpt mixed NVFP4/FP8 Qwen3.8-27B exports: nvidia/Qwen3.8-27B-NVFP4 (AutoQuant: every
    text MLP projection NVFP4, attention and GDN projections per-tensor FP8) and
    nvidia/Qwen3.8-27B-NVFP4-QAD (also the GDN projections of 38 of its 48 GDN layers NVFP4). Each text
    projection keeps its stored encoding (``import_encoded``): NVFP4 codes and block scales with the
    rounded reciprocal of ``weight_scale_2`` as the divisor and of ``input_scale`` as the A4 divisor
    (``AllowA4``); FP8 codes with the per-tensor scale rounded to BF16 in every row (``AllowA8``). The
    source output head is NVFP4, but NInfer registers the vocabulary projection only for Q8, Q6 and FP8, so
    it is dequantised and re-quantised to Q8 (``grouped_absmax``, A16): on the QAD's quick perplexity corpus
    0.0026 nats/token closer to the exact head than row-scaled FP8, for 0.5 % of NInfer's decode
    (2026-11-19). An MTP stem the checkpoint lacks comes from ``--source mtp``
    (``_MTP_STEM``). The DFlash2 drafter's MLP gate/up is quantized to NVFP4 (A16), the rest of the
    drafter to Q8; a grafted one keeps its stored form."""
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _dflash2_nvfp4_gate_up(model, recipe)
    quantized = sources["quantized"]
    if "mtp" in model.components and not sources["base"].has(_MTP_STEM["mtp/input_projection"]):
        for name in _MTP_STEM:
            recipe.assign(name, source=model.source(name, sources["mtp"]))
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        if name == "text/output_head":
            recipe.assign(
                name,
                format=Q8,
                method=grouped_absmax,
                source=source,
                activation_policy="A16Only",
            )
            continue
        format = _stored_modelopt_format(model, name, quantized)
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def qwen3_8_27b_nvfp4_nvidia_exact(model, recipe, sources):
    """NVIDIA's ModelOpt mixed NVFP4/FP8 Qwen3.8-27B exports (nvidia/Qwen3.8-27B-NVFP4-QAD, and the same
    layout of nvidia/Qwen3.8-27B-NVFP4), bit-exact: every weight NVIDIA stores keeps its words and FP32 scales.

    - NVFP4 text projections and the output head: ``nvfp4_mul`` in ``block_scale_k16_m128x4_v1`` (E2M1 codes,
      E4M3 block scales, ``weight_scale_2`` as the multiplier). The projections are ``AllowA4`` with the
      matrix's ``input_scale`` as the activation scale (NVIDIA's W4A4: the engine encodes with fl32(1 / s) and
      scales the products by fl32(s * weight_scale_2), as vLLM does); the head is ``A16Only``.
    - Per-tensor FP8 projections: ``fp8_e4m3fn_row_f32`` (``weight_scale`` in every row), ``AllowA8`` with the
      static ``input_scale`` (NVIDIA's W8A8).
    - Every BF16 tensor keeps its value (token embedding, GDN a/b, norms, convolutions, the vision tower), and
      ``A_log`` and ``dt_bias`` widen exactly to FP32.
    - Only drafters are re-quantized, as the exact Flash-Next recipes do: the MTP layer (Q8 projections; a
      stem the checkpoint lacks from ``--source mtp``, ``_MTP_STEM``), the proposal head, and a converted
      DFlash2 (``_dflash2_nvfp4_gate_up`` and Q8); a grafted drafter keeps its stored form.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe, vision=False)
    _dflash2_nvfp4_gate_up(model, recipe)
    quantized = sources["quantized"]
    if "mtp" in model.components and not sources["base"].has(_MTP_STEM["mtp/input_projection"]):
        for name in _MTP_STEM:
            recipe.assign(name, source=model.source(name, sources["mtp"]))
    for name, parameter in model.parameters.items():
        if not name.startswith("text/"):
            continue
        source = model.source(name, quantized)
        if (
            name == "text/token_embedding"
            or not parameter.projection
            or name.endswith(("/gdn/a_projection", "/gdn/b_projection"))
        ):
            # Kept values: a source that would round (an FP32 tensor BF16 cannot hold) fails the conversion.
            recipe.assign(name, source=source, method=cast_exact)
            continue
        stored = _stored_modelopt_format(model, name, quantized)
        if name == "text/output_head" and stored != "nvfp4":
            raise ValueError("text/output_head: this recipe imports NVIDIA's NVFP4 head (the engine registers it)")
        if stored == "nvfp4":
            recipe.assign(
                name,
                format="nvfp4_mul",
                layout="block_scale_k16_m128x4_v1",
                method=import_encoded,
                source=model.source(name, quantized, "nvfp4_mul"),
                activation_policy="A16Only" if name == "text/output_head" else "AllowA4",
            )
        else:
            recipe.assign(
                name,
                format=FP8_F32,
                method=import_encoded,
                source=model.source(name, quantized, FP8_F32),
                activation_policy="AllowA8",
            )


def qwen3_8_27b_nvfp4_orcarouter(model, recipe, sources):
    """orcarouter/Qwen3.8-27B-Uncensored-NVFP4 (GPTQ compressed-tensors)
    layout: MLP projections of layers 0..55 are NVFP4 packed; the last eight
    layers' MLP projections and every attention/GDN projection are per-row
    FP8; the embedding and output head remain BF16 and are re-quantised."""
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    recipe.assign("text/output_head", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if (
            not name.startswith("text/layers/")
            or not parameter.projection
        ):
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.assign(name, source=model.source(name, quantized))
            continue
        layer = int(name.split("/")[2])
        format = "nvfp4" if ("/mlp/" in name and layer < 56) else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


FP8_F32 = "fp8_e4m3fn_row_f32"
_MODELOPT_FP8_ROLES = (
    "/gdn/query", "/gdn/key", "/gdn/value", "/gdn/z", "/gdn/output",
    "/attention/query", "/attention/gate", "/attention/key", "/attention/value", "/attention/output",
)


def _modelopt_mixed_algorithms(store) -> set[str]:
    """The per-layer algorithms of a ModelOpt ``MIXED_PRECISION`` export's ``quantization_config``."""

    config = store.config.get("quantization_config")
    if not isinstance(config, dict) or config.get("quant_method") != "modelopt":
        raise ValueError("this recipe converts a ModelOpt export (quantization_config.quant_method modelopt)")
    if config.get("quant_algo") != "MIXED_PRECISION" or not isinstance(config.get("quantized_layers"), dict):
        raise ValueError("this recipe converts a ModelOpt MIXED_PRECISION export with quantized_layers")
    return {layer.get("quant_algo") for layer in config["quantized_layers"].values()}


def qwen3_5_moe_nvfp4_modelopt(model, recipe, sources):
    """A ModelOpt ``MIXED_PRECISION`` export of a Qwen3.5 MoE model (Ornith-1.5-122B-NVFP4, design
    docs/maintainer/qwen3_5-122b-offload-design.md §6, and dealignai's Ornith-1.5-122B-UNCENSORED-NVFP4),
    bit-exact except for the MTP drafter:

    - Routed experts (weight-only ``W4A16_NVFP4``): exact ``nvfp4_mul`` banks in
      ``nvfp4_expert_rg16_v1`` (codes, E4M3 block scales and the FP32 ``weight_scale_2`` multipliers
      as stored), run with the canonical W4A16 arithmetic; the engine keeps them in host memory
      behind its VRAM expert cache.
    - Shared experts: ``W4A16_NVFP4`` ones become one-record banks of the same layout, run as a resident
      job of the routed-expert kernels; FP8 ones (``FP8_PER_CHANNEL_PER_TOKEN``) dense
      ``fp8_e4m3fn_row_f32`` gate/up and down projections, run beside the routed experts.
    - ``lm_head``: ``W4A16_NVFP4`` as exact ``nvfp4_mul`` in ``nvfp4_rg16_v1``, or FP8 per row as
      ``fp8_e4m3fn_row_f32``; FP32 logits either way.
    - Attention and GDN projections: exact ``fp8_e4m3fn_row_f32`` (per-tensor ``FP8``: every row holds
      its matrix's FP32 ``weight_scale``; ``FP8_PER_CHANNEL_PER_TOKEN``: each row its own), ``AllowA8``:
      8-bit activations in prefill, 16-bit in decode on the exact route. A matrix with a static
      ``input_scale`` gives the Use that FP32 scale as its ``activation_input_scale``; a per-channel one
      has none, and its activations take one scale per column at run time, as the checkpoint's
      ``FP8_PER_CHANNEL_PER_TOKEN`` specifies. The FP8 shared experts and head are ``A16Only``, as the
      NVFP4 ones are.
    - Every BF16 tensor (router, shared-expert gate, GDN a/b, norms, convolution, ``A_log`` and
      ``dt_bias`` widened exactly to FP32, embedding, vision) keeps its value.
    - The MTP layer (BF16, or FP8 per row with block-FP8 ``FP8_PB_WO`` routed experts, read as their
      exact values) is re-quantized as Qwen3.8-Flash-Next's drafter: ``q8_g32_fp16`` dense,
      ``q4_g64_fp16`` (MSE group scales) routed experts, BF16 router and shared-expert gate. It only
      proposes tokens the model verifies, so its precision changes acceptance, never output.
    - A selected DFlash2 (or DFlash) drafter, ``--source dflash2=PATH`` (Ornith's
      incoai/Ornith-1.5-122B-DFlash2), as the official 27B artifact's (``_dflash_drafters``).
    """

    from .expert_banks import ExpertBankSource, import_expert_bank

    if "num_experts" not in model.config:
        raise ValueError("this recipe requires Qwen3.5 MoE mathematics")
    base = sources["base"]
    unexpected = _modelopt_mixed_algorithms(base) - {"FP8", "FP8_PER_CHANNEL_PER_TOKEN", "FP8_PB_WO", "W4A16_NVFP4"}
    if unexpected:
        raise ValueError(
            f"this recipe imports FP8, FP8_PER_CHANNEL_PER_TOKEN, FP8_PB_WO and W4A16_NVFP4 layers only, "
            f"not {sorted(unexpected)}")
    banks = [
        name for name in model.parameters
        if name.startswith("text/layers/") and name.endswith(("/moe/experts", "/moe/shared_expert"))
    ]
    if not any(name.endswith("/moe/experts") for name in banks):
        raise ValueError("this recipe imports per-expert ModelOpt NVFP4 routed experts")
    for name in banks:
        source = model.parameters[name].source
        if not isinstance(source, ExpertBankSource) or source.packed or not source.weight_only:
            raise ValueError(f"{name}: expected weight-only ModelOpt NVFP4 experts (no input_scale)")
        recipe.assign(
            name,
            format="nvfp4_mul",
            layout="nvfp4_expert_rg16_v1",
            method=import_expert_bank,
            activation_policy="A16Only",
        )
        recipe.group(name, shape=model.parameters[name].shape)
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(_MODELOPT_FP8_ROLES + _MODELOPT_FP8_SHARED):
            recipe.assign(
                name,
                format=FP8_F32,
                method=import_encoded,
                source=model.source(name, base, FP8_F32),
                activation_policy=modelopt_fp8_activation_policy(name),
            )
    head = model.source("text/output_head", base, FP8_F32 if _fp8_matrix(base, "lm_head.weight") else "nvfp4_mul")
    if _fp8_matrix(base, "lm_head.weight"):
        recipe.assign("text/output_head", format=FP8_F32, method=import_encoded, source=head,
                      activation_policy="A16Only")
    else:
        recipe.assign("text/output_head", format="nvfp4_mul", layout="nvfp4_rg16_v1", method=import_encoded,
                      source=head, activation_policy="A16Only")
    _flash_next_drafter(model, recipe)
    _dflash_drafters(model, recipe)


# An FP8 shared expert's dense projections (dealignai's Ornith-1.5-122B-UNCENSORED-NVFP4).
_MODELOPT_FP8_SHARED = ("/moe/shared/gate", "/moe/shared/up", "/moe/shared/down")


def modelopt_fp8_activation_policy(name: str) -> str | None:
    """The activation policy the ModelOpt recipe gives every Use of this parameter (None: another recipe's
    parameter): static or per-token FP8 activations for the routed attention and dense projections, 16-bit for the
    shared experts and the head. The verifier derives its obligations from this, not from the artifact's own Uses."""
    if name.startswith("text/layers/") and name.endswith(_MODELOPT_FP8_ROLES + _MODELOPT_FP8_SHARED):
        return "A16Only" if name.endswith(_MODELOPT_FP8_SHARED) else "AllowA8"
    if name == "text/output_head":
        return "A16Only"
    return None


def _fp8_matrix(store, name: str) -> bool:
    return store.has(name) and store.describe(name).dtype == "F8_E4M3"


def _flash_next_drafter(model, recipe, experts=Q4):
    """The MTP drafter of both Qwen3.8-Flash-Next recipes. It only proposes tokens that the main
    model verifies, so its precision changes acceptance, never output (design §11.2). Its
    projections are ``q8_g32_fp16`` except the router and shared-expert gate (BF16, as NVIDIA stores
    them), and its 512 routed experts, block-FP8 in NVIDIA's checkpoint, ``q4_g64_fp16`` with
    MSE-chosen group scales (1.34 GB, all VRAM-resident; Strata keeps them at 2.25 bits), or
    ``experts`` (``q2_g64_fp16``: 0.71 GB, the 0.63 GB difference going to expert-cache frames)."""
    for name, parameter in model.parameters.items():
        if not name.startswith("mtp/") or not parameter.projection:
            continue
        if name.endswith(("/moe/router", "/moe/shared_score")):
            continue
        if "/moe/experts/" in name:
            _assign(recipe, name, experts, method=grouped_mse)
        else:
            _assign(recipe, name, Q8)


def qwen3_8_flash_next_nvfp4(model, recipe, sources):
    """Recipe A of Qwen3.8-Flash-Next (design §6.1): the main model and the vision tower bit-exact to
    NVIDIA's checkpoint. Every NVIDIA-quantized tensor keeps its codes and scales (the routed
    experts become exact ``nvfp4_mul`` banks in ``nvfp4_expert_rg16_v1`` with each matrix's own
    ModelOpt input scale; the FP8 n-gram table is written to its own volume) and every BF16 or FP32
    tensor keeps its dtype. Only the MTP drafter is re-quantized (``_flash_next_drafter``)."""
    from .expert_banks import import_expert_bank, weight_only_bank
    from .qwen4 import Fp8ExpertBankSource, is_qwen4_artifact

    # Qwen3.8-Flash-Next's mathematics, also Qwen4-35B-A3B's (Qwen4MoeForCausalLM: its recipes build on this one).
    if not is_qwen4_artifact(model.config):
        raise ValueError("this official recipe requires Qwen4 mathematics")
    if any(name.endswith("/moe/shared_expert") for name in model.parameters):
        raise ValueError("NVFP4 shared experts take the NVFP4-QAD recipe (qwen3_8_flash_next_nvfp4_qad)")
    for name, parameter in model.parameters.items():
        if name.startswith("text/layers/") and name.endswith("/moe/experts"):
            if weight_only_bank(parameter.source):
                raise ValueError(f"{name}: weight-only experts take recipe C (qwen3_8_flash_next_nvfp4_orcarouter)")
            if isinstance(parameter.source, Fp8ExpertBankSource):
                raise ValueError(f"{name}: block-FP8 experts take the FP8 recipe (qwen3_8_flash_next_fp8)")
            recipe.assign(
                name,
                format="nvfp4_mul",
                layout="nvfp4_expert_rg16_v1",
                method=import_expert_bank,
                activation_policy="AllowA4",
            )
            recipe.group(name, shape=parameter.shape)
    _flash_next_drafter(model, recipe)


def qwen3_8_flash_next_nvfp4_dense8(model, recipe, sources):
    """Recipe B of Qwen3.8-Flash-Next (design §6.1): recipe A, plus the dense projection classes
    that dominate per-token weight reads in ``q8_g32_fp16`` (W8A16): the GDN q/k/v/z and output
    projections, the QSA output projection, the shared experts, the hyper-connection mixers, the
    PLE projections and ``lm_head``. ``q8_g32_fp16`` is used for every class rather than FP8 rows: a
    32-element group scale and an 8-bit integer give far finer resolution at 1.06 bytes per weight.
    The router, shared-expert gate, GDN a/b, the QSA query/gate/key/value/indexer group and the
    embedding stay as recipe A has them, and so does the drafter."""

    qwen3_8_flash_next_nvfp4(model, recipe, sources)
    _flash_next_dense8(model, recipe)


def _flash_next_dense8(model, recipe):
    """Recipe B's dense projection classes in ``q8_g32_fp16`` (W8A16)."""

    dense8 = (
        "/attn_hc/down", "/attn_hc/inject", "/attn_hc/up",
        "/mlp_hc/down", "/mlp_hc/inject", "/mlp_hc/up",
        "/gdn/query", "/gdn/key", "/gdn/value", "/gdn/z", "/gdn/output",
        "/attention/output",
        "/moe/shared/gate", "/moe/shared/up", "/moe/shared/down",
        "/ple/key_projection", "/ple/value_projection",
    )
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(dense8):
            _assign(recipe, name, Q8)
    for name in ("text/final_mixer/down", "text/final_mixer/up", "text/output_head"):
        _assign(recipe, name, Q8)


def qwen3_8_flash_next_fp8(model, recipe, sources):
    """Qwen3.8-Flash-Next's official FP8 checkpoint (docs/maintainer/qwen3_8-flash-next-design.md §19.3.25): Qwen's official
    FP8 checkpoint bit-exact. The routed experts keep their E4M3FN codes and BF16 128 x 128 tile scales
    (``fp8_e4m3fn_b128`` in ``fp8_expert_b128_v1``, run W8A16 with exact arithmetic); every BF16 or
    FP32 tensor keeps its dtype; the n-gram table is the FP8 volume recipes A-C write. Only the MTP
    drafter is re-quantized (``_flash_next_drafter``), its routed experts in ``q2_g64_fp16``: the
    0.63 GB saved against ``q4_g64_fp16`` goes to expert-cache frames."""

    from .qwen4 import Fp8ExpertBankSource, import_fp8_expert_bank

    if model.config.get("architectures") != ["Qwen4ExpForCausalLM"]:
        raise ValueError("this official recipe requires Qwen4 mathematics")
    banks = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/experts")]
    if not banks or not all(isinstance(model.parameters[name].source, Fp8ExpertBankSource) for name in banks):
        raise ValueError("the FP8 recipe imports Qwen's block-FP8 experts (Qwen/Qwen3.8-Flash-Next-FP8)")
    for name in banks:
        recipe.assign(name, format="fp8_e4m3fn_b128", layout="fp8_expert_b128_v1", method=import_fp8_expert_bank,
                      activation_policy="A16Only")
        recipe.group(name, shape=model.parameters[name].shape)
    _flash_next_drafter(model, recipe, experts=Q2)


def qwen3_8_flash_next_nvfp4_orcarouter(model, recipe, sources):
    """Recipe C of Qwen3.8-Flash-Next (design §6.1): orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4,
    a weight-only compressed-tensors export of the abliterated model, served with BF16 activations.

    Bit-exact where the checkpoint is quantized: the routed experts' NVFP4 codes and block scales (a
    W4A16 bank, design §16.2.1: the global scale stored as its FP32 reciprocal, no activation scales)
    and the row-scaled FP8 GDN, QSA and shared-expert projections (W8A16). Its BF16 classes follow
    recipe B: the hyper-connection mixers, the PLE projections and ``lm_head`` in ``q8_g32_fp16``;
    the router, shared-expert gate, GDN a/b, QSA indexer, embedding and vision tower stay BF16. The
    n-gram table is quantized per tensor (qwen4.NgramTable), which reproduces NVIDIA's FP8 table
    of the same base model word for word. The drafter is recipe A's, from the checkpoint's BF16 MTP.

    The QSA query/gate/key/value projections (FP8) and the indexer (BF16) form two parents, which the
    model runs as two projections."""

    from .expert_banks import import_expert_bank, weight_only_bank

    if model.config.get("architectures") != ["Qwen4ExpForCausalLM"]:
        raise ValueError("this official recipe requires Qwen4 mathematics")
    banks = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/experts")]
    if not banks or not all(weight_only_bank(model.parameters[name].source) for name in banks):
        raise ValueError("recipe C imports weight-only compressed-tensors experts (W4A16 banks)")
    base = sources["base"]
    fp8 = (
        "/gdn/query", "/gdn/key", "/gdn/value", "/gdn/z", "/gdn/output",
        "/attention/query", "/attention/gate", "/attention/key", "/attention/value", "/attention/output",
        "/moe/shared/gate", "/moe/shared/up", "/moe/shared/down",
    )
    dense8 = (
        "/attn_hc/down", "/attn_hc/inject", "/attn_hc/up",
        "/mlp_hc/down", "/mlp_hc/inject", "/mlp_hc/up",
        "/ple/key_projection", "/ple/value_projection",
    )
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/"):
            continue
        if name.endswith("/moe/experts"):
            recipe.assign(
                name,
                format="nvfp4_mul",
                layout="nvfp4_expert_rg16_v1",
                method=import_expert_bank,
                activation_policy="A16Only",
            )
            recipe.group(name, shape=parameter.shape)
        elif name.endswith(fp8):
            recipe.assign(
                name,
                format=FP8,
                method=import_encoded,
                source=model.source(name, base, FP8),
                activation_policy="A16Only",
            )
        elif name.endswith(dense8):
            _assign(recipe, name, Q8)
    for name in ("text/final_mixer/down", "text/final_mixer/up", "text/output_head"):
        _assign(recipe, name, Q8)
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind == "full_attention":
            p = f"text/layers/{layer}/attention/"
            recipe.group([p + "query", p + "gate", p + "key", p + "value"])
            recipe.group([p + "index_query", p + "index_key"])
    _flash_next_drafter(model, recipe)


MXFP8 = "fp8_e4m3fn_g32_e8m0"


def qwen3_8_flash_next_fp4_local(model, recipe, sources):
    """nvidia/Qwen3.8-Flash-Next-FP4-Local (design §6.1.2): NVIDIA's quantization-aware-distilled
    checkpoint, bit-exact, run by default in the arithmetic NVIDIA serves it with: 16-bit activations
    everywhere.

    - The routed experts keep their NVFP4 codes, their block scales (stored in the checkpoint in the
      lossless NVFP4-CSF encoding, restored exactly) and their FP32 multipliers as ``nvfp4_mul``
      banks in ``nvfp4_expert_rg16_v1``, with their calibrated FP32 activation scales. Their Use
      permits 4-bit activations, and the text config's ``expert_a4_activations: optional`` makes the
      16-bit arithmetic (design §16.2.1) the default: the engine runs 4-bit expert activations
      (§16.2) only with ``--expert-a4-activations``.
    - The MXFP8 GDN q/k/v/z and output, QSA query/gate/key/value, indexer and output and
      shared-expert projections keep their E4M3FN codes and UE8M0 group scales
      (``fp8_e4m3fn_g32_e8m0``, W8A16).
    - The GDN a/b projections (MXFP8, a parameter of their own) and the vision attention become
      their exact BF16 values.
    - The vision MLPs and merger (weight-only NVFP4) keep their words as dense ``nvfp4_mul``
      matrices in ``nvfp4_rg16_v1`` (``_fp4_local_vision``), run with the canonical W4A16
      arithmetic, so no main-model or vision weight is rounded.
    - Every BF16 or FP32 tensor keeps its dtype; the NVFP4 n-gram table is written verbatim to its
      own volume with its FP32 multiplier.
    - The MTP drafter is re-quantized as recipes A-C build it (``_flash_next_drafter``) from its
      weight-only NVFP4 experts' exact values and its BF16 dense projections.

    The QSA query/gate/key/value and indexer projections form one MXFP8 parent [13952, 2560], which
    the model runs as one projection (the builder's grouping, as recipe A's).

    The published conversion also passes ``--proposal --screen-heads``: the proposal head, then the
    2-bit screens of the LM head and the proposal head (tools/convert/screen.py, 273 MB), extra objects
    after every other, so the tensors this recipe assigns keep their bytes."""

    from .expert_banks import ExpertBankSource, import_expert_bank, weight_only_bank

    if model.config.get("architectures") != ["Qwen4ExpForCausalLM"]:
        raise ValueError("this official recipe requires Qwen4 mathematics")
    banks = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/experts")]
    if not banks or not all(
        isinstance(model.parameters[name].source, ExpertBankSource) and not weight_only_bank(model.parameters[name].source)
        for name in banks
    ):
        raise ValueError("the FP4-Local recipe imports ModelOpt NVFP4 experts (nvidia/Qwen3.8-Flash-Next-FP4-Local)")
    if model.config["ngram_table"]["format"] != "nvfp4":
        raise ValueError("the FP4-Local recipe binds the checkpoint's own NVFP4 n-gram table")
    base = sources["base"]
    mxfp8 = (
        "/gdn/query", "/gdn/key", "/gdn/value", "/gdn/z", "/gdn/output",
        "/attention/query", "/attention/gate", "/attention/key", "/attention/value",
        "/attention/index_query", "/attention/index_key", "/attention/output",
        "/moe/shared/gate", "/moe/shared/up", "/moe/shared/down",
    )
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/"):
            continue
        if name.endswith("/moe/experts"):
            recipe.assign(
                name,
                format="nvfp4_mul",
                layout="nvfp4_expert_rg16_v1",
                method=import_expert_bank,
                activation_policy="AllowA4",
            )
            recipe.group(name, shape=parameter.shape)
        elif name.endswith(mxfp8):
            recipe.assign(
                name,
                format=MXFP8,
                method=import_encoded,
                source=model.source(name, base, MXFP8),
                activation_policy="A16Only",
            )
    # The banks keep their activation scales and permit 4-bit activations; 16-bit is the default.
    model.config["expert_a4_activations"] = "optional"
    _fp4_local_vision(model, recipe, base)
    _flash_next_drafter(model, recipe)


# The MXFP8 dense projections of NVIDIA's Flash-Next checkpoints (FP4-Local, NVFP4-QAD): GDN q/k/v/z and output, the
# QSA query/gate/key/value, indexer and output. FP4-Local also stores its shared experts so; NVFP4-QAD stores them NVFP4.
_NVIDIA_MXFP8_ROLES = (
    "/gdn/query", "/gdn/key", "/gdn/value", "/gdn/z", "/gdn/output",
    "/attention/query", "/attention/gate", "/attention/key", "/attention/value",
    "/attention/index_query", "/attention/index_key", "/attention/output",
)


def qwen3_8_flash_next_nvfp4_qad(model, recipe, sources):
    """nvidia/Qwen3.8-Flash-Next-NVFP4-QAD (design §6.1.3): NVIDIA's quantization-aware-distilled mixed-precision
    checkpoint, bit-exact, run W4A4 as NVIDIA serves it (the owner's choice, 2026-11-17).

    - The routed experts keep their NVFP4 codes, plain E4M3 block scales and FP32 multipliers as ``nvfp4_mul`` banks in
      ``nvfp4_expert_rg16_v1`` with their FP32 activation scales, ``AllowA4``: W4A4 (design §16.2), as recipe A.
    - The shared experts, NVFP4 at the routed experts' geometry with their own activation scales, are one-record banks
      of the same layout (``moe/shared_expert``, the builder's), which the routed experts' call runs as its last job
      in the same exact W4A4 arithmetic (design §8.6).
    - The MXFP8 GDN, QSA and indexer projections keep their E4M3FN codes and UE8M0 group scales
      (``fp8_e4m3fn_g32_e8m0``, W8A16), FP4-Local's route; the GDN a/b projections become their exact BF16 values.
    - Every BF16 tensor (HC mixers, router, shared-expert gate, PLE projections, ``lm_head``, embedding, vision, norms)
      keeps its dtype; the FP8 n-gram table is recipe A's (bind its volume with ``--ngram-reuse``).
    - Only the MTP drafter is re-quantized (``_flash_next_drafter``; its block-FP8 experts as ``q4_g64_fp16``)."""

    from .expert_banks import ExpertBankSource, import_expert_bank

    if model.config.get("architectures") != ["Qwen4ExpForCausalLM"]:
        raise ValueError("this official recipe requires Qwen4 mathematics")
    banks = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/experts")]
    shared = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/shared_expert")]
    w4a4 = lambda name: isinstance(model.parameters[name].source, ExpertBankSource) and \
        not model.parameters[name].source.weight_only
    if not banks or len(shared) != len(banks) or not all(w4a4(name) for name in banks + shared):
        raise ValueError("the NVFP4-QAD recipe imports W4A4 ModelOpt NVFP4 routed and shared experts "
                         "(nvidia/Qwen3.8-Flash-Next-NVFP4-QAD)")
    if model.config["ngram_table"]["format"] != "fp8_e4m3fn":
        raise ValueError("the NVFP4-QAD recipe binds the checkpoint's FP8 n-gram table")
    base = sources["base"]
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/"):
            continue
        if name.endswith(("/moe/experts", "/moe/shared_expert")):
            recipe.assign(
                name,
                format="nvfp4_mul",
                layout="nvfp4_expert_rg16_v1",
                method=import_expert_bank,
                activation_policy="AllowA4",
            )
            recipe.group(name, shape=parameter.shape)
        elif name.endswith(_NVIDIA_MXFP8_ROLES):
            recipe.assign(
                name,
                format=MXFP8,
                method=import_encoded,
                source=model.source(name, base, MXFP8),
                activation_policy="A16Only",
            )
    _flash_next_drafter(model, recipe)


def qwen3_8_flash_next_nvfp4_qad_dense8(model, recipe, sources):
    """The NVFP4-QAD recipe plus recipe B's dense-byte saving where the checkpoint is still BF16: the hyper-connection
    mixers, the PLE key/value projections, the final mixer and ``lm_head`` in ``q8_g32_fp16`` (W8A16), as recipe C
    stores its BF16 classes. The NVFP4 experts and the MXFP8 projections (already 4 and 8 bits, and trained so) keep
    their words; the router, shared-expert gate, GDN a/b, embedding and vision stay as the exact recipe has them."""

    qwen3_8_flash_next_nvfp4_qad(model, recipe, sources)
    dense8 = (
        "/attn_hc/down", "/attn_hc/inject", "/attn_hc/up",
        "/mlp_hc/down", "/mlp_hc/inject", "/mlp_hc/up",
        "/ple/key_projection", "/ple/value_projection",
    )
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(dense8):
            _assign(recipe, name, Q8)
    for name in ("text/final_mixer/down", "text/final_mixer/up", "text/output_head"):
        _assign(recipe, name, Q8)


def qwen4_35b_a3b_bf16_to_nvfp4(model, recipe, sources):
    """Fit NVFP4 to BF16 experts. Take only the optional A4 input scales from the matching NVFP4 export."""
    from .expert_banks import calibrated_nvfp4_mse_expert_bank
    from .qwen4 import add_expert_calibration

    banks = _qwen4_bf16_banks(model)
    for bank in banks:
        recipe.add_parameter(add_expert_calibration(model, bank, sources["calibration"]))
        recipe.assign(bank.name, format="nvfp4_mul", layout="nvfp4_expert_rg16_v1",
                      method=calibrated_nvfp4_mse_expert_bank, activation_policy="AllowA4")
        recipe.group(bank.name, shape=bank.shape)
    model.config.update(expert_a4_activations="optional", dense_weights_default="dense8")
    _qwen4_35b_drafters(model, recipe)


def qwen4_35b_a3b_bf16_to_fp8(model, recipe, sources):
    """Fit 128 x 128 block FP8 experts to BF16. Keep dense weights exact by default."""
    from .expert_banks import fp8_mse_expert_bank

    for bank in _qwen4_bf16_banks(model):
        recipe.assign(bank.name, format="fp8_e4m3fn_b128", layout="fp8_expert_b128_v1",
                      method=fp8_mse_expert_bank, activation_policy="A16Only")
        recipe.group(bank.name, shape=bank.shape)
    _qwen4_35b_drafters(model, recipe)


def _qwen4_bf16_banks(model):
    from .expert_banks import FusedBf16Bank

    if model.config.get("architectures") != ["Qwen4MoeForCausalLM"]:
        raise ValueError("this recipe requires Qwen4MoeForCausalLM")
    banks = [p for p in model.parameters.values() if p.name.startswith("text/layers/") and p.name.endswith("/moe/experts")]
    if not banks or len(banks) != model.config["num_hidden_layers"] or not all(
            isinstance(bank.source, FusedBf16Bank) for bank in banks):
        raise ValueError("this recipe requires fused BF16 routed experts in every layer")
    return banks


def qwen4_35b_a3b_nvfp4(model, recipe, sources):
    """RadixArk/Qwen4-35B-A3B-NVFP4 (docs/maintainer/qwen4_35b_a3b-design.md §6.1), bit-exact: Qwen4-35B-A3B's
    routed experts in ModelOpt NVFP4 (post-training quantized, calibrated static input scales) imported as
    ``nvfp4_mul`` banks in ``nvfp4_expert_rg16_v1``, the FP8 n-gram table written to its own volume, and every BF16
    tensor kept in its dtype, as recipe A builds Qwen3.8-Flash-Next (the same mathematics at other widths). The banks
    keep their activation scales and permit 4-bit activations; ``expert_a4_activations: optional`` makes 16-bit
    expert activations the default (``--expert-a4-activations`` opts into the checkpoint's W4A4). NVIDIA's checkpoint and
    QUASAR's (quantization-aware training, a scale for each expert) take this recipe too. Only the drafters are
    re-quantized: the MTP drafter's fused BF16 experts as ``q4_g64_fp16``, and a bundled DFlash2 drafter
    (``--components ...,dflash2 --source dflash2=PATH``, RadixArk's
    Qwen4-35B-A3B-Dflash2) as Inkling 2 Mini's recommended companion stores its drafter: each layer's MLP (gate/up and
    down) NVFP4 at 16-bit activations (``_dflash2_nvfp4_mlp``), the other projections Q8 and the kernel projections,
    selector projection, norms and codebooks BF16 (``_dflash_drafters``). A drafter changes acceptance, never
    output."""

    qwen3_8_flash_next_nvfp4(model, recipe, sources)
    if model.config["ngram_table"]["format"] != "fp8_e4m3fn":
        raise ValueError("the Qwen4-35B-A3B NVFP4 recipe binds the checkpoint's FP8 n-gram table")
    model.config["expert_a4_activations"] = "optional"
    if "dflash2" in model.components:
        _dflash_drafters(model, recipe)
        _dflash2_nvfp4_mlp(model, recipe)


def qwen4_35b_a3b_nvfp4_dense8(model, recipe, sources):
    """The Qwen4-35B-A3B NVFP4 recipe plus recipe B's dense projection classes in ``q8_g32_fp16`` (W8A16): the GDN
    q/k/v/z and output projections, the QSA output projection, the shared experts, the hyper-connection mixers, the
    PLE projections, the final mixer and ``lm_head``. The router, shared-expert gate, GDN a/b, the QSA
    query/gate/key/value/indexer group (one parent with the selection-sensitive indexer) and the embedding stay BF16,
    and the experts and n-gram table keep their words."""

    qwen4_35b_a3b_nvfp4(model, recipe, sources)
    _flash_next_dense8(model, recipe)


def qwen4_35b_a3b_fp8(model, recipe, sources):
    """Qwen/Qwen4-35B-A3B-FP8 (docs/maintainer/qwen4_35b_a3b-design.md §6.1), Qwen's official FP8 checkpoint bit-exact,
    run with the routed experts offloaded (RAM, SSD and a VRAM expert cache, as the Flash-Next FP8 artifact: 32 GB of
    FP8 experts do not fit beside the model on a 32 GB card).

    - The routed experts keep their E4M3FN codes and 128 x 128 tile scales (``fp8_e4m3fn_b128`` in
      ``fp8_expert_b128_v1``, run W8A16 with exact arithmetic). The checkpoint stores the scales as F32 whose every
      value is a BF16 value; the import takes each as its BF16 word, the same value, and refuses any that is not.
    - Every BF16 tensor (GDN, QSA, indexer, shared expert, router, hyper-connections, PLE projections, final mixer,
      ``lm_head``, embedding, vision tower, norms) keeps its dtype; the FP8 n-gram table keeps its words in its volume.
    - Only the drafters are re-quantized, as in the RadixArk 35B artifacts: the MTP drafter's block-FP8 experts as
      ``q4_g64_fp16`` with MSE-chosen group scales and its projections ``q8_g32_fp16`` (``_flash_next_drafter``), and a
      bundled DFlash2 drafter (``--components ...,dflash2 --source dflash2=PATH``, RadixArk's Qwen4-35B-A3B-Dflash2)
      with each layer's MLP NVFP4 at 16-bit activations and its other projections Q8 (``_dflash_drafters``,
      ``_dflash2_nvfp4_mlp``). A drafter changes acceptance, never output."""

    from .qwen4 import Fp8ExpertBankSource, import_fp8_expert_bank

    if model.config.get("architectures") != ["Qwen4MoeForCausalLM"]:
        raise ValueError("this official recipe requires Qwen4-35B-A3B (Qwen4MoeForCausalLM)")
    banks = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/experts")]
    if not banks or not all(isinstance(model.parameters[name].source, Fp8ExpertBankSource) for name in banks):
        raise ValueError("the Qwen4-35B-A3B FP8 recipe imports Qwen's block-FP8 experts (Qwen/Qwen4-35B-A3B-FP8)")
    if model.config["ngram_table"]["format"] != "fp8_e4m3fn":
        raise ValueError("the Qwen4-35B-A3B FP8 recipe binds the checkpoint's FP8 n-gram table")
    for name in banks:
        recipe.assign(name, format="fp8_e4m3fn_b128", layout="fp8_expert_b128_v1", method=import_fp8_expert_bank,
                      activation_policy="A16Only")
        recipe.group(name, shape=model.parameters[name].shape)
    _qwen4_35b_drafters(model, recipe)


def _qwen4_35b_drafters(model, recipe):
    _flash_next_drafter(model, recipe)
    if "dflash2" in model.components:
        _dflash_drafters(model, recipe)
        _dflash2_nvfp4_mlp(model, recipe)


# FP4-Local's weight-only NVFP4 vision matrices: each layer's MLP and the merger.
_FP4_LOCAL_VISION_NVFP4 = ("/mlp/fc1", "/mlp/fc2", "/merger/fc1", "/merger/fc2")


def _fp4_local_vision(model, recipe, base):
    """FP4-Local's vision MLPs ([4304, 1152], [1152, 4304]) and merger ([4608, 4608], [2560, 4608]):
    NVIDIA's E2M1 codes, E4M3 block scales and FP32 ``weight_scale_2`` words as dense ``nvfp4_mul``
    matrices in ``nvfp4_rg16_v1``, run with 16-bit activations by the canonical W4A16 projection
    (rg16_linear), as the Qwen3.5-122B head. Each matrix is its own parent, so the artifact's other
    objects keep their order and bytes. Without the vision component this assigns nothing."""

    for name in model.parameters:
        if name.startswith("vision/") and name.endswith(_FP4_LOCAL_VISION_NVFP4):
            recipe.assign(
                name,
                format="nvfp4_mul",
                layout="nvfp4_rg16_v1",
                method=import_encoded,
                source=model.source(name, base, "nvfp4_mul"),
                activation_policy="A16Only",
            )


def qwen3_8_flash_next_gsq_rco_iq3s(model, recipe, sources):
    """ISTA-DASLab's GSQ-RCO IQ3_S GGUF of Qwen3.8-Flash-Next, bit-exact
    (docs/maintainer/qwen3_8-flash-next-design.md §19.3.25); the same recipe imports their IQ3_XXS (and
    ukisai's Swift-1.5 GSQ-RCO IQ3_XXS), whose routed experts add the IQ2_XXS and IQ2_XS gate/up formats
    (expert banks only: no dense route decodes them). Every GGUF block format is stored verbatim:
    dense matrices of the tiled formats (Q4_K, Q5_K, Q6_K, IQ4_XS) in ``ggml_tiles16_v1`` (the same
    blocks in 16-row tiles, so a tile's block is one contiguous run for the narrow kernels), the
    others and the token embedding (a row gather) in ``ggml_rows_v1``, each in its own per-tensor
    ggml format; the routed experts as ``ggml_expert_*_v1`` banks (gate/up format, the layout naming
    the down format), the one Q8_0 tensor as the identical ``q8_g32_fp16`` words, BF16 and FP32
    tensors in their dtype, and the zero-centred norms as the BF16 values llama.cpp shifted by one
    (qwen4_gguf checks every one is exact). The arithmetic is A16 everywhere. Only the MTP
    drafter, which the GGUF lacks, is built from Qwen's checkpoint and re-quantized as recipes A-C
    build it (``_flash_next_drafter``), its routed experts in ``q2_g64_fp16`` (Strata's 2.25-bit
    drafter precision): the drafter only proposes tokens, and against ``q4_g64_fp16`` experts MTP 4
    + n-gram 7 decoded 201.4-203.1 against 196.1-196.7 tok/s (2026-10-16), with 0.63 GB of VRAM more
    for expert-cache frames.
    """

    from tools.artifact.layouts import GGML_TILES16_FORMATS

    from .qwen4_gguf import GgmlExpertBank, import_ggml_expert_bank
    from .methods import import_ggml_rows

    if model.config.get("architectures") != ["Qwen4ExpForCausalLM"] or model.config.get("gdn_a") != "direct":
        raise ValueError("this recipe requires a Qwen4 model built from a GGUF (tools.convert --gguf)")
    for name, parameter in model.parameters.items():
        if not name.startswith("text/"):
            continue
        source = parameter.source
        if isinstance(source, GgmlExpertBank):
            recipe.assign(name, format=source.gate_up_format, layout=source.layout, method=import_ggml_expert_bank,
                          activation_policy="A16Only")
            recipe.group(name, shape=parameter.shape)
        elif source.read_encoded is not None:
            stored = source.read_encoded(0, 1).format
            if stored == Q8:
                recipe.assign(name, format=stored, method=import_encoded)
            elif stored in GGML_TILES16_FORMATS and name != "text/token_embedding":
                recipe.assign(name, format=stored, layout="ggml_tiles16_v1", method=import_ggml_rows)
            else:
                recipe.assign(name, format=stored, method=import_ggml_rows)
    _flash_next_drafter(model, recipe, experts=Q2)


def qwen3_8_flash_next_dflash2(model, recipe, sources):
    """A Qwen3.8-Flash-Next DFlash2 drafter as a companion artifact (``tools.convert --components
    dflash2``), quantized as NInfer's official Qwen3.8-27B artifact stores its DFlash2: every
    projection in ``q8_g32_fp16`` (absmax group scales; the context K/V roles share the query
    block's K/V words) except the dynamic-convolution kernel projections and the selector's hidden
    projection, which stay BF16 with the norms, base kernels and codebooks. The drafter only
    proposes tokens the main model verifies, so its precision changes acceptance, never output."""

    from .qwen4 import is_qwen4_artifact

    if set(model.components) != {"dflash2"} or not is_qwen4_artifact(model.config):
        raise ValueError("this recipe converts a Qwen4 DFlash2 companion (--components dflash2)")
    _optional(model, recipe)


def qwen4_35b_a3b_dflash2(model, recipe, sources):
    """A Qwen4-35B-A3B DFlash2 drafter as a companion artifact (``tools.convert --components dflash2``), in the
    formats of the drafter that the 35B artifacts bundle: each layer's MLP (gate/up and down) NVFP4 at 16-bit
    activations, the other projections ``q8_g32_fp16``, the kernel projections, the selector's hidden projection,
    norms and codebooks BF16. ``--spec dflash2 --draft-model FILE`` loads it in place of the bundled one."""

    if set(model.components) != {"dflash2"} or model.config.get("architectures") != ["Qwen4MoeForCausalLM"]:
        raise ValueError("this recipe converts a Qwen4-35B-A3B DFlash2 companion (--components dflash2)")
    _dflash_drafters(model, recipe)
    _dflash2_nvfp4_mlp(model, recipe)


def _dspine(model, recipe, *, attention, output, mlp, features):
    """A DSpine drafter's projections (tools/convert/dspine.py): each role's format, ``q8_g32_fp16`` by absmax groups
    or ``nvfp4`` (MSE scales, 16-bit activations); the code bridge, norms and derived tables stay BF16. The context
    K/V roles are Q8 whatever the layer's K/V take (the fused context materialization reads Q8): they share the
    layer's K/V words when those are Q8, and are stored as their own words otherwise. A drafter only proposes
    tokens the model verifies, so its precision changes acceptance, never output."""

    if set(model.components) != {"dspine"}:
        raise ValueError("this recipe converts a DSpine drafter (a DSpineDraftModel checkpoint)")
    layers = model.components["dspine"]["config"]["num_hidden_layers"]

    def put(names, format):
        if format == "nvfp4":
            recipe.assign(list(names), format="nvfp4", method=nvfp4_mse, activation_policy="A16Only")
        else:
            for name in names:
                _assign(recipe, name, format)

    put(["dspine/feature_projection"], features)
    for layer in range(layers):
        p = f"dspine/layers/{layer}/"
        put([p + "attention/query", p + "attention/key", p + "attention/value"], attention)
        put([p + "attention/output"], output)
        put([p + "mlp/gate", p + "mlp/up"], mlp)
        put([p + "mlp/down"], mlp)
        for role in ("key", "value"):
            if attention == Q8:
                recipe.share(p + "attention/context_" + role, p + "attention/" + role)
            else:
                _assign(recipe, p + "attention/context_" + role, Q8)


def qwen3_8_27b_dspine_q8(model, recipe, sources):
    """Tencent's Qwen3.8-27B DSpine drafter as NInfer-all's ``dspine_q8`` stores it: every layer projection and the
    feature projection ``q8_g32_fp16``, the context K/V sharing the layer's K/V words (2.27 GiB)."""
    _dspine(model, recipe, attention=Q8, output=Q8, mlp=Q8, features=Q8)


def qwen3_8_27b_dspine_nvfp4_mlp(model, recipe, sources):
    """The DSpine drafter with its layers' MLP (gate/up and down) in NVFP4 at 16-bit activations, the attention and
    feature projections Q8."""
    _dspine(model, recipe, attention=Q8, output=Q8, mlp="nvfp4", features=Q8)


def qwen3_8_27b_dspine_nvfp4(model, recipe, sources):
    """The DSpine drafter with its attention output, MLP and feature projection in NVFP4 at 16-bit activations: every
    projection but the fused query/key/value, which stays Q8 (the drafter's attn_input_proj takes a Q8 parent; 5 % of
    the projections' parameters), its K/V words shared with the context role the fused materialization reads."""
    _dspine(model, recipe, attention=Q8, output="nvfp4", mlp="nvfp4", features="nvfp4")


def _dspine2(model, recipe, *, projections, mlp):
    """Tencent's Qwen4-35B-A3B DSpine2 drafter (tools/convert/dspine2.py): its projections in ``projections`` (``bf16``,
    the checkpoint's own values, or ``q8_g32_fp16`` by absmax groups) and its five layers' MLP gate/up and down in
    ``mlp`` (also ``nvfp4``: MSE scales at 16-bit activations, the shapes the NVFP4 linear registers for the 2,048-wide
    drafters, [12288, 2048] and [2048, 6144]); norms, kernels, scales and the bridge's tables stay as stored. Offline
    acceptance on Infernix's target states (tools/dspine2/accept.py, 2026-12-18) was within 1 % from BF16 to NVFP4
    everywhere. A drafter only proposes tokens the model verifies, so its precision changes acceptance, never output."""

    if set(model.components) != {"dspine2"}:
        raise ValueError("this recipe converts a DSpine2 drafter (a Qwen4DSpine2DraftModel checkpoint)")
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        format = mlp if name.endswith(("/mlp/gate_up", "/mlp/down")) else projections
        if format == "nvfp4":
            recipe.assign(name, format="nvfp4", method=nvfp4_mse, activation_policy="A16Only")
        elif format != "bf16":
            _assign(recipe, name, format)


# The drafter's projections the NVFP4 linear registers ([rows, columns]): every projection of 1.5 M parameters or
# more (the five layers' queries, GDN inputs, attention and GDN outputs, the entry's context and slot projections, the
# bridge's embedding and state projections and the tail corrector's); the smaller ones, latency-bound at a drafter's
# widths, stay Q8.
_DSPINE2_NVFP4_SHAPES = {(8192, 2048), (10240, 2048), (4224, 2048), (10496, 2048), (2048, 4096), (2048, 12288),
                         (3072, 4096), (2048, 2048), (4096, 6144), (6144, 2048), (2560, 2048), (1536, 2048),
                         (12288, 2048), (2048, 6144)}


def qwen4_35b_a3b_dspine2_nvfp4(model, recipe, sources):
    """The DSpine2 drafter with every projection the NVFP4 linear registers in NVFP4 at 16-bit activations (MSE
    scales; _DSPINE2_NVFP4_SHAPES) and the smaller ones Q8."""
    if set(model.components) != {"dspine2"}:
        raise ValueError("this recipe converts a DSpine2 drafter (a Qwen4DSpine2DraftModel checkpoint)")
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if tuple(parameter.shape) in _DSPINE2_NVFP4_SHAPES:
            recipe.assign(name, format="nvfp4", method=nvfp4_mse, activation_policy="A16Only")
        else:
            _assign(recipe, name, Q8)


def qwen4_35b_a3b_dspine2_bf16(model, recipe, sources):
    """The DSpine2 drafter's BF16 checkpoint values, every projection as stored (1.25 GB)."""
    _dspine2(model, recipe, projections="bf16", mlp="bf16")


def qwen4_35b_a3b_dspine2_q8(model, recipe, sources):
    """The DSpine2 drafter with every projection q8_g32_fp16."""
    _dspine2(model, recipe, projections=Q8, mlp=Q8)


def qwen4_35b_a3b_dspine2_nvfp4_mlp(model, recipe, sources):
    """The DSpine2 drafter with its layers' MLP NVFP4 at 16-bit activations and every other projection Q8."""
    _dspine2(model, recipe, projections=Q8, mlp="nvfp4")


def inkling2_mini(model, recipe, sources):
    """thinkingmachines/Inkling-2-Mini bit-exact (docs/maintainer/inkling2_mini-design.md §18): the NVFP4 experts
    (layers 0-19) keep their codes and E4M3 scales in ``nvfp4_expert_rg16_v1`` (their exact FP32 amax and
    denominators beside them), the MXFP8 experts (layers 20-23) keep their codes and UE8M0 scales in
    ``mxfp8_expert_rg16_v1``, and every BF16 or FP32 tensor keeps its dtype (BF16 matrices are packed losslessly at
    load). Their activation policies permit the trained W4A4 and W8A8 arithmetic, which the text config names."""
    from .inkling2_loop import StackedMxfp8Bank, StackedNvfp4Bank, import_mxfp8_bank, import_nvfp4_bank

    if model.config.get("architectures") != ["Inkling2LoopForCausalLM"]:
        raise ValueError("this official recipe requires Inkling2Loop mathematics")
    for name, parameter in model.parameters.items():
        if isinstance(parameter.source, StackedNvfp4Bank):
            recipe.assign(name, format="nvfp4_mul", layout="nvfp4_expert_rg16_v1", method=import_nvfp4_bank,
                          activation_policy="AllowA4")
            recipe.group(name, shape=parameter.shape)
        elif isinstance(parameter.source, StackedMxfp8Bank):
            recipe.assign(name, format="fp8_e4m3fn_g32_e8m0", layout="mxfp8_expert_rg16_v1",
                          method=import_mxfp8_bank, activation_policy="AllowA8")
            recipe.group(name, shape=parameter.shape)


def inkling2_mini_dflash2(model, recipe, sources):
    """An Inkling 2 Mini DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2) as a companion artifact (``tools.convert
    --components dflash2``), stored as the Flash-Next companion is: every projection ``q8_g32_fp16`` except the
    dynamic-convolution kernel projections and the selector's hidden projection, which stay BF16 with the norms, base
    kernels and codebooks (the real vocabulary's rows); the context K/V roles share the query block's K/V words. The
    drafter only proposes tokens the main model verifies, so its precision changes acceptance, never output."""

    if set(model.components) != {"dflash2"} or model.config.get("architectures") != ["Inkling2LoopForCausalLM"]:
        raise ValueError("this recipe converts an Inkling 2 DFlash2 companion (--components dflash2)")
    _dflash_drafters(model, recipe)


def inkling2_mini_dflash2_nvfp4_mlp(model, recipe, sources):
    """The Inkling 2 Mini DFlash2 companion with every layer's MLP (gate/up and down) NVFP4 at 16-bit activations
    (``nvfp4_mse``), the rest as ``inkling2_mini_dflash2`` stores it."""

    inkling2_mini_dflash2(model, recipe, sources)
    _dflash2_nvfp4_mlp(model, recipe)


def mistral5_nano(model, recipe, sources):
    """mistralai/NemoChonk-Nano-95B-A7B-Preview as one artifact (docs/maintainer/mistral5_nano-design.md §6): the
    checkpoint's words throughout (BF16 dense weights, F32 biases, MXFP4 routed experts exact in
    mxfp4_expert_rg16_v1), each projection's Use declaring the load-time forms the weight sets choose from (the
    scaled matrices MXFP8 with their stored scales, the D4(b) matrices and the head Q8), so the default 8-bit load,
    Mistral's served set and the exact weights all come from the same bytes."""
    from .mistral5 import ARCHITECTURE, assign_banks, assign_mtp, assign_text

    if model.config.get("architectures") != [ARCHITECTURE]:
        raise ValueError("this official recipe requires Mistral 5 mathematics")
    assign_text(model, recipe, sources["base"])
    assign_banks(model, recipe)
    if "mtp" in model.components:
        assign_mtp(model, recipe)


def muse_glimmer_1_5(model, recipe, sources):
    """Meta's NVFP4 text or the BF16 one in 8 bits, and the vision tower and DFlash2 drafter when converted with it."""

    release = muse_glimmer if model.config["weight_precision"] == muse_glimmer.PRECISION else muse_glimmer_nvfp4
    release.configure_recipe(model, recipe, sources)
    if "vision" in model.components:
        muse_glimmer_vision.configure_recipe(model, recipe, sources)
    if "dflash2" in model.components:
        muse_glimmer_assistant.configure_drafter(model, recipe)


RECIPES = {
    muse_glimmer.RECIPE: muse_glimmer_1_5,
    muse_glimmer_nvfp4.RECIPE: muse_glimmer_1_5,
    muse_glimmer_assistant.RECIPE: muse_glimmer_assistant.configure_recipe,
    "inkling2_mini": inkling2_mini,
    "mistral5_nano": mistral5_nano,
    "inkling2_mini_dflash2": inkling2_mini_dflash2,
    "inkling2_mini_dflash2_nvfp4_mlp": inkling2_mini_dflash2_nvfp4_mlp,
    "qwen3_6_27b": qwen3_6_27b,
    "qwen3_6_27b_nvfp4": qwen3_6_27b_nvfp4,
    "qwen3_8_27b": qwen3_8_27b,
    "qwen3_8_27b_q6": qwen3_8_27b_q6,
    "qwen3_8_27b_nvfp4": qwen3_8_27b_nvfp4,
    "qwen3_8_27b_nvfp4_nvidia": qwen3_8_27b_nvfp4_nvidia,
    "qwen3_8_27b_nvfp4_nvidia_exact": qwen3_8_27b_nvfp4_nvidia_exact,
    "qwen3_8_27b_nvfp4_orcarouter": qwen3_8_27b_nvfp4_orcarouter,
    "qwen3_5_gguf_q8_0": qwen3_5_gguf_q8_0,
    "qwen3_6_35b_a3b": qwen3_6_35b_a3b,
    "qwen3_5_moe_nvfp4_modelopt": qwen3_5_moe_nvfp4_modelopt,
    "qwen3_8_flash_next_nvfp4": qwen3_8_flash_next_nvfp4,
    "qwen3_8_flash_next_nvfp4_dense8": qwen3_8_flash_next_nvfp4_dense8,
    "qwen3_8_flash_next_nvfp4_orcarouter": qwen3_8_flash_next_nvfp4_orcarouter,
    "qwen3_8_flash_next_fp8": qwen3_8_flash_next_fp8,
    "qwen3_8_flash_next_fp4_local": qwen3_8_flash_next_fp4_local,
    "qwen3_8_flash_next_nvfp4_qad": qwen3_8_flash_next_nvfp4_qad,
    "qwen3_8_flash_next_nvfp4_qad_dense8": qwen3_8_flash_next_nvfp4_qad_dense8,
    "qwen3_8_flash_next_gsq_rco_iq3s": qwen3_8_flash_next_gsq_rco_iq3s,
    "qwen3_8_flash_next_dflash2": qwen3_8_flash_next_dflash2,
    "qwen4_35b_a3b_dflash2": qwen4_35b_a3b_dflash2,
    "qwen4_35b_a3b_nvfp4": qwen4_35b_a3b_nvfp4,
    "qwen4_35b_a3b_nvfp4_dense8": qwen4_35b_a3b_nvfp4_dense8,
    "qwen4_35b_a3b_fp8": qwen4_35b_a3b_fp8,
    "qwen4_35b_a3b_bf16_to_fp8": qwen4_35b_a3b_bf16_to_fp8,
    "qwen4_35b_a3b_bf16_to_nvfp4": qwen4_35b_a3b_bf16_to_nvfp4,
    "qwen3_8_27b_dspine_q8": qwen3_8_27b_dspine_q8,
    "qwen3_8_27b_dspine_nvfp4_mlp": qwen3_8_27b_dspine_nvfp4_mlp,
    "qwen3_8_27b_dspine_nvfp4": qwen3_8_27b_dspine_nvfp4,
    "qwen4_35b_a3b_dspine2_bf16": qwen4_35b_a3b_dspine2_bf16,
    "qwen4_35b_a3b_dspine2_q8": qwen4_35b_a3b_dspine2_q8,
    "qwen4_35b_a3b_dspine2_nvfp4_mlp": qwen4_35b_a3b_dspine2_nvfp4_mlp,
    "qwen4_35b_a3b_dspine2_nvfp4": qwen4_35b_a3b_dspine2_nvfp4,
}
