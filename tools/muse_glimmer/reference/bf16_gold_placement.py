"""Explicit CPU *storage*, single-CUDA execution for unmodified Muse BF16 gold."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

if __package__:
    from .dense_quality_gate import demand
else:
    from dense_quality_gate import demand

GIB = 1 << 30
H, F, Q, KV, L, V = 6656, 19968, 4096, 256, 52, 202048
# Census: untied matrices, four learned norms per block, final norm, no biases.
LAYER_BYTES = 2 * (H * (3 * Q + 2 * KV) + 3 * H * F + 4 * H)
FIXED_TEXT_BYTES = 2 * (2 * H * V + H)
TEXT_BYTES = FIXED_TEXT_BYTES + L * LAYER_BYTES
VISION_BYTES = 3_843_691_520
assert TEXT_BYTES == 55_709_561_856
CUDA_RESERVE_BYTES = 5 * GIB  # guard, not observed peak
HOST_RESERVE_BYTES = 8 * GIB
LANG = "model.language_model"
VISION = ("model.vision_tower","model.vision_adapter","model.vision_projection","model.perception_emb_norm")


@dataclass(frozen=True)
class Placement:
    device_map: dict[str,int|str]
    resident_bytes: int
    cpu_bytes: int


def explicit_placement(layers: int, gpu_budget: int, cpu_budget: int,
                       free_gpu: int, free_cpu: int) -> Placement:
    demand(type(layers) is int and 1<=layers<L,"BF16 explicit placement needs 1..51 resident decoder layers")
    resident=FIXED_TEXT_BYTES + layers * LAYER_BYTES
    cpu=TEXT_BYTES - resident + VISION_BYTES
    demand(resident<=gpu_budget and free_gpu>=resident+CUDA_RESERVE_BYTES,
           f"BF16 residency/guard needs {resident} GPU weight bytes and {CUDA_RESERVE_BYTES} bytes free for runtime")
    demand(cpu<=cpu_budget and free_cpu>=cpu+HOST_RESERVE_BYTES,
           f"BF16 CPU staging needs {cpu} CPU weight bytes and {HOST_RESERVE_BYTES} bytes for the loader")
    mapping={"lm_head":0,f"{LANG}.embed_tokens":0,f"{LANG}.norm":0,f"{LANG}.rotary_emb":0}
    mapping.update({f"{LANG}.layers.{i}":0 if i<layers else "cpu" for i in range(L)})
    mapping.update(dict.fromkeys(VISION,"cpu"))
    return Placement(mapping,resident,cpu)


def device_kind(device: Any) -> str:
    s=str(device)
    return "cuda:0" if s in ("0","cuda","cuda:0") else s


def mapped(name: str, device_map: Mapping) -> str:
    keys=[k for k in device_map if k=="" or name==k or name.startswith(k+".")]
    demand(bool(keys),f"module {name} has no declared device mapping")
    return device_kind(device_map[max(keys,key=len)])


def offload_hook_cuda(module: Any) -> bool:
    hook=getattr(module,"_hf_hook",None)
    hooks=getattr(hook,"hooks",(hook,))
    return any(getattr(h,"offload",False) and device_kind(getattr(h,"execution_device",None))=="cuda:0" for h in hooks)


def audit_model(model: Any, expected: Placement | None = None) -> dict:
    text=model.model.language_model
    demand(len(text.layers)==L and model.get_input_embeddings().weight is not model.lm_head.weight,
           "BF16 gold needs the complete official untied text checkpoint")
    config=text.config
    demand(config._attn_implementation=="eager" and
           all(layer.self_attn.config._attn_implementation=="eager" for layer in text.layers),
           "BF16 gold requires actual nested eager attention, never SDPA/FlashAttention fallback")
    demand(list(config.layer_types)==["full_attention" if i%4==3 else "sliding_attention" for i in range(L)]
           and config.sliding_window==2048,"BF16 gold local/global mask geometry changed")
    # Do not reject deliberate FP32 *buffers* or FP32 reductions in stock rotary/RMS/softmax.
    text_parameters=[(k,p) for k,p in model.named_parameters() if k.startswith(LANG+".") or k=="lm_head.weight"]
    demand(len(text_parameters)==627 and sum(p.numel()*p.element_size() for _,p in text_parameters)==TEXT_BYTES
           and all(str(p.dtype)=="torch.bfloat16" for _,p in text_parameters),
           "BF16 gold text parameters did not remain exactly 627 BF16 tensors")
    actual=model.hf_device_map
    if expected is not None:
        demand(not any(device_kind(v) not in ("cuda:0","cpu") for v in actual.values()),
               "explicit BF16 route refused disk/alternate-device placement")
        for k,p in model.named_parameters():
            want=mapped(k,expected.device_map)
            demand(mapped(k,actual)==want,f"{k}: actual map differs from the pinned CPU/GPU placement")
            if k.startswith(LANG+".") and want=="cpu":
                demand(str(p.device)=="meta" and offload_hook_cuda(model.get_submodule(k.rpartition(".")[0])),
                       f"{k}: CPU-stored tensor lacks its CUDA offload hook")
            elif want=="cuda:0":
                demand(device_kind(p.device)=="cuda:0",f"{k}: pinned resident tensor is not on CUDA")
    return {"attention_implementation":"eager","text_parameter_dtype":"bfloat16",
            "text_parameters":len(text_parameters),"bf16_text_bytes":TEXT_BYTES}


def workload(tokens: int, rows: int) -> dict[str,int]:
    demand(1<=rows<=tokens<=4096,"invalid BF16 gold workload geometry")
    # Eager masks restrict visibility but do not reduce the dense QK/PV products.
    matrix_flops=2*tokens*L*(H*(3*Q+2*KV)+3*H*F) + 2*rows*H*V
    attention_flops=4*L*Q*tokens*tokens
    weight_plane=32*tokens*tokens
    return {"matrix_flops":matrix_flops,"attention_flops":attention_flops,
            "bf16_score_plane_bytes":2*weight_plane,"fp32_softmax_plane_bytes":4*weight_plane,
            "bf16_selected_logits_bytes":2*rows*V}
