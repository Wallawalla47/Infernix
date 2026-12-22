#pragma once

// The bound operands of Tencent's DSpine2 drafter (execution/dspine2.h; weights.h DSpine2Weights, prepared by
// Parameters): native Weights of its projections, Tensors of its norms, kernels, scales and tables, and the target's
// tables it reads.

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/dspine2.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/q8_g32.h"

#include <array>
#include <optional>
#include <cstdint>
#include <vector>

namespace infernix::models::qwen4::execution {

// The device bytes of the DSpine2 drafter's tables, all Q8_G32 (Parameters derives them beside the weights): the bridge's core
// head rows [8192, H] and core embedding rows transposed [H, 8192], and the token embedding's rows [vocab, H]. The load plan
// counts them too.
[[nodiscard]] inline std::uint64_t dspine2_table_bytes(std::uint32_t vocab) {
    const auto aligned = [](std::uint64_t bytes) { return (bytes + 255) / 256 * 256; };
    return aligned(ops::q8_g32_bytes(8192, ops::kDSpine2Hidden)) + aligned(ops::q8_g32_bytes(ops::kDSpine2Hidden, 8192)) +
           aligned(ops::q8_g32_bytes(static_cast<std::int32_t>(vocab), ops::kDSpine2Hidden));
}

struct DSpine2LayerOperands {
    Tensor input_norm, post_norm;
    Weight ctx_inject, attn_kernel, mlp_kernel, query, key_value, qsa_output, adapt_down, adapt_up;
    Tensor attn_base, mlp_base, q_norm, k_norm, q_scale, sink;
    bool gdn = false, wy = false;
    Weight conv_input, gdn_output, clsm_gate_up;
    Tensor conv_q, conv_kv, a_log, dt_bias, gdn_norm, clsm_base, clsm_s_down, clsm_s_bias;
    Weight gate_up, down;
    ops::LinearPolicy gate_up_policy = ops::LinearPolicy::A16Only;
};

struct DSpine2HopOperands {
    Tensor read_norm, emb_norm, state_norm;
    Weight read_gate_down, read_up, router, emb_proj, state_proj, write, steer_out;
};

struct DSpine2Operands {
    std::array<Tensor, 5> aux_norm;
    Weight aux_down, aux_up, mtp_eh, slot_down, context_proj;
    std::array<Weight, 6> slot_up;
    Tensor mtp_enorm, mtp_hnorm, slot_enorm, slot_hnorm, slot_embed, context_norm, fusion, norm;
    std::vector<DSpine2LayerOperands> layers;
    std::vector<DSpine2HopOperands> hops;
    Tensor core_ids, cluster_ids, cluster_novel, gate_biases, rec_gate_biases, raw_inv_temp, write_scales;
    Tensor innov_norm, spine_norm;
    Weight innov_down, innov_up;
    Tensor tail_embed_norm, tail_lm_norm, tail_h_norm, tail_pfx_norm;
    Weight tail_gate_up, tail_down, tail_qkv, tail_output;
    // The target's tables, as the drafter reads them (Parameters derives them at load, beside the weights; LoadPlan::
    // dspine2_table_bytes): the head's rows (the text head itself, read in place where it is BF16, bf16_p12 or Q8; a
    // GGUF one is read through `head_gather`, its rows gathered to BF16 first); the token embedding's rows in place
    // (`token_rows`, in pinned host memory for the target: the tail reads one row a lane a step; empty for a GGUF
    // embedding, gathered instead); a device Q8_G32 copy of the token embedding (the bridge reads ~45 MB of its rows a
    // lane a round, too many to read over the link); the bridge's core head rows Q8 [8192, H] and its core embedding
    // rows transposed, Q8 [H, 8192].
    ops::DSpine2TableRows head_rows, token_rows, embed_rows;
    std::optional<Weight> head_gather; // ggml_rows_v1 (ops::ggml_embedding)
    Weight core_head, core_embed;
};

// The head rows `ids` (I32 [N], tokens) of a head read through d.head_gather, as BF16 out [H, N].
void dspine2_gather_head(const DSpine2Operands& d, const Tensor& ids, Tensor& out, cudaStream_t stream);

} // namespace infernix::models::qwen4::execution
