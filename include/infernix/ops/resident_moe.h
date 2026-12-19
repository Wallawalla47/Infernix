#pragma once

// Routed experts whose banks live whole in device memory, including
// the Qwen4 and Mistral 5 drafters. No staging or host path.

#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_view.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/// Workspace for resident_moe_experts over `pairs` = top_k * T (column, rank) entries.
[[nodiscard]] std::size_t resident_moe_workspace_bytes(std::int32_t pairs, std::int32_t intermediate);

/// For every column t of x (BF16 [H, T]) and rank j of ids (I32 [k, T]) with e = ids[j, t]:
///
///   h      = silu(G_e x_t) * (U_e x_t)            (FP32, I values)
///   out_jt = bf16(D_e h)                           written to outputs[:, t * k + j] (BF16 [H, k*T])
///
/// gate_up is the bank [E * 2I, H]: expert e's I gate rows at e*2I, then its I up rows; down is
/// [E * H, I]. Both are Q2_G64_FP16, Q4_G64_FP16 or Q8_G32_FP16 row-split weights; each weight is
/// decoded exactly as code * FP16 group scale and every dot product accumulates in FP32 with the
/// group scale applied once per 16-weight (Q8), 32-weight (Q4) or 64-weight (Q2) chunk. ids outside [0, E) are a
/// precondition violation. The oracle is the same formula in FP64 over the decoded weights.
void resident_moe_experts(const Tensor& x, const Tensor& ids, const Weight& gate_up, const Weight& down,
                          std::int32_t experts, std::int32_t intermediate, void* workspace,
                          std::size_t workspace_bytes, Tensor& outputs, cudaStream_t stream);

// Mistral 5 resident drafter. Up [512*4096,768], down [512*768,4096],
// RowSplit Q2/Q4 G64 or contiguous BF16. IDs [10,T] in [0,512).
// For each selected pair, B(up*x) indexes the routed BF16 ReLU² table
// (65536 entries). The BF16 intermediate [4096,10*T] and the result
// B(down*intermediate) [768,10*T] are disjoint caller-owned tensors.
// x BF16 [768,T]. No extra scratch. All columns reduce in the same order.
void resident_latent_experts(const Tensor& x, const Tensor& ids, const Weight& up, const Weight& down,
                             const std::uint16_t* relu2, Tensor& intermediate, Tensor& outputs, cudaStream_t stream);

// Same tensors, BF16 boundaries and FP32 reduction as the BF16
// control above. Read exact E2M1 and UE8M0 directly from one
// device-resident mxfp4_expert_rg16_v1 bank [512,768,4096].
void resident_latent_experts(const Tensor& x, const Tensor& ids, const ExpertBankPlanes& bank,
                             const std::uint16_t* relu2, Tensor& intermediate, Tensor& outputs, cudaStream_t stream);

} // namespace infernix::ops
