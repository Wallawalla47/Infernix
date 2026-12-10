#pragma once

// The q8-dual-int8 projection of the Q8 [12288, 2048] GDN parent with the causal convolution in its epilogue
// (q8_gdn_conv_prefill.cuh): q, k, v, z and the new conv state from x, the call's conv weights and incoming state.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/lora.h"
#include "ops/linear/q8/q8_operands.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

struct Q8GdnConvPrefillBuffers {
    const __nv_bfloat16* conv_weight; // [8192][4], channel fastest
    const __nv_bfloat16* state_in;    // [3][8192]
    __nv_bfloat16* state_out;         // [3][8192]; may be state_in
    __nv_bfloat16* q;                 // [2048][T]
    __nv_bfloat16* k;                 // [2048][T]
    __nv_bfloat16* v;                 // [4096][T]
    __nv_bfloat16* z;                 // [4096][T]
};

// Whether the fused route takes the problem: the parent of the q8-dual-int8 GDN projection, `tokens` columns in one
// launch slice.
[[nodiscard]] bool q8_gdn_conv_prefill_admits(std::int32_t rows, std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
                                              LinearRoutes routes) noexcept;

// The workspace bytes for `tokens` columns: the encoded activations and the rim, 0 where the route does not apply.
// Whatever tiling the GEMM planner (or `forced_tail`, below) picks.
[[nodiscard]] std::size_t q8_gdn_conv_prefill_workspace_bytes(std::int32_t rows, std::int32_t k, std::int32_t padded_k,
                                                              std::int32_t tokens, LinearRoutes routes);

// The projection of `operands` (x [K, T] activations, the [12288, K] weights) through the route of `limbs` and the
// convolution, into `buffers`, with the encoded activations and the rim in `workspace` (q8_gdn_conv_prefill_workspace_bytes
// of one call, used within it). `lora` (two limbs only): a LoRA term of the parent's rows after the projection's
// rounding (lora_term_add's bits on the projected qkv and z), which the convolution then reads.
void q8_gdn_conv_prefill(const Q8LinearOperands& operands, int limbs, const Q8GdnConvPrefillBuffers& buffers,
                         void* workspace, std::size_t workspace_bytes, cudaStream_t stream, int forced_tail = -1,
                         const LoraAddend* lora = nullptr);

// The Op's entry: the workspace from the arena.
void q8_gdn_conv_prefill(const Tensor& x, const Weight& weight, const Tensor& conv_weight, const Tensor& conv_state_in,
                         Tensor& conv_state_out, Tensor& query, Tensor& key, Tensor& value, Tensor& z, LinearRoutes routes,
                         WorkspaceArena& workspace, cudaStream_t stream, const LoraAddend* lora = nullptr);

} // namespace infernix::ops::detail
