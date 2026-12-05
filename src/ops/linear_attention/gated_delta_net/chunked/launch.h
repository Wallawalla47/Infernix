#pragma once

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/math.h"
#include "ops/linear_attention/gated_delta_net/common.h"
#include "infernix/ops/gated_delta_net.h"

#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail::gated_delta_net::chunked {

inline constexpr int kChunkSize = 16;
inline constexpr int kMinTokens = 16;
inline constexpr float kNormEps = 1.0e-6F;

struct Arguments {
    const __nv_bfloat16 *q, *k, *v;
    const float *g, *beta;
    // The initial and final state: FP32, or FP16 under fp16-gdn-state (fp16_state; stored saturating).
    // The master state between them is FP32 either way.
    const void* state_in;
    void* state_out;
    __nv_bfloat16* out;
    int qk_heads, value_heads, tokens;
    float scale;
    bool fp16_state = false;
};

// Q/K are independent of value-head gates. One packet is shared by the entire Q/K group. Only
// Fp16Accumulate publishes it to the workspace (its normalized FP16 Q/K); Compensated's raw packet is
// assembled in shared memory from the input.
struct alignas(256) QkChunk {
    __nv_bfloat16 q[kChunkSize * kStateDim];
    __nv_bfloat16 k[kChunkSize * kStateDim];
};

struct alignas(256) ControlChunk {
    // With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i-G_j) dot(K_i,K_j), j<i:
    // solve = (I+L)^-1 diag(beta), mqk_ij = exp(G_i-G_j) dot(Q_i,K_j), j<=i, both stored in the
    // TF32 MMA A-fragment order of control_fragment_index.
    float solve[kChunkSize * kChunkSize];
    float mqk[kChunkSize * kChunkSize];
    float prefix[kChunkSize]; // exp(G_i)
    // GdnChunkArithmetic::Compensated's packet holds the raw Q/K, whose inverse norms (1 without
    // normalization) the rows below carry; Fp16Accumulate's packet is normalized and they are 1.
    float suffix[kChunkSize];       // exp(G_last-G_i) times token i's inverse K norm
    float key_prefix[kChunkSize];   // exp(G_i) times token i's inverse K norm
    float query_prefix[kChunkSize]; // exp(G_i) times token i's inverse Q norm
};

static_assert(kChunkSize == 16);
static_assert(sizeof(QkChunk) == 8192);
static_assert(sizeof(ControlChunk) == 2304);

__host__ __device__ inline int chunk_count(int tokens) { return div_up(tokens, kChunkSize); }

__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * kStateDim + (col ^ (row * 8));
}

// A 16x16 control matrix in TF32 m16n8k8 A-fragment order (after NInfer's chunk_prepare.cuh): for
// k block col/8, lane (row%8)*4 + (col%8)/2 holds rows row%8 and row%8+8 of the inner coordinates
// col and col+1 (col even), so the recurrence loads a lane's four words in one transaction. The
// inner coordinate pairs follow the even/odd order of the B operands it transposes from accumulators.
__host__ __device__ constexpr int control_fragment_index(int row, int col) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    return (col / 8 * 32 + lane) * 4 + (col % 2) * 2 + row / 8;
}

struct WorkspaceLayout {
    TensorRegion qk;
    TensorRegion control;
    // The fused kernel's per-(chunk, Q/K head) ready flags, then its prepare work counter.
    TensorRegion ready;
    std::size_t total_bytes;
};

inline WorkspaceLayout workspace_layout(int qk_heads, int value_heads, int tokens) {
    LayoutBuilder builder;
    const int chunks = chunk_count(tokens);
    WorkspaceLayout layout;
    layout.qk =
        builder.add_tensor(DType::U8, {int(sizeof(QkChunk)), chunks, qk_heads}, 256, "gdn.qk");
    layout.control = builder.add_tensor(DType::U8, {int(sizeof(ControlChunk)), chunks, value_heads},
                                        256, "gdn.control");
    layout.ready = builder.add_tensor(DType::I32, {chunks * qk_heads + 1}, 256, "gdn.ready");
    layout.total_bytes = builder.finish(256, "GDN chunk workspace");
    return layout;
}

// `arithmetic` (both launches take the same value):
// - Compensated (candidates NQ-10, after ninferpro dbf36e6's compensated chunked route): the packet is the raw
//   BF16 Q/K (exact; the recurrence copies it from the input, prepare publishes none) and the control rows carry
//   their inverse norms, applied in FP32 after each product (the Gram dot products, the prediction and readout
//   rows, the update's Delta columns), so no Q/K element is rounded. The FP32 operands a tensor product rounds are
//   carried at higher precision: S as a BF16 pair in the prediction (about 16 significant bits; a TF32 pair
//   until 2026-12-05, when the owner took its worst raw-state error 3.4e-6 -> 3.9e-6 for 13 % of the Op), the
//   scaled Delta as a BF16 pair in the update; the control-matrix products run in FP32 FMAs
//   (TF32 pairs, hi*hi + hi*lo + lo*hi, until 2026-12-05). The readout Q S^T takes S rounded to BF16: its pair
//   lowered the FP64-oracle output error only from 2.37e-3 to 1.69e-3 (the state's stays 6.0e-5) and cost
//   0.4-0.5 % more of FP4-Local's 32K prefill (2026-11-09).
// - Fp16Accumulate: prepare stores the normalized packet in FP16 (normalized rows keep every element inside FP16's
//   range), and the prediction, readout and update take FP16 operands (S and the scaled Delta rounded to FP16) with
//   FP16 accumulation over each pair of k16 products, carried into FP32. The control products keep FP32 accumulators.
void launch_prepare(const Arguments& args, QkChunk* qk, ControlChunk* control, bool normalize_qk,
                    cudaStream_t stream, GdnChunkArithmetic arithmetic);
void launch_recurrence(const Arguments& args, const QkChunk* qk, const ControlChunk* control,
                       DeviceExecutionView execution, GdnChunkArithmetic arithmetic);
// The whole chunked route: where the recurrence's CTAs leave resident room, one kernel whose extra CTAs
// run prepare (chunk-major, from a work counter) while the recurrence CTAs wait on each chunk's ready
// flag, so prepare overlaps the recurrence; otherwise launch_prepare then launch_recurrence.
void launch_chunked(const Arguments& args, QkChunk* qk, ControlChunk* control, int* ready, bool normalize_qk,
                    DeviceExecutionView execution, GdnChunkArithmetic arithmetic);
int value_tile(int value_heads, int multiprocessor_count);

} // namespace infernix::ops::detail::gated_delta_net::chunked
