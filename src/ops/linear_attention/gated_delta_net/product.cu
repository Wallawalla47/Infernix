#include "infernix/ops/gated_delta_product.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/linear_attention/gated_delta_net/product.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace detail::gated_delta_net {

// Both kernels wait before their first read: the state slots' writers (a previous call, a restore or a fold) are not
// known to be far enough back in the stream for a read ahead of the wait.
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_recurrent_direct_kernel(GdpDirectAccess access, std::int32_t width) {
    const RecurrentCoordinates coord = access.coordinates();
    pdl::enter_streaming();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_gdp_sequence<GdpOutputEffects>(state, access, coord, width);
    store_state_tile(state, access.state_write_base(coord), coord);
}

__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_recurrent_batch_update_kernel(GdpBatchUpdateAccess access) {
    const RecurrentCoordinates coord = access.coordinates();
    pdl::enter_streaming();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_gdp_sequence<GdpOutputEffects>(state, access, coord, 1);
    store_state_tile(state, access.state_write_base(coord), coord);
}

// gdp_gating: one (head, column) an item, the batch update's in-place arithmetic (gdp_gate_values).
__global__ void gdp_gating_kernel(GdpRawGates raw, float* g, float* beta, std::int64_t items) {
    pdl::enter(); // a programmatic dependent of the gating projection
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < items; i += stride) {
        const std::int64_t column = i / kGdpHeads;
        const int h               = static_cast<int>(i % kGdpHeads);
        const __nv_bfloat16* logits = raw.beta_logits + column * raw.beta_ld + h * kGdpSteps;
        float values[kGdpSteps];
        gdp_gate_values<kGdpSteps>(raw.decay[column * raw.decay_ld + h], logits, raw.a_log[h], raw.dt_bias[h], g[i],
                                   values);
#pragma unroll
        for (int j = 0; j < kGdpSteps; ++j) { beta[i * kGdpSteps + j] = values[j]; }
    }
}

// A gating row's column stride in elements: a single column has none of its own (its rows are contiguous either way).
inline std::int64_t column_stride(const Tensor& t) {
    return t.ne[1] == 1 ? std::int64_t{t.ne[0]} : t.nb[1] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
}

inline GdpRawGates raw_gates(const GdpGating& gating) {
    return {static_cast<const __nv_bfloat16*>(gating.decay.data),
            static_cast<const __nv_bfloat16*>(gating.beta_logits.data),
            column_stride(gating.decay),
            column_stride(gating.beta_logits),
            static_cast<const float*>(gating.A_log.data),
            static_cast<const float*>(gating.dt_bias.data)};
}

inline GdpColumnAccess column_access(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out) {
    return {static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data),
            static_cast<__nv_bfloat16*>(out.data),
            head_map::of(q.ne[1], v.ne[1])};
}

} // namespace detail::gated_delta_net

namespace {

namespace gdp = detail::gated_delta_net;

[[noreturn]] void refuse(const std::string& message) {
    throw std::invalid_argument("gated_delta_product: " + message);
}

void require(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2, std::int32_t n3,
             const char* name) {
    if (t.dtype != dtype) { refuse(std::string(name) + " has the wrong dtype"); }
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        refuse(std::string("invalid shape for ") + name);
    }
    if (!t.is_contiguous() || t.data == nullptr) { refuse(std::string(name) + " must be contiguous and non-null"); }
}

// A gating projection's rows over `columns` columns: BF16 [rows, columns], each column's rows contiguous, columns at an
// element stride of at least `rows`.
void require_gating_rows(const Tensor& t, std::int32_t rows, std::int32_t columns, const char* name) {
    if (t.dtype != DType::BF16 || t.data == nullptr) { refuse(std::string(name) + " must be non-null BF16"); }
    if (t.ne[0] != rows || t.ne[1] != columns || t.ne[2] != 1 || t.ne[3] != 1) {
        refuse(std::string("invalid shape for ") + name);
    }
    constexpr std::int64_t kElement = sizeof(__nv_bfloat16);
    if (t.nb[0] != kElement ||
        (columns > 1 && (t.nb[1] % kElement != 0 || t.nb[1] < static_cast<std::int64_t>(rows) * kElement))) {
        refuse(std::string(name) + "'s rows must be contiguous, its columns at a stride of at least its rows");
    }
}

// The gating rows of `heads` heads over `columns` columns, and their decay parameters.
void require_gating(const GdpGating& gating, std::int32_t heads, std::int32_t columns) {
    require_gating_rows(gating.decay, heads, columns, "decay");
    require_gating_rows(gating.beta_logits, kGdpSteps * heads, columns, "beta_logits");
    require(gating.A_log, DType::FP32, heads, 1, 1, 1, "A_log");
    require(gating.dt_bias, DType::FP32, heads, 1, 1, 1, "dt_bias");
}

// The bytes a gating-row tensor spans, from its first row to its last column's last row.
std::int64_t spanned_bytes(const Tensor& t) {
    return (static_cast<std::int64_t>(t.ne[1]) - 1) * t.nb[1] + static_cast<std::int64_t>(t.ne[0]) * t.nb[0];
}

bool overlaps(const void* a, std::int64_t a_bytes, const void* b, std::int64_t b_bytes) {
    const auto* x = static_cast<const char*>(a);
    const auto* y = static_cast<const char*>(b);
    return x < y + b_bytes && y < x + a_bytes;
}

// The operands of both forms over T tokens and B rows: H from q, which must have the GDP's heads.
std::int32_t require_operands(const Tensor& q, const Tensor& k, const Tensor& v, float scale, const Tensor& out,
                              std::int32_t tokens, std::int32_t rows) {
    const std::int32_t heads = q.ne[1];
    if (heads <= 0 || tokens <= 0) { refuse("heads and T must be positive"); }
    require(q, DType::BF16, kGdpKeyDim, heads, tokens, rows, "q");
    require(k, DType::BF16, kGdpSteps * kGdpKeyDim, heads, tokens, rows, "k");
    require(v, DType::BF16, kGdpSteps * kGdpValueDim, heads, tokens, rows, "v");
    require(out, DType::BF16, kGdpValueDim, heads, tokens, rows, "out");
    const float expected = 1.0f / std::sqrt(static_cast<float>(kGdpKeyDim));
    if (!(std::abs(scale - expected) <= 1.0e-6f)) { refuse("scale must be 1/sqrt(128)"); }
    return heads;
}

} // namespace

void gdp_gating(const GdpGating& gating, Tensor& g, Tensor& beta, cudaStream_t stream) {
    const std::int32_t columns = g.ne[1];
    if (columns <= 0) { refuse("gdp_gating needs a positive column count"); }
    require_gating(gating, kGdpHeads, columns);
    require(g, DType::FP32, kGdpHeads, columns, 1, 1, "g");
    require(beta, DType::FP32, kGdpSteps, kGdpHeads, columns, 1, "beta");
    const Tensor* const inputs[] = {&gating.decay, &gating.beta_logits, &gating.A_log, &gating.dt_bias};
    for (const Tensor* input : inputs) {
        const std::int64_t bytes = input->ne[1] > 1 ? spanned_bytes(*input) : static_cast<std::int64_t>(input->bytes());
        if (overlaps(input->data, bytes, g.data, static_cast<std::int64_t>(g.bytes())) ||
            overlaps(input->data, bytes, beta.data, static_cast<std::int64_t>(beta.bytes()))) {
            refuse("gdp_gating's outputs must not overlap its inputs");
        }
    }
    if (overlaps(g.data, static_cast<std::int64_t>(g.bytes()), beta.data, static_cast<std::int64_t>(beta.bytes()))) {
        refuse("g and beta must not overlap");
    }
    const std::int64_t items = static_cast<std::int64_t>(kGdpHeads) * columns;
    constexpr int kBlock     = 256;
    const auto grid          = static_cast<unsigned>((items + kBlock - 1) / kBlock);
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kBlock), 0, stream}, gdp::gdp_gating_kernel,
                                    gdp::raw_gates(gating), static_cast<float*>(g.data),
                                    static_cast<float*>(beta.data), items));
}

void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& beta,
                         float scale, const Tensor& state_in, Tensor& state_out, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens = q.ne[2];
    const std::int32_t heads  = require_operands(q, k, v, scale, out, tokens, 1);
    require(g, DType::FP32, heads, tokens, 1, 1, "g");
    require(beta, DType::FP32, kGdpSteps, heads, tokens, 1, "beta");
    require(state_in, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, 1, "state_in");
    require(state_out, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, 1, "state_out");
    const gdp::GdpDirectAccess access{gdp::column_access(q, k, v, out),
                                      {static_cast<const float*>(g.data), static_cast<const float*>(beta.data)},
                                      static_cast<const float*>(state_in.data), static_cast<float*>(state_out.data),
                                      scale};
    const dim3 grid(static_cast<unsigned>(heads), 1, static_cast<unsigned>(gdp::kGdpStateTiles));
    const dim3 block(kWarpSize, gdp::kNumWarps, 1);
    CUDA_CHECK(pdl::launch_consumer({grid, block, 0, stream}, gdp::gdp_recurrent_direct_kernel, access, tokens));
}

void gated_delta_product_batch_update(const Tensor& q, const Tensor& k, const Tensor& v, const GdpGating& gating,
                                      float scale, Tensor& states, const Tensor& source_state_slots,
                                      const Tensor& destination_state_slots, Tensor& out, cudaStream_t stream) {
    constexpr std::int32_t kMaximumBatch = 8;
    const std::int32_t batch             = q.ne[3];
    if (batch <= 0 || batch > kMaximumBatch || q.ne[2] != 1) { refuse("a batch update takes B = 1..8 and T = 1"); }
    const std::int32_t heads = require_operands(q, k, v, scale, out, 1, batch);
    require_gating(gating, heads, batch);
    if (states.ne[3] <= 0) { refuse("states must hold a slot"); }
    require(states, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, states.ne[3], "states");
    require(source_state_slots, DType::I32, batch, 1, 1, 1, "source_state_slots");
    require(destination_state_slots, DType::I32, batch, 1, 1, 1, "destination_state_slots");
    const gdp::GdpBatchUpdateAccess access{gdp::column_access(q, k, v, out),
                                           gdp::raw_gates(gating),
                                           static_cast<const float*>(states.data),
                                           static_cast<float*>(states.data),
                                           static_cast<const std::int32_t*>(source_state_slots.data),
                                           static_cast<const std::int32_t*>(destination_state_slots.data),
                                           static_cast<std::int64_t>(heads) * gdp::kGdpHeadState,
                                           scale};
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(batch),
                    static_cast<unsigned>(gdp::kGdpStateTiles));
    const dim3 block(kWarpSize, gdp::kNumWarps, 1);
    CUDA_CHECK(pdl::launch_consumer({grid, block, 0, stream}, gdp::gdp_recurrent_batch_update_kernel, access));
}

} // namespace infernix::ops
