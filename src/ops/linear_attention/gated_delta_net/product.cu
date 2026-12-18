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

inline GdpColumnAccess column_access(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& beta,
                              Tensor& out) {
    return {static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const float*>(g.data),
            static_cast<const float*>(beta.data),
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

// The operands of both forms over T tokens and B rows: H from q, which must have the GDP's heads.
std::int32_t require_operands(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& beta,
                              float scale, const Tensor& out, std::int32_t tokens, std::int32_t rows) {
    const std::int32_t heads = q.ne[1];
    if (heads <= 0 || tokens <= 0) { refuse("heads and T must be positive"); }
    require(q, DType::BF16, kGdpKeyDim, heads, tokens, rows, "q");
    require(k, DType::BF16, kGdpSteps * kGdpKeyDim, heads, tokens, rows, "k");
    require(v, DType::BF16, kGdpSteps * kGdpValueDim, heads, tokens, rows, "v");
    require(g, DType::FP32, heads, tokens, rows, 1, "g");
    require(beta, DType::FP32, kGdpSteps, heads, tokens, rows, "beta");
    require(out, DType::BF16, kGdpValueDim, heads, tokens, rows, "out");
    const float expected = 1.0f / std::sqrt(static_cast<float>(kGdpKeyDim));
    if (!(std::abs(scale - expected) <= 1.0e-6f)) { refuse("scale must be 1/sqrt(128)"); }
    return heads;
}

} // namespace

void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& beta,
                         float scale, const Tensor& state_in, Tensor& state_out, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens = q.ne[2];
    const std::int32_t heads  = require_operands(q, k, v, g, beta, scale, out, tokens, 1);
    require(state_in, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, 1, "state_in");
    require(state_out, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, 1, "state_out");
    const gdp::GdpDirectAccess access{gdp::column_access(q, k, v, g, beta, out),
                                      static_cast<const float*>(state_in.data), static_cast<float*>(state_out.data),
                                      scale};
    const dim3 grid(static_cast<unsigned>(heads), 1, static_cast<unsigned>(gdp::kGdpStateTiles));
    const dim3 block(kWarpSize, gdp::kNumWarps, 1);
    CUDA_CHECK(pdl::launch_consumer({grid, block, 0, stream}, gdp::gdp_recurrent_direct_kernel, access, tokens));
}

void gated_delta_product_batch_update(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                                      const Tensor& beta, float scale, Tensor& states,
                                      const Tensor& source_state_slots, const Tensor& destination_state_slots,
                                      Tensor& out, cudaStream_t stream) {
    constexpr std::int32_t kMaximumBatch = 8;
    const std::int32_t batch             = q.ne[3];
    if (batch <= 0 || batch > kMaximumBatch || q.ne[2] != 1) { refuse("a batch update takes B = 1..8 and T = 1"); }
    const std::int32_t heads = require_operands(q, k, v, g, beta, scale, out, 1, batch);
    if (states.ne[3] <= 0) { refuse("states must hold a slot"); }
    require(states, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, states.ne[3], "states");
    require(source_state_slots, DType::I32, batch, 1, 1, 1, "source_state_slots");
    require(destination_state_slots, DType::I32, batch, 1, 1, 1, "destination_state_slots");
    const gdp::GdpBatchUpdateAccess access{gdp::column_access(q, k, v, g, beta, out),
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
