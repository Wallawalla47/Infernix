#pragma once

// 16-bit activations with one K partition at every width, so a column's bits do not depend on the call's others.
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"

namespace infernix::ops::detail {
template <int N, int K>
void nvfp4_invariant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    using G = Nvfp4Geometry<N, K>;
    constexpr int warps = K == 768 ? 4 : 8;
    static_assert(K % (warps * 64) == 0);
    if (x.ne[1] <= 8) { return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, warps, 2>>(x, w, out, stream); }
    if (x.ne[1] <= 16) { return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<16, warps, 2>>(x, w, out, stream); }
    if (x.ne[1] <= 32) { return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<32, warps, 2>>(x, w, out, stream); }
    nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<64, warps, 1>>(x, w, out, stream);
}
} // namespace infernix::ops::detail
