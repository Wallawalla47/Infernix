#include "ops/softmax_attention/dense/causal_cache/nvfp4/window_prompt.h"

#include "core/device.h"
#include "ops/softmax_attention/dense/causal_cache/int8/fast_tiled_mma.cuh"

namespace infernix::ops::detail {

void nvfp4_window_exact_attention(const CausalAttentionOperands& p, const std::int32_t* valid_columns,
                                  const KVWindowStage& stage, int splits, CausalPartialView partial, float gain, bool pv8,
                                  cudaStream_t stream) {
    using Shape = CausalPromptI8FastShape<8>;
    static_assert(Shape::Br == kMxfp8TiledQueryRows);
    const CausalWindowStageKeys keys{valid_columns, stage.stride, partial.maximum, partial.sum, gain};
    const auto launch = [&]<class G, bool Pv8>() {
        constexpr auto kernel = causal_attention_prompt_i8_fast_kernel<G, CausalWindowStageKeys, 8, Pv8, true>;
        static const auto status =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Shape::SmemBytes);
        CUDA_CHECK(status);
        const dim3 grid(div_up(p.width, Shape::Br), G::QHeads, splits);
        kernel<<<grid, Shape::Threads, Shape::SmemBytes, stream>>>(p.q, stage.k_codes, stage.v_codes, stage.k_scales,
                                                                   stage.v_scales, keys, p.positions, p.scale, nullptr,
                                                                   p.width, partial.acc, nullptr);
        CUDA_CHECK(cudaGetLastError());
    };
    with_causal_geometry(p.query_heads, [&]<class G>() {
        if (pv8) {
            launch.template operator()<G, true>();
        } else {
            launch.template operator()<G, false>();
        }
    });
}

} // namespace infernix::ops::detail
