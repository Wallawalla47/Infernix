// Vector-quantized (K4V2) attention: the grouped route (routes.cuh).
#include "ops/softmax_attention/dense/causal_cache/vq2/routes.cuh"

namespace infernix::ops::detail {

void vq_grouped_attention(const CausalAttentionOperands& p, const VqKvCacheView& cache, const VqKvCausalPlan& vq,
                          CausalPartialView partial, cudaStream_t stream) {
    with_causal_geometry(p.query_heads, [&]<class G>() { vq_routes::grouped_routes<G>(p, cache, vq, partial, stream); });
}

} // namespace infernix::ops::detail
