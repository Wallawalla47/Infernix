// BF16 attention: the grouped route of the 32/2 head geometry (grouped_routes.cuh).
#include "ops/softmax_attention/dense/causal_cache/bf16/grouped_routes.cuh"

namespace infernix::ops::detail {

template void bf16_kv_grouped_geometry<CausalD256H32Kv2, CausalAppendInput, true>(
    const CausalAttentionOperands&, Bf16KvCacheView<true>, CausalAppendInput, const Bf16KvCausalPlan&,
    CausalPartialView, cudaStream_t);
template void bf16_kv_grouped_geometry<CausalD256H32Kv2, CausalCachedInput, false>(
    const CausalAttentionOperands&, Bf16KvCacheView<false>, CausalCachedInput, const Bf16KvCausalPlan&,
    CausalPartialView, cudaStream_t);

} // namespace infernix::ops::detail
