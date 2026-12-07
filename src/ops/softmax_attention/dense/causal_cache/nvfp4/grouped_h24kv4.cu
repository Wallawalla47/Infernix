// NVFP4 attention: the grouped and parallel routes of the 24/4 head geometry (grouped_routes.cuh).
#include "ops/softmax_attention/dense/causal_cache/nvfp4/grouped_routes.cuh"

namespace infernix::ops::detail {

template void nvfp4_kv_grouped_geometry<CausalD256H24Kv4, CausalAppendInput, true>(
    const CausalAttentionOperands&, Nvfp4KvCacheView<true>, CausalAppendInput, CausalKvPartition, CausalPartialView,
    cudaStream_t);
template void nvfp4_kv_grouped_geometry<CausalD256H24Kv4, CausalCachedInput, false>(
    const CausalAttentionOperands&, Nvfp4KvCacheView<false>, CausalCachedInput, CausalKvPartition, CausalPartialView,
    cudaStream_t);
template void nvfp4_kv_parallel_geometry<CausalD256H24Kv4>(const CausalAttentionOperands&, Nvfp4KvReadView, int,
                                                           CausalKvPartition, CausalPartialView, cudaStream_t);

} // namespace infernix::ops::detail
