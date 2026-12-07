// K8V4 attention: the grouped and parallel routes of the 24/4 head geometry (grouped_routes.cuh).
#include "ops/softmax_attention/dense/causal_cache/k8v4/grouped_routes.cuh"

namespace infernix::ops::detail {

template void k8v4_kv_grouped_geometry<CausalD256H24Kv4, CausalAppendInput, true>(
    const CausalAttentionOperands&, K8V4KvCacheView<true>, CausalAppendInput, CausalKvPartition, CausalPartialView,
    cudaStream_t);
template void k8v4_kv_grouped_geometry<CausalD256H24Kv4, CausalCachedInput, false>(
    const CausalAttentionOperands&, K8V4KvCacheView<false>, CausalCachedInput, CausalKvPartition, CausalPartialView,
    cudaStream_t);
template void k8v4_kv_parallel_geometry<CausalD256H24Kv4>(const CausalAttentionOperands&, K8V4KvReadView, int,
                                                          CausalKvPartition, CausalPartialView, cudaStream_t);

} // namespace infernix::ops::detail
