// INT8 attention: the grouped and parallel routes of the 16/2 head geometry (grouped_routes.cuh).
#include "ops/softmax_attention/dense/causal_cache/int8/grouped_routes.cuh"

namespace infernix::ops::detail {

template void int8_kv_grouped_geometry<CausalD256H16Kv2, CausalAppendInput, true>(
    const CausalAttentionOperands&, Int8KvCacheView<true>, CausalAppendInput, CausalKvPartition, CausalPartialView,
    cudaStream_t);
template void int8_kv_grouped_geometry<CausalD256H16Kv2, CausalCachedInput, false>(
    const CausalAttentionOperands&, Int8KvCacheView<false>, CausalCachedInput, CausalKvPartition, CausalPartialView,
    cudaStream_t);
template void int8_kv_parallel_geometry<CausalD256H16Kv2>(const CausalAttentionOperands&, Int8KvReadView,
                                                          CausalKvPartition, CausalPartialView, cudaStream_t);

} // namespace infernix::ops::detail
