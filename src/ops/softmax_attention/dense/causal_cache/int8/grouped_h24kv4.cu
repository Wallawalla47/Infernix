// INT8 attention: the grouped and parallel routes of the 24/4 head geometry (grouped_routes.cuh).
#include "ops/softmax_attention/dense/causal_cache/int8/grouped_routes.cuh"

namespace infernix::ops::detail {

template void int8_kv_grouped_geometry<CausalD256H24Kv4, CausalAppendInput, true>(
    const CausalAttentionOperands&, Int8KvCacheView<true>, CausalAppendInput, CausalKvPartition, CausalPartialView,
    cudaStream_t);
template void int8_kv_grouped_geometry<CausalD256H24Kv4, CausalCachedInput, false>(
    const CausalAttentionOperands&, Int8KvCacheView<false>, CausalCachedInput, CausalKvPartition, CausalPartialView,
    cudaStream_t);
template void int8_kv_parallel_geometry<CausalD256H24Kv4>(const CausalAttentionOperands&, Int8KvReadView,
                                                          CausalKvPartition, CausalPartialView, cudaStream_t);

} // namespace infernix::ops::detail
