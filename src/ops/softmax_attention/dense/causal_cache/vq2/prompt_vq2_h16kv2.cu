// VQ2 attention: the vq2 key codec's prompt route, 16/2 head geometry (routes.cuh).
#include "ops/softmax_attention/dense/causal_cache/vq2/routes.cuh"

namespace infernix::ops::detail {

template void vq_routes::prompt<CausalD256H16Kv2, KVCacheVqKeyCodec::Vq2>(
    const CausalAttentionOperands&, const VqKvCacheView&, const KVCacheVqStaging*, std::size_t, bool,
    WorkspaceArena&, cudaStream_t);

} // namespace infernix::ops::detail
