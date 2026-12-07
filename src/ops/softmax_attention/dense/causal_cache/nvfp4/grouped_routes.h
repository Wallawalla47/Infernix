#pragma once

// NVFP4 attention's grouped and parallel routes of one head geometry: defined in grouped_routes.cuh and
// instantiated once per registered geometry, each in its own translation unit (grouped_h24kv4.cu, grouped_h16kv2.cu,
// grouped_h32kv2.cu), so the geometries' kernels compile in parallel; launch.cu dispatches to them.

#include "ops/softmax_attention/common/causal_partition.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/operands.h"

namespace infernix::ops::detail {

// The grouped route at the call's width (a token tile of kCausalGroupedTokens<G> columns at most).
template <class G, class Input, bool Writable>
void nvfp4_kv_grouped_geometry(const CausalAttentionOperands& p, Nvfp4KvCacheView<Writable> cache, Input input,
                               CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream);

// The parallel route: grouped kernels over query_tile-column slices of a wider call.
template <class G>
void nvfp4_kv_parallel_geometry(const CausalAttentionOperands& p, Nvfp4KvReadView cache, int query_tile,
                                CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream);

} // namespace infernix::ops::detail
