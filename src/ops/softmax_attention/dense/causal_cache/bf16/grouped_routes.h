#pragma once

// BF16 attention's grouped route of one head geometry: defined in grouped_routes.cuh and instantiated once per
// registered geometry, each in its own translation unit (grouped_h24kv4.cu, grouped_h16kv2.cu, grouped_h32kv2.cu), so
// the geometries' kernels compile in parallel; launch.cu dispatches to them.

#include "ops/softmax_attention/dense/causal_cache/bf16/operands.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"

namespace infernix::ops::detail {

// The grouped route of the plan's instance (GroupedDecode, Grouped32 or Grouped64).
template <class G, class Input, bool Writable>
void bf16_kv_grouped_geometry(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache, Input input,
                              const Bf16KvCausalPlan& plan, CausalPartialView partial, cudaStream_t stream);

} // namespace infernix::ops::detail
