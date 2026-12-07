#pragma once

// The definitions of grouped_routes.h, included only by the three geometry translation units that instantiate them:
// in launch.cu the three geometries compiled as one 292 s job (Ninja, 2026-12-07); split, they compile in parallel.
// The same kernels either way: each instantiation is in one unit.

#include "ops/softmax_attention/dense/causal_cache/bf16/grouped_routes.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/template_launch.cuh"

#include <stdexcept>

namespace infernix::ops::detail {
namespace bf16_kv_routes {

template <class G, Bf16KvInstance Instance, bool Writable, class Input>
void grouped(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache, Input input,
             const Bf16KvCausalPlan& plan, CausalPartialView partial, cudaStream_t stream) {
    using S           = typename Bf16KvInstanceTraits<Instance>::Schedule;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_bf16_kv_grouped_mma<G, S, MultiBatch, Masked>(p, cache, input, plan.partition,
                                                             partial, stream);
        launch_bf16_kv_merge<G, Bf16KvMergeSchedule<256>, MultiBatch, Masked>(
            p, cache, plan.partition, partial, stream);
    };
    if (p.batch == 1) {
        if (cache.valid_columns)
            invoke.template operator()<false, true>();
        else
            invoke.template operator()<false, false>();
    } else {
        if (cache.valid_columns)
            invoke.template operator()<true, true>();
        else
            invoke.template operator()<true, false>();
    }
}

} // namespace bf16_kv_routes

template <class G, class Input, bool Writable>
void bf16_kv_grouped_geometry(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache, Input input,
                              const Bf16KvCausalPlan& plan, CausalPartialView partial, cudaStream_t stream) {
    switch (plan.instance) {
    case Bf16KvInstance::GroupedDecode:
        return bf16_kv_routes::grouped<G, Bf16KvInstance::GroupedDecode>(p, cache, input, plan, partial, stream);
    case Bf16KvInstance::Grouped32:
        return bf16_kv_routes::grouped<G, Bf16KvInstance::Grouped32>(p, cache, input, plan, partial, stream);
    case Bf16KvInstance::Grouped64:
        return bf16_kv_routes::grouped<G, Bf16KvInstance::Grouped64>(p, cache, input, plan, partial, stream);
    default:
        throw std::logic_error("BF16 grouped launch received a tiled plan");
    }
}

} // namespace infernix::ops::detail
