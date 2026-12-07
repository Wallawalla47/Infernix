#pragma once

// The definitions of grouped_routes.h, included only by the three geometry translation units that instantiate them:
// in launch.cu the three geometries compiled as one 339 s job that ended among a clean build's last (Ninja,
// 2026-12-07); split, they compile in parallel. The same kernels either way: each instantiation is in one unit.

#include "ops/softmax_attention/dense/causal_cache/int8/grouped_routes.h"
#include "ops/softmax_attention/dense/causal_cache/int8/instances.h"
#include "ops/softmax_attention/dense/causal_cache/int8/template_launch.cuh"

#include <stdexcept>

namespace infernix::ops::detail {
namespace int8_kv_routes {

template <class G, int Tokens, class Input, bool Writable>
void grouped(const CausalAttentionOperands& p, Int8KvCacheView<Writable> cache, Input input,
             CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    using Instance    = Int8KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        if constexpr (Instance::kPipelined)
            launch_int8_kv_grouped_pipelined<G, Tokens, MultiBatch, Masked>(
                p, cache, input, partition, partial, stream);
        else
            launch_int8_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked>(
                p, cache, input, partition, partial, stream);
        launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, Masked, false>(
            p, cache.valid_columns, partition, partial, stream);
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

template <class G, int Tokens>
void parallel_grouped(const CausalAttentionOperands& p, Int8KvReadView cache,
                      CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    using Instance    = Int8KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        if constexpr (Instance::kPipelined)
            launch_int8_kv_grouped_pipelined<G, Tokens, MultiBatch, Masked, false,
                                             CausalCachedInput, true>(p, cache, {}, partition,
                                                                      partial, stream);
        else
            launch_int8_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked, false,
                                       CausalCachedInput, true>(p, cache, {}, partition, partial,
                                                                stream);
        launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, Masked, false>(
            p, cache.valid_columns, partition, partial, stream);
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

} // namespace int8_kv_routes

template <class G, class Input, bool Writable>
void int8_kv_grouped_geometry(const CausalAttentionOperands& p, Int8KvCacheView<Writable> cache, Input input,
                              CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    switch (p.width) {
#define INFERNIX_INT8_GROUPED(T)                                                                     \
    case T:                                                                                        \
        if constexpr (T <= kCausalGroupedTokens<G>) {                                \
            return int8_kv_routes::grouped<G, T>(p, cache, input, partition, partial, stream);  \
        }                                                                          \
        break
        INFERNIX_INT8_GROUPED(1);
        INFERNIX_INT8_GROUPED(2);
        INFERNIX_INT8_GROUPED(3);
        INFERNIX_INT8_GROUPED(4);
        INFERNIX_INT8_GROUPED(5);
        INFERNIX_INT8_GROUPED(6);
        INFERNIX_INT8_GROUPED(7);
        INFERNIX_INT8_GROUPED(8);
#undef INFERNIX_INT8_GROUPED
    }
    throw std::logic_error("INT8 grouped plan exceeds the selected token tile");
}

template <class G>
void int8_kv_parallel_geometry(const CausalAttentionOperands& p, Int8KvReadView cache, CausalKvPartition partition,
                               CausalPartialView partial, cudaStream_t stream) {
    int8_kv_routes::parallel_grouped<G, kCausalGroupedTokens<G>>(p, cache, partition, partial, stream);
}

} // namespace infernix::ops::detail
