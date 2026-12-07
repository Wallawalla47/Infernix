#pragma once

// The definitions of grouped_routes.h, included only by the three geometry translation units that instantiate them:
// in launch.cu the three geometries compiled as one 252 s job (Ninja, 2026-12-07); split, they compile in parallel.
// The same kernels either way: each instantiation is in one unit.

#include "ops/softmax_attention/dense/causal_cache/k8v4/grouped_routes.h"
#include "ops/softmax_attention/dense/causal_cache/k8v4/instances.h"
#include "ops/softmax_attention/dense/causal_cache/k8v4/template_launch.cuh"

#include <stdexcept>

namespace infernix::ops::detail {
namespace k8v4_kv_routes {

template <class G, int Tokens, class Input, bool Writable>
void grouped(const CausalAttentionOperands& p, K8V4KvCacheView<Writable> cache, Input input,
             CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    using Instance    = K8V4KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_k8v4_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked>(
            p, cache, input, partition, partial, stream);
        launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, Masked, true>(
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
void parallel_grouped(const CausalAttentionOperands& p, K8V4KvReadView cache,
                      CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    using Instance    = K8V4KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_k8v4_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked, false,
                                   CausalCachedInput, true>(p, cache, {}, partition, partial,
                                                            stream);
        launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, Masked, true>(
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

} // namespace k8v4_kv_routes

template <class G, class Input, bool Writable>
void k8v4_kv_grouped_geometry(const CausalAttentionOperands& p, K8V4KvCacheView<Writable> cache, Input input,
                              CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    switch (p.width) {
#define INFERNIX_K8V4_GROUPED(T)                                                                     \
    case T:                                                                                        \
        if constexpr (T <= kCausalGroupedTokens<G>) {                                \
            return k8v4_kv_routes::grouped<G, T>(p, cache, input, partition, partial, stream);  \
        }                                                                          \
        break
        INFERNIX_K8V4_GROUPED(1);
        INFERNIX_K8V4_GROUPED(2);
        INFERNIX_K8V4_GROUPED(3);
        INFERNIX_K8V4_GROUPED(4);
        INFERNIX_K8V4_GROUPED(5);
        INFERNIX_K8V4_GROUPED(6);
        INFERNIX_K8V4_GROUPED(7);
        INFERNIX_K8V4_GROUPED(8);
#undef INFERNIX_K8V4_GROUPED
    }
    throw std::logic_error("K8V4 grouped plan exceeds the selected token tile");
}

template <class G>
void k8v4_kv_parallel_geometry(const CausalAttentionOperands& p, K8V4KvReadView cache, int query_tile,
                               CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    switch (query_tile) {
#define INFERNIX_K8V4_PARALLEL(T)                                                                    \
    case T:                                                                                        \
        if constexpr (T <= kCausalGroupedTokens<G>) {                                \
            return k8v4_kv_routes::parallel_grouped<G, T>(p, cache, partition, partial, stream); \
        }                                                                          \
        break
        INFERNIX_K8V4_PARALLEL(3);
        INFERNIX_K8V4_PARALLEL(4);
        INFERNIX_K8V4_PARALLEL(5);
        INFERNIX_K8V4_PARALLEL(6);
        INFERNIX_K8V4_PARALLEL(7);
        INFERNIX_K8V4_PARALLEL(8);
#undef INFERNIX_K8V4_PARALLEL
    }
    throw std::logic_error("K8V4 parallel plan exceeds its query tiles");
}

} // namespace infernix::ops::detail
