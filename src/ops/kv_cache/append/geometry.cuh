#pragma once

#include <stdexcept>

namespace infernix::ops {

inline constexpr int kKVCacheAppendFullHeadDim = 256;

template <int KVHeadsValue>
struct KVCacheAppendFullGeometry {
    static_assert(KVHeadsValue == 4 || KVHeadsValue == 2 || KVHeadsValue == 1);
    static constexpr int KVHeads = KVHeadsValue;
};

using KVCacheAppendD256Kv4 = KVCacheAppendFullGeometry<4>;
using KVCacheAppendD256Kv2 = KVCacheAppendFullGeometry<2>;
using KVCacheAppendD256Kv1 = KVCacheAppendFullGeometry<1>;

// Shared by direct and table-row launches. A wrong specialization changes
// the row stride in both the source projection and every destination plane.
template <class Launch>
void dispatch_kv_append_geometry(int heads, Launch launch) {
    switch (heads) {
    case 1: return launch.template operator()<KVCacheAppendD256Kv1>();
    case 2: return launch.template operator()<KVCacheAppendD256Kv2>();
    case 4: return launch.template operator()<KVCacheAppendD256Kv4>();
    default: throw std::invalid_argument("kv_cache_append: unsupported KV head count");
    }
}

} // namespace infernix::ops
