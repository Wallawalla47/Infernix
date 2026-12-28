#pragma once

#include "ops/softmax_attention/dense/causal_cache/int8/schedule.cuh"

namespace infernix::ops::detail {

template <class G, int Tokens>
struct Int8KvGroupedInstance {
    static_assert(Tokens > 0 && Tokens * G::GroupSize <= 64);
    static constexpr int kRowTiles  = (Tokens * G::GroupSize + 15) / 16;
    // Rows of two or more columns use grouped_pipelined.cuh (in-register V decode, K and V in turns), which has room for
    // the query's two limbs at every width; single-column rows keep the staged kernel.
    static constexpr bool kPipelined = Tokens >= 2;
    using Schedule = Int8KvGroupedMmaSchedule<Tokens, 8, 32, 2>;
    using Merge    = Int8KvMergeSchedule<G::QHeads == 24 ? 256 : 64>;
};

using Int8KvTiledInstance = Int8KvTiledMmaSchedule<64, 64, 128>;

} // namespace infernix::ops::detail
