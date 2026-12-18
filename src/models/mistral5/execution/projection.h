#pragma once

#include "core/layout.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/lossless_linear.h"

#include <type_traits>

namespace infernix::models::mistral5 {

// Whole dense projections share the same scratch lifetime in the
// planner and at execution, including a lossless BF16 weight scan.
inline std::size_t projection_scratch(const Weight& weight, int columns, ops::LinearPolicy policy, bool lossless) {
    return lossless ? ops::lossless_linear_workspace_bytes(weight, weight.n, columns)
                    : ops::linear_workspace_capacity_bytes(weight.qtype, weight.n, weight.k, policy, 1, columns);
}

template <class Arena>
void project_columns(const Tensor& input, const Weight& weight, Tensor& output, int columns,
                     ops::LinearPolicy policy, bool lossless, Arena& work, cudaStream_t stream) {
    auto scope = work.scope();
    if constexpr (std::is_same_v<Arena, WorkspaceArena>) {
        if (lossless) {
            ops::lossless_linear(input, weight, 0, weight.n, output, 0, work, stream);
        } else {
            ops::linear(input, weight, output, policy, work, stream);
        }
    } else {
        const auto bytes = projection_scratch(weight, columns, policy, lossless);
        if (bytes) { (void)work.alloc_bytes(bytes); }
    }
}

} // namespace infernix::models::mistral5
