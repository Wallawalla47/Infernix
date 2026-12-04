#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/q8/q8_instance_launch.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry = Q8N2048K10240;
// Qwen4-35B-A3B's DFlash2 feature projection (five taps of 2,048): Qwen3.8-Flash-Next's [2,560, 12,800] route
// (n2560_k12800.cu) at this width: 128 CTAs of one 16-row tile stream the 21 MB weight, each double-buffering its
// stages; 8 K warps through 32 columns, 4 beyond. Ported 2026-12-04 before a sweep at this shape (kept only where
// measured faster than the runtime-shape route). Up to 32 columns a column's bits do not depend on how many share the
// call (verification's column invariance needs 8).
template <int Columns, int KWarps>
using Sliced = Q8A16SlicedKMmaSchedule<Columns, KWarps, 2, KWarps == 8 ? 2 : 3, Q8ScaleAccess::Shared, Cache::ca,
                                       Cache::cg, Q8ActivationStage::ActiveOnly>;
} // namespace

Q8Launch select_q8_n2048_k10240(std::int32_t tokens) {
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, Sliced<8, 8>>;
    if (tokens <= 16) return launch_q8_a16_sliced<Geometry, 16, Sliced<16, 8>>;
    if (tokens <= 24) return launch_q8_a16_sliced<Geometry, 24, Sliced<24, 8>>;
    if (tokens <= 32) return launch_q8_a16_sliced<Geometry, 32, Sliced<32, 8>>;
    if (tokens <= 40) return launch_q8_a16_sliced<Geometry, 40, Sliced<40, 4>>;
    if (tokens <= 48) return launch_q8_a16_sliced<Geometry, 48, Sliced<48, 4>>;
    if (tokens <= 56) return launch_q8_a16_sliced<Geometry, 56, Sliced<56, 4>>;
    if (tokens <= 96) return launch_q8_a16_sliced<Geometry, 64, Sliced<64, 4>>;
    if (tokens <= 384) return launch_q8_a16_mma_r32_t64;
    return launch_q8_a16_wide_t128;
}

} // namespace infernix::ops::detail
