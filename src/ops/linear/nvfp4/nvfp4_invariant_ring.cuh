#pragma once

// A NVFP4 A16 projection on the slice ring (nvfp4_a16_slice_ring_mma.cuh): the bits of the sliced-K tiles of KSlices warps, which
// serve the narrower calls. A sliced tile holds two K groups in flight and waits for them; the ring streams its stages ahead of its
// products, over 64 or 128 rows of one copy of the activations.
#include "ops/linear/nvfp4/nvfp4_a16_slice_ring_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_launch.h"

namespace infernix::ops::detail {

template <class Geometry, int KSlices, int BlockRows, int BlockTokens, int WarpsRows, int WarpsTokens, int Stages = 4, int PerSm = 2>
void nvfp4_linear_a16_ring(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    using Schedule = Nvfp4A16SliceRingSchedule<KSlices, BlockRows, BlockTokens, WarpsRows, WarpsTokens, Stages, PerSm>;
    launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Schedule, Geometry::kInputRows>>(
        nvfp4_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n}, LinearIdentityEpilogue{}, stream);
}

} // namespace infernix::ops::detail
