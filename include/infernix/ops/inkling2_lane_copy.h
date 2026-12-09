#pragma once

// Inkling 2's lane state copy (tree rounds, docs/maintainer/tree-verification.md, "Inkling 2 trees"): one lane's
// position-indexed ring rows copied onto another lane's. A ring keeps position p of a lane's head h at
//   base + lane * lane_stride + h * head_stride + (p % ring_rows) * row_bytes   (bytes),
// so it holds each lane's last ring_rows positions (the visits' conv rings, the sliding windows' K/V rows and side
// records, DSpark's caches and Markov ring). copy_lane_positions copies, for every ring, the source lane's rows of the
// positions [max(first, end - ring_rows), end) onto the target lane's rows of the same positions, every head; no other
// byte changes. An exact copy: no arithmetic.

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::inkling2 {

struct LaneRing {
    std::uint8_t* base       = nullptr;
    std::int64_t lane_stride = 0; // bytes between lanes
    std::int64_t head_stride = 0; // bytes between heads (planes) of a lane
    std::int32_t heads       = 0;
    std::int32_t ring_rows   = 0; // positions the ring keeps
    std::int32_t row_bytes   = 0; // one position's bytes of one head
};

struct LaneCopyArgs {
    const LaneRing* rings     = nullptr; // device array of `count` rings, immutable while the copy runs
    std::int32_t count        = 0;
    std::int32_t largest_ring = 0;       // the rings' largest ring_rows
    std::int32_t source       = 0;
    std::int32_t target       = 0;       // a lane other than the source
    std::int32_t first        = 0;       // positions [first, end), first >= 0
    std::int32_t end          = 0;
};

// One launch on `stream` (stream-ordered after the work before it); reads the source lane's rows and writes the
// target's. The copy granularity is each ring's largest power of two of at most 16 bytes dividing its base, strides
// and row bytes. Throws std::invalid_argument on malformed arguments; an empty range launches nothing.
void copy_lane_positions(const LaneCopyArgs& args, cudaStream_t stream);

} // namespace infernix::ops::inkling2
