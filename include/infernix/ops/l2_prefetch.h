#pragma once

#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::ops {

/// Device memory a later kernel reads: `runs` runs of `bytes`, `stride` apart.
struct L2Span {
    const void* data   = nullptr;
    std::size_t bytes  = 0;
    std::size_t stride = 0;
    std::uint32_t runs = 1;
};

/// Inkling 2's first visit asks for 35 with 8-bit weights: codes and scales of its eight inputs, its output and the next one's inputs, and a router.
inline constexpr std::size_t kL2PrefetchSpans = 48;
/// Blocks of a prefetch: 8 leave the kernels beside it half the memory's rate. What a caller does best with is measured in its
/// layers, not over the Op: 16 bring the same bytes sooner and lengthen every kernel that reads meanwhile.
inline constexpr int kL2PrefetchBlocks = 8;

/// Brings the spans (at most kL2PrefetchSpans of them; empty ones are skipped) into L2, the first span first and in a span the
/// front of every run before their next bytes. Nothing is written and no output depends on it: it is worth something only
/// where the memory would idle, before a kernel that would wait for these bytes.
/// A few blocks of prefetch instructions, one line a thread: they hold no register and wait for nothing, and what an SM's queue
/// holds bounds what is on its way. 26.7 MB took 16.4 us from 16 blocks, 26.6 from 8 and 48 from 4, where 32 MB of loads from 16
/// took 38 (RTX 5090, 22 December 2026).
/// Issue it on a stream that no kernel of the chain waits for, after the kernel that ends a stretch of busy memory. In a captured graph the
/// grid takes its few places as soon as that kernel triggers its dependents, before a wide successor fills the SMs, and starts when it ends.
/// What streams through L2 in between, a layer's experts, pushes the lines out unless it leaves first (l2_weight_policy).
void l2_prefetch(std::span<const L2Span> spans, cudaStream_t stream, int blocks = kL2PrefetchBlocks);

/// Appends `weight`, codes and scales, in the order its decode kernels take them: all rows along K together where it lies by rows
/// (nvfp4 in block_scale_k16_m128x4, row-scaled FP8, Q8_G32_FP16), else its payload as it lies.
void append_weight(std::vector<L2Span>& spans, const Weight& weight);

} // namespace infernix::ops
