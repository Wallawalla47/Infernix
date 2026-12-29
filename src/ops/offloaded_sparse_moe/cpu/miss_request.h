#pragma once

// The mapped-memory request through which the GPU hands a layer call's CPU-served misses to the
// host expert engine (docs/maintainer/qwen3_8-flash-next-design.md §10.3). Shared by the device
// kernels (moe_layer.cu) and the host service (miss_service.h); plain data, no host-only types.

#include <cstdint>

namespace infernix::ops::offloaded_moe {

inline constexpr int kMaxCpuJobs        = 512;  // CPU-served experts per layer call (a prefill call's CPU share: up to every expert)
inline constexpr int kMaxCpuColumns     = 8;    // columns per CPU-served expert (the narrow route's n)
inline constexpr int kMaxCpuSplitColumns = 32; // columns of an expert that several jobs serve (MoeCpuChannel::max_split_columns)
inline constexpr int kMaxCpuCallColumns = 4096; // columns of a CPU-served call (decode: 8 lanes x width 16; prefill: one chunk)
inline constexpr int kMaxCpuXColumns    = 4096; // x columns one request publishes (compacted: at most jobs x columns per job)
// The widest gated prefill call whose CPU share the plan compacts (Flash-Next's split): its CPU experts still publish at
// most kMaxCpuXColumns columns.
inline constexpr int kMaxCpuWideCallColumns = 16384;
inline constexpr int kMaxLandingSlots   = 32;  // landing frames of one call (MoeExpertSource::landing)

// A request's x columns and its fields reach the host in one of two ways.
//
// A call of more than kMessageColumns columns: every field and x column, a system-scope fence, then `sequence`.
//
// A smaller one (its plan runs in the route's block): a message, without the fence, which waits for a read over the link and so
// queues behind the expert copies there (5.6 us beside one, 0.8 on an idle link; Flash-Next, RTX 5090 at x8, 2026-12-22). Its
// words land in any order, the channel's `sequence` among them. The host fills a message it has served with kMissingWord, and
// takes a word of the next one only when it holds something else; the device writes every word once and never that value.
// Consecutive messages use the two buffers in turn. The host empties a buffer before it answers the next request, and the
// device sends the one after that only behind this answer, so nothing is written to a buffer that is not empty. A device that
// gave up waiting (kErrorHostSilent, kErrorHostStalled) breaks that: its call's failed round sends on, so the round's recovery
// empties both buffers (CpuMissService::reset) before the next round.
inline constexpr int kMessageColumns       = 32;
inline constexpr int kMessageBuffers       = 2;
inline constexpr std::uint32_t kMissingWord = 0xFFFFFFFFU;
// Beside a job column's x index (MissRequest::column): the column takes the layer's low-rank expert terms.
inline constexpr std::int32_t kAdaptedColumn = 1 << 30;

#if defined(__CUDACC__)
#define INFERNIX_MISS_HD __host__ __device__
#else
#define INFERNIX_MISS_HD
#endif
// The `sequence` of the request after `last` (0: the first): its number in the upper 31 bits, whether it is a message in the
// lowest. Never 0, and a number's parity always differs from the last one's, across the wrap too.
INFERNIX_MISS_HD constexpr std::uint32_t next_request(std::uint32_t last, bool message) {
    const std::uint32_t number = last >> 1U;
    return (number == 0x7FFFFFFFU ? 2U : number + 1U) << 1U | (message ? 1U : 0U);
}
INFERNIX_MISS_HD constexpr bool is_message(std::uint32_t sequence) { return (sequence & 1U) != 0U; }
INFERNIX_MISS_HD constexpr int message_buffer(std::uint32_t sequence) { return static_cast<int>(sequence >> 1U & 1U); }

// Written by the device; `sequence` as next_request gives it (a message's stands in the channel's request, beside which the message
// has its own fields). The host answers by writing the same value to the channel's done
// word after every output is written. With `tiered` set, record[j] is job j's host record (the
// source's host_table entry); otherwise the service reads its own layer bank. With `a8` set (a GGUF
// bank's call on the 8-bit activation route, MoeGgmlBank::a8), the jobs take the CPU route's 8-bit
// functions. With `a16` set (the call's experts on 16-bit activations, MoeExpertSource::activation), a W4A4
// service's jobs take the exact W4A16 route over the layer's decode scalars (CpuMissService::Layer::decode_scales).
struct alignas(64) MissRequest {
    std::uint32_t sequence;
    std::int32_t layer;
    std::int32_t jobs;
    std::int32_t tiered;
    std::int32_t a8;
    std::int32_t a16;
    std::int32_t columns; // x columns a message holds
    std::uint64_t record[kMaxCpuJobs];
    std::int32_t expert[kMaxCpuJobs];
    std::int32_t ncols[kMaxCpuJobs];
    std::int32_t column[kMaxCpuJobs][kMaxCpuColumns]; // x column of each of the job's columns, with kAdaptedColumn
};

// Whether a request names only what the host has: one of its layers, at most `max_jobs` jobs, experts below `experts` (0: not
// known) and x columns below `x_columns`. The service forms host addresses from these numbers, and they come from device memory,
// which a kernel's fault can damage. Column counts are the service's own check, job by job.
[[nodiscard]] inline bool request_valid(const MissRequest& r, int layers, int max_jobs, int experts, int x_columns) noexcept {
    if (r.layer < 0 || r.layer >= layers || r.jobs < 0 || r.jobs > max_jobs) { return false; }
    for (int j = 0; j < r.jobs; ++j) {
        if (r.expert[j] < 0 || (experts > 0 && r.expert[j] >= experts)) { return false; }
        const int columns = r.ncols[j] < 0 ? 0 : r.ncols[j] > kMaxCpuColumns ? kMaxCpuColumns : r.ncols[j];
        for (int c = 0; c < columns; ++c) {
            const std::int32_t at = r.column[j][c];
            if (at < 0 || (at & ~kAdaptedColumn) >= x_columns) { return false; }
        }
    }
    return true;
}

} // namespace infernix::ops::offloaded_moe
