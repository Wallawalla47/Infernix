#pragma once

// The part of a layer's exact recent-key window (core/paged_kv_storage.h) that a snapshot keeps on the Host: the rows a
// sequence resumed at the snapshot's frontier F can read. Those are the sinks and the kKVWindowResumeTokens positions
// before F; the ring's other rows hold no position a query at or after F - 1 reads exactly, and a slot written before it
// is read gets its own row and tag.
//
// A layer's image is those rows of its five planes (K codes, V codes, K scales, V scales, tags), plane after plane, KV
// head after KV head and in slot order within a head, padded to 16 bytes. Which slots they are follows from F, so a
// restore passes the capture's. The copies are byte copies between the window and a segmented Host image: byte o of the
// packed image lives at segments[o / segment_bytes] + o % segment_bytes.

#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix {

// Positions before a frontier F that a sequence resumed there can read exactly: its first query is at F, or F - 1 in an
// MTP layer (its KV trails the text's by one position), and reads keys at most kKVWindowRecentTokens before it.
inline constexpr std::int32_t kKVWindowResumeTokens = kKVWindowRecentTokens + 1;
static_assert(kKVWindowResumeTokens <= kKVWindowRingTokens);
// A window image's rows of one KV head: the sinks, then the resume positions.
inline constexpr std::int32_t kKVWindowImageRows = kKVWindowSinkTokens + kKVWindowResumeTokens;
// One slot's bytes of one KV head: K and V codes, their FP16 group scales and the two tags.
inline constexpr std::size_t kKVWindowRowBytes =
    2U * kD256KVCacheHeadDim + 2U * kKVWindowGroups * sizeof(std::uint16_t) + 2U * sizeof(std::int32_t);

// Bytes of one layer's window image, a multiple of 16.
[[nodiscard]] constexpr std::size_t kv_window_image_bytes(std::int32_t kv_heads) noexcept {
    return (static_cast<std::size_t>(kKVWindowImageRows) * static_cast<std::size_t>(kv_heads) * kKVWindowRowBytes + 15U) /
           16U * 16U;
}

// Execution row `row` of a layer's window planes (its slots unset).
[[nodiscard]] PagedKVWindowView kv_window_row(const PagedKVWindowView& window, std::int32_t row);

// Bytes consecutive both in the window and in its image, `offset` bytes into the image.
struct KVWindowImageRun {
    std::byte* window  = nullptr;
    std::size_t offset = 0;
    std::size_t bytes  = 0;
};

// The image of `row` (kv_window_row, contiguous planes) at `frontier` as its fewest runs, in image order.
[[nodiscard]] std::vector<KVWindowImageRun> kv_window_image_runs(const PagedKVWindowView& row, std::uint32_t frontier);

// One layer's window row and where its image begins in the packed Host image.
struct KVWindowHostImage {
    PagedKVWindowView row;
    std::size_t offset = 0;
};

// Enqueues the copies of `windows` to (or from) the Host image as one batch (core/copy_batch.h); the legacy default
// stream and Host memory the driver does not map take one copy a run. Returns the driver calls made.
std::uint32_t copy_kv_windows_to_host(std::span<const KVWindowHostImage> windows, std::uint32_t frontier,
                                      std::span<std::byte* const> segments, std::size_t segment_bytes,
                                      cudaStream_t stream);
std::uint32_t copy_kv_windows_from_host(std::span<const KVWindowHostImage> windows, std::uint32_t frontier,
                                        std::span<const std::byte* const> segments, std::size_t segment_bytes,
                                        cudaStream_t stream);

} // namespace infernix
