#include "core/kv_window_image.h"

#include "core/copy_batch.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace infernix {
namespace {

// Segment: std::byte* (copies to the Host) or const std::byte* (copies from it).
template <class Segment>
std::uint32_t copy_windows(std::span<const KVWindowHostImage> windows, std::uint32_t frontier,
                           std::span<Segment const> segments, std::size_t segment_bytes, cudaStream_t stream) {
    constexpr bool to_host = !std::is_const_v<std::remove_pointer_t<Segment>>;
    if (segment_bytes == 0) { throw std::invalid_argument("KV window Host image has empty segments"); }
    // No two runs of the windows share a byte, on the Device or in the image.
    std::optional<CopyBatch> batch;
    if (stream != nullptr) { batch.emplace(stream, CopyBatch::Destinations::Distinct); }
    std::uint32_t calls = 0;
    // A segment lies in one Host allocation, so one lookup gives every copy's operand in it.
    std::size_t mapped_segment = std::numeric_limits<std::size_t>::max();
    std::byte* mapped          = nullptr;
    for (const KVWindowHostImage& window : windows) {
        for (const KVWindowImageRun& run : kv_window_image_runs(window.row, frontier)) {
            for (std::size_t done = 0; done < run.bytes;) {
                const std::size_t at      = window.offset + run.offset + done;
                const std::size_t segment = at / segment_bytes;
                const std::size_t within  = at % segment_bytes;
                const std::size_t bytes   = std::min(run.bytes - done, segment_bytes - within);
                if (segment >= segments.size()) {
                    throw std::invalid_argument("KV window Host image is outside its segments");
                }
                if (segment != mapped_segment) {
                    mapped         = batch ? host_device_address(segments[segment]) : nullptr;
                    mapped_segment = segment;
                }
                std::byte* const device = run.window + done;
                const auto host         = segments[segment] + within;
                if constexpr (to_host) {
                    if (mapped != nullptr) {
                        batch->add(mapped + within, device, bytes);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream));
                        ++calls;
                    }
                } else {
                    if (mapped != nullptr) {
                        batch->add(device, mapped + within, bytes);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
                        ++calls;
                    }
                }
                done += bytes;
            }
        }
    }
    if (batch) {
        batch->flush();
        calls += batch->calls();
    }
    return calls;
}

} // namespace

PagedKVWindowView kv_window_row(const PagedKVWindowView& window, std::int32_t row) {
    return PagedKVWindowView{.k_codes  = window.k_codes.slice(3, row, 1),
                             .v_codes  = window.v_codes.slice(3, row, 1),
                             .k_scales = window.k_scales.slice(3, row, 1),
                             .v_scales = window.v_scales.slice(3, row, 1),
                             .tags     = window.tags.slice(3, row, 1),
                             .slots    = {}};
}

std::vector<KVWindowImageRun> kv_window_image_runs(const PagedKVWindowView& row, std::uint32_t frontier) {
    // The resume positions' ring rows start at (frontier - kKVWindowResumeTokens) mod the ring and may wrap: in slot
    // order a head keeps its sinks and the wrapped rows, which follow them, then the rows from the start.
    constexpr std::uint32_t kRing = kKVWindowRingTokens;
    const std::uint32_t start     = (frontier % kRing + kRing - kKVWindowResumeTokens) % kRing;
    const std::uint32_t tail      = std::min<std::uint32_t>(kKVWindowResumeTokens, kRing - start);
    struct Rows {
        std::size_t first = 0, count = 0;
    };
    const std::array<Rows, 2> kept{
        Rows{0, static_cast<std::size_t>(kKVWindowSinkTokens) + kKVWindowResumeTokens - tail},
        Rows{static_cast<std::size_t>(kKVWindowSinkTokens) + start, tail}};

    const std::int32_t heads = row.tags.ne[2];
    std::vector<KVWindowImageRun> out;
    std::size_t offset = 0;
    for (const Tensor& plane : {row.k_codes, row.v_codes, row.k_scales, row.v_scales, row.tags}) {
        if (plane.data == nullptr || plane.ne[1] != kKVWindowSlots || heads <= 0 || plane.ne[2] != heads ||
            plane.ne[3] != 1 || !plane.is_contiguous()) {
            throw std::invalid_argument("KV window image needs one row's contiguous window planes");
        }
        const auto row_bytes = static_cast<std::size_t>(plane.nb[1]);
        for (std::int32_t head = 0; head < heads; ++head) {
            std::byte* const base = static_cast<std::byte*>(plane.data) + static_cast<std::int64_t>(head) * plane.nb[2];
            for (const Rows& rows : kept) {
                std::byte* const at     = base + rows.first * row_bytes;
                const std::size_t bytes = rows.count * row_bytes;
                // A head's last slots are followed by the next head's sinks.
                if (!out.empty() && out.back().window + out.back().bytes == at) {
                    out.back().bytes += bytes;
                } else {
                    out.push_back({.window = at, .offset = offset, .bytes = bytes});
                }
                offset += bytes;
            }
        }
    }
    if (offset > kv_window_image_bytes(heads)) { throw std::logic_error("KV window image is larger than planned"); }
    return out;
}

std::uint32_t copy_kv_windows_to_host(std::span<const KVWindowHostImage> windows, std::uint32_t frontier,
                                      std::span<std::byte* const> segments, std::size_t segment_bytes,
                                      cudaStream_t stream) {
    return copy_windows<std::byte*>(windows, frontier, segments, segment_bytes, stream);
}

std::uint32_t copy_kv_windows_from_host(std::span<const KVWindowHostImage> windows, std::uint32_t frontier,
                                        std::span<const std::byte* const> segments, std::size_t segment_bytes,
                                        cudaStream_t stream) {
    return copy_windows<const std::byte*>(windows, frontier, segments, segment_bytes, stream);
}

} // namespace infernix
