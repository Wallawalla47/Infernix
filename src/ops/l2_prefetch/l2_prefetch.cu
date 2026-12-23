#include "infernix/ops/l2_prefetch.h"

#include "core/device.h"
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr int kThreads        = 128;
constexpr std::uint32_t kLine = 128; // what one prefetch instruction brings

struct Spans {
    const std::uint8_t* base[kL2PrefetchSpans];
    std::uint64_t stride[kL2PrefetchSpans];
    std::uint32_t runs[kL2PrefetchSpans];
    std::uint32_t first[kL2PrefetchSpans + 1]; // the lines of the spans before it; behind the last span: of all
    int count;
};

// The grid's threads take the lines in turn, in a span the first line of every run before their second. An instruction names no
// register, so nothing waits: an SM has as many lines on their way as its queue holds, and the grid's blocks set the rate.
__global__ void __launch_bounds__(kThreads) l2_prefetch_kernel(Spans spans) {
    pdl::wait_for_dependencies(); // its lines would compete with what the producer still reads
    const std::uint32_t step = gridDim.x * kThreads, all = spans.first[spans.count];
    int span = 0;
    for (std::uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < all; i += step) {
        while (i >= spans.first[span + 1]) { ++span; }
        const std::uint32_t at = i - spans.first[span], runs = spans.runs[span], line = at / runs;
        const std::uint8_t* address = spans.base[span] + static_cast<std::uint64_t>(at - line * runs) * spans.stride[span] + static_cast<std::uint64_t>(line) * kLine;
        asm volatile("prefetch.global.L2 [%0];" : : "l"(address));
    }
}

} // namespace

void l2_prefetch(std::span<const L2Span> wanted, cudaStream_t stream, int blocks) {
    if (blocks < 1) { throw std::invalid_argument("l2_prefetch: no blocks"); }
    if (wanted.size() > kL2PrefetchSpans) { throw std::invalid_argument("l2_prefetch: too many spans"); }
    Spans spans{};
    for (const L2Span& span : wanted) {
        if (span.data == nullptr || span.bytes == 0 || span.runs == 0) { continue; }
        if (span.runs > 1 && span.stride < span.bytes) { throw std::invalid_argument("l2_prefetch: overlapping runs"); }
        const auto address = reinterpret_cast<std::uintptr_t>(span.data);
        const bool aligned = address % kLine == 0 && (span.runs == 1 || span.stride % kLine == 0);
        // A run that may begin inside a line may end in one more.
        const std::size_t lines = ((span.bytes + kLine - 1) / kLine + (aligned ? 0 : 1)) * span.runs;
        if (lines > (std::size_t{1} << 26)) { throw std::invalid_argument("l2_prefetch: too large"); }
        spans.base[spans.count]      = static_cast<const std::uint8_t*>(span.data);
        spans.stride[spans.count]    = span.runs > 1 ? span.stride : 0;
        spans.runs[spans.count]      = span.runs;
        spans.first[spans.count + 1] = spans.first[spans.count] + static_cast<std::uint32_t>(lines);
        ++spans.count;
    }
    if (spans.count == 0) { return; }
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(blocks)), dim3(kThreads), 0, stream}, l2_prefetch_kernel, spans));
}

void append_weight(std::vector<L2Span>& spans, const Weight& weight) {
    const auto n = static_cast<std::size_t>(weight.n), k = static_cast<std::size_t>(weight.k);
    const auto rows = static_cast<std::uint32_t>(weight.n);
    // The decode tiles take all rows along K together, so what is there when they start is of use to every block of theirs.
    if (weight.layout == QuantLayout::BlockScaleK16M128x4) {
        // Codes by rows, K / 2 bytes each; scales by tiles of 128 rows, 512 bytes a 64 elements (nvfp4_a4_mma.cuh).
        spans.push_back({weight.scales, k / 64 * 512, k / 64 * 512, (rows + 127) / 128});
        spans.push_back({weight.qdata, k / 2, k / 2, rows});
    } else if (is_fp8_row(weight.qtype)) { // codes by rows, K bytes each; a word a row of scales is left to the kernel
        spans.push_back({weight.qdata, k, k, rows});
    } else if (weight.qtype == QType::Q8_G32_FP16 && weight.layout == QuantLayout::RowSplit) {
        const auto width = static_cast<std::size_t>(std::max(weight.padded_shape[1], weight.k));
        spans.push_back({weight.scales, n * (width / 32) * 2}); // a row's are a few sectors
        spans.push_back({weight.qdata, width, width, rows});
    } else {
        spans.push_back({weight.payload, weight.payload_bytes});
    }
}

} // namespace infernix::ops
