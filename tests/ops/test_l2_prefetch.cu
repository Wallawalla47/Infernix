// l2_prefetch writes nothing and returns nothing, so what it did shows only in the time of the loads behind it: a load that finds its
// line in L2 takes about 350 cycles, one that does not about 850 (RTX 5090). One thread times a load of each of some lines: those the
// spans cover must be there, those between their runs must not. The threshold comes from the same lines read cold and read again.
//
// A kernel whose loads the compiler had removed passed every other check there was, and the timelines of five models with it
// (22 December 2026): the Op cost its blocks' time and brought nothing.

#include "core/weight.h"
#include "infernix/ops/l2_prefetch.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr std::size_t kLine = 128;
int g_failures              = 0;

void check(bool ok, const std::string& what) {
    if (ok) { return; }
    ++g_failures;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

// Every second sector of `words`, read and written, so that L2 holds nothing else.
__global__ void flush_kernel(std::uint32_t* words, std::int64_t count) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; 8 * i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        words[8 * i] += 1U;
    }
}

// The cycles of a load of each line, one after the other: the branch on the word waits for it before the clock is read.
__global__ void probe_kernel(const std::uint8_t* base, const std::uint32_t* lines, int count, std::uint32_t* cycles, std::uint32_t* sink) {
    for (int i = 0; i < count; ++i) {
        const std::uint32_t* at = reinterpret_cast<const std::uint32_t*>(base + static_cast<std::size_t>(lines[i]) * kLine);
        __syncthreads();
        const std::uint32_t start = clock();
        std::uint32_t word;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(word) : "l"(at) : "memory");
        if (word == 0xDEADBEEFU) { *sink = word; }
        cycles[i] = clock() - start;
    }
}

class Probe {
public:
    explicit Probe(std::size_t bytes) : data_(bytes), others_(std::size_t{512} << 20), sink_(4) {
        std::vector<std::uint8_t> fill(bytes);
        std::mt19937 rng(5);
        for (auto& b : fill) { b = static_cast<std::uint8_t>(rng() % 200U); } // never 0xDEADBEEF
        cuda_check(cudaMemcpy(data_.p, fill.data(), bytes, cudaMemcpyHostToDevice), "fill");
        cuda_check(cudaMemset(others_.p, 0, others_.bytes), "others");
        content_ = std::move(fill);
        // What a hit and a miss take, over lines all through the buffer.
        std::vector<std::uint32_t> sample;
        for (std::uint32_t line = 0; line < bytes / kLine; line += 17) { sample.push_back(line); }
        flush();
        auto cold = cycles(sample), warm = cycles(sample);
        std::sort(cold.begin(), cold.end()), std::sort(warm.begin(), warm.end());
        const auto miss = cold[cold.size() / 2], hit = warm[warm.size() / 2];
        threshold_ = (miss + hit) / 2;
        std::printf("a hit takes %u cycles, a miss %u (medians of %zu lines)\n", hit, miss, sample.size());
        check(miss > hit + hit / 2, "the probe does not tell a hit from a miss");
    }
    [[nodiscard]] std::uint8_t* data() { return static_cast<std::uint8_t*>(data_.p); }
    [[nodiscard]] std::size_t bytes() const { return data_.bytes; }

    void flush() {
        flush_kernel<<<1024, 256>>>(static_cast<std::uint32_t*>(others_.p), static_cast<std::int64_t>(others_.bytes / 4));
        cuda_check_last_launch("flush");
        cuda_synchronize();
    }
    // The part of `lines` that is in L2; they are afterwards.
    [[nodiscard]] double present(const std::vector<std::uint32_t>& lines) {
        const auto took = cycles(lines);
        return static_cast<double>(std::count_if(took.begin(), took.end(), [&](std::uint32_t c) { return c < threshold_; })) / static_cast<double>(took.size());
    }
    void unchanged(const std::string& what) {
        std::vector<std::uint8_t> now(content_.size());
        cuda_check(cudaMemcpy(now.data(), data_.p, now.size(), cudaMemcpyDeviceToHost), "read");
        check(now == content_, what + ": the memory changed");
    }

private:
    std::vector<std::uint32_t> cycles(const std::vector<std::uint32_t>& lines) {
        const auto at = to_device(lines);
        DeviceBuffer out(lines.size() * sizeof(std::uint32_t));
        probe_kernel<<<1, 1>>>(data(), static_cast<const std::uint32_t*>(at.p), static_cast<int>(lines.size()), static_cast<std::uint32_t*>(out.p),
                               static_cast<std::uint32_t*>(sink_.p));
        cuda_check_last_launch("probe");
        cuda_synchronize();
        return from_device<std::uint32_t>(out.p, lines.size());
    }

    DeviceBuffer data_, others_, sink_;
    std::vector<std::uint8_t> content_;
    std::uint32_t threshold_ = 0;
};

// What the spans cover, by bytes.
std::vector<bool> covered(const std::vector<ops::L2Span>& spans, const std::uint8_t* base, std::size_t bytes) {
    std::vector<bool> lines(bytes / kLine);
    for (const ops::L2Span& s : spans) {
        if (s.data == nullptr || s.bytes == 0) { continue; }
        const auto from = static_cast<std::size_t>(static_cast<const std::uint8_t*>(s.data) - base);
        for (std::uint32_t r = 0; r < s.runs; ++r) {
            const std::size_t first = from + r * s.stride;
            for (std::size_t line = first / kLine; line * kLine < first + s.bytes; ++line) { lines.at(line) = true; }
        }
    }
    return lines;
}

void arrives(Probe& probe, const std::string& what, const std::vector<ops::L2Span>& spans, int blocks, cudaStream_t stream) {
    const auto wanted = covered(spans, probe.data(), probe.bytes());
    std::vector<std::uint32_t> in, out;
    for (std::uint32_t line = 0; line < wanted.size(); ++line) {
        const bool beside = !wanted[line] && ((line > 0 && wanted[line - 1]) || (line + 1 < wanted.size() && wanted[line + 1]));
        if (wanted[line]) { in.push_back(line); }
        else if (!beside) { out.push_back(line); } // an unaligned run may bring the line next to it
    }
    std::mt19937 rng(9);
    for (auto* lines : {&in, &out}) {
        std::shuffle(lines->begin(), lines->end(), rng);
        lines->resize(std::min<std::size_t>(lines->size(), 4000));
    }
    probe.flush();
    ops::l2_prefetch(spans, stream, blocks);
    cuda_check(cudaStreamSynchronize(stream), "l2_prefetch");
    const double others = out.empty() ? 0.0 : probe.present(out), asked = probe.present(in);
    std::printf("%s, %d blocks: %.1f %% of the lines asked for are there, %.1f %% of the others\n", what.c_str(), blocks, 100 * asked, 100 * others);
    // A prefetch is a hint: with more blocks asking than kL2PrefetchBlocks the device drops some (96 to 100 % of a run's lines came with 16 blocks,
    // all of them with 8, twelve runs each, 22 December 2026).
    check(asked >= (blocks > ops::kL2PrefetchBlocks ? 0.90 : 0.99), what + ": lines asked for are missing");
    check(others <= 0.05, what + ": other lines came too");
}

template <class F>
void refuses(const std::string& what, F&& call) {
    bool threw = false;
    try {
        call();
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, what + " was taken");
}

// The spans of a matrix against its rows' bytes: whole they are its codes and scales and nothing else, a front every row's first codes.
void fronts(Probe& probe) {
    constexpr std::int32_t kRows = 512, kColumns = 2048;
    const auto total = [](const std::vector<ops::L2Span>& spans, const void* from, std::size_t bytes) {
        std::size_t sum = 0;
        for (const ops::L2Span& s : spans) {
            const auto* p = static_cast<const std::uint8_t*>(s.data);
            const auto* b = static_cast<const std::uint8_t*>(from);
            if (p >= b && p + (s.runs - 1) * s.stride + s.bytes <= b + bytes) { sum += s.bytes * s.runs; }
        }
        return sum;
    };
    Weight w;
    w.ndim     = 2;
    w.shape[0] = w.padded_shape[0] = w.n = kRows;
    w.shape[1] = w.padded_shape[1] = w.k = kColumns;
    const std::size_t cells = static_cast<std::size_t>(kRows) * kColumns;
    w.qdata                 = probe.data();
    w.scales                = probe.data() + 2 * cells;
    w.payload               = probe.data();
    struct Format {
        const char* name;
        QType qtype;
        QuantLayout layout;
        std::size_t codes, scales;
    };
    for (const Format f : {Format{"nvfp4", QType::NVFP4, QuantLayout::BlockScaleK16M128x4, cells / 2, cells / 16},
                           Format{"Q8", QType::Q8_G32_FP16, QuantLayout::RowSplit, cells, cells / 16}}) {
        w.qtype         = f.qtype;
        w.layout        = f.layout;
        w.payload_bytes = f.codes + f.scales;
        std::vector<ops::L2Span> spans;
        ops::append_weight(spans, w);
        check(total(spans, w.qdata, f.codes) == f.codes && total(spans, w.scales, f.scales) == f.scales, std::string(f.name) + ": the spans are not its codes and scales");
    }
    w.qtype  = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.payload_bytes = 2 * cells;
    std::vector<ops::L2Span> spans;
    ops::append_weight(spans, w);
    check(spans.size() == 1 && spans[0].data == w.payload && spans[0].bytes == 2 * cells, "a matrix of another format is its payload");
}

void run() {
    Probe probe(std::size_t{16} << 20);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const std::uint8_t* const at = probe.data();
    for (const int blocks : {1, ops::kL2PrefetchBlocks, 16}) {
        arrives(probe, "one run", {{at + (3 << 20), std::size_t{4} << 20}}, blocks, stream);
        arrives(probe, "the fronts of 1,000 rows", {{at, 768, 5120, 1000}}, blocks, stream);
    }
    arrives(probe, "runs across lines", {{at + 72, 1000, 3000, 2000}}, ops::kL2PrefetchBlocks, stream);
    arrives(probe, "runs of less than a line", {{at + 32, 32, 1024, 5000}}, ops::kL2PrefetchBlocks, stream);
    arrives(probe, "several spans, empty ones between", {{at, 100000}, {nullptr, 4096}, {at + (1 << 20), 0}, {at + (2 << 20), 256, 2048, 700}, {at + (8 << 20), 1, 0, 1}, {at + (9 << 20), 2048, 4096, 900}},
            ops::kL2PrefetchBlocks, stream);
    std::vector<ops::L2Span> most;
    for (std::size_t i = 0; i < ops::kL2PrefetchSpans; ++i) { most.push_back({at + i * (std::size_t{200} << 10), 9000 + 128 * i}); }
    arrives(probe, "as many spans as it takes", most, ops::kL2PrefetchBlocks, stream);
    ops::l2_prefetch({}, stream);
    probe.unchanged("after the prefetches");
    refuses("a span too many", [&] { ops::l2_prefetch(std::vector<ops::L2Span>(ops::kL2PrefetchSpans + 1, {at, 128}), stream); });
    refuses("overlapping runs", [&] { ops::l2_prefetch(std::vector<ops::L2Span>{{at, 256, 128, 4}}, stream); });
    refuses("no blocks", [&] { ops::l2_prefetch(std::vector<ops::L2Span>{{at, 256}}, stream, 0); });
    fronts(probe);
    cudaStreamDestroy(stream);
}

} // namespace

INFERNIX_OP_TEST(l2_prefetch) {
    try {
        run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("l2_prefetch: %s\n", g_failures == 0 ? "all checks passed" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
