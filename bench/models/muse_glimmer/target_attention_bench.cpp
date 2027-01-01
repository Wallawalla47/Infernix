// Muse Glimmer 1.5's target attention (execution/target_attention_mma.h) alone, at the shapes
// prompt calls run: a global layer over INT8-G64 pages with the integer paths or without, and a
// window layer over the BF16 ring with the call's own rows beside it. With
// --nodes 1 the calls a drafted round makes instead: `rows` (a multiple of four, at most 128)
// columns of one lane's tree, a path.
//
//   infernix_muse_target_attention_bench [--rows 256,1024,2048] [--first 0,8192,26624] [--layer
//   0,1,2] [--repeat 12] [--nodes 0|1]
//
// Prints, for each shape, the median and least time of a launch on an idle card and the time of a
// launch among many (a run of launches divided by their count), the keys a second and the share of
// the card's product rate that the arithmetic needs.

#include "core/device.h"
#include "models/muse_glimmer/execution/target_attention_mma.h"
#include "models/muse_glimmer/geometry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::muse_glimmer;
using ops::inkling2::KvCodec;
using Word = std::uint16_t;

constexpr int kD = 128, kQ = 32, kKv = 2, kPage = 64;

std::vector<int> numbers(std::string_view text) {
    std::vector<int> out;
    while (!text.empty()) {
        const auto comma = text.find(',');
        const auto item  = text.substr(0, comma);
        int value        = 0;
        const auto [end, error] = std::from_chars(item.data(), item.data() + item.size(), value);
        if (error != std::errc{} || end != item.data() + item.size() || value < 0) { throw std::invalid_argument("expected numbers: " + std::string(text)); }
        out.push_back(value);
        text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    }
    return out;
}

template <class T, class F>
DeviceBuffer filled(std::size_t count, const F& value) {
    std::vector<T> host(count);
    for (std::size_t i = 0; i < count; ++i) { host[i] = value(i); }
    DeviceBuffer out(count * sizeof(T));
    CUDA_CHECK(cudaMemcpy(out.p, host.data(), out.bytes, cudaMemcpyHostToDevice));
    return out;
}

std::uint32_t mix(std::size_t i) {
    auto h = static_cast<std::uint32_t>(i) * 0x9E3779B1U;
    h      = (h ^ h >> 15) * 0x2C1B3C6DU;
    return h ^ h >> 13;
}
// BF16 values of about unit size, FP16 ones and signed bytes.
Word small_bf16(std::size_t i) { return static_cast<Word>((mix(i) & 0x807FU) | (0x7DU + (mix(i) >> 8 & 1U)) << 7); }
Word small_fp16(std::size_t i) { return static_cast<Word>((mix(i) & 0x83FFU) | (13U + (mix(i) >> 12 & 1U)) << 10); }
std::int8_t code(std::size_t i) { return static_cast<std::int8_t>(static_cast<int>(mix(i) % 255U) - 127); }

struct Times {
    double median, least, among;
};

template <class F>
Times measure(int repeat, const F& launch) {
    using Clock = std::chrono::steady_clock;
    cudaEvent_t begin{}, end{};
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    std::vector<double> alone;
    for (int i = 0; i < 3; ++i) { launch(); }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < repeat; ++i) {
        CUDA_CHECK(cudaEventRecord(begin));
        launch();
        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        alone.push_back(1e3 * ms);
    }
    std::ranges::sort(alone);
    const int many  = std::max(8, static_cast<int>(60e3 / std::max(alone[alone.size() / 2], 1.0))); // about 60 ms of them
    const auto from = Clock::now();
    for (int i = 0; i < many; ++i) { launch(); }
    CUDA_CHECK(cudaDeviceSynchronize());
    const double among = std::chrono::duration<double, std::micro>(Clock::now() - from).count() / many;
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    return {alone[alone.size() / 2], alone.front(), among};
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<int> widths{256, 1024, 2048}, firsts{0, 8192, 26624, 61440};
        std::vector<int> layers{0, 1, 2}; // window BF16, global INT8 in 16-bit arithmetic, global INT8 on integer cores
        int repeat = 12;
        bool nodes = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view name = argv[i];
            if (i + 1 >= argc) {
                throw std::invalid_argument(
                    "usage: --rows N,... --first N,... --layer 0|1|2,... --repeat N --nodes 0|1");
            }
            if (name == "--rows") {
                widths = numbers(argv[++i]);
            } else if (name == "--first") {
                firsts = numbers(argv[++i]);
            } else if (name == "--layer") {
                layers = numbers(argv[++i]);
            } else if (name == "--repeat") {
                repeat = std::max(1, numbers(argv[++i]).at(0));
            } else if (name == "--nodes") {
                nodes = numbers(argv[++i]).at(0) != 0;
            } else {
                throw std::invalid_argument("unknown option " + std::string(name));
            }
        }
        const int widest = std::ranges::max(widths), furthest = std::ranges::max(firsts), slots = (furthest + widest + kPage) / kPage * kPage;
        const int sms = prepare_target_attention();
        const auto n = [](std::int64_t rows, int heads) { return static_cast<std::size_t>(rows) * heads * kD; };
        const auto q = filled<Word>(n(widest, kQ), small_bf16), gate = filled<Word>(n(widest, kQ), small_bf16);
        const auto k = filled<Word>(n(widest, kKv), small_bf16), v = filled<Word>(n(widest, kKv), small_fp16);
        const auto codes = filled<std::int8_t>(n(slots, kKv), code), values = filled<std::int8_t>(n(slots, kKv), [](std::size_t i) { return code(i + 77); });
        const auto scales = filled<Word>(static_cast<std::size_t>(slots) * kKv * 2, [](std::size_t) { return Word{0x2000}; }); // FP16 2^-7
        const auto table  = filled<int>(static_cast<std::size_t>(slots / kPage), [&](std::size_t i) { return static_cast<int>((i * 37 + 5) % static_cast<std::size_t>(slots / kPage)); });
        const auto ring_k = filled<Word>(n(kTargetRingSlots, kKv), small_bf16),
                   ring_v = filled<Word>(n(kTargetRingSlots, kKv), small_fp16);
        constexpr int kMostNodes = static_cast<int>(kTargetNodeDepth), kBlock = 4;
        if (nodes && std::ranges::any_of(widths, [](int rows) {
                return rows == 0 || rows % kBlock != 0 || rows > kMostNodes;
            })) {
            throw std::invalid_argument("--nodes 1 needs rows of 4 to 128, multiples of 4");
        }
        const auto path = filled<std::uint8_t>(
            static_cast<std::size_t>(kMostNodes) * kTargetNodeDepth,
            [](std::size_t i) { return static_cast<std::uint8_t>(i % kTargetNodeDepth); });
        DeviceBuffer node_at(kMostNodes * 4), frontier(kMostNodes * 4), last(kMostNodes * 4),
            lane_of(kMostNodes * 4);
        CUDA_CHECK(cudaMemset(lane_of.p, 0, lane_of.bytes));
        const auto lane = filled<int>(1, [](std::size_t) { return 0; });
        DeviceBuffer out(n(widest, kQ) * 2), at(4), scratch(target_attention_scratch_bytes(static_cast<std::uint32_t>(widest)) + 256);
        auto* const aligned = reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(scratch.p) + 255) / 256 * 256);
        const auto word     = [](const DeviceBuffer& b) { return static_cast<const Word*>(b.p); };
        std::printf("%-22s%8s%8s%12s%12s%12s%14s\n", "layer", "rows", "first", "median us", "least us", "among us", "keys read/ns");
        for (const int first : firsts) {
            CUDA_CHECK(cudaMemcpy(at.p, &first, 4, cudaMemcpyHostToDevice));
            for (const int rows : widths) {
                for (const int form : layers) {
                    TargetAttentionCall call{word(q), static_cast<Word*>(out.p), word(gate), kQ * kD, word(ring_k), word(ring_v), word(k), word(v),
                                             static_cast<const int*>(at.p), static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(rows), true, true};
                    if (form != 0) {
                        call.window = call.ring = false;
                        call.trial_k = call.trial_v = nullptr;
                        call.codec       = KvCodec::Int8G64;
                        call.history_k   = word(codes);
                        call.history_v   = word(values);
                        call.history_ks  = word(scales);
                        call.history_vs  = word(scales);
                        call.lanes       = static_cast<const int*>(lane.p);
                        call.tables      = static_cast<const int*>(table.p);
                        call.pages_per_lane = static_cast<std::uint32_t>(slots / kPage);
                        call.int8_scores = call.pv8 = form == 2;
                    }
                    if (nodes) {
                        std::vector<int> at_(kMostNodes), first_(kMostNodes, first),
                            last_(kMostNodes, first + rows - 1);
                        for (int c = 0; c < kMostNodes; ++c) {
                            at_[static_cast<std::size_t>(c)] = first + c;
                        }
                        CUDA_CHECK(cudaMemcpy(node_at.p, at_.data(), node_at.bytes,
                                              cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(frontier.p, first_.data(), frontier.bytes,
                                              cudaMemcpyHostToDevice));
                        CUDA_CHECK(
                            cudaMemcpy(last.p, last_.data(), last.bytes, cudaMemcpyHostToDevice));
                        call.trial_k = call.trial_v = nullptr;
                        call.batch = static_cast<std::uint32_t>(rows / kBlock), call.rows = kBlock,
                        call.replayed   = true;
                        call.position   = static_cast<const int*>(frontier.p),
                        call.lanes      = static_cast<const int*>(lane_of.p);
                        call.ring_slots = call.lane_rows = kTargetRingSlots;
                        call.nodes                       = static_cast<const int*>(node_at.p),
                        call.lasts                       = static_cast<const int*>(last.p);
                        call.ancestors                   = static_cast<const std::uint8_t*>(path.p);
                    }
                    const auto t = measure(repeat, [&] { (void)target_attention(sms, call, aligned, scratch.bytes - 256, nullptr); });
                    double keys  = 0; // key rows the query rows read, both sides of the two heads
                    for (int p = first; p < first + rows; ++p) { keys += form == 0 ? std::min<int>(p + 1, kTargetWindow) : p + 1; }
                    std::printf("%-22s%8d%8d%12.1f%12.1f%12.1f%14.2f\n", form == 0 ? "window bf16" : form == 1 ? "global int8, 16 bits" : "global int8", rows, first, t.median, t.least,
                                t.among, keys / (1e3 * t.among));
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
