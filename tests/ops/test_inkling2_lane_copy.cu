// Inkling 2's lane state copy (include/infernix/ops/inkling2_lane_copy.h) against an exact host oracle: every byte of
// every ring after the copy equals a host model's (the source lane's rows of the positions [max(first, end - ring_rows),
// end) on the target lane's rows, every head; every other byte, the other lanes' and the rows between heads included,
// unchanged). Rings of the model's shapes: the conv rings (32 positions, two heads of 2048 or 4608 bytes), a BF16
// window's K and V (16 heads of 1088 x 256 bytes), quantized window codes and side records (a strided subset of the
// planes), DSpark's caches (1152 positions) and Markov ring (16 positions of 4608 bytes), and odd strides and row bytes
// for every copy unit. Ranges: one position, a round's, ranges wrapping each ring's end, ranges longer than a ring,
// empty ones, both lane orders.

#include "infernix/ops/inkling2_lane_copy.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace ik = infernix::ops::inkling2;
using infernix::test::cuda_check;

namespace {

int g_failures = 0;

struct RingShape {
    const char* name;
    std::int32_t heads, ring_rows, row_bytes;
    std::int64_t head_pad, lane_pad; // bytes between heads and between lanes beyond the rows
    std::int64_t base_offset;        // the ring's offset in its buffer (alignment)
};

struct HostRing {
    RingShape shape;
    ik::LaneRing ring;
    std::uint8_t* buffer = nullptr; // device allocation holding the ring at buffer + base_offset
    std::size_t bytes    = 0;
    std::vector<std::uint8_t> model;
};

constexpr int kLanes = 3;

HostRing make_ring(const RingShape& s, std::mt19937& rng) {
    HostRing h{s, {}, nullptr, 0, {}};
    const std::int64_t head_stride = static_cast<std::int64_t>(s.ring_rows) * s.row_bytes + s.head_pad;
    const std::int64_t lane_stride = head_stride * s.heads + s.lane_pad;
    h.bytes                        = static_cast<std::size_t>(s.base_offset + lane_stride * kLanes);
    cuda_check(cudaMalloc(&h.buffer, h.bytes), "cudaMalloc");
    h.model.resize(h.bytes);
    for (auto& b : h.model) { b = static_cast<std::uint8_t>(rng()); }
    cuda_check(cudaMemcpy(h.buffer, h.model.data(), h.bytes, cudaMemcpyHostToDevice), "upload");
    h.ring = {h.buffer + s.base_offset, lane_stride, head_stride, s.heads, s.ring_rows, s.row_bytes};
    return h;
}

void model_copy(HostRing& h, int source, int target, int first, int end) {
    const ik::LaneRing& r = h.ring;
    const int lo          = std::max(first, end - r.ring_rows);
    for (int p = lo; p < end; ++p) {
        const std::int64_t row = static_cast<std::int64_t>(p % r.ring_rows) * r.row_bytes;
        for (int head = 0; head < r.heads; ++head) {
            const std::int64_t at = h.shape.base_offset + head * r.head_stride + row;
            std::memcpy(h.model.data() + at + target * r.lane_stride, h.model.data() + at + source * r.lane_stride,
                        static_cast<std::size_t>(r.row_bytes));
        }
    }
}

void check(const std::vector<HostRing>& rings, const char* label) {
    for (const HostRing& h : rings) {
        std::vector<std::uint8_t> got(h.bytes);
        cuda_check(cudaMemcpy(got.data(), h.buffer, h.bytes, cudaMemcpyDeviceToHost), "download");
        if (std::memcmp(got.data(), h.model.data(), h.bytes) != 0) {
            std::size_t at = 0;
            while (got[at] == h.model[at]) { ++at; }
            if (g_failures++ < 20) {
                std::fprintf(stderr, "FAIL: %s, ring %s: byte %zu differs (got %u, expected %u)\n", label, h.shape.name, at,
                             got[at], h.model[at]);
            }
        }
    }
}

void run_set(const std::vector<RingShape>& shapes, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<HostRing> rings;
    for (const RingShape& s : shapes) { rings.push_back(make_ring(s, rng)); }
    std::vector<ik::LaneRing> host;
    std::int32_t largest = 0;
    for (const HostRing& h : rings) {
        host.push_back(h.ring);
        largest = std::max(largest, h.ring.ring_rows);
    }
    ik::LaneRing* device = nullptr;
    cuda_check(cudaMalloc(&device, host.size() * sizeof(ik::LaneRing)), "cudaMalloc");
    cuda_check(cudaMemcpy(device, host.data(), host.size() * sizeof(ik::LaneRing), cudaMemcpyHostToDevice), "upload");

    struct Range {
        int source, target, first, end;
    };
    // A sync's incremental range, a round's columns wrapping the conv ring, one position, a range wrapping the window
    // ring's end, an empty range, ranges longer than every ring (a fresh owner's sync), promotion back, both orders.
    const std::vector<Range> ranges = {
        {0, 1, 100, 105},     {0, 2, 30, 62},  {1, 0, 63, 64},      {2, 0, 1080, 1100}, {0, 1, 500, 500},
        {0, 1, 0, 5000},      {2, 1, 3, 1300}, {1, 2, 2170, 2190},  {0, 2, 1151, 1153}, {2, 0, 17, 49},
        {1, 0, 4000, 4031},   {0, 1, 1, 2},    {2, 1, 9999, 10031},
    };
    char label[160];
    for (const Range& g : ranges) {
        ik::copy_lane_positions({device, static_cast<std::int32_t>(host.size()), largest, g.source, g.target, g.first, g.end},
                                nullptr);
        cuda_check(cudaDeviceSynchronize(), "copy_lane_positions");
        for (HostRing& h : rings) { model_copy(h, g.source, g.target, g.first, g.end); }
        std::snprintf(label, sizeof(label), "seed %u, lane %d -> %d, positions [%d, %d)", seed, g.source, g.target,
                      g.first, g.end);
        check(rings, label);
    }
    cuda_check(cudaFree(device), "cudaFree");
    for (HostRing& h : rings) { cuda_check(cudaFree(h.buffer), "cudaFree"); }
}

void expect_throw(const ik::LaneCopyArgs& a, const char* what) {
    bool threw = false;
    try {
        ik::copy_lane_positions(a, nullptr);
    } catch (const std::invalid_argument&) { threw = true; }
    if (!threw && g_failures++ < 20) { std::fprintf(stderr, "FAIL: %s was accepted\n", what); }
}

} // namespace

INFERNIX_OP_TEST(inkling2_lane_copy) {
    // The model's rings: a visit's key and value conv rings (one ring of two heads, 32 x 1024 BF16 apart), its attention
    // and MLP rings (32 x 2304), a BF16 window's K and V (16 heads of 1088 x 128 BF16), DSpark's caches and Markov ring.
    run_set({{"conv kv", 2, 32, 2048, 0, 0, 0},
             {"conv attention mlp", 2, 32, 4608, 0, 4096, 256},
             {"window bf16", 16, 1088, 256, 0, 0, 0},
             {"dspark cache", 8, 1152, 256, 0, 0, 0},
             {"dspark markov", 1, 16, 4608, 0, 0, 0}},
            20261207);
    // Quantized windows: int8 codes (128 bytes a row) and FP16 side records (2 or 4 bytes), a subset of the planes.
    run_set({{"window int8 codes", 24, 1088, 128, 0, 0, 0},
             {"window int8 side", 24, 1088, 4, 0, 0, 0},
             {"window bf16p side", 24, 1088, 2, 0, 0, 0}},
            20261208);
    // Every copy unit: rows, strides or bases aligned to 8, 4, 2 and 1 bytes only.
    run_set({{"unit 8", 3, 40, 24, 8, 8, 8},
             {"unit 4", 5, 33, 12, 4, 12, 4},
             {"unit 2", 2, 17, 6, 2, 2, 2},
             {"unit 1", 4, 29, 7, 3, 5, 1}},
            20261209);
    ik::LaneRing ring{};
    expect_throw({&ring, 1, 0, 0, 1, 0, 1}, "a zero largest ring");
    expect_throw({&ring, 1, 32, 1, 1, 0, 1}, "one lane as source and target");
    expect_throw({&ring, 1, 32, 0, 1, 5, 4}, "end < first");
    expect_throw({&ring, 1, 32, 0, 1, -1, 4}, "a negative first position");
    expect_throw({nullptr, 1, 32, 0, 1, 0, 4}, "no rings");
    std::printf(g_failures == 0 ? "PASS\n" : "FAILED (%d)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
