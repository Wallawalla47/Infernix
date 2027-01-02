// The wide route of offloaded_sparse_moe (experts with more than eight columns in a call, design
// §8.5, §13, §16.1 row "wide") against its FP64 W4A4 oracle.
//
// Oracles and criteria (fixed before the first run):
//   C0  quantize_a4_codes against quantize_a4_block: the same scale word and e2m1_x2(code) == c2
//       for every element, on random, zero, saturating and subnormal-scale blocks (exact).
//   C1  The gate/up GEMM: each FP32 accumulator of the production kernel (read through a probe
//       epilogue) against the exact block sum S * 2^-20 of the stored weights and the canonical
//       A4(x) with the expert's gate/up input scale, |acc - S 2^-20| <= 2^-16 * sum |terms| 2^-20
//       (40 FP32 accumulation steps of the tensor core with an 8x margin; a layout error moves an
//       accumulator by whole terms).
//   C2  The down GEMM likewise, against the exact sum over A4(h), where h is formed on the host
//       from the C1 accumulators with the canonical boundaries (y = bf16(acc * alpha),
//       h = swiglu_bf16, A4 with the down input scale): checks the SwiGLU and A4 epilogue and the
//       h plane layout as well.
//   C3  The route's outputs equal bf16_rn(acc_down * alpha_down) of the C2 accumulators bit for bit.
//   C4  End to end against the FP64 chain (FP64 products of the exactly decoded weights and the
//       canonical A4 activations, BF16 at the semantic boundaries, FP64 SiLU): every wide entry's
//       relative L2 error <= 2^-4 (an A4 code of h may flip when a y lands next to a BF16 tie; one
//       flip of a block's largest element moves an output by up to ~3 %, a layout error by ~100 %);
//       the mean relative L2 error <= 1.25 x the canonical narrow arithmetic's + 1e-4; and the
//       share of clean entries (relative L2 <= 2^-8, the output rounding alone, no flipped code)
//       >= 0.9 x the narrow arithmetic's. The narrow arithmetic (the CPU engine on the same entry)
//       is the rounding-order control. Elementwise ulp criteria are not used: FP32 accumulation
//       leaves outputs near zero (|y| << sum |terms|) with large relative but tiny absolute errors.
//   C5  Experts with at most eight columns, and experts whose gate and up input scales differ,
//       keep the narrow route: equal to the CPU engine bit for bit.
//   C6  Placement invariance: outputs bit-identical for records in frames, staged through 3 or 64
//       slots, read zero-copy (bulk copies from mapped host memory, last, since only tests use it),
//       in the double-buffered prefill passes, and on a rerun.
#include "ops/wide_graph_check.cuh"
#include "ops/op_family.h"
#include "core/vmm_arena.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/common/canonical_math.h"
#include "ops/host_parallel.h"
#include "ops/offloaded_moe_a4r_oracle.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cpu/a4r_expert.h"
#include "ops/offloaded_sparse_moe/cpu/w4a16_expert.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.cuh"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

namespace canon    = infernix::ops::canon;
namespace moe      = infernix::ops::offloaded_moe;
namespace wide     = infernix::ops::offloaded_moe::wide;
namespace fixtures = infernix::test::offloaded_moe;
using infernix::DType;
using infernix::Tensor;
using infernix::test::cuda_check;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

template <class T> T* device_copy(const std::vector<T>& v) {
    T* p = nullptr;
    cuda_check(cudaMalloc(&p, v.size() * sizeof(T)), "cudaMalloc");
    cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    return p;
}

template <class T> std::vector<T> host_copy(const T* p, std::size_t n) {
    std::vector<T> v(n);
    cuda_check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");
    return v;
}

// ------------------------------------------------------------------------------------- C0

void test_codes_quantizer() {
    std::mt19937 rng(5);
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::uniform_real_distribution<float> lg(-14.0F, 2.0F);
    long mismatches = 0, blocks = 0;
    for (int trial = 0; trial < 200000; ++trial) {
        std::uint16_t v[16];
        const float magnitude = std::exp2(lg(rng));
        for (auto& x : v) { x = fixtures::to_bf16(n(rng) * magnitude); }
        if (trial % 97 == 0) { std::fill(std::begin(v), std::end(v), std::uint16_t{0}); }
        if (trial % 89 == 0) { v[trial % 16] = fixtures::to_bf16(-60000.0F); }
        const float scale = std::exp2(lg(rng)) * 1e-3F;
        const canon::A4Block block = canon::quantize_a4_block(v, scale);
        const canon::A4Codes codes = canon::quantize_a4_codes(v, scale);
        bool same = block.scale_word == codes.scale_word;
        for (int j = 0; j < 16; ++j) { same = same && canon::e2m1_x2(codes.code[j]) == block.c2[j]; }
        mismatches += same ? 0 : 1;
        ++blocks;
    }
    std::printf("C0 quantize_a4_codes vs quantize_a4_block: %ld mismatching blocks of %ld\n", mismatches, blocks);
    check(mismatches == 0, "C0: the A4 code quantizer equals the canonical block quantizer");
}

// ----------------------------------------------------------------------------------- oracles

// Row `row` of a record matrix (§6.2) decoded: doubled E2M1 values and the scaled E4M3 word.
struct DecodedRow {
    std::int8_t c2[2560];
    std::int32_t scale[160];
};

void decode_row(const std::uint8_t* matrix, int blocks, int row, DecodedRow& out) {
    const std::uint8_t* group = matrix + static_cast<std::size_t>(row / 16) * blocks * moe::kUnitBytes;
    const int r = row % 16, i = r % 8, shift = r < 8 ? 0 : 4;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* unit = group + static_cast<std::size_t>(b) * moe::kUnitBytes;
        for (int k = 0; k < 16; ++k) {
            const unsigned byte = unit[32 * (k / 4) + 4 * i + (k % 4)];
            out.c2[16 * b + k]  = static_cast<std::int8_t>(canon::e2m1_x2((byte >> shift) & 15U));
        }
        out.scale[b] = canon::e4m3_scaled(unit[128 + r]);
    }
}

// Exact S and sum |terms| of one row against one quantized vector.
void exact_sum(const DecodedRow& w, int blocks, const canon::A4Block* a, std::int64_t& s, double& magnitude) {
    s         = 0;
    magnitude = 0.0;
    for (int b = 0; b < blocks; ++b) {
        int p = 0;
        for (int k = 0; k < 16; ++k) { p += w.c2[16 * b + k] * a[b].c2[k]; }
        const std::int64_t term = static_cast<std::int64_t>(p) * w.scale[b] * a[b].scale_scaled;
        s += term;
        magnitude += std::fabs(static_cast<double>(term));
    }
}

std::vector<canon::A4Block> quantize(const std::uint16_t* v, int n, float scale) {
    std::vector<canon::A4Block> out(static_cast<std::size_t>(n / 16));
    for (int b = 0; b < n / 16; ++b) { out[static_cast<std::size_t>(b)] = canon::quantize_a4_block(v + 16 * b, scale); }
    return out;
}

double bf16_value(std::uint16_t h) { return static_cast<double>(canon::bf16_to_f32(h)); }

std::uint16_t bf16_of_double(double v) { return canon::f32_to_bf16_rn(static_cast<float>(v)); }

// The FP64 chain of §16.2 with BF16 at the semantic boundaries; the final output unrounded.
std::vector<double> fp64_expert(const fixtures::Expert& e, const std::uint16_t* x) {
    const std::uint8_t* gate_up = e.record.data();
    const std::uint8_t* down    = e.record.data() + moe::kGateUpBytes;
    const auto xg = quantize(x, moe::kHidden, e.scales.input_gate);
    const auto xu = quantize(x, moe::kHidden, e.scales.input_up);
    std::vector<std::uint16_t> h(moe::kIntermediate);
    DecodedRow row{};
    for (int i = 0; i < moe::kIntermediate; ++i) {
        std::int64_t s = 0;
        double magnitude = 0.0;
        decode_row(gate_up, moe::kGateUpBlocks, 2 * i, row);
        exact_sum(row, moe::kGateUpBlocks, xg.data(), s, magnitude);
        const double g = static_cast<double>(s) * 0x1p-20 * e.scales.alpha_gate;
        decode_row(gate_up, moe::kGateUpBlocks, 2 * i + 1, row);
        exact_sum(row, moe::kGateUpBlocks, xu.data(), s, magnitude);
        const double u  = static_cast<double>(s) * 0x1p-20 * e.scales.alpha_up;
        const double gb = bf16_value(bf16_of_double(g)), ub = bf16_value(bf16_of_double(u));
        h[static_cast<std::size_t>(i)] = bf16_of_double(gb / (1.0 + std::exp(-gb)) * ub);
    }
    const auto hq = quantize(h.data(), moe::kIntermediate, e.scales.input_down);
    std::vector<double> y(moe::kHidden);
    for (int r = 0; r < moe::kHidden; ++r) {
        std::int64_t s = 0;
        double magnitude = 0.0;
        decode_row(down, moe::kDownBlocks, r, row);
        exact_sum(row, moe::kDownBlocks, hq.data(), s, magnitude);
        y[static_cast<std::size_t>(r)] = static_cast<double>(s) * 0x1p-20 * e.scales.alpha_down;
    }
    return y;
}

std::vector<std::uint16_t> cpu_column(const fixtures::Expert& e, const std::uint16_t* x) {
    std::vector<std::uint16_t> y(moe::kHidden);
    const std::uint16_t* xp[1] = {x};
    std::uint16_t* yp[1]       = {y.data()};
    moe::expert_forward(moe::best_cpu_isa(), e.record.data(), e.scales, 1, xp, yp);
    return y;
}

struct Error {
    double relative_l2 = 0.0;
    bool clean         = true; // <= 2^-8: BF16 output rounding only
};

Error error_against(const std::uint16_t* y, const std::vector<double>& reference) {
    double diff = 0.0, norm = 0.0;
    for (std::size_t r = 0; r < reference.size(); ++r) {
        const double got = bf16_value(y[r]), want = reference[r];
        diff += (got - want) * (got - want);
        norm += want * want;
    }
    const double relative = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
    return {relative, relative <= 0x1p-8};
}

// ------------------------------------------------------------------------------------ probes

// Writes each valid FP32 accumulator unscaled: probe[(first + column) * rows + row]. T: the warp's
// 16-column MMA tiles (2: wide::Schedule; 4: wide::WarpTile64).
struct ProbeEpilogue {
    float* probe;
    int rows;

    template <int T>
    __device__ __forceinline__ void operator()(float (&acc)[T][wide::Schedule::kMmaRows][4], const wide::TileContext& ctx) const {
        using S = wide::Schedule;
#pragma unroll
        for (int m = 0; m < T; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int column = ctx.warp_m * 16 * T + m * 16 + ctx.group + 8 * half;
                if (column >= ctx.columns) { continue; }
                float* out = probe + static_cast<std::size_t>(ctx.first + column) * rows + ctx.row_block * S::kBlockRows;
#pragma unroll
                for (int r = 0; r < S::kMmaRows; ++r) {
                    const int row = wide::tile_row(ctx.warp_n, r, ctx.tig);
                    out[row]      = acc[m][r][2 * half];
                    out[row + 1]  = acc[m][r][2 * half + 1];
                }
            }
        }
    }
};

// ------------------------------------------------------------------------------------- layer

// Routes `columns` columns to `top_k` distinct experts each, drawn with the given popularity, by
// logits that make exactly those the top-k.
std::vector<float> routing_logits(std::mt19937& rng, int experts, int columns, int top_k,
                                  const std::vector<double>& weight) {
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(experts + 1) * columns);
    for (int t = 0; t < columns; ++t) {
        float* column = &logits[static_cast<std::size_t>(t) * (experts + 1)];
        for (int e = 0; e <= experts; ++e) { column[e] = n(rng); }
        std::vector<double> w = weight;
        for (int k = 0; k < top_k; ++k) {
            std::discrete_distribution<int> pick(w.begin(), w.end());
            const int e = pick(rng);
            w[static_cast<std::size_t>(e)] = 0.0;
            column[e]                      = 20.0F + static_cast<float>(top_k - k);
        }
    }
    return logits;
}

void test_layer(const char* name, int experts, int columns, int top_k, const std::vector<double>& weight,
                const std::vector<int>& split_experts, std::uint32_t seed) {
    std::printf("== %s: E=%d T=%d k=%d\n", name, experts, columns, top_k);
    std::mt19937 rng(seed);
    const std::size_t stride = moe::kRecordBytes;
    std::vector<fixtures::Expert> bank;
    std::vector<moe::ExpertScales> scales;
    for (int e = 0; e < experts; ++e) {
        const bool split = std::find(split_experts.begin(), split_experts.end(), e) != split_experts.end();
        bank.push_back(fixtures::random_expert(rng, split));
        scales.push_back(bank.back().scales);
    }
    std::uint8_t* host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    for (int e = 0; e < experts; ++e) { std::memcpy(host + stride * e, bank[static_cast<std::size_t>(e)].record.data(), stride); }
    std::uint8_t* host_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0), "cudaHostGetDevicePointer");
    std::vector<std::int32_t> frames(static_cast<std::size_t>(experts), -1);
    std::vector<std::uint8_t> frame_bytes;
    int resident = 0;
    for (int e = 0; e < experts; e += 3) {
        frames[static_cast<std::size_t>(e)] = resident++;
        frame_bytes.insert(frame_bytes.end(), bank[static_cast<std::size_t>(e)].record.begin(),
                           bank[static_cast<std::size_t>(e)].record.end());
    }
    auto* d_frame_base = device_copy(frame_bytes);
    auto* d_frames     = device_copy(frames);
    auto* d_scales     = device_copy(scales);

    const auto logits = routing_logits(rng, experts, columns, top_k, weight);
    auto* d_logits = device_copy(logits);
    std::int32_t* d_ids  = nullptr;
    float* d_weights     = nullptr;
    float* d_shared_gate = nullptr;
    cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_weights, sizeof(float) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_shared_gate, sizeof(float) * columns), "cudaMalloc");
    infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {top_k, columns}),
                                    Tensor(d_weights, DType::FP32, {top_k, columns}),
                                    Tensor(d_shared_gate, DType::FP32, {columns})};
    infernix::ops::moe_route(Tensor(d_logits, DType::FP32, {experts + 1, columns}), top_k, routing, nullptr);
    void* d_dispatch = nullptr;
    const int entries = top_k * columns;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, entries)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, entries);
    infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "dispatch");

    const auto x = fixtures::random_activations(rng, columns);
    auto* d_x    = device_copy(x);
    const auto ids     = host_copy(d_ids, static_cast<std::size_t>(entries));
    const auto offsets = host_copy(dispatch.offsets, static_cast<std::size_t>(experts) + 1);
    const auto order   = host_copy(dispatch.entries, static_cast<std::size_t>(entries));
    std::vector<int> counts(static_cast<std::size_t>(experts));
    int wide_experts = 0, wide_entries = 0, max_count = 0;
    for (int e = 0; e < experts; ++e) {
        counts[static_cast<std::size_t>(e)] = offsets[static_cast<std::size_t>(e) + 1] - offsets[static_cast<std::size_t>(e)];
        max_count = std::max(max_count, counts[static_cast<std::size_t>(e)]);
        if (moe::wide_route(counts[static_cast<std::size_t>(e)], scales[static_cast<std::size_t>(e)])) {
            ++wide_experts;
            wide_entries += counts[static_cast<std::size_t>(e)];
        }
    }
    std::printf("   %d wide experts with %d of %d entries; largest expert %d columns; %s warp tiles\n", wide_experts,
                wide_entries, entries, max_count,
                entries / std::min(experts, entries) >= wide::kWarpTile64MinColumns ? "64-token" : "32-token");
    // entry (t * k + slot) -> packed row p, and whether its expert is wide.
    std::vector<int> packed(static_cast<std::size_t>(entries));
    for (int p = 0; p < entries; ++p) { packed[static_cast<std::size_t>(order[static_cast<std::size_t>(p)])] = p; }
    auto expert_of = [&](int entry) { return ids[static_cast<std::size_t>(entry)]; };
    auto is_wide   = [&](int entry) {
        const int e = expert_of(entry);
        return moe::wide_route(counts[static_cast<std::size_t>(e)], scales[static_cast<std::size_t>(e)]);
    };
    auto x_of = [&](int entry) { return &x[static_cast<std::size_t>(entry / top_k) * moe::kHidden]; };

    const int max_jobs = std::min(experts, entries);
    std::uint8_t* d_staging = nullptr;
    cuda_check(cudaMalloc(&d_staging, stride * 64), "cudaMalloc");
    void* d_workspace = nullptr;
    cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(infernix::ops::offloaded_moe::kFlashNextShape, max_jobs, entries, columns, moe::ExpertActivation::kA4)), "cudaMalloc");
    std::uint16_t* d_out = nullptr;
    const std::size_t out_elements = static_cast<std::size_t>(moe::kHidden) * entries;
    cuda_check(cudaMalloc(&d_out, out_elements * sizeof(std::uint16_t)), "cudaMalloc");
    cudaStream_t side = nullptr;
    cudaEvent_t events[5] = {};
    cuda_check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "cudaStreamCreate");
    for (auto& event : events) { cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "event"); }

    struct Config {
        const char* name;
        int slots;
        bool overlap;
        bool fork;
    };
    // The first configuration is the reference (C3-C5) and is rerun before the probes, which reuse
    // its single pass and device-resident records; zero-copy runs last.
    const Config configs[] = {{"64 slots", 64, false, false},
                              {"3 slots", 3, false, false},
                              {"8 slots, prefill passes", 8, true, false},
                              {"64 slots, fork stream", 64, false, true},
                              {"zero-copy", 0, false, false},
                              {"64 slots, rerun", 64, false, false}};
    std::vector<std::uint16_t> first_outputs;
    for (const Config& config : configs) {
        cuda_check(cudaMemset(d_out, 0xFF, out_elements * sizeof(std::uint16_t)), "cudaMemset");
        cuda_check(cudaMemset(d_staging, 0, stride * 64), "cudaMemset");
        infernix::ops::MoeExpertSource source{.frame_base    = d_frame_base,
                                            .frames        = d_frames,
                                            .host_records  = host_device,
                                            .record_stride = stride,
                                            .scales        = d_scales,
                                            .staging_base  = config.slots > 0 ? d_staging : nullptr,
                                            .staging_slots = config.slots};
        if (config.overlap) {
            source.overlap_stream = side;
            for (int i = 0; i < 5; ++i) { source.overlap_events[i] = events[i]; }
        }
        if (config.fork) {
            source.fork_stream    = side;
            source.fork_events[0] = events[0];
            source.fork_events[1] = events[1];
        }
        Tensor tx(d_x, DType::BF16, {moe::kHidden, columns});
        Tensor out(d_out, DType::BF16, {moe::kHidden, entries});
        infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
        cuda_check(cudaDeviceSynchronize(), "moe_experts");
        const auto got = host_copy(d_out, out_elements);
        if (columns == 300 && first_outputs.empty()) {
            infernix::test::check_wide_graph(d_out, got, [&](cudaStream_t stream) {
                infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, stream);
            });
        }
        if (first_outputs.empty()) {
            first_outputs = got;
        } else {
            long differing = 0;
            for (std::size_t i = 0; i < got.size(); ++i) { differing += got[i] != first_outputs[i]; }
            std::printf("   C6 %-24s: %ld outputs differ from the first run\n", config.name, differing);
            check(differing == 0, "C6: outputs are bit-identical for every placement and pass layout");
        }
    }

    // C7: the Program's frames (and the prefill stream's lent ring) live in a VMM arena mapped in
    // 64 MiB chunks, so a record can straddle two separately mapped chunks. Frame 0 and staging slot
    // 1 are placed across chunk boundaries; outputs must not change.
    if (infernix::VmmArena::supported(0)) {
        constexpr std::size_t kChunk = 64ULL << 20;
        infernix::VmmArena arena(0, 6 * kChunk, kChunk);
        bool mapped = true;
        for (int c = 0; c < 6; ++c) { mapped = mapped && arena.map_chunk(); }
        check(mapped, "C7: the VMM arena maps its chunks");
        auto* base             = static_cast<std::uint8_t*>(arena.base());
        std::uint8_t* frames_v = base + kChunk - stride / 2;
        std::uint8_t* stage_v  = base + 2 * kChunk - stride - stride / 3;
        cuda_check(cudaMemcpy(frames_v, d_frame_base, frame_bytes.size(), cudaMemcpyDeviceToDevice), "copy frames");
        cuda_check(cudaDeviceSynchronize(), "settle frame copy before the side stream reads it");
        struct Placement {
            const char* name;
            const std::uint8_t* frames;
            std::uint8_t* staging;
            bool overlap;
        };
        for (const Placement& place : {Placement{"VMM frames across chunks", frames_v, d_staging, false},
                                       Placement{"VMM staging across chunks", d_frame_base, stage_v, false},
                                       Placement{"VMM both, prefill passes", frames_v, stage_v, true}}) {
            cuda_check(cudaMemset(d_out, 0xFF, out_elements * sizeof(std::uint16_t)), "cudaMemset");
            infernix::ops::MoeExpertSource source{.frame_base    = place.frames,
                                                .frames        = d_frames,
                                                .host_records  = host_device,
                                                .record_stride = stride,
                                                .scales        = d_scales,
                                                .staging_base  = place.staging,
                                                .staging_slots = place.overlap ? 8 : 64};
            if (place.overlap) {
                source.overlap_stream = side;
                for (int i = 0; i < 5; ++i) { source.overlap_events[i] = events[i]; }
            }
            Tensor tx(d_x, DType::BF16, {moe::kHidden, columns});
            Tensor out(d_out, DType::BF16, {moe::kHidden, entries});
            infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
            cuda_check(cudaDeviceSynchronize(), "moe_experts");
            const auto again = host_copy(d_out, out_elements);
            long differing   = 0;
            for (std::size_t i = 0; i < again.size(); ++i) { differing += again[i] != first_outputs[i]; }
            std::printf("   C7 %-26s: %ld outputs differ from the first run\n", place.name, differing);
            check(differing == 0, "C7: outputs do not depend on records straddling VMM chunks");
        }
        // The probes below reuse the 64-slot run's job records and A4(h) plane: run it again before
        // the arena (which those records would otherwise point into) is released.
        infernix::ops::MoeExpertSource source{.frame_base    = d_frame_base,
                                            .frames        = d_frames,
                                            .host_records  = host_device,
                                            .record_stride = stride,
                                            .scales        = d_scales,
                                            .staging_base  = d_staging,
                                            .staging_slots = 64};
        Tensor tx(d_x, DType::BF16, {moe::kHidden, columns});
        Tensor out(d_out, DType::BF16, {moe::kHidden, entries});
        infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
        cuda_check(cudaDeviceSynchronize(), "moe_experts");
    } else {
        std::printf("   C7 skipped: no VMM\n");
    }

    const std::vector<std::uint16_t>& got = first_outputs;
    // C5: narrow-route entries equal the CPU engine.
    {
        std::vector<long> mismatches(static_cast<std::size_t>(entries), 0);
        infernix::test::parallel_ranges(entries, infernix::test::host_thread_count(), [&](std::int64_t b, std::int64_t e) {
            for (std::int64_t entry = b; entry < e; ++entry) {
                if (is_wide(static_cast<int>(entry))) { continue; }
                const auto y = cpu_column(bank[static_cast<std::size_t>(expert_of(static_cast<int>(entry)))],
                                          x_of(static_cast<int>(entry)));
                for (int r = 0; r < moe::kHidden; ++r) {
                    mismatches[static_cast<std::size_t>(entry)] +=
                        y[static_cast<std::size_t>(r)] != got[static_cast<std::size_t>(entry) * moe::kHidden + r];
                }
            }
        });
        long total = 0;
        for (long m : mismatches) { total += m; }
        std::printf("   C5 narrow-route entries: %ld outputs differ from the CPU engine\n", total);
        check(total == 0, "C5: narrow-route experts (n <= 8 or split input scales) equal the CPU engine");
    }
    if (wide_entries == 0) {
        std::printf("   no wide entries\n");
    } else {
        // C1-C3: probes of both GEMMs over the 64-slot rerun's single pass: its job records (frames
        // and staging slots) and A4(h) plane are still in place.
        infernix::ops::MoeExpertSource source{.frame_base    = d_frame_base,
                                            .frames        = d_frames,
                                            .host_records  = host_device,
                                            .record_stride = stride,
                                            .scales        = d_scales,
                                            .staging_base  = d_staging,
                                            .staging_slots = 64};
        const auto layout = wide::carve_experts_workspace(d_workspace, moe::kFlashNextShape, max_jobs, entries, columns, moe::ExpertActivation::kA4,
                                                          moe::WideA16::kExact);
        Tensor tx(d_x, DType::BF16, {moe::kHidden, columns});
        Tensor out(d_out, DType::BF16, {moe::kHidden, entries});
        const wide::Call call = wide::prepare(tx, dispatch, source, top_k, max_jobs, max_jobs, layout, out, nullptr);
        float* d_probe_gu   = nullptr;
        float* d_probe_down = nullptr;
        cuda_check(cudaMalloc(&d_probe_gu, sizeof(float) * entries * 2 * moe::kIntermediate), "cudaMalloc");
        cuda_check(cudaMalloc(&d_probe_down, sizeof(float) * entries * moe::kHidden), "cudaMalloc");
        wide::launch<wide::Matrix::GateUp>(call, 0, ProbeEpilogue{d_probe_gu, 2 * moe::kIntermediate}, nullptr);
        wide::launch<wide::Matrix::Down>(call, 0, ProbeEpilogue{d_probe_down, moe::kHidden}, nullptr);
        cuda_check(cudaDeviceSynchronize(), "probes");
        const auto probe_gu   = host_copy(d_probe_gu, static_cast<std::size_t>(entries) * 2 * moe::kIntermediate);
        const auto probe_down = host_copy(d_probe_down, static_cast<std::size_t>(entries) * moe::kHidden);
        {
            // P5: the 64-token warp tile's accumulators are the 32-token schedule's bit for bit (every output
            // keeps its K-ordered MMA chain), at every call width.
            using T64 = wide::WarpTile64<wide::Schedule>;
            cuda_check(cudaMemset(d_probe_gu, 0xFF, sizeof(float) * entries * 2 * moe::kIntermediate), "cudaMemset");
            cuda_check(cudaMemset(d_probe_down, 0xFF, sizeof(float) * entries * moe::kHidden), "cudaMemset");
            wide::launch<wide::Matrix::GateUp, T64>(call, 0, ProbeEpilogue{d_probe_gu, 2 * moe::kIntermediate}, nullptr);
            wide::launch<wide::Matrix::Down, T64>(call, 0, ProbeEpilogue{d_probe_down, moe::kHidden}, nullptr);
            cuda_check(cudaDeviceSynchronize(), "T64 probes");
            const auto t64_gu   = host_copy(d_probe_gu, probe_gu.size());
            const auto t64_down = host_copy(d_probe_down, probe_down.size());
            long differing = 0;
            for (int entry = 0; entry < entries; ++entry) {
                if (!is_wide(entry)) { continue; }
                const std::size_t p = static_cast<std::size_t>(packed[static_cast<std::size_t>(entry)]);
                differing += std::memcmp(&t64_gu[p * 2 * moe::kIntermediate], &probe_gu[p * 2 * moe::kIntermediate],
                                         sizeof(float) * 2 * moe::kIntermediate) != 0;
                differing += std::memcmp(&t64_down[p * moe::kHidden], &probe_down[p * moe::kHidden],
                                         sizeof(float) * moe::kHidden) != 0;
            }
            std::printf("   P5 64-token warp tile: %ld wide entries' accumulators differ\n", differing);
            check(differing == 0, "P5: WarpTile64 accumulators equal the 32-token schedule's bit for bit");
        }

        std::vector<long> c1_bad(static_cast<std::size_t>(entries), 0), c2_bad(static_cast<std::size_t>(entries), 0),
            c3_bad(static_cast<std::size_t>(entries), 0);
        std::vector<double> c1_worst(static_cast<std::size_t>(entries), 0.0), c2_worst(static_cast<std::size_t>(entries), 0.0);
        std::vector<Error> wide_error(static_cast<std::size_t>(entries)), control_error(static_cast<std::size_t>(entries));
        infernix::test::parallel_ranges(entries, infernix::test::host_thread_count(), [&](std::int64_t b, std::int64_t e) {
            DecodedRow row{};
            for (std::int64_t entry64 = b; entry64 < e; ++entry64) {
                const int entry = static_cast<int>(entry64);
                if (!is_wide(entry)) { continue; }
                const auto& expert = bank[static_cast<std::size_t>(expert_of(entry))];
                const auto& sc     = expert.scales;
                const std::size_t p = static_cast<std::size_t>(packed[static_cast<std::size_t>(entry)]);
                const std::uint16_t* xe = x_of(entry);
                // C1
                const auto xq = quantize(xe, moe::kHidden, sc.input_gate);
                std::vector<std::uint16_t> h(moe::kIntermediate);
                for (int r = 0; r < 2 * moe::kIntermediate; ++r) {
                    std::int64_t s = 0;
                    double magnitude = 0.0;
                    decode_row(expert.record.data(), moe::kGateUpBlocks, r, row);
                    exact_sum(row, moe::kGateUpBlocks, xq.data(), s, magnitude);
                    const double acc  = probe_gu[p * 2 * moe::kIntermediate + static_cast<std::size_t>(r)];
                    const double diff = std::fabs(acc - static_cast<double>(s) * 0x1p-20);
                    const double tol  = 0x1p-16 * magnitude * 0x1p-20;
                    c1_bad[static_cast<std::size_t>(entry)] += diff > tol;
                    if (magnitude > 0.0) {
                        c1_worst[static_cast<std::size_t>(entry)] =
                            std::max(c1_worst[static_cast<std::size_t>(entry)], diff / (magnitude * 0x1p-20));
                    }
                }
                // h from the C1 accumulators with the canonical boundaries.
                for (int i = 0; i < moe::kIntermediate; ++i) {
                    const float g = probe_gu[p * 2 * moe::kIntermediate + 2 * static_cast<std::size_t>(i)];
                    const float u = probe_gu[p * 2 * moe::kIntermediate + 2 * static_cast<std::size_t>(i) + 1];
                    h[static_cast<std::size_t>(i)] =
                        canon::swiglu_bf16(canon::f32_to_bf16_rn(canon::mul_rn(g, sc.alpha_gate)),
                                           canon::f32_to_bf16_rn(canon::mul_rn(u, sc.alpha_up)));
                }
                const auto hq = quantize(h.data(), moe::kIntermediate, sc.input_down);
                // C2, C3
                for (int r = 0; r < moe::kHidden; ++r) {
                    std::int64_t s = 0;
                    double magnitude = 0.0;
                    decode_row(expert.record.data() + moe::kGateUpBytes, moe::kDownBlocks, r, row);
                    exact_sum(row, moe::kDownBlocks, hq.data(), s, magnitude);
                    const float acc   = probe_down[p * moe::kHidden + static_cast<std::size_t>(r)];
                    const double diff = std::fabs(static_cast<double>(acc) - static_cast<double>(s) * 0x1p-20);
                    c2_bad[static_cast<std::size_t>(entry)] += diff > 0x1p-16 * magnitude * 0x1p-20;
                    if (magnitude > 0.0) {
                        c2_worst[static_cast<std::size_t>(entry)] =
                            std::max(c2_worst[static_cast<std::size_t>(entry)], diff / (magnitude * 0x1p-20));
                    }
                    const std::uint16_t want = canon::f32_to_bf16_rn(canon::mul_rn(acc, sc.alpha_down));
                    c3_bad[static_cast<std::size_t>(entry)] +=
                        want != got[static_cast<std::size_t>(entry) * moe::kHidden + static_cast<std::size_t>(r)];
                }
                // C4
                const auto reference = fp64_expert(expert, xe);
                wide_error[static_cast<std::size_t>(entry)] =
                    error_against(&got[static_cast<std::size_t>(entry) * moe::kHidden], reference);
                const auto control = cpu_column(expert, xe);
                control_error[static_cast<std::size_t>(entry)] = error_against(control.data(), reference);
            }
        });
        long c1 = 0, c2 = 0, c3 = 0, within = 0, control_within = 0, over = 0;
        double worst1 = 0.0, worst2 = 0.0, sum = 0.0, control_sum = 0.0, worst = 0.0, control_worst = 0.0;
        for (int entry = 0; entry < entries; ++entry) {
            if (!is_wide(entry)) { continue; }
            const auto i = static_cast<std::size_t>(entry);
            c1 += c1_bad[i];
            c2 += c2_bad[i];
            c3 += c3_bad[i];
            worst1 = std::max(worst1, c1_worst[i]);
            worst2 = std::max(worst2, c2_worst[i]);
            sum += wide_error[i].relative_l2;
            control_sum += control_error[i].relative_l2;
            worst         = std::max(worst, wide_error[i].relative_l2);
            control_worst = std::max(control_worst, control_error[i].relative_l2);
            within += wide_error[i].clean;
            control_within += control_error[i].clean;
            over += wide_error[i].relative_l2 > 0x1p-4;
        }
        const double mean = sum / wide_entries, control_mean = control_sum / wide_entries;
        std::printf("   C1 gate/up accumulators: %ld of %ld outside the bound; worst |err| / sum|terms| = %.3g\n", c1,
                    static_cast<long>(wide_entries) * 2 * moe::kIntermediate, worst1);
        std::printf("   C2 down accumulators:    %ld of %ld outside the bound; worst |err| / sum|terms| = %.3g\n", c2,
                    static_cast<long>(wide_entries) * moe::kHidden, worst2);
        std::printf("   C3 down epilogue: %ld outputs differ from bf16(acc * alpha)\n", c3);
        std::printf("   C4 relative L2 vs FP64: wide mean %.3e worst %.3e (%ld entries > 2^-4); canonical narrow mean "
                    "%.3e worst %.3e\n",
                    mean, worst, over, control_mean, control_worst);
        std::printf("   C4 clean entries (relative L2 <= 2^-8): wide %ld, canonical narrow %ld of %d\n", within,
                    control_within, wide_entries);
        check(c1 == 0, "C1: gate/up accumulators within the FP32 accumulation bound of the exact sums");
        check(c2 == 0, "C2: down accumulators within the bound of the exact sums over the canonical A4(h)");
        check(c3 == 0, "C3: wide outputs are bf16_rn(acc * alpha_down)");
        check(over == 0, "C4: every wide entry within 2^-4 relative L2 of the FP64 chain");
        check(mean <= 1.25 * control_mean + 1e-4, "C4: mean error within the rounding-order control");
        check(static_cast<double>(within) >= 0.9 * static_cast<double>(control_within),
              "C4: clean entries no fewer than 0.9 x the rounding-order control's");
        cudaFree(d_probe_gu);
        cudaFree(d_probe_down);
    }

    for (auto event : events) { cudaEventDestroy(event); }
    cudaStreamDestroy(side);
    cudaFree(d_out);
    cudaFree(d_workspace);
    cudaFree(d_staging);
    cudaFree(d_x);
    cudaFree(d_dispatch);
    cudaFree(d_shared_gate);
    cudaFree(d_weights);
    cudaFree(d_ids);
    cudaFree(d_logits);
    cudaFree(d_scales);
    cudaFree(d_frames);
    cudaFree(d_frame_base);
    cudaFreeHost(host);
}

// ------------------------------------------------------------------------------ W4A16 layer
//
// The W4A16 routes (§16.2.1; wide_expert_a16.cuh for experts of more than eight columns), criteria
// fixed before the first run:
//   A1  Every entry, wide and narrow: equal to the CPU engine (expert_forward_a16, the exact canonical
//       arithmetic, qualified against FP64 in test_offloaded_moe_a16_cpu) bit for bit. A column with
//       `nonfinite` set holds an Inf, so its outputs are the canonical NaN on every route.
//   A2  Placement invariance: outputs bit-identical for every staging layout, the fork stream,
//       zero-copy records and a rerun.
// On an A4 residual route the wide experts take the two- or three-term A4 fast path (design §19.3.23):
//   X1  Narrow entries as A1. Each wide entry against the exact canonical arithmetic (the CPU engine):
//       two terms, relative L2 error <= 2^-5 and the mean over the wide entries <= 2^-7 (measured means
//       0.31-0.41 %, worst entry 2.0 %); three terms, <= 2^-6 and mean <= 2^-9 (measured means
//       0.09-0.10 %, worst 0.98 %), which two terms' means fail. One 4-bit term misses by several
//       percent and a layout or scale error by ~100 %. A non-finite column's outputs are the canonical
//       NaN.
//   A2  as above (the route depends on the data and the column count only).
// With the two-term narrow route (expert-a4-residual-decode, NarrowA16::kA4Residual):
//   N1  Narrow entries equal the CPU engine's two-term arithmetic (expert_forward_a4r) bit for bit,
//       so a CPU-served miss changes nothing, and the GPU route's outputs of up to 48 of them lie
//       within BF16 rounding of the FP64 expert on the decoded terms (offloaded_moe_a4r_oracle.h,
//       the CPU test's E4), checked on the GPU's own outputs.
//   N2  Beside two-term wide calls (the same term encoding, summed by the tensor cores in FP32 order
//       instead of exactly): each wide entry within 2^-7 relative L2 of the CPU's exact two-term sums
//       and their mean within 2^-10 (a few FP32 roundings and the BF16 flips they cause; an encoding
//       difference moves an entry by ~1 %). Wide entries beside exact wide calls keep A1.
void test_layer_a16(const char* name, int experts, int columns, int top_k, const std::vector<double>& weight,
                    std::uint32_t seed, bool nonfinite = false, moe::WideA16 route = moe::WideA16::kExact,
                    moe::NarrowA16 narrow = moe::NarrowA16::kExact) {
    const bool a4_residual = route == moe::WideA16::kA4Residual || route == moe::WideA16::kA4Residual3;
    const bool three       = route == moe::WideA16::kA4Residual3;
    const bool narrow_a4r  = narrow == moe::NarrowA16::kA4Residual;
    std::printf("== W4A16%s%s %s: E=%d T=%d k=%d\n", a4_residual ? (three ? " three-term" : " two-term") : "",
                narrow_a4r ? " (two-term narrow)" : "", name, experts, columns, top_k);
    std::mt19937 rng(seed);
    const std::size_t stride = moe::kRecordBytes;
    std::vector<fixtures::Expert> bank;
    std::vector<moe::ExpertScales> scales;
    for (int e = 0; e < experts; ++e) {
        bank.push_back(fixtures::random_a16_expert(rng));
        scales.push_back(bank.back().scales);
    }
    std::uint8_t* host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    for (int e = 0; e < experts; ++e) { std::memcpy(host + stride * e, bank[static_cast<std::size_t>(e)].record.data(), stride); }
    std::uint8_t* host_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0), "cudaHostGetDevicePointer");
    std::vector<std::int32_t> frames(static_cast<std::size_t>(experts), -1);
    std::vector<std::uint8_t> frame_bytes;
    int resident = 0;
    for (int e = 0; e < experts; e += 3) {
        frames[static_cast<std::size_t>(e)] = resident++;
        frame_bytes.insert(frame_bytes.end(), bank[static_cast<std::size_t>(e)].record.begin(),
                           bank[static_cast<std::size_t>(e)].record.end());
    }
    auto* d_frame_base = device_copy(frame_bytes);
    auto* d_frames     = device_copy(frames);
    auto* d_scales     = device_copy(scales);
    const auto logits  = routing_logits(rng, experts, columns, top_k, weight);
    auto* d_logits     = device_copy(logits);
    std::int32_t* d_ids  = nullptr;
    float* d_weights     = nullptr;
    float* d_shared_gate = nullptr;
    cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_weights, sizeof(float) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_shared_gate, sizeof(float) * columns), "cudaMalloc");
    infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {top_k, columns}),
                                    Tensor(d_weights, DType::FP32, {top_k, columns}),
                                    Tensor(d_shared_gate, DType::FP32, {columns})};
    infernix::ops::moe_route(Tensor(d_logits, DType::FP32, {experts + 1, columns}), top_k, routing, nullptr);
    void* d_dispatch = nullptr;
    const int entries = top_k * columns;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, entries)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, entries);
    infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "dispatch");
    auto x = fixtures::wide_range_activations(rng, columns);
    if (nonfinite) { x[5] = 0x7F80U; } // +Inf in column 0
    auto* d_x      = device_copy(x);
    const auto ids = host_copy(d_ids, static_cast<std::size_t>(entries));
    const auto offsets = host_copy(dispatch.offsets, static_cast<std::size_t>(experts) + 1);
    std::vector<int> counts(static_cast<std::size_t>(experts));
    int wide_entries = 0;
    for (int e = 0; e < experts; ++e) {
        counts[static_cast<std::size_t>(e)] = offsets[static_cast<std::size_t>(e) + 1] - offsets[static_cast<std::size_t>(e)];
        if (moe::wide_route(counts[static_cast<std::size_t>(e)], scales[static_cast<std::size_t>(e)])) {
            wide_entries += counts[static_cast<std::size_t>(e)];
        }
    }
    const bool t64 = a4_residual && entries / std::min(experts, entries) >= wide::kWarpTile64MinColumns;
    std::printf("   %d of %d entries on the wide route%s\n", wide_entries, entries, t64 ? "; 64-token warp tiles" : "");

    const int max_jobs = std::min(experts, entries);
    std::uint8_t* d_staging = nullptr;
    cuda_check(cudaMalloc(&d_staging, stride * 64), "cudaMalloc");
    void* d_workspace = nullptr;
    cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(infernix::ops::offloaded_moe::kFlashNextShape, max_jobs, entries, columns,
                                                                                 moe::ExpertActivation::kA16, route)),
               "cudaMalloc");
    std::uint16_t* d_out = nullptr;
    const std::size_t out_elements = static_cast<std::size_t>(moe::kHidden) * entries;
    cuda_check(cudaMalloc(&d_out, out_elements * sizeof(std::uint16_t)), "cudaMalloc");
    cudaStream_t side = nullptr;
    cudaEvent_t events[5] = {};
    cuda_check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "cudaStreamCreate");
    for (auto& event : events) { cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "event"); }
    struct Config {
        const char* name;
        int slots;
        bool overlap;
        bool fork;
    };
    const Config configs[] = {{"64 slots", 64, false, false},   {"3 slots", 3, false, false},
                              {"8 slots, prefill passes", 8, true, false}, {"64 slots, fork stream", 64, false, true},
                              {"zero-copy", 0, false, false},  {"64 slots, rerun", 64, false, false}};
    std::vector<std::uint16_t> first_outputs;
    for (const Config& config : configs) {
        cuda_check(cudaMemset(d_out, 0xFF, out_elements * sizeof(std::uint16_t)), "cudaMemset");
        cuda_check(cudaMemset(d_staging, 0, stride * 64), "cudaMemset");
        infernix::ops::MoeExpertSource source{.frame_base    = d_frame_base,
                                            .frames        = d_frames,
                                            .host_records  = host_device,
                                            .record_stride = stride,
                                            .scales        = d_scales,
                                            .activation    = moe::ExpertActivation::kA16,
                                            .wide_a16      = route,
                                            .narrow_a16    = narrow,
                                            .staging_base  = config.slots > 0 ? d_staging : nullptr,
                                            .staging_slots = config.slots};
        if (config.overlap) {
            source.overlap_stream = side;
            for (int i = 0; i < 5; ++i) { source.overlap_events[i] = events[i]; }
        }
        if (config.fork) {
            source.fork_stream    = side;
            source.fork_events[0] = events[0];
            source.fork_events[1] = events[1];
        }
        Tensor tx(d_x, DType::BF16, {moe::kHidden, columns});
        Tensor out(d_out, DType::BF16, {moe::kHidden, entries});
        infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
        cuda_check(cudaDeviceSynchronize(), "moe_experts");
        const auto got = host_copy(d_out, out_elements);
        if (columns == 300 && first_outputs.empty()) {
            infernix::test::check_wide_graph(d_out, got, [&](cudaStream_t stream) {
                infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, stream);
            });
        }
        if (first_outputs.empty()) {
            first_outputs = got;
        } else {
            long differing = 0;
            for (std::size_t i = 0; i < got.size(); ++i) { differing += got[i] != first_outputs[i]; }
            std::printf("   A2 %-24s: %ld outputs differ from the first run\n", config.name, differing);
            check(differing == 0, "A2: outputs are bit-identical for every placement and pass layout");
        }
    }

    // A1 (X1): per entry, the CPU engine.
    std::vector<long> mismatch(2, 0), checked(2, 0); // [narrow, wide]
    long nan_columns = 0;
    double worst = 0.0, sum = 0.0;
    long measured = 0;
    int oracle_checked = 0, oracle_bad = 0; // N1's FP64 check of narrow entries
    for (int entry = 0; entry < entries; ++entry) {
        const int e = ids[static_cast<std::size_t>(entry)];
        const fixtures::Expert& expert = bank[static_cast<std::size_t>(e)];
        const std::uint16_t* xc = &x[static_cast<std::size_t>(entry / top_k) * moe::kHidden];
        const int wide = moe::wide_route(counts[static_cast<std::size_t>(e)], scales[static_cast<std::size_t>(e)]) ? 1 : 0;
        // The CPU engine's arithmetic for this entry's route: the two-term sums for narrow entries under
        // the two-term narrow route and, beside it, for two-term wide entries (N2's reference); else exact.
        const bool two_term_cpu = narrow_a4r && (wide == 0 || a4_residual);
        std::vector<std::uint16_t> cpu(moe::kHidden);
        {
            const std::uint16_t* xp[1] = {xc};
            std::uint16_t* yp[1]       = {cpu.data()};
            if (two_term_cpu) {
                moe::expert_forward_a4r(moe::best_cpu_isa(), expert.record.data(), expert.scales, 1, xp, yp);
            } else {
                moe::expert_forward_a16(moe::best_cpu_isa(), moe::kFlashNextShape, expert.record.data(), expert.scales, 1,
                                        xp, yp);
            }
        }
        const std::uint16_t* got = &first_outputs[static_cast<std::size_t>(entry) * moe::kHidden];
        if (narrow_a4r && wide == 0 && oracle_checked < 48 && !(nonfinite && entry / top_k == 0)) {
            oracle_bad += fixtures::oracle_outliers(fixtures::oracle_expert(expert, xc), got);
            ++oracle_checked;
        }
        mismatch[static_cast<std::size_t>(wide)] += std::memcmp(got, cpu.data(), moe::kHidden * 2) != 0;
        ++checked[static_cast<std::size_t>(wide)];
        nan_columns += entry / top_k == 0 && got[0] == 0x7FC0U;
        if (a4_residual && wide == 1 && !(nonfinite && entry / top_k == 0)) {
            double err = 0.0, ref = 0.0;
            for (int i = 0; i < moe::kHidden; ++i) {
                const double r = canon::bf16_to_f32(cpu[static_cast<std::size_t>(i)]);
                const double d = canon::bf16_to_f32(got[i]) - r;
                err += d * d;
                ref += r * r;
            }
            const double rel = ref > 0.0 ? std::sqrt(err / ref) : std::sqrt(err);
            worst = std::max(worst, rel);
            sum += rel;
            ++measured;
        }
    }
    std::printf("   A1 entries differing from the CPU engine: narrow %ld of %ld, wide %ld of %ld\n", mismatch[0],
                checked[0], mismatch[1], checked[1]);
    if (narrow_a4r) {
        std::printf("   N1 narrow entries within the FP64 tolerance: %d outputs outside, of %d entries checked\n",
                    oracle_bad, oracle_checked);
        check(mismatch[0] == 0, "N1: every narrow entry equals the CPU engine's two-term arithmetic bit for bit");
        check(oracle_bad == 0, "N1: the GPU narrow outputs lie within BF16 rounding of the FP64 two-term expert");
    }
    if (narrow_a4r && a4_residual) {
        const double mean = measured > 0 ? sum / static_cast<double>(measured) : 0.0;
        std::printf("   N2 wide entries' relative L2 against the exact two-term sums: mean %.6f, worst %.6f (%ld entries)\n",
                    mean, worst, measured);
        check(worst <= std::ldexp(1.0, -7), "N2: every wide entry within 2^-7 of the exact two-term sums");
        check(mean <= std::ldexp(1.0, -10), "N2: the wide entries' mean within 2^-10 of the exact two-term sums");
    } else if (narrow_a4r) {
        check(mismatch[1] == 0, "A1: exact wide entries equal the CPU engine bit for bit");
    } else if (a4_residual) {
        const double mean = measured > 0 ? sum / static_cast<double>(measured) : 0.0;
        std::printf("   X1 wide entries' relative L2 against the exact arithmetic: mean %.5f, worst %.5f (%ld entries)\n",
                    mean, worst, measured);
        check(mismatch[0] == 0, "X1: every narrow W4A16 entry equals the CPU engine bit for bit");
        if (three) {
            check(worst <= std::ldexp(1.0, -6), "X1: every wide entry within 2^-6 relative L2 of the exact arithmetic");
            check(mean <= std::ldexp(1.0, -9), "X1: the wide entries' mean relative L2 within 2^-9");
        } else {
            check(worst <= std::ldexp(1.0, -5), "X1: every wide entry within 2^-5 relative L2 of the exact arithmetic");
            check(mean <= std::ldexp(1.0, -7), "X1: the wide entries' mean relative L2 within 2^-7");
        }
    } else {
        check(mismatch[0] == 0 && mismatch[1] == 0, "A1: every W4A16 entry equals the CPU engine bit for bit");
    }
    if (nonfinite) { check(nan_columns == top_k, "A1: the non-finite column's outputs are the canonical NaN"); }
    for (auto event : events) { cudaEventDestroy(event); }
    cudaStreamDestroy(side);
    cudaFree(d_out);
    cudaFree(d_workspace);
    cudaFree(d_staging);
    cudaFree(d_x);
    cudaFree(d_dispatch);
    cudaFree(d_shared_gate);
    cudaFree(d_weights);
    cudaFree(d_ids);
    cudaFree(d_logits);
    cudaFree(d_scales);
    cudaFree(d_frames);
    cudaFree(d_frame_base);
    cudaFreeHost(host);
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_wide) {
    // Unbuffered, so a failing case's last progress line survives a crash.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_codes_quantizer();
    if (infernix::test::cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return g_failures == 0 ? 77 : 1;
    }
    try {
        // Popular experts over several 64-column tiles, medium ones in one, rare ones (n <= 8) and
        // two with split input scales on the narrow route.
        std::vector<double> popularity(20, 3.0);
        popularity[0] = popularity[1] = 8.0;
        for (int e = 16; e < 20; ++e) { popularity[static_cast<std::size_t>(e)] = 0.05; }
        test_layer("prefill mix", 20, 300, 4, popularity, {5, 12}, 23);
        // Boundaries: every expert at exactly 9 columns (the narrowest wide expert), and 65 columns
        // (a full tile plus one).
        test_layer("n = 9", 4, 9, 4, std::vector<double>(4, 1.0), {}, 29);
        test_layer("n = 65", 2, 65, 2, std::vector<double>(2, 1.0), {}, 31);
        // A verification-width call: 10 columns at top-10 over 12 experts.
        test_layer("T = 10", 12, 10, 10, std::vector<double>(12, 1.0), {}, 37);
        // The cases above run the 32-token warp tiles; two experts of 600 columns each (nine full tiles and
        // a partial one) run the 64-token ones (kWarpTile64MinColumns on average).
        static_assert(2 * 600 / 2 >= wide::kWarpTile64MinColumns && 4 * 300 / 20 < wide::kWarpTile64MinColumns);
        test_layer("n = 600", 2, 600, 2, std::vector<double>(2, 1.0), {}, 71);
        // W4A16 (§16.2.1): the same prefill mix, the 9- and 65-column boundaries (one with an Inf in
        // a column), and a verification width.
        test_layer_a16("prefill mix", 20, 300, 4, popularity, 41);
        test_layer_a16("n = 9", 4, 9, 4, std::vector<double>(4, 1.0), 43);
        test_layer_a16("n = 65", 2, 65, 2, std::vector<double>(2, 1.0), 47, true);
        test_layer_a16("T = 10", 12, 10, 10, std::vector<double>(12, 1.0), 53);
        // The two- and three-term A4 fast paths of the W4A16 wide route (§19.3.23): the same cases.
        for (const moe::WideA16 route : {moe::WideA16::kA4Residual, moe::WideA16::kA4Residual3}) {
            test_layer_a16("prefill mix", 20, 300, 4, popularity, 41, false, route);
            test_layer_a16("n = 9", 4, 9, 4, std::vector<double>(4, 1.0), 43, false, route);
            test_layer_a16("n = 65", 2, 65, 2, std::vector<double>(2, 1.0), 47, true, route);
            test_layer_a16("T = 10", 12, 10, 10, std::vector<double>(12, 1.0), 53, false, route);
            test_layer_a16("n = 600", 2, 600, 2, std::vector<double>(2, 1.0), 73, false, route);
        }
        // The two-term narrow route (expert-a4-residual-decode), beside exact and two-term wide calls:
        // decode (one column, ten experts), MTP verification widths, the mix and the boundaries.
        constexpr auto kNarrow = moe::NarrowA16::kA4Residual;
        for (const moe::WideA16 route : {moe::WideA16::kExact, moe::WideA16::kA4Residual}) {
            test_layer_a16("decode", 64, 1, 10, std::vector<double>(64, 1.0), 61, false, route, kNarrow);
            test_layer_a16("T = 4", 64, 4, 10, std::vector<double>(64, 1.0), 67, false, route, kNarrow);
            test_layer_a16("T = 10", 12, 10, 10, std::vector<double>(12, 1.0), 53, false, route, kNarrow);
            test_layer_a16("prefill mix", 20, 300, 4, popularity, 41, false, route, kNarrow);
            test_layer_a16("n = 9", 4, 9, 4, std::vector<double>(4, 1.0), 43, true, route, kNarrow);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all offloaded_moe wide-route checks passed\n");
    return 0;
}
