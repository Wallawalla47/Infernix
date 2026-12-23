// The 16-bit experts' BF16 routes at Qwen4-35B-A3B's expert geometry: the prompt route below, and the narrow passes of decode and
// verification calls (NarrowA16::kBf16, cuda/narrow_b16_mma.cuh) at 1 to 32 columns over the same bank and without the shared job, under the
// same criteria, but that R's second placement is the bank read in place without frames and that I takes sub-calls of 1 to 24 of 32
// columns: a call of more than eight columns splits its larger experts into jobs of at most eight, so a column's jobs hold other columns
// in every one of them.
//
// The prompt route (WideA16::kBf16, cuda/wide_expert_b16.cu)
// (H 2048, I 512; NVFP4 W4A16 banks with the shared expert as the call's last job; docs/maintainer/qwen4_35b_a3b-design.md
// §9.4), through the layer route (moe_route at BF16 logits, moe_dispatch with the shared job, moe_experts) at 9, 16, 24,
// 160, 300, 1,024, 4,096 and 16,384 columns over 32 experts of skewed popularity (top 8): every job of the call takes
// the route, from one column to many 64-column tiles, on both tile shapes (16 columns through 256-column calls, 64
// beyond).
//
// Oracle: the expert's mathematics in FP64, the stored weights decoded independently (doubled E2M1 code times the
// scaled E4M3 block scale times 2^-10 times the expert's multiplier) against the BF16 x as given. Criteria, fixed before
// the first run (Inkling 2's b16 criteria, test_w4a4_b16.inl, at this geometry), on a sample of each call's routed
// entries (spread over the call, so few-column jobs are among them) and shared entries:
//   H  the route's BF16 h (the entry's h row of the call's workspace) within 2^-6 of max |h| of the FP64 h
//      h = silu(bf16(g)) bf16(u) from FP64 gate/up sums over the BF16 x (the BF16 boundaries from the oracle's values);
//   Y  each output within half a BF16 ulp of the FP64 down product over the route's own BF16 h plus
//      (K/16 + 5) 2^-23 sum_k |w_k h_k| (the FP32 chain over K = 512's 16-element blocks);
//   E  the outputs' RMS error against the FP64 chain (h rounded to BF16 at its boundary) at most 1.1 x that of the exact
//      route (the CPU engine's bits, which every exact GPU route gives) on the same entries.
//   R  repeat determinism and placement: a rerun, and every record staged through 64 device slots instead of read
//      from frames, give the first run's bits.
//   I  invariance (4,096 and 16,384 columns): sub-calls of 1, 5 and 24 of the call's columns (their experts then have
//      one to a few columns each, on the 16-column tiles) give each of those columns' routed and shared outputs the
//      bits the full call gave it.
//   F  a column holding an Inf (160 columns): its routed and shared outputs are the canonical NaN, and every other
//      column's outputs equal those of the same call without the Inf.

#include "ops/op_family.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/common/canonical_math.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cpu/w4a16_expert.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace canon    = infernix::ops::canon;
namespace moe      = infernix::ops::offloaded_moe;
namespace fixtures = infernix::test::offloaded_moe;
using infernix::DType;
using infernix::Tensor;
using infernix::test::cuda_check;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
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

using G                           = moe::Qwen4_35BExperts;
constexpr moe::ExpertShape kShape = moe::kShapeOf<G>;
constexpr int H = G::kHidden, I = G::kIntermediate;
constexpr int kExperts = 32, kTopK = 8;
constexpr int kRoutedSamples = 192, kSharedSamples = 32;

enum class Route { Prompt, Narrow };
constexpr int entries_a_token(Route route) { return route == Route::Prompt ? kTopK + 1 : kTopK; }

double bf16_value(std::uint16_t v) { return static_cast<double>(canon::bf16_to_f32(v)); }
double bf16_round(double v) { return bf16_value(canon::f32_to_bf16_rn(static_cast<float>(v))); }
double half_ulp(double v) {
    const double a = std::fabs(v);
    if (a < 0x1p-126) { return 0x1p-134; } // BF16's subnormal step / 2
    return std::ldexp(1.0, std::ilogb(a) - 8);
}

// The stored weight of row `row` at k as an integer (doubled code times scaled block scale); its value is this times
// 2^-10 times the expert's multiplier.
float weight_int(const std::uint8_t* matrix, int blocks, int row, int k) {
    const int rg = row / 16, r = row % 16, b = k / 16, kk = k % 16;
    const std::uint8_t* unit = matrix + (static_cast<std::size_t>(rg) * blocks + b) * moe::kUnitBytes;
    const std::uint8_t byte  = unit[32 * (kk / 4) + 4 * (r % 8) + kk % 4];
    const unsigned code      = r < 8 ? (byte & 15U) : (byte >> 4);
    return static_cast<float>(canon::e2m1_x2(code) * canon::e4m3_scaled(unit[128 + r]));
}

struct Decoded {
    std::vector<float> gate_up; // [2I][H], rows interleaved gate/up
    std::vector<float> down;    // [H][I]
};

Decoded decode(const fixtures::Expert& e) {
    Decoded d;
    d.gate_up.resize(static_cast<std::size_t>(2) * I * H);
    d.down.resize(static_cast<std::size_t>(H) * I);
    const std::uint8_t* gu = e.record.data();
    const std::uint8_t* dn = e.record.data() + kShape.gate_up_bytes();
    for (int row = 0; row < 2 * I; ++row) {
        for (int k = 0; k < H; ++k) { d.gate_up[static_cast<std::size_t>(row) * H + k] = weight_int(gu, kShape.gate_up_blocks(), row, k); }
    }
    for (int row = 0; row < H; ++row) {
        for (int k = 0; k < I; ++k) { d.down[static_cast<std::size_t>(row) * I + k] = weight_int(dn, kShape.down_blocks(), row, k); }
    }
    return d;
}

// FP64 h = silu(bf16(g)) bf16(u) of one column.
std::vector<double> fp64_h(const Decoded& d, const moe::ExpertScales& s, const std::uint16_t* x) {
    std::vector<double> xv(H), h(I);
    for (int k = 0; k < H; ++k) { xv[static_cast<std::size_t>(k)] = bf16_value(x[k]); }
    for (int i = 0; i < I; ++i) {
        const float* wg = &d.gate_up[static_cast<std::size_t>(2 * i) * H];
        const float* wu = wg + H;
        double g = 0.0, u = 0.0;
        for (int k = 0; k < H; ++k) {
            g += static_cast<double>(wg[k]) * xv[static_cast<std::size_t>(k)];
            u += static_cast<double>(wu[k]) * xv[static_cast<std::size_t>(k)];
        }
        const double gb = bf16_round(g * std::ldexp(1.0, -10) * s.alpha_gate);
        const double ub = bf16_round(u * std::ldexp(1.0, -10) * s.alpha_up);
        h[static_cast<std::size_t>(i)] = gb / (1.0 + std::exp(-gb)) * ub;
    }
    return h;
}

// FP64 y of the down matrix over h, and each row's sum |w h| (the chain bound's scale).
void fp64_down(const Decoded& d, const moe::ExpertScales& s, const std::vector<double>& h, std::vector<double>& y,
               std::vector<double>& magnitude) {
    y.assign(H, 0.0);
    magnitude.assign(H, 0.0);
    const double scale = std::ldexp(1.0, -10) * s.alpha_down;
    for (int row = 0; row < H; ++row) {
        const float* w = &d.down[static_cast<std::size_t>(row) * I];
        double acc = 0.0, mag = 0.0;
        for (int k = 0; k < I; ++k) {
            const double p = static_cast<double>(w[k]) * h[static_cast<std::size_t>(k)];
            acc += p;
            mag += std::fabs(p);
        }
        y[static_cast<std::size_t>(row)]         = acc * scale;
        magnitude[static_cast<std::size_t>(row)] = mag * scale;
    }
}

std::uint64_t fnv1a(const std::uint16_t* v, std::size_t n) {
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < n; ++i) { h = (h ^ v[i]) * 1099511628211ULL; }
    return h;
}

// Routes `columns` columns to top-8 distinct experts by popularity 1 / (rank + 1)^0.7: logits that make exactly those
// the top 8, and a shared-gate row. Each column's logits are its own (a sub-call's columns take theirs).
std::vector<float> routing_logits(std::mt19937& rng, int columns) {
    std::vector<double> weight(kExperts);
    for (int e = 0; e < kExperts; ++e) { weight[static_cast<std::size_t>(e)] = 1.0 / std::pow(e + 1.0, 0.7); }
    std::shuffle(weight.begin(), weight.end(), rng);
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(kExperts + 1) * columns);
    for (int t = 0; t < columns; ++t) {
        float* column = &logits[static_cast<std::size_t>(t) * (kExperts + 1)];
        for (int e = 0; e <= kExperts; ++e) { column[e] = n(rng); }
        std::vector<double> w = weight;
        for (int k = 0; k < kTopK; ++k) {
            std::discrete_distribution<int> pick(w.begin(), w.end());
            const int e                    = pick(rng);
            w[static_cast<std::size_t>(e)] = 0.0;
            column[e]                      = 20.0F + static_cast<float>(kTopK - k);
        }
    }
    return logits;
}

struct Bank {
    std::vector<fixtures::Expert> experts; // the routed experts, then the shared one
    std::uint8_t* d_frames_memory = nullptr;
    std::int32_t* d_frames        = nullptr; // every routed expert in frame e
    std::int32_t* d_no_frames     = nullptr;
    std::uint8_t* host            = nullptr;
    std::uint8_t* host_device     = nullptr;
    std::uint8_t* d_shared_record = nullptr;
    moe::ExpertScales* d_scales   = nullptr;
    std::uint8_t* d_staging       = nullptr;
    std::uint64_t stride          = 0;
};

Bank make_bank(std::mt19937& rng) {
    Bank b;
    b.stride = (kShape.record_bytes() + 4095) / 4096 * 4096;
    for (int e = 0; e <= kExperts; ++e) { b.experts.push_back(fixtures::random_a16_expert(rng, kShape)); }
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&b.host), b.stride * kExperts, cudaHostAllocMapped), "cudaHostAlloc");
    std::memset(b.host, 0, b.stride * kExperts);
    for (int e = 0; e < kExperts; ++e) {
        std::memcpy(b.host + e * b.stride, b.experts[static_cast<std::size_t>(e)].record.data(), kShape.record_bytes());
    }
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&b.host_device), b.host, 0), "cudaHostGetDevicePointer");
    cuda_check(cudaMalloc(&b.d_frames_memory, b.stride * kExperts), "cudaMalloc");
    cuda_check(cudaMemcpy(b.d_frames_memory, b.host, b.stride * kExperts, cudaMemcpyHostToDevice), "cudaMemcpy");
    std::vector<std::int32_t> frames(kExperts), none(kExperts, -1);
    for (int e = 0; e < kExperts; ++e) { frames[static_cast<std::size_t>(e)] = e; }
    b.d_frames        = device_copy(frames);
    b.d_no_frames     = device_copy(none);
    b.d_shared_record = device_copy(b.experts.back().record);
    std::vector<moe::ExpertScales> scales;
    for (const auto& e : b.experts) { scales.push_back(e.scales); }
    b.d_scales = device_copy(scales);
    cuda_check(cudaMalloc(&b.d_staging, b.stride * 64), "cudaMalloc");
    return b;
}

void free_bank(Bank& b) {
    cudaFree(b.d_frames_memory);
    cudaFree(b.d_frames);
    cudaFree(b.d_no_frames);
    cudaFree(b.d_shared_record);
    cudaFree(b.d_scales);
    cudaFree(b.d_staging);
    cudaFreeHost(b.host);
}

// One call's results: outputs [entries][H] by output column (t * k + slot, then k T + t), its BF16 h by dispatch
// position, and each output column's expert, token and dispatch position.
struct CallResult {
    std::vector<std::uint16_t> out, h;
    std::vector<int> expert_of, token_of, position_of;
};

// Routes and runs one call of `columns` columns (x [columns][H], logits [columns][E + 1]) on `route`; `other_place`: every record staged
// through device slots (the prompt route), or read in place without frames (the narrow one).
CallResult run_call(Route route, const Bank& bank, const std::vector<std::uint16_t>& x, const std::vector<float>& logits, int columns,
                    bool other_place, bool keep_h) {
    const bool narrow = route == Route::Narrow, staged = other_place && !narrow, frameless = other_place && narrow;
    auto* d_logits = device_copy(logits);
    auto* d_x      = device_copy(x);
    std::int32_t* d_ids = nullptr;
    float *d_weights = nullptr, *d_gate = nullptr;
    cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * kTopK * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_weights, sizeof(float) * kTopK * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_gate, sizeof(float) * columns), "cudaMalloc");
    infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {kTopK, columns}),
                                      Tensor(d_weights, DType::FP32, {kTopK, columns}), Tensor(d_gate, DType::FP32, {columns})};
    infernix::ops::moe_route(Tensor(d_logits, DType::FP32, {kExperts + 1, columns}), kTopK, routing, nullptr,
                             infernix::ops::RouterLogits::kBf16);
    infernix::ops::MoeExpertSource source{.frame_base    = frameless ? nullptr : bank.d_frames_memory,
                                          .frames        = other_place ? bank.d_no_frames : bank.d_frames,
                                          .host_records  = frameless ? bank.d_frames_memory : bank.host_device,
                                          .record_stride = bank.stride,
                                          .scales        = bank.d_scales,
                                          .staging_base  = bank.d_staging,
                                          .staging_slots = staged ? 64 : 0};
    source.activation    = moe::ExpertActivation::kA16;
    source.wide_a16      = narrow ? moe::WideA16::kExact : moe::WideA16::kBf16;
    source.narrow_a16    = narrow ? moe::NarrowA16::kBf16 : moe::NarrowA16::kExact;
    source.shape         = kShape;
    source.shared_expert = narrow ? -1 : kExperts;
    source.shared_record = narrow ? nullptr : bank.d_shared_record;
    const int entries = entries_a_token(route) * columns;
    void* d_dispatch  = nullptr;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(std::max(kExperts + 1, entries), entries)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, std::max(kExperts + 1, entries), entries);
    if (narrow) {
        dispatch.split_columns = infernix::ops::moe_split_columns(source, columns, entries);
        check(dispatch.split_columns == (columns > moe::kMaxColumns ? moe::kMaxColumns : 0), "a narrow call of more than eight columns splits");
    }
    infernix::ops::moe_dispatch(routing, kExperts, dispatch, nullptr, nullptr, /*shared_job=*/!narrow);
    const int max_jobs = narrow ? (dispatch.split_columns != 0 ? entries : std::min(kExperts, entries)) : std::min(kExperts, kTopK * columns) + 1;
    const std::size_t workspace_bytes = infernix::ops::moe_experts_workspace_bytes(
        kShape, max_jobs, entries, columns, moe::ExpertActivation::kA16, source.wide_a16);
    check(workspace_bytes <= infernix::ops::moe_experts_workspace_bytes(kShape, max_jobs, entries, columns,
                                                                        moe::ExpertActivation::kA16, moe::WideA16::kExact),
          "the BF16 prompt route's workspace fits the exact route's");
    void* d_workspace = nullptr;
    cuda_check(cudaMalloc(&d_workspace, workspace_bytes), "cudaMalloc");
    const moe::wide::ExpertsWorkspace layout = moe::wide::carve_experts_workspace(
        d_workspace, kShape, max_jobs, entries, columns, moe::ExpertActivation::kA16, source.wide_a16);
    std::uint16_t* d_out = nullptr;
    const std::size_t out_elements = static_cast<std::size_t>(H) * entries;
    cuda_check(cudaMalloc(&d_out, out_elements * sizeof(std::uint16_t)), "cudaMalloc");
    cuda_check(cudaMemset(d_out, 0xFF, out_elements * sizeof(std::uint16_t)), "cudaMemset");
    Tensor tx(d_x, DType::BF16, {H, columns});
    Tensor out(d_out, DType::BF16, {H, entries});
    infernix::ops::moe_experts(tx, dispatch, source, kTopK, max_jobs, d_workspace, out, nullptr);
    cuda_check(cudaDeviceSynchronize(), "moe_experts");
    CallResult r;
    r.out = host_copy(d_out, out_elements);
    if (keep_h) { // the narrow passes' rows lie further apart
        const std::size_t pitch = narrow ? moe::wide::A16Planes<G>::kHRowElements : I;
        const auto rows         = host_copy(reinterpret_cast<const std::uint16_t*>(layout.h_rows), pitch * entries);
        for (int p = 0; p < entries; ++p) { r.h.insert(r.h.end(), rows.begin() + static_cast<std::ptrdiff_t>(pitch * p), rows.begin() + static_cast<std::ptrdiff_t>(pitch * p + I)); }
    }
    const auto ids       = host_copy(d_ids, static_cast<std::size_t>(kTopK) * columns);
    const auto positions = host_copy(dispatch.entries, static_cast<std::size_t>(entries));
    r.expert_of.resize(static_cast<std::size_t>(entries));
    r.token_of.resize(static_cast<std::size_t>(entries));
    r.position_of.resize(static_cast<std::size_t>(entries));
    for (int i = 0; i < entries; ++i) {
        const bool shared = i >= kTopK * columns;
        r.expert_of[static_cast<std::size_t>(i)] = shared ? kExperts : ids[static_cast<std::size_t>(i)];
        r.token_of[static_cast<std::size_t>(i)]  = shared ? i - kTopK * columns : i / kTopK;
    }
    for (int p = 0; p < entries; ++p) { r.position_of[static_cast<std::size_t>(positions[static_cast<std::size_t>(p)])] = p; }
    cudaFree(d_out);
    cudaFree(d_workspace);
    cudaFree(d_dispatch);
    cudaFree(d_gate);
    cudaFree(d_weights);
    cudaFree(d_ids);
    cudaFree(d_x);
    cudaFree(d_logits);
    return r;
}

// The output columns of token t in a call of `columns` columns: its k routed ones, then the prompt route's shared one.
std::vector<int> token_outputs(Route route, int t, int columns) {
    std::vector<int> out;
    for (int k = 0; k < kTopK; ++k) { out.push_back(t * kTopK + k); }
    if (route == Route::Prompt) { out.push_back(kTopK * columns + t); }
    return out;
}

void run(Route route, const Bank& bank, int columns, std::mt19937& rng) {
    const bool prompt       = route == Route::Prompt;
    const std::string where = std::string(prompt ? "35B BF16 prompt route T " : "35B BF16 narrow passes T ") + std::to_string(columns);
    std::printf("== %s\n", where.c_str());
    const bool nonfinite = columns == (prompt ? 160 : 6) || (!prompt && columns == 24);
    const auto logits    = routing_logits(rng, columns);
    const auto x         = fixtures::wide_range_activations(rng, columns, H);
    auto x_run           = x;
    if (nonfinite) { x_run[5] = 0x7F80U; } // +Inf in column 0
    const int entries = entries_a_token(route) * columns;

    // R: the first run, a rerun and every record staged give the same bits.
    const CallResult first = run_call(route, bank, x_run, logits, columns, false, true);
    for (const bool staged : {false, true}) {
        const CallResult again = run_call(route, bank, x_run, logits, columns, staged, false);
        long differing         = 0;
        for (std::size_t i = 0; i < again.out.size(); ++i) { differing += again.out[i] != first.out[i]; }
        std::printf("   R %-18s: %ld outputs differ from the first run (fnv1a %016llx)\n",
                    !staged ? "frames, rerun" : prompt ? "64 staging slots" : "without frames", differing,
                    static_cast<unsigned long long>(fnv1a(again.out.data(), again.out.size())));
        check(differing == 0, where + ": outputs bit-identical on a rerun and with staged records");
    }

    // The samples: routed entries spread over the call (few-column jobs among them), shared entries.
    std::vector<int> routed, shared;
    for (int i = 0; i < entries; ++i) {
        if (nonfinite && first.token_of[static_cast<std::size_t>(i)] == 0) { continue; }
        (first.expert_of[static_cast<std::size_t>(i)] == kExperts ? shared : routed).push_back(i);
    }
    const auto spread = [](const std::vector<int>& all, int n) {
        std::vector<int> out;
        const std::size_t take = std::min<std::size_t>(all.size(), static_cast<std::size_t>(n));
        for (std::size_t s = 0; s < take; ++s) { out.push_back(all[s * all.size() / take]); }
        return out;
    };
    std::vector<int> samples = spread(routed, kRoutedSamples);
    for (const int i : spread(shared, kSharedSamples)) { samples.push_back(i); }

    // H, Y, E on the samples, grouped by expert (each decoded once), threads over experts.
    std::vector<double> h_ratio(samples.size(), 0.0), y_ratio(samples.size(), 0.0);
    std::vector<double> sq_route(samples.size(), 0.0), sq_exact(samples.size(), 0.0);
    std::vector<std::vector<std::size_t>> by_expert(kExperts + 1);
    for (std::size_t s = 0; s < samples.size(); ++s) {
        by_expert[static_cast<std::size_t>(first.expert_of[static_cast<std::size_t>(samples[s])])].push_back(s);
    }
    std::atomic<int> next{0};
    const auto work = [&] {
        for (int expert = next++; expert <= kExperts; expert = next++) {
            const auto& mine = by_expert[static_cast<std::size_t>(expert)];
            if (mine.empty()) { continue; }
            const fixtures::Expert& ex = bank.experts[static_cast<std::size_t>(expert)];
            const Decoded dec          = decode(ex);
            for (const std::size_t s : mine) {
                const int i = samples[s];
                const std::uint16_t* xc = &x[static_cast<std::size_t>(first.token_of[static_cast<std::size_t>(i)]) * H];
                const std::uint16_t* y  = &first.out[static_cast<std::size_t>(i) * H];
                const std::uint16_t* hr = &first.h[static_cast<std::size_t>(first.position_of[static_cast<std::size_t>(i)]) * I];
                const std::vector<double> h = fp64_h(dec, ex.scales, xc);
                double h_max = 0.0, h_err = 0.0;
                std::vector<double> h_route(I), h_bf16(I);
                for (int k = 0; k < I; ++k) {
                    h_max = std::max(h_max, std::fabs(h[static_cast<std::size_t>(k)]));
                    h_err = std::max(h_err, std::fabs(bf16_value(hr[k]) - h[static_cast<std::size_t>(k)]));
                    h_route[static_cast<std::size_t>(k)] = bf16_value(hr[k]);
                    h_bf16[static_cast<std::size_t>(k)]  = bf16_round(h[static_cast<std::size_t>(k)]);
                }
                h_ratio[s] = h_err / (std::ldexp(1.0, -6) * std::max(h_max, 1e-300));
                std::vector<double> y_down, magnitude;
                fp64_down(dec, ex.scales, h_route, y_down, magnitude);
                double worst = 0.0;
                for (int r = 0; r < H; ++r) {
                    const double want  = y_down[static_cast<std::size_t>(r)];
                    const double bound = half_ulp(want) + (I / 16.0 + 5.0) * 0x1p-23 * magnitude[static_cast<std::size_t>(r)];
                    worst = std::max(worst, std::fabs(bf16_value(y[r]) - want) / bound);
                }
                y_ratio[s] = worst;
                std::vector<double> y_chain, unused;
                fp64_down(dec, ex.scales, h_bf16, y_chain, unused);
                std::vector<std::uint16_t> cpu(H);
                const std::uint16_t* xp[1] = {xc};
                std::uint16_t* yp[1]       = {cpu.data()};
                moe::expert_forward_a16(moe::best_cpu_isa(), kShape, ex.record.data(), ex.scales, 1, xp, yp);
                for (int r = 0; r < H; ++r) {
                    const double want = y_chain[static_cast<std::size_t>(r)];
                    sq_route[s] += (bf16_value(y[r]) - want) * (bf16_value(y[r]) - want);
                    sq_exact[s] += (bf16_value(cpu[static_cast<std::size_t>(r)]) - want) *
                                   (bf16_value(cpu[static_cast<std::size_t>(r)]) - want);
                }
            }
        }
    };
    std::vector<std::thread> threads;
    for (unsigned w = 0; w < std::min(16U, std::max(1U, std::thread::hardware_concurrency())); ++w) { threads.emplace_back(work); }
    for (auto& t : threads) { t.join(); }
    double h_worst = 0.0, y_worst = 0.0, route_sq = 0.0, exact_sq = 0.0;
    for (std::size_t s = 0; s < samples.size(); ++s) {
        h_worst = std::max(h_worst, h_ratio[s]);
        y_worst = std::max(y_worst, y_ratio[s]);
        route_sq += sq_route[s];
        exact_sq += sq_exact[s];
    }
    const double rms_ratio = exact_sq > 0.0 ? std::sqrt(route_sq / exact_sq) : (route_sq > 0.0 ? 1e9 : 1.0);
    std::printf("   %zu routed and %zu shared entries sampled of %d\n", samples.size() - spread(shared, kSharedSamples).size(),
                spread(shared, kSharedSamples).size(), entries);
    std::printf("   H worst %.3f of 2^-6 max|h|; Y worst %.3f of half a BF16 ulp + (K/16 + 5) 2^-23 sum|w h|; "
                "E RMS against the FP64 chain %.4f x the exact route's\n",
                h_worst, y_worst, rms_ratio);
    check(!samples.empty(), where + ": the call has entries to check");
    check(h_worst <= 1.0, where + ": every sampled h within 2^-6 of max |h| of the FP64 h");
    check(y_worst <= 1.0, where + ": every sampled output within its bound of the FP64 down product over the route's h");
    check(rms_ratio <= 1.1, where + ": the outputs' RMS error at most 1.1 x the exact route's");

    // I: sub-calls of 1, 5 and 24 (the narrow passes: 1, 2, 5, 8 and 24) of the call's columns give those columns the full call's bits.
    if (columns >= (prompt ? 4096 : 32)) {
        for (const int n : prompt ? std::vector<int>{1, 5, 24} : std::vector<int>{1, 2, 5, 8, 24}) {
            std::vector<int> picked;
            for (int j = 0; j < n; ++j) { picked.push_back(static_cast<int>((static_cast<long long>(j) * 7919 + 13) % columns)); }
            std::vector<std::uint16_t> sub_x;
            std::vector<float> sub_logits;
            for (const int t : picked) {
                sub_x.insert(sub_x.end(), x_run.begin() + static_cast<std::ptrdiff_t>(t) * H,
                             x_run.begin() + static_cast<std::ptrdiff_t>(t + 1) * H);
                sub_logits.insert(sub_logits.end(), logits.begin() + static_cast<std::ptrdiff_t>(t) * (kExperts + 1),
                                  logits.begin() + static_cast<std::ptrdiff_t>(t + 1) * (kExperts + 1));
            }
            const CallResult sub = run_call(route, bank, sub_x, sub_logits, n, false, false);
            long differing = 0;
            for (int j = 0; j < n; ++j) {
                const std::vector<int> full_cols = token_outputs(route, picked[static_cast<std::size_t>(j)], columns);
                const std::vector<int> sub_cols  = token_outputs(route, j, n);
                for (std::size_t c = 0; c < full_cols.size(); ++c) {
                    differing += std::memcmp(&first.out[static_cast<std::size_t>(full_cols[c]) * H],
                                             &sub.out[static_cast<std::size_t>(sub_cols[c]) * H], H * 2) != 0;
                }
            }
            std::printf("   I a %2d-column sub-call: %ld of %d output columns differ from the full call's\n", n, differing,
                        n * entries_a_token(route));
            check(differing == 0, where + ": a column's outputs are the same in a sub-call of " + std::to_string(n) +
                                      " columns as in the full call");
        }
    }

    // F: the Inf column's outputs are the canonical NaN; every other column's are those of the call without it.
    if (nonfinite) {
        int nan_entries = 0;
        for (const int i : token_outputs(route, 0, columns)) {
            bool all_nan = true;
            for (int r = 0; r < H; ++r) { all_nan = all_nan && first.out[static_cast<std::size_t>(i) * H + r] == 0x7FC0U; }
            nan_entries += all_nan ? 1 : 0;
        }
        const CallResult clean = run_call(route, bank, x, logits, columns, false, false);
        long differing         = 0;
        for (int t = 1; t < columns; ++t) {
            for (const int i : token_outputs(route, t, columns)) {
                differing += std::memcmp(&first.out[static_cast<std::size_t>(i) * H],
                                         &clean.out[static_cast<std::size_t>(i) * H], H * 2) != 0;
            }
        }
        std::printf("   F the Inf column's outputs: %d of %d wholly canonical NaN; other columns differing from the "
                    "call without it: %ld\n",
                    nan_entries, entries_a_token(route), differing);
        check(nan_entries == entries_a_token(route), where + ": the non-finite column's outputs are the canonical NaN");
        check(differing == 0, where + ": a non-finite column changes no other column's outputs");
    }
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_b16) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (infernix::test::cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    try {
        std::mt19937 rng(20261205);
        Bank bank = make_bank(rng);
        for (const int columns : {9, 16, 24, 160, 300, 1024, 4096, 16384}) { run(Route::Prompt, bank, columns, rng); }
        for (const int columns : {1, 2, 3, 4, 6, 8, 9, 16, 24, 32}) { run(Route::Narrow, bank, columns, rng); }
        free_bank(bank);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("the 16-bit experts' BF16 routes at Qwen4-35B-A3B's geometry: all checks passed\n");
    return 0;
}
