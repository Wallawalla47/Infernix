// The W4A4 expert routes (--expert-a4-activations: canonical A4 of x and h with each expert's stored input scales,
// docs/maintainer/qwen3_8-flash-next-design.md §16.2) at Qwen4-35B-A3B's expert geometry (H 2048, I 512;
// docs/maintainer/qwen4_35b_a3b-design.md §9.4), with Flash-Next's (H 2560, I 640) as the control that the oracle
// below agrees with its qualified kernels. Through the layer route (moe_route at BF16 logits, moe_dispatch with the
// shared expert as the call's last job, moe_experts) over 32 routed experts of skewed popularity (top 8) plus the
// shared one, in the Qwen4 Program's resident mode (every record read in place from a device bank, no frame, no
// staging slot), from frames and staged through 64 device slots: decode and verification calls of 1 to 8 columns, and
// 24, 65, 160, 1,024, 4,096 and 16,384 columns (wide jobs on the grouped mxf4nvf4 GEMM, from 4,096 columns on the
// 64-token warp tiles). Narrow jobs take the tensor-core narrow kernels (at 2048/512 in calls of any width, at
// Flash-Next's in calls of at most 8 columns, the one-column kernels beside wide jobs); a bank whose experts' gate and
// up scales differ in places takes the one-column kernels at every width. A 35B bank whose every expert shares its gate and
// up input scale takes the per-column A4(x) encode, under the same criteria: with a scale of its own for every expert
// (QUASAR's checkpoint), and with one gate and one down scale for the routed experts of a layer (NVIDIA's and
// RadixArk's; the shared expert keeping its own).
//
// Oracle: each expert's records decoded independently (doubled E2M1 code times the scaled E4M3 block scale, the
// rg16 unit layout read byte by byte), x and h quantized by the canonical A4 rule (canon::quantize_a4_block, ModelOpt's
// rule in binary32; qualified against its grid enumeration and tools/flash_next/a4_reference.py elsewhere), the exact
// integer sums S of every row, and from them:
//   - the canonical arithmetic: y = bf16(fl32(S) 2^-20 alpha) at each projection, h = swiglu_bf16(y_gate, y_up);
//   - the FP64 chain: FP64 products of the decoded weights and the A4 activations, BF16 at the semantic boundaries
//     (y_gate, y_up, h), FP64 SiLU, the final output unrounded.
// Criteria, fixed before the first run (the bounds of test_offloaded_moe_wide's C1-C5 for Flash-Next's W4A4 route):
//   N  narrow entries (at most eight columns, or an expert whose gate and up input scales differ) on the canonical
//      kernels (Flash-Next's, and a split-scale bank's): the canonical arithmetic's bits, every sampled entry (every
//      entry of a call of at most eight columns). Qwen4-35B-A3B's shared-scale narrow entries take the block-scaled FP4
//      kernels (narrow_a4_fp4.cuh), the wide route's arithmetic: they take G, D and E as wide entries do, and W;
//   G  wide entries' A4(h) as the gate/up GEMM's epilogue stores it in the call's h plane: relative L2 of the decoded
//      codes times scales against the canonical A4(h) <= 2^-4 per entry and <= 2^-6 on average (an h code flips only
//      where FP32 accumulation moves y across a BF16 or E2M1 boundary; a layout or scale error moves ~100 %);
//   D  wide entries' outputs against the exact down sums over the route's own A4(h): every element inside
//      [bf16(v - b), bf16(v + b)] for v = S 2^-20 alpha, b = 2^-16 sum|terms| 2^-20 |alpha| + 2^-23 |v| (32 to 40
//      FP32 tensor-core accumulation steps with an 8x margin, then the alpha product);
//   E  wide entries end to end against the FP64 chain: relative L2 <= 2^-4 per entry, the mean <= 1.25 x the canonical
//      arithmetic's mean + 1e-4, and entries within 2^-8 (the output rounding alone) no fewer than 0.9 x the canonical
//      arithmetic's;
//   R  repeat determinism and placement: the outputs of a rerun, from frames and staged through 64 slots, equal the
//      resident run's bit for bit (each expert's route depends on its column count and stored scales only);
//   F  non-finite inputs (+Inf and NaN in two columns at 3 and 160 columns) take the canonical A4 rule's saturation
//      and code on every route: narrow entries keep N, wide entries G, D and E;
//   W  (Qwen4-35B-A3B, shared-scale bank, calls of more than eight columns) the FP4 narrow entries equal, bit for bit,
//      the same call's outputs with every job on the wide grouped GEMM (MoeDispatch::route_offsets giving every
//      expert a reference count above kMaxColumns): an expert's bits do not follow its column count.
//   X  (Qwen4-35B-A3B, shared-scale banks, calls of more than eight columns) every dispatched entry's A4(x) row as the
//      per-column encode stores it equals, byte for byte, the canonical codes and scale words of its column at its
//      own expert's input scale;
//   Q  the shared-reciprocal quotients that encode takes (canon::a4_quotient) get the E2M1 codes of the correctly
//      rounded divisions, for every significand of a BF16 value and of a divisor, and at the edges of their range.
// The shared expert's entries are sampled apart (kSharedSamples), so the shared job is checked at every width. The
// 35B shared-scale banks also run wide widths without a shared job (the engine's calls: the shared expert is dense
// beside the call), where every narrow job joins the wide tiles and no narrow kernel runs (N, G, D, E, R, W and X hold).

#include "ops/op_family.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/common/canonical_math.h"
#include "ops/common/four_over_six.cuh"
#include "ops/offloaded_moe_fixtures.h"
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

constexpr int kExperts = 32, kTopK = 8;
constexpr int kWideSamples = 160, kSharedSamples = 32, kNarrowSamples = 256;

double bf16_value(std::uint16_t v) { return static_cast<double>(canon::bf16_to_f32(v)); }
std::uint16_t bf16_of_double(double v) { return canon::f32_to_bf16_rn(static_cast<float>(v)); }

// One matrix of a record decoded: doubled E2M1 codes [rows][K] and scaled E4M3 block scales [rows][K / 16].
struct DecodedMatrix {
    int rows = 0, k = 0;
    std::vector<std::int8_t> c2;
    std::vector<std::int32_t> scale;
};

DecodedMatrix decode(const std::uint8_t* matrix, int rows, int k) {
    const int blocks = k / 16;
    DecodedMatrix d{rows, k, std::vector<std::int8_t>(static_cast<std::size_t>(rows) * k),
                    std::vector<std::int32_t>(static_cast<std::size_t>(rows) * blocks)};
    for (int row = 0; row < rows; ++row) {
        const int r = row % 16;
        const std::uint8_t* group = matrix + static_cast<std::size_t>(row / 16) * blocks * moe::kUnitBytes;
        for (int b = 0; b < blocks; ++b) {
            const std::uint8_t* unit = group + static_cast<std::size_t>(b) * moe::kUnitBytes;
            for (int kk = 0; kk < 16; ++kk) {
                // Element kk of row r: byte 32 (kk / 4) + 4 (r % 8) + kk % 4, the low nibble for rows 0-7.
                const std::uint8_t byte = unit[32 * (kk / 4) + 4 * (r % 8) + kk % 4];
                d.c2[static_cast<std::size_t>(row) * k + 16 * b + kk] =
                    static_cast<std::int8_t>(canon::e2m1_x2(r < 8 ? (byte & 15U) : (byte >> 4)));
            }
            d.scale[static_cast<std::size_t>(row) * blocks + b] = canon::e4m3_scaled(unit[128 + r]);
        }
    }
    return d;
}

// The exact sum S (in units of 2^-20) of one row against A4 blocks, and sum |terms|.
void row_sum(const DecodedMatrix& m, int row, const canon::A4Block* a, std::int64_t& s, double& magnitude) {
    const int blocks = m.k / 16;
    const std::int8_t* c = &m.c2[static_cast<std::size_t>(row) * m.k];
    const std::int32_t* w = &m.scale[static_cast<std::size_t>(row) * blocks];
    s         = 0;
    magnitude = 0.0;
    for (int b = 0; b < blocks; ++b) {
        int p = 0;
        for (int kk = 0; kk < 16; ++kk) { p += c[16 * b + kk] * a[b].c2[kk]; }
        const std::int64_t term = static_cast<std::int64_t>(p) * w[b] * a[b].scale_scaled;
        s += term;
        magnitude += std::fabs(static_cast<double>(term));
    }
}

std::vector<canon::A4Block> quantize(const std::uint16_t* v, int n, float scale) {
    std::vector<canon::A4Block> out(static_cast<std::size_t>(n / 16));
    for (int b = 0; b < n / 16; ++b) { out[static_cast<std::size_t>(b)] = canon::quantize_a4_block(v + 16 * b, scale); }
    return out;
}

struct Decoded {
    DecodedMatrix gate_up, down;
};

Decoded decode_expert(const fixtures::Expert& e, const moe::ExpertShape& shape) {
    return {decode(e.record.data(), 2 * shape.intermediate, shape.hidden),
            decode(e.record.data() + shape.gate_up_bytes(), shape.hidden, shape.intermediate)};
}

// The oracle of one column: the canonical arithmetic's output and A4(h), and the FP64 chain's output.
struct Oracle {
    std::vector<std::uint16_t> y_exact;
    std::vector<canon::A4Block> h_exact;
    std::vector<double> y_fp64;
};

Oracle oracle(const Decoded& d, const moe::ExpertScales& sc, const std::uint16_t* x) {
    const int H = d.gate_up.k, I = d.down.k;
    const auto xg = quantize(x, H, sc.input_gate);
    const auto xu = sc.input_up == sc.input_gate ? xg : quantize(x, H, sc.input_up);
    std::vector<std::uint16_t> h(static_cast<std::size_t>(I)), h64(static_cast<std::size_t>(I));
    for (int i = 0; i < I; ++i) {
        std::int64_t sg = 0, su = 0;
        double magnitude = 0.0;
        row_sum(d.gate_up, 2 * i, xg.data(), sg, magnitude);
        row_sum(d.gate_up, 2 * i + 1, xu.data(), su, magnitude);
        h[static_cast<std::size_t>(i)] =
            canon::swiglu_bf16(canon::a4_row_output(sg, sc.alpha_gate), canon::a4_row_output(su, sc.alpha_up));
        const double gb = bf16_value(bf16_of_double(static_cast<double>(sg) * 0x1p-20 * sc.alpha_gate));
        const double ub = bf16_value(bf16_of_double(static_cast<double>(su) * 0x1p-20 * sc.alpha_up));
        h64[static_cast<std::size_t>(i)] = bf16_of_double(gb / (1.0 + std::exp(-gb)) * ub);
    }
    Oracle o;
    o.h_exact      = quantize(h.data(), I, sc.input_down);
    const auto hq64 = quantize(h64.data(), I, sc.input_down);
    o.y_exact.resize(static_cast<std::size_t>(H));
    o.y_fp64.resize(static_cast<std::size_t>(H));
    for (int r = 0; r < H; ++r) {
        std::int64_t s = 0;
        double magnitude = 0.0;
        row_sum(d.down, r, o.h_exact.data(), s, magnitude);
        o.y_exact[static_cast<std::size_t>(r)] = canon::a4_row_output(s, sc.alpha_down);
        row_sum(d.down, r, hq64.data(), s, magnitude);
        o.y_fp64[static_cast<std::size_t>(r)] = static_cast<double>(s) * 0x1p-20 * sc.alpha_down;
    }
    return o;
}

template <class Got>
double relative_l2(const Got& got, const std::vector<double>& want) {
    double diff = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double g = got(i);
        diff += (g - want[i]) * (g - want[i]);
        norm += want[i] * want[i];
    }
    return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

std::uint64_t fnv1a(const std::vector<std::uint16_t>& v) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const std::uint16_t x : v) { h = (h ^ x) * 1099511628211ULL; }
    return h;
}

// A wide entry's A4(h) row as the gate/up epilogue stores it (wide_expert.h: codes in plane_block order, byte i of a
// block pairing elements 8 (i / 4) + i % 4 and + 4, then one scale byte per block), decoded to A4 blocks.
template <class G>
std::vector<canon::A4Block> decode_h_row(const std::uint8_t* row) {
    using P = moe::wide::A4Planes<G>;
    std::vector<canon::A4Block> out(static_cast<std::size_t>(G::kHBlocks));
    for (int b = 0; b < G::kHBlocks; ++b) {
        const int position       = moe::wide::plane_block(b);
        const std::uint8_t scale = row[P::kHCodeBytes + position];
        canon::A4Block& blk      = out[static_cast<std::size_t>(b)];
        blk.scale_word           = scale;
        blk.scale_scaled         = canon::e4m3_scaled(scale);
        for (int i = 0; i < 8; ++i) {
            const std::uint8_t byte = row[8 * position + i];
            blk.c2[8 * (i / 4) + i % 4]     = static_cast<std::int8_t>(canon::e2m1_x2(byte & 15U));
            blk.c2[8 * (i / 4) + 4 + i % 4] = static_cast<std::int8_t>(canon::e2m1_x2(byte >> 4));
        }
    }
    return out;
}

// Routes `columns` columns to top-8 distinct experts by popularity 1 / (rank + 1)^0.7: logits that make exactly those
// the top 8, and a shared-gate row.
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

// Q: a4_quotient's codes against div_rn's, over every significand of the divisor in [1, 2) and every BF16 value whose
// quotient lies in [2^-6, 2^5): the codes' boundaries lie in [1/4, 5], and a power-of-two scale of either operand changes
// no rounding while the products stay normal (a4_divisor's range). blockIdx.x: a BF16 value; threads: divisors.
__global__ void quotient_kernel(unsigned long long* differing) {
    const int magnitude = static_cast<int>(blockIdx.x);                                         // 128 significands x 12 exponents
    const std::uint16_t word = static_cast<std::uint16_t>(((127 - 6) << 7) + magnitude);
    const float x            = infernix::ops::canon::bf16_to_f32(word);
    unsigned long long bad   = 0;
    for (unsigned m = threadIdx.x; m < (1U << 23); m += blockDim.x) {
        const float d     = __uint_as_float(0x3F800000U | m);
        const auto by     = infernix::ops::canon::a4_divisor(d);
        const unsigned a  = infernix::ops::canon::e2m1_pair(infernix::ops::canon::a4_quotient(x, by),
                                                            infernix::ops::canon::a4_quotient(-x, by));
        const unsigned c  = infernix::ops::canon::e2m1_pair(infernix::ops::canon::div_rn(x, d), infernix::ops::canon::div_rn(-x, d));
        bad += a != c;
    }
    if (bad != 0) { atomicAdd(differing, bad); }
}

// And at the edges: every BF16 value against divisors at, inside and outside a4_divisor's range.
__global__ void quotient_edges_kernel(unsigned long long* differing) {
    const float divisors[] = {0x1p-140F, 0x1p-100F, 0x1.8p-61F, 0x1p-60F, 0x1.fffffep-60F, 0x1.5p-13F, 1.0F, 0x1.fffffep59F,
                              0x1p60F,   0x1.1p60F, 0x1p100F,   0x1.fffffep127F};
    for (unsigned w = blockIdx.x * blockDim.x + threadIdx.x; w < 65536; w += gridDim.x * blockDim.x) {
        const float x = infernix::ops::canon::bf16_to_f32(static_cast<std::uint16_t>(w));
        if (x != x) { continue; } // a NaN's code is the caller's
        for (const float d : divisors) {
            const auto by    = infernix::ops::canon::a4_divisor(d);
            const unsigned a = infernix::ops::canon::e2m1_pair(infernix::ops::canon::a4_quotient(x, by), 0.0F);
            const unsigned c = infernix::ops::canon::e2m1_pair(infernix::ops::canon::div_rn(x, d), 0.0F);
            if (a != c) { atomicAdd(differing, 1ULL); }
        }
    }
}

void check_quotients() {
    unsigned long long* d_bad = nullptr;
    cuda_check(cudaMalloc(&d_bad, 2 * sizeof(unsigned long long)), "cudaMalloc");
    cuda_check(cudaMemset(d_bad, 0, 2 * sizeof(unsigned long long)), "cudaMemset");
    quotient_kernel<<<128 * 11, 256>>>(d_bad);
    quotient_edges_kernel<<<256, 256>>>(d_bad + 1);
    cuda_check(cudaDeviceSynchronize(), "quotients");
    const auto bad = host_copy(d_bad, 2);
    std::printf("== Q the shared-reciprocal quotients: %llu of %llu codes differ from the divisions', %llu at the range's edges\n",
                bad[0], 128ULL * 11 << 23, bad[1]);
    check(bad[0] == 0 && bad[1] == 0, "Q every shared-reciprocal quotient takes the division's E2M1 code");
    cudaFree(d_bad);
}

struct Bank {
    std::vector<fixtures::Expert> experts; // the routed experts, then the shared one
    std::vector<Decoded> decoded;
    bool split = false;                    // some experts' gate and up input scales differ
    bool layer = false;                    // every routed expert shares one gate and one down input scale
    std::uint8_t* d_bank          = nullptr; // every routed record at the bank's stride (frames and the resident bank)
    std::int32_t* d_frames        = nullptr; // every routed expert in frame e
    std::int32_t* d_no_frames     = nullptr;
    std::uint8_t* host            = nullptr;
    std::uint8_t* host_device     = nullptr;
    std::uint8_t* d_shared_record = nullptr;
    moe::ExpertScales* d_scales   = nullptr;
    std::uint64_t stride          = 0;
};

Bank make_bank(std::mt19937& rng, const moe::ExpertShape& shape, bool split, bool layer = false) {
    Bank b;
    b.split  = split;
    b.layer  = layer;
    b.stride = (shape.record_bytes() + 4095) / 4096 * 4096;
    for (int e = 0; e <= kExperts; ++e) {
        // In the split bank experts 3, 11 and the shared one take distinct gate and up input scales.
        const bool own_up = split && (e == 3 || e == 11 || e == kExperts);
        b.experts.push_back(fixtures::random_expert(rng, own_up, shape));
    }
    if (layer) { // the first expert's input scales for every routed one (the shared expert keeps its own), alphas rescaled
        const moe::ExpertScales first = b.experts.front().scales;
        for (int e = 1; e < kExperts; ++e) {
            moe::ExpertScales& s = b.experts[static_cast<std::size_t>(e)].scales;
            s.alpha_gate *= first.input_gate / s.input_gate;
            s.alpha_up *= first.input_up / s.input_up;
            s.alpha_down *= first.input_down / s.input_down;
            s.input_gate = first.input_gate;
            s.input_up   = first.input_up;
            s.input_down = first.input_down;
        }
    }
    for (const auto& e : b.experts) { b.decoded.push_back(decode_expert(e, shape)); }
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&b.host), b.stride * kExperts, cudaHostAllocMapped), "cudaHostAlloc");
    std::memset(b.host, 0, b.stride * kExperts);
    for (int e = 0; e < kExperts; ++e) {
        std::memcpy(b.host + e * b.stride, b.experts[static_cast<std::size_t>(e)].record.data(), shape.record_bytes());
    }
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&b.host_device), b.host, 0), "cudaHostGetDevicePointer");
    cuda_check(cudaMalloc(&b.d_bank, b.stride * kExperts), "cudaMalloc");
    cuda_check(cudaMemcpy(b.d_bank, b.host, b.stride * kExperts, cudaMemcpyHostToDevice), "cudaMemcpy");
    std::vector<std::int32_t> frames(kExperts), none(kExperts, -1);
    for (int e = 0; e < kExperts; ++e) { frames[static_cast<std::size_t>(e)] = e; }
    b.d_frames        = device_copy(frames);
    b.d_no_frames     = device_copy(none);
    b.d_shared_record = device_copy(b.experts.back().record);
    std::vector<moe::ExpertScales> scales;
    for (const auto& e : b.experts) { scales.push_back(e.scales); }
    b.d_scales = device_copy(scales);
    return b;
}

void free_bank(Bank& b) {
    cudaFree(b.d_bank);
    cudaFree(b.d_frames);
    cudaFree(b.d_no_frames);
    cudaFree(b.d_shared_record);
    cudaFree(b.d_scales);
    cudaFreeHost(b.host);
}

template <class G>
void run(Bank& bank, int columns, std::mt19937& rng, const std::string& geometry, bool shared_job = true) {
    constexpr moe::ExpertShape kShape = moe::kShapeOf<G>;
    constexpr int H = G::kHidden;
    const std::string where = geometry + (bank.split ? " split-scale bank" : "") + (bank.layer ? " layer-scale bank" : "") +
                              (shared_job ? "" : " no shared job") + " T " + std::to_string(columns);
    std::printf("== %s\n", where.c_str());
    const bool nonfinite = columns == 3 || columns == 160;
    const auto logits    = routing_logits(rng, columns);
    auto x               = fixtures::random_activations(rng, columns, H);
    if (nonfinite) {
        x[5]                                = 0x7F80U; // +Inf in column 0
        x[static_cast<std::size_t>(H) + 7] = 0x7FC1U; // a NaN in column 1
    }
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
    const int entries = (kTopK + (shared_job ? 1 : 0)) * columns;
    void* d_dispatch  = nullptr;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(kExperts + 1, entries)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, kExperts + 1, entries);
    infernix::ops::moe_dispatch(routing, kExperts, dispatch, nullptr, nullptr, shared_job);
    cuda_check(cudaDeviceSynchronize(), "dispatch");
    const auto ids       = host_copy(d_ids, static_cast<std::size_t>(kTopK) * columns);
    const auto offsets   = host_copy(dispatch.offsets, static_cast<std::size_t>(kExperts) + 2);
    const auto positions = host_copy(dispatch.entries, static_cast<std::size_t>(entries));
    // Output column -> (expert, token, dispatch position), and each expert's column count.
    std::vector<int> expert_of(static_cast<std::size_t>(entries)), token_of(static_cast<std::size_t>(entries)),
        position_of(static_cast<std::size_t>(entries));
    for (int i = 0; i < entries; ++i) {
        const bool shared = i >= kTopK * columns;
        expert_of[static_cast<std::size_t>(i)] = shared ? kExperts : ids[static_cast<std::size_t>(i)];
        token_of[static_cast<std::size_t>(i)]  = shared ? i - kTopK * columns : i / kTopK;
    }
    for (int p = 0; p < entries; ++p) { position_of[static_cast<std::size_t>(positions[static_cast<std::size_t>(p)])] = p; }
    const auto is_wide = [&](int expert) {
        const int count = offsets[static_cast<std::size_t>(expert) + 1] - offsets[static_cast<std::size_t>(expert)];
        return moe::wide_route(count, bank.experts[static_cast<std::size_t>(expert)].scales);
    };
    // Qwen4-35B-A3B's shared-scale narrow entries run the wide route's arithmetic (narrow_a4_fp4.cuh).
    const bool fp4_narrow = kShape == moe::kQwen4_35BShape && !bank.split;
    const auto wide_arithmetic = [&](int expert) { return is_wide(expert) || fp4_narrow; };

    const int max_jobs = std::min(kExperts, kTopK * columns) + (shared_job ? 1 : 0);
    const std::size_t workspace_bytes =
        infernix::ops::moe_experts_workspace_bytes(kShape, max_jobs, entries, columns, moe::ExpertActivation::kA4);
    void* d_workspace = nullptr;
    cuda_check(cudaMalloc(&d_workspace, workspace_bytes), "cudaMalloc");
    const moe::wide::ExpertsWorkspace layout =
        moe::wide::carve_experts_workspace(d_workspace, kShape, max_jobs, entries, columns, moe::ExpertActivation::kA4,
                                           moe::WideA16::kExact);
    std::uint8_t* d_staging = nullptr;
    cuda_check(cudaMalloc(&d_staging, bank.stride * 64), "cudaMalloc");
    std::uint16_t* d_out = nullptr;
    const std::size_t out_elements = static_cast<std::size_t>(H) * entries;
    cuda_check(cudaMalloc(&d_out, out_elements * sizeof(std::uint16_t)), "cudaMalloc");

    struct Config {
        const char* name;
        bool resident, staged;
    };
    const Config configs[] = {{"resident", true, false},
                              {"frames", false, false},
                              {"64 staging slots", false, true},
                              {"resident, rerun", true, false}};
    std::vector<std::uint16_t> first;
    std::vector<std::uint8_t> h_plane; // the first run's h block rows (wide entries: their A4(h) rows)
    std::vector<std::uint8_t> x_plane; // and its A4(x) rows, where the per-column encode wrote every entry's
    const std::size_t h_row = static_cast<std::size_t>(moe::wide::W4A4Planes<G>::kHRowStride);
    for (const Config& config : configs) {
        cuda_check(cudaMemset(d_out, 0xFF, out_elements * sizeof(std::uint16_t)), "cudaMemset");
        infernix::ops::MoeExpertSource source{.frame_base    = config.resident ? nullptr : bank.d_bank,
                                              .frames        = config.resident || config.staged ? bank.d_no_frames
                                                                                                : bank.d_frames,
                                              .host_records  = config.resident ? bank.d_bank : bank.host_device,
                                              .record_stride = bank.stride,
                                              .scales        = bank.d_scales,
                                              .staging_base  = config.staged ? d_staging : nullptr,
                                              .staging_slots = config.staged ? 64 : 0};
        source.activation      = moe::ExpertActivation::kA4;
        source.shape           = kShape;
        source.a4_shared_input = !bank.split;
        source.shared_expert   = shared_job ? kExperts : -1;
        source.shared_record   = shared_job ? bank.d_shared_record : nullptr;
        Tensor tx(d_x, DType::BF16, {H, columns});
        Tensor out(d_out, DType::BF16, {H, entries});
        infernix::ops::moe_experts(tx, dispatch, source, kTopK, max_jobs, d_workspace, out, nullptr);
        cuda_check(cudaDeviceSynchronize(), "moe_experts");
        auto got = host_copy(d_out, out_elements);
        if (first.empty()) {
            first   = std::move(got);
            h_plane = host_copy(reinterpret_cast<const std::uint8_t*>(layout.h_blocks), h_row * entries);
            if (fp4_narrow && columns > moe::kMaxColumns) {
                x_plane = host_copy(layout.x_plane, static_cast<std::size_t>(moe::wide::W4A4Planes<G>::kXRowBytes) * entries);
            }
            std::printf("   resident fnv1a %016llx\n", static_cast<unsigned long long>(fnv1a(first)));
            continue;
        }
        long differing = 0;
        for (std::size_t i = 0; i < got.size(); ++i) { differing += got[i] != first[i]; }
        std::printf("   R %-18s: %ld outputs differ from the resident run\n", config.name, differing);
        check(differing == 0, where + ": outputs bit-identical on a rerun, from frames and staged (" + config.name + ")");
    }

    // X: a wide call's A4(x) rows, as the per-column encode stores them for every dispatched entry (narrow ones too).
    if (!x_plane.empty()) {
        using P = moe::wide::W4A4Planes<G>;
        std::atomic<int> next_column{0};
        std::atomic<long> differing{0};
        const auto rows = [&] {
            for (int i = next_column++; i < entries; i = next_column++) {
                const float scale = bank.experts[static_cast<std::size_t>(expert_of[static_cast<std::size_t>(i)])].scales.input_gate;
                const std::uint16_t* xc = &x[static_cast<std::size_t>(token_of[static_cast<std::size_t>(i)]) * H];
                const std::uint8_t* row = &x_plane[static_cast<std::size_t>(position_of[static_cast<std::size_t>(i)]) * P::kXRowBytes];
                long bad = 0;
                for (int b = 0; b < H / 16; ++b) {
                    const auto want    = infernix::ops::canon::quantize_a4_codes(xc + 16 * b, scale);
                    const int position = moe::wide::plane_block(b);
                    for (int j = 0; j < 8; ++j) {
                        const int first = 8 * (j / 4) + j % 4;
                        bad += row[8 * position + j] != (want.code[first] | (want.code[first + 4] << 4));
                    }
                    bad += row[H / 2 + position] != want.scale_word;
                }
                if (bad != 0) { ++differing; }
            }
        };
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < std::max(1U, std::thread::hardware_concurrency()); ++t) { threads.emplace_back(rows); }
        for (auto& thread : threads) { thread.join(); }
        std::printf("   X A4(x) rows differing from the canonical rule: %ld of %d\n", differing.load(), entries);
        check(differing == 0, where + ": X every dispatched entry's A4(x) row is the canonical one at its expert's scale");
    }

    // The samples: wide routed entries spread over the call, wide shared entries, narrow entries (every one in a call of
    // at most eight columns).
    std::vector<int> wide_routed, wide_shared, narrow;
    for (int i = 0; i < entries; ++i) {
        const int e = expert_of[static_cast<std::size_t>(i)];
        (wide_arithmetic(e) ? (e == kExperts ? wide_shared : wide_routed) : narrow).push_back(i);
    }
    const auto spread = [](const std::vector<int>& all, int n) {
        std::vector<int> out;
        if (all.empty()) { return out; }
        const std::size_t take = std::min<std::size_t>(all.size(), static_cast<std::size_t>(n));
        for (std::size_t s = 0; s < take; ++s) { out.push_back(all[s * all.size() / take]); }
        return out;
    };
    std::vector<int> wide_samples = spread(wide_routed, kWideSamples);
    for (const int i : spread(wide_shared, kSharedSamples)) { wide_samples.push_back(i); }
    const std::vector<int> narrow_samples = spread(narrow, columns <= moe::kMaxColumns ? entries : kNarrowSamples);
    std::printf("   %zu wide routed, %zu wide shared and %zu narrow entries; %zu wide and %zu narrow sampled\n",
                wide_routed.size(), wide_shared.size(), narrow.size(), wide_samples.size(), narrow_samples.size());

    // Per sample: N (narrow) or G, D, E (wide), threads over samples.
    std::vector<int> samples = narrow_samples;
    samples.insert(samples.end(), wide_samples.begin(), wide_samples.end());
    std::vector<long> narrow_bad(samples.size(), 0), d_bad(samples.size(), 0);
    std::vector<double> g_error(samples.size(), 0.0), e_error(samples.size(), 0.0), e_control(samples.size(), 0.0);
    std::atomic<std::size_t> next{0};
    const auto work = [&] {
        for (std::size_t s = next++; s < samples.size(); s = next++) {
            const int i       = samples[s];
            const int expert  = expert_of[static_cast<std::size_t>(i)];
            const auto& ex    = bank.experts[static_cast<std::size_t>(expert)];
            const auto& dec   = bank.decoded[static_cast<std::size_t>(expert)];
            const std::uint16_t* xc = &x[static_cast<std::size_t>(token_of[static_cast<std::size_t>(i)]) * H];
            const std::uint16_t* y  = &first[static_cast<std::size_t>(i) * H];
            const Oracle o          = oracle(dec, ex.scales, xc);
            if (s < narrow_samples.size()) {
                narrow_bad[s] = std::memcmp(o.y_exact.data(), y, static_cast<std::size_t>(H) * 2) != 0 ? 1 : 0;
                continue;
            }
            // G: the route's A4(h) against the canonical A4(h), codes times scales.
            const auto hr = decode_h_row<G>(&h_plane[static_cast<std::size_t>(position_of[static_cast<std::size_t>(i)]) * h_row]);
            std::vector<double> want(static_cast<std::size_t>(G::kIntermediate)), have(want.size());
            for (int k = 0; k < G::kIntermediate; ++k) {
                const auto& a = o.h_exact[static_cast<std::size_t>(k / 16)];
                const auto& b = hr[static_cast<std::size_t>(k / 16)];
                want[static_cast<std::size_t>(k)] = static_cast<double>(a.c2[k % 16]) * a.scale_scaled;
                have[static_cast<std::size_t>(k)] = static_cast<double>(b.c2[k % 16]) * b.scale_scaled;
            }
            g_error[s] = relative_l2([&](std::size_t k) { return have[k]; }, want);
            // D: every output against the exact down sums over the route's own A4(h).
            const float alpha = ex.scales.alpha_down;
            for (int r = 0; r < H; ++r) {
                std::int64_t sum = 0;
                double magnitude = 0.0;
                row_sum(dec.down, r, hr.data(), sum, magnitude);
                const double v     = static_cast<double>(sum) * 0x1p-20 * alpha;
                const double bound = 0x1p-16 * magnitude * 0x1p-20 * std::fabs(alpha) + 0x1p-23 * std::fabs(v);
                const double lo    = bf16_value(bf16_of_double(v - bound)), hi = bf16_value(bf16_of_double(v + bound));
                const double got   = bf16_value(y[r]);
                d_bad[s] += !(got >= lo && got <= hi);
            }
            // E: end to end against the FP64 chain, and the canonical arithmetic's error (the control).
            e_error[s]   = relative_l2([&](std::size_t r) { return bf16_value(y[r]); }, o.y_fp64);
            e_control[s] = relative_l2([&](std::size_t r) { return bf16_value(o.y_exact[r]); }, o.y_fp64);
        }
    };
    std::vector<std::thread> threads;
    for (unsigned w = 0; w < std::min(16U, std::max(1U, std::thread::hardware_concurrency())); ++w) { threads.emplace_back(work); }
    for (auto& t : threads) { t.join(); }

    long n_bad = 0;
    for (std::size_t s = 0; s < narrow_samples.size(); ++s) { n_bad += narrow_bad[s]; }
    std::printf("   N narrow entries differing from the canonical arithmetic: %ld of %zu\n", n_bad, narrow_samples.size());
    check(n_bad == 0, where + ": every sampled narrow entry equals the canonical arithmetic bit for bit");
    if (!wide_samples.empty()) {
        long d_total = 0, clean = 0, control_clean = 0;
        double g_worst = 0.0, g_mean = 0.0, e_worst = 0.0, e_mean = 0.0, c_mean = 0.0, c_worst = 0.0;
        for (std::size_t s = narrow_samples.size(); s < samples.size(); ++s) {
            d_total += d_bad[s];
            g_worst = std::max(g_worst, g_error[s]);
            g_mean += g_error[s];
            e_worst = std::isnan(e_error[s]) ? e_error[s] : std::max(e_worst, e_error[s]);
            e_mean += e_error[s];
            c_mean += e_control[s];
            c_worst = std::max(c_worst, e_control[s]);
            clean += e_error[s] <= 0x1p-8;
            control_clean += e_control[s] <= 0x1p-8;
        }
        const double n = static_cast<double>(wide_samples.size());
        g_mean /= n;
        e_mean /= n;
        c_mean /= n;
        std::printf("   G A4(h) relative L2: mean %.5f (bound %.5f), worst %.5f (bound %.5f)\n", g_mean, 0x1p-6, g_worst,
                    0x1p-4);
        std::printf("   D outputs outside the FP32 bound of the exact down sums: %ld of %zu\n", d_total,
                    wide_samples.size() * static_cast<std::size_t>(H));
        std::printf("   E relative L2 vs FP64: mean %.3e (bound %.3e), worst %.3e (bound %.3e); canonical mean %.3e worst "
                    "%.3e; clean %ld vs canonical %ld of %zu\n",
                    e_mean, 1.25 * c_mean + 1e-4, e_worst, 0x1p-4, c_mean, c_worst, clean, control_clean,
                    wide_samples.size());
        check(g_worst <= 0x1p-4 && g_mean <= 0x1p-6, where + ": G the wide entries' A4(h) within its bounds");
        check(d_total == 0, where + ": D every wide output within the FP32 bound of the exact down sums");
        check(e_worst <= 0x1p-4, where + ": E every wide entry within 2^-4 of the FP64 chain");
        check(e_mean <= 1.25 * c_mean + 1e-4, where + ": E the wide entries' mean within the canonical control");
        check(static_cast<double>(clean) >= 0.9 * static_cast<double>(control_clean),
              where + ": E clean wide entries no fewer than 0.9 x the canonical arithmetic's");
    }
    check(columns <= moe::kMaxColumns || bank.split || !shared_job || !wide_shared.empty(),
          where + ": a wide call has wide shared entries to check");

    // W: the same call with every job on the wide route (reference counts above kMaxColumns), against the FP4 narrow
    // entries of the resident run.
    if (fp4_narrow && columns > moe::kMaxColumns) {
        std::vector<std::int32_t> route(static_cast<std::size_t>(kExperts) + 2);
        for (std::size_t e = 0; e < route.size(); ++e) { route[e] = static_cast<std::int32_t>(e) * (moe::kMaxColumns + 8); }
        auto* d_route = device_copy(route);
        auto forced = dispatch;
        forced.route_offsets = d_route;
        cuda_check(cudaMemset(d_out, 0xFF, out_elements * sizeof(std::uint16_t)), "cudaMemset");
        infernix::ops::MoeExpertSource source{.frame_base = nullptr, .frames = bank.d_no_frames, .host_records = bank.d_bank,
                                              .record_stride = bank.stride, .scales = bank.d_scales,
                                              .staging_base = nullptr, .staging_slots = 0};
        source.activation      = moe::ExpertActivation::kA4;
        source.shape           = kShape;
        source.a4_shared_input = true;
        source.shared_expert   = shared_job ? kExperts : -1;
        source.shared_record   = shared_job ? bank.d_shared_record : nullptr;
        Tensor tx(d_x, DType::BF16, {H, columns});
        Tensor out(d_out, DType::BF16, {H, entries});
        infernix::ops::moe_experts(tx, forced, source, kTopK, max_jobs, d_workspace, out, nullptr);
        cuda_check(cudaDeviceSynchronize(), "moe_experts (every job wide)");
        const auto wide_all = host_copy(d_out, out_elements);
        long compared = 0, differing = 0;
        for (int i = 0; i < entries; ++i) {
            if (is_wide(expert_of[static_cast<std::size_t>(i)])) { continue; }
            ++compared;
            differing += std::memcmp(&wide_all[static_cast<std::size_t>(i) * H], &first[static_cast<std::size_t>(i) * H],
                                     static_cast<std::size_t>(H) * 2) != 0;
        }
        std::printf("   W FP4 narrow entries differing from the all-wide run: %ld of %ld\n", differing, compared);
        check(differing == 0, where + ": W every FP4 narrow entry equals the wide route's bits");
        cudaFree(d_route);
    }

    cudaFree(d_out);
    cudaFree(d_staging);
    cudaFree(d_workspace);
    cudaFree(d_dispatch);
    cudaFree(d_gate);
    cudaFree(d_weights);
    cudaFree(d_ids);
    cudaFree(d_x);
    cudaFree(d_logits);
}

template <class G>
void run_geometry(const char* name, std::uint32_t seed, std::initializer_list<int> widths,
                  std::initializer_list<int> split_widths, std::initializer_list<int> layer_widths = {}) {
    std::mt19937 rng(seed);
    constexpr moe::ExpertShape kShape = moe::kShapeOf<G>;
    Bank bank = make_bank(rng, kShape, false);
    for (const int columns : widths) { run<G>(bank, columns, rng, name); }
    for (const int columns : layer_widths) { // the engine's 35B calls over experts with scales of their own
        if (columns > moe::kMaxColumns) { run<G>(bank, columns, rng, name, false); }
    }
    free_bank(bank);
    Bank split = make_bank(rng, kShape, true);
    for (const int columns : split_widths) { run<G>(split, columns, rng, name); }
    free_bank(split);
    if (layer_widths.size() != 0) {
        Bank layer = make_bank(rng, kShape, false, true);
        for (const int columns : layer_widths) { run<G>(layer, columns, rng, name); }
        for (const int columns : layer_widths) {
            if (columns > moe::kMaxColumns) { run<G>(layer, columns, rng, name, false); }
        }
        free_bank(layer);
    }
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_a4_geometries) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (infernix::test::cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    try {
        check_quotients();
        // Flash-Next: the oracle against the qualified kernels (narrow, one-column and both warp-tile schedules).
        run_geometry<moe::FlashNextExperts>("Flash-Next", 20261205, {1, 5, 8, 24, 160, 4096}, {3, 24});
        run_geometry<moe::Qwen4_35BExperts>("35B", 20261206, {1, 2, 3, 4, 5, 6, 7, 8, 24, 65, 160, 1024, 4096, 16384},
                                            {1, 3, 8, 24, 160, 1024}, {2, 8, 24, 160, 1024, 4096, 16384});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("W4A4 experts at Qwen4-35B-A3B's and Flash-Next's geometries: all checks passed\n");
    return 0;
}
