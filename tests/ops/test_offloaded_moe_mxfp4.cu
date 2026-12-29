// MXFP4 expert banks (mxfp4_expert_rg16_v1; Mistral 5's routed experts, docs/maintainer/mistral5_nano-design.md §9.8)
// through the layer route of offloaded_sparse_moe (moe_route, moe_dispatch, moe_experts) at kMistral5Shape.
//
// Records come from mxfp4_expert_fixtures.h: random rows whose live scale words span 2, 26, 27 and 88 binades (the
// kernels' int64 rows, the int64 boundary, the first int128 spread and one near the converter's limit of 90, whose sums
// reach ~2^112, where int64 sums would overflow; at 27-35 this data's sums still fit int64), dead blocks with scale
// words 3 and 246 and all-dead rows, in a pinned host bank, every third expert copied into device frames whose pitch
// exceeds the record stride.
// With INFERNIX_MXFP4_EXPERT_FIXTURE (directories separated by ';', `python -m tools.mistral5.expert_fixture`) the
// first experts are checkpoint experts instead (layer 5's expert 74: 279 down rows spanning 27-32 binades). Misses are
// read zero-copy, staged through 3 or 64 slots, forked, forked with split staging, or computed by the CPU route through
// the miss service (CpuMissService::Options::mxfp4, cpu/mxfp4_expert.h), forked or not; calls of 1, 3, 6, 8, 9, 16, 40 and 300
// columns (top 8), x N(0, 1) with a column of a 40-binade range and (at 40 columns) a column with an Inf. Every call
// routes, in every column, a resident spread-88 expert (3), a staged spread-88 expert (7), a staged spread-2 expert (4)
// and the checkpoint experts (the first ones), so every placement meets the int64 and the int128 rows and every call
// wider than eight columns has jobs past eight columns. Long prompts use top 10 and exercise the wide integer MMA and its tails.
//
// The same calls again over a bank raised to the tall form (mxfp4_tall.h: host records, frames, stages and landings, the
// miss service with its row references), on the narrow kernels, the exact prompt tiles and the BF16 route, whose bits must
// be the stored form's. Half the experts have rows aligned with every fourth column, which then leaves one hidden unit in
// seven live, as the checkpoint's experts do; the others leave about half, more quads than the narrow kernel lists at once.
//
// Oracle: each routed (column, expert) pair by the scalar exact expert of ops/mxfp4/mxfp4_exact.h on the plain rows
// (mxfp4_expert_fixtures.h exact_expert; infernix_mxfp4_exact_test qualifies it against a bignum). Every output must be
// bit-equal in every configuration, and repeated calls (op_tester.h verify_repeatable, a side stream's copy beside
// them) must give the first call's bits. The call refuses an MXFP4 bank without its activation table, and the miss
// service an MXFP4 layer or option it does not serve.
//
// `--bench <spread> [columns...]` times one layer's expert call instead (bench below).

#include "ops/op_family.h"
#include "core/decode_graph.h"
#include "infernix/ops/mxfp8_activation.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/common/canonical_math.h"
#include "ops/miss_service_count.h"
#include "ops/mxfp4_expert_fixtures.h"
#include "ops/offloaded_sparse_moe/cpu/fetch_channel.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"
#include "ops/op_tester.h"

#include <iterator>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace moe   = infernix::ops::offloaded_moe;
namespace canon = infernix::ops::canon;
using infernix::DType;
using infernix::QType;
using infernix::Tensor;
using infernix::test::cuda_check;
using namespace infernix::test::mxfp4_fixtures;

namespace {

int g_failures = 0;
constexpr float kClamp = 16.0F;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

template <class T> T* device_copy(const std::vector<T>& v) {
    T* p = nullptr;
    cuda_check(cudaMalloc(&p, v.size() * sizeof(T)), "cudaMalloc");
    cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    return p;
}

// Force mixed placement without disk I/O. No base bank is visible
// to the Op. Only the provider and the responder know the addresses
// of the missing records. Return each fetch in reverse order.
struct Tier final : moe::RecordProvider {
    const std::uint8_t* host;
    const std::uint8_t* device;
    std::size_t stride;
    moe::FetchChannel fetch;
    std::atomic<int> reads{0}, finishes{0}, requests{0};
    std::atomic<bool> stop{false}, fail{false};
    std::thread worker;

    Tier(const std::uint8_t* h, const std::uint8_t* d, std::size_t bytes)
        : host(h), device(d), stride(bytes), worker([this] {
              moe::FetchChannel::Request r;
              while (!stop.load()) {
                  fetch.beat();
                  if (!fetch.poll(r)) {
                      std::this_thread::yield();
                      continue;
                  }
                  ++requests;
                  if (fail.load()) {
                      fetch.fail(EIO);
                      continue;
                  }
                  for (auto i = static_cast<std::uint32_t>(r.experts.size()); i > 0; --i) {
                      fetch.land(i - 1, device + stride * r.experts[i - 1]);
                  }
              }
          }) {}
    ~Tier() override {
        stop = true;
        worker.join();
    }
    std::uint32_t demand(int, int expert) noexcept override {
        ++reads;
        return static_cast<std::uint32_t>(expert);
    }
    bool landed(std::uint32_t) const noexcept override { return true; }
    const std::uint8_t* wait(std::uint32_t ticket, std::uint32_t& status) noexcept override {
        status = fail.load() ? EIO : 0;
        return status ? nullptr : host + stride * ticket;
    }
    void done(std::uint32_t) noexcept override { ++finishes; }
};

struct Bank {
    std::vector<Plain> up, down;                    // [experts]: the plain rows (the oracle's)
    std::vector<std::vector<std::uint8_t>> records; // [experts]: packed
    std::vector<std::string> names;
    int fixtures = 0;
};

// Experts every call routes in every column: by the frame rule (every third resident) and the spread cycle (e % 4),
// 3 is a resident spread-88 expert, 7 a staged spread-88 one and 4 a staged spread-2 one.
constexpr int kForced[] = {3, 7, 4};

// The bank: checkpoint experts first (INFERNIX_MXFP4_EXPERT_FIXTURE), then random ones cycling the spreads.
Bank make_bank(int experts, std::mt19937& rng) {
    const moe::ExpertShape shape = moe::kMistral5Shape;
    Bank bank;
    if (const char* list = std::getenv("INFERNIX_MXFP4_EXPERT_FIXTURE"); list != nullptr && *list != '\0') {
        std::stringstream dirs(list);
        for (std::string dir; std::getline(dirs, dir, ';') && static_cast<int>(bank.records.size()) < experts;) {
            if (dir.empty()) { continue; }
            Plain up, down;
            if (!read_plain(dir + "/up.bin", up) || !read_plain(dir + "/down.bin", down) || up.rows != shape.intermediate ||
                up.k != shape.hidden || down.rows != shape.hidden || down.k != shape.intermediate) {
                throw std::runtime_error(dir + ": expected up.bin and down.bin of Mistral 5's geometry");
            }
            bank.records.push_back(pack_record(shape, up, down));
            bank.up.push_back(std::move(up));
            bank.down.push_back(std::move(down));
            bank.names.push_back(dir);
        }
    }
    bank.fixtures = static_cast<int>(bank.records.size());
    if (bank.fixtures > 2) { throw std::runtime_error("at most two fixture experts (three routing slots of eight stay unforced)"); }
    const int spreads[] = {2, 26, 27, 88};
    for (int e = static_cast<int>(bank.records.size()); e < experts; ++e) {
        const int wide = spreads[e % 4];
        bank.up.push_back(random_matrix(shape.intermediate, shape.hidden, wide, rng));
        if (e % 8 >= 4) { align_rows(bank.up.back(), 7, rng); }
        bank.down.push_back(random_matrix(shape.hidden, shape.intermediate, wide, rng));
        bank.records.push_back(pack_record(shape, bank.up.back(), bank.down.back()));
        bank.names.push_back("random, spread " + std::to_string(wide));
    }
    return bank;
}

// Full geometry, two tokens, ten experts in reversed dispatch order.
// Every down row selects one of the last 768 intermediate rows. Its
// up row reads the original input. An input of 1 clamps to BF16 1
// (the dense activation gives 0x3f7f after squaring) and 2^-27 in
// the same column survives where A16 column encoding drops it.
void lossless_bank() {
    namespace t = infernix::test;
    namespace ops = infernix::ops;
    constexpr int H = 768, I = 4096, E = 10, T = 2;
    const auto shape = moe::kMistral5Shape;
    const auto bytes = moe::mxfp4_record_bytes(shape);
    std::vector<std::uint8_t> records(E * bytes);
    for (int e = 0; e < E; ++e) {
        auto* up = records.data() + e * bytes;
        auto* down = up + moe::mxfp4_up_bytes(shape);
        for (std::size_t i = 0; i < bytes; i += 272) { std::fill_n(up + i + 256, 16, 127); }
        const auto one = [](std::uint8_t* p, int row, int k, int col, int scale) {
            auto* u = p + (row / 16 * (k / 32) + col / 32) * 272;
            u[32 * (col % 32 / 4) + 4 * (row % 8) + col % 4] |= (row & 8) ? 0x20 : 2;
            u[256 + row % 16] = static_cast<std::uint8_t>(scale);
        };
        for (int d = 0; d < H; ++d) {
            one(up, I - H + d, H, d, 127);
            one(down, d, I, I - H + d, 127 + e);
        }
    }
    std::vector<int> ids(T * E), frames(E, -1);
    for (int e = 0; e < E; ++e) {
        ids[e] = ids[2 * E - 1 - e] = e;
        if (e % 3 == 0) { frames[e] = e; }
    }
    std::vector<std::uint16_t> input(T * H), expected(T * E * H);
    for (int c = 0; c < T; ++c) {
        for (int d = 0; d < H; ++d) {
            const int kind = (d + c) % 3;
            input[c * H + d] = kind == 0 ? 0x3f80 : kind == 1 ? 0x3200 : 0xbf80;
            for (int j = 0; j < E; ++j) {
                const int slot = c * E + j;
                expected[slot * H + d] = kind == 2 ? 0 :
                    static_cast<std::uint16_t>((127 + ids[slot] - (kind == 1 ? 54 : 0)) << 7);
            }
        }
    }
    auto bank = t::to_device(records);
    auto map = t::to_device(frames);
    auto indices = t::to_device(ids);
    auto x = t::to_device(input);
    infernix::DeviceBuffer dispatch_mem(ops::moe_dispatch_bytes(E, T * E)), staging(3 * bytes);
    auto dispatch = ops::carve_moe_dispatch(dispatch_mem.p, E, T * E);
    infernix::DeviceBuffer weights(E * T * 4), gate(T * 4);
    weights.fill();
    gate.fill();
    ops::MoeRouting routes{Tensor(indices.p, DType::I32, {E, T}), Tensor(weights.p, DType::FP32, {E, T}),
                           Tensor(gate.p, DType::FP32, {T})};
    ops::moe_dispatch(routes, E, dispatch, nullptr, nullptr);
    const auto* base = static_cast<const std::uint8_t*>(bank.p);
    ops::MoeExpertSource source{.frame_base = base, .frames = static_cast<int*>(map.p),
                                .host_records = base, .record_stride = bytes,
                                .staging_base = static_cast<std::uint8_t*>(staging.p), .staging_slots = 3};
    source.activation = moe::ExpertActivation::kA16;
    source.shape = shape;
    source.wide_a16 = moe::WideA16::kLossless;
    source.ggml = {.gate_up_format = QType::MXFP4_E2M1_G32_E8M0, .down_format = QType::MXFP4_E2M1_G32_E8M0,
                   .record_bytes = bytes};
    t::GuardedDeviceBuffer workspace(ops::moe_experts_workspace_bytes(shape, E, T * E, T, source.activation,
                                                                      source.wide_a16));
    t::GuardedDeviceBuffer output(expected.size() * 2);
    Tensor y(output.data(), DType::BF16, {H, T * E});
    ops::moe_experts(Tensor(x.p, DType::BF16, {H, T}), dispatch, source, E, E, workspace.data(), y, nullptr);
    t::cuda_synchronize();
    check(expected == t::from_device<std::uint16_t>(output.data(), expected.size()), "lossless MXFP4 expert values");
    // With declared MXFP8 inputs the small value rounds to zero in
    // each group containing 1. Leave every larger entry unchanged.
    for (auto& value : expected) {
        if (value < 0x3f80) { value = 0; }
    }
    output.fill(0xff);
    source.lossless_design = moe::LosslessExpertDesign::kMxfp8;
    ops::moe_experts(Tensor(x.p, DType::BF16, {H, T}), dispatch, source, E, E, workspace.data(), y, nullptr);
    t::cuda_synchronize();
    check(expected == t::from_device<std::uint16_t>(output.data(), expected.size()), "MXFP4 x MXFP8 values");
    {
        Tier tier(nullptr, base, bytes);
        auto missing = t::to_device(std::vector<std::uint64_t>(E, 0));
        source.host_table = static_cast<const std::uint8_t* const*>(missing.p);
        source.host_records = nullptr;
        source.fetch = tier.fetch.channel(0);
        output.fill(0xff);
        ops::moe_dispatch(routes, E, dispatch, nullptr, nullptr);
        ops::moe_experts(Tensor(x.p, DType::BF16, {H, T}), dispatch, source, E, E, workspace.data(), y, nullptr);
        t::cuda_synchronize();
        check(tier.requests == 1 && expected == t::from_device<std::uint16_t>(output.data(), expected.size()),
              "tiered MXFP4 x MXFP8 exact values");
    }
    check(!workspace.verify_guards("lossless MXFP4") && !output.verify_guards("lossless MXFP4"), "lossless bounds");
}

namespace mx_test {
using namespace infernix;
namespace test = infernix::test;

// Independent scalar oracle. UE8M0 multiplies an exact E2M1 value
// from the unpacked source, before any RG16 row pairing. Both activation
// roundings and the BF16 boundaries are part of the expert contract.
double round_bf16(double x) {
    return test::bf16_to_f32(test::f32_to_bf16(static_cast<float>(x)));
}

void quantize(std::vector<double>& v, bool a4) {
    static const auto e4m3 = [] {
        std::vector<double> table;
        for (int b = 0; b < 127; ++b) {
            table.push_back(std::ldexp((b < 8 ? 0 : 8) + b % 8, std::max(1, b / 8) - 10));
        }
        return table;
    }();
    static const std::vector<double> e2m1{0, 0.5, 1, 1.5, 2, 3, 4, 6};
    const auto& values = a4 ? e2m1 : e4m3;
    for (std::size_t offset = 0; offset < v.size(); offset += 32) {
        double maximum = 0;
        for (int i = 0; i < 32; ++i) { maximum = std::max(maximum, std::abs(v[offset + i])); }
        int exponent = -127;
        while (std::ldexp(values.back(), exponent) < maximum) { ++exponent; }
        for (int i = 0; i < 32; ++i) {
            auto& f = v[offset + i];
            const double a = exponent == -127 ? 0 : std::ldexp(std::abs(f), -exponent);
            auto hi = std::lower_bound(values.begin(), values.end(), a);
            if (hi != values.begin()) {
                const auto midpoint = (*(hi - 1) + *hi) * 0.5;
                if (a < midpoint || (a == midpoint && (hi - values.begin()) % 2)) { --hi; }
            }
            f = std::copysign(std::ldexp(*hi, exponent), f);
        }
    }
}

std::vector<double> linear(const Plain& m, const std::vector<double>& x) {
    constexpr double e2m1[] = {0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6};
    std::vector<double> y(m.rows);
    for (int r = 0; r < m.rows; ++r) {
        for (int g = 0; g < m.k / 32; ++g) {
            const auto scale = std::ldexp(1.0, m.scales[r * (m.k / 32) + g] - 127);
            for (int j = g * 32; j < (g + 1) * 32; ++j) {
                y[r] += x[j] * (scale * e2m1[m.code(r, j)]);
            }
        }
    }
    return y;
}

enum class Input { Mxfp8, Mxfp4, Bf16, Mxfp8Exact }; // Mxfp8Exact: MXFP8 inputs and exact sums (MoeGgmlBank::mxfp8_inputs)

std::vector<double> expert(const Plain& up, const Plain& down, const std::uint16_t* input, Input kind) {
    const bool a4 = kind == Input::Mxfp4;
    std::vector<double> x(up.k);
    for (int i = 0; i < up.k; ++i) { x[i] = test::bf16_to_f32(input[i]); }
    if (kind != Input::Bf16) { quantize(x, a4); }
    auto h = linear(up, x);
    for (double& v : h) {
        const double clipped = round_bf16(16 * std::tanh(round_bf16(v) / 16));
        v = clipped > 0 ? round_bf16(clipped * clipped) : 0;
    }
    if (kind != Input::Bf16) { quantize(h, a4); }
    return linear(down, h);
}

// Returns the last call's output bits.
std::vector<std::uint16_t> test_bank(const Bank& bank, const std::uint16_t* table, Input kind, bool raised = false) {
    const bool a4 = kind == Input::Mxfp4;
    const bool exact8 = kind == Input::Mxfp8Exact;
    const std::string name = a4 ? "MXFP4 x MXFP4" : kind == Input::Bf16 ? "MXFP4 x BF16" : exact8 ? "MXFP4 x MXFP8, exact sums" : "MXFP4 x MXFP8";
    constexpr auto shape = moe::kMistral5Shape;
    constexpr int H = 768, K = 10, E = 12, period = 17;
    const auto bytes = moe::mxfp4_record_bytes(shape);
    std::mt19937 rng(451);
    std::normal_distribution<float> normal(0.0F, 0.65F);
    std::vector<std::uint16_t> samples(period * H);
    for (auto& v : samples) { v = test::f32_to_bf16(normal(rng)); }
    std::fill_n(samples.begin() + H, 32, 1); // tiny, flushed
    for (int j = 0; j < H; j += 32) { samples[2 * H + j] = 0x4200; } // coarse groups
    if (a4) {
        // Include ties, the last representable peak and its BF16
        // successor. Change adjacent groups' scales independently.
        constexpr float ties[] = {0.25F, 0.75F, 1.25F, 1.75F, 2.5F, 3.5F, 5.0F, 6.0F};
        for (int i = 0; i < H; ++i) {
            float value = (i & 8 ? -1 : 1) * ties[i % 8];
            if (i % 64 == 32) { value = 6.03125F; }
            samples[3 * H + i] = test::f32_to_bf16(std::ldexp(value, i / 64 % 5 - 2));
        }
    }
    std::vector<int> indices(period * K);
    for (int i = 0; i < period * K; ++i) {
        indices[i] = i % K < 8 ? i % K : 8 + (i % K - 8 + i / K) % 4;
    }
    const auto which = [](int e) { return e < 2 ? e : 4 * (e - 1); };
    std::vector<std::uint8_t> records(E * bytes);
    std::vector<int> frames(E);
    for (int e = 0; e < E; ++e) {
        std::memcpy(records.data() + e * bytes, bank.records[which(e)].data(), bytes);
        if (raised) {
            std::vector<std::uint8_t> refs(H);
            moe::tall::raise_down_matrix(shape, records.data() + e * bytes, refs.data());
        }
        frames[e] = e % 2 ? -1 : e;
    }
    std::vector<double> oracle(period * K * H);
    std::atomic<int> next{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < 8; ++i) {
        workers.emplace_back([&] {
            for (int j = next++; j < period * K; j = next++) {
                const int e = which(indices[j]);
                auto y = expert(bank.up[e], bank.down[e], samples.data() + (j / K) * H, kind);
                std::copy(y.begin(), y.end(), oracle.begin() + j * H);
            }
        });
    }
    for (auto& worker : workers) { worker.join(); }
    auto weights = test::to_device(records);
    auto mapping = test::to_device(frames);
    auto scales = test::to_device(std::vector<moe::ExpertScales>(E));
    const auto* base = static_cast<const std::uint8_t*>(weights.p);
    DeviceBuffer staging(3 * bytes);
    ops::MoeExpertSource source{.frame_base = base, .frames = static_cast<int*>(mapping.p), .host_records = base,
                                .record_stride = bytes, .scales = static_cast<moe::ExpertScales*>(scales.p),
                                .staging_base = static_cast<std::uint8_t*>(staging.p), .staging_slots = 3};
    source.shape = shape;
    source.activation = a4 ? moe::ExpertActivation::kA4 : moe::ExpertActivation::kA16;
    source.wide_a16 = a4 || exact8 ? moe::WideA16::kExact : kind == Input::Bf16 ? moe::WideA16::kBf16 : moe::WideA16::kA8;
    source.ggml = {.gate_up_format = QType::MXFP4_E2M1_G32_E8M0, .down_format = QType::MXFP4_E2M1_G32_E8M0,
                   .record_bytes = bytes, .relu2 = table, .mxfp8_inputs = exact8, .tall_down = raised};
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "MX stream");
    std::vector<std::uint16_t> gold;
    // Same reduction limits for both activation formats. No NaNs, relative L2 plus gross-error cap
    // against the peak reference. Check each routed expert separately.
    // BF16 inputs lose nothing before the sums: the dense A16 products' limits.
    const auto limit = kind == Input::Bf16 ? test::ReductionCriterion{1.0 / 256, 1.0 / 256, 1.0 / 128}
                                           : test::ReductionCriterion{0.04, 1.0 / 256, 0.06};
    double worst = 0, peak = 0;
    bool mutated = false;
    for (int count : {1, 2, 7, 8, 9, 16, 17, 65, 127, 256, 257, 513}) {
        if (exact8 && count > 127) { break; } // its widest call
        const int entries = count * K, jobs = std::min(entries, E);
        std::vector<int> ids(entries);
        std::vector<std::uint16_t> input(count * H);
        for (int i = 0; i < count; ++i) {
            std::copy_n(indices.data() + (i % period) * K, K, ids.data() + i * K);
            std::copy_n(samples.data() + (i % period) * H, H, input.data() + i * H);
        }
        auto routed = test::to_device(ids);
        auto x = test::to_device(input);
        DeviceBuffer scores(entries * 4), gate(count * 4), scratch(ops::moe_dispatch_bytes(E, entries));
        scores.fill();
        gate.fill();
        auto dispatch = ops::carve_moe_dispatch(scratch.p, E, entries);
        ops::MoeRouting routes{Tensor(routed.p, DType::I32, {K, count}), Tensor(scores.p, DType::FP32, {K, count}),
                               Tensor(gate.p, DType::FP32, {count})};
        test::GuardedDeviceBuffer work(ops::moe_experts_workspace_bytes(shape, jobs, entries, count, source.activation,
                                                                         source.wide_a16));
        test::GuardedDeviceBuffer out(2ULL * H * entries);
        Tensor in(x.p, DType::BF16, {H, count}), y(out.data(), DType::BF16, {H, entries});
        auto call = [&](const ops::MoeExpertSource& src) {
            if (exact8) { ops::mxfp8_round(in, stream); } // the caller's part; rounded values round to themselves
            ops::moe_experts(in, dispatch, src, K, jobs, work.data(), y, stream);
        };
        ops::moe_dispatch(routes, E, dispatch, nullptr, stream);
        call(source);
        test::cuda_synchronize(stream);
        const auto bits = test::from_device<std::uint16_t>(out.data(), H * entries);
        const auto label = name + " T=" + std::to_string(count);
        if (count == 1) {
            auto invalid = source;
            moe::MissRequest dummy{};
            invalid.cpu.request = &dummy;
            // The MXFP8 route takes CPU misses, but not over a channel without its buffers; the others take none.
            const bool served = kind == Input::Mxfp8 || exact8;
            if (served) { invalid.cpu.max_jobs = invalid.cpu.max_columns = 1; }
            bool rejected = false;
            try { call(invalid); } catch (const std::invalid_argument&) { rejected = true; }
            check(rejected, name + (served ? " permitted an incomplete CPU channel" : " permitted a CPU channel"));
        }
        if (count == 1 || count == 17 || count == 513) {
            DecodeGraphDefinition def;
            DecodeGraphExecutable exec;
            def.capture(stream, [&] { call(source); });
            exec.instantiate(def);
            check(test::verify_repeatable(label, 3, stream, [&] { exec.launch(stream); }, {{out.data(), out.bytes()}}) == 0,
                  label + " variation under traffic");
            check(test::from_device<std::uint16_t>(out.data(), H * entries) == bits, label + " graph");
        }
        if (count == 17) {
            auto direct = source;
            direct.staging_base = nullptr;
            direct.staging_slots = 0;
            call(direct);
            test::cuda_synchronize(stream);
            check(test::from_device<std::uint16_t>(out.data(), H * entries) == bits, label + " direct");
        }
        check(!work.verify_guards(label) && !out.verify_guards(label), label + " guards");
        check(std::equal(gold.begin(), gold.end(), bits.begin()), label + " tile width");
        gold = bits;
        const auto within_limits = [&](const std::vector<std::uint16_t>& outputs, const std::string& route) {
            for (int entry = 0; entry < entries; ++entry) {
                const auto offset = entry % (period * K) * H;
                const auto* expected = oracle.data() + offset;
                std::vector<double> got(H);
                for (int j = 0; j < H; ++j) { got[j] = test::bf16_to_f32(outputs[entry * H + j]); }
                auto s = test::compute_reduction_stats(got.data(), expected, H);
                if (!test::reduction_passes(s, H, limit)) {
                    std::fprintf(stderr, "%s expert %d entry %d L2 %.8g max error %.8g max reference %.8g\n",
                                 route.c_str(), ids[entry], entry, s.relative_l2, s.maximum_absolute_error,
                                 s.maximum_absolute_reference);
                    check(false, route + " FP64 expert");
                    break;
                }
                worst = std::max(worst, s.relative_l2);
                if (s.maximum_absolute_reference > 0) {
                    peak = std::max(peak, s.maximum_absolute_error / s.maximum_absolute_reference);
                }
                if (count == 17 && entry == 0) {
                    for (int j = 0; j < H; j += 16) { std::swap_ranges(got.begin() + j, got.begin() + j + 8, got.begin() + j + 8); }
                    mutated = !test::reduction_passes(test::compute_reduction_stats(got.data(), expected, H), H, limit);
                }
            }
        };
        within_limits(bits, label);
        // Misses the CPU takes (MissRequest::a8). Such a job has no record: its place in the workspace keeps the fill below, which is no
        // address, so a pass that follows it faults. The CPU rounds x and h as the GPU does and sums exactly: the same bits where the GPU
        // does that too, the same limits where it does not.
        if ((kind == Input::Mxfp8 || exact8) && count <= 16) {
            const auto route = label + ", CPU-served misses";
            PinnedHostBuffer host(records.size());
            std::memcpy(host.data(), records.data(), records.size());
            moe::CpuMissService service({{.records = static_cast<const std::uint8_t*>(host.data()), .record_stride = bytes}},
                                        {.workers = 2, .max_jobs = 8, .max_columns = 64, .pcie_divisor = 2, .cpus = {},
                                         .activation = moe::ExpertActivation::kA16, .mxfp4 = true, .mxfp4_clamp = kClamp,
                                         .shape = shape});
            service.wake();
            auto shared = source;
            shared.cpu = service.channel(0);
            const auto served = service.served_experts();
            work.fill(0xa5);
            out.fill(0xff);
            call(shared);
            test::cuda_synchronize(stream);
            check(test::served_experts_past(service, served) > served, route + ": it served none");
            const auto shared_bits = test::from_device<std::uint16_t>(out.data(), H * entries);
            within_limits(shared_bits, route);
            check(!exact8 || shared_bits == bits, route + ": other bits than the GPU's");
            check(!work.verify_guards(route) && !out.verify_guards(route), route + " guards");
        }
    }
    cuda_check(cudaStreamDestroy(stream), "MX stream");
    check(mutated, name + " oracle missed swapped row halves");
    std::printf("%s, worst per-entry relative L2 %.8g, max error/peak %.8g\n", name.c_str(), worst, peak);
    return gold;
}

// WideA16::kBf16Wide: an expert of more than eight of the call's columns has kBf16's bits and any other kExact's, wherever its record
// is: in VRAM, staged, or computed by the CPU. test_bank and run hold those two routes to their oracles.
void test_mixed(const Bank& bank, const std::uint16_t* table, bool raised) {
    constexpr auto shape = moe::kMistral5Shape;
    constexpr int H = 768, K = 10, E = 80, popular = 36;
    const auto bytes = moe::mxfp4_record_bytes(shape);
    PinnedHostBuffer host(E * bytes);
    auto* records = static_cast<std::uint8_t*>(host.data());
    std::vector<std::uint8_t> refs(E * H);
    std::vector<int> frames(E);
    for (int e = 0; e < E; ++e) {
        std::memcpy(records + e * bytes, bank.records[e % bank.records.size()].data(), bytes);
        if (raised) { moe::tall::raise_down_matrix(shape, records + e * bytes, refs.data() + e * H); }
        frames[e] = e % 3 ? -1 : e;
    }
    auto vram = test::to_device(std::vector<std::uint8_t>(records, records + E * bytes));
    auto mapping = test::to_device(frames);
    auto scales = test::to_device(std::vector<moe::ExpertScales>(E));
    constexpr int slots = 48;
    DeviceBuffer staging(slots * bytes);
    void* mapped = nullptr;
    cuda_check(cudaHostGetDevicePointer(&mapped, host.data(), 0), "mapped records");
    ops::MoeExpertSource source{.frame_base = static_cast<const std::uint8_t*>(vram.p), .frames = static_cast<int*>(mapping.p),
                                .host_records = static_cast<const std::uint8_t*>(mapped), .record_stride = bytes,
                                .scales = static_cast<moe::ExpertScales*>(scales.p),
                                .staging_base = static_cast<std::uint8_t*>(staging.p), .staging_slots = slots};
    source.shape = shape;
    source.activation = moe::ExpertActivation::kA16;
    source.ggml = {.gate_up_format = QType::MXFP4_E2M1_G32_E8M0, .down_format = QType::MXFP4_E2M1_G32_E8M0,
                   .record_bytes = bytes, .relu2 = table, .tall_down = raised};
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "mixed stream");
    std::mt19937 rng(20261229);
    std::normal_distribution<float> normal(0.0F, 0.65F);
    for (int count : {128, 129, 300, 2048, 4096}) {
        const auto label = "MXFP4 mixed route T=" + std::to_string(count) + (raised ? " tall" : "");
        const int entries = count * K;
        std::vector<std::uint16_t> input(count * H);
        for (auto& v : input) { v = test::f32_to_bf16(normal(rng)); }
        // Rare expert r takes 1 + r % (few + 1) columns: some have few + 1, the first count of the BF16 tiles.
        constexpr int few = moe::kMixedExactColumns;
        std::vector<int> rare;
        for (int e = popular; e < E; ++e) { rare.insert(rare.end(), 1 + e % (few + 1), e); }
        std::vector<int> ids(entries), uses(E);
        for (int t = 0; t < count; ++t) {
            for (int k = 0; k < K; ++k) { ids[t * K + k] = (t * 7 + k * 3 + t / popular) % popular; }
        }
        // At most four rare experts a column, of different ids.
        check(rare.size() <= 4 * static_cast<std::size_t>(count), label + ": the rare experts fit");
        for (std::size_t i = 0; i < rare.size(); ++i) { ids[(i * 53 % count) * K + 9 - i / count] = rare[i]; }
        for (int e : ids) { ++uses[e]; }
        auto routed = test::to_device(ids);
        auto x = test::to_device(input);
        DeviceBuffer scores(entries * 4), gate(count * 4), scratch(ops::moe_dispatch_bytes(E, entries));
        scores.fill();
        gate.fill();
        auto dispatch = ops::carve_moe_dispatch(scratch.p, E, entries);
        ops::MoeRouting routes{Tensor(routed.p, DType::I32, {K, count}), Tensor(scores.p, DType::FP32, {K, count}),
                               Tensor(gate.p, DType::FP32, {count})};
        ops::moe_dispatch(routes, E, dispatch, nullptr, stream);
        Tensor in(x.p, DType::BF16, {H, count});
        const auto call = [&](const ops::MoeExpertSource& src) {
            test::GuardedDeviceBuffer work(ops::moe_experts_workspace_bytes(shape, E, entries, count, src.activation, src.wide_a16));
            test::GuardedDeviceBuffer out(2ULL * H * entries);
            work.fill(0xa5);
            out.fill(0xff);
            Tensor y(out.data(), DType::BF16, {H, entries});
            ops::moe_experts(in, dispatch, src, K, E, work.data(), y, stream);
            test::cuda_synchronize(stream);
            check(!work.verify_guards(label) && !out.verify_guards(label), label + " guards");
            return test::from_device<std::uint16_t>(out.data(), H * entries);
        };
        source.wide_a16 = moe::WideA16::kExact;
        const auto exact = call(source);
        source.wide_a16 = moe::WideA16::kBf16;
        const auto wide = call(source);
        source.wide_a16 = moe::WideA16::kBf16Wide;
        const auto expect = [&](const std::vector<std::uint16_t>& got, const std::string& how) {
            int narrow = 0, differ = 0;
            for (int i = 0; i < entries; ++i) {
                const bool rarely = uses[ids[i]] <= few;
                narrow += rarely;
                const auto* want = (rarely ? exact : wide).data() + static_cast<std::size_t>(i) * H;
                differ += !std::equal(want, want + H, got.data() + static_cast<std::size_t>(i) * H);
            }
            check(narrow > 100 && narrow < entries, label + ": the routing has experts on both sides");
            check(differ == 0, label + how + ": " + std::to_string(differ) + " entries differ from their route's");
        };
        check(exact != wide, label + ": the two routes round alike, so the test shows nothing");
        expect(call(source), " on the GPU");
        moe::CpuMissService service({{.records = records, .record_stride = bytes, .refs = raised ? refs.data() : nullptr}},
                                    {.workers = 4, .max_jobs = 16, .max_columns = 64, .pcie_divisor = 2,
                                     .wide_from = 65, .wide_jobs = 256, .cpus = {},
                                     .activation = moe::ExpertActivation::kA16, .mxfp4 = true, .mxfp4_clamp = kClamp, .shape = shape});
        service.wake();
        auto shared = source;
        shared.cpu = service.channel(0);
        shared.cpu.max_columns = count;
        shared.cpu.wide_from = 1;
        const auto before = service.served_experts();
        expect(call(shared), " with the CPU");
        check(test::served_experts_past(service, before) > before, label + ": the CPU served none");
        // An idle CPU beside a slow link takes every missing expert it may, those of more than eight columns as several jobs.
        moe::MissCostParams costs{};
        costs.pcie_expert_us = 1e6F;
        costs.cpu_base_us = costs.cpu_per_col_us = 1.0F;
        auto prices = test::to_device(std::vector<moe::MissCostParams>{costs});
        shared.plan_cost_params = static_cast<const moe::MissCostParams*>(prices.p);
        const auto all_of = [&](int most) {
            shared.cpu.max_split_columns = most;
            std::uint64_t missing = 0;
            for (int e = 0; e < E; ++e) { missing += frames[e] < 0 && uses[e] > 0 && uses[e] <= most; }
            const auto had = service.served_experts();
            const auto got = call(shared);
            const auto took = test::served_experts_past(service, had + missing - 1) - had;
            check(took == missing, label + ": the CPU took " + std::to_string(took) + " of " + std::to_string(missing) + " experts of up to " +
                                       std::to_string(most) + " columns");
            return got;
        };
        expect(all_of(few), " with wider CPU jobs");
        shared.wide_a16 = moe::WideA16::kExact; // whose every expert has the CPU's sums
        check(all_of(moe::kMaxCpuSplitColumns) == exact, label + ": the exact route with wider CPU jobs");
    }
    cuda_check(cudaStreamDestroy(stream), "mixed stream");
}
} // namespace mx_test

void run(const Bank& bank, int columns, const std::vector<std::uint16_t>& relu2, const std::uint16_t* d_relu2,
         std::mt19937& rng, bool raised) {
    const moe::ExpertShape shape = moe::kMistral5Shape;
    const int H = shape.hidden;
    const int experts = static_cast<int>(bank.records.size()), top_k = columns > 300 ? 10 : 8;
    const std::uint64_t record_bytes = moe::mxfp4_record_bytes(shape);
    const std::uint64_t stride = (record_bytes + 4095) / 4096 * 4096;
    const std::uint64_t pitch  = stride + 8192; // the frame pool's pitch exceeds the record stride
    std::uint8_t* host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    std::memset(host, 0, stride * experts);
    std::vector<std::uint8_t> refs(static_cast<std::size_t>(experts) * H);
    for (int e = 0; e < experts; ++e) {
        std::memcpy(host + e * stride, bank.records[e].data(), record_bytes);
        if (raised) { moe::tall::raise_down_matrix(shape, host + e * stride, refs.data() + static_cast<std::size_t>(e) * H); }
    }
    std::uint8_t* host_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0), "cudaHostGetDevicePointer");
    std::vector<std::int32_t> frames(experts, -1);
    int resident = 0;
    for (int e = 0; e < experts; e += 3) { frames[static_cast<std::size_t>(e)] = resident++; }
    std::uint8_t* d_frames_base = nullptr;
    constexpr int slots = 35; // 11 three-job passes and two slots of the next
    cuda_check(cudaMalloc(&d_frames_base, pitch * (resident + slots)), "cudaMalloc");
    std::vector<int> reservations(slots);
    for (int i = 0; i < slots; ++i) { reservations[i] = resident + slots - 1 - i; }
    auto* d_reservations = device_copy(reservations);
    auto* d_log = device_copy(std::vector<int>(slots + 1, -1));
    for (int e = 0; e < experts; ++e) {
        if (frames[static_cast<std::size_t>(e)] >= 0) {
            cuda_check(cudaMemcpy(d_frames_base + frames[static_cast<std::size_t>(e)] * pitch, host + e * stride, stride,
                                  cudaMemcpyHostToDevice), "cudaMemcpy");
        }
    }
    auto* d_frames = device_copy(frames);

    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(experts + 1) * columns);
    // For long prompts an odd prime period exercises different tile,
    // slice and row offsets without paying for duplicate exact dots.
    const int period = columns > 300 ? 251 : columns;
    for (int i = 0; i < period * (experts + 1); ++i) { logits[i] = n(rng); }
    for (int t = period; t < columns; ++t) {
        std::copy_n(logits.data() + t % period * (experts + 1), experts + 1, logits.data() + t * (experts + 1));
    }
    std::vector<int> forced(std::begin(kForced), std::end(kForced));
    for (int e = 0; e < bank.fixtures; ++e) { forced.push_back(e); }
    for (int t = 0; t < columns; ++t) {
        for (const int e : forced) { logits[static_cast<std::size_t>(t) * (experts + 1) + e] += 8.0F; }
    }
    auto* d_logits = device_copy(logits);
    std::int32_t* d_ids = nullptr;
    float *d_weights = nullptr, *d_gate = nullptr;
    cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_weights, sizeof(float) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_gate, sizeof(float) * columns), "cudaMalloc");
    infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {top_k, columns}), Tensor(d_weights, DType::FP32, {top_k, columns}),
                                      Tensor(d_gate, DType::FP32, {columns})};
    infernix::ops::moe_route(Tensor(d_logits, DType::FP32, {experts + 1, columns}), top_k, routing, nullptr);
    void* d_dispatch = nullptr;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, top_k * columns)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, top_k * columns);

    std::vector<std::uint16_t> x(static_cast<std::size_t>(H) * columns);
    std::uniform_int_distribution<int> binades(-30, 10);
    for (int t = 0; t < period; ++t) {
        for (int j = 0; j < H; ++j) {
            const float v = t % 3 == 1 ? std::ldexp(n(rng), binades(rng)) : n(rng);
            x[static_cast<std::size_t>(t) * H + j] =
                canon::f32_to_bf16_rn(t % 4 != 0 ? v : shared_sign(j) ? -std::fabs(v) : std::fabs(v));
        }
    }
    for (int t = period; t < columns; ++t) { std::copy_n(x.data() + t % period * H, H, x.data() + t * H); }
    if (columns == 40) { x[static_cast<std::size_t>(7) * H + 100] = 0x7F80U; } // a column with an Inf: NaN outputs
    auto* d_x = device_copy(x);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(top_k) * columns);
    cuda_check(cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "cudaMemcpy");
    for (const int e : forced) {
        int seen = 0;
        for (int t = 0; t < columns; ++t) {
            for (int k = 0; k < top_k; ++k) { seen += ids[static_cast<std::size_t>(t) * top_k + k] == e; }
        }
        check(seen == columns, "expert " + std::to_string(e) + " is routed in every column of the " + std::to_string(columns) +
                                   "-column call (" + std::to_string(seen) + ")");
    }

    // The oracle: every routed (column, expert) pair by the exact expert, on worker threads.
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(H) * top_k * columns);
    {
        std::atomic<int> next{0};
        const auto work = [&] {
            for (int i = next++; i < period * top_k; i = next++) {
                const int t = i / top_k;
                const auto e = static_cast<std::size_t>(ids[static_cast<std::size_t>(i)]);
                const std::vector<std::uint16_t> xc(x.begin() + static_cast<std::ptrdiff_t>(t) * H,
                                                    x.begin() + static_cast<std::ptrdiff_t>(t + 1) * H);
                const auto y = exact_expert(bank.up[e], bank.down[e], xc, relu2);
                std::memcpy(&expected[static_cast<std::size_t>(i) * H], y.data(), H * sizeof(std::uint16_t));
            }
        };
        std::vector<std::thread> threads;
        for (unsigned w = 0; w < std::max(1U, std::min(16U, std::thread::hardware_concurrency())); ++w) { threads.emplace_back(work); }
        for (auto& th : threads) { th.join(); }
    }

    for (int t = period; t < columns; ++t) {
        const int first = t % period * top_k;
        check(std::equal(ids.data() + first, ids.data() + first + top_k, ids.data() + t * top_k),
              "repeated prompt row routed differently");
        std::copy_n(expected.data() + first * H, top_k * H, expected.data() + t * top_k * H);
    }
    const int max_jobs = std::min(experts, top_k * columns);
    std::uint8_t* d_staging = nullptr;
    cuda_check(cudaMalloc(&d_staging, pitch * 256), "cudaMalloc");
    void* d_workspace = nullptr;
    cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(shape, max_jobs, top_k * columns, columns,
                                                                                  moe::ExpertActivation::kA16,
                                                                                  moe::WideA16::kExact)),
               "cudaMalloc");
    std::vector<moe::ExpertScales> scales(experts);
    auto* d_scales = device_copy(scales);
    std::uint16_t* d_out = nullptr;
    cuda_check(cudaMalloc(&d_out, expected.size() * sizeof(std::uint16_t)), "cudaMalloc");
    cudaStream_t fork_stream = nullptr, split_stream = nullptr;
    cudaEvent_t fork_events[2]{}, split_events[2]{};
    cudaEvent_t overlap_events[5]{};
    cuda_check(cudaStreamCreateWithFlags(&fork_stream, cudaStreamNonBlocking), "stream");
    cuda_check(cudaStreamCreateWithFlags(&split_stream, cudaStreamNonBlocking), "stream");
    for (auto& e : fork_events) { cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event"); }
    for (auto& e : split_events) { cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event"); }
    for (auto& e : overlap_events) { cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event"); }

    // The CPU route (cpu/mxfp4_expert.h through the MXFP4 team) serving misses.
    moe::CpuMissService service({{.records = host, .record_stride = stride, .refs = raised ? refs.data() : nullptr}},
                                {.workers = 4, .max_jobs = 8, .max_columns = 64, .pcie_divisor = 2,
                                 .wide_from = 65, .wide_jobs = moe::kMaxCpuJobs, .cpus = {},
                                 .activation = moe::ExpertActivation::kA16, .mxfp4 = true, .mxfp4_clamp = kClamp,
                                 .shape = shape});

    Tier tier(host, host_device, stride);
    std::vector<const std::uint8_t*> table(experts);
    for (int e = 0; e < experts; ++e) {
        if (e % 2 == 0) { table[e] = host_device + e * stride; }
    }
    auto* d_table = device_copy(table);
    // An expert costs the CPU 10 us a column and the link 40, so both sides get some of a call's misses.
    const moe::MissCostParams costs{.pcie_expert_us = 40.0F, .gpu_mma_per_col_us = 0.0F, .cpu_base_us = 0.0F, .cpu_per_col_us = 10.0F,
                                    .max_cpu_jobs = 0, .max_cpu_job_columns = 0, .max_forced_cpu_jobs = 0, .copied_ahead_cost = 0};
    auto* d_costs = device_copy(std::vector<moe::MissCostParams>{costs});
    moe::CpuMissService tier_cpu({{.record_stride = stride}},
                                {.workers = 2, .max_jobs = 1, .max_columns = 64, .cpus = {},
                                 .activation = moe::ExpertActivation::kA16, .mxfp4 = true, .mxfp4_clamp = kClamp,
                                 .shape = shape, .records = &tier});
    struct Config {
        int slots;
        bool fork;
        bool cpu;
        const char* name;
        bool split = false; // a forked call's misses staged in two launches (MoeExpertSource::split_stream)
        bool land = false;
        bool tiered = false;
        bool overlap = false;
        bool prompt = false; // a prompt call's CPU share: hundreds of jobs, split by the miss planner's costs
    };
    const Config configs[] = {{0, false, false, "zero-copy"},
                              {3, false, false, "3 staging slots"},
                              {3, false, false, "3 staging slots, partial landing", false, true},
                              {64, false, false, "64 staging slots"},
                              {32, false, false, "overlapping halves", false, false, false, true},
                              {6, false, false, "overlap with partial last pass", false, false, false, true},
                              {6, false, false, "three-job halves with landings", false, true, false, true},
                              {32, false, false, "sixteen-job halves with landings", false, true, false, true},
                              {64, false, false, "thirty-two-job halves with landings", false, true, false, true},
                              {128, false, false, "sixty-four-job halves with landings", false, true, false, true},
                              {256, false, false, "large buffer with landings", false, true, false, true},
                              {64, true, false, "forked"},
                              {64, true, false, "forked, split staging", true},
                              {64, false, true, "CPU-served misses"},
                              {64, false, true, "a prompt's CPU share", false, false, false, false, true},
                              {32, false, true, "a prompt's CPU share, overlapping halves", false, false, false, true, true},
                              {64, true, true, "forked, CPU-served misses"},
                              {3, false, false, "tiered, partial landing", false, true, true},
                              {3, false, false, "tiered, fetch", false, false, true},
                              {64, true, true, "tiered, CPU and fetch", false, false, true}};
    for (const auto& config : configs) {
        // The fork takes narrow calls only: an MXFP4 bank's up to moe_narrow_call_columns (16), whatever its jobs' widths.
        if (config.fork && columns > infernix::ops::moe_narrow_call_columns(QType::MXFP4_E2M1_G32_E8M0, moe::WideA16::kExact)) {
            continue;
        }
        if (config.cpu && !config.prompt && columns > 64) { continue; } // the service's max_columns
        if (config.land && columns != 300) { continue; }
        // Long prompts exercise both serialized and overlapped staging.
        if (columns > 300 && config.slots != 64 && config.slots != 32) { continue; }
        if (config.prompt && columns > 300) { continue; } // no expert of this bank is thin enough past that
        if (raised && config.tiered) { continue; } // the SSD tier's records stay as stored
        const std::string place = std::string(config.name) + (raised ? ", tall down matrices" : "");
        infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
        cuda_check(cudaMemset(d_out, 0xFF, expected.size() * sizeof(std::uint16_t)), "cudaMemset");
        infernix::ops::MoeExpertSource source{.frame_base    = d_frames_base,
                                              .frames        = d_frames,
                                              .host_records  = host_device,
                                              .record_stride = stride,
                                              .scales        = d_scales,
                                              .staging_base  = config.slots > 0 ? d_staging : nullptr,
                                              .staging_slots = config.slots};
        source.activation   = moe::ExpertActivation::kA16;
        source.shape        = shape;
        source.frame_stride = pitch;
        source.wide_a16     = moe::WideA16::kExact;
        source.ggml         = {.gate_up_format = QType::MXFP4_E2M1_G32_E8M0,
                               .down_format    = QType::MXFP4_E2M1_G32_E8M0,
                               .record_bytes   = record_bytes,
                               .relu2          = d_relu2,
                               .tall_down      = raised};
        if (config.land) {
            // An unreserved miss must use staging, leaving its log
            // entry untouched even when a later miss can land.
            for (int j = 0; j < slots; ++j) {
                reservations[j] = config.overlap && (j % 7 == 0) ? -1 : resident + slots - 1 - j;
            }
            cuda_check(cudaMemcpy(d_reservations, reservations.data(), slots * sizeof(int), cudaMemcpyHostToDevice),
                       "reservation holes");
            cuda_check(cudaMemset(d_log, 0xff, sizeof(int) * (slots + 1)), "landing reset");
            source.landing = d_reservations;
            source.landed = d_log;
            source.landing_slots = slots;
        }
        if (config.overlap) {
            source.overlap_stream = fork_stream;
            std::copy_n(overlap_events, 5, source.overlap_events);
        }
        if (config.fork) {
            // The fork handles one pass. The 80-expert bank can
            // exceed 64 potential jobs at verification widths.
            source.staging_slots = std::max(source.staging_slots, max_jobs);
            source.fork_stream    = fork_stream;
            source.fork_events[0] = fork_events[0];
            source.fork_events[1] = fork_events[1];
        }
        if (config.split) {
            source.split_stream    = split_stream;
            source.split_events[0] = split_events[0];
            source.split_events[1] = split_events[1];
        }
        auto& team = config.tiered ? tier_cpu : service;
        const int fetched = tier.requests.load(), reads = tier.reads.load();
        if (config.tiered) {
            source.host_records = nullptr;
            source.host_table = d_table;
            source.fetch = tier.fetch.channel(0);
        }
        if (config.cpu) {
            team.wake();
            source.cpu = team.channel(0);
        }
        if (config.prompt) {
            source.cpu.max_columns  = moe::kMaxCpuCallColumns;
            source.cpu.wide_from    = 1;
            source.plan_cost_params = d_costs;
        }
        Tensor tx(d_x, DType::BF16, {H, columns});
        Tensor out(d_out, DType::BF16, {H, top_k * columns});
        const std::uint64_t forks  = infernix::ops::testing::moe_forked_calls(columns);
        const std::uint64_t served = team.served_experts();
        infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
        cuda_check(cudaDeviceSynchronize(), "moe_experts");
        if (config.land) {
            std::vector<int> log(slots + 1), jobs(experts);
            int count = 0;
            cuda_check(cudaMemcpy(log.data(), d_log, log.size() * sizeof(int), cudaMemcpyDeviceToHost), "log");
            cuda_check(cudaMemcpy(&count, dispatch.job_count, sizeof(int), cudaMemcpyDeviceToHost), "count");
            cuda_check(cudaMemcpy(jobs.data(), dispatch.jobs, jobs.size() * sizeof(int), cudaMemcpyDeviceToHost), "jobs");
            check(count > slots && count <= experts, "exercise partial last landing and overflow passes");
            std::vector<int> wanted(slots + 1, -1);
            std::vector<std::uint8_t> copy(record_bytes);
            const int pass = config.overlap ? config.slots / 2 : config.slots;
            for (int base = 0; base < std::min(count, slots); base += pass) {
                int next = base;
                for (int j = base; j < std::min(count, base + pass) && next < slots; ++j) {
                    if (frames[jobs[j]] >= 0) { continue; }
                    if (reservations[next] < 0) { ++next; continue; }
                    const int e = wanted[next] = jobs[j];
                    cuda_check(cudaMemcpy(copy.data(), d_frames_base + pitch * reservations[next++], record_bytes,
                                          cudaMemcpyDeviceToHost), "landed frame");
                    check(std::memcmp(copy.data(), host + stride * e, record_bytes) == 0, "wrong landed record");
                }
            }
            check(log == wanted, "landing log, resident holes or trailing guard");
        }
        if (config.fork) {
            check(infernix::ops::testing::moe_forked_calls(columns) == forks + 1,
                  "mxfp4 experts at " + std::to_string(columns) + " columns, " + place + ": the call did not take the fork");
        }
        if (config.cpu && !(config.prompt && columns == 300)) {
            check(infernix::test::served_experts_past(team, served) > served,
                  "mxfp4 experts at " + std::to_string(columns) + " columns, " + place + ": the CPU served no expert");
        }
        std::vector<std::uint16_t> actual(expected.size());
        cuda_check(cudaMemcpy(actual.data(), d_out, actual.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "cudaMemcpy");
        std::size_t bad = 0, first_bad = actual.size();
        for (std::size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != expected[i]) {
                first_bad = std::min(first_bad, i);
                ++bad;
            }
        }
        char what[320];
        if (bad != 0) {
            const std::size_t entry = first_bad / static_cast<std::size_t>(H);
            std::snprintf(what, sizeof what,
                          "mxfp4 experts at %d columns, %s: %zu of %zu outputs differ (first: entry %zu, expert %d (%s), row "
                          "%zu: %04x, CPU %04x)",
                          columns, place.c_str(), bad, actual.size(), entry, ids[entry],
                          bank.names[static_cast<std::size_t>(ids[entry])].c_str(), first_bad % H, actual[first_bad],
                          expected[first_bad]);
        } else {
            std::snprintf(what, sizeof what, "mxfp4 experts at %d columns, %s", columns, place.c_str());
        }
        check(bad == 0, what);
        if (config.cpu && columns <= 16) {
            // Reconstruct skip eligibility from the actual routed
            // IDs and original resident map. In particular a single
            // high-weight occurrence keeps every entry of the job.
            std::vector<int> best(experts, top_k), multiplicity(experts);
            for (int i = 0; i < columns * top_k; ++i) {
                best[ids[i]] = std::min(best[ids[i]], i % top_k);
                ++multiplicity[ids[i]];
            }
            bool changed = false;
            for (int rank : {1, 5, 9}) {
                auto tail = source;
                tail.tail_skip_rank = rank;
                auto oracle = expected;
                for (int i = 0; i < columns * top_k; ++i) {
                    const int id = ids[i];
                    if (frames[id] < 0 && multiplicity[id] <= moe::kMaxColumns && best[id] >= rank) {
                        std::fill_n(oracle.data() + i * H, H, std::uint16_t{0});
                    }
                }
                changed |= oracle != expected;
                cuda_check(cudaMemset(d_out, 0xff, actual.size() * sizeof(std::uint16_t)), "tail sentinel");
                infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
                infernix::ops::moe_experts(tx, dispatch, tail, top_k, max_jobs, d_workspace, out, nullptr);
                cuda_check(cudaDeviceSynchronize(), "tail jobs");
                cuda_check(cudaMemcpy(actual.data(), d_out, actual.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                           "tail output");
                check(actual == oracle, std::string(what) + " tail rank " + std::to_string(rank));
            }
            check(changed, "tail test did not distinguish dropped contributions");
        }
        if (config.tiered) {
            if (!config.cpu) { check(tier.requests > fetched, "missing SSD fetch"); }
            if (config.cpu && columns == 1) {
                check(tier.reads > reads && tier.finishes == tier.reads, "missing or leaked CPU demand");
            }
            if (columns == 1) {
                auto* error = device_copy(std::vector<std::uint32_t>{0});
                source.error = error;
                tier.fail = true;
                infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
                infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
                cuda_check(cudaDeviceSynchronize(), "failed tier read");
                std::uint32_t status = 0;
                cuda_check(cudaMemcpy(&status, error, sizeof(status), cudaMemcpyDeviceToHost), "tier status");
                check(status == EIO && tier.finishes == tier.reads, "missing SSD read error or leaked ticket");
                tier.fail = false;
                cudaFree(error);
            }
        }
        if (config.cpu && !config.tiered && columns == 1) {
            // Lose one request after a real CPU-served call. A private
            // mailbox isolates the failure from the live worker, with
            // a stationary heartbeat and no reply. Both stream layouts
            // must report the bank and cause without losing the context.
            struct Silent {
                moe::MissRequest request;
                std::uint32_t beat, done, error;
            };
            Silent *mail = nullptr, *device = nullptr;
            cuda_check(cudaHostAlloc(&mail, sizeof(Silent), cudaHostAllocMapped), "silent channel");
            std::memset(mail, 0, sizeof(Silent));
            cuda_check(cudaHostGetDevicePointer(&device, mail, 0), "mapped silent channel");
            auto broken = source;
            broken.cpu.request = &device->request;
            broken.cpu.done = &device->done;
            broken.cpu.heartbeat = &device->beat;
            broken.cpu.layer = 7;
            broken.error = &device->error;
            broken.heartbeat_timeout_ns = 1'000'000;
            infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
            infernix::ops::moe_experts(tx, dispatch, broken, top_k, max_jobs, d_workspace, out, nullptr);
            cuda_check(cudaDeviceSynchronize(), "silent MXFP4 host");
            check(mail->request.sequence && mail->request.jobs > 0 &&
                  mail->error == ((7U << 16U) | moe::kErrorHostSilent), "silent MXFP4 host did not fail closed");
            cuda_check(cudaFreeHost(mail), "free silent channel");
        }
        // Repeated identical calls (with a side stream's copy beside them) give the first call's bits.
        if (config.slots >= 64 && !config.split && !config.cpu) {
            const int repeat_bad = infernix::test::verify_repeatable(
                what, 3, nullptr,
                [&] {
                    infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
                    infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
                },
                {infernix::test::OutputRegion{d_out, expected.size() * sizeof(std::uint16_t)}});
            check(repeat_bad == 0, std::string(what) + ": repeated calls differ");
        }
    }

    if (service.failure().size() != 0) { check(false, "the MXFP4 miss service failed: " + service.failure()); }
    // An MXFP4 bank without its activation table is refused.
    {
        infernix::ops::MoeExpertSource source{.frame_base = d_frames_base, .frames = d_frames, .host_records = host_device,
                                              .record_stride = stride, .scales = d_scales};
        source.activation   = moe::ExpertActivation::kA16;
        source.shape        = shape;
        source.frame_stride = pitch;
        source.ggml         = {.gate_up_format = QType::MXFP4_E2M1_G32_E8M0, .down_format = QType::MXFP4_E2M1_G32_E8M0,
                               .record_bytes = record_bytes};
        bool refused = false;
        try {
            Tensor tx(d_x, DType::BF16, {H, columns});
            Tensor out(d_out, DType::BF16, {H, top_k * columns});
            infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
        } catch (const std::exception&) { refused = true; }
        check(refused, "an MXFP4 bank without its activation table must be refused");
    }
    cudaFree(d_out);
    cudaFree(d_scales);
    cudaFree(d_workspace);
    cudaFree(d_staging);
    cudaFree(d_log);
    cudaFree(d_table);
    cudaFree(d_costs);
    cudaFree(d_reservations);
    cudaFree(d_x);
    cudaFree(d_dispatch);
    cudaFree(d_ids);
    cudaFree(d_weights);
    cudaFree(d_gate);
    cudaFree(d_logits);
    cudaFree(d_frames);
    cudaFree(d_frames_base);
    cudaFreeHost(host);
    cudaStreamDestroy(fork_stream);
    cudaStreamDestroy(split_stream);
    for (auto e : fork_events) { cudaEventDestroy(e); }
    for (auto e : split_events) { cudaEventDestroy(e); }
    for (auto e : overlap_events) { cudaEventDestroy(e); }
}

// --bench <spread> [columns...]: one layer's expert call (512 experts every one resident, top-10: Mistral 5's routed
// experts) on the narrow kernels, timed as a CUDA graph of 16 calls with 16 different routings (so a call's experts are
// mostly cold in L2: 16 x 10 of 3.34 MB records). <spread> 2 gives every row the int64 sums (the checkpoint's rows but
// 279); 32 makes a row of every row group wide, so every warp and down CTA sums in int128 (option (1) of design
// §9.8(a)'s WS3 decision, all rows int128). Rows and columns share their signs so that a column leaves one hidden unit in
// seven live, the checkpoint's share; `--bench-tall` and `--bench-b16-tall` time the same call over the tall form.
void bench(int spread, const std::vector<int>& widths, const std::uint16_t* d_relu2, std::mt19937& rng,
           moe::WideA16 route, moe::ExpertActivation activation, bool raised) {
    const moe::ExpertShape shape = moe::kMistral5Shape;
    const int H = shape.hidden;
    constexpr int experts = 512, top_k = 10, distinct = 32, routings = 16, reps = 20;
    const std::uint64_t record_bytes = moe::mxfp4_record_bytes(shape), stride = record_bytes;
    std::uint8_t* d_frames_base = nullptr;
    cuda_check(cudaMalloc(&d_frames_base, stride * experts), "cudaMalloc");
    for (int d = 0; d < distinct; ++d) {
        Plain up = random_matrix(shape.intermediate, shape.hidden, spread, rng);
        align_rows(up, 7, rng);
        auto record = pack_record(shape, up, random_matrix(shape.hidden, shape.intermediate, spread, rng));
        if (raised) {
            std::vector<std::uint8_t> refs(H);
            moe::tall::raise_down_matrix(shape, record.data(), refs.data());
        }
        for (int e = d; e < experts; e += distinct) {
            cuda_check(cudaMemcpy(d_frames_base + e * stride, record.data(), record_bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
        }
    }
    std::vector<std::int32_t> frames(experts);
    for (int e = 0; e < experts; ++e) { frames[static_cast<std::size_t>(e)] = e; }
    auto* d_frames = device_copy(frames);
    std::vector<moe::ExpertScales> scales(experts);
    auto* d_scales = device_copy(scales);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    std::normal_distribution<float> n(0.0F, 1.0F);
    for (const int columns : widths) {
        const int entries = top_k * columns, max_jobs = std::min(experts, entries);
        std::vector<void*> buffers;
        std::vector<infernix::ops::MoeDispatch> dispatches;
        for (int k = 0; k < routings; ++k) {
            std::vector<float> logits(static_cast<std::size_t>(experts + 1) * columns);
            for (auto& v : logits) { v = n(rng); }
            auto* d_logits = device_copy(logits);
            std::int32_t* d_ids = nullptr;
            float *d_weights = nullptr, *d_gate = nullptr;
            cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * entries), "cudaMalloc");
            cuda_check(cudaMalloc(&d_weights, sizeof(float) * entries), "cudaMalloc");
            cuda_check(cudaMalloc(&d_gate, sizeof(float) * columns), "cudaMalloc");
            infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {top_k, columns}),
                                              Tensor(d_weights, DType::FP32, {top_k, columns}),
                                              Tensor(d_gate, DType::FP32, {columns})};
            infernix::ops::moe_route(Tensor(d_logits, DType::FP32, {experts + 1, columns}), top_k, routing, nullptr);
            void* d_dispatch = nullptr;
            cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, entries)), "cudaMalloc");
            dispatches.push_back(infernix::ops::carve_moe_dispatch(d_dispatch, experts, entries));
            infernix::ops::moe_dispatch(routing, experts, dispatches.back(), nullptr, nullptr);
            for (void* p : {static_cast<void*>(d_logits), static_cast<void*>(d_ids), static_cast<void*>(d_weights),
                            static_cast<void*>(d_gate), d_dispatch}) {
                buffers.push_back(p);
            }
        }
        std::vector<std::uint16_t> x(static_cast<std::size_t>(H) * columns);
        for (std::size_t i = 0; i < x.size(); ++i) {
            const float v = std::fabs(n(rng));
            x[i]          = canon::f32_to_bf16_rn(shared_sign(static_cast<int>(i % H)) ? -v : v);
        }
        auto* d_x = device_copy(x);
        void* d_workspace = nullptr;
        cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(shape, max_jobs, entries, columns,
                                                                                      activation,
                                                                                      route)),
                   "cudaMalloc");
        std::uint16_t* d_out = nullptr;
        cuda_check(cudaMalloc(&d_out, sizeof(std::uint16_t) * H * entries), "cudaMalloc");
        // Every expert is resident, so the host records (required by the source) are never read.
        infernix::ops::MoeExpertSource source{.frame_base = d_frames_base, .frames = d_frames, .host_records = d_frames_base,
                                              .record_stride = stride, .scales = d_scales, .staging_base = nullptr,
                                              .staging_slots = 0};
        source.activation   = activation;
        source.shape        = shape;
        source.frame_stride = stride;
        source.wide_a16     = route;
        source.ggml         = {.gate_up_format = QType::MXFP4_E2M1_G32_E8M0, .down_format = QType::MXFP4_E2M1_G32_E8M0,
                               .record_bytes = record_bytes, .relu2 = d_relu2, .tall_down = raised};
        Tensor tx(d_x, DType::BF16, {H, columns});
        Tensor out(d_out, DType::BF16, {H, entries});
        const auto calls = [&] {
            for (const auto& dispatch : dispatches) {
                infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, stream);
            }
        };
        calls(); // eager once: any refusal surfaces here
        cuda_check(cudaStreamSynchronize(stream), "warm-up");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        calls();
        cuda_check(cudaStreamEndCapture(stream, &graph), "capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        cuda_check(cudaGraphLaunch(exec, stream), "graph");
        cudaEvent_t start = nullptr, stop = nullptr;
        cuda_check(cudaEventCreate(&start), "event");
        cuda_check(cudaEventCreate(&stop), "event");
        cuda_check(cudaEventRecord(start, stream), "event");
        for (int r = 0; r < reps; ++r) { cuda_check(cudaGraphLaunch(exec, stream), "graph"); }
        cuda_check(cudaEventRecord(stop, stream), "event");
        cuda_check(cudaEventSynchronize(stop), "event");
        float ms = 0.0F;
        cuda_check(cudaEventElapsedTime(&ms, start, stop), "event");
        const double us = 1e3 * ms / (reps * routings);
        // The distinct experts a call reads (the routings' job counts; the dispatch is on the device, so from the ids).
        std::vector<std::int32_t> jobs(routings);
        for (int k = 0; k < routings; ++k) {
            cuda_check(cudaMemcpy(&jobs[static_cast<std::size_t>(k)], dispatches[static_cast<std::size_t>(k)].job_count,
                                  sizeof(std::int32_t), cudaMemcpyDeviceToHost),
                       "cudaMemcpy");
        }
        double mean_jobs = 0.0;
        for (const int j : jobs) { mean_jobs += j; }
        mean_jobs /= routings;
        std::printf("mxfp4 experts, spread %2d, %4d columns (top-10 of 512, resident): %8.2f us a layer call, %.1f experts, "
                    "%6.0f GB/s of records\n",
                    spread, columns, us, mean_jobs, mean_jobs * static_cast<double>(record_bytes) / (us * 1e-6) / 1e9);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_out);
        cudaFree(d_workspace);
        cudaFree(d_x);
        for (void* p : buffers) { cudaFree(p); }
    }
    cudaStreamDestroy(stream);
    cudaFree(d_scales);
    cudaFree(d_frames);
    cudaFree(d_frames_base);
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_mxfp4) {
    try {
        std::mt19937 rng(20261218);
        std::vector<std::uint16_t> relu2(65536);
        moe::mxfp4_relu2_table(kClamp, relu2.data());
        auto* d_relu2 = device_copy(relu2);
        const bool mx8 = argc > 1 && std::strcmp(argv[1], "--bench-a8") == 0;
        const bool mx4 = argc > 1 && std::strcmp(argv[1], "--bench-a4") == 0;
        const bool mixed = argc > 1 && std::strcmp(argv[1], "--bench-mixed-tall") == 0;
        const bool b16_tall = argc > 1 && std::strcmp(argv[1], "--bench-b16-tall") == 0;
        const bool b16 = b16_tall || (argc > 1 && std::strcmp(argv[1], "--bench-b16") == 0);
        const bool raised = b16_tall || mixed || (argc > 1 && std::strcmp(argv[1], "--bench-tall") == 0);
        if (mx8 || mx4 || b16 || raised || (argc > 1 && std::strcmp(argv[1], "--bench") == 0)) {
            const int spread = argc > 2 ? std::atoi(argv[2]) : 2;
            std::vector<int> widths;
            for (int i = 3; i < argc; ++i) { widths.push_back(std::atoi(argv[i])); }
            if (widths.empty()) { widths = {1, 2, 4, 8, 16, 64}; }
            std::puts(mx8 ? "MXFP4 x MXFP8" : mx4 ? "MXFP4 x MXFP4" : b16 ? "MXFP4 x BF16" : "MXFP4 x A16");
            bench(spread, widths, d_relu2, rng,
                  mx8 ? moe::WideA16::kA8 : b16 ? moe::WideA16::kBf16 : mixed ? moe::WideA16::kBf16Wide : moe::WideA16::kExact,
                  mx4 ? moe::ExpertActivation::kA4 : moe::ExpertActivation::kA16, raised);
            cudaFree(d_relu2);
            return 0;
        }
        lossless_bank();
        const Bank bank = make_bank(80, rng);
        for (const auto kind : {mx_test::Input::Mxfp8, mx_test::Input::Mxfp8Exact, mx_test::Input::Mxfp4}) {
            (void)mx_test::test_bank(bank, d_relu2, kind);
        }
        const auto stored = mx_test::test_bank(bank, d_relu2, mx_test::Input::Bf16);
        check(mx_test::test_bank(bank, d_relu2, mx_test::Input::Bf16, true) == stored,
              "the BF16 route's bits differ over tall down matrices");
        mx_test::test_mixed(bank, d_relu2, false);
        mx_test::test_mixed(bank, d_relu2, true);
        std::printf("bank: %d checkpoint experts", bank.fixtures);
        for (int e = 0; e < bank.fixtures; ++e) { std::printf(" %s", bank.names[static_cast<std::size_t>(e)].c_str()); }
        std::printf(", %d random\n", static_cast<int>(bank.records.size()) - bank.fixtures);
        // Up to eight columns the up pass streams its weights (narrow_mxfp4_stream.cuh).
        for (const int columns : {1, 3, 6, 8, 9, 16, 40, 127, 128, 300, 4096, 8191, 8192, 8193, 16383, 16384}) {
            run(bank, columns, relu2, d_relu2, rng, false);
        }
        for (const int columns : {1, 3, 8, 9, 16, 40, 128, 300, 8192}) { run(bank, columns, relu2, d_relu2, rng, true); }
        cudaFree(d_relu2);
        // The miss service takes MXFP4 banks only as Options::mxfp4 at Mistral 5's geometry, from pinned records.
        std::vector<std::uint8_t> records(moe::mxfp4_record_bytes(moe::kMistral5Shape));
        const std::uint64_t stride = records.size();
        const auto refused = [&](std::vector<moe::CpuMissService::Layer> layers, moe::CpuMissService::Options options) {
            try {
                moe::CpuMissService service(std::move(layers), std::move(options));
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        const moe::ExpertScales scales{};
        check(refused({{.records = records.data(), .record_stride = stride}},
                      {.activation = moe::ExpertActivation::kA16, .mxfp4 = true, .shape = moe::kFlashNextShape}),
              "an MXFP4 service at another geometry must be refused");
        check(refused({{.records = records.data(), .record_stride = stride}},
                      {.activation = moe::ExpertActivation::kA16, .shape = moe::kMistral5Shape}),
              "a service of NVFP4 banks at Mistral 5's geometry must be refused");
        check(refused({{.records = records.data(), .record_stride = stride, .scales = &scales}},
                      {.activation = moe::ExpertActivation::kA16, .mxfp4 = true, .shape = moe::kMistral5Shape}),
              "an MXFP4 service layer with expert scalars must be refused");
        check(refused({{.records = records.data(), .record_stride = stride - 4096}},
                      {.activation = moe::ExpertActivation::kA16, .mxfp4 = true, .shape = moe::kMistral5Shape}),
              "an MXFP4 service layer whose stride is below the record must be refused");
        check(refused({{.records = records.data(), .record_stride = stride}},
                      {.activation = moe::ExpertActivation::kA16, .ggml_a8 = true, .mxfp4 = true, .shape = moe::kMistral5Shape}),
              "an MXFP4 service on the 8-bit route must be refused");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d MXFP4 expert checks failed\n", g_failures);
        return 1;
    }
    std::printf("MXFP4 experts: A16 bit-equal to the exact expert, MXFP8 and MXFP4 inputs within bounds, repeatable\n");
    return 0;
}
