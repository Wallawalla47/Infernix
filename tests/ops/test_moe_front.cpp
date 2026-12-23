// moe_front, Qwen4-35B-A3B's way from the MoE's input to its experts in one kernel, against the calls it stands for:
// projection_fp32, moe_route_dispatch and moe_experts with its own encoding. Those have their own oracles; here everything the one
// kernel leaves must have their bits: ids, weights and gates, the dispatch tables (one expert's entries in column order, where
// moe_route_dispatch leaves the order open), the route log, the experts' encoded input and exponents, and the experts' outputs, whose
// passes read the one kernel's job lines, after the separate calls the dispatch tables.
//
// One to eight columns (the row pairs' passes to three, the tensor-core passes above), over a bank read in place and over one in frames in
// another order. Router rows repeat, so experts tie at the cut; a wide call's column holds an Inf, another column repeats its neighbour, so
// that jobs of several columns occur. Each call runs eagerly and from a captured graph, several times over one exchange, which every
// call must leave as it found it. The bank read in place also runs in front of the BF16 passes (NarrowA16::kBf16), which read the input as
// it is given: then there is no encoded input to compare.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "infernix/ops/projection_fp32.h"
#include "ops/common/canonical_math.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace moe      = infernix::ops::offloaded_moe;
namespace canon    = infernix::ops::canon;
namespace ops      = infernix::ops;
namespace fixtures = infernix::test::offloaded_moe;
using infernix::DeviceBuffer;
using infernix::DType;
using infernix::Tensor;
using infernix::test::cuda_check;

namespace {

constexpr moe::ExpertShape kShape = moe::kQwen4_35BShape;
constexpr int kHidden = kShape.hidden, kExperts = 256, kTop = 8, kRecords = 24;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

template <class T>
DeviceBuffer to_device(const std::vector<T>& v) {
    DeviceBuffer b(v.size() * sizeof(T));
    cuda_check(cudaMemcpy(b.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return b;
}

template <class T>
std::vector<T> from_device(const void* p, std::size_t n) {
    std::vector<T> v(n);
    cuda_check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

// What one way leaves behind for one call.
struct Buffers {
    DeviceBuffer logits, ids, weights, gate, tables, log, workspace, out;
    ops::MoeRouting routing;
    ops::MoeDispatch dispatch;
    Tensor y;

    Buffers(int columns, int jobs)
        : logits(sizeof(float) * (kExperts + 1) * columns), ids(sizeof(int) * kTop * columns), weights(sizeof(float) * kTop * columns),
          gate(sizeof(float) * columns), tables(ops::moe_dispatch_bytes(kExperts, kTop * columns)), log(sizeof(int) * kTop * columns),
          workspace(ops::moe_experts_workspace_bytes(kShape, jobs, kTop * columns, columns, moe::ExpertActivation::kA16, moe::WideA16::kExact)),
          out(2ULL * kHidden * kTop * columns) {
        routing  = {Tensor(ids.p, DType::I32, {kTop, columns}), Tensor(weights.p, DType::FP32, {kTop, columns}),
                    Tensor(gate.p, DType::FP32, {columns}), {}};
        dispatch = ops::carve_moe_dispatch(tables.p, kExperts, kTop * columns);
        y        = Tensor(out.p, DType::BF16, {kHidden, kTop * columns});
    }

    void clear() {
        for (const auto* b : {&logits, &ids, &weights, &gate, &tables, &log, &workspace, &out}) {
            cuda_check(cudaMemset(b->p, 0xA5, b->bytes), "clear");
        }
        cuda_check(cudaDeviceSynchronize(), "clear"); // the default stream's memsets, before the calls on a stream of its own
    }
};

struct Tables {
    std::vector<int> counts, offsets, jobs, entries, log, ids, exponents;
    std::vector<std::uint8_t> encoded;
    std::vector<std::uint32_t> weights, gate;
    std::vector<std::uint16_t> out;
};

Tables read(const Buffers& b, int columns, int max_jobs) {
    const auto entries = static_cast<std::size_t>(kTop) * columns;
    Tables t;
    t.counts  = from_device<int>(b.dispatch.counts, kExperts);
    t.offsets = from_device<int>(b.dispatch.offsets, kExperts + 1);
    const int jobs = from_device<int>(b.dispatch.job_count, 1).front();
    check(jobs > 0 && jobs <= static_cast<int>(entries), "job count " + std::to_string(jobs));
    t.jobs    = from_device<int>(b.dispatch.jobs, static_cast<std::size_t>(std::clamp(jobs, 0, static_cast<int>(entries))));
    t.entries = from_device<int>(b.dispatch.entries, entries);
    t.log     = from_device<int>(b.log.p, entries);
    t.ids     = from_device<int>(b.ids.p, entries);
    t.weights = from_device<std::uint32_t>(b.weights.p, entries);
    t.gate    = from_device<std::uint32_t>(b.gate.p, static_cast<std::size_t>(columns));
    t.out     = from_device<std::uint16_t>(b.out.p, entries * kHidden);
    const auto layout = moe::wide::carve_experts_workspace(b.workspace.p, kShape, max_jobs, static_cast<int>(entries), columns,
                                                           moe::ExpertActivation::kA16, moe::WideA16::kExact);
    t.encoded   = from_device<std::uint8_t>(layout.x_limbs, static_cast<std::size_t>(columns) * moe::wide::a16_x_row_bytes(kShape));
    t.exponents = from_device<int>(layout.x_emax, static_cast<std::size_t>(columns));
    return t;
}

void compare(const Tables& got, const Tables& want, const std::string& what, bool encoded) {
    check(got.ids == want.ids, what + ": ids");
    check(got.weights == want.weights, what + ": weights");
    check(got.gate == want.gate, what + ": gates");
    check(got.counts == want.counts && got.offsets == want.offsets, what + ": counts and offsets");
    check(got.jobs == want.jobs, what + ": jobs");
    check(got.entries == want.entries, what + ": entries");
    check(got.log == want.log && got.log == got.ids, what + ": route log");
    check(!encoded || got.encoded == want.encoded, what + ": the experts' encoded input");
    check(!encoded || got.exponents == want.exponents, what + ": its exponents");
    if (got.out != want.out) {
        std::string entries;
        for (std::size_t e = 0; e < got.ids.size(); ++e) {
            const auto from = static_cast<std::ptrdiff_t>(e) * kHidden;
            if (!std::equal(got.out.begin() + from, got.out.begin() + from + kHidden, want.out.begin() + from)) {
                entries += " " + std::to_string(e) + " (expert " + std::to_string(got.ids[e]) + ")";
            }
        }
        check(false, what + ": the experts' outputs of entries" + entries);
    }
}

std::vector<std::uint16_t> normal_bf16(std::size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> d(0.0F, scale);
    std::vector<std::uint16_t> v(n);
    for (auto& x : v) { x = canon::f32_to_bf16_rn(d(rng)); }
    return v;
}

void run(std::mt19937& rng) {
    const std::uint64_t stride = (kShape.record_bytes() + 4095) / 4096 * 4096;
    // kRecords different records serve the experts in turn, each expert with scales of its own.
    std::vector<fixtures::Expert> records;
    for (int r = 0; r < kRecords; ++r) { records.push_back(fixtures::random_a16_expert(rng, kShape)); }
    std::vector<moe::ExpertScales> scales(kExperts);
    std::vector<int> frames(kExperts);
    DeviceBuffer bank(stride * kExperts), pool(stride * kExperts);
    for (int e = 0; e < kExperts; ++e) {
        const auto& r  = records[static_cast<std::size_t>(e % kRecords)];
        const float up = 1.0F + static_cast<float>(e) / kExperts;
        scales[static_cast<std::size_t>(e)] = {0.0F, 0.0F, 0.0F, r.scales.alpha_gate * up, r.scales.alpha_up / up, r.scales.alpha_down * up};
        frames[static_cast<std::size_t>(e)] = (e * 37 + 11) % kExperts; // 37 has no factor in common with 256
        cuda_check(cudaMemcpy(static_cast<std::uint8_t*>(bank.p) + stride * e, r.record.data(), r.record.size(), cudaMemcpyHostToDevice), "record");
        cuda_check(cudaMemcpy(static_cast<std::uint8_t*>(pool.p) + stride * frames[static_cast<std::size_t>(e)], r.record.data(), r.record.size(),
                              cudaMemcpyHostToDevice), "frame");
    }
    const auto d_scales = to_device(scales), d_frames = to_device(frames), d_none = to_device(std::vector<int>(kExperts, -1));

    auto router = normal_bf16(static_cast<std::size_t>(kExperts) * kHidden, 0.03F, rng);
    // Equal rows: ties between ids of one lane, of two lanes and of two warps' worth of experts.
    constexpr std::pair<int, int> kTwins[] = {{40, 41}, {40, 72}, {40, 200}, {100, 101}, {100, 132}, {7, 255}};
    for (const auto& [from, to] : kTwins) {
        std::copy_n(router.begin() + static_cast<std::ptrdiff_t>(from) * kHidden, kHidden, router.begin() + static_cast<std::ptrdiff_t>(to) * kHidden);
    }
    const auto d_router = to_device(router), d_score = to_device(normal_bf16(kHidden, 0.03F, rng));
    const Tensor router_rows(d_router.p, DType::BF16, {kHidden, kExperts}), score_row(d_score.p, DType::BF16, {kHidden, 1});

    DeviceBuffer exchange(ops::moe_front_exchange_bytes());
    cuda_check(cudaMemset(exchange.p, 0xFF, exchange.bytes), "exchange");
    // The logits' words come back as they were; the lines behind them are every call's own.
    const std::vector<std::uint8_t> untouched(sizeof(std::uint32_t) * ops::kMoeFrontColumns * (kExperts + 1), 0xFF);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");

    for (const auto [framed, narrow] : {std::pair{false, moe::NarrowA16::kExact}, std::pair{true, moe::NarrowA16::kExact}, std::pair{false, moe::NarrowA16::kBf16}}) {
        const bool exact = narrow == moe::NarrowA16::kExact;
        ops::MoeExpertSource source{.frame_base    = framed ? static_cast<const std::uint8_t*>(pool.p) : nullptr,
                                    .frames        = static_cast<const std::int32_t*>(framed ? d_frames.p : d_none.p),
                                    .host_records  = static_cast<const std::uint8_t*>(bank.p),
                                    .record_stride = stride,
                                    .scales        = static_cast<const moe::ExpertScales*>(d_scales.p)};
        source.activation = moe::ExpertActivation::kA16;
        source.shape      = kShape;
        source.wide_a16   = moe::WideA16::kExact;
        source.narrow_a16 = narrow;
        for (int columns = 1; columns <= ops::kMoeFrontColumns; ++columns) {
            const std::string what = std::to_string(columns) + " columns" + (framed ? ", in frames" : ", in place") + (exact ? "" : ", BF16 passes");
            auto x = fixtures::wide_range_activations(rng, columns, kHidden);
            // The same experts twice, and past eight columns, whose larger experts take two jobs, nine times.
            const int alike = columns > moe::kMaxColumns ? moe::kMaxColumns + 1 : std::min(columns, 2);
            for (int c = 1; c < alike; ++c) { std::copy_n(x.begin(), kHidden, x.begin() + static_cast<std::ptrdiff_t>(c) * kHidden); }
            const int odd = columns > moe::kMaxColumns + 1 ? columns - 1 : 4; // the column of an Inf, none of those
            if (columns >= 6 && columns != moe::kMaxColumns + 1) { x[static_cast<std::size_t>(kHidden) * odd + 1234] = 0x7F80U; }
            const auto d_x = to_device(x);
            const Tensor input(d_x.p, DType::BF16, {kHidden, columns});
            const int jobs = std::min(kExperts, kTop * columns);
            Buffers a(columns, jobs), b(columns, jobs);
            a.dispatch.split_columns = b.dispatch.split_columns = ops::moe_split_columns(source, columns, kTop * columns);
            check((columns > moe::kMaxColumns) == (a.dispatch.split_columns == moe::kMaxColumns), what + ": the split of the larger experts");
            a.clear();
            Tensor logits(a.logits.p, DType::FP32, {kExperts + 1, columns});
            const Tensor* rows[] = {&router_rows, &score_row};
            ops::projection_fp32(input, rows, logits, stream);
            ops::moe_route_dispatch(logits, kTop, a.routing, a.dispatch, static_cast<int*>(a.log.p), stream, ops::RouterLogits::kFp32);
            ops::moe_experts(input, a.dispatch, source, kTop, jobs, a.workspace.p, a.y, stream);
            cuda_check(cudaStreamSynchronize(stream), "separate calls");
            auto want = read(a, columns, jobs);
            for (int e = 0; e < kExperts; ++e) { std::sort(want.entries.begin() + want.offsets[e], want.entries.begin() + want.offsets[e + 1]); }
            check(*std::max_element(want.counts.begin(), want.counts.end()) >= alike, what + ": no expert of as many columns");

            if (!ops::moe_front_admits(input, router_rows, score_row, source, kTop, jobs, b.workspace.p, b.y)) {
                check(false, what + ": not admitted");
                continue;
            }
            const auto front = [&] {
                ops::moe_front(input, router_rows, score_row, kTop, exchange.p, b.routing, b.dispatch, static_cast<int*>(b.log.p), source, jobs,
                               b.workspace.p, b.y, stream);
                ops::moe_experts(input, b.dispatch, source, kTop, jobs, b.workspace.p, b.y, stream, true, false, true);
            };
            infernix::DecodeGraphDefinition definition;
            infernix::DecodeGraphExecutable graph;
            definition.capture(stream, front);
            graph.instantiate(definition);
            for (int round = 0; round < 6; ++round) { // eager and captured in turn, over one exchange
                b.clear();
                if (round % 2 == 0) { front(); }
                else { graph.launch(stream); }
                cuda_check(cudaStreamSynchronize(stream), "one kernel");
                const auto way = what + (round % 2 == 0 ? ", eager" : ", captured") + ", round " + std::to_string(round);
                compare(read(b, columns, jobs), want, way, exact);
                check(from_device<std::uint8_t>(exchange.p, untouched.size()) == untouched, way + ": the exchange keeps a value");
            }
        }
        // What it does not take: more columns, another route, a bank that is not all in VRAM.
        const auto admits = [&](const ops::MoeExpertSource& s, int columns) {
            const int jobs = std::min(kExperts, kTop * columns);
            const Buffers b(columns, jobs);
            return ops::moe_front_admits(Tensor(b.logits.p, DType::BF16, {kHidden, columns}), router_rows, score_row, s, kTop, jobs, b.workspace.p, b.y);
        };
        auto lossless = source, staged = source, tabled = source;
        lossless.wide_a16    = moe::WideA16::kLossless;
        staged.staging_slots = 4;
        const std::uint8_t* const table[1] = {};
        tabled.host_table    = table;
        check(!admits(source, ops::kMoeFrontColumns + 1), "seventeen columns admitted");
        check(!admits(lossless, 2), "the lossless route admitted");
        check(!admits(staged, 2), "a staged bank admitted");
        check(!admits(tabled, 2), "a tiered bank admitted");
    }
    cudaStreamDestroy(stream);
}

} // namespace

INFERNIX_OP_TEST(moe_front) {
    (void)argc, (void)argv;
    try {
        std::mt19937 rng(20261222);
        run(rng);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("moe_front: %s\n", g_failures == 0 ? "all checks passed" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
