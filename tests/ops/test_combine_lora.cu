// An adapter's down terms formed inside the combine of a mixture's outputs (CombineLora: moe_combine, moe_combine_inject), against expert_lora_down followed by the
// plain combine, bit for bit: both expert counts a token (8 and 10), one to four ranks, A per expert and common, the shared expert's own term with and without the
// routed experts', lanes left out, eager and in a CUDA Graph. The terms must change
// the result, or the comparison would prove nothing. (The prompt route's combined mix is in test_hyper_connection.cpp.)
#include "infernix/ops/expert_lora.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/common/canonical_math.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
namespace canon = infernix::ops::canon;
using Halves    = std::vector<std::uint16_t>;

void ok(cudaError_t status, const char* what) {
    if (status != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status)); }
}

template <class T>
struct Device {
    T* p = nullptr;
    std::size_t n;
    explicit Device(const std::vector<T>& v) : n(v.size()) {
        ok(cudaMalloc(reinterpret_cast<void**>(&p), std::max<std::size_t>(n * sizeof(T), 256)), "cudaMalloc");
        if (n != 0) { ok(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { (void)cudaFree(p); }
    [[nodiscard]] std::vector<T> read() const {
        std::vector<T> out(n);
        ok(cudaDeviceSynchronize(), "synchronize");
        ok(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }
};

Halves values(std::mt19937& rng, std::size_t n, float size) {
    std::normal_distribution<float> normal(0.0F, size);
    Halves out(n);
    for (auto& v : out) { v = canon::f32_to_bf16_rn(normal(rng)); }
    return out;
}

struct Case {
    int hidden, inter, top_k, columns, rank, shared_rank;
    bool common_a, masked, always = false; // always: all ranks but the last are an always-on adapter's, which a column left out keeps
    [[nodiscard]] std::string name() const {
        return "H " + std::to_string(hidden) + ", top " + std::to_string(top_k) + ", " + std::to_string(columns) + " columns, ranks " + std::to_string(rank) + " + " +
               std::to_string(shared_rank) + (common_a ? ", one A" : "") + (masked ? ", masked" : "") + (always ? ", always-on ranks" : "");
    }
};

int g_failures = 0;
void check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

void run(const Case& c, unsigned seed) {
    constexpr int kExperts = 12, kStreams = 4;
    std::mt19937 rng(seed);
    const int H = c.hidden, I = c.inter, K = c.top_k, T = c.columns, routed = K * T, entries = routed + (c.shared_rank > 0 ? T : 0);
    const Halves outputs = values(rng, static_cast<std::size_t>(H) * (K + 1) * T, 1.0F), residual = values(rng, static_cast<std::size_t>(H) * kStreams * T, 1.0F);
    std::vector<float> weights(static_cast<std::size_t>(routed)), gate(static_cast<std::size_t>(T)), inject(static_cast<std::size_t>(kStreams) * T);
    std::uniform_real_distribution<float> uniform(0.0F, 1.0F);
    for (auto* v : {&weights, &gate, &inject}) {
        for (float& x : *v) { x = uniform(rng); }
    }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(routed)), slots(static_cast<std::size_t>(T));
    for (auto& id : ids) { id = static_cast<std::int32_t>(rng() % kExperts); }
    for (int t = 0; t < T; ++t) { slots[static_cast<std::size_t>(t)] = t % 3; }
    const Device<std::uint16_t> h(values(rng, static_cast<std::size_t>(I) * entries, 1.0F)), a(values(rng, static_cast<std::size_t>(c.common_a ? 1 : kExperts) * c.rank * I, 0.05F)),
        b(values(rng, static_cast<std::size_t>(c.rank) * H, 0.5F)), sa(values(rng, static_cast<std::size_t>(c.shared_rank) * I, 0.05F)),
        sb(values(rng, static_cast<std::size_t>(c.shared_rank) * H, 0.5F));
    const Device<std::int32_t> dids(ids), dslots(slots);
    const Device<std::uint8_t> on(std::vector<std::uint8_t>{1, 0, 1});
    const Device<float> dweights(weights), dgate(gate), dinject(inject), plane(std::vector<float>(static_cast<std::size_t>(ops::kCombineLoraMaxRank) * entries, 7.0F));
    const ops::LoraLaneMask lanes = c.masked ? ops::LoraLaneMask{on.p, dslots.p, 1} : ops::LoraLaneMask{};

    ops::MoeExpertLora call;
    if (c.rank > 0) { call.factors.down_a = a.p, call.factors.down_b = b.p, call.factors.down_rank = c.rank, call.factors.down_a_shared = c.common_a, call.factors.down_b_shared = true; }
    if (c.shared_rank > 0) { call.shared.down_a = sa.p, call.shared.down_b = sb.p, call.shared.down_rank = c.shared_rank, call.shared.down_a_shared = call.shared.down_b_shared = true; }
    if (c.always) { call.factors.down_always = std::max(c.rank - 1, 0), call.shared.down_always = std::max(c.shared_rank - 1, 0); }
    call.ids = dids.p;
    check(ops::combine_lora_takes(call) && call.entries(K, T) == entries, c.name() + ": the combine takes these factors");
    const ops::ExpertLoraHook hook{.h = h.p, .entries = entries, .inter = I, .lanes = lanes};

    ops::MoeRouting routing{Tensor(dids.p, DType::I32, {K, T}), Tensor(dweights.p, DType::FP32, {K, T}), Tensor(dgate.p, DType::FP32, {T})};
    const Tensor coefficients(dinject.p, DType::FP32, {kStreams, T});
    // The value and the injected residual over `from` with `lora` (null: as they are).
    const auto combine = [&](const Device<std::uint16_t>& from, const ops::CombineLora* lora, Halves& y, Halves& stack, bool captured) {
        const Device<std::uint16_t> dy(Halves(static_cast<std::size_t>(H) * T)), dr(residual);
        const Tensor all(from.p, DType::BF16, {H, (K + 1) * T});
        Tensor out(dy.p, DType::BF16, {H, T}), streams(dr.p, DType::BF16, {kStreams * H, T});
        const Tensor parts = all.slice(1, 0, routed), shared = all.slice(1, routed, T);
        cudaStream_t stream = nullptr;
        ok(cudaStreamCreate(&stream), "stream");
        ok(cudaStreamSynchronize(nullptr), "settle the uploads");
        const auto launch = [&] {
            ops::moe_combine(parts, routing, shared, out, stream, lora);
            ops::moe_combine_inject(parts, routing, shared, coefficients, streams, stream, lora);
        };
        if (captured) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin capture");
            launch();
            ok(cudaStreamEndCapture(stream, &graph), "end capture");
            ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            ok(cudaGraphLaunch(exec, stream), "graph launch");
            ok(cudaStreamSynchronize(stream), "synchronize");
            ok(cudaGraphExecDestroy(exec), "destroy");
            ok(cudaGraphDestroy(graph), "destroy");
        } else {
            launch();
        }
        ok(cudaStreamSynchronize(stream), "synchronize");
        ok(cudaStreamDestroy(stream), "stream");
        y = dy.read(), stack = dr.read();
    };

    const Device<std::uint16_t> stock(outputs), adapted(outputs);
    {
        Tensor all(adapted.p, DType::BF16, {H, (K + 1) * T});
        ops::expert_lora_down(Tensor(h.p, DType::BF16, {I, entries}), Tensor(dids.p, DType::I32, {K, T}), call.factors, lanes, all, nullptr,
                              {.shared = c.shared_rank > 0 ? &call.shared : nullptr});
    }
    Halves want_y, want_stack, plain_y, plain_stack;
    combine(adapted, nullptr, want_y, want_stack, false);
    combine(stock, nullptr, plain_y, plain_stack, false);
    check(want_y != plain_y && want_stack != plain_stack, c.name() + ": the terms change the result");
    ops::CombineLora lora = ops::combine_lora(call, hook, K, T);
    Tensor u(plane.p, DType::FP32, {ops::kCombineLoraMaxRank, entries});
    ops::expert_lora_combine_ranks(lora, K, T, u, nullptr);
    lora.u = plane.p;
    for (const bool captured : {false, true}) {
        Halves y, stack;
        combine(stock, &lora, y, stack, captured);
        const std::string label = c.name() + (captured ? ", captured" : "");
        check(y == want_y, label + ": moe_combine has the separate Ops' bits");
        check(stack == want_stack, label + ": moe_combine_inject has the separate Ops' bits");
    }
    check(stock.read() == outputs, c.name() + ": the outputs stay as they are");
}

} // namespace

INFERNIX_OP_TEST(combine_lora) {
    (void)argc, (void)argv;
    if (infernix::test::cuda_unavailable()) { return 77; }
    unsigned seed = 1;
    int cases     = 0;
    for (const auto [hidden, inter, top_k] : {std::array{2048, 512, 8}, std::array{2560, 640, 10}, std::array{3072, 1024, 8}}) {
        for (const int columns : {1, 5, 16, 17, 90}) {
            for (const auto [rank, shared] : {std::array{1, 0}, std::array{1, 1}, std::array{2, 3}, std::array{4, 4}, std::array{0, 2}}) {
                const bool common = (seed & 1U) != 0, masked = columns > 1 && (seed & 2U) != 0;
                run({hidden, inter, top_k, columns, rank, shared, common, masked}, ++seed);
                ++cases;
            }
        }
    }
    // Every expert's own A with lanes left out, whatever the counter gave.
    run({2048, 512, 8, 16, 2, 1, false, true}, ++seed);
    for (const auto [hidden, inter, top_k] : {std::array{2048, 512, 8}, std::array{2560, 640, 10}, std::array{3072, 1024, 8}}) {
        for (const int columns : {5, 17}) {
            run({hidden, inter, top_k, columns, 3, 2, false, true, true}, ++seed);
            run({hidden, inter, top_k, columns, 4, 0, true, true, true}, ++seed);
            cases += 2;
        }
    }
    std::printf("%d cases, combine_lora: %s\n", cases + 1, g_failures == 0 ? "passed" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
