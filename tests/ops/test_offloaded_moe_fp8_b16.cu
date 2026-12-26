// The block-FP8 experts' BF16 decode passes (NarrowA16::kBf16 on a FP8_E4M3FN_B128 bank of Qwen4-35B-A3B's geometry,
// cuda/narrow_b16_fp8.cuh) through the layer route (the route, the dispatch, the CPU plan, moe_experts) at 1 to 16 columns over 32 experts,
// top 8, with an expert that every column of the wider calls routes to (a job of more than eight columns).
//
// Oracle: the expert's mathematics in FP64, the stored codes decoded independently and multiplied by their tiles' BF16 scales, against the
// BF16 x as given. Criteria, fixed before the first run (the NVFP4 passes', test_offloaded_moe_b16.cu), on every entry:
//   H  the route's BF16 h within 2^-6 of max |h| of the FP64 h = silu(bf16(g)) bf16(u);
//   Y  each output within half a BF16 ulp of the FP64 down product over the route's own h plus (K / 16 + 5) 2^-23 sum_k |w_k h_k|;
//   E  the outputs' RMS error against the FP64 chain at most 1.1 x that of the exact route on the same entries.
//   P  placement: a rerun, records read over the link in place or through the stage's pointers, staged, forked, and forked with split staging
//      give the bits of the run whose every record lies in a frame.
//   C  beside CPU-served misses, planned by the experts' call or in the route's kernel (which writes the jobs' lines), eagerly and in a
//      replayed graph: an entry whose expert has a frame keeps those bits, any other has them or the exact expert's, and the CPU served some.
//   W  moe_front's served form: the routes, weights, gates and outputs of the router's projection and the planned call, bit for bit, with the
//      CPU's jobs among them, eagerly and in a replayed graph.
//   I  a column's outputs are the same in sub-calls of 1, 2, 3, 5 and 8 columns.
//   F  a column holding an Inf gives the canonical NaN and changes no other column.
//   S  with tail skip, a miss that every column routes in its last places is zero and every other entry keeps C's rule.
// The passes' low-rank terms are test_offloaded_moe_lora.cu's.
//
// `--bench [replays]` instead times 40 layers' route, plan and experts as one graph, 256 experts in frames, at 1 to 8 columns: on the exact
// passes with the fork and split staging (a decode call's form), on the BF16 passes in that form, and in place.

#include "ops/op_family.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/miss_service_count.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/offloaded_moe_fp8_fixtures.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace moe      = infernix::ops::offloaded_moe;
namespace canon    = infernix::ops::canon;
namespace fixtures = infernix::test::offloaded_moe;
using namespace infernix::test::fp8_experts;
using infernix::DType;
using infernix::QType;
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

template <class V> V* device_copy(const std::vector<V>& v) {
    V* p = nullptr;
    cuda_check(cudaMalloc(&p, v.size() * sizeof(V)), "cudaMalloc");
    cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice), "cudaMemcpy");
    return p;
}

template <class V> std::vector<V> host_copy(const V* p, std::size_t n) {
    std::vector<V> v(n);
    cuda_check(cudaMemcpy(v.data(), p, n * sizeof(V), cudaMemcpyDeviceToHost), "cudaMemcpy");
    return v;
}

using G           = moe::Qwen4_35BExperts;
constexpr int H   = G::kHidden, I = G::kIntermediate, kTopK = 8;
const Geometry kG = geometry(moe::kQwen4_35BShape, "Qwen4-35B-A3B");

double bf16_value(std::uint16_t v) { return static_cast<double>(canon::bf16_to_f32(v)); }
double bf16_round(double v) { return bf16_value(canon::f32_to_bf16_rn(static_cast<float>(v))); }
double half_ulp(double v) {
    const double a = std::fabs(v);
    return a < 0x1p-126 ? 0x1p-134 : std::ldexp(1.0, std::ilogb(a) - 8);
}

// A code's value from its fields, not from the route's conversion.
double code_value(std::uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (c & 0x80) != 0 ? -v : v;
}

// A row's FP64 product and the sum of its terms' magnitudes.
void row_fp64(const std::uint8_t* codes, const std::uint16_t* tiles, const double* x, int k, double& sum, double& magnitude) {
    sum = magnitude = 0.0;
    for (int j = 0; j < k; ++j) {
        const double p = code_value(codes[j]) * bf16_value(tiles[j / T]) * x[j];
        sum += p;
        magnitude += std::fabs(p);
    }
}

std::vector<double> fp64_h(const std::uint8_t* record, const std::uint16_t* xv) {
    std::vector<double> x(H), h(I);
    for (int k = 0; k < H; ++k) { x[static_cast<std::size_t>(k)] = bf16_value(xv[k]); }
    const auto* s = reinterpret_cast<const std::uint16_t*>(record + 3 * kG.kGate);
    for (int i = 0; i < I; ++i) {
        const std::uint16_t* tiles = s + (i / T) * (H / T);
        double g = 0, u = 0, unused = 0;
        row_fp64(record + static_cast<std::size_t>(i) * H, tiles, x.data(), H, g, unused);
        row_fp64(record + kG.kGate + static_cast<std::size_t>(i) * H, tiles + kG.kGateTiles, x.data(), H, u, unused);
        const double gb = bf16_round(g), ub = bf16_round(u);
        h[static_cast<std::size_t>(i)] = gb / (1.0 + std::exp(-gb)) * ub;
    }
    return h;
}

void fp64_down(const std::uint8_t* record, const std::vector<double>& h, std::vector<double>& y, std::vector<double>& magnitude) {
    y.assign(H, 0.0);
    magnitude.assign(H, 0.0);
    const auto* s = reinterpret_cast<const std::uint16_t*>(record + 3 * kG.kGate);
    for (int r = 0; r < H; ++r) {
        row_fp64(record + 2 * kG.kGate + static_cast<std::size_t>(r) * I, s + 2 * kG.kGateTiles + (r / T) * (I / T), h.data(), I,
                 y[static_cast<std::size_t>(r)], magnitude[static_cast<std::size_t>(r)]);
    }
}

template <class Work>
void on_threads(int items, Work work) {
    std::atomic<int> next{0};
    std::vector<std::thread> threads;
    for (unsigned w = 0; w < std::min(16U, std::max(1U, std::thread::hardware_concurrency())); ++w) {
        threads.emplace_back([&] {
            for (int i = next++; i < items; i = next++) { work(i); }
        });
    }
    for (auto& t : threads) { t.join(); }
}

// Records in pinned host memory and in frames: `framed` names every expert's frame, `partly` every third one's alone.
struct Bank {
    int experts = 0;
    std::uint64_t stride = 0, pitch = 0;
    std::uint8_t *host = nullptr, *host_device = nullptr, *d_frames_memory = nullptr, *d_staging = nullptr;
    std::int32_t *d_framed = nullptr, *d_partly = nullptr;
    std::vector<moe::ExpertScales> scales; // unused by the bank's arithmetic; the service names a layer's
    std::unique_ptr<moe::CpuMissService> service;
    cudaStream_t fork_stream = nullptr, split_stream = nullptr;
    cudaEvent_t fork_events[2]{}, split_events[2]{};

    // `distinct` records, repeated.
    Bank(int count, int distinct, std::mt19937& rng) : experts(count) {
        stride = (kG.kRecord + 4095) / 4096 * 4096;
        pitch  = stride + 8192; // the frame pool's pitch exceeds the record stride
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
        std::memset(host, 0, stride * experts);
        for (int e = 0; e < distinct; ++e) { random_record(kG, rng, host + e * stride); }
        for (int e = distinct; e < experts; ++e) { std::memcpy(host + e * stride, host + (e % distinct) * stride, stride); }
        cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0), "cudaHostGetDevicePointer");
        cuda_check(cudaMalloc(&d_frames_memory, pitch * experts), "cudaMalloc");
        std::vector<std::int32_t> framed(static_cast<std::size_t>(experts)), partly(static_cast<std::size_t>(experts), -1);
        for (int e = 0; e < experts; ++e) {
            cuda_check(cudaMemcpy(d_frames_memory + e * pitch, host + e * stride, stride, cudaMemcpyHostToDevice), "cudaMemcpy");
            framed[static_cast<std::size_t>(e)] = e;
            if (e % 3 == 0) { partly[static_cast<std::size_t>(e)] = e; }
        }
        d_framed = device_copy(framed);
        d_partly = device_copy(partly);
        cuda_check(cudaMalloc(&d_staging, pitch * 64), "cudaMalloc");
        scales.resize(static_cast<std::size_t>(experts));
        const moe::GgmlExpertFormat format{.gate_up = QType::FP8_E4M3FN_B128, .down = QType::FP8_E4M3FN_B128,
                                           .gate_row_bytes = static_cast<std::uint32_t>(H), .down_row_bytes = static_cast<std::uint32_t>(I)};
        service = std::make_unique<moe::CpuMissService>(
            std::vector<moe::CpuMissService::Layer>{{.records = host, .record_stride = stride, .scales = scales.data(), .ggml = format}},
            moe::CpuMissService::Options{.workers = 4, .max_jobs = 16, .max_columns = 64, .pcie_divisor = 2, .cpus = {},
                                         .activation = moe::ExpertActivation::kA16, .shape = moe::kQwen4_35BShape});
        cuda_check(cudaStreamCreateWithFlags(&fork_stream, cudaStreamNonBlocking), "stream");
        cuda_check(cudaStreamCreateWithFlags(&split_stream, cudaStreamNonBlocking), "stream");
        for (auto& e : fork_events) { cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event"); }
        for (auto& e : split_events) { cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event"); }
    }
    Bank(const Bank&)            = delete;
    Bank& operator=(const Bank&) = delete;
    ~Bank() {
        service.reset();
        cudaFree(d_frames_memory), cudaFree(d_staging), cudaFree(d_framed), cudaFree(d_partly);
        cudaFreeHost(host);
        cudaStreamDestroy(fork_stream), cudaStreamDestroy(split_stream);
        for (auto e : fork_events) { cudaEventDestroy(e); }
        for (auto e : split_events) { cudaEventDestroy(e); }
    }
};

struct Place {
    const char* name;
    bool framed   = true;  // every record in a frame, else every third
    bool in_place = false; // MoeExpertSource::misses_in_place
    int slots     = 0;
    bool fork = false, split = false, cpu = false;
    bool fused    = false; // the route's kernel plans the call
    bool captured = false; // in a graph, replayed three times
    bool exact    = false; // the exact passes (the bench's)
    int tail      = 0;     // MoeExpertSource::tail_skip_rank
};

infernix::ops::MoeExpertSource source_of(const Bank& bank, const Place& place) {
    infernix::ops::MoeExpertSource source{.frame_base    = bank.d_frames_memory,
                                          .frames        = place.framed ? bank.d_framed : bank.d_partly,
                                          .host_records  = bank.host_device,
                                          .record_stride = bank.stride,
                                          .staging_base  = place.slots > 0 ? bank.d_staging : nullptr,
                                          .staging_slots = place.slots};
    source.activation      = moe::ExpertActivation::kA16;
    source.narrow_a16      = place.exact ? moe::NarrowA16::kExact : moe::NarrowA16::kBf16;
    source.misses_in_place = place.in_place;
    source.tail_skip_rank  = place.tail;
    source.shape           = moe::kQwen4_35BShape;
    source.frame_stride    = bank.pitch;
    source.ggml            = {.gate_up_format = QType::FP8_E4M3FN_B128, .down_format = QType::FP8_E4M3FN_B128,
                              .gate_row_bytes = static_cast<std::uint32_t>(H), .down_row_bytes = static_cast<std::uint32_t>(I),
                              .record_bytes = (kG.kRecord + 15) / 16 * 16};
    if (place.fork) {
        source.fork_stream    = bank.fork_stream;
        source.fork_events[0] = bank.fork_events[0], source.fork_events[1] = bank.fork_events[1];
    }
    if (place.split) {
        source.split_stream    = bank.split_stream;
        source.split_events[0] = bank.split_events[0], source.split_events[1] = bank.split_events[1];
    }
    if (place.cpu) { source.cpu = bank.service->channel(0); }
    return source;
}

// One call's operands on the device, and its launches.
struct Call {
    int columns, entries, max_jobs;
    float *d_logits = nullptr, *d_weights = nullptr, *d_gate = nullptr;
    std::uint16_t *d_x = nullptr, *d_out = nullptr;
    std::int32_t* d_ids = nullptr;
    void *d_dispatch = nullptr, *d_workspace = nullptr;
    infernix::ops::MoeRouting routing;
    infernix::ops::MoeDispatch dispatch;
    int experts;

    Call(const Bank& bank, const std::vector<std::uint16_t>& x, const std::vector<float>& logits, int t) : columns(t), experts(bank.experts) {
        entries  = kTopK * columns;
        max_jobs = std::min(experts, entries);
        d_logits = device_copy(logits);
        d_x      = device_copy(x);
        cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * entries), "cudaMalloc");
        cuda_check(cudaMalloc(&d_weights, sizeof(float) * entries), "cudaMalloc");
        cuda_check(cudaMalloc(&d_gate, sizeof(float) * columns), "cudaMalloc");
        cuda_check(cudaMalloc(&d_out, sizeof(std::uint16_t) * H * entries), "cudaMalloc");
        cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, entries)), "cudaMalloc");
        cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(moe::kQwen4_35BShape, max_jobs, entries, columns,
                                                                                      moe::ExpertActivation::kA16, moe::WideA16::kExact)),
                   "cudaMalloc");
        routing  = {Tensor(d_ids, DType::I32, {kTopK, columns}), Tensor(d_weights, DType::FP32, {kTopK, columns}), Tensor(d_gate, DType::FP32, {columns})};
        dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, entries);
    }
    Call(const Call&)            = delete;
    Call& operator=(const Call&) = delete;
    ~Call() {
        for (void* p : {static_cast<void*>(d_logits), static_cast<void*>(d_weights), static_cast<void*>(d_gate), static_cast<void*>(d_x), static_cast<void*>(d_out),
                        static_cast<void*>(d_ids), d_dispatch, d_workspace}) {
            cudaFree(p);
        }
    }

    void launch(const infernix::ops::MoeExpertSource& source, bool fused, cudaStream_t stream) {
        const Tensor logits(d_logits, DType::FP32, {experts + 1, columns}), x(d_x, DType::BF16, {H, columns});
        Tensor out(d_out, DType::BF16, {H, entries});
        bool planned = false;
        if (fused) {
            planned = infernix::ops::moe_route_dispatch_plan(logits, kTopK, routing, dispatch, nullptr, x, source, max_jobs, d_workspace, out, stream);
            check(planned, "the route's kernel plans the call");
        } else {
            infernix::ops::moe_route_dispatch(logits, kTopK, routing, dispatch, nullptr, stream);
        }
        infernix::ops::moe_experts(x, dispatch, source, kTopK, max_jobs, d_workspace, out, stream, /*wait_for_cpu=*/true, planned);
    }
};

struct Result {
    std::vector<std::uint16_t> out, h; // [entries][H] by entry, [entries][I] by dispatch position
    std::vector<std::int32_t> expert, position;
};

Result run_call(const Bank& bank, const std::vector<std::uint16_t>& x, const std::vector<float>& logits, int columns, const Place& place) {
    Call call(bank, x, logits, columns);
    const auto source = source_of(bank, place);
    cuda_check(cudaMemset(call.d_out, 0xFF, sizeof(std::uint16_t) * H * call.entries), "cudaMemset");
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    if (place.cpu) { bank.service->wake(); }
    if (place.captured) {
        cudaGraph_t graph         = nullptr;
        cudaGraphExec_t replayed  = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        call.launch(source, place.fused, stream);
        cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda_check(cudaGraphInstantiateWithFlags(&replayed, graph, 0), "instantiate");
        for (int i = 0; i < 3; ++i) {
            if (place.cpu) { bank.service->wake(); }
            cuda_check(cudaMemsetAsync(call.d_out, 0xFF, sizeof(std::uint16_t) * H * call.entries, stream), "cudaMemset");
            cuda_check(cudaGraphLaunch(replayed, stream), "launch");
            cuda_check(cudaStreamSynchronize(stream), "replay");
        }
        cudaGraphExecDestroy(replayed);
        cudaGraphDestroy(graph);
    } else {
        call.launch(source, place.fused, stream);
        cuda_check(cudaStreamSynchronize(stream), "moe_experts");
    }
    Result r;
    r.out                = host_copy(call.d_out, static_cast<std::size_t>(H) * call.entries);
    r.expert             = host_copy(call.d_ids, static_cast<std::size_t>(call.entries));
    const auto positions = host_copy(call.dispatch.entries, static_cast<std::size_t>(call.entries));
    r.position.resize(positions.size());
    for (std::size_t p = 0; p < positions.size(); ++p) { r.position[static_cast<std::size_t>(positions[p])] = static_cast<std::int32_t>(p); }
    const auto layout = moe::wide::carve_experts_workspace(call.d_workspace, moe::kQwen4_35BShape, call.max_jobs, call.entries, columns,
                                                           moe::ExpertActivation::kA16, moe::WideA16::kExact);
    constexpr std::size_t kPitch = moe::wide::A16Planes<G>::kHRowElements;
    const auto rows              = host_copy(reinterpret_cast<const std::uint16_t*>(layout.h_rows), kPitch * call.entries);
    for (int p = 0; p < call.entries; ++p) {
        r.h.insert(r.h.end(), rows.begin() + static_cast<std::ptrdiff_t>(kPitch * p), rows.begin() + static_cast<std::ptrdiff_t>(kPitch * p + I));
    }
    cudaStreamDestroy(stream);
    return r;
}

// W: moe_front against projection_fp32 and moe_route_dispatch_plan, over a bank of 256 experts (the front's own count).
void front(const Bank& bank, int columns, std::mt19937& rng) {
    const auto x = fixtures::random_activations(rng, columns, H);
    std::normal_distribution<float> n(0.0F, 0.02F);
    std::vector<std::uint16_t> router(static_cast<std::size_t>(bank.experts) * H), score(H);
    for (auto& v : router) { v = canon::f32_to_bf16_rn(n(rng)); }
    for (auto& v : score) { v = canon::f32_to_bf16_rn(n(rng)); }
    auto *d_router = device_copy(router), *d_score = device_copy(score);
    void* exchange = nullptr;
    cuda_check(cudaMalloc(&exchange, infernix::ops::moe_front_exchange_bytes()), "cudaMalloc");
    cuda_check(cudaMemset(exchange, 0xFF, infernix::ops::moe_front_exchange_bytes()), "cudaMemset");
    const Tensor router_rows(d_router, DType::BF16, {H, bank.experts}), score_row(d_score, DType::BF16, {H, 1});
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    for (const bool framed : {true, false}) {
        const Place place{.name = "front", .framed = framed, .in_place = true, .slots = 64, .cpu = true, .fused = true};
        const auto source = source_of(bank, place);
        struct Seen {
            std::vector<std::uint16_t> out;
            std::vector<std::int32_t> ids;
            std::vector<float> weights, gate;
        };
        const auto read = [&](const Call& call) {
            return Seen{host_copy(call.d_out, static_cast<std::size_t>(H) * call.entries), host_copy(call.d_ids, static_cast<std::size_t>(call.entries)),
                        host_copy(call.d_weights, static_cast<std::size_t>(call.entries)), host_copy(call.d_gate, static_cast<std::size_t>(columns))};
        };
        const std::vector<float> none(static_cast<std::size_t>(bank.experts + 1) * columns, 0.0F);
        Call apart(bank, x, none, columns), joined(bank, x, none, columns);
        const Tensor tx(joined.d_x, DType::BF16, {H, columns});
        Tensor logits(apart.d_logits, DType::FP32, {bank.experts + 1, columns}), out(joined.d_out, DType::BF16, {H, joined.entries});
        const Tensor* rows[] = {&router_rows, &score_row};
        bank.service->wake();
        infernix::ops::projection_fp32(tx, rows, logits, stream);
        apart.launch(source, true, stream);
        cuda_check(cudaStreamSynchronize(stream), "apart");
        const Seen want     = read(apart);
        const auto together = [&] {
            const bool planned = infernix::ops::moe_front(tx, router_rows, score_row, kTopK, exchange, joined.routing, joined.dispatch, nullptr, source,
                                                          joined.max_jobs, joined.d_workspace, out, stream);
            check(planned, "the front plans the served call");
            infernix::ops::moe_experts(tx, joined.dispatch, source, kTopK, joined.max_jobs, joined.d_workspace, out, stream, true, planned, true);
        };
        const std::string where = "moe_front, served, " + std::to_string(columns) + " columns" + (framed ? ", every record in a frame" : "");
        check(infernix::ops::moe_front_admits(tx, router_rows, score_row, source, kTopK, joined.max_jobs, joined.d_workspace, out), where + ": admitted");
        const auto compare = [&](const char* how) {
            const Seen got = read(joined);
            check(got.ids == want.ids && got.weights == want.weights && got.gate == want.gate, where + ", " + how + ": the route");
            check(got.out == want.out, where + ", " + how + ": the outputs");
        };
        const std::uint64_t before = bank.service->served_experts();
        bank.service->wake();
        together();
        cuda_check(cudaStreamSynchronize(stream), "together");
        compare("eager");
        if (!framed) { check(infernix::test::served_experts_past(*bank.service, before) > before, where + ": the CPU served no expert"); }
        cudaGraph_t graph        = nullptr;
        cudaGraphExec_t replayed = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        together();
        cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda_check(cudaGraphInstantiateWithFlags(&replayed, graph, 0), "instantiate");
        for (int i = 0; i < 3; ++i) {
            bank.service->wake();
            cuda_check(cudaMemsetAsync(joined.d_out, 0xFF, sizeof(std::uint16_t) * H * joined.entries, stream), "cudaMemset");
            cuda_check(cudaGraphLaunch(replayed, stream), "launch");
            cuda_check(cudaStreamSynchronize(stream), "replay");
            compare("replayed");
        }
        cudaGraphExecDestroy(replayed);
        cudaGraphDestroy(graph);
    }
    cudaStreamDestroy(stream);
    cudaFree(exchange), cudaFree(d_router), cudaFree(d_score);
}

// Random routes; calls past eight columns send every column to expert 1.
std::vector<float> routing_logits(std::mt19937& rng, int experts, int columns) {
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(experts + 1) * columns);
    for (auto& v : logits) { v = n(rng); }
    if (columns > moe::kMaxColumns) {
        for (int t = 0; t < columns; ++t) { logits[static_cast<std::size_t>(t) * (experts + 1) + 1] += 8.0F; }
    }
    return logits;
}

bool same_entry(const Result& a, const std::vector<std::uint16_t>& b, int entry, int other) {
    return std::memcmp(&a.out[static_cast<std::size_t>(entry) * H], &b[static_cast<std::size_t>(other) * H], sizeof(std::uint16_t) * H) == 0;
}

void run(const Bank& bank, int columns, std::mt19937& rng) {
    const std::string where = "block-FP8 BF16 passes, " + std::to_string(columns) + " columns";
    const auto logits       = routing_logits(rng, bank.experts, columns);
    const auto x            = fixtures::wide_range_activations(rng, columns, H);
    const int entries       = kTopK * columns;
    const Result first      = run_call(bank, x, logits, columns, {.name = "frames, in place", .in_place = true});
    const auto record       = [&](int entry) { return bank.host + static_cast<std::uint64_t>(first.expert[static_cast<std::size_t>(entry)]) * bank.stride; };
    const auto x_of         = [&](int entry) { return &x[static_cast<std::size_t>(entry / kTopK) * H]; };

    // H, Y, E on every entry, and the exact expert's outputs for C.
    std::vector<std::uint16_t> exact(first.out.size());
    std::vector<double> h_ratio(static_cast<std::size_t>(entries)), y_ratio(h_ratio), route_sq(h_ratio), exact_sq(h_ratio);
    on_threads(entries, [&](int i) {
        const auto at         = static_cast<std::size_t>(i);
        const auto y_exact    = expert(kG, record(i), x_of(i));
        std::copy(y_exact.begin(), y_exact.end(), exact.begin() + static_cast<std::ptrdiff_t>(at * H));
        const std::uint16_t* h_route = &first.h[static_cast<std::size_t>(first.position[at]) * I];
        const std::uint16_t* y       = &first.out[at * H];
        const std::vector<double> h  = fp64_h(record(i), x_of(i));
        double largest = 0.0, error = 0.0;
        std::vector<double> own(I), rounded(I), want, magnitude, chain, unused;
        for (int k = 0; k < I; ++k) {
            const auto j = static_cast<std::size_t>(k);
            own[j]       = bf16_value(h_route[k]);
            rounded[j]   = bf16_round(h[j]);
            largest      = std::max(largest, std::fabs(h[j]));
            error        = std::max(error, std::fabs(own[j] - h[j]));
        }
        h_ratio[at] = error / (std::ldexp(1.0, -6) * std::max(largest, 1e-300));
        fp64_down(record(i), own, want, magnitude);
        fp64_down(record(i), rounded, chain, unused);
        for (int r = 0; r < H; ++r) {
            const auto j       = static_cast<std::size_t>(r);
            const double bound = half_ulp(want[j]) + (I / 16.0 + 5.0) * 0x1p-23 * magnitude[j];
            y_ratio[at]        = std::max(y_ratio[at], std::fabs(bf16_value(y[r]) - want[j]) / bound);
            route_sq[at] += (bf16_value(y[r]) - chain[j]) * (bf16_value(y[r]) - chain[j]);
            exact_sq[at] += (bf16_value(y_exact[j]) - chain[j]) * (bf16_value(y_exact[j]) - chain[j]);
        }
    });
    double sum_route = 0.0, sum_exact = 0.0;
    for (int i = 0; i < entries; ++i) { sum_route += route_sq[static_cast<std::size_t>(i)], sum_exact += exact_sq[static_cast<std::size_t>(i)]; }
    const double h_worst = *std::max_element(h_ratio.begin(), h_ratio.end()), y_worst = *std::max_element(y_ratio.begin(), y_ratio.end());
    const double rms = std::sqrt(sum_route / std::max(sum_exact, 1e-300));
    std::printf("%s: H worst %.3f of its bound, Y worst %.3f, E %.4f x the exact route's RMS error\n", where.c_str(), h_worst, y_worst, rms);
    check(h_worst <= 1.0, where + ": h within 2^-6 of max |h| of the FP64 h");
    check(y_worst <= 1.0, where + ": each output within its bound of the FP64 down product over the route's h");
    check(rms <= 1.1, where + ": the outputs' RMS error at most 1.1 x the exact route's");
    int moved = 0;
    for (int i = 0; i < entries; ++i) { moved += same_entry(first, exact, i, i) ? 0 : 1; }
    check(moved > 0, where + ": the route is not the exact one (else C below tells nothing)");

    const Place places[] = {
        {.name = "frames, in place, again", .in_place = true},
        {.name = "every record resolved by the stage kernel"},
        {.name = "misses read through the stage's pointers", .framed = false},
        {.name = "misses in place", .framed = false, .in_place = true},
        {.name = "64 staging slots", .framed = false, .slots = 64},
        {.name = "forked", .framed = false, .slots = 64, .fork = true},
        {.name = "forked, split staging", .framed = false, .slots = 64, .fork = true, .split = true},
    };
    for (const Place& place : places) {
        const Result again = run_call(bank, x, logits, columns, place);
        int differing      = 0;
        for (int i = 0; i < entries; ++i) { differing += same_entry(again, first.out, i, i) ? 0 : 1; }
        check(differing == 0, where + ", " + place.name + ": " + std::to_string(differing) + " entries differ from the first run's");
    }

    const Place served[] = {
        {.name = "CPU-served misses, forked", .framed = false, .slots = 64, .fork = true, .split = true, .cpu = true},
        {.name = "CPU-served misses, the rest in place", .framed = false, .in_place = true, .slots = 64, .fork = true, .split = true, .cpu = true},
        {.name = "the same, planned by the route's kernel", .framed = false, .in_place = true, .slots = 64, .fork = true, .split = true, .cpu = true, .fused = true},
        {.name = "the same in a graph", .framed = false, .in_place = true, .slots = 64, .fork = true, .split = true, .cpu = true, .fused = true, .captured = true},
        {.name = "every record in a frame, in a graph", .in_place = true, .slots = 64, .cpu = true, .fused = true, .captured = true},
        {.name = "forked in a graph", .framed = false, .slots = 64, .fork = true, .split = true, .cpu = true, .fused = true, .captured = true},
        {.name = "misses in place, tail skip", .framed = false, .in_place = true, .slots = 64, .cpu = true, .fused = true, .tail = kTopK / 2},
        {.name = "the same in a graph, tail skip", .framed = false, .in_place = true, .slots = 64, .cpu = true, .fused = true, .captured = true, .tail = kTopK / 2},
    };
    // An expert's columns, and whether every one of them routes it at place `rank` or later.
    const auto tail_only = [&](int expert, int rank) {
        int uses = 0;
        bool late = true;
        for (int i = 0; i < entries; ++i) {
            if (first.expert[static_cast<std::size_t>(i)] != expert) { continue; }
            ++uses;
            late = late && i % kTopK >= rank;
        }
        return late && uses <= moe::kMaxColumns;
    };
    const std::vector<std::uint16_t> zeros(static_cast<std::size_t>(H), 0);
    for (const Place& place : served) {
        const std::uint64_t before = bank.service->served_experts();
        const Result again         = run_call(bank, x, logits, columns, place);
        int wrong = 0, by_cpu = 0, skipped = 0;
        for (int i = 0; i < entries; ++i) {
            const bool framed = place.framed || first.expert[static_cast<std::size_t>(i)] % 3 == 0;
            if (place.tail > 0 && !framed && tail_only(first.expert[static_cast<std::size_t>(i)], place.tail)) {
                wrong += same_entry(again, zeros, i, 0) ? 0 : 1;
                ++skipped;
                continue;
            }
            const bool gpu = same_entry(again, first.out, i, i), cpu = same_entry(again, exact, i, i);
            wrong += gpu || (cpu && !framed) ? 0 : 1;
            by_cpu += cpu && !gpu ? 1 : 0;
        }
        const std::string what = where + ", " + place.name;
        check(wrong == 0, what + ": " + std::to_string(wrong) + " entries have neither the route's bits nor, for a miss, the exact expert's");
        check(place.tail == 0 || skipped > 0, what + ": no expert was skipped");
        if (!place.framed) {
            check(infernix::test::served_experts_past(*bank.service, before) > before, what + ": the CPU served no expert");
            check(by_cpu > 0, what + ": no output is the CPU's");
        } else {
            check(by_cpu == 0, what + ": a resident expert's outputs are the CPU's");
        }
    }

    // I: sub-calls.
    if (columns == 8 || columns == 16) {
        for (const int n : {1, 2, 3, 5, 8}) {
            std::vector<std::uint16_t> sub_x;
            std::vector<float> sub_logits;
            std::vector<int> picked;
            for (int j = 0; j < n; ++j) {
                const int t = (j * 5 + 3) % columns;
                picked.push_back(t);
                sub_x.insert(sub_x.end(), x.begin() + static_cast<std::ptrdiff_t>(t) * H, x.begin() + static_cast<std::ptrdiff_t>(t + 1) * H);
                sub_logits.insert(sub_logits.end(), logits.begin() + static_cast<std::ptrdiff_t>(t) * (bank.experts + 1),
                                  logits.begin() + static_cast<std::ptrdiff_t>(t + 1) * (bank.experts + 1));
            }
            const Result sub = run_call(bank, sub_x, sub_logits, n, {.name = "sub-call", .in_place = true});
            int differing    = 0;
            for (int i = 0; i < kTopK * n; ++i) {
                differing += same_entry(sub, first.out, i, picked[static_cast<std::size_t>(i / kTopK)] * kTopK + i % kTopK) ? 0 : 1;
            }
            check(differing == 0, where + ": " + std::to_string(differing) + " entries differ in a sub-call of " + std::to_string(n) + " columns");
        }
    }

    // F: an Inf in column 0.
    if (columns == 3 || columns == 16) {
        auto bad = x;
        bad[5]   = 0x7F80U;
        const Result with = run_call(bank, bad, logits, columns, {.name = "an Inf", .in_place = true});
        int not_nan = 0, changed = 0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(kTopK) * H; ++i) { not_nan += with.out[i] != 0x7FC0U; }
        for (int i = kTopK; i < entries; ++i) { changed += same_entry(with, first.out, i, i) ? 0 : 1; }
        check(not_nan == 0, where + ": a column with an Inf gives the canonical NaN");
        check(changed == 0, where + ": a column with an Inf changes no other column");
    }
}

// 40 layers a graph, each with routes of its own among 256 framed experts, so a replay reads more than L2 holds.
void bench(int replays) {
    std::mt19937 rng(20261225);
    constexpr int kLayers = 40, kExperts = 256;
    Bank bank(kExperts, 16, rng);
    const Place forms[] = {{.name = "exact, fork", .slots = 64, .fork = true, .split = true, .cpu = true, .fused = true, .exact = true},
                           {.name = "BF16, fork", .slots = 64, .fork = true, .split = true, .cpu = true, .fused = true},
                           {.name = "BF16, in place", .in_place = true, .slots = 64, .cpu = true, .fused = true}};
    std::printf("us a layer (route and plan, experts, wait), %d layers a replay, median of %d replays\n%8s", kLayers, replays, "columns");
    for (const Place& form : forms) { std::printf("%18s", form.name); }
    std::printf("%18s\n", "bytes at 1.7 TB/s");
    for (const int columns : {1, 2, 3, 4, 6, 8}) {
        std::vector<std::unique_ptr<Call>> layers;
        for (int l = 0; l < kLayers; ++l) {
            layers.push_back(std::make_unique<Call>(bank, fixtures::random_activations(rng, columns, H), routing_logits(rng, kExperts, columns), columns));
        }
        std::printf("%8d", columns);
        std::array<cudaGraphExec_t, 3> graphs{};
        std::array<std::vector<float>, 3> times;
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr, stop = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        cuda_check(cudaEventCreate(&start), "event");
        cuda_check(cudaEventCreate(&stop), "event");
        for (std::size_t f = 0; f < 3; ++f) {
            cudaGraph_t graph = nullptr;
            const auto source = source_of(bank, forms[f]);
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
            for (auto& layer : layers) { layer->launch(source, true, stream); }
            cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
            cuda_check(cudaGraphInstantiateWithFlags(&graphs[f], graph, 0), "instantiate");
            cudaGraphDestroy(graph);
        }
        bank.service->wake();
        for (int r = -3; r < replays; ++r) {
            for (std::size_t k = 0; k < 3; ++k) {
                const std::size_t f = r % 2 == 0 ? k : 2 - k; // both orders
                cuda_check(cudaEventRecord(start, stream), "event");
                cuda_check(cudaGraphLaunch(graphs[f], stream), "launch");
                cuda_check(cudaEventRecord(stop, stream), "event");
                cuda_check(cudaEventSynchronize(stop), "replay");
                float ms = 0.0F;
                cuda_check(cudaEventElapsedTime(&ms, start, stop), "event");
                if (r >= 0) { times[f].push_back(1000.0F * ms / kLayers); }
            }
        }
        double jobs = 0;
        for (auto& layer : layers) { jobs += host_copy(layer->dispatch.job_count, 1)[0]; }
        for (std::size_t f = 0; f < 3; ++f) {
            std::sort(times[f].begin(), times[f].end());
            std::printf("%18.1f", times[f][times[f].size() / 2]);
            cudaGraphExecDestroy(graphs[f]);
        }
        std::printf("%18.1f\n", jobs / kLayers * static_cast<double>(kG.kRecord) / 1.7e6);
        cudaEventDestroy(start), cudaEventDestroy(stop);
        cudaStreamDestroy(stream);
    }
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_fp8_b16) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (infernix::test::cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    try {
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
            bench(argc > 2 ? std::max(3, std::atoi(argv[2])) : 41);
            return 0;
        }
        std::mt19937 rng(20261225);
        Bank bank(32, 32, rng);
        for (const int columns : {1, 2, 3, 5, 8, 9, 16}) { run(bank, columns, rng); }
        Bank many(256, 32, rng);
        for (const int columns : {1, 2, 3, 4, 6, 8}) { front(many, columns, rng); }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("the block-FP8 experts' BF16 passes: all checks passed\n");
    return 0;
}
