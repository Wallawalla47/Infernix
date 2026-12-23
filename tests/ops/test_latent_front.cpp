// latent_front, Mistral 5's way from a block's input to its routed experts in one kernel, against the calls it stands for:
// projection_fp32, moe_route_sigmoid, linear, moe_dispatch and moe_experts with its own encoding and plan of the CPU's jobs.
// Those have their own oracles; here everything the one kernel leaves must have their bits: ids, weights and gates, the latent
// input, the dispatch tables (one expert's entries in column order, where moe_dispatch leaves the order open), the route log,
// and the experts' outputs, which read its encoding, its cleared counts and its plan.
//
// The latent projection in BF16 and in Q8, one to eight columns, with every miss staged for the GPU and with the misses shared
// with the CPU route, over records as stored and with their down matrices in the load's tall form. The experts' passes read the
// one kernel's job lines, after the separate calls the dispatch tables. Router rows repeat, so experts tie at the cut; one column of the wider calls holds an Inf. Each call runs
// eagerly and from a captured graph, several times over one exchange, which every call must leave as it found it.
//
// `--bench [columns...]` times both ways (without the experts) as CUDA graphs of 28 calls over 28 pairs of matrices.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "infernix/ops/latent_moe.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/projection_fp32.h"
#include "ops/common/canonical_math.h"
#include "ops/miss_service_count.h"
#include "ops/mxfp4_expert_fixtures.h"
#include "ops/offloaded_sparse_moe/cpu/fetch_request.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/offloaded_sparse_moe/mxfp4_tall.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace moe   = infernix::ops::offloaded_moe;
namespace canon = infernix::ops::canon;
namespace ops   = infernix::ops;
using infernix::DeviceBuffer;
using infernix::DType;
using infernix::QType;
using infernix::Tensor;
using infernix::Weight;
using infernix::test::cuda_check;
using namespace infernix::test::mxfp4_fixtures;

namespace {

constexpr int kInput = 3072, kExperts = 512, kTop = 10;
constexpr int kLatent = moe::kMistral5Shape.hidden;
constexpr float kScale = 3.16F, kClamp = 16.0F;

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

std::vector<std::uint16_t> bf16(const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    std::transform(v.begin(), v.end(), out.begin(), [](float x) { return canon::f32_to_bf16_rn(x); });
    return out;
}

Weight bf16_weight(const void* rows, int n) {
    Weight w;
    w.qtype   = QType::BF16;
    w.layout  = infernix::QuantLayout::Contiguous;
    w.payload = w.qdata = rows;
    w.payload_bytes     = static_cast<std::uint64_t>(n) * kInput * 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = kInput;
    w.ndim                               = 2;
    return w;
}

std::vector<float> normal(std::size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> d(0.0F, scale);
    std::vector<float> v(n);
    for (auto& x : v) { x = d(rng); }
    return v;
}

// What one way leaves behind for one call.
struct Buffers {
    DeviceBuffer logits, ids, weights, gate, latent, tables, log, workspace, out;
    ops::MoeRouting routing;
    ops::MoeDispatch dispatch;
    Tensor x, y;

    Buffers(int columns, int jobs)
        : logits(sizeof(float) * kExperts * columns), ids(sizeof(int) * kTop * columns), weights(sizeof(float) * kTop * columns),
          gate(sizeof(float) * columns), latent(2ULL * kLatent * columns), tables(ops::moe_dispatch_bytes(kExperts, kTop * columns)),
          log(sizeof(int) * kTop * columns),
          workspace(ops::moe_experts_workspace_bytes(moe::kMistral5Shape, jobs, kTop * columns, columns, moe::ExpertActivation::kA16,
                                                     moe::WideA16::kExact)),
          out(2ULL * kLatent * kTop * columns) {
        routing  = {Tensor(ids.p, DType::I32, {kTop, columns}), Tensor(weights.p, DType::FP32, {kTop, columns}),
                    Tensor(gate.p, DType::FP32, {columns}), {}};
        dispatch = ops::carve_moe_dispatch(tables.p, kExperts, kTop * columns);
        x        = Tensor(latent.p, DType::BF16, {kLatent, columns});
        y        = Tensor(out.p, DType::BF16, {kLatent, kTop * columns});
    }

    void clear() {
        for (const auto* b : {&logits, &ids, &weights, &gate, &latent, &tables, &log, &workspace, &out}) {
            cuda_check(cudaMemset(b->p, 0xA5, b->bytes), "clear");
        }
        cuda_check(cudaDeviceSynchronize(), "clear"); // the default stream's memsets, before the calls on a stream of its own
    }
};

struct Tables {
    std::vector<int> counts, offsets, jobs, entries, log, ids, exponents;
    std::vector<std::uint8_t> encoded; // the experts' input
    std::vector<std::uint32_t> weights, gate;
    std::vector<std::uint16_t> latent, out;
};

Tables read(const Buffers& b, int columns) {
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
    t.latent  = from_device<std::uint16_t>(b.latent.p, static_cast<std::size_t>(kLatent) * columns);
    t.out     = from_device<std::uint16_t>(b.out.p, entries * kLatent);
    const auto layout = moe::wide::carve_experts_workspace(b.workspace.p, moe::kMistral5Shape, static_cast<int>(entries), static_cast<int>(entries), columns,
                                                           moe::ExpertActivation::kA16, moe::WideA16::kExact);
    t.encoded   = from_device<std::uint8_t>(layout.x_limbs, static_cast<std::size_t>(columns) * moe::wide::a16_x_row_bytes(moe::kMistral5Shape));
    t.exponents = from_device<int>(layout.x_emax, static_cast<std::size_t>(columns));
    return t;
}

// The separate calls' tables with each expert's entries in column order.
void order_entries(Tables& t) {
    for (int e = 0; e < kExperts; ++e) { std::sort(t.entries.begin() + t.offsets[e], t.entries.begin() + t.offsets[e + 1]); }
}

void compare(const Tables& got, const Tables& want, const std::string& what) {
    check(got.ids == want.ids, what + ": ids");
    check(got.weights == want.weights, what + ": weights");
    check(got.gate == want.gate, what + ": gates");
    check(got.latent == want.latent, what + ": latent input");
    check(got.counts == want.counts && got.offsets == want.offsets, what + ": counts and offsets");
    check(got.jobs == want.jobs, what + ": jobs");
    check(got.entries == want.entries, what + ": entries");
    check(got.log == want.log && got.log == got.ids, what + ": route log");
    check(got.encoded == want.encoded, what + ": the experts' encoded input");
    const auto listed = [](const std::vector<int>& v) {
        std::string s;
        for (const int e : v) { s += " " + std::to_string(e); }
        return s;
    };
    check(got.exponents == want.exponents, what + ": its exponents," + listed(got.exponents) + " for" + listed(want.exponents));
    if (got.out != want.out) {
        std::string entries;
        for (std::size_t e = 0; e < got.ids.size(); ++e) {
            const auto from = static_cast<std::ptrdiff_t>(e) * kLatent;
            if (!std::equal(got.out.begin() + from, got.out.begin() + from + kLatent, want.out.begin() + from)) {
                entries += " " + std::to_string(e) + " (expert " + std::to_string(got.ids[e]) + ")";
            }
        }
        check(false, what + ": the experts' outputs of entries" + entries);
    }
}

// Router and latent projection, their input, and the bias that sends every column to some of the absent experts.
struct Matrices {
    DeviceBuffer router_rows, down_rows, codes, bias;
    Weight router, down, down_q8;
    infernix::test::quantized_weight::PackedWeight packed;

    explicit Matrices(std::mt19937& rng, int absent) {
        auto r = normal(static_cast<std::size_t>(kExperts) * kInput, 0.03F, rng);
        // Three groups of equal rows: ties between ids of one warp, of two warps and of a thread's two experts.
        constexpr std::pair<int, int> kTwins[] = {{40, 41}, {40, 77}, {40, 296}, {100, 101}, {100, 130}, {300, 301}};
        for (const auto& [from, to] : kTwins) {
            std::copy_n(r.begin() + static_cast<std::ptrdiff_t>(from) * kInput, kInput, r.begin() + static_cast<std::ptrdiff_t>(to) * kInput);
        }
        const auto d = normal(static_cast<std::size_t>(kLatent) * kInput, 0.02F, rng);
        auto b       = normal(kExperts, 0.1F, rng);
        for (int e = 0; e < absent; ++e) { b[e] += 0.35F; }
        for (const int e : {40, 41, 77, 296, 100, 101, 130, 300, 301}) { b[e] = 0.45F; }
        router_rows = to_device(bf16(r));
        down_rows   = to_device(bf16(d));
        packed      = infernix::test::quantized_weight::pack_q8_g32_row_split(d, kLatent, kInput);
        codes       = to_device(packed.payload);
        bias        = to_device(b);
        router      = bf16_weight(router_rows.p, kExperts);
        down        = bf16_weight(down_rows.p, kLatent);
        down_q8     = packed.device_weight(codes.p);
    }
    [[nodiscard]] Tensor biases() const { return Tensor(bias.p, DType::FP32, {kExperts}); }
};

void separate(const Tensor& input, const Matrices& m, const Weight& down, Buffers& b, cudaStream_t stream) {
    infernix::WorkspaceArena none(256); // neither route takes scratch
    Tensor logits(b.logits.p, DType::FP32, {kExperts, input.ne[1]});
    const Tensor rows(const_cast<void*>(m.router.qdata), DType::BF16, {kInput, kExperts});
    const Tensor* segments[] = {&rows};
    ops::projection_fp32(input, segments, logits, stream);
    ops::moe_route_sigmoid(logits, m.biases(), kScale, b.routing, stream);
    ops::linear(input, down, b.x, ops::LinearPolicy::A16ColumnInvariant, none, stream);
    ops::moe_dispatch(b.routing, kExperts, b.dispatch, static_cast<int*>(b.log.p), stream);
}

void run(std::mt19937& rng, bool tall) {
    constexpr int absent = 16, resident = 8;
    const moe::ExpertShape shape  = moe::kMistral5Shape;
    const std::uint64_t record    = moe::mxfp4_record_bytes(shape), stride = (record + 4095) / 4096 * 4096;
    const Matrices m(rng, absent);
    // Experts 0..15 are absent, each with a record of its own; the others share eight frames.
    std::uint8_t* host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * absent, cudaHostAllocMapped), "host records");
    std::memset(host, 0, stride * absent);
    std::vector<std::uint8_t> refs(static_cast<std::size_t>(absent) * shape.hidden), other(shape.hidden); // of the raised rows
    for (int e = 0; e < absent; ++e) {
        auto r = pack_record(shape, random_matrix(shape.intermediate, shape.hidden, 2, rng),
                             random_matrix(shape.hidden, shape.intermediate, 2, rng));
        if (tall) { moe::tall::raise_down_matrix(shape, r.data(), refs.data() + static_cast<std::size_t>(e) * shape.hidden); }
        std::memcpy(host + stride * e, r.data(), r.size());
    }
    std::uint8_t* host_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0), "host records");
    DeviceBuffer frames_base(stride * resident);
    for (int f = 0; f < resident; ++f) {
        auto r = pack_record(shape, random_matrix(shape.intermediate, shape.hidden, 2, rng),
                             random_matrix(shape.hidden, shape.intermediate, 2, rng));
        if (tall) { moe::tall::raise_down_matrix(shape, r.data(), other.data()); }
        cuda_check(cudaMemcpy(static_cast<std::uint8_t*>(frames_base.p) + stride * f, r.data(), r.size(), cudaMemcpyHostToDevice), "frame");
    }
    std::vector<int> frames(kExperts);
    for (int e = 0; e < kExperts; ++e) { frames[e] = e < absent ? -1 : e % resident; }
    const auto d_frames = to_device(frames);
    const auto d_scales = to_device(std::vector<moe::ExpertScales>(kExperts));
    std::vector<std::uint16_t> relu2(65536);
    moe::mxfp4_relu2_table(kClamp, relu2.data());
    const auto d_relu2 = to_device(relu2);
    constexpr int slots = kTop * ops::kLatentFrontColumns;
    DeviceBuffer staging(stride * slots), exchange(ops::latent_front_exchange_bytes());
    cuda_check(cudaMemset(exchange.p, 0xFF, exchange.bytes), "exchange");
    const std::vector<std::uint8_t> untouched(exchange.bytes - 16, 0xFF); // all but the ready word, which every call clears itself
    moe::CpuMissService service({{.records = host, .record_stride = stride, .refs = tall ? refs.data() : nullptr}},
                                {.workers = 4, .max_jobs = 8, .max_columns = 16, .pcie_divisor = 2, .cpus = {},
                                 .activation = moe::ExpertActivation::kA16, .mxfp4 = true, .mxfp4_clamp = kClamp, .shape = shape});
    cudaStream_t stream = nullptr, fork = nullptr;
    cudaEvent_t forked[2]{};
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cuda_check(cudaStreamCreateWithFlags(&fork, cudaStreamNonBlocking), "stream");
    for (auto& e : forked) { cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event"); }

    ops::MoeExpertSource source{.frame_base = static_cast<const std::uint8_t*>(frames_base.p),
                                .frames     = static_cast<const std::int32_t*>(d_frames.p),
                                .host_records  = host_device,
                                .record_stride = stride,
                                .scales        = static_cast<const moe::ExpertScales*>(d_scales.p),
                                .staging_base  = static_cast<std::uint8_t*>(staging.p),
                                .staging_slots = slots};
    source.activation     = moe::ExpertActivation::kA16;
    source.shape          = shape;
    source.frame_stride   = stride;
    source.wide_a16       = moe::WideA16::kExact;
    source.ggml           = {.gate_up_format = QType::MXFP4_E2M1_G32_E8M0, .down_format = QType::MXFP4_E2M1_G32_E8M0,
                             .record_bytes = record, .relu2 = static_cast<const std::uint16_t*>(d_relu2.p), .tall_down = tall};
    source.fork_stream    = fork;
    source.fork_events[0] = forked[0];
    source.fork_events[1] = forked[1];

    for (const bool q8 : {false, true}) {
        const Weight& down = q8 ? m.down_q8 : m.down;
        for (int columns = 1; columns <= ops::kLatentFrontColumns; ++columns) {
            auto x = bf16(normal(static_cast<std::size_t>(kInput) * columns, 1.0F, rng));
            if (columns >= 6) { x[static_cast<std::size_t>(kInput) * 4 + 1234] = 0x7F80U; }
            const auto d_x = to_device(x);
            const Tensor input(d_x.p, DType::BF16, {kInput, columns});
            const int jobs = kTop * columns;
            for (const bool cpu : {false, true}) {
                auto call = source;
                if (cpu) {
                    service.wake();
                    call.cpu = service.channel(0);
                }
                const std::string what = std::string(q8 ? "Q8" : "BF16") + " latent rows, " + std::to_string(columns) + " columns" +
                                         (cpu ? ", CPU-served misses" : "") + (tall ? ", tall down matrices" : "");
                Buffers a(columns, jobs), b(columns, jobs);
                a.clear();
                separate(input, m, down, a, stream);
                ops::moe_experts(a.x, a.dispatch, call, kTop, jobs, a.workspace.p, a.y, stream);
                cuda_check(cudaStreamSynchronize(stream), "separate calls");
                auto want = read(a, columns);
                order_entries(want);

                check(ops::latent_front_admits(m.router, down, call, columns), what + " not admitted");
                const auto front = [&] {
                    ops::latent_front(input, m.router, down, m.biases(), kScale, exchange.p, b.routing, b.dispatch,
                                      static_cast<int*>(b.log.p), b.x, call, jobs, b.workspace.p, b.y, stream);
                    ops::moe_experts(b.x, b.dispatch, call, kTop, jobs, b.workspace.p, b.y, stream, true, true, true);
                };
                infernix::DecodeGraphDefinition definition;
                infernix::DecodeGraphExecutable graph;
                definition.capture(stream, front);
                graph.instantiate(definition);
                const auto served = service.served_experts();
                for (int round = 0; round < 4; ++round) { // eager and captured in turn, over one exchange
                    b.clear();
                    if (round % 2 == 0) { front(); }
                    else { graph.launch(stream); }
                    cuda_check(cudaStreamSynchronize(stream), "one kernel");
                    const auto way = what + (round % 2 == 0 ? ", eager" : ", captured") + ", round " + std::to_string(round);
                    compare(read(b, columns), want, way);
                    check(from_device<std::uint8_t>(exchange.p, untouched.size()) == untouched, way + ": the exchange keeps a value");
                }
                if (cpu && columns > 1) {
                    check(infernix::test::served_experts_past(service, served) > served, what + ": the CPU served no expert");
                }
            }
        }
    }
    check(service.failure().empty(), "the miss service failed: " + std::string(service.failure()));

    // What it does not take: more columns, another route, and matrices of other shapes.
    check(!ops::latent_front_admits(m.router, m.down, source, ops::kLatentFrontColumns + 1), "nine columns admitted");
    auto lossless     = source;
    lossless.wide_a16 = moe::WideA16::kLossless;
    check(!ops::latent_front_admits(m.router, m.down, lossless, 1), "the lossless route admitted");
    check(!ops::latent_front_admits(m.down, m.router, source, 1), "exchanged matrices admitted");
    auto tiered       = source;
    moe::FetchRequest request{};
    tiered.fetch.request = &request;
    check(!ops::latent_front_admits(m.router, m.down, tiered, 1), "a fetch-served bank admitted");

    cudaStreamDestroy(stream);
    cudaStreamDestroy(fork);
    for (auto e : forked) { cudaEventDestroy(e); }
    cudaFreeHost(host);
}

void bench(const std::vector<int>& widths, std::mt19937& rng) {
    constexpr int layers = 28, reps = 20;
    std::vector<Matrices> m;
    for (int l = 0; l < layers; ++l) { m.emplace_back(rng, 0); }
    const auto frames   = to_device(std::vector<int>(kExperts, 0));
    const auto d_scales = to_device(std::vector<moe::ExpertScales>(kExperts));
    const auto relu2    = to_device(std::vector<std::uint16_t>(65536));
    const auto record   = moe::mxfp4_record_bytes(moe::kMistral5Shape);
    DeviceBuffer frame(record), exchange(ops::latent_front_exchange_bytes());
    cuda_check(cudaMemset(exchange.p, 0xFF, exchange.bytes), "exchange");
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    ops::MoeExpertSource source{.frame_base = static_cast<const std::uint8_t*>(frame.p),
                                .frames     = static_cast<const std::int32_t*>(frames.p),
                                .host_records  = static_cast<const std::uint8_t*>(frame.p),
                                .record_stride = record,
                                .scales        = static_cast<const moe::ExpertScales*>(d_scales.p)};
    source.activation   = moe::ExpertActivation::kA16;
    source.shape        = moe::kMistral5Shape;
    source.frame_stride = record;
    source.wide_a16     = moe::WideA16::kExact;
    source.ggml         = {.gate_up_format = QType::MXFP4_E2M1_G32_E8M0, .down_format = QType::MXFP4_E2M1_G32_E8M0,
                           .record_bytes = record, .relu2 = static_cast<const std::uint16_t*>(relu2.p)};
    for (const int columns : widths) {
        const auto x = to_device(bf16(normal(static_cast<std::size_t>(kInput) * columns, 1.0F, rng)));
        const Tensor input(x.p, DType::BF16, {kInput, columns});
        const int jobs = kTop * columns;
        Buffers b(columns, jobs);
        for (const bool q8 : {false, true}) {
            double us[2]{};
            for (const bool front : {false, true}) {
                infernix::DecodeGraphDefinition definition;
                infernix::DecodeGraphExecutable graph;
                definition.capture(stream, [&] {
                    for (const auto& l : m) {
                        const Weight& down = q8 ? l.down_q8 : l.down;
                        if (front) {
                            ops::latent_front(input, l.router, down, l.biases(), kScale, exchange.p, b.routing, b.dispatch,
                                              static_cast<int*>(b.log.p), b.x, source, jobs, b.workspace.p, b.y, stream);
                        } else {
                            separate(input, l, down, b, stream);
                            ops::moe_experts_prepare(b.x, source, jobs, b.workspace.p, b.y, stream);
                        }
                    }
                });
                graph.instantiate(definition);
                graph.launch(stream);
                cudaEvent_t start = nullptr, stop = nullptr;
                cuda_check(cudaEventCreate(&start), "event");
                cuda_check(cudaEventCreate(&stop), "event");
                cuda_check(cudaEventRecord(start, stream), "event");
                for (int r = 0; r < reps; ++r) { graph.launch(stream); }
                cuda_check(cudaEventRecord(stop, stream), "event");
                cuda_check(cudaEventSynchronize(stop), "event");
                float ms = 0;
                cuda_check(cudaEventElapsedTime(&ms, start, stop), "event");
                us[front ? 1 : 0] = 1e3 * ms / (reps * layers);
                cudaEventDestroy(start);
                cudaEventDestroy(stop);
            }
            std::printf("a block's input to its experts, %d columns, %s latent rows: %6.2f us as separate kernels, %6.2f in one\n",
                        columns, q8 ? "Q8  " : "BF16", us[0], us[1]);
        }
    }
    cudaStreamDestroy(stream);
}

} // namespace

INFERNIX_OP_TEST(latent_front) {
    try {
        std::mt19937 rng(20261221);
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
            std::vector<int> widths;
            for (int i = 2; i < argc; ++i) { widths.push_back(std::atoi(argv[i])); }
            if (widths.empty()) { widths = {1, 2, 4, 8}; }
            bench(widths, rng);
            return 0;
        }
        for (const bool tall : {false, true}) { run(rng, tall); }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("latent_front: %s\n", g_failures == 0 ? "all checks passed" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
