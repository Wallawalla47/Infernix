// The layer route of offloaded_sparse_moe (moe_route, moe_dispatch, moe_experts) against the CPU
// engine, with expert records split between device frames and the pinned host bank and misses
// read zero-copy, staged through 1, 3 or 64 device slots (one or several staging passes), or
// served by the host expert engine through the CPU miss channel
// (docs/maintainer/qwen3_8-flash-next-design.md §8.6, §10.3, §16.2), and with SSD-only experts
// (the SSD tier, §19.3.7) read through a RecordProvider by CPU jobs or fetched through the fetch
// channel from a host responder, including its failure paths (host status, silent host), and with the
// bank's CSF records (csf_record.h) expanded as every staging route copies them and read by CPU jobs.
//
// Oracle: the CPU engine's output of each routed (column, expert) pair of the narrow route, bit
// for bit; the narrow route's arithmetic is exact. Every output, the wide route's included (its own
// FP64 qualification is test_offloaded_moe_wide), equals the first configuration's: neither the record's
// location, nor the staging pass a job falls in, nor a CPU-served share may change an output bit.
// moe_dispatch has its own exact oracle (test_dispatch). Layers of W4A16 experts (§16.2.1) run the
// same configurations against expert_forward_a16, which every W4A16 output equals bit for bit (its
// wide route is exact as well), and with the two-term narrow route (expert-a4-residual-decode) against
// expert_forward_a4r for experts of at most eight columns: the placement invariance of that path.
#include "ops/op_family.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cpu/a4r_expert.h"
#include "ops/offloaded_sparse_moe/cpu/fetch_channel.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/offloaded_sparse_moe/cpu/w4a16_expert.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"
#include "ops/offloaded_sparse_moe/csf_record.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace moe      = infernix::ops::offloaded_moe;
namespace fixtures = infernix::test::offloaded_moe;
namespace csf      = infernix::ops::offloaded_moe::csf;
using infernix::DType;
using infernix::Tensor;
using infernix::test::cuda_check;

namespace {

int g_failures = 0;
// The zero down-wait bound configuration (Config::stall): its calls, and how many reached kErrorDownStalled.
int g_stall_calls = 0, g_down_stalls = 0;

// The idle-service latency checks (Config::idle) bound a call's time to a few milliseconds, which holds
// only with the GPU to themselves, so CTest runs them as an entry of their own (--idle-only, run alone)
// and every other check beside other tests (--no-idle). Without either flag everything runs.
// --idle-only builds the layers of one, eight and 64 columns alone (test_layer).
enum class IdleChecks { kAll, kSkip, kOnly };
IdleChecks g_idle_checks = IdleChecks::kAll;

// Live hosts get production's bound (kHeartbeatTimeoutNs, 10 s): under a loaded machine a 1 s bound
// mistook OS scheduling stalls for dead hosts. The silent-host cases wait their whole bound, so they
// use a short one.
constexpr std::uint64_t kTestHeartbeatTimeoutNs   = moe::kHeartbeatTimeoutNs;
constexpr std::uint64_t kSilentHeartbeatTimeoutNs = 1000000000ULL;
// The stalled-host cases (a host that keeps beating but never answers) wait their whole answer bound,
// moe::kHostAnswerBoundFactor heartbeat bounds: they take the silent cases' short heartbeat bound too.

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

std::vector<std::uint16_t> cpu_column(const fixtures::Expert& e, const std::uint16_t* x, moe::ExpertActivation activation,
                                      bool two_term = false) {
    std::vector<std::uint16_t> y(moe::kHidden);
    const std::uint16_t* xp[1] = {x};
    std::uint16_t* yp[1]       = {y.data()};
    if (two_term) {
        moe::expert_forward_a4r(moe::best_cpu_isa(), e.record.data(), e.scales, 1, xp, yp);
    } else if (activation == moe::ExpertActivation::kA16) {
        moe::expert_forward_a16(moe::best_cpu_isa(), moe::kFlashNextShape, e.record.data(), e.scales, 1, xp, yp);
    } else {
        moe::expert_forward(moe::best_cpu_isa(), e.record.data(), e.scales, 1, xp, yp);
    }
    return y;
}

// Serves SSD-only records to the CPU service from private copies of the bank (the SSD tier's role).
struct CopiedRecords final : moe::RecordProvider {
    const std::uint8_t* bank = nullptr;
    std::size_t stride       = 0;
    std::vector<std::vector<std::uint8_t>> copies;
    std::uint32_t demand(int, int expert) noexcept override {
        const auto* record = bank + static_cast<std::size_t>(expert) * stride;
        copies.emplace_back(record, record + moe::kRecordBytes);
        return static_cast<std::uint32_t>(copies.size() - 1);
    }
    bool landed(std::uint32_t) const noexcept override { return true; }
    const std::uint8_t* wait(std::uint32_t ticket, std::uint32_t& status) noexcept override {
        status = 0;
        return copies[ticket].data();
    }
    void done(std::uint32_t) noexcept override {}
};

// The SSD tier's agent in miniature (design §19.3.7): answers each fetch request with copies of the
// bank's records written into a ring of mapped slots, landing them in swapped pairs (record i + 1
// before record i) and reusing a slot only once the device has consumed its previous record.
// Modes: answer, fail the request at record fail_at (EIO), stay silent (acknowledge, then
// neither land nor beat), or stall (acknowledge and keep beating, but never land).
class Responder {
public:
    enum class Mode { kAnswer, kFail, kSilent, kStalled };
    static constexpr std::uint32_t kRing = 72; // more than the largest pass (64 jobs) plus one swap

    Responder(const std::uint8_t* bank, std::size_t stride) : bank_(bank), stride_(stride) {
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&ring_), stride * kRing, cudaHostAllocMapped), "cudaHostAlloc");
        thread_ = std::thread([this] { run(); });
    }
    ~Responder() {
        stop_.store(true);
        thread_.join();
        cudaFreeHost(ring_);
    }
    [[nodiscard]] infernix::ops::MoeFetchChannel channel(int layer) const { return channel_.channel(layer); }
    // Before a call, with no request open. Returns once the responder's thread has taken the mode up, so nothing it does
    // in the mode before (a beat, an answer) reaches the call: a thread descheduled between reading the old mode and
    // beating would otherwise beat into a silent call seconds later, and the silent host then looked stalled.
    void set(Mode mode, std::uint32_t fail_at = 0) {
        fail_at_.store(fail_at);
        mode_.store(mode);
        const std::uint64_t epoch = epoch_.fetch_add(1) + 1;
        while (seen_.load() < epoch) { std::this_thread::yield(); }
    }
    // After a call: the records of its request, and how many the device consumed.
    [[nodiscard]] std::uint32_t count() const { return count_.load(); }
    [[nodiscard]] std::uint32_t consumed() const { return consumed_.load(); }
    [[nodiscard]] std::uint64_t requests() const { return requests_.load(); }

private:
    void run() {
        moe::FetchChannel::Request request;
        while (!stop_.load()) {
            const std::uint64_t epoch = epoch_.load(); // before the mode: set() stores the mode first
            const Mode mode           = mode_.load();
            if (mode != Mode::kSilent) { channel_.beat(); }
            consumed_.store(channel_.consumed());
            seen_.store(epoch); // after the beat: every beat of an older mode has happened
            if (!channel_.poll(request)) {
                std::this_thread::yield();
                continue;
            }
            const auto count = static_cast<std::uint32_t>(request.experts.size());
            count_.store(count); // before the request counts: a reader that sees the count rise reads its size
            requests_.fetch_add(1);
            if (mode == Mode::kSilent || mode == Mode::kStalled) { continue; }
            for (std::uint32_t pair = 0; pair < count; pair += 2) {
                bool failed = false;
                for (const std::uint32_t i : {pair + 1, pair}) {
                    if (i >= count) { continue; }
                    if (mode == Mode::kFail && i == fail_at_.load()) {
                        channel_.fail(EIO);
                        failed = true;
                        break;
                    }
                    // Slot i % kRing held record i - kRing: wait until the device has copied it.
                    while (i >= kRing && channel_.consumed() <= i - kRing && !stop_.load()) {
                        channel_.beat();
                        std::this_thread::yield();
                    }
                    std::uint8_t* slot = ring_ + static_cast<std::size_t>(i % kRing) * stride_;
                    std::memcpy(slot, bank_ + static_cast<std::size_t>(request.experts[i]) * stride_, moe::kRecordBytes);
                    channel_.land(i, slot);
                    channel_.beat();
                }
                if (failed) { break; }
            }
        }
    }

    const std::uint8_t* bank_;
    std::size_t stride_;
    std::uint8_t* ring_ = nullptr;
    moe::FetchChannel channel_;
    std::atomic<Mode> mode_{Mode::kAnswer};
    std::atomic<std::uint32_t> fail_at_{0}, count_{0}, consumed_{0};
    std::atomic<std::uint64_t> requests_{0}, epoch_{0}, seen_{0};
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

// A call over a wide call's trailing `kept` columns that takes the wide call's routes (MoeDispatch::route_offsets,
// MoeExpertSource::route_columns: a trimmed last layer, Qwen4's TrimmedCall::routes) gives those columns'
// entries the wide call's bits on the same placement, staging and CPU share: an expert the wide call computes on its
// wide route is computed there for one entry too, and never offered to the CPU. `got`: the wide call's outputs.
// Without the routes the call is printed for information (its experts then take the narrow kernels).
void check_trailing_calls(int experts, int columns, int top_k, const float* d_logits, const std::uint16_t* d_x,
                          const infernix::ops::MoeDispatch& wide_dispatch, const infernix::ops::MoeExpertSource& source,
                          void* d_workspace, std::uint32_t* error_host, const std::vector<std::uint16_t>& got) {
    for (const int kept : {1, std::min(columns - 1, moe::kMaxColumns)}) {
        const int first = columns - kept, max_jobs = std::min(experts, top_k * kept);
        std::int32_t* d_ids = nullptr;
        float *d_weights = nullptr, *d_gate = nullptr;
        void* d_dispatch    = nullptr;
        std::uint16_t* d_out = nullptr;
        const std::size_t count = static_cast<std::size_t>(moe::kHidden) * top_k * kept;
        cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * top_k * kept), "cudaMalloc");
        cuda_check(cudaMalloc(&d_weights, sizeof(float) * top_k * kept), "cudaMalloc");
        cuda_check(cudaMalloc(&d_gate, sizeof(float) * kept), "cudaMalloc");
        cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, top_k * kept)), "cudaMalloc");
        cuda_check(cudaMalloc(&d_out, count * sizeof(std::uint16_t)), "cudaMalloc");
        const Tensor logits(const_cast<float*>(d_logits) + static_cast<std::size_t>(first) * (experts + 1), DType::FP32,
                            {experts + 1, kept});
        const Tensor tx(const_cast<std::uint16_t*>(d_x) + static_cast<std::size_t>(first) * moe::kHidden, DType::BF16,
                        {moe::kHidden, kept});
        for (const bool routes : {true, false}) {
            infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {top_k, kept}),
                                              Tensor(d_weights, DType::FP32, {top_k, kept}), Tensor(d_gate, DType::FP32, {kept})};
            auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, top_k * kept);
            infernix::ops::MoeExpertSource own = source;
            if (routes) {
                dispatch.route_offsets = wide_dispatch.offsets;
                own.route_columns      = columns;
            }
            Tensor out(d_out, DType::BF16, {moe::kHidden, top_k * kept});
            cuda_check(cudaMemset(d_out, 0xFF, count * sizeof(std::uint16_t)), "cudaMemset");
            *reinterpret_cast<volatile std::uint32_t*>(error_host) = 0;
            // As the wide call: a served call routes through moe_route_dispatch_plan (which plans its CPU jobs, or
            // routes and dispatches alone), another through the route and the dispatch.
            bool planned = false;
            if (own.cpu.request != nullptr) {
                planned = infernix::ops::moe_route_dispatch_plan(logits, top_k, routing, dispatch, nullptr, tx, own, max_jobs,
                                                                 d_workspace, out, nullptr);
            } else {
                infernix::ops::moe_route(logits, top_k, routing, nullptr);
                infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
            }
            infernix::ops::moe_experts(tx, dispatch, own, top_k, max_jobs, d_workspace, out, nullptr, true, planned);
            cuda_check(cudaDeviceSynchronize(), "moe_experts (trailing call)");
            const std::uint32_t error = *reinterpret_cast<volatile std::uint32_t*>(error_host);
            std::vector<std::uint16_t> mine(count);
            cuda_check(cudaMemcpy(mine.data(), d_out, count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "cudaMemcpy");
            long differ = 0;
            for (std::size_t i = 0; i < count; ++i) {
                differ += mine[i] != got[static_cast<std::size_t>(first) * top_k * moe::kHidden + i];
            }
            std::printf("  trailing %d of %d columns, %s: %ld of %zu outputs differ from the wide call's%s\n", kept, columns,
                        routes ? "on the wide call's routes" : "on their own routes (information)", differ, count,
                        error != 0 ? " (error word set)" : "");
            if (routes) {
                check(error == 0, "a trailing call on the wide call's routes serves every expert");
                check(differ == 0, "a trailing call on the wide call's routes gives its entries the wide call's bits");
            }
        }
        cudaFree(d_out);
        cudaFree(d_dispatch);
        cudaFree(d_gate);
        cudaFree(d_weights);
        cudaFree(d_ids);
    }
}

// With narrow == kA4Residual (W4A16 only; expert-a4-residual-decode) the GPU narrow kernels and every
// CPU service compute experts of at most eight columns with the two-term arithmetic, so those outputs
// equal expert_forward_a4r's for every placement, staging pass and CPU share (the wide ones stay exact).
// `wide` is the W4A16 wide route the workspace is carved for: a call of at most eight columns has no wide job, so
// kA4Residual (FP4-Local's default) changes only the workspace its narrow kernels read.
// `shared_input` (W4A4): every expert shares its gate and up input scales, as NVIDIA's exports do, and the source says
// so (MoeExpertSource::a4_shared_input), so every call's narrow jobs take the tensor-core narrow kernels;
// otherwise every third expert keeps separate scales and the one-column kernels run.
__global__ void empty_gate_up_kernel() {}

// A failed call's later waits cost a poll interval, not their bound (candidates JM-02): the call's graph with its
// gate/up grids emptied, so no down CTA's job count ever arrives, under a 3 s down-wait bound. With the error word
// clear the first replay waits about one bound and sets kErrorDownStalled; replays that find the word already set end
// within 200 ms (before the fix each waited its bound per CTA wave). Once per run, on a shared-input W4A4 source: only
// the tensor-core narrow kernels' down grid waits on its job's gate/up counts (wait_job_count); the one-column
// kernels' down grid waits for the whole gate/up grid (programmatic dependent launch), which an emptied grid
// satisfies at once (the first form of this check, on such a source, saw a 1 ms replay and no error word).
bool g_failed_call_checked = false;

void check_failed_call_waits(const Tensor& tx, const infernix::ops::MoeDispatch& dispatch,
                             infernix::ops::MoeExpertSource source, int top_k, int max_jobs, void* d_workspace,
                             Tensor& out, std::uint32_t* error_host) {
    if (g_failed_call_checked || source.activation != infernix::ops::offloaded_moe::ExpertActivation::kA4 ||
        !source.a4_shared_input) {
        return;
    }
    g_failed_call_checked        = true;
    source.down_ready_timeout_ns = 3'000'000'000ULL;
    cuda_check(cudaFuncSetAttribute(empty_gate_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
               "attribute");
    cuda_check(cudaDeviceSynchronize(), "before the capture");
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    std::size_t count = 0;
    cuda_check(cudaGraphGetNodes(graph, nullptr, &count), "nodes");
    std::vector<cudaGraphNode_t> nodes(count);
    cuda_check(cudaGraphGetNodes(graph, nodes.data(), &count), "nodes");
    int emptied = 0;
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type{};
        cuda_check(cudaGraphNodeGetType(node, &type), "type");
        if (type != cudaGraphNodeTypeKernel) { continue; }
        cudaKernelNodeParams params{};
        cuda_check(cudaGraphKernelNodeGetParams(node, &params), "params");
        const char* name = nullptr;
        cuda_check(cudaFuncGetName(&name, params.func), "name");
        if (name == nullptr || std::string_view(name).find("gate_up") == std::string_view::npos) { continue; }
        params.func         = reinterpret_cast<void*>(empty_gate_up_kernel);
        params.kernelParams = nullptr;
        params.extra        = nullptr;
        cuda_check(cudaGraphKernelNodeSetParams(node, &params), "set params");
        ++emptied;
    }
    check(emptied >= 1, "the failed-call check found a gate/up grid to empty");
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    const auto replay_ms = [&] {
        const auto start = std::chrono::steady_clock::now();
        cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
        cuda_check(cudaStreamSynchronize(stream), "replay");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    *reinterpret_cast<volatile std::uint32_t*>(error_host) = 0;
    const double first          = replay_ms();
    const std::uint32_t error   = *reinterpret_cast<volatile std::uint32_t*>(error_host);
    double later                = 0;
    for (int i = 0; i < 2; ++i) { later = std::max(later, replay_ms()); }
    std::printf("failed-call waits: first replay %.0f ms (error word %#x), replays with the word set at most %.1f ms\n",
                first, error, later);
    check(error == infernix::ops::offloaded_moe::kErrorDownStalled, "an emptied gate/up pass sets kErrorDownStalled");
    check(first >= 2900.0 && first < 20000.0, "the first replay waits about one bound");
    check(later < 200.0, "a wait that found the error word set still waited out its bound");
    *reinterpret_cast<volatile std::uint32_t*>(error_host) = 0;
    cuda_check(cudaGraphExecDestroy(exec), "destroy");
    cuda_check(cudaGraphDestroy(graph), "destroy");
    cuda_check(cudaStreamDestroy(stream), "stream");
}

void test_layer(int experts, int columns, int top_k, std::uint32_t seed,
                moe::ExpertActivation activation = moe::ExpertActivation::kA4,
                moe::NarrowA16 narrow = moe::NarrowA16::kExact, moe::WideA16 wide = moe::WideA16::kExact,
                bool shared_input = false, bool sparse_wide = false) {
    // The idle checks time the CPU service's wake-up, which the layer's shape does not change: a large call hides it
    // (the CPU wakes while the GPU works) and one past a service's columns gives it no job. Their entry builds the layers of
    // one, eight and 64 columns (the widest call the service takes) of every route, and no other.
    if (g_idle_checks == IdleChecks::kOnly && columns != 1 && columns != 8 && columns != 64) { return; }
    const bool a16 = activation == moe::ExpertActivation::kA16;
    if (a16) {
        std::printf("--- W4A16 experts%s%s\n", narrow == moe::NarrowA16::kA4Residual ? ", two-term narrow route" : "",
                    wide == moe::WideA16::kA4Residual ? ", A4 residual workspace" : "");
    } else if (shared_input) {
        std::printf("--- W4A4 experts sharing their gate and up input scales (the tensor-core narrow kernels)\n");
    }
    std::mt19937 rng(seed);
    const std::size_t stride = moe::kRecordBytes;
    std::vector<fixtures::Expert> bank;
    std::vector<moe::ExpertScales> scales;
    const csf::Geometry geometry = csf::Geometry::of(moe::kFlashNextShape);
    for (int e = 0; e < experts; ++e) {
        bank.push_back(a16 ? fixtures::random_a16_expert(rng) : fixtures::random_expert(rng, !shared_input && e % 3 == 0));
        scales.push_back(bank.back().scales);
        // Two of every three row groups take scale codes near a centre per row, as NVIDIA's exports have them (their
        // CSF regions compressed); the third keeps the fixture's spread codes and extremes (raw regions).
        for (int rg = 0; rg < geometry.rgs(); ++rg) {
            if (rg % 3 == 1) { continue; }
            for (int r = 0; r < 16; ++r) {
                const int centre = 30 + static_cast<int>(rng() % 60);
                for (int b = 0; b < geometry.blocks(rg); ++b) {
                    bank.back().record[geometry.expanded_offset(rg) + static_cast<std::size_t>(b) * moe::kUnitBytes + 128 + r] =
                        static_cast<std::uint8_t>(centre + static_cast<int>(rng() % 9) - 4 + (rng() % 50 == 0 ? 25 : 0));
                }
            }
        }
    }
    // Pinned host bank of every record; every third expert also resident in a device frame.
    std::uint8_t* host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    for (int e = 0; e < experts; ++e) { std::memcpy(host + stride * e, bank[e].record.data(), moe::kRecordBytes); }
    std::uint8_t* host_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0), "cudaHostGetDevicePointer");
    // The same bank of CSF records (csf_record.h: each compressed in place at the bank's stride) and its tables.
    std::uint8_t* csf_host = nullptr;
    std::uint32_t* csf_tables = nullptr;
    const auto table_words = static_cast<std::size_t>(geometry.table_words());
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&csf_host), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&csf_tables), table_words * sizeof(std::uint32_t) * experts,
                             cudaHostAllocMapped),
               "cudaHostAlloc");
    for (int e = 0; e < experts; ++e) {
        std::memcpy(csf_host + stride * e, bank[e].record.data(), moe::kRecordBytes);
        (void)csf::compress_record(moe::kFlashNextShape, csf_host + stride * e, csf_host + stride * e,
                                   csf_tables + table_words * e);
    }
    std::uint8_t* csf_host_device = nullptr;
    std::uint32_t* csf_tables_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&csf_host_device), csf_host, 0), "cudaHostGetDevicePointer");
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&csf_tables_device), csf_tables, 0),
               "cudaHostGetDevicePointer");
    // The same records in shuffled host slots, reached through a host-pointer table (the SSD tier's
    // RAM slots, design §19.3.7 R5): every route must read identical bits through it.
    std::uint8_t* shuffled = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&shuffled), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    std::vector<int> slot_of(experts);
    for (int e = 0; e < experts; ++e) { slot_of[e] = e; }
    std::shuffle(slot_of.begin(), slot_of.end(), rng);
    std::vector<const std::uint8_t*> table(experts);
    for (int e = 0; e < experts; ++e) {
        std::memcpy(shuffled + stride * slot_of[e], bank[e].record.data(), moe::kRecordBytes);
        std::uint8_t* mapped = nullptr;
        cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), shuffled + stride * slot_of[e], 0),
                   "cudaHostGetDevicePointer");
        table[e] = mapped;
    }
    auto* d_table = device_copy(table);
    std::vector<std::int32_t> frames(experts, -1);
    std::vector<std::uint8_t> frame_bytes;
    int resident = 0;
    for (int e = 0; e < experts; e += 3) {
        frames[e] = resident++;
        frame_bytes.insert(frame_bytes.end(), bank[e].record.begin(), bank[e].record.end());
    }
    // Free frames after the resident ones, for landing: slot 1 has none (-1), slot 3 is past the
    // misses when there are few.
    const std::vector<std::int32_t> landing{resident, -1, resident + 1, resident + 2};
    frame_bytes.resize(frame_bytes.size() + 3 * stride, 0);
    auto* d_frame_base = device_copy(frame_bytes);
    auto* d_landing    = device_copy(landing);
    auto* d_landed     = device_copy(std::vector<std::int32_t>(landing.size(), -1));
    auto* d_frames     = device_copy(frames);
    // Streamed records (F2): every second non-resident expert sits in a slot of its own, in reverse
    // order, as a ring the caller filled before the call.
    std::vector<std::int32_t> prefetched(experts, -1);
    std::vector<std::uint8_t> slot_bytes;
    for (int e = experts - 1, slot = 0; e >= 0; --e) {
        if (frames[e] >= 0 || e % 2 != 1) { continue; }
        prefetched[e] = slot++;
        slot_bytes.insert(slot_bytes.end(), bank[e].record.begin(), bank[e].record.end());
    }
    if (slot_bytes.empty()) { slot_bytes.resize(stride, 0); }
    auto* d_prefetched    = device_copy(prefetched);
    auto* d_prefetch_base = device_copy(slot_bytes);
    auto* d_scales     = device_copy(scales);

    // Routing from random FP32 logits.
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(experts + 1) * columns);
    for (auto& v : logits) { v = n(rng); }
    // A gated call wider than 4,096 columns (sparse_wide): every column routes to the first top_k experts, and every
    // eleventh swaps one of them for an expert of a column or two, so the CPU's narrow jobs read columns across the
    // whole call.
    if (sparse_wide) {
        for (int t = 0; t < columns; ++t) {
            float* column = &logits[static_cast<std::size_t>(t) * (experts + 1)];
            for (int s = 0; s < top_k; ++s) { column[s] += 16.0F; }
            if (t % 11 == 0) { column[top_k + (t / 11) % (experts - top_k)] += 32.0F; }
        }
    }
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
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, top_k * columns)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, top_k * columns);
    infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);

    const auto x  = a16 ? fixtures::wide_range_activations(rng, columns) : fixtures::random_activations(rng, columns);
    auto* d_x     = device_copy(x);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(top_k) * columns);
    cuda_check(cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "cudaMemcpy");

    // Expected outputs: column t * k + slot = expert ids[slot, t] applied to x[:, t].
    // Under the two-term narrow route an expert of at most eight columns takes the two-term arithmetic.
    std::vector<int> id_columns(static_cast<std::size_t>(experts), 0);
    for (const std::int32_t id : ids) { ++id_columns[static_cast<std::size_t>(id)]; }
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(moe::kHidden) * top_k * columns);
    for (int t = 0; t < columns; ++t) {
        for (int s = 0; s < top_k; ++s) {
            const int id = ids[static_cast<std::size_t>(t) * top_k + s];
            const bool two_term = a16 && narrow == moe::NarrowA16::kA4Residual &&
                                  id_columns[static_cast<std::size_t>(id)] <= moe::kMaxColumns;
            const auto y = cpu_column(bank[id], &x[static_cast<std::size_t>(t) * moe::kHidden], activation, two_term);
            std::memcpy(&expected[(static_cast<std::size_t>(t) * top_k + s) * moe::kHidden], y.data(),
                        moe::kHidden * sizeof(std::uint16_t));
        }
    }

    const int max_jobs = std::min(experts, top_k * columns);
    std::uint8_t* d_staging = nullptr;
    cuda_check(cudaMalloc(&d_staging, stride * 64), "cudaMalloc");
    void* d_workspace = nullptr;
    cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(infernix::ops::offloaded_moe::kFlashNextShape, max_jobs,
                                                                                    top_k * columns, columns, activation, wide)),
               "cudaMalloc");
    std::uint16_t* d_out = nullptr;
    cuda_check(cudaMalloc(&d_out, expected.size() * sizeof(std::uint16_t)), "cudaMalloc");
    std::vector<moe::CpuMissService::Layer> layers{{.records = host, .record_stride = stride, .scales = scales.data()}};
    moe::CpuMissService service_two(layers, {.workers = 2, .max_jobs = 2, .max_columns = 64, .cpus = {}, .activation = activation, .narrow_a16 = narrow});
    // The CSF bank's services: the CPU reads the compressed records.
    std::vector<moe::CpuMissService::Layer> csf_layers{
        {.records = csf_host, .record_stride = stride, .csf = csf_tables, .scales = scales.data()}};
    moe::CpuMissService service_csf_two(csf_layers, {.workers = 2, .max_jobs = 2, .max_columns = 64, .cpus = {},
                                                     .activation = activation, .narrow_a16 = narrow});
    moe::CpuMissService service_csf_all(csf_layers, {.workers = 6, .max_jobs = moe::kMaxCpuJobs, .max_columns = 64,
                                                     .pcie_divisor = 0, .cpus = {}, .activation = activation,
                                                     .narrow_a16 = narrow});
    moe::CpuMissService service_eight(layers, {.workers = 4, .max_jobs = 8, .max_columns = 64, .cpus = {}, .activation = activation, .narrow_a16 = narrow});
    // The largest cap with every miss offered to the CPU, and a cap whose jobs are limited to two columns.
    moe::CpuMissService service_all(layers, {.workers = 6, .max_jobs = moe::kMaxCpuJobs, .max_columns = 64,
                                             .pcie_divisor = 0, .cpus = {}, .activation = activation, .narrow_a16 = narrow});
    moe::CpuMissService service_narrow(layers, {.workers = 6, .max_jobs = 24, .max_columns = 64, .pcie_divisor = 2,
                                                .max_job_columns = 2, .cpus = {}, .activation = activation, .narrow_a16 = narrow});
    // A GGUF import's decode split: one-column calls keep every miss on the link (d = 1), wider calls d = 2.
    moe::CpuMissService service_one(layers, {.workers = 6, .max_jobs = 16, .max_columns = 64, .pcie_divisor = 2,
                                             .one_column_divisor = 1, .cpus = {}, .activation = activation, .narrow_a16 = narrow});
    // Strata's link share (INFERNIX_TMP_LINK_SHARE): the link keeps (M * 77) >> 8 (0.30) of the misses
    // in place of M / 2, and one-column calls with their divisor keep theirs.
    moe::CpuMissService service_share(layers, {.workers = 6, .max_jobs = 24, .max_columns = 64, .pcie_divisor = 2,
                                               .pcie_share = 77, .cpus = {}, .activation = activation,
                                               .narrow_a16 = narrow});
    moe::CpuMissService service_share_one(layers, {.workers = 6, .max_jobs = 24, .max_columns = 64, .pcie_divisor = 2,
                                                   .one_column_divisor = 1, .pcie_share = 77, .cpus = {},
                                                   .activation = activation, .narrow_a16 = narrow});
    // Prefill CPU assist (P7): calls of at least 9 columns take up to 256 CPU-served misses.
    moe::CpuMissService service_assist(layers, {.workers = 6, .max_jobs = 8, .max_columns = 255, .pcie_divisor = 4,
                                                .wide_from = 9, .wide_jobs = moe::kMaxCpuJobs, .cpus = {}, .activation = activation, .narrow_a16 = narrow});
    // The same with the assisted calls' own link share (MoeCpuChannel::assist_share: 153/256 on the link), and with
    // a share ramp (77/256 up to 32 columns, rising to 230/256 at 255: 64 columns keep 98/256, 96 columns 120/256).
    moe::CpuMissService service_assist_share(layers, {.workers = 6, .max_jobs = 8, .max_columns = 255, .pcie_divisor = 4,
                                                      .wide_from = 9, .wide_jobs = moe::kMaxCpuJobs, .assist_share = 153,
                                                      .cpus = {}, .activation = activation, .narrow_a16 = narrow});
    moe::CpuMissService service_assist_ramp(layers, {.workers = 6, .max_jobs = 8, .max_columns = 255, .pcie_divisor = 4,
                                                     .wide_from = 9, .wide_jobs = moe::kMaxCpuJobs, .assist_share = 77,
                                                     .assist_share_wide = 230, .assist_ramp_from = 32, .cpus = {},
                                                     .activation = activation, .narrow_a16 = narrow});
    // FP4-Local's 16-bit route (Flash-Next design §19.3.50): calls assisted to 575 columns with the Program's ramp, 77/256
    // up to 64 columns rising to 149/256 at 575 (a 512-column call keeps 140/256 on the link).
    moe::CpuMissService service_assist_wide(layers, {.workers = 6, .max_jobs = 8, .max_columns = 575, .pcie_divisor = 4,
                                                     .wide_from = 9, .wide_jobs = moe::kMaxCpuJobs, .assist_share = 77,
                                                     .assist_share_wide = 149, .assist_ramp_from = 64, .cpus = {},
                                                     .activation = activation, .narrow_a16 = narrow});
    // A prefill call's CPU share (design §19.3.12): calls up to a chunk of 4,096 columns (or this call's width past it),
    // every narrow miss offered (no PCIe share), up to every expert of the layer.
    moe::CpuMissService service_wide(layers, {.workers = 6, .max_jobs = 8,
                                              .max_columns = std::max(columns, moe::kMaxCpuCallColumns),
                                              .pcie_divisor = 0, .wide_from = 256, .wide_jobs = moe::kMaxCpuJobs,
                                              .cpus = {}, .activation = activation, .narrow_a16 = narrow});
    // SSD tier (design §19.3.7): services that read SSD-only records through a provider.
    CopiedRecords copied;
    copied.bank   = host;
    copied.stride = stride;
    moe::CpuMissService service_ssd_all(layers, {.workers = 6, .max_jobs = moe::kMaxCpuJobs, .max_columns = 64,
                                                 .pcie_divisor = 0, .cpus = {}, .activation = activation, .narrow_a16 = narrow, .records = &copied});
    moe::CpuMissService service_ssd8(layers, {.workers = 4, .max_jobs = 8, .max_columns = 64, .cpus = {}, .activation = activation, .narrow_a16 = narrow,
                                              .records = &copied});
    // The same for the tier's CSF slots: tiered requests carry tagged records, the provider's are expanded.
    moe::CpuMissService service_tier_two(layers, {.workers = 2, .max_jobs = 2, .max_columns = 64, .cpus = {},
                                                  .activation = activation, .narrow_a16 = narrow, .records = &copied,
                                                  .tier_csf_pitch = stride});
    moe::CpuMissService service_tier_ssd8(layers, {.workers = 4, .max_jobs = 8, .max_columns = 64, .cpus = {},
                                                   .activation = activation, .narrow_a16 = narrow, .records = &copied,
                                                   .tier_csf_pitch = stride});
    // The CPU's share of the misses (design §19.3.5 S3): want = min(cap, M - kept) of the misses with
    // at most max_job_columns columns, so the number served is min(want, eligible misses). The link
    // keeps M / one_column_divisor in a one-column call (when set), else (M * share) >> 8 in an assisted
    // call (assist_share, moving linearly from assist_ramp_from columns to assist_share_wide at max_columns),
    // else (M * pcie_share) >> 8 with a share, else M / pcie_divisor (none for 0).
    const auto kept_of = [&](const auto& channel, int misses) {
        if (columns == 1 && channel.one_column_divisor > 0) { return misses / channel.one_column_divisor; }
        if (channel.assist_share > 0 && channel.wide_from > 0 && columns >= channel.wide_from) {
            int share = channel.assist_share;
            if (channel.assist_ramp_from > 0 && columns > channel.assist_ramp_from) {
                share += (channel.assist_share_wide - channel.assist_share) *
                         (std::min(columns, channel.max_columns) - channel.assist_ramp_from) /
                         (channel.max_columns - channel.assist_ramp_from);
            }
            return (misses * share) >> 8;
        }
        if (channel.pcie_share > 0) { return (misses * channel.pcie_share) >> 8; }
        return channel.pcie_divisor > 0 ? misses / channel.pcie_divisor : 0;
    };
    std::vector<int> expert_columns(experts, 0);
    for (const std::int32_t id : ids) { ++expert_columns[id]; }
    // SSD-only experts have no host record in the table. Narrow set: every third non-resident
    // expert of at most kMaxCpuColumns columns (CPU jobs can take every one). Full set: every third
    // non-resident expert, wide ones too (only the fetch channel can serve those).
    std::vector<std::uint8_t> ssd_narrow(experts, 0), ssd_full(experts, 0);
    std::vector<const std::uint8_t*> narrow_table = table, full_table = table;
    for (int e = 0; e < experts; ++e) {
        if (frames[e] >= 0 || e % 3 != 1) { continue; }
        ssd_full[e]   = 1;
        full_table[e] = nullptr;
        if (expert_columns[e] >= 1 && expert_columns[e] <= moe::kMaxCpuColumns) {
            ssd_narrow[e]   = 1;
            narrow_table[e] = nullptr;
        }
    }
    auto* d_narrow_table = device_copy(narrow_table);
    auto* d_full_table   = device_copy(full_table);
    // The SSD tier's CSF slots (MoeExpertSource::host_csf_pitch; HostExpertTier::Options::csf): the shuffled slots'
    // records compressed in place with their tables in the slots' tails (csf::compress_slot), every fourth left
    // expanded, the compressed ones' table entries tagged (csf::kTag); and with the full set's SSD-only experts.
    std::uint8_t* tier_slots = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&tier_slots), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    std::vector<const std::uint8_t*> tier_table(experts), tier_full_table(experts);
    int tier_compressed = 0;
    for (int e = 0; e < experts; ++e) {
        std::uint8_t* slot = tier_slots + stride * slot_of[e];
        std::memcpy(slot, bank[e].record.data(), moe::kRecordBytes);
        const bool compressed = e % 4 != 2 && csf::compress_slot(moe::kFlashNextShape, slot, stride);
        tier_compressed += compressed ? 1 : 0;
        std::uint8_t* mapped = nullptr;
        cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), slot, 0), "cudaHostGetDevicePointer");
        tier_table[e]      = compressed ? csf::tag(mapped) : mapped;
        tier_full_table[e] = full_table[e] == nullptr ? nullptr : tier_table[e];
    }
    check(tier_compressed > experts / 2, "tier CSF: most slots compress");
    auto* d_tier_table      = device_copy(tier_table);
    auto* d_tier_full_table = device_copy(tier_full_table);
    Responder responder(host, stride);
    // The overlap route (prefill passes staged on a side stream) and its five events.
    cudaStream_t overlap_stream = nullptr;
    cudaEvent_t overlap_events[5] = {};
    cuda_check(cudaStreamCreateWithFlags(&overlap_stream, cudaStreamNonBlocking), "cudaStreamCreate");
    for (auto& event : overlap_events) { cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "event"); }
    std::uint32_t* error_host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&error_host), 64, cudaHostAllocMapped), "cudaHostAlloc");
    std::uint32_t* error_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&error_device), error_host, 0), "cudaHostGetDevicePointer");
    // A streamed record counts as resident: the CPU takes only misses the stream left out. With SSD-only
    // experts (`ssd`), the eligible ones are taken first up to the cap; the divisor rule then applies to
    // the host-memory misses.
    const auto expected_cpu_jobs = [&](const moe::CpuMissService& service, bool streamed,
                                       const std::vector<std::uint8_t>* ssd) {
        const auto channel = service.channel(0);
        if (columns > channel.max_columns) { return 0; } // a call this wide takes no CPU-served misses
        int misses = 0, eligible = 0, ssd_misses = 0;
        for (int e = 0; e < experts; ++e) {
            if (expert_columns[e] == 0 || frames[e] >= 0 || (streamed && prefetched[e] >= 0)) { continue; }
            if (ssd != nullptr && (*ssd)[e] != 0) {
                ssd_misses += expert_columns[e] <= channel.max_job_columns ? 1 : 0;
                continue;
            }
            ++misses;
            eligible += expert_columns[e] <= channel.max_job_columns ? 1 : 0;
        }
        const int cap  = channel.wide_from > 0 && columns >= channel.wide_from ? channel.wide_jobs : channel.max_jobs;
        const int take = std::min(cap, ssd_misses);
        const int want = std::min(cap - take, misses - kept_of(channel, misses));
        return take + std::min(want, eligible);
    };
    // SSD-only experts no CPU job takes (no service, a call wider than its columns, or past
    // its cap): without a fetch channel nothing can serve them, so the call must set its error word.
    // `ssd` is the body's set: the narrow one for its configs, or the full one (wide experts too) for
    // a call with no service and no fetch channel; only routed experts reach the stage.
    const auto ssd_unserved = [&](const moe::CpuMissService* service, const std::vector<std::uint8_t>& ssd) {
        int ssd_misses = 0;
        for (int e = 0; e < experts; ++e) { ssd_misses += ssd[e] != 0 && expert_columns[e] > 0 ? 1 : 0; }
        if (service == nullptr || columns > service->channel(0).max_columns) { return ssd_misses; }
        const auto channel = service->channel(0);
        const int cap = channel.wide_from > 0 && columns >= channel.wide_from ? channel.wide_jobs : channel.max_jobs;
        return std::max(0, ssd_misses - cap);
    };
    struct Config {
        int slots;
        const moe::CpuMissService* service;
        bool fork = false;
        bool land = false;
        bool streamed = false;
        bool table    = false;
        int ssd       = 0;     // the table leaves SSD-only experts without a host record: 1 narrow set, 2 full set
        Responder::Mode fetch = Responder::Mode::kAnswer;
        bool fetched  = false; // the fetch channel serves SSD-only experts no CPU job takes
        bool overlap  = false; // passes staged on the overlap stream
        // Calls after the service idles: 1: 60 ms (its short waits); 2: 60 ms with wake() before each; 3: 1.2 s (past
        // one second of quiet: its long waits); 4: 1.2 s with wake() before each.
        int idle      = 0;
        bool split    = false; // a forked call's misses staged in two launches (MoeExpertSource::split_stream)
        bool csf      = false; // the bank's CSF records (MoeExpertSource::host_csf), expanded as they are staged
        bool tier_csf = false; // with table: the tier's CSF slots (tagged entries, MoeExpertSource::host_csf_pitch)
        bool stall    = false; // a zero down-wait bound (MoeExpertSource::down_ready_timeout_ns; candidates ZF-01)
        // With a silent fetch host: a 1 ns heartbeat bound, so its silence and its answer bound have both passed at the
        // first look, as after seconds in which the GPU did not run (shared with other processes).
        bool instant  = false;
    };
    // Which misses the CPU takes (design §19.3.5 S3): the SSD-only ones first (`ssd`: only the CPU or a fetch can
    // serve them), up to the cap, then want = min(cap - taken, M - M / divisor) of the M host-memory misses; each
    // the fewest-column ones first, in job order within a width, of those with at most max_job_columns columns.
    const auto cpu_selection = [&](const moe::CpuMissService* service, const std::vector<std::int32_t>& jobs,
                                   bool streamed, const std::vector<std::uint8_t>* ssd) {
        std::vector<std::uint8_t> chosen(experts, 0);
        if (service == nullptr || columns > service->channel(0).max_columns) { return chosen; }
        const auto channel  = service->channel(0);
        const auto miss     = [&](std::int32_t e) { return frames[e] < 0 && !(streamed && prefetched[e] >= 0); };
        const auto ssd_only = [&](std::int32_t e) { return ssd != nullptr && (*ssd)[e] != 0; };
        int misses = 0;
        for (const std::int32_t e : jobs) { misses += miss(e) && !ssd_only(e) ? 1 : 0; }
        const int cap = channel.wide_from > 0 && columns >= channel.wide_from ? channel.wide_jobs : channel.max_jobs;
        int n = 0;
        const auto take = [&](bool from_ssd, int want) {
            for (int width = 1; width <= channel.max_job_columns && n < want; ++width) {
                for (const std::int32_t e : jobs) {
                    if (n < want && miss(e) && ssd_only(e) == from_ssd && expert_columns[e] == width) {
                        chosen[e] = 1;
                        ++n;
                    }
                }
            }
        };
        take(true, cap);
        take(false, n + std::min(cap - n, misses - kept_of(channel, misses)));
        return chosen;
    };
    // Outputs with the CPU engine's bits: every W4A16 output on the exact wide route (and a wide call's narrow jobs
    // under the A4 residual wide routes, whose wide jobs take A4 terms), and the W4A4 narrow route's (design §8.5): an
    // expert with at most eight columns, or one whose gate and up projections keep separate input scales (the
    // fixture's every third expert, unless shared_input).
    const bool a16_exact_wide = a16 && wide == moe::WideA16::kExact;
    std::vector<std::uint8_t> exact_outputs(static_cast<std::size_t>(top_k) * columns);
    for (std::size_t i = 0; i < exact_outputs.size(); ++i) {
        exact_outputs[i] = a16_exact_wide || expert_columns[ids[i]] <= moe::kMaxCpuColumns ||
                           (!a16 && !shared_input && ids[i] % 3 == 0);
    }
    std::vector<std::uint16_t> placed;
    // The fork stream and its events, for the one-pass decode/verification route.
    cudaStream_t fork_stream = nullptr, split_stream = nullptr;
    cudaEvent_t fork_events[2] = {}, split_events[2] = {};
    cuda_check(cudaStreamCreateWithFlags(&fork_stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cuda_check(cudaStreamCreateWithFlags(&split_stream, cudaStreamNonBlocking), "cudaStreamCreate");
    for (auto& event : fork_events) { cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "event"); }
    for (auto& event : split_events) { cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "event"); }
    double gpu_idle_extra = 0.0; // what 60 ms of idle adds to a call without the CPU service (the GPU's own wake-up)
    if (sparse_wide) {
        check(columns > moe::kMaxCpuCallColumns && expected_cpu_jobs(service_wide, false, nullptr) >= 64,
              "a wide gated call gives the CPU narrow jobs");
    }
    for (const Config config : {Config{0, nullptr}, Config{1, nullptr}, Config{3, nullptr}, Config{64, nullptr},
                                Config{3, &service_two}, Config{64, &service_eight}, Config{0, &service_eight},
                                Config{64, nullptr, true}, Config{64, &service_two, true}, Config{3, nullptr, true},
                                Config{3, &service_all}, Config{64, &service_all, true}, Config{64, &service_narrow},
                                Config{64, &service_narrow, true}, Config{64, &service_one}, Config{64, &service_one, true},
                                Config{64, &service_share}, Config{64, &service_share, true}, Config{3, &service_share},
                                Config{64, &service_share_one}, Config{64, &service_share_one, true},
                                Config{64, nullptr, true, true},
                                Config{64, &service_narrow, true, true}, Config{3, nullptr, false, true},
                                Config{64, &service_assist}, Config{3, &service_assist}, Config{0, &service_assist},
                                Config{64, &service_assist, true}, Config{64, &service_assist_share},
                                Config{3, &service_assist_share}, Config{64, &service_assist_ramp},
                                Config{3, &service_assist_ramp}, Config{64, &service_assist_wide},
                                Config{3, &service_assist_wide}, Config{0, nullptr, false, false, true},
                                Config{3, nullptr, false, false, true}, Config{64, nullptr, false, false, true},
                                Config{64, nullptr, true, false, true}, Config{64, &service_wide},
                                Config{0, &service_wide}, Config{64, &service_wide, false, false, true},
                                Config{0, nullptr, false, false, false, true},
                                Config{3, nullptr, false, false, false, true}, Config{64, nullptr, true, false, false, true},
                                Config{64, &service_two, true, false, false, true}, Config{3, &service_all, false, false, false, true},
                                Config{64, &service_assist, false, false, false, true},
                                Config{3, &service_ssd_all, false, false, false, true, true},
                                Config{64, &service_ssd_all, true, false, false, true, true},
                                Config{0, &service_ssd_all, false, false, false, true, true},
                                Config{3, &service_ssd8, false, false, false, true, true},
                                Config{64, &service_ssd8, true, false, false, true, true},
                                Config{3, nullptr, false, false, false, true, true},
                                // The full SSD-only set (wide experts too) with no fetch channel, read zero-copy
                                // as the streamed whole-layer route does: nothing serves them, so the stage sets
                                // its error word and leaves their records null, which the wide passes skip (a
                                // staged call gives every miss a slot, so only zero-copy reaches a null record).
                                Config{.slots = 0, .service = nullptr, .table = true, .ssd = 2},
                                // Fetch channel: serial passes, overlap, fork, landing, with CPU jobs, failures.
                                Config{.slots = 3, .service = nullptr, .table = true, .ssd = 2, .fetched = true},
                                Config{.slots = 1, .service = nullptr, .table = true, .ssd = 2, .fetched = true},
                                Config{.slots = 16, .service = nullptr, .table = true, .ssd = 2, .fetched = true,
                                       .overlap = true},
                                Config{.slots = 64, .service = nullptr, .fork = true, .table = true, .ssd = 2,
                                       .fetched = true},
                                Config{.slots = 64, .service = nullptr, .fork = true, .land = true, .table = true,
                                       .ssd = 2, .fetched = true},
                                Config{.slots = 3, .service = &service_ssd8, .table = true, .ssd = 2, .fetched = true},
                                Config{.slots = 64, .service = &service_ssd8, .fork = true, .table = true, .ssd = 2,
                                       .fetched = true},
                                Config{.slots = 16, .service = &service_ssd_all, .table = true, .ssd = 2,
                                       .fetched = true, .overlap = true},
                                Config{.slots = 3, .service = nullptr, .table = true, .ssd = 2,
                                       .fetch = Responder::Mode::kFail, .fetched = true},
                                Config{.slots = 3, .service = nullptr, .table = true, .ssd = 2,
                                       .fetch = Responder::Mode::kSilent, .fetched = true},
                                // The silent host past both of its bounds at once is reported silent, never stalled:
                                // only the CTA polling the host judges the answer bound, after its poll.
                                Config{.slots = 3, .service = nullptr, .table = true, .ssd = 2,
                                       .fetch = Responder::Mode::kSilent, .fetched = true, .instant = true},
                                Config{.slots = 3, .service = nullptr, .table = true, .ssd = 2,
                                       .fetch = Responder::Mode::kStalled, .fetched = true},
                                // Split staging (forked calls): alone, with CPU jobs, with landings, with
                                // a host table, with fetched records (copied by both launches, consumed
                                // after the second), with fetched records and CPU jobs (the fused route
                                // kernel's fetch plan).
                                Config{.slots = 64, .service = nullptr, .fork = true, .split = true},
                                Config{.slots = 64, .service = &service_two, .fork = true, .split = true},
                                Config{.slots = 64, .service = &service_narrow, .fork = true, .land = true,
                                       .split = true},
                                Config{.slots = 64, .service = &service_ssd8, .fork = true, .table = true, .ssd = 1,
                                       .split = true},
                                Config{.slots = 64, .service = nullptr, .fork = true, .table = true, .ssd = 2,
                                       .fetched = true, .split = true},
                                Config{.slots = 64, .service = &service_ssd8, .fork = true, .land = true, .table = true,
                                       .ssd = 2, .fetched = true, .split = true},
                                // CSF host records: serial passes (one slot, three, all), the fork, landings, the
                                // split launches, the overlap passes, streamed records and CPU jobs on them.
                                Config{.slots = 1, .service = nullptr, .csf = true},
                                Config{.slots = 3, .service = nullptr, .csf = true},
                                Config{.slots = 64, .service = nullptr, .csf = true},
                                Config{.slots = 64, .service = nullptr, .fork = true, .csf = true},
                                Config{.slots = 64, .service = &service_csf_two, .fork = true, .land = true, .csf = true},
                                Config{.slots = 64, .service = nullptr, .fork = true, .split = true, .csf = true},
                                Config{.slots = 64, .service = &service_csf_two, .fork = true, .land = true,
                                       .split = true, .csf = true},
                                Config{.slots = 16, .service = nullptr, .overlap = true, .csf = true},
                                Config{.slots = 64, .service = nullptr, .streamed = true, .csf = true},
                                Config{.slots = 3, .service = &service_csf_all, .csf = true},
                                Config{.slots = 64, .service = &service_csf_all, .fork = true, .csf = true},
                                // The tier's CSF slots beside expanded ones: serial passes, the fork with landings,
                                // the split launches, the overlap passes, CPU jobs on tagged records, fetched SSD-only
                                // records (expanded) with CPU jobs.
                                Config{.slots = 1, .service = nullptr, .table = true, .tier_csf = true},
                                Config{.slots = 3, .service = nullptr, .table = true, .tier_csf = true},
                                Config{.slots = 64, .service = nullptr, .fork = true, .land = true, .table = true,
                                       .tier_csf = true},
                                Config{.slots = 64, .service = nullptr, .fork = true, .table = true, .split = true,
                                       .tier_csf = true},
                                Config{.slots = 16, .service = nullptr, .table = true, .overlap = true, .tier_csf = true},
                                Config{.slots = 3, .service = &service_tier_two, .table = true, .tier_csf = true},
                                Config{.slots = 64, .service = &service_tier_two, .fork = true, .table = true,
                                       .tier_csf = true},
                                Config{.slots = 3, .service = nullptr, .table = true, .ssd = 2, .fetched = true,
                                       .tier_csf = true},
                                Config{.slots = 64, .service = &service_tier_ssd8, .fork = true, .table = true, .ssd = 2,
                                       .fetched = true, .tier_csf = true},
                                Config{.slots = 16, .service = &service_tier_ssd8, .table = true, .ssd = 2,
                                       .fetched = true, .overlap = true, .tier_csf = true},
                                // A zero bound on the narrow down passes' wait for their own job's h: the
                                // failure path (kErrorDownStalled) that only a defect reaches in use.
                                Config{.slots = 64, .service = nullptr, .stall = true},
                                // An idle service answers its first request promptly (Windows: no 15.6 ms
                                // timer-tick sleep): through its short idle wait, and at once after wake().
                                // The first call, without the service, measures the GPU's own idle cost.
                                Config{.slots = 64, .service = nullptr, .idle = 1},
                                Config{.slots = 64, .service = &service_eight, .idle = 1},
                                Config{.slots = 64, .service = &service_eight, .idle = 2},
                                // The same after more than a second of quiet (the service's long waits, PR #69),
                                // against the GPU's own cost after that long (its clocks fall too).
                                Config{.slots = 64, .service = nullptr, .idle = 3},
                                Config{.slots = 64, .service = &service_eight, .idle = 3},
                                Config{.slots = 64, .service = &service_eight, .idle = 4}}) {
        if ((g_idle_checks == IdleChecks::kSkip && config.idle > 0) ||
            (g_idle_checks == IdleChecks::kOnly && config.idle == 0)) {
            continue;
        }
        if (sparse_wide && config.service != &service_wide) { continue; } // only the split's channel takes these widths
        // The long-quiet modes (3, 4: five calls after 1.2 s each) test the service's long waits, which no layer
        // shape changes: they run on each route's decode call (one column). On all 41 shapes they took ~750 s.
        if (config.idle >= 3 && columns != 1) { continue; }
        // The stalled fetch host (each call waits out its answer bound, six heartbeat bounds) tests a bound that no
        // layer shape changes: it runs on the decode calls (one column). On all 41 shapes it added ~250 s.
        if (config.fetch == Responder::Mode::kStalled && columns != 1) { continue; }
        const int slots = config.slots;
        // A fresh dispatch: a fetch call reorders its jobs (fetch-served last).
        infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
        cuda_check(cudaMemset(d_out, 0xFF, expected.size() * sizeof(std::uint16_t)), "cudaMemset");
        cuda_check(cudaMemset(d_staging, 0, stride * 64), "cudaMemset");
        infernix::ops::MoeExpertSource source{.frame_base    = d_frame_base,
                                            .frames        = d_frames,
                                            .host_records  = host_device,
                                            .record_stride = stride,
                                            .scales        = d_scales,
                                            .staging_base  = slots > 0 ? d_staging : nullptr,
                                            .staging_slots = slots,
                                            .cpu = config.service != nullptr ? config.service->channel(0)
                                                                             : infernix::ops::MoeCpuChannel{}};
        source.activation           = activation;
        source.narrow_a16           = narrow;
        source.wide_a16             = wide;
        source.a4_shared_input      = !a16 && shared_input;
        source.heartbeat_timeout_ns = config.instant ? 1
                                      : config.fetch == Responder::Mode::kSilent || config.fetch == Responder::Mode::kStalled
                                          ? kSilentHeartbeatTimeoutNs
                                          : kTestHeartbeatTimeoutNs;
        if (config.service != nullptr) {
            // The CPU wait warms these into L2 while the host works; no output may change.
            source.l2_warm.ptr[0]   = d_frame_base;
            source.l2_warm.bytes[0] = frame_bytes.size();
            source.l2_warm.ptr[1]   = d_x;
            source.l2_warm.bytes[1] = x.size() * sizeof(std::uint16_t);
        }
        if (config.fork) {
            source.fork_stream    = fork_stream;
            source.fork_events[0] = fork_events[0];
            source.fork_events[1] = fork_events[1];
        }
        if (config.split) {
            source.split_stream    = split_stream;
            source.split_events[0] = split_events[0];
            source.split_events[1] = split_events[1];
        }
        if (config.land) {
            source.landing       = d_landing;
            source.landed        = d_landed;
            source.landing_slots = static_cast<std::int32_t>(landing.size());
            cuda_check(cudaMemcpy(d_landed, std::vector<std::int32_t>(landing.size(), -1).data(),
                                  landing.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice), "cudaMemcpy");
        }
        if (config.streamed) {
            source.prefetched    = d_prefetched;
            source.prefetch_base = d_prefetch_base;
        }
        if (config.table) {
            source.host_records = nullptr; // only the table may be read
            source.host_table   = config.ssd == 1 ? d_narrow_table : config.ssd == 2 ? d_full_table : d_table;
        }
        if (config.overlap) {
            source.overlap_stream = overlap_stream;
            for (int i = 0; i < 5; ++i) { source.overlap_events[i] = overlap_events[i]; }
        }
        if (config.csf) {
            source.host_records = csf_host_device;
            source.host_csf     = csf_tables_device;
        }
        if (config.tier_csf) {
            source.host_table     = config.ssd == 2 ? d_tier_full_table : d_tier_table;
            source.host_csf_pitch = stride;
        }
        constexpr int kFetchLayer = 5; // names the call in its error word
        if (config.fetched) {
            responder.set(config.fetch, 5);
            source.fetch = responder.channel(kFetchLayer);
        }
        const std::uint64_t requests_before = responder.requests();
        *reinterpret_cast<volatile std::uint32_t*>(error_host) = 0;
        source.error = error_device;
        Tensor tx(d_x, DType::BF16, {moe::kHidden, columns});
        Tensor out(d_out, DType::BF16, {moe::kHidden, top_k * columns});
        if (config.stall) {
            // A down CTA that finds its job's h not yet ready gives up at once: the call must end without a trap,
            // with the call's error word naming kErrorDownStalled (layer 0: no CPU or fetch channel), and the next
            // configurations' calls, on the same device, check that it stays usable. Only a captured graph overlaps a
            // down grid with its gate/up grid (an eager launch here ran them one after the other: 0 of 328 calls
            // reached the word), so the call is captured once and replayed (ninferpro's form). Whether a down CTA
            // starts before its job's gate/up CTAs finish is still timing: up to eight replays, and the test requires
            // the word over the whole run (g_down_stalls), not in every layer.
            source.down_ready_timeout_ns = 0;
            cuda_check(cudaDeviceSynchronize(), "the dispatch before the capture"); // a non-blocking stream follows
            cudaStream_t capture_stream = nullptr;
            cuda_check(cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking), "cudaStreamCreate");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cuda_check(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal), "begin capture");
            infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, capture_stream);
            cuda_check(cudaStreamEndCapture(capture_stream, &graph), "end capture");
            cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            std::uint32_t error = 0;
            for (int attempt = 0; attempt < 8 && error == 0; ++attempt) {
                *reinterpret_cast<volatile std::uint32_t*>(error_host) = 0;
                cuda_check(cudaGraphLaunch(exec, capture_stream), "graph launch");
                check(cudaStreamSynchronize(capture_stream) == cudaSuccess,
                      "a zero down-wait bound ends the call without a trap");
                error = *reinterpret_cast<volatile std::uint32_t*>(error_host);
                ++g_stall_calls;
            }
            cuda_check(cudaGraphExecDestroy(exec), "graph exec destroy");
            cuda_check(cudaGraphDestroy(graph), "graph destroy");
            cuda_check(cudaStreamDestroy(capture_stream), "stream destroy");
            std::printf("E=%d T=%d k=%d zero down-wait bound: error word %#x\n", experts, columns, top_k, error);
            if (error != 0) {
                ++g_down_stalls;
                check(error == moe::kErrorDownStalled, "a down pass past its bound sets kErrorDownStalled");
            }
            check_failed_call_waits(tx, dispatch, source, top_k, max_jobs, d_workspace, out, error_host);
            continue;
        }
        if (config.idle > 0) {
            // The time 60 ms of idle adds to a call, against the same call made at once after another. The
            // GPU's own wake-up adds ~0.1 ms without the service. With it, small calls measured +0.3 to +7.3 ms
            // (2026-10-09, median of 5; not yet explained), large ones nothing (the CPU wakes while the GPU
            // works); a timer-tick sleep in the service's idle wait (Windows: 15.6 ms) adds about 8 ms more on
            // average, so the bound is 10 ms beyond the GPU's own, plus 5 % of the call as noise.
            const auto timed = [&] {
                const auto start = std::chrono::steady_clock::now();
                infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
                cuda_check(cudaDeviceSynchronize(), "moe_experts");
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            };
            // Other processes on the machine can stall one measurement (CTest runs this entry alone:
            // beside other GPU tests no bound of a few milliseconds holds); a slow idle wait slows every
            // one. The service check passes when any of six measurements meets the bound; only failing
            // attempts take the extra time. More attempts ride out a passing load, not a lasting one: all
            // three failed (70-230 ms spikes) while another program's conversion and a build ran
            // (2026-11-18), and such a load still fails it.
            bool within = false;
            for (int attempt = 0; attempt < 6 && !within; ++attempt) {
                // Warm until two consecutive calls agree within 10 %: a configuration's first calls may still
                // load kernels or fill frames (a GPU-only E=96 T=10 call took 73-82 ms as its second call and
                // 5 ms after, which made the GPU's own idle cost -71 ms). The busy time is the fastest of three.
                double previous = timed();
                for (int warm = 0; warm < 8; ++warm) {
                    const double now = timed();
                    const bool settled = std::fabs(now - previous) <= 0.1 * std::min(now, previous);
                    previous = now;
                    if (settled) { break; }
                }
                double busy = timed();
                for (int i = 0; i < 2; ++i) { busy = std::min(busy, timed()); }
                std::array<double, 5> extra{};
                const auto quiet = std::chrono::milliseconds(config.idle >= 3 ? 1200 : 60);
                for (double& e : extra) {
                    std::this_thread::sleep_for(quiet);
                    if (config.idle == 2 || config.idle == 4) { config.service->wake(); }
                    e = timed() - busy;
                }
                std::sort(extra.begin(), extra.end());
                std::printf("E=%d T=%d k=%d idle %lld ms %s: call %.2f ms busy, +%.2f ms idle (median of 5, max +%.2f)\n",
                            experts, columns, top_k, static_cast<long long>(quiet.count()),
                            config.service == nullptr                  ? "GPU only"
                            : (config.idle == 2 || config.idle == 4) ? "service after wake()"
                                                                       : "service",
                            busy, extra[2], extra[4]);
                if (config.service == nullptr) {
                    // Idle cannot make a call faster than the busy one: a negative median is a slow busy call.
                    gpu_idle_extra = std::max(0.0, extra[2]);
                    within         = true;
                } else {
                    within = extra[2] - gpu_idle_extra < 10.0 + 0.05 * busy;
                }
            }
            check(within, "an idle CPU miss service adds under 10 ms to a call beyond the GPU's own (median of 5)");
        }
        const std::uint64_t served_before = config.service != nullptr ? config.service->served_experts() : 0;
        // A served call routes again through moe_route_dispatch_plan, which plans the CPU-served misses
        // in its own kernel at decode and verification widths (and otherwise routes as before), so
        // the checks below cover the fused plan.
        bool planned = false;
        if (config.service != nullptr) {
            planned = infernix::ops::moe_route_dispatch_plan(Tensor(d_logits, DType::FP32, {experts + 1, columns}),
                                                             top_k, routing, dispatch, nullptr, tx, source, max_jobs,
                                                             d_workspace, out, nullptr);
        }
        infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr, true, planned);
        cuda_check(cudaDeviceSynchronize(), "moe_experts");
        if (config.service != nullptr) {
            // The service counts after answering, so its count may trail the device by a moment.
            const auto* ssd = config.ssd == 1 ? &ssd_narrow : config.ssd == 2 ? &ssd_full : nullptr;
            const auto want = static_cast<std::uint64_t>(expected_cpu_jobs(*config.service, config.streamed, ssd));
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (config.service->served_experts() - served_before < want && std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
            }
            check(config.service->served_experts() - served_before == want,
                  "the CPU serves min(cap, M - M / divisor) of the eligible misses");
        }
        const std::uint32_t error = *reinterpret_cast<volatile std::uint32_t*>(error_host);
        const int unserved        = config.ssd != 0 && !config.fetched
                                        ? ssd_unserved(config.service, config.ssd == 1 ? ssd_narrow : ssd_full)
                                        : 0;
        if (unserved > 0) {
            // Its outputs are undefined; the word names the layer and the staging code.
            std::printf("E=%d T=%d k=%d staging slots %2d (SSD-only experts), %d unserved: error word %#x\n", experts,
                        columns, top_k, slots, unserved, error);
            check(error == moe::kErrorUnservedRecord, "an SSD-only expert outside the CPU jobs sets the call's error word");
            continue;
        }
        if (config.fetched) {
            // A failing, silent or stalled host acknowledges the request on its own thread, which a loaded machine may
            // run only after the device has failed the call on it (the silent host's 1 s bound): such a call waits
            // for the acknowledgement before reading the request's size.
            if (config.fetch != Responder::Mode::kAnswer && error != 0) {
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                while (responder.requests() == requests_before && std::chrono::steady_clock::now() < until) {
                    std::this_thread::yield();
                }
            }
            // Every fetch-served expert: SSD-only, routed, not taken by a CPU job.
            const bool published = responder.requests() > requests_before;
            const std::uint32_t count = published ? responder.count() : 0;
            if (config.fetch != Responder::Mode::kAnswer) {
                // The wait ends without a trap; the word names the layer and the host's errno, the silence, or the
                // answer bound passed while the host kept beating.
                const std::uint32_t want = config.fetch == Responder::Mode::kFail     ? EIO
                                           : config.fetch == Responder::Mode::kSilent ? moe::kErrorFetchSilent
                                                                                      : moe::kErrorFetchStalled;
                std::printf("E=%d T=%d k=%d staging slots %2d (fetch, %s): %u records requested, error word %#x\n",
                            experts, columns, top_k, slots,
                            config.fetch == Responder::Mode::kFail     ? "failing host"
                            : config.fetch == Responder::Mode::kSilent ? (config.instant ? "silent host, both bounds passed"
                                                                                         : "silent host")
                                                                       : "stalled host",
                            count, error);
                if (count > (config.fetch == Responder::Mode::kFail ? 5U : 0U)) {
                    check(error == (static_cast<std::uint32_t>(kFetchLayer) << 16U | want),
                          "a failed fetch request sets the call's error word (layer << 16 | code)");
                } else {
                    check(error == 0, "a request that fails after its last record (or no request) fails no copy");
                }
                responder.set(Responder::Mode::kAnswer);
                if (error != 0) { continue; }
            } else if (published) {
                // The device consumed every record it was sent (the last pass stores the total).
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                while (responder.consumed() != count && std::chrono::steady_clock::now() < until) { std::this_thread::yield(); }
                std::printf("  fetch: %u records requested, %u consumed\n", count, responder.consumed());
                check(responder.consumed() == count, "the device reports every fetched record consumed");
            }
        }
        check(error == 0, "a call that serves every expert leaves its error word clear");
        std::vector<std::uint16_t> got(expected.size());
        cuda_check(cudaMemcpy(got.data(), d_out, got.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "cudaMemcpy");
        // The first configuration (every miss zero-copy on the GPU) fixes the wide-route outputs.
        if (placed.empty()) { placed = got; }
        long mismatches = 0, moved = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            mismatches += exact_outputs[i / moe::kHidden] && got[i] != expected[i];
            moved += got[i] != placed[i];
        }
        std::printf("E=%d T=%d k=%d staging slots %2d%s%s%s, CPU jobs %d (served %llu): %ld narrow-route outputs "
                    "differ from the CPU engine, %ld outputs from the first placement, of %zu\n",
                    experts, columns, top_k, slots, config.fork ? " (fork)" : "",
                    config.streamed ? " (streamed)" : "",
                    config.fetched ? (config.overlap ? " (host table, SSD-only experts fetched, overlap)"
                                                     : " (host table, SSD-only experts fetched)")
                    : config.ssd != 0 ? " (host table, SSD-only experts)"
                    : config.table    ? " (host table)"
                                      : "",
                    config.service != nullptr ? config.service->channel(0).max_jobs : 0,
                    config.service != nullptr ? static_cast<unsigned long long>(config.service->served_experts()) : 0ULL,
                    mismatches, moved, got.size());
        check(mismatches == 0, "the narrow route equals the CPU engine for every placement and staging pass");
        check(moved == 0, "no placement or staging pass changes an output bit");
        if (columns > moe::kMaxColumns && !config.land && !config.fetched && config.ssd == 0) {
            check_trailing_calls(experts, columns, top_k, d_logits, d_x, dispatch, source, d_workspace, error_host, got);
        }
        if (config.land) {
            // Oracle: the staged misses in job order (resident and CPU-served jobs excluded); landing slot n
            // receives the n-th of them on the forked route, and nothing on the other routes.
            std::int32_t job_count = 0;
            cuda_check(cudaMemcpy(&job_count, dispatch.job_count, sizeof(job_count), cudaMemcpyDeviceToHost), "cudaMemcpy");
            std::vector<std::int32_t> jobs(static_cast<std::size_t>(job_count));
            cuda_check(cudaMemcpy(jobs.data(), dispatch.jobs, jobs.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
                       "cudaMemcpy");
            const auto cpu = cpu_selection(config.service, jobs, config.streamed,
                                           config.ssd == 1 ? &ssd_narrow : config.ssd == 2 ? &ssd_full : nullptr);
            std::vector<std::int32_t> staged;
            for (const std::int32_t e : jobs) {
                if (frames[e] < 0 && !(config.streamed && prefetched[e] >= 0) && cpu[e] == 0) { staged.push_back(e); }
            }
            const bool forked_route = config.fork && max_jobs <= std::min(slots, 512) && columns <= 8;
            std::vector<std::int32_t> landed(landing.size());
            cuda_check(cudaMemcpy(landed.data(), d_landed, landed.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
                       "cudaMemcpy");
            bool ok = true;
            for (std::size_t n = 0; n < landing.size(); ++n) {
                const std::int32_t want = forked_route && landing[n] >= 0 && n < staged.size() ? staged[n] : -1;
                ok = ok && landed[n] == want;
                if (want >= 0) {
                    std::vector<std::uint8_t> bytes(moe::kRecordBytes);
                    cuda_check(cudaMemcpy(bytes.data(), d_frame_base + static_cast<std::size_t>(landing[n]) * stride,
                                          bytes.size(), cudaMemcpyDeviceToHost), "cudaMemcpy");
                    ok = ok && std::memcmp(bytes.data(), bank[want].record.data(), bytes.size()) == 0;
                }
            }
            std::printf("  landing: %zu staged misses, landed %d %d %d %d\n", staged.size(), landed[0], landed[1],
                        landed[2], landed[3]);
            check(ok, "landing frames receive the first staged misses in job order (forked route only)");
            // The next configuration starts from free landing frames again.
            cuda_check(cudaMemset(d_frame_base + static_cast<std::size_t>(resident) * stride, 0, 3 * stride), "cudaMemset");
        }
    }
    // Requests that name what the host does not have (a damaged one): each is answered with an error, and the service goes on.
    if (experts == 12 && g_idle_checks != IdleChecks::kOnly) {
        moe::CpuMissService service(layers, {.workers = 2, .max_jobs = 2, .max_columns = 64, .cpus = {}, .activation = activation,
                                             .narrow_a16 = narrow, .experts = experts});
        const infernix::ops::MoeCpuChannel channel = service.channel(0);
        moe::MissRequest& r                       = *channel.request;
        std::uint32_t sequence                    = 0;
        const auto ask = [&](std::int32_t layer, std::int32_t jobs, std::int32_t expert, std::int32_t column) {
            r.layer = layer, r.jobs = jobs, r.tiered = 0, r.a8 = 0, r.a16 = 0, r.columns = 1;
            for (int j = 0; j < 2; ++j) { r.expert[j] = expert, r.ncols[j] = 1, r.column[j][0] = column; }
            sequence = moe::next_request(sequence, false);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *reinterpret_cast<volatile std::uint32_t*>(&r.sequence) = sequence;
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (*reinterpret_cast<const volatile std::uint32_t*>(channel.done) != sequence) {
                if (std::chrono::steady_clock::now() > until) { return -1; }
                std::this_thread::yield();
            }
            return static_cast<int>(*reinterpret_cast<const volatile std::uint32_t*>(channel.status));
        };
        check(ask(1, 1, 0, 0) == EINVAL && ask(-1, 1, 0, 0) == EINVAL, "a layer the service does not have");
        check(ask(0, 3, 0, 0) == EINVAL && ask(0, -1, 0, 0) == EINVAL, "more jobs than the service takes");
        check(ask(0, 1, experts, 0) == EINVAL && ask(0, 1, -1, 0) == EINVAL, "an expert the layer does not have");
        check(ask(0, 1, 0, moe::kMaxCpuXColumns) == EINVAL && ask(0, 1, 0, -1) == EINVAL, "an x column past the request's");
        check(ask(0, 1, 0, 0) == 0 && ask(0, 2, experts - 1, 0) == 0 && service.failure().empty(), "the service serves on");
    }
    // Two experts read from the SSD, the first of which lands only once the second one's outputs stand: the service computes what is here.
    if (experts == 12 && g_idle_checks != IdleChecks::kOnly) {
        struct Slow final : moe::RecordProvider {
            const std::uint8_t* bank = nullptr;
            std::uint64_t stride     = 0;
            std::atomic<bool> first_here{false}, waited{false};
            std::uint32_t demand(int, int expert) noexcept override { return static_cast<std::uint32_t>(expert); }
            bool landed(std::uint32_t ticket) const noexcept override { return ticket != 0 || first_here.load(); }
            const std::uint8_t* wait(std::uint32_t ticket, std::uint32_t& status) noexcept override {
                status = 0;
                if (!landed(ticket)) { waited = true; }
                return bank + ticket * stride;
            }
            void done(std::uint32_t) noexcept override {}
        } reads;
        reads.bank   = host;
        reads.stride = stride;
        moe::CpuMissService service({{.records = nullptr, .record_stride = stride, .scales = scales.data()}},
                                    {.workers = 2, .max_jobs = 2, .max_columns = 64, .cpus = {}, .activation = activation, .narrow_a16 = narrow, .records = &reads});
        const infernix::ops::MoeCpuChannel channel = service.channel(0);
        const std::size_t column                  = moe::kHidden;
        for (std::size_t i = 0; i < column; ++i) { channel.x[i] = static_cast<std::uint16_t>(0x3f00U | (i * 37U % 128U) | (i % 3U == 0 ? 0x8000U : 0U)); }
        auto* const y = const_cast<std::uint16_t*>(channel.y);
        std::fill_n(y, 2 * moe::kMaxCpuColumns * column, std::uint16_t{0x7fc0}); // no output is a NaN
        moe::MissRequest& r = *channel.request;
        r.layer = 0, r.jobs = 2, r.tiered = 1, r.a8 = 0, r.a16 = 0, r.columns = 1;
        for (int j = 0; j < 2; ++j) { r.expert[j] = j, r.ncols[j] = 1, r.column[j][0] = 0, r.record[j] = 0; }
        const std::uint32_t sequence = moe::next_request(0, false);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *reinterpret_cast<volatile std::uint32_t*>(&r.sequence) = sequence;
        const auto written = [&](int job) {
            const volatile std::uint16_t* out = y + static_cast<std::size_t>(job) * moe::kMaxCpuColumns * column;
            for (std::size_t i = 0; i < column; ++i) {
                if (out[i] == 0x7fc0) { return false; }
            }
            return true;
        };
        const auto until = [](const auto& there) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!there() && std::chrono::steady_clock::now() < end) { std::this_thread::yield(); }
            return there();
        };
        const bool second = until([&] { return written(1); });
        reads.first_here  = true;
        const bool all    = until([&] { return *reinterpret_cast<const volatile std::uint32_t*>(channel.done) == sequence; });
        check(second && !reads.waited, "an expert whose record is here waited for a slower read");
        check(all && written(0) && written(1) && *channel.status == 0, "both experts read from the SSD are computed");
    }
    enum class Beat { kStill, kNone, kBeating, kFailed };
    for (const Beat beat : {Beat::kStill, Beat::kNone, Beat::kBeating, Beat::kFailed}) {
        if (experts != 12 || g_idle_checks == IdleChecks::kOnly) { break; }
        const bool heartbeat = beat != Beat::kNone;
        // A CPU channel whose host never answers and whose heartbeat stands still (or which has none:
        // then the wait is bounded at 2 s, or which keeps beating: then the answer bound ends it): the
        // wait gives up and reports it in the error word instead of trapping, and the device stays usable.
        const auto mapped = [](std::size_t bytes) {
            void* p = nullptr;
            cuda_check(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
            std::memset(p, 0, bytes);
            return p;
        };
        auto* request = static_cast<moe::MissRequest*>(mapped(sizeof(moe::MissRequest)));
        auto* cx      = static_cast<std::uint16_t*>(mapped(sizeof(std::uint16_t) * moe::kHidden * moe::kMaxCpuXColumns));
        auto* cy      = static_cast<std::uint16_t*>(mapped(sizeof(std::uint16_t) * moe::kHidden * 8 * moe::kMaxCpuColumns));
        auto* words   = static_cast<std::uint32_t*>(mapped(64));
        std::uint32_t* sequence = nullptr;
        cuda_check(cudaMalloc(&sequence, sizeof(std::uint32_t)), "cudaMalloc");
        cuda_check(cudaMemset(sequence, 0, sizeof(std::uint32_t)), "cudaMemset");
        infernix::ops::MoeExpertSource source{.frame_base    = d_frame_base,
                                            .frames        = d_frames,
                                            .host_records  = host_device,
                                            .record_stride = stride,
                                            .scales        = d_scales,
                                            .staging_base  = d_staging,
                                            .staging_slots = 3};
        source.activation           = activation;
        source.heartbeat_timeout_ns = kSilentHeartbeatTimeoutNs;
        source.cpu = {.request = request, .x = cx, .y = cy, .done = words, .status = words + 1,
                      .heartbeat = heartbeat ? words + 2 : nullptr, .sequence = sequence, .layer = 7, .max_jobs = 8,
                      .max_columns = 64};
        // A call that has failed elsewhere: its error stands before the wait begins, and ends it.
        constexpr std::uint32_t kEarlier = 3U << 16U | moe::kErrorDownStalled;
        *reinterpret_cast<volatile std::uint32_t*>(error_host) = beat == Beat::kFailed ? kEarlier : 0U;
        source.error = error_device;
        // The beating host: a thread that advances the heartbeat word and never answers.
        std::atomic<bool> beating{beat == Beat::kBeating};
        std::thread beater([&] {
            for (std::uint32_t n = 1; beating.load(); ++n) {
                *reinterpret_cast<volatile std::uint32_t*>(words + 2) = n;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        Tensor tx(d_x, DType::BF16, {moe::kHidden, columns});
        Tensor out(d_out, DType::BF16, {moe::kHidden, top_k * columns});
        const auto start = std::chrono::steady_clock::now();
        infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
        const cudaError_t status = cudaDeviceSynchronize();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        beating.store(false);
        beater.join();
        const std::uint32_t error = *reinterpret_cast<volatile std::uint32_t*>(error_host);
        std::printf("silent CPU host (%s heartbeat): %s after %.2f s, error word %#x\n",
                    beat == Beat::kStill ? "a still" : beat == Beat::kNone ? "no" : beat == Beat::kFailed ? "after an error, a still" : "a beating",
                    cudaGetErrorString(status), seconds, error);
        const std::uint32_t want = beat == Beat::kBeating ? moe::kErrorHostStalled : moe::kErrorHostSilent;
        if (beat == Beat::kFailed) {
            check(status == cudaSuccess && error == kEarlier, "a failed call's error is kept");
            check(seconds < 0.5 * static_cast<double>(kSilentHeartbeatTimeoutNs) * 1e-9, "a failed call waited for its CPU answer");
        } else {
            check(status == cudaSuccess && error == (7U << 16U | want),
                  "a silent or stalled CPU host fails the call through its error word, without a trap");
        }
        cuda_check(cudaMemset(d_out, 0, 16), "a device that is still usable");
        cudaFree(sequence);
        cudaFreeHost(words);
        cudaFreeHost(cy);
        cudaFreeHost(cx);
        cudaFreeHost(request);
    }
    for (auto event : fork_events) { cudaEventDestroy(event); }
    for (auto event : split_events) { cudaEventDestroy(event); }
    cudaStreamDestroy(fork_stream);
    cudaStreamDestroy(split_stream);
    for (auto event : overlap_events) { cudaEventDestroy(event); }
    cudaStreamDestroy(overlap_stream);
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
    cudaFree(d_prefetch_base);
    cudaFree(d_table);
    cudaFree(d_narrow_table);
    cudaFree(d_full_table);
    cudaFree(d_tier_table);
    cudaFree(d_tier_full_table);
    cudaFreeHost(tier_slots);
    cudaFreeHost(error_host);
    cudaFreeHost(shuffled);
    cudaFreeHost(csf_host);
    cudaFreeHost(csf_tables);
    cudaFree(d_prefetched);
    cudaFree(d_frames);
    cudaFree(d_landed);
    cudaFree(d_landing);
    cudaFree(d_frame_base);
    cudaFreeHost(host);
}

// moe_dispatch against an exact oracle: counts, offsets, jobs and job_count exact, each expert's
// entries as a set, and the route-log copy. The dispatch arrays start as garbage, and a captured
// call is replayed on new ids, so neither route may depend on memory cleared outside the call.
// Entries <= 1024 take the one-CTA kernel, more the count/scan/scatter kernels.
// Tail skip (MoeExpertSource::tail_skip_rank, --expert-tail-skip): with the CPU service planning the
// call, an expert neither resident nor wider than kMaxColumns columns that every column routes at slot
// >= rank has zero outputs; every other output keeps the CPU engine's bits (the exact narrow route).
// Both plans (moe_experts' own and moe_route_dispatch_plan's fused one), serial and forked.
void test_tail_skip(int experts, int columns, int top_k, int rank, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::size_t stride = moe::kRecordBytes;
    std::vector<fixtures::Expert> bank;
    std::vector<moe::ExpertScales> scales;
    for (int e = 0; e < experts; ++e) {
        bank.push_back(fixtures::random_expert(rng, e % 3 == 0));
        scales.push_back(bank.back().scales);
    }
    std::uint8_t* host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    for (int e = 0; e < experts; ++e) { std::memcpy(host + stride * e, bank[e].record.data(), moe::kRecordBytes); }
    std::uint8_t* host_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0), "cudaHostGetDevicePointer");
    std::vector<std::int32_t> frames(experts, -1);
    std::vector<std::uint8_t> frame_bytes;
    int resident = 0;
    for (int e = 0; e < experts; e += 3) {
        frames[e] = resident++;
        frame_bytes.insert(frame_bytes.end(), bank[e].record.begin(), bank[e].record.end());
    }
    auto* d_frame_base = device_copy(frame_bytes);
    auto* d_frames     = device_copy(frames);
    auto* d_scales     = device_copy(scales);
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(experts + 1) * columns);
    for (auto& v : logits) { v = n(rng); }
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
    const Tensor t_logits(d_logits, DType::FP32, {experts + 1, columns});
    infernix::ops::moe_route(t_logits, top_k, routing, nullptr);
    void* d_dispatch = nullptr;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, top_k * columns)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, top_k * columns);
    const auto x = fixtures::random_activations(rng, columns);
    auto* d_x    = device_copy(x);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(top_k) * columns);
    cuda_check(cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "cudaMemcpy");

    // The oracle: an expert is skipped when it misses VRAM, has at most kMaxColumns columns and every
    // column routes it at slot >= rank; its outputs are zero, every other output is the CPU engine's.
    std::vector<int> expert_columns(experts, 0), best_slot(experts, top_k);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ++expert_columns[ids[i]];
        best_slot[ids[i]] = std::min(best_slot[ids[i]], static_cast<int>(i % top_k));
    }
    const auto skipped = [&](int e) {
        return frames[e] < 0 && expert_columns[e] <= moe::kMaxColumns && best_slot[e] >= rank;
    };
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(moe::kHidden) * top_k * columns, 0);
    int skipped_entries = 0, computed_misses = 0;
    for (int t = 0; t < columns; ++t) {
        for (int s = 0; s < top_k; ++s) {
            const int e = ids[static_cast<std::size_t>(t) * top_k + s];
            if (skipped(e)) {
                ++skipped_entries;
                continue;
            }
            computed_misses += frames[e] < 0 ? 1 : 0;
            const auto y = cpu_column(bank[e], &x[static_cast<std::size_t>(t) * moe::kHidden], moe::ExpertActivation::kA4);
            std::memcpy(&expected[(static_cast<std::size_t>(t) * top_k + s) * moe::kHidden], y.data(),
                        moe::kHidden * sizeof(std::uint16_t));
        }
    }
    check(skipped_entries > 0 && computed_misses > 0, "the tail-skip case skips some misses and computes others");

    const int max_jobs = std::min(experts, top_k * columns);
    std::uint8_t* d_staging = nullptr;
    cuda_check(cudaMalloc(&d_staging, stride * 64), "cudaMalloc");
    void* d_workspace = nullptr;
    cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(infernix::ops::offloaded_moe::kFlashNextShape, max_jobs, top_k * columns, columns,
                                                                                   moe::ExpertActivation::kA4)),
               "cudaMalloc");
    std::uint16_t* d_out = nullptr;
    cuda_check(cudaMalloc(&d_out, expected.size() * sizeof(std::uint16_t)), "cudaMalloc");
    std::vector<moe::CpuMissService::Layer> layers{{.records = host, .record_stride = stride, .scales = scales.data()}};
    // Used at once: a request published before the service thread first runs must still be served.
    moe::CpuMissService service(layers, {.workers = 4, .max_jobs = 8, .max_columns = 64, .cpus = {}});
    cudaStream_t fork_stream = nullptr;
    cudaEvent_t fork_events[2] = {};
    cuda_check(cudaStreamCreateWithFlags(&fork_stream, cudaStreamNonBlocking), "cudaStreamCreate");
    for (auto& event : fork_events) { cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "event"); }
    Tensor tx(d_x, DType::BF16, {moe::kHidden, columns});
    Tensor out(d_out, DType::BF16, {moe::kHidden, top_k * columns});
    for (const bool fork : {false, true}) {
        for (const bool fused : {false, true}) { // the fused plan or the plan kernel
            infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
            cuda_check(cudaMemset(d_out, 0xFF, expected.size() * sizeof(std::uint16_t)), "cudaMemset");
            infernix::ops::MoeExpertSource source{.frame_base    = d_frame_base,
                                                .frames        = d_frames,
                                                .host_records  = host_device,
                                                .record_stride = stride,
                                                .scales        = d_scales,
                                                .staging_base  = d_staging,
                                                .staging_slots = 64,
                                                .cpu           = service.channel(0)};
            source.heartbeat_timeout_ns = kTestHeartbeatTimeoutNs;
            source.tail_skip_rank       = rank;
            if (fork) {
                source.fork_stream    = fork_stream;
                source.fork_events[0] = fork_events[0];
                source.fork_events[1] = fork_events[1];
            }
            const bool planned = fused && infernix::ops::moe_route_dispatch_plan(t_logits, top_k, routing, dispatch, nullptr,
                                                                                 tx, source, max_jobs, d_workspace, out, nullptr);
            infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr, true, planned);
            cuda_check(cudaDeviceSynchronize(), "moe_experts");
            std::vector<std::uint16_t> got(expected.size());
            cuda_check(cudaMemcpy(got.data(), d_out, got.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                       "cudaMemcpy");
            // Bits are compared where the CPU engine's are the route's (test_layer's `narrow`): every skipped
            // output, and experts of at most kMaxCpuColumns columns or with separate gate/up scales.
            long mismatches = 0;
            for (std::size_t i = 0; i < got.size(); ++i) {
                const int e = ids[i / moe::kHidden];
                if (skipped(e) || expert_columns[e] <= moe::kMaxCpuColumns || e % 3 == 0) {
                    mismatches += got[i] != expected[i] ? 1 : 0;
                }
            }
            std::printf("E=%d T=%d k=%d tail skip %d (%s, %s plan): %d entries skipped, %d misses computed, %ld "
                        "mismatches\n",
                        experts, columns, top_k, rank, fork ? "forked" : "serial", planned ? "fused" : "own",
                        skipped_entries, computed_misses, mismatches);
            check(mismatches == 0, "tail skip zeroes the skipped experts' outputs and keeps every other output exact");
        }
    }
    cuda_check(cudaStreamDestroy(fork_stream), "cudaStreamDestroy");
    for (auto& event : fork_events) { cuda_check(cudaEventDestroy(event), "event"); }
    for (void* p : {static_cast<void*>(d_frame_base), static_cast<void*>(d_frames), static_cast<void*>(d_scales),
                    static_cast<void*>(d_logits), static_cast<void*>(d_ids), static_cast<void*>(d_weights),
                    static_cast<void*>(d_shared_gate), d_dispatch, static_cast<void*>(d_x),
                    static_cast<void*>(d_staging), d_workspace, static_cast<void*>(d_out)}) {
        cuda_check(cudaFree(p), "cudaFree");
    }
    cuda_check(cudaFreeHost(host), "cudaFreeHost");
}

void test_dispatch(int experts, int entries, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pick(0, experts - 1);
    const auto random_ids = [&] {
        std::vector<std::int32_t> ids(entries);
        // A few hot experts and many cold ones, as routing produces; some experts stay unused.
        for (auto& id : ids) { id = (rng() % 4 == 0) ? pick(rng) % 8 : pick(rng); }
        return ids;
    };
    std::int32_t* d_ids = nullptr;
    std::int32_t* d_log = nullptr;
    void* d_dispatch    = nullptr;
    const std::size_t bytes = infernix::ops::moe_dispatch_bytes(experts, entries);
    cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * entries), "cudaMalloc");
    cuda_check(cudaMalloc(&d_log, sizeof(std::int32_t) * entries), "cudaMalloc");
    cuda_check(cudaMalloc(&d_dispatch, bytes), "cudaMalloc");
    cuda_check(cudaMemset(d_dispatch, 0x5A, bytes), "cudaMemset");
    cuda_check(cudaMemset(d_log, 0xFF, sizeof(std::int32_t) * entries), "cudaMemset");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, entries);
    infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {entries, 1}), Tensor{}, Tensor{}};

    const auto verify = [&](const std::vector<std::int32_t>& ids, const char* phase) {
        std::vector<std::int32_t> counts(experts), offsets(experts + 1), jobs(experts), got_entries(entries), log(entries);
        std::int32_t job_count = -1;
        cuda_check(cudaMemcpy(counts.data(), dispatch.counts, sizeof(std::int32_t) * experts, cudaMemcpyDeviceToHost), "copy");
        cuda_check(cudaMemcpy(offsets.data(), dispatch.offsets, sizeof(std::int32_t) * (experts + 1), cudaMemcpyDeviceToHost),
                   "copy");
        cuda_check(cudaMemcpy(jobs.data(), dispatch.jobs, sizeof(std::int32_t) * experts, cudaMemcpyDeviceToHost), "copy");
        cuda_check(cudaMemcpy(&job_count, dispatch.job_count, sizeof(std::int32_t), cudaMemcpyDeviceToHost), "copy");
        cuda_check(cudaMemcpy(got_entries.data(), dispatch.entries, sizeof(std::int32_t) * entries, cudaMemcpyDeviceToHost),
                   "copy");
        cuda_check(cudaMemcpy(log.data(), d_log, sizeof(std::int32_t) * entries, cudaMemcpyDeviceToHost), "copy");
        std::vector<std::vector<std::int32_t>> by_expert(experts);
        for (int i = 0; i < entries; ++i) { by_expert[ids[i]].push_back(i); }
        // The first mismatching field, so a failure names what went wrong.
        const char* first_bad = log == ids ? nullptr : "route log";
        int used = 0, start = 0, bad_expert = -1;
        for (int e = 0; e < experts && first_bad == nullptr; ++e) {
            const int c = static_cast<int>(by_expert[e].size());
            if (counts[e] != c) {
                first_bad = "counts";
            } else if (offsets[e] != start) {
                first_bad = "offsets";
            } else if (c > 0 && jobs[used++] != e) {
                first_bad = "jobs";
            } else if (c > 0) {
                std::vector<std::int32_t> mine(got_entries.begin() + start, got_entries.begin() + start + c);
                std::sort(mine.begin(), mine.end());
                if (mine != by_expert[e]) { first_bad = "entries"; }
            }
            if (first_bad != nullptr) { bad_expert = e; }
            start += c;
        }
        if (first_bad == nullptr && offsets[experts] != entries) { first_bad = "total offset"; }
        if (first_bad == nullptr && job_count != used) { first_bad = "job count"; }
        const bool ok = first_bad == nullptr;
        if (ok) {
            std::printf("dispatch E=%d entries=%d (%s): exact\n", experts, entries, phase);
        } else {
            std::printf("dispatch E=%d entries=%d (%s): MISMATCH in %s (expert %d)\n", experts, entries, phase,
                        first_bad, bad_expert);
        }
        check(ok, "moe_dispatch equals the exact oracle");
    };

    const auto first = random_ids();
    cuda_check(cudaMemcpy(d_ids, first.data(), sizeof(std::int32_t) * entries, cudaMemcpyHostToDevice), "copy");
    infernix::ops::moe_dispatch(routing, experts, dispatch, d_log, nullptr);
    cuda_check(cudaDeviceSynchronize(), "dispatch");
    verify(first, "eager");

    cudaStream_t stream = nullptr;
    cudaGraph_t graph   = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    infernix::ops::moe_dispatch(routing, experts, dispatch, d_log, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    for (int replay = 0; replay < 2; ++replay) {
        const auto ids = random_ids();
        // On the replay stream: a pageable cudaMemcpy may return before its DMA lands, and the
        // non-blocking stream does not wait for the legacy stream.
        cuda_check(cudaMemcpyAsync(d_ids, ids.data(), sizeof(std::int32_t) * entries, cudaMemcpyHostToDevice, stream),
                   "copy");
        cuda_check(cudaGraphLaunch(exec, stream), "launch");
        cuda_check(cudaStreamSynchronize(stream), "replay");
        verify(ids, replay == 0 ? "graph replay 1" : "graph replay 2");
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_dispatch);
    cudaFree(d_log);
    cudaFree(d_ids);
}

// moe_combine_inject against moe_combine followed by hyper_connection_inject (each qualified against
// its own oracle): the residual streams bit-equal.
// The dispatch and both combines refuse routing tensors of another type, layout or size before any launch: a
// shared gate shorter than the call's columns (or BF16 ids, or a weights tensor of extra rows) was read as given.
void test_routing_refused() {
    constexpr int hidden = moe::kHidden, columns = 4, top_k = 2, experts = 8;
    const std::vector<std::uint16_t> wide(static_cast<std::size_t>(hidden) * columns * top_k);
    const std::vector<float> floats(static_cast<std::size_t>(top_k) * columns * 2);
    auto* d_outputs  = device_copy(wide);
    auto* d_shared   = device_copy(wide);
    auto* d_y        = device_copy(wide);
    auto* d_residual = device_copy(wide);
    auto* d_weights  = device_copy(floats);
    auto* d_gate     = device_copy(floats);
    auto* d_inject   = device_copy(floats);
    const Tensor outputs(d_outputs, DType::BF16, {hidden, columns * top_k});
    const Tensor shared(d_shared, DType::BF16, {hidden, columns});
    const Tensor inject(d_inject, DType::FP32, {1, columns});
    Tensor y(d_y, DType::BF16, {hidden, columns});
    Tensor residual(d_residual, DType::BF16, {hidden, columns});
    const Tensor weights(d_weights, DType::FP32, {top_k, columns});
    const auto refused = [](const auto& call) {
        try {
            call();
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    const auto combines_refuse = [&](const infernix::ops::MoeRouting& routing) {
        return refused([&] { infernix::ops::moe_combine(outputs, routing, shared, y, nullptr); }) &&
               refused([&] { infernix::ops::moe_combine_inject(outputs, routing, shared, inject, residual, nullptr); });
    };
    check(combines_refuse({Tensor{}, weights, Tensor(d_gate, DType::FP32, {columns - 1})}),
          "the combines refuse a shared gate shorter than the columns");
    check(combines_refuse({Tensor{}, weights, Tensor(d_gate, DType::BF16, {columns})}),
          "the combines refuse a BF16 shared gate");
    check(combines_refuse({Tensor{}, Tensor(d_weights, DType::BF16, {top_k, columns}), Tensor(d_gate, DType::FP32, {columns})}),
          "the combines refuse BF16 routing weights");
    check(combines_refuse({Tensor{}, Tensor(d_weights, DType::FP32, {top_k, columns, 2}), Tensor(d_gate, DType::FP32, {columns})}),
          "the combines refuse routing weights of extra rows");
    // The valid routing still combines (the checks do not refuse the shapes the layer uses).
    infernix::ops::moe_combine(outputs, {Tensor{}, weights, Tensor(d_gate, DType::FP32, {columns})}, shared, y, nullptr);
    cuda_check(cudaDeviceSynchronize(), "combine with valid routing");

    std::int32_t* d_ids  = nullptr;
    std::int32_t* d_log  = nullptr;
    void* d_dispatch     = nullptr;
    const int entries    = top_k * columns;
    const std::size_t bytes = infernix::ops::moe_dispatch_bytes(experts, entries);
    cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * entries), "cudaMalloc");
    cuda_check(cudaMemset(d_ids, 0, sizeof(std::int32_t) * entries), "cudaMemset");
    cuda_check(cudaMalloc(&d_log, sizeof(std::int32_t) * entries), "cudaMalloc");
    cuda_check(cudaMalloc(&d_dispatch, bytes), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, entries);
    const infernix::ops::MoeRouting bf16_ids{Tensor(d_ids, DType::BF16, {top_k, columns}), Tensor{}, Tensor{}};
    check(refused([&] { infernix::ops::moe_dispatch(bf16_ids, experts, dispatch, d_log, nullptr, false); }),
          "the dispatch refuses BF16 routed ids");
    cuda_check(cudaDeviceSynchronize(), "refused dispatch");
    for (void* p : {static_cast<void*>(d_outputs), static_cast<void*>(d_shared), static_cast<void*>(d_y),
                    static_cast<void*>(d_residual), static_cast<void*>(d_weights), static_cast<void*>(d_gate),
                    static_cast<void*>(d_inject), static_cast<void*>(d_ids), static_cast<void*>(d_log), d_dispatch}) {
        cuda_check(cudaFree(p), "cudaFree");
    }
    std::printf("routing tensors of another type, layout or size refused\n");
}

void test_combine_inject(int columns, int top_k, int streams, std::uint32_t seed) {
    constexpr int hidden = moe::kHidden;
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.0F, 1.0F);
    const auto bf16s = [&](std::size_t count) {
        std::vector<std::uint16_t> v(count);
        for (auto& x : v) { x = infernix::test::f32_to_bf16(n(rng)); }
        return v;
    };
    const auto floats = [&](std::size_t count) {
        std::vector<float> v(count);
        for (auto& x : v) { x = n(rng); }
        return v;
    };
    const auto outputs = bf16s(static_cast<std::size_t>(hidden) * columns * top_k);
    const auto shared  = bf16s(static_cast<std::size_t>(hidden) * columns);
    const auto weights = floats(static_cast<std::size_t>(top_k) * columns);
    const auto gate = floats(columns), inject = floats(static_cast<std::size_t>(streams) * columns);
    const auto residual = bf16s(static_cast<std::size_t>(streams) * hidden * columns);
    auto* d_outputs = device_copy(outputs);
    auto* d_shared  = device_copy(shared);
    auto* d_weights = device_copy(weights);
    auto* d_gate    = device_copy(gate);
    auto* d_inject  = device_copy(inject);
    auto* d_split   = device_copy(residual);
    auto* d_fused   = device_copy(residual);
    std::uint16_t* d_y = nullptr;
    cuda_check(cudaMalloc(&d_y, shared.size() * sizeof(std::uint16_t)), "cudaMalloc");
    const infernix::ops::MoeRouting routing{Tensor{}, Tensor(d_weights, DType::FP32, {top_k, columns}),
                                            Tensor(d_gate, DType::FP32, {columns})};
    const Tensor t_outputs(d_outputs, DType::BF16, {hidden, columns * top_k});
    const Tensor t_shared(d_shared, DType::BF16, {hidden, columns});
    const Tensor t_inject(d_inject, DType::FP32, {streams, columns});
    Tensor t_y(d_y, DType::BF16, {hidden, columns});
    Tensor t_split(d_split, DType::BF16, {streams * hidden, columns});
    Tensor t_fused(d_fused, DType::BF16, {streams * hidden, columns});
    infernix::ops::moe_combine(t_outputs, routing, t_shared, t_y, nullptr);
    infernix::ops::hyper_connection_inject(t_y, t_inject, t_split, nullptr);
    infernix::ops::moe_combine_inject(t_outputs, routing, t_shared, t_inject, t_fused, nullptr);
    cuda_check(cudaDeviceSynchronize(), "combine inject");
    std::vector<std::uint16_t> split(residual.size()), fused(residual.size());
    cuda_check(cudaMemcpy(split.data(), d_split, split.size() * 2, cudaMemcpyDeviceToHost), "copy");
    cuda_check(cudaMemcpy(fused.data(), d_fused, fused.size() * 2, cudaMemcpyDeviceToHost), "copy");
    const bool same = split == fused && split != residual;
    std::printf("combine_inject T=%d k=%d S=%d: %s\n", columns, top_k, streams,
                same ? "bit-equal to combine + inject" : "DIFFERENT");
    check(same, "moe_combine_inject equals moe_combine followed by hyper_connection_inject");
    for (void* p : {static_cast<void*>(d_outputs), static_cast<void*>(d_shared), static_cast<void*>(d_weights),
                    static_cast<void*>(d_gate), static_cast<void*>(d_inject), static_cast<void*>(d_split),
                    static_cast<void*>(d_fused), static_cast<void*>(d_y)}) {
        cudaFree(p);
    }
}

// A call wider than a grid's 65,535 rows (a 122B prefill pass of 94K columns): moe_combine and
// moe_combine_inject bit-equal to the same ops run on its first 65,535 columns and on the rest (each
// column is computed alone, so a split call is the qualified narrower route).
void test_combine_wide(int columns, int top_k, int streams, int hidden, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.0F, 1.0F);
    const auto bf16s = [&](std::size_t count) {
        std::vector<std::uint16_t> v(count);
        for (auto& x : v) { x = infernix::test::f32_to_bf16(n(rng)); }
        return v;
    };
    const auto floats = [&](std::size_t count) {
        std::vector<float> v(count);
        for (auto& x : v) { x = n(rng); }
        return v;
    };
    const auto H = static_cast<std::size_t>(hidden), K = static_cast<std::size_t>(top_k), S = static_cast<std::size_t>(streams);
    const auto outputs  = bf16s(H * columns * K);
    const auto shared   = bf16s(H * columns);
    const auto weights  = floats(K * columns);
    const auto gate     = floats(columns);
    const auto inject   = floats(S * columns);
    const auto residual = bf16s(S * H * columns);
    auto* d_outputs = device_copy(outputs);
    auto* d_shared  = device_copy(shared);
    auto* d_weights = device_copy(weights);
    auto* d_gate    = device_copy(gate);
    auto* d_inject  = device_copy(inject);
    auto* d_whole   = device_copy(residual);
    auto* d_parts   = device_copy(residual);
    std::uint16_t *d_y_whole = nullptr, *d_y_parts = nullptr;
    cuda_check(cudaMalloc(&d_y_whole, shared.size() * sizeof(std::uint16_t)), "cudaMalloc");
    cuda_check(cudaMalloc(&d_y_parts, shared.size() * sizeof(std::uint16_t)), "cudaMalloc");
    // Columns [begin, begin + count) of every input, as their own call.
    const auto run = [&](int begin, int count, std::uint16_t* y, std::uint16_t* res) {
        const auto b = static_cast<std::size_t>(begin);
        const infernix::ops::MoeRouting routing{Tensor{}, Tensor(d_weights + b * K, DType::FP32, {top_k, count}),
                                                Tensor(d_gate + b, DType::FP32, {count})};
        const Tensor t_outputs(d_outputs + b * K * H, DType::BF16, {hidden, count * top_k});
        const Tensor t_shared(d_shared + b * H, DType::BF16, {hidden, count});
        const Tensor t_inject(d_inject + b * S, DType::FP32, {streams, count});
        Tensor t_y(y + b * H, DType::BF16, {hidden, count});
        Tensor t_res(res + b * S * H, DType::BF16, {streams * hidden, count});
        infernix::ops::moe_combine(t_outputs, routing, t_shared, t_y, nullptr);
        infernix::ops::moe_combine_inject(t_outputs, routing, t_shared, t_inject, t_res, nullptr);
    };
    run(0, columns, d_y_whole, d_whole);
    run(0, 65535, d_y_parts, d_parts);
    run(65535, columns - 65535, d_y_parts, d_parts);
    cuda_check(cudaDeviceSynchronize(), "combine wide");
    std::vector<std::uint16_t> y_whole(shared.size()), y_parts(shared.size()), whole(residual.size()), parts(residual.size());
    cuda_check(cudaMemcpy(y_whole.data(), d_y_whole, y_whole.size() * 2, cudaMemcpyDeviceToHost), "copy");
    cuda_check(cudaMemcpy(y_parts.data(), d_y_parts, y_parts.size() * 2, cudaMemcpyDeviceToHost), "copy");
    cuda_check(cudaMemcpy(whole.data(), d_whole, whole.size() * 2, cudaMemcpyDeviceToHost), "copy");
    cuda_check(cudaMemcpy(parts.data(), d_parts, parts.size() * 2, cudaMemcpyDeviceToHost), "copy");
    const bool same = y_whole == y_parts && whole == parts && whole != residual;
    std::printf("combine T=%d k=%d S=%d H=%d: %s\n", columns, top_k, streams, hidden,
                same ? "bit-equal to its 65,535-column parts" : "DIFFERENT");
    check(same, "a call wider than 65,535 columns combines as its parts do");
    for (void* p : {static_cast<void*>(d_outputs), static_cast<void*>(d_shared), static_cast<void*>(d_weights),
                    static_cast<void*>(d_gate), static_cast<void*>(d_inject), static_cast<void*>(d_whole),
                    static_cast<void*>(d_parts), static_cast<void*>(d_y_whole), static_cast<void*>(d_y_parts)}) {
        cudaFree(p);
    }
}

// moe_route_dispatch, captured (so its kernel runs as a programmatic dependent) and replayed on new
// logits, against the oracles: ids exactly the top-k with lower-id ties (the logits repeat values
// so ties occur), weights and shared gate against the FP64 formula, the dispatch exact as in
// test_dispatch, and every output bit equal to moe_route followed by moe_dispatch. Up to 32
// columns take the one-kernel route, 33 the two calls.
void test_route_dispatch(int experts, int columns, int top_k, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const int entries = columns * top_k;
    const std::size_t logit_count = static_cast<std::size_t>(experts + 1) * columns;
    const auto random_logits = [&] {
        std::uniform_int_distribution<int> level(-64, 64);
        std::vector<float> logits(logit_count);
        for (auto& v : logits) { v = static_cast<float>(level(rng)) / 16.0F; } // 129 levels: many ties
        return logits;
    };
    const auto alloc = [](std::size_t bytes) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, bytes), "cudaMalloc");
        cuda_check(cudaMemset(p, 0x5A, bytes), "cudaMemset");
        return p;
    };
    const std::size_t dispatch_bytes = infernix::ops::moe_dispatch_bytes(experts, entries);
    auto* d_logits = static_cast<float*>(alloc(sizeof(float) * logit_count));
    struct Outputs {
        infernix::ops::MoeRouting routing;
        infernix::ops::MoeDispatch dispatch;
        void* dispatch_base;
        std::int32_t* log;
    };
    const auto make = [&] {
        Outputs o;
        o.routing = {Tensor(alloc(sizeof(std::int32_t) * entries), DType::I32, {top_k, columns}),
                     Tensor(alloc(sizeof(float) * entries), DType::FP32, {top_k, columns}),
                     Tensor(alloc(sizeof(float) * columns), DType::FP32, {columns})};
        o.dispatch_base = alloc(dispatch_bytes);
        o.dispatch      = infernix::ops::carve_moe_dispatch(o.dispatch_base, experts, entries);
        o.log           = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t) * entries));
        return o;
    };
    Outputs fused = make(), split = make();
    const Tensor logits(d_logits, DType::FP32, {experts + 1, columns});
    const auto host = [](const void* p, std::size_t bytes) {
        std::vector<std::uint8_t> out(bytes);
        cuda_check(cudaMemcpy(out.data(), p, bytes, cudaMemcpyDeviceToHost), "copy");
        return out;
    };
    const auto verify = [&](const std::vector<float>& values, const char* phase) {
        infernix::ops::moe_route(logits, top_k, split.routing, nullptr);
        infernix::ops::moe_dispatch(split.routing, experts, split.dispatch, split.log, nullptr);
        cuda_check(cudaDeviceSynchronize(), "route and dispatch");
        std::vector<std::int32_t> ids(entries);
        std::vector<float> weights(entries), gate(columns);
        cuda_check(cudaMemcpy(ids.data(), fused.routing.ids.data, sizeof(std::int32_t) * entries, cudaMemcpyDeviceToHost),
                   "copy");
        cuda_check(cudaMemcpy(weights.data(), fused.routing.weights.data, sizeof(float) * entries,
                              cudaMemcpyDeviceToHost), "copy");
        cuda_check(cudaMemcpy(gate.data(), fused.routing.shared_gate.data, sizeof(float) * columns,
                              cudaMemcpyDeviceToHost), "copy");
        bool ids_ok = true, values_ok = true;
        for (int t = 0; t < columns; ++t) {
            const float* column = &values[static_cast<std::size_t>(t) * (experts + 1)];
            std::vector<int> order(experts);
            for (int e = 0; e < experts; ++e) { order[e] = e; }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return column[a] > column[b]; });
            double sum = 0.0;
            for (int k = 0; k < top_k; ++k) { sum += std::exp(static_cast<double>(column[order[k]]) - column[order[0]]); }
            for (int k = 0; k < top_k; ++k) {
                const std::size_t i = static_cast<std::size_t>(t) * top_k + k;
                ids_ok = ids_ok && ids[i] == order[k];
                const double want = std::exp(static_cast<double>(column[order[k]]) - column[order[0]]) / sum;
                values_ok = values_ok && std::abs(weights[i] - want) <= 2e-6 * want;
            }
            const double want_gate = 1.0 / (1.0 + std::exp(-static_cast<double>(column[experts])));
            values_ok = values_ok && std::abs(gate[t] - want_gate) <= 2e-6 * want_gate;
        }
        // The dispatch: counts, offsets, jobs and job count exact, each expert's entries as a set.
        const auto words = [&](const std::int32_t* p, int n) {
            std::vector<std::int32_t> out(n);
            cuda_check(cudaMemcpy(out.data(), p, sizeof(std::int32_t) * n, cudaMemcpyDeviceToHost), "copy");
            return out;
        };
        const auto counts = words(fused.dispatch.counts, experts), offsets = words(fused.dispatch.offsets, experts + 1);
        const auto jobs = words(fused.dispatch.jobs, experts), got = words(fused.dispatch.entries, entries);
        const auto log = words(fused.log, entries);
        const int job_count = words(fused.dispatch.job_count, 1)[0];
        bool dispatch_ok = log == ids && offsets[experts] == entries;
        int used = 0;
        for (int e = 0, start = 0; e < experts; ++e) {
            std::vector<std::int32_t> want;
            for (int i = 0; i < entries; ++i) {
                if (ids[i] == e) { want.push_back(i); }
            }
            const int c = static_cast<int>(want.size());
            std::vector<std::int32_t> mine(got.begin() + start, got.begin() + start + c);
            std::sort(mine.begin(), mine.end());
            dispatch_ok = dispatch_ok && counts[e] == c && offsets[e] == start && mine == want &&
                          (c == 0 || jobs[used++] == e);
            start += c;
        }
        dispatch_ok = dispatch_ok && job_count == used;
        // Bit-equal to the two calls (entry order within an expert is unspecified, so as sets above).
        const bool same =
            host(fused.routing.ids.data, sizeof(std::int32_t) * entries) ==
                host(split.routing.ids.data, sizeof(std::int32_t) * entries) &&
            host(fused.routing.weights.data, sizeof(float) * entries) ==
                host(split.routing.weights.data, sizeof(float) * entries) &&
            host(fused.routing.shared_gate.data, sizeof(float) * columns) ==
                host(split.routing.shared_gate.data, sizeof(float) * columns);
        std::printf("route_dispatch E=%d T=%d k=%d (%s): ids %s, weights/gate %s, dispatch %s, %s the two calls\n",
                    experts, columns, top_k, phase, ids_ok ? "exact" : "MISMATCH", values_ok ? "ok" : "MISMATCH",
                    dispatch_ok ? "exact" : "MISMATCH", same ? "equal to" : "DIFFERENT from");
        check(ids_ok && values_ok && dispatch_ok && same, "moe_route_dispatch equals its oracles and the two calls");
    };

    auto values = random_logits();
    cuda_check(cudaMemcpy(d_logits, values.data(), sizeof(float) * logit_count, cudaMemcpyHostToDevice), "copy");
    infernix::ops::moe_route_dispatch(logits, top_k, fused.routing, fused.dispatch, fused.log, nullptr);
    verify(values, "eager");

    cudaStream_t stream  = nullptr;
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    infernix::ops::moe_route_dispatch(logits, top_k, fused.routing, fused.dispatch, fused.log, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    values = random_logits();
    cuda_check(cudaMemcpyAsync(d_logits, values.data(), sizeof(float) * logit_count, cudaMemcpyHostToDevice, stream),
               "copy");
    cuda_check(cudaGraphLaunch(exec, stream), "launch");
    cuda_check(cudaStreamSynchronize(stream), "replay");
    verify(values, "graph replay");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    for (auto* o : {&fused, &split}) {
        cudaFree(o->routing.ids.data);
        cudaFree(o->routing.weights.data);
        cudaFree(o->routing.shared_gate.data);
        cudaFree(o->dispatch_base);
        cudaFree(o->log);
    }
    cudaFree(d_logits);
}

// The CPU miss service refuses a job whose column count lies outside 1..kMaxCpuColumns (it would
// index past the job's x/y): the request is answered with EINVAL and no output, and the service
// keeps serving. Requests are published from the host the way the device writes them.
void test_service_column_bound() {
    std::mt19937 rng(503);
    const fixtures::Expert expert = fixtures::random_expert(rng, false);
    std::uint8_t* host            = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), moe::kRecordBytes, cudaHostAllocMapped), "cudaHostAlloc");
    std::memcpy(host, expert.record.data(), moe::kRecordBytes);
    const std::vector<moe::ExpertScales> scales{expert.scales};
    std::vector<moe::CpuMissService::Layer> layers{{.records = host, .record_stride = moe::kRecordBytes,
                                                    .scales = scales.data()}};
    {
        moe::CpuMissService service(layers, {.workers = 2, .max_jobs = 2, .max_columns = 64, .cpus = {}});
        const infernix::ops::MoeCpuChannel channel = service.channel(0);
        const auto x = fixtures::random_activations(rng, 1);
        std::memcpy(channel.x, x.data(), sizeof(std::uint16_t) * moe::kHidden);
        auto* y = const_cast<std::uint16_t*>(channel.y);
        const std::size_t y_elements = static_cast<std::size_t>(moe::kHidden) * moe::kMaxCpuColumns;
        std::fill(y, y + y_elements, std::uint16_t{0xABCD});
        const auto publish = [&](std::uint32_t number, std::int32_t columns) -> std::uint32_t {
            const std::uint32_t sequence = number << 1U; // not a message (miss_request.h)
            moe::MissRequest& request    = *channel.request;
            request.layer             = 0;
            request.jobs              = 1;
            request.tiered            = 0;
            request.expert[0]         = 0;
            request.ncols[0]          = columns;
            for (int c = 0; c < moe::kMaxCpuColumns; ++c) { request.column[0][c] = 0; }
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile std::uint32_t*>(&request.sequence) = sequence;
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (*reinterpret_cast<const volatile std::uint32_t*>(channel.done) != sequence &&
                   std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            check(*reinterpret_cast<const volatile std::uint32_t*>(channel.done) == sequence,
                  "the CPU miss service answers every request");
            return *reinterpret_cast<const volatile std::uint32_t*>(channel.status);
        };
        const auto untouched = [&] {
            return std::all_of(y, y + y_elements, [](std::uint16_t v) { return v == 0xABCD; });
        };
        check(publish(1, 0) == EINVAL && untouched(), "a job of no columns is refused (EINVAL) without output");
        check(publish(2, moe::kMaxCpuColumns + 1) == EINVAL && untouched(),
              "a job past kMaxCpuColumns columns is refused (EINVAL) without output");
        check(publish(3, -1) == EINVAL && untouched(), "a negative column count is refused (EINVAL)");
        check(publish(4, 1) == 0, "the service serves a valid job after refusing bad ones");
        const auto want = cpu_column(expert, x.data(), moe::ExpertActivation::kA4);
        check(std::equal(want.begin(), want.end(), y), "the valid job's output equals the CPU engine's");
        check(service.failure().empty(), "refused jobs do not fail the service");
    }
    cudaFreeHost(host);
    std::printf("CPU miss service: column counts outside 1..%d refused\n", moe::kMaxCpuColumns);
}

// A service thread that stops on an exception (here: the team refuses the job, as the bank names reference rows
// that it was not set up for) reports it once through on_failure, with the request it was serving, and failure()
// keeps the same text; the request is never answered. A request for what the host does not have is no such case: it
// gets an error for an answer (request_valid).
void test_service_failure_reported() {
    std::mt19937 rng(509);
    const fixtures::Expert expert = fixtures::random_expert(rng, false);
    std::uint8_t* host            = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), moe::kRecordBytes, cudaHostAllocMapped), "cudaHostAlloc");
    std::memcpy(host, expert.record.data(), moe::kRecordBytes);
    const std::vector<moe::ExpertScales> scales{expert.scales};
    std::vector<moe::CpuMissService::Layer> layers{{.records = host, .record_stride = moe::kRecordBytes,
                                                    .scales = scales.data(), .refs = host}};
    std::atomic<int> reports{0};
    std::mutex mutex;
    std::string reported;
    {
        moe::CpuMissService service(layers, {.workers     = 2,
                                             .max_jobs    = 2,
                                             .max_columns = 64,
                                             .cpus        = {},
                                             .on_failure  = [&](const std::string& why) {
                                                 const std::lock_guard<std::mutex> lock(mutex);
                                                 reported = why;
                                                 reports.fetch_add(1);
                                             }});
        const infernix::ops::MoeCpuChannel channel = service.channel(0);
        moe::MissRequest& request                  = *channel.request;
        request.layer                              = 0;
        request.jobs                               = 1;
        request.tiered                             = 0;
        request.expert[0]                          = 0;
        request.ncols[0]                           = 1;
        for (int c = 0; c < moe::kMaxCpuColumns; ++c) { request.column[0][c] = 0; }
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile std::uint32_t*>(&request.sequence) = moe::next_request(0, false);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (reports.load() == 0 && std::chrono::steady_clock::now() < until) { std::this_thread::yield(); }
        const std::string why = service.failure();
        check(reports.load() == 1, "a stopped service reports its failure once");
        {
            const std::lock_guard<std::mutex> lock(mutex);
            check(!why.empty() && reported == why, "on_failure carries failure()'s text");
        }
        check(why.find("serving layer 0 (1 experts)") != std::string::npos, "the failure names the request it was serving");
        check(*reinterpret_cast<const volatile std::uint32_t*>(channel.done) == 0, "the failed request is not answered");
    }
    check(reports.load() == 1, "the failure is reported once, also through the service's destruction");
    cudaFreeHost(host);
    std::printf("CPU miss service: a stopped service reports its failure\n");
}

// A device that gave up on a stalled service goes on sending (its round fails, its later layers' messages do not wait).
// The recovery's reset leaves both message buffers empty and the service answering the next round, whether the service
// had not taken a message yet (a later one is served, the skipped one's words stay) or was still serving one (it then
// empties the buffer of a newer message, and waits for words that never come). The host plays the device here; the
// service is held in its record provider.
void test_service_reset_after_a_stall() {
    struct Held final : moe::RecordProvider {
        std::atomic<bool> hold{true}, taken{false};
        const std::uint8_t* record = nullptr;
        std::uint32_t demand(int, int) noexcept override {
            taken.store(true);
            while (hold.load()) { std::this_thread::sleep_for(std::chrono::microseconds(50)); }
            return 0;
        }
        bool landed(std::uint32_t) const noexcept override { return true; }
        const std::uint8_t* wait(std::uint32_t, std::uint32_t& status) noexcept override {
            status = 0;
            return record;
        }
        void done(std::uint32_t) noexcept override {}
    };
    const auto ensure = [](bool ok, const std::string& what) { check(ok, what.c_str()); };
    std::mt19937 rng(521);
    const fixtures::Expert expert = fixtures::random_expert(rng, false);
    std::uint8_t* host            = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), moe::kRecordBytes, cudaHostAllocMapped), "cudaHostAlloc");
    std::memcpy(host, expert.record.data(), moe::kRecordBytes);
    const std::vector<moe::ExpertScales> scales{expert.scales};
    std::vector<moe::CpuMissService::Layer> layers{{.records = host, .record_stride = moe::kRecordBytes, .scales = scales.data()}};
    enum class Case { kSkipped, kOvertaken };
    for (const Case which : {Case::kSkipped, Case::kOvertaken}) {
        const std::string name = which == Case::kSkipped ? "a skipped message" : "an overtaken message";
        Held provider;
        provider.record = host;
        moe::CpuMissService service(layers, {.workers = 2, .max_jobs = 2, .max_columns = 64, .cpus = {}, .records = &provider});
        const infernix::ops::MoeCpuChannel channel = service.channel(0);
        const auto x = fixtures::random_activations(rng, 2);
        std::uint32_t last = 0;
        // The next message, as the device writes one: `held` leaves its record to the provider.
        const auto send = [&](int jobs, bool held) {
            last                 = moe::next_request(last, true);
            const int buffer     = moe::message_buffer(last);
            moe::MissRequest& r  = channel.message[buffer];
            std::memcpy(channel.message_x + static_cast<std::size_t>(buffer) * moe::kMessageColumns * moe::kHidden, x.data(),
                        sizeof(std::uint16_t) * moe::kHidden * jobs);
            r.layer = 0, r.jobs = jobs, r.tiered = held ? 1 : 0, r.a8 = 0, r.a16 = 0, r.columns = jobs;
            for (int j = 0; j < jobs; ++j) {
                r.record[j] = 0;
                r.expert[j] = 0;
                r.ncols[j]  = 1;
                for (int c = 0; c < moe::kMaxCpuColumns; ++c) { r.column[j][c] = j; }
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *reinterpret_cast<volatile std::uint32_t*>(&channel.request->sequence) = last;
        };
        const auto answered = [&](std::uint32_t sequence, std::chrono::milliseconds bound) {
            const auto until = std::chrono::steady_clock::now() + bound;
            while (*reinterpret_cast<const volatile std::uint32_t*>(channel.done) != sequence && std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
            }
            return *reinterpret_cast<const volatile std::uint32_t*>(channel.done) == sequence;
        };
        send(2, true); // N, held inside the service
        while (!provider.taken.load()) { std::this_thread::yield(); }
        send(2, false);                                    // N + 1: the device gave up on N
        if (which == Case::kOvertaken) { send(2, false); } // N + 2, into the buffer N is still read from
        if (which == Case::kSkipped) { send(1, false); send(1, false); } // N + 3 serves the odd buffer with fewer jobs than N + 1 had
        provider.hold.store(false);
        std::this_thread::sleep_for(std::chrono::milliseconds(100)); // the service ends N and turns to the newest
        ensure(service.reset(std::chrono::seconds(10)), name + ": the service resets");
        const auto* words        = reinterpret_cast<const std::uint32_t*>(channel.message);
        const auto* x_words      = reinterpret_cast<const std::uint32_t*>(channel.message_x);
        const std::size_t count  = sizeof(moe::MissRequest) * moe::kMessageBuffers / sizeof(std::uint32_t);
        const std::size_t x_count = sizeof(std::uint16_t) * moe::kHidden * moe::kMessageColumns * moe::kMessageBuffers / sizeof(std::uint32_t);
        const auto missing = [](std::uint32_t word) { return word == moe::kMissingWord; };
        ensure(std::all_of(words, words + count, missing) && std::all_of(x_words, x_words + x_count, missing),
              name + ": both message buffers are empty after the reset");
        // The next round: each buffer once, answered in time with the expert's output.
        const auto want = cpu_column(expert, x.data(), moe::ExpertActivation::kA4);
        for (int round = 0; round < 3; ++round) {
            std::fill(const_cast<std::uint16_t*>(channel.y), const_cast<std::uint16_t*>(channel.y) + moe::kHidden, std::uint16_t{0xABCD});
            send(1, false);
            ensure(answered(last, std::chrono::seconds(5)) && std::equal(want.begin(), want.end(), channel.y),
                  name + ": message " + std::to_string(round) + " after the reset is served");
        }
        ensure(service.failure().empty(), name + ": the service keeps serving");
    }
    cudaFreeHost(host);
    std::printf("CPU miss service: a reset after a stall empties its channel\n");
}

// moe_route_pooled (the drafter pool) against its oracle: each column's selection is the
// first top_k experts with a slot in the unrestricted order (descending logit, lower id first on ties; the logits
// repeat values), ids their slots, weights and the shared gate the FP64 formula over the selected logits, demand
// exactly each column's unrestricted top_k and word E the ones without a slot. With every expert pooled under the
// identity table, every output bit equals moe_route's. Eager, then captured and replayed on new logits; then
// moe_pool_write and moe_pool_drain.
void test_route_pooled(int experts, int columns, int top_k, int slots, std::uint32_t seed, bool bf16 = false) {
    const auto precision = bf16 ? infernix::ops::RouterLogits::kBf16 : infernix::ops::RouterLogits::kFp32;
    std::mt19937 rng(seed);
    const int entries = columns * top_k;
    const std::size_t logit_count = static_cast<std::size_t>(experts + 1) * columns;
    const auto random_logits = [&] {
        std::uniform_int_distribution<int> level(-64, 64);
        std::vector<float> logits(logit_count);
        for (auto& v : logits) { v = static_cast<float>(level(rng)) / 16.0F; }
        return logits;
    };
    // Slots for `slots` random experts (a random slot each), -1 for the rest; the identity when slots == experts.
    std::vector<std::int32_t> table(static_cast<std::size_t>(experts), -1);
    if (slots == experts) {
        for (int e = 0; e < experts; ++e) { table[static_cast<std::size_t>(e)] = e; }
    } else {
        std::vector<int> chosen(static_cast<std::size_t>(experts)), slot_ids(static_cast<std::size_t>(slots));
        for (int e = 0; e < experts; ++e) { chosen[static_cast<std::size_t>(e)] = e; }
        for (int s = 0; s < slots; ++s) { slot_ids[static_cast<std::size_t>(s)] = s; }
        std::shuffle(chosen.begin(), chosen.end(), rng);
        std::shuffle(slot_ids.begin(), slot_ids.end(), rng);
        for (int s = 0; s < slots; ++s) { table[static_cast<std::size_t>(chosen[static_cast<std::size_t>(s)])] = slot_ids[static_cast<std::size_t>(s)]; }
    }
    const auto alloc = [](std::size_t bytes) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, bytes), "cudaMalloc");
        cuda_check(cudaMemset(p, 0x5A, bytes), "cudaMemset");
        return p;
    };
    auto* d_logits = static_cast<float*>(alloc(sizeof(float) * logit_count));
    auto* d_table  = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t) * experts));
    auto* d_demand = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t) * (experts + 1)));
    cuda_check(cudaMemcpy(d_table, table.data(), sizeof(std::int32_t) * experts, cudaMemcpyHostToDevice), "copy");
    const auto make = [&] {
        return infernix::ops::MoeRouting{Tensor(alloc(sizeof(std::int32_t) * entries), DType::I32, {top_k, columns}),
                                         Tensor(alloc(sizeof(float) * entries), DType::FP32, {top_k, columns}),
                                         Tensor(alloc(sizeof(float) * columns), DType::FP32, {columns})};
    };
    infernix::ops::MoeRouting pooled = make(), plain = make();
    const Tensor logits(d_logits, DType::FP32, {experts + 1, columns});
    const Tensor slot_of(d_table, DType::I32, {experts});
    const auto words = [](const void* p, std::size_t n) {
        std::vector<std::int32_t> out(n);
        cuda_check(cudaMemcpy(out.data(), p, sizeof(std::int32_t) * n, cudaMemcpyDeviceToHost), "copy");
        return out;
    };
    const auto verify = [&](const std::vector<float>& values, const char* phase) {
        cuda_check(cudaDeviceSynchronize(), "pooled route");
        const auto ids = words(pooled.ids.data, static_cast<std::size_t>(entries));
        const auto demand = words(d_demand, static_cast<std::size_t>(experts) + 1);
        std::vector<float> weights(static_cast<std::size_t>(entries)), gate(static_cast<std::size_t>(columns));
        cuda_check(cudaMemcpy(weights.data(), pooled.weights.data, sizeof(float) * entries, cudaMemcpyDeviceToHost), "copy");
        cuda_check(cudaMemcpy(gate.data(), pooled.shared_gate.data, sizeof(float) * columns, cudaMemcpyDeviceToHost), "copy");
        bool ids_ok = true, values_ok = true;
        std::vector<std::int32_t> want_demand(static_cast<std::size_t>(experts) + 1, 0);
        for (int t = 0; t < columns; ++t) {
            const float* column = &values[static_cast<std::size_t>(t) * (experts + 1)];
            std::vector<int> order(static_cast<std::size_t>(experts));
            for (int e = 0; e < experts; ++e) { order[static_cast<std::size_t>(e)] = e; }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return column[a] > column[b]; });
            for (int k = 0; k < top_k; ++k) {
                const int e = order[static_cast<std::size_t>(k)];
                ++want_demand[static_cast<std::size_t>(e)];
                if (table[static_cast<std::size_t>(e)] < 0) { ++want_demand[static_cast<std::size_t>(experts)]; }
            }
            std::vector<int> selected;
            for (const int e : order) {
                if (table[static_cast<std::size_t>(e)] >= 0) { selected.push_back(e); }
                if (static_cast<int>(selected.size()) == top_k) { break; }
            }
            double sum = 0.0;
            for (const int e : selected) { sum += std::exp(static_cast<double>(column[e]) - column[selected[0]]); }
            for (int k = 0; k < top_k; ++k) {
                const std::size_t i = static_cast<std::size_t>(t) * top_k + k;
                const int e         = selected[static_cast<std::size_t>(k)];
                ids_ok = ids_ok && ids[i] == table[static_cast<std::size_t>(e)];
                const double want = std::exp(static_cast<double>(column[e]) - column[selected[0]]) / sum;
                values_ok = values_ok && std::abs(weights[i] - want) <= 2e-6 * want;
            }
            const double want_gate = 1.0 / (1.0 + std::exp(-static_cast<double>(column[experts])));
            values_ok = values_ok && std::abs(gate[t] - want_gate) <= 2e-6 * want_gate;
        }
        const bool demand_ok = demand == want_demand;
        bool same = true;
        if (slots == experts) {
            infernix::ops::moe_route(logits, top_k, plain, nullptr, precision);
            cuda_check(cudaDeviceSynchronize(), "route");
            same = words(plain.ids.data, static_cast<std::size_t>(entries)) == ids &&
                   words(plain.weights.data, static_cast<std::size_t>(entries)) ==
                       words(pooled.weights.data, static_cast<std::size_t>(entries)) &&
                   words(plain.shared_gate.data, static_cast<std::size_t>(columns)) ==
                       words(pooled.shared_gate.data, static_cast<std::size_t>(columns));
        }
        std::printf("route_pooled E=%d T=%d k=%d slots=%d (%s): ids %s, weights/gate %s, demand %s%s\n", experts, columns,
                    top_k, slots, phase, ids_ok ? "exact" : "MISMATCH", values_ok ? "ok" : "MISMATCH",
                    demand_ok ? "exact" : "MISMATCH",
                    slots == experts ? (same ? ", equal to moe_route" : ", DIFFERENT from moe_route") : "");
        check(ids_ok && values_ok && demand_ok && same, "moe_route_pooled equals its oracle");
    };

    auto values = random_logits();
    cuda_check(cudaMemcpy(d_logits, values.data(), sizeof(float) * logit_count, cudaMemcpyHostToDevice), "copy");
    cuda_check(cudaMemset(d_demand, 0, sizeof(std::int32_t) * (experts + 1)), "memset");
    infernix::ops::moe_route_pooled(logits, top_k, slot_of, d_demand, pooled, nullptr, precision);
    verify(values, "eager");

    cudaStream_t stream  = nullptr;
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    infernix::ops::moe_route_pooled(logits, top_k, slot_of, d_demand, pooled, stream, precision);
    cuda_check(cudaStreamEndCapture(stream, &graph), "capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    values = random_logits();
    cuda_check(cudaMemcpy(d_logits, values.data(), sizeof(float) * logit_count, cudaMemcpyHostToDevice), "copy");
    cuda_check(cudaMemset(d_demand, 0, sizeof(std::int32_t) * (experts + 1)), "memset");
    cuda_check(cudaGraphLaunch(exec, stream), "launch");
    cuda_check(cudaStreamSynchronize(stream), "replay");
    verify(values, "graph replay");

    // The pool's table writes and demand drain, in stream order.
    infernix::ops::MoePoolWrites writes;
    writes.count     = 3;
    writes.expert[0] = 0;
    writes.value[0]  = -1;
    writes.expert[1] = experts - 1;
    writes.value[1]  = 7;
    writes.expert[2] = experts / 2;
    writes.value[2]  = 3;
    infernix::ops::moe_pool_write(d_table, writes, stream);
    std::int32_t* host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), sizeof(std::int32_t) * (experts + 1), cudaHostAllocMapped),
               "cudaHostAlloc");
    const auto before = words(d_demand, static_cast<std::size_t>(experts) + 1);
    infernix::ops::moe_pool_drain(d_demand, host, experts + 1, stream);
    cuda_check(cudaStreamSynchronize(stream), "write and drain");
    auto want_table = table;
    want_table[0] = -1;
    want_table[static_cast<std::size_t>(experts - 1)] = 7;
    want_table[static_cast<std::size_t>(experts / 2)] = 3;
    const auto after = words(d_demand, static_cast<std::size_t>(experts) + 1);
    const bool pool_ok = words(d_table, static_cast<std::size_t>(experts)) == want_table &&
                         std::equal(before.begin(), before.end(), host) &&
                         std::all_of(after.begin(), after.end(), [](std::int32_t v) { return v == 0; });
    std::printf("pool write/drain E=%d: %s\n", experts, pool_ok ? "exact" : "MISMATCH");
    check(pool_ok, "moe_pool_write and moe_pool_drain");
    cudaFreeHost(host);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    for (void* p : {static_cast<void*>(d_logits), static_cast<void*>(d_table), static_cast<void*>(d_demand), pooled.ids.data,
                    pooled.weights.data, pooled.shared_gate.data, plain.ids.data, plain.weights.data,
                    plain.shared_gate.data}) {
        cudaFree(p);
    }
}

// Router logits with NaN columns (a hidden state that blew up): a column of NaN logits, one with fewer finite logits
// than top_k, and finite ones, through moe_route, moe_route_dispatch and moe_route_pooled. Oracle: the selection
// with a NaN ranked as -inf (ties by lower id) and each expert selected at most once, so every id is a real expert
// (an id past E would index the dispatch's counts and the pool's demand out of bounds and kill the context); the
// calls leave no CUDA error; the dispatch counts every entry once; the pool's demand counts top_k picks a column.
void test_route_nan(int experts, int top_k, int slots, std::uint32_t seed) {
    constexpr int columns = 4;
    const int entries     = columns * top_k;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> level(-64, 64);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> values(static_cast<std::size_t>(experts + 1) * columns);
    for (auto& v : values) { v = static_cast<float>(level(rng)) / 16.0F; }
    float* const nan_column = values.data() + static_cast<std::size_t>(experts + 1);
    std::fill(nan_column, nan_column + experts + 1, nan); // column 1: every logit and the gate NaN
    float* const few = values.data() + 2 * static_cast<std::size_t>(experts + 1);
    for (int e = 0; e < experts; ++e) {
        if (e % 97 != 3) { few[e] = nan; } // column 2: finite logits at 3, 100, 197, ...: fewer than top_k
    }
    // The pool: the even experts hold slots (slot e / 2), at most `slots` of them.
    std::vector<std::int32_t> table(static_cast<std::size_t>(experts), -1);
    for (int e = 0, s = 0; e < experts && s < slots; e += 2, ++s) { table[static_cast<std::size_t>(e)] = s; }
    const auto oracle = [&](int t, const std::vector<std::int32_t>* pool) {
        std::vector<int> order(static_cast<std::size_t>(experts));
        std::iota(order.begin(), order.end(), 0);
        const float* column = values.data() + static_cast<std::size_t>(t) * (experts + 1);
        const auto rank     = [&](int e) { return std::isnan(column[e]) ? -INFINITY : column[e]; };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rank(a) > rank(b); });
        std::vector<std::int32_t> ids;
        for (const int e : order) {
            if (static_cast<int>(ids.size()) == top_k) { break; }
            if (pool == nullptr) {
                ids.push_back(e);
            } else if ((*pool)[static_cast<std::size_t>(e)] >= 0) {
                ids.push_back((*pool)[static_cast<std::size_t>(e)]);
            }
        }
        return ids;
    };
    const auto alloc = [](std::size_t bytes) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, bytes), "cudaMalloc");
        cuda_check(cudaMemset(p, 0x5A, bytes), "cudaMemset");
        return p;
    };
    const auto make = [&] {
        return infernix::ops::MoeRouting{Tensor(alloc(sizeof(std::int32_t) * entries), DType::I32, {top_k, columns}),
                                         Tensor(alloc(sizeof(float) * entries), DType::FP32, {top_k, columns}),
                                         Tensor(alloc(sizeof(float) * columns), DType::FP32, {columns})};
    };
    const auto words = [](const void* p, std::size_t n) {
        std::vector<std::int32_t> out(n);
        cuda_check(cudaMemcpy(out.data(), p, sizeof(std::int32_t) * n, cudaMemcpyDeviceToHost), "copy");
        return out;
    };
    auto* d_logits = static_cast<float*>(alloc(sizeof(float) * values.size()));
    cuda_check(cudaMemcpy(d_logits, values.data(), sizeof(float) * values.size(), cudaMemcpyHostToDevice), "copy");
    auto* d_table  = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t) * experts));
    auto* d_demand = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t) * (experts + 1)));
    cuda_check(cudaMemcpy(d_table, table.data(), sizeof(std::int32_t) * experts, cudaMemcpyHostToDevice), "copy");
    cuda_check(cudaMemset(d_demand, 0, sizeof(std::int32_t) * (experts + 1)), "memset");
    void* dispatch_base = alloc(infernix::ops::moe_dispatch_bytes(experts, entries));
    auto dispatch       = infernix::ops::carve_moe_dispatch(dispatch_base, experts, entries);
    auto* log           = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t) * entries));
    infernix::ops::MoeRouting plain = make(), fused = make(), pooled = make();
    const Tensor logits(d_logits, DType::FP32, {experts + 1, columns});
    const Tensor slot_of(d_table, DType::I32, {experts});
    infernix::ops::moe_route(logits, top_k, plain, nullptr);
    infernix::ops::moe_route_dispatch(logits, top_k, fused, dispatch, log, nullptr);
    infernix::ops::moe_route_pooled(logits, top_k, slot_of, d_demand, pooled, nullptr);
    const cudaError_t status = cudaDeviceSynchronize();
    check(status == cudaSuccess, "NaN router logits: the routes leave no CUDA error");
    if (status != cudaSuccess) {
        std::fprintf(stderr, "  %s\n", cudaGetErrorString(status));
        return; // a sticky error: nothing further can run in this process
    }
    const auto plain_ids = words(plain.ids.data, static_cast<std::size_t>(entries));
    const auto fused_ids = words(fused.ids.data, static_cast<std::size_t>(entries));
    const auto pool_ids  = words(pooled.ids.data, static_cast<std::size_t>(entries));
    bool plain_ok = true, pool_ok = true;
    for (int t = 0; t < columns; ++t) {
        const auto want      = oracle(t, nullptr);
        const auto want_pool = oracle(t, &table);
        for (int k = 0; k < top_k; ++k) {
            const std::size_t at = static_cast<std::size_t>(t) * top_k + k;
            plain_ok = plain_ok && plain_ids[at] == want[static_cast<std::size_t>(k)];
            pool_ok  = pool_ok && pool_ids[at] == want_pool[static_cast<std::size_t>(k)];
        }
    }
    const auto demand = words(d_demand, static_cast<std::size_t>(experts) + 1);
    std::int64_t demanded = 0;
    for (int e = 0; e < experts; ++e) { demanded += demand[static_cast<std::size_t>(e)]; }
    const auto offsets   = words(dispatch.offsets, static_cast<std::size_t>(experts) + 1);
    const bool fused_ok  = fused_ids == plain_ids && offsets[static_cast<std::size_t>(experts)] == entries;
    const bool demand_ok = demanded == entries;
    std::printf("route NaN E=%d k=%d slots=%d: moe_route %s, moe_route_dispatch %s, moe_route_pooled %s, demand %s\n",
                experts, top_k, slots, plain_ok ? "exact" : "MISMATCH", fused_ok ? "exact" : "MISMATCH",
                pool_ok ? "exact" : "MISMATCH", demand_ok ? "exact" : "MISMATCH");
    check(plain_ok && fused_ok && pool_ok && demand_ok, "NaN router logits select real experts");
    for (void* p : {static_cast<void*>(d_logits), static_cast<void*>(d_table), static_cast<void*>(d_demand),
                    dispatch_base, static_cast<void*>(log), plain.ids.data, plain.weights.data, plain.shared_gate.data,
                    fused.ids.data, fused.weights.data, fused.shared_gate.data, pooled.ids.data, pooled.weights.data,
                    pooled.shared_gate.data}) {
        cudaFree(p);
    }
}

// A shared job through the SSD tier's fetch channel (NVIDIA NVFP4-QAD, design §6.1.3): every one of a layer's 512
// experts routed in a 64-column call, plus the shared job, is 513 jobs, one more than the fetch plan's 512 routed
// experts (kMaxFetch). The shared expert is held in device memory and never fetched; the fetch channel serves the
// routed experts with no host record. Before 2026-11-17 such a call was refused ("experts fetch channel is
// incomplete"), which failed every prompt of about 52 tokens on the exclusive RAM layout.
// Oracle: each routed output (every expert has at most two columns: the narrow route) equals the CPU engine's bits;
// every output, the shared job's wide W4A4 output included, equals the zero-copy reference call's, whatever the
// staging pass or the fetch channel served.
void test_shared_fetch(std::uint32_t seed) {
    constexpr int experts = 512, columns = 64, top_k = 10;
    std::mt19937 rng(seed);
    const std::size_t stride = moe::kRecordBytes;
    std::vector<fixtures::Expert> bank;
    std::vector<moe::ExpertScales> scales;
    for (int e = 0; e < experts; ++e) {
        bank.push_back(fixtures::random_expert(rng, false));
        scales.push_back(bank.back().scales);
    }
    const fixtures::Expert shared_expert = fixtures::random_expert(rng, false);
    std::vector<moe::ExpertScales> all_scales = scales;
    all_scales.push_back(shared_expert.scales);
    auto* d_scales        = device_copy(all_scales);
    auto* d_shared_record = device_copy(shared_expert.record);
    std::uint8_t* host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    for (int e = 0; e < experts; ++e) { std::memcpy(host + stride * e, bank[e].record.data(), moe::kRecordBytes); }
    std::uint8_t* host_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0), "cudaHostGetDevicePointer");
    // Every third expert resident in a frame; every third of the others SSD-only (no host record: only a fetch serves
    // it), the rest read from the pinned bank through the table.
    std::vector<std::int32_t> frames(experts, -1);
    std::vector<std::uint8_t> frame_bytes;
    std::vector<const std::uint8_t*> table(experts, nullptr);
    int resident = 0, ssd_only = 0;
    for (int e = 0; e < experts; ++e) {
        if (e % 3 == 0) {
            frames[e] = resident++;
            frame_bytes.insert(frame_bytes.end(), bank[e].record.begin(), bank[e].record.end());
        } else if (e % 9 == 1) {
            ++ssd_only;
        } else {
            table[e] = host_device + stride * e;
        }
    }
    auto* d_frame_base = device_copy(frame_bytes);
    auto* d_frames     = device_copy(frames);
    auto* d_table      = device_copy(table);

    // Column t's slot k routes expert order[(t * k_count + k) % E]: ten distinct experts per column and every expert
    // routed at least once (640 slots over 512 experts), so the call has 512 routed jobs and the shared one.
    std::vector<int> order(experts);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(top_k) * columns);
    for (int t = 0; t < columns; ++t) {
        for (int k = 0; k < top_k; ++k) {
            ids[static_cast<std::size_t>(t) * top_k + k] = order[static_cast<std::size_t>((t * top_k + k) % experts)];
        }
    }
    std::vector<float> weights(ids.size(), 0.1F), gate(static_cast<std::size_t>(columns), 0.5F);
    auto* d_ids     = device_copy(ids);
    auto* d_weights = device_copy(weights);
    auto* d_gate    = device_copy(gate);
    infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {top_k, columns}),
                                      Tensor(d_weights, DType::FP32, {top_k, columns}), Tensor(d_gate, DType::FP32, {columns})};
    const int entries  = (top_k + 1) * columns;
    const int max_jobs = std::min(experts, top_k * columns) + 1; // 513
    void* d_dispatch   = nullptr;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts + 1, entries)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts + 1, entries);
    const auto x  = fixtures::random_activations(rng, columns);
    auto* d_x     = device_copy(x);

    std::vector<std::uint16_t> expected(static_cast<std::size_t>(moe::kHidden) * top_k * columns);
    for (int i = 0; i < top_k * columns; ++i) {
        const auto y = cpu_column(bank[ids[static_cast<std::size_t>(i)]], &x[static_cast<std::size_t>(i / top_k) * moe::kHidden],
                                  moe::ExpertActivation::kA4);
        std::memcpy(&expected[static_cast<std::size_t>(i) * moe::kHidden], y.data(), moe::kHidden * sizeof(std::uint16_t));
    }

    std::uint8_t* d_staging = nullptr;
    cuda_check(cudaMalloc(&d_staging, stride * 64), "cudaMalloc");
    void* d_workspace = nullptr;
    cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(moe::kFlashNextShape, max_jobs, entries, columns,
                                                                                  moe::ExpertActivation::kA4, moe::WideA16::kExact)),
               "cudaMalloc");
    std::uint16_t* d_out = nullptr;
    cuda_check(cudaMalloc(&d_out, sizeof(std::uint16_t) * moe::kHidden * entries), "cudaMalloc");
    std::uint32_t* error_host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&error_host), 64, cudaHostAllocMapped), "cudaHostAlloc");
    std::uint32_t* error_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&error_device), error_host, 0), "cudaHostGetDevicePointer");
    Responder responder(host, stride);

    struct Config {
        const char* name;
        int slots;
        bool fetched;
    };
    std::vector<std::uint16_t> reference;
    for (const Config config : {Config{"zero-copy reference", 0, false}, Config{"fetch channel, 64 staging slots", 64, true},
                                Config{"fetch channel, 3 staging slots", 3, true}}) {
        infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr, /*shared_job=*/true);
        cuda_check(cudaMemset(d_out, 0xFF, sizeof(std::uint16_t) * moe::kHidden * entries), "cudaMemset");
        infernix::ops::MoeExpertSource source{.frame_base    = d_frame_base,
                                              .frames        = d_frames,
                                              .host_records  = host_device,
                                              .record_stride = stride,
                                              .scales        = d_scales,
                                              .staging_base  = config.slots > 0 ? d_staging : nullptr,
                                              .staging_slots = config.slots};
        source.activation           = moe::ExpertActivation::kA4;
        source.a4_shared_input      = true;
        source.shared_expert        = experts;
        source.shared_record        = d_shared_record;
        source.heartbeat_timeout_ns = kTestHeartbeatTimeoutNs;
        if (config.fetched) {
            source.host_records = nullptr; // only the table, and the fetch channel for its SSD-only experts
            source.host_table   = d_table;
            responder.set(Responder::Mode::kAnswer);
            source.fetch = responder.channel(7);
        }
        *reinterpret_cast<volatile std::uint32_t*>(error_host) = 0;
        source.error = error_device;
        const std::uint64_t requests_before = responder.requests();
        Tensor tx(d_x, DType::BF16, {moe::kHidden, columns});
        Tensor out(d_out, DType::BF16, {moe::kHidden, entries});
        infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
        cuda_check(cudaDeviceSynchronize(), "moe_experts");
        std::vector<std::uint16_t> got(static_cast<std::size_t>(moe::kHidden) * entries);
        cuda_check(cudaMemcpy(got.data(), d_out, got.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "cudaMemcpy");
        const std::uint32_t error = *reinterpret_cast<volatile std::uint32_t*>(error_host);
        const bool routed_ok = std::equal(expected.begin(), expected.end(), got.begin());
        if (reference.empty()) { reference = got; }
        const bool same = got == reference;
        const std::uint64_t requests = responder.requests() - requests_before;
        std::printf("shared job, E=%d T=%d k=%d (%d jobs, %d SSD-only), %s: error word %#x, %llu fetch request(s), routed "
                    "outputs %s the CPU engine's, all outputs %s the reference\n",
                    experts, columns, top_k, max_jobs, ssd_only, config.name, error, static_cast<unsigned long long>(requests),
                    routed_ok ? "equal" : "DIFFER from", same ? "equal" : "DIFFER from");
        check(error == 0, "a 513-job call with a shared job ends without an error word");
        check(routed_ok, "a 513-job call's routed outputs equal the CPU engine's bits");
        check(same, "a 513-job call's outputs, the shared job's included, equal the zero-copy reference's");
        if (config.fetched) { check(requests > 0, "the fetch channel served the SSD-only experts"); }
    }
    cudaFreeHost(error_host);
    for (void* p : {static_cast<void*>(d_out), d_workspace, static_cast<void*>(d_staging), static_cast<void*>(d_x), d_dispatch,
                    static_cast<void*>(d_ids), static_cast<void*>(d_weights), static_cast<void*>(d_gate), static_cast<void*>(d_table),
                    static_cast<void*>(d_frames), static_cast<void*>(d_frame_base), static_cast<void*>(d_shared_record),
                    static_cast<void*>(d_scales)}) {
        cudaFree(p);
    }
    cudaFreeHost(host);
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_layer) {
    if (infernix::test::cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--no-idle") {
        g_idle_checks = IdleChecks::kSkip;
    } else if (argc == 2 && std::string_view(argv[1]) == "--idle-only") {
        g_idle_checks = IdleChecks::kOnly;
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: infernix_offloaded_moe_layer_test [--no-idle | --idle-only]\n");
        return 2;
    }
    try {
        if (g_idle_checks != IdleChecks::kOnly) {
            for (const int entries : {1, 10, 1024, 1025, 40960}) { test_dispatch(512, entries, 100U + entries); }
            test_dispatch(1024, 1024, 31); // every expert slot of the one-CTA kernel
            test_dispatch(3, 1000, 37);    // few experts, long runs per expert
            for (const int columns : {1, 5, 32, 33}) { test_route_dispatch(512, columns, 10, 200U + columns); }
            test_route_dispatch(512, 64, 16, 233); // 1024 entries past the one-kernel column count
            test_route_dispatch(9, 3, 3, 239);     // few experts: lanes past E in every selection
            // The drafter pool's route: every expert pooled (bit-equal to moe_route), the Flash-Next drafter's
            // geometry at 128 and 12 (top_k + 2) slots, a verification-wide call, and few experts.
            test_route_pooled(512, 3, 10, 512, 251);
            test_route_pooled(512, 1, 10, 128, 253);
            test_route_pooled(512, 8, 10, 12, 257);
            test_route_pooled(512, 24, 10, 192, 263);
            test_route_pooled(9, 3, 3, 5, 269);
            // The 122B drafter: 256 experts, top-8, logits read at BF16 (the test's logits are exact in BF16).
            test_route_pooled(256, 3, 8, 256, 271, true);
            test_route_pooled(256, 4, 8, 64, 277, true);
            // NaN router logits (Flash-Next's 512/top-10 with the drafter pool's 128 slots; the 122B's 256/top-8).
            test_route_nan(512, 10, 128, 281);
            test_route_nan(256, 8, 64, 283);
            for (const int columns : {1, 5}) { test_combine_inject(columns, 10, 4, 300U + columns); }
            test_routing_refused();
            test_combine_wide(94080, 8, 4, 96, 311); // the 122B's fitted 94,592-token chunk at INT8 KV's waves
            test_service_column_bound();
            test_service_failure_reported();
            test_service_reset_after_a_stall();
            test_shared_fetch(331); // a shared job beside every expert of a layer: 513 jobs through the fetch channel
        }
        test_layer(12, 1, 10, 7);  // decode: one column, ten experts
        test_layer(24, 8, 10, 11); // the widest forked call: more jobs than one 3-slot pass
        test_layer(9, 5, 3, 13);   // several columns per expert: several passes per job
        test_layer(9, 4, 3, 17);   // MTP verification width
        test_layer(9, 12, 3, 67);  // a call past the fork route, several columns per expert
        test_layer(96, 10, 10, 19); // more misses than the largest cap; publishes a subset of ten columns
        test_layer(400, 64, 10, 23); // more than 256 jobs: the plan ranks in several chunks
        test_layer(512, 512, 10, 29);  // a short prompt's call: ~10 columns per expert, hundreds of narrow jobs
        test_layer(512, 2048, 10, 31); // a wider call: x published from thousands of columns
        // Gated calls past 4,096 columns: the compaction's last partial word, a part-filled lane run, and the widest call.
        for (const auto [width, seed] : {std::pair{4100, 301U}, std::pair{8200, 303U}, std::pair{moe::kMaxCpuWideCallColumns, 307U}}) {
            test_layer(512, width, 3, seed, moe::ExpertActivation::kA4, moe::NarrowA16::kExact, moe::WideA16::kExact, false, true);
        }
        {
            // W4A4 experts sharing their input scales: the narrow jobs of calls of one column and more on the
            // tensor-core narrow kernels (one to eight columns per job, misses staged, forked and CPU-served; wider
            // calls' wide jobs on the wide route): calls of one to three columns, two-request
            // rounds (16 columns), eight lanes (64) and a short prompt's call (512).
            constexpr auto kA4 = moe::ExpertActivation::kA4;
            constexpr auto kNarrow = moe::NarrowA16::kExact;
            constexpr auto kWide = moe::WideA16::kExact;
            test_layer(12, 1, 10, 211, kA4, kNarrow, kWide, true);
            test_layer(16, 2, 10, 231, kA4, kNarrow, kWide, true);
            test_layer(9, 3, 3, 233, kA4, kNarrow, kWide, true); // several columns per expert
            test_layer(24, 3, 10, 235, kA4, kNarrow, kWide, true);
            test_layer(24, 8, 10, 213, kA4, kNarrow, kWide, true);
            test_layer(9, 5, 3, 217, kA4, kNarrow, kWide, true);
            test_layer(9, 4, 3, 219, kA4, kNarrow, kWide, true);
            test_layer(9, 12, 3, 223, kA4, kNarrow, kWide, true);
            test_layer(48, 16, 10, 225, kA4, kNarrow, kWide, true);
            test_layer(96, 64, 10, 227, kA4, kNarrow, kWide, true);
            test_layer(512, 512, 10, 229, kA4, kNarrow, kWide, true);
        }
        if (g_idle_checks != IdleChecks::kOnly) {
            test_tail_skip(48, 1, 10, 7, 401);  // decode: one column, Strata's default rank
            test_tail_skip(48, 6, 10, 5, 403);  // MTP verification width: an expert skips only if every column ranks it low
            test_tail_skip(96, 16, 10, 8, 409); // two verify rows: past the fork route, wide experts never skipped
        }
        // W4A16 experts (§16.2.1): decode, verification, several columns per expert, many misses, and
        // a short prompt's call. The narrow jobs of calls of at most three columns take the row-pair kernels
        // (design §19.3.52), of at most 4,096 the tensor-core narrow kernels (64 before 2026-11-03), a wider call's
        // narrow jobs the dp4a multi-column kernels.
        constexpr auto kA16 = moe::ExpertActivation::kA16;
        test_layer(12, 1, 10, 41, kA16);
        test_layer(16, 2, 10, 45, kA16); // the row-pair kernels' two-column jobs (most of 16 experts take both)
        test_layer(24, 8, 10, 43, kA16);
        test_layer(9, 5, 3, 47, kA16);
        test_layer(9, 4, 3, 53, kA16);
        test_layer(9, 12, 3, 71, kA16);
        test_layer(96, 10, 10, 59, kA16);
        test_layer(512, 512, 10, 61, kA16);
        // Calls of up to 64 columns (several lanes' rounds): narrow jobs on the tensor-core kernels, wider ones wide.
        test_layer(48, 16, 10, 151, kA16);
        test_layer(96, 64, 10, 153, kA16);
        // The tensor-core narrow kernels in the workspace of FP4-Local's default A4 residual wide route.
        constexpr auto kExactNarrow = moe::NarrowA16::kExact;
        constexpr auto kResidualWide = moe::WideA16::kA4Residual;
        test_layer(12, 1, 10, 141, kA16, kExactNarrow, kResidualWide);
        test_layer(24, 8, 10, 143, kA16, kExactNarrow, kResidualWide);
        test_layer(9, 3, 3, 147, kA16, kExactNarrow, kResidualWide);
        // A short prompt's call there: its narrow jobs on the tensor-core kernels (the exact bits; its wide jobs take
        // A4 terms, outside this test), with the x limbs the A4 residual workspace now holds for every width.
        test_layer(512, 512, 10, 149, kA16, kExactNarrow, kResidualWide);
        test_layer(512, 96, 10, 155, kA16, kExactNarrow, kResidualWide);
        // The two-term narrow route (expert-a4-residual-decode): GPU kernels and CPU-served misses alike,
        // for every placement, staging pass, CPU share and SSD-tier read of the configurations above.
        constexpr auto kTwoTerm = moe::NarrowA16::kA4Residual;
        test_layer(12, 1, 10, 81, kA16, kTwoTerm);
        test_layer(24, 8, 10, 83, kA16, kTwoTerm);
        test_layer(9, 5, 3, 87, kA16, kTwoTerm);
        test_layer(9, 12, 3, 89, kA16, kTwoTerm);
        test_layer(96, 10, 10, 91, kA16, kTwoTerm);
        test_layer(512, 512, 10, 93, kA16, kTwoTerm);
        if (g_stall_calls > 0) {
            std::printf("zero down-wait bound: kErrorDownStalled in %d layer configurations (%d calls in all)\n",
                        g_down_stalls, g_stall_calls);
            check(g_down_stalls > 0, "a zero down-wait bound reaches kErrorDownStalled");
            check(g_failed_call_checked, "the failed-call wait check ran (a shared-input W4A4 stall configuration)");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all offloaded_moe layer checks passed\n");
    return 0;
}
