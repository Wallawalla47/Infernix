// The CPU plan of moe_route_dispatch_plan (docs/maintainer/qwen3_8-flash-next-design.md §10.3,
// §19.3.5 S3; moe_layer.cu cpu_plan_body) at Qwen3.5-122B-A10B's routing (256 experts, top-8,
// the shared expert as the last job, BF16 router logits, H 3072) and Qwen3.8-Flash-Next's (512
// experts, top-10, FP32 logits, H 2560), at decode and verification widths (1 to 32 columns).
//
// Each case draws a routing, a residency (frames, streamed records), an optional host table with
// SSD-only experts, tail skip, a column mask and the channel's split parameters (caps, divisors,
// widths, prefill assist). The plan runs twice on the same inputs into buffers prefilled with a
// pattern, so every byte either run writes or leaves is compared.
//
// Oracle: the plan's definition evaluated on the host from the call's own dispatch (the order of
// entries within an expert is unspecified, so each run is checked against the dispatch it produced):
// of the M host-memory misses, the SSD-only misses of at most max_job_columns columns first up to the
// cap, then want = min(cap - n, M - M / d) host-memory ones, the fewest-column ones first and in job
// order within a width; the chosen jobs flagged 1 (tail-skipped ones 2), listed in call->job and the
// request (expert, record, width, columns by their index); with a CPU job every x column at its index in the
// message's buffer, its header, and the sequence in the channel's request; without one nothing at all. Every byte of the
// mapped buffers, cpu_flags and the call's bookkeeping must equal it exactly, in both runs.
// Where both runs produced the same dispatch (always at one column), their bytes are compared directly.
//
// The host's side of a message (CpuMissService) against a device that writes its words in any order: test_messages.

#include "ops/op_family.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cpu/miss_request.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fixtures = infernix::test::offloaded_moe;
namespace moe      = infernix::ops::offloaded_moe;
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
    cuda_check(cudaMalloc(&p, std::max<std::size_t>(1, v.size()) * sizeof(T)), "cudaMalloc");
    if (!v.empty()) { cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy"); }
    return p;
}

template <class T> std::vector<T> host_copy(const T* p, std::size_t n) {
    std::vector<T> v(n);
    if (n > 0) { cuda_check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy"); }
    return v;
}

// pass_common.cuh's CpuCall (wide_expert.h kCpuCallBytes: two words and kMaxCpuJobs job indices).
struct PlanCall {
    std::int32_t pending;
    std::int32_t jobs;
    std::int32_t job[moe::kMaxCpuJobs];
};
static_assert(sizeof(PlanCall) <= moe::wide::kCpuCallBytes, "the call's CPU bookkeeping fits its region");

constexpr std::uint8_t kRequestFill = 0xA5, kXFill = 0x5A, kFlagFill = 0x77, kCallFill = 0x33;

struct Geometry {
    const char* name;
    int experts;
    int top_k;
    bool shared_job;
    infernix::ops::RouterLogits precision;
    moe::ExpertShape shape;
    moe::ExpertActivation activation;
};

// One case's inputs besides the logits (host copies the oracle reads).
struct Case {
    std::vector<std::int32_t> frames;     // [E + 1]
    std::vector<std::int32_t> prefetched; // [E + 1], or empty
    std::vector<std::uint64_t> table;     // [E + 1] host-record addresses (0: SSD-only), or empty
    int tail_skip_rank = 0;
    bool divisor_word      = false; // the channel reads the one-column divisor from a device word
    int one_divisor_device = 0;     // its value (0 or less: pcie_divisor)
    infernix::ops::MoeCpuChannel channel;
    std::vector<std::int32_t> valid; // the column mask's rows, or empty
    int mask_width = 0;
};

// What one run left in the buffers.
struct Run {
    std::vector<std::uint8_t> request, messages, x, flags, call, routing; // messages and x: both buffers
    std::vector<std::int32_t> counts, offsets, entries, jobs;
    std::int32_t job_count = 0;
    std::uint32_t sequence_before = 0;
};

// The plan's definition on the host, from the run's own dispatch: the expected request, x, flags and
// call bytes, starting from the fill patterns.
void oracle(const Geometry& g, const Case& k, int columns, int max_jobs, const std::vector<std::uint16_t>& x,
            const Run& run, Run& want) {
    const int E = g.experts, K = g.top_k;
    const int shared_expert = g.shared_job ? E : -1;
    const int shared_first  = g.shared_job ? columns * K : 0x7FFFFFFF;
    const auto& ch          = k.channel;
    want.request.assign(sizeof(moe::MissRequest), kRequestFill);
    want.messages.assign(run.messages.size(), kRequestFill);
    want.x.assign(run.x.size(), kXFill);
    std::vector<std::int32_t> flags(static_cast<std::size_t>(max_jobs), 0);
    PlanCall call;
    std::memset(&call, kCallFill, sizeof(call));
    const int jobs = std::min(run.job_count, max_jobs);
    const int max_width = ch.max_job_columns;
    const int cap = ch.wide_from > 0 && columns >= ch.wide_from ? ch.wide_jobs : ch.max_jobs;
    // Each job's candidacy: category 0 (none), w (SSD-only, width w) or 8 + w (host memory).
    std::vector<int> cat(static_cast<std::size_t>(jobs), 0);
    int misses = 0;
    for (int j = 0; j < jobs; ++j) {
        const int e = run.jobs[j];
        const bool resident = e == shared_expert || k.frames[e] >= 0 || (!k.prefetched.empty() && k.prefetched[e] >= 0);
        if (resident) { continue; }
        const int first = run.offsets[e], count = run.offsets[e + 1] - first;
        if (k.tail_skip_rank > 0 && count <= moe::kMaxColumns) {
            bool tail = true;
            for (int c = 0; c < count; ++c) {
                const int entry = run.entries[first + c];
                tail = tail && entry < shared_first && entry % K >= k.tail_skip_rank;
            }
            if (tail) {
                flags[j] = 2;
                continue;
            }
        }
        const bool ssd = !k.table.empty() && k.table[e] == 0;
        misses += ssd ? 0 : 1;
        if (count <= max_width) { cat[j] = (ssd ? 0 : moe::kMaxCpuColumns) + count; }
    }
    std::vector<int> chosen; // jobs in slot order
    for (int w = 1; w <= moe::kMaxCpuColumns; ++w) {
        for (int j = 0; j < jobs; ++j) {
            if (cat[j] == w && static_cast<int>(chosen.size()) < cap) { chosen.push_back(j); }
        }
    }
    const int n       = static_cast<int>(chosen.size());
    const int one     = k.divisor_word && columns == 1 ? k.one_divisor_device : ch.one_column_divisor;
    // The link keeps M / one in a one-column call (one > 0), else (M * pcie_share) >> 8 with a share, else
    // M / pcie_divisor (none for 0).
    const int kept    = columns == 1 && one > 0 ? misses / one
                        : ch.pcie_share > 0     ? (misses * ch.pcie_share) >> 8
                        : ch.pcie_divisor > 0   ? misses / ch.pcie_divisor
                                                : 0;
    const int quota   = std::min(cap - n, misses - kept);
    for (int w = 1; w <= moe::kMaxCpuColumns; ++w) {
        for (int j = 0; j < jobs; ++j) {
            if (cat[j] == moe::kMaxCpuColumns + w && static_cast<int>(chosen.size()) - n < quota) { chosen.push_back(j); }
        }
    }
    call.jobs = static_cast<std::int32_t>(chosen.size());
    if (chosen.empty()) {
        call.pending = 0;
    } else {
        // A message: every x column at its own index in the message's buffer, a word that would read as missing as two other NaNs;
        // the fields beside it, and the sequence in the channel's request.
        const std::uint32_t sequence = moe::next_request(run.sequence_before, true);
        const auto buffer            = static_cast<std::size_t>(moe::message_buffer(sequence));
        const std::size_t row        = static_cast<std::size_t>(g.shape.hidden) * sizeof(std::uint16_t);
        std::vector<std::uint32_t> words(static_cast<std::size_t>(columns) * row / sizeof(std::uint32_t));
        std::memcpy(words.data(), x.data(), static_cast<std::size_t>(columns) * row);
        for (auto& w : words) { w = w == moe::kMissingWord ? 0x7FFF7FFFU : w; }
        std::memcpy(want.x.data() + buffer * moe::kMessageColumns * row, words.data(), static_cast<std::size_t>(columns) * row);
        auto* request = reinterpret_cast<moe::MissRequest*>(want.messages.data()) + buffer;
        const auto column_of = [&](int entry) { return moe::wide::entry_column(entry, K, shared_first); };
        for (std::size_t s = 0; s < chosen.size(); ++s) {
            const int j = chosen[s], e = run.jobs[j];
            const int first = run.offsets[e], width = run.offsets[e + 1] - first;
            flags[j]           = 1;
            call.job[s]        = j;
            request->expert[s] = e;
            request->record[s] = k.table.empty() ? 0 : k.table[e];
            request->ncols[s]  = width;
            for (int c = 0; c < width; ++c) { request->column[s][c] = column_of(run.entries[first + c]); }
        }
        request->layer  = ch.layer;
        request->jobs   = static_cast<std::int32_t>(chosen.size());
        request->tiered = k.table.empty() ? 0 : 1;
        request->a8     = 0; // these banks have no 8-bit activation route
        request->a16     = g.activation == moe::ExpertActivation::kA16 ? 1 : 0;
        request->columns = columns;
        reinterpret_cast<moe::MissRequest*>(want.request.data())->sequence = sequence;
        call.pending = static_cast<std::int32_t>(sequence);
    }
    want.flags.resize(flags.size() * sizeof(std::int32_t));
    std::memcpy(want.flags.data(), flags.data(), want.flags.size());
    want.call.assign(moe::wide::kCpuCallBytes, kCallFill);
    std::memcpy(want.call.data(), &call, sizeof(call));
}

void test_geometry(const Geometry& g, int columns, int cases, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const int E = g.experts, K = g.top_k, H = g.shape.hidden;
    const int routed = K * columns, entries = routed + (g.shared_job ? columns : 0);
    const int dispatch_experts = E + (g.shared_job ? 1 : 0);
    const int max_jobs = std::min(E, routed) + (g.shared_job ? 1 : 0);
    // Device inputs and outputs.
    float* d_logits = nullptr;
    cuda_check(cudaMalloc(&d_logits, sizeof(float) * (E + 1) * columns), "cudaMalloc");
    std::int32_t* d_ids = nullptr;
    float *d_weights = nullptr, *d_gate = nullptr;
    cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * routed), "cudaMalloc");
    cuda_check(cudaMalloc(&d_weights, sizeof(float) * routed), "cudaMalloc");
    cuda_check(cudaMalloc(&d_gate, sizeof(float) * columns), "cudaMalloc");
    void* d_dispatch = nullptr;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(dispatch_experts, entries)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, dispatch_experts, entries);
    const std::size_t ws_bytes = infernix::ops::moe_experts_workspace_bytes(g.shape, max_jobs, entries, columns, g.activation);
    void* d_workspace = nullptr;
    cuda_check(cudaMalloc(&d_workspace, ws_bytes), "cudaMalloc");
    const auto layout = moe::wide::carve_experts_workspace(d_workspace, g.shape, max_jobs, entries, columns, g.activation,
                                                           moe::WideA16::kExact);
    std::uint16_t* d_x = nullptr;
    cuda_check(cudaMalloc(&d_x, sizeof(std::uint16_t) * H * columns), "cudaMalloc");
    std::uint8_t* d_dummy = nullptr; // frame base and shared record: addresses only, never read by the plan
    cuda_check(cudaMalloc(&d_dummy, 256), "cudaMalloc");
    std::int32_t *d_frames = nullptr, *d_prefetched = nullptr, *d_divisor = nullptr, *d_valid = nullptr;
    std::uint64_t* d_table = nullptr;
    cuda_check(cudaMalloc(&d_frames, sizeof(std::int32_t) * (E + 1)), "cudaMalloc");
    cuda_check(cudaMalloc(&d_prefetched, sizeof(std::int32_t) * (E + 1)), "cudaMalloc");
    cuda_check(cudaMalloc(&d_table, sizeof(std::uint64_t) * (E + 1)), "cudaMalloc");
    cuda_check(cudaMalloc(&d_divisor, sizeof(std::int32_t)), "cudaMalloc");
    cuda_check(cudaMalloc(&d_valid, sizeof(std::int32_t) * columns), "cudaMalloc");
    // The channel's mapped buffers (as CpuMissService allocates them) and its device counter.
    const auto mapped = [](std::size_t bytes) {
        void* p = nullptr;
        cuda_check(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
        std::memset(p, 0, bytes);
        return p;
    };
    auto* request  = static_cast<moe::MissRequest*>(mapped(sizeof(moe::MissRequest)));
    auto* messages = static_cast<moe::MissRequest*>(mapped(sizeof(moe::MissRequest) * moe::kMessageBuffers));
    const std::size_t x_bytes = sizeof(std::uint16_t) * H * moe::kMessageColumns * moe::kMessageBuffers;
    auto* mx   = static_cast<std::uint16_t*>(mapped(x_bytes));
    auto* cx   = static_cast<std::uint16_t*>(mapped(64)); // the large requests' x: never written here
    auto* cy   = static_cast<std::uint16_t*>(mapped(64));
    auto* done = static_cast<std::uint32_t*>(mapped(64));
    std::uint32_t* d_sequence = nullptr;
    cuda_check(cudaMalloc(&d_sequence, sizeof(std::uint32_t)), "cudaMalloc");
    // Start near the wrap, so that the number's step over it is crossed.
    const std::uint32_t start = (0x7FFFFFFFU - static_cast<std::uint32_t>(cases / 2)) << 1U;
    cuda_check(cudaMemcpy(d_sequence, &start, sizeof(start), cudaMemcpyHostToDevice), "cudaMemcpy");

    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    int planned_cases = 0, published_cases = 0, same_dispatch = 0, multi_chunk = 0, ssd_cases = 0;
    for (int index = 0; index < cases; ++index) {
        // Logits: random, or (every eighth case) each column preferring its own k experts, so that the
        // call has up to T * k distinct jobs (Flash-Next at 32 columns: 320, two ranking chunks).
        std::vector<float> logits(static_cast<std::size_t>(E + 1) * columns);
        for (auto& v : logits) { v = normal(rng); }
        if (index % 8 == 7) {
            for (int t = 0; t < columns; ++t) {
                for (int s = 0; s < K; ++s) {
                    logits[static_cast<std::size_t>(t) * (E + 1) + (t * K + s) % E] += 8.0F + static_cast<float>(s);
                }
            }
        }
        cuda_check(cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy");
        std::vector<std::uint16_t> x(static_cast<std::size_t>(H) * columns);
        for (auto& v : x) { v = static_cast<std::uint16_t>(rng()); }
        for (int n = 0; n < 5; ++n) { // words of all ones, and halves of one
            const int at  = 2 * pick(0, H * columns / 2 - 1);
            x[at]         = 0xFFFF;
            x[at + n % 2] = 0xFFFF;
        }
        cuda_check(cudaMemcpy(d_x, x.data(), x.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice), "cudaMemcpy");

        Case k;
        const double resident = std::vector<double>{0.0, 0.3, 0.7}[static_cast<std::size_t>(index % 3)];
        k.frames.assign(static_cast<std::size_t>(E + 1), -1);
        int frame = 0;
        for (int e = 0; e < E; ++e) { k.frames[e] = unit(rng) < resident ? frame++ : -1; }
        if (unit(rng) < 0.25) {
            k.prefetched.assign(static_cast<std::size_t>(E + 1), -1);
            for (int e = 0; e < E; ++e) { k.prefetched[e] = unit(rng) < 0.1 ? pick(0, 15) : -1; }
        }
        if (unit(rng) < 0.4) {
            k.table.assign(static_cast<std::size_t>(E + 1), 0);
            for (int e = 0; e <= E; ++e) { k.table[e] = unit(rng) < 0.3 ? 0 : 0x10000ULL + 4096ULL * e; }
            ++ssd_cases;
        }
        k.tail_skip_rank = unit(rng) < 0.2 ? pick(1, K - 1) : 0;
        auto& ch         = k.channel;
        ch.request       = request;
        ch.message       = messages;
        ch.message_x     = mx;
        ch.x             = cx;
        ch.y             = cy;
        ch.done          = done;
        ch.sequence      = d_sequence;
        ch.shape         = g.shape; // the service's geometry, which moe_experts requires to equal the source's
        ch.layer         = pick(0, 47);
        ch.max_columns   = moe::kMaxCpuCallColumns;
        ch.max_jobs      = unit(rng) < 0.15 ? moe::kMaxCpuJobs : pick(1, 32);
        ch.pcie_divisor  = pick(0, 4);
        ch.pcie_share    = unit(rng) < 0.3 ? pick(1, 255) : 0; // the fractional link share (INFERNIX_TMP_LINK_SHARE)
        ch.one_column_divisor = pick(0, 2);
        if (unit(rng) < 0.3) {
            k.divisor_word       = true;
            k.one_divisor_device = pick(-1, 3);
            cuda_check(cudaMemcpy(d_divisor, &k.one_divisor_device, sizeof(std::int32_t), cudaMemcpyHostToDevice), "cudaMemcpy");
            ch.one_column_divisor_device = d_divisor;
        }
        ch.max_job_columns = pick(1, moe::kMaxCpuColumns);
        if (unit(rng) < 0.2) {
            ch.wide_from = pick(1, columns);
            ch.wide_jobs = pick(1, moe::kMaxCpuJobs);
        }
        if (g.shared_job && columns > 1 && unit(rng) < 0.3) {
            k.mask_width = columns <= 8 ? columns : 8;
            k.valid.resize(static_cast<std::size_t>(columns / k.mask_width));
            for (auto& v : k.valid) { v = pick(1, k.mask_width); }
            cuda_check(cudaMemcpy(d_valid, k.valid.data(), k.valid.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                       "cudaMemcpy");
        }
        cuda_check(cudaMemcpy(d_frames, k.frames.data(), k.frames.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                   "cudaMemcpy");
        if (!k.prefetched.empty()) {
            cuda_check(cudaMemcpy(d_prefetched, k.prefetched.data(), k.prefetched.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice), "cudaMemcpy");
        }
        if (!k.table.empty()) {
            cuda_check(cudaMemcpy(d_table, k.table.data(), k.table.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice),
                       "cudaMemcpy");
        }

        Run runs[2];
        for (int arm = 0; arm < 2; ++arm) {
            infernix::ops::MoeExpertSource source;
            source.frame_base     = d_dummy;
            source.frames         = d_frames;
            source.record_stride  = 256;
            source.host_table     = k.table.empty() ? nullptr : reinterpret_cast<const std::uint8_t* const*>(d_table);
            source.prefetched     = k.prefetched.empty() ? nullptr : d_prefetched;
            source.activation     = g.activation;
            source.shape          = g.shape;
            source.shared_expert  = g.shared_job ? E : -1;
            source.shared_record  = g.shared_job ? d_dummy : nullptr;
            source.tail_skip_rank = k.tail_skip_rank;
            source.cpu            = ch;
            std::memset(static_cast<void*>(request), kRequestFill, sizeof(moe::MissRequest));
            std::memset(static_cast<void*>(messages), kRequestFill, sizeof(moe::MissRequest) * moe::kMessageBuffers);
            std::memset(mx, kXFill, x_bytes);
            cuda_check(cudaMemset(layout.cpu_flags, kFlagFill, sizeof(std::int32_t) * max_jobs), "cudaMemset");
            cuda_check(cudaMemset(layout.cpu_call, kCallFill, moe::wide::kCpuCallBytes), "cudaMemset");
            Run& run = runs[arm];
            cuda_check(cudaMemcpy(&run.sequence_before, d_sequence, sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
                       "cudaMemcpy");
            infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {K, columns}),
                                              Tensor(d_weights, DType::FP32, {K, columns}),
                                              Tensor(d_gate, DType::FP32, {columns})};
            if (!k.valid.empty()) { routing.mask = {d_valid, k.mask_width}; }
            const Tensor t_logits(d_logits, DType::FP32, {E + 1, columns});
            const Tensor tx(d_x, DType::BF16, {H, columns});
            const Tensor out(d_dummy, DType::BF16, {H, entries});
            const bool planned = infernix::ops::moe_route_dispatch_plan(t_logits, K, routing, dispatch, nullptr, tx, source,
                                                                        max_jobs, d_workspace, out, nullptr, g.precision,
                                                                        g.shared_job);
            cuda_check(cudaDeviceSynchronize(), "moe_route_dispatch_plan");
            check(planned, std::string(g.name) + ": decode and verification widths take the fused plan");
            run.request.assign(reinterpret_cast<const std::uint8_t*>(request),
                               reinterpret_cast<const std::uint8_t*>(request) + sizeof(moe::MissRequest));
            run.messages.assign(reinterpret_cast<const std::uint8_t*>(messages),
                                reinterpret_cast<const std::uint8_t*>(messages + moe::kMessageBuffers));
            run.x.assign(reinterpret_cast<const std::uint8_t*>(mx), reinterpret_cast<const std::uint8_t*>(mx) + x_bytes);
            run.flags = host_copy(reinterpret_cast<const std::uint8_t*>(layout.cpu_flags), sizeof(std::int32_t) * max_jobs);
            run.call  = host_copy(static_cast<const std::uint8_t*>(layout.cpu_call), moe::wide::kCpuCallBytes);
            const auto ids     = host_copy(reinterpret_cast<const std::uint8_t*>(d_ids), sizeof(std::int32_t) * routed);
            const auto weights = host_copy(reinterpret_cast<const std::uint8_t*>(d_weights), sizeof(float) * routed);
            const auto gate    = host_copy(reinterpret_cast<const std::uint8_t*>(d_gate), sizeof(float) * columns);
            run.routing        = ids;
            run.routing.insert(run.routing.end(), weights.begin(), weights.end());
            run.routing.insert(run.routing.end(), gate.begin(), gate.end());
            run.counts    = host_copy(dispatch.counts, static_cast<std::size_t>(dispatch_experts));
            run.offsets   = host_copy(dispatch.offsets, static_cast<std::size_t>(dispatch_experts + 1));
            run.job_count = host_copy(dispatch.job_count, 1)[0];
            run.jobs      = host_copy(dispatch.jobs, static_cast<std::size_t>(run.job_count));
            run.entries   = host_copy(dispatch.entries, static_cast<std::size_t>(run.offsets[dispatch_experts]));

            Run want;
            oracle(g, k, columns, max_jobs, x, run, want);
            const std::string where = std::string(g.name) + " T " + std::to_string(columns) + " case " +
                                      std::to_string(index) + (arm == 1 ? " (run 2)" : " (run 1)");
            check(run.request == want.request, where + ": the channel's request holds the sequence and nothing else");
            check(run.messages == want.messages, where + ": every byte of both messages equals the oracle's");
            check(run.x == want.x, where + ": the message's x columns (and the rest of both buffers) equal the oracle's");
            check(run.flags == want.flags, where + ": cpu_flags equal the oracle's");
            check(run.call == want.call, where + ": the call's bookkeeping equals the oracle's");
            if (arm == 0) {
                const auto* call = reinterpret_cast<const PlanCall*>(want.call.data());
                published_cases += call->jobs > 0 ? 1 : 0;
                multi_chunk += std::min(run.job_count, max_jobs) > 256 ? 1 : 0;
            }
        }
        ++planned_cases;
        const std::string where = std::string(g.name) + " T " + std::to_string(columns) + " case " + std::to_string(index);
        check(runs[0].routing == runs[1].routing && runs[0].counts == runs[1].counts &&
                  runs[0].offsets == runs[1].offsets && runs[0].jobs == runs[1].jobs,
              where + ": both runs route and count identically");
        if (runs[0].entries == runs[1].entries) {
            ++same_dispatch;
            // The second run's message is the other buffer's (a run without a request leaves both alone).
            const auto same = [](const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b, bool swapped) {
                const std::size_t half = a.size() / 2;
                return swapped ? std::equal(a.begin(), a.begin() + half, b.begin() + half) &&
                                     std::equal(a.begin() + half, a.end(), b.begin())
                               : a == b;
            };
            const bool sent = reinterpret_cast<const PlanCall*>(runs[0].call.data())->pending != 0;
            check(same(runs[0].messages, runs[1].messages, sent) && same(runs[0].x, runs[1].x, sent) &&
                      runs[0].flags == runs[1].flags,
                  where + ": on the same dispatch both runs write identical bytes");
            std::vector<std::uint8_t> a = runs[0].call, b = runs[1].call;
            std::memset(a.data(), 0, sizeof(std::int32_t));
            std::memset(b.data(), 0, sizeof(std::int32_t));
            check(a == b, where + ": on the same dispatch both runs list the same CPU jobs");
        }
        if (columns == 1) { check(runs[0].entries == runs[1].entries, where + ": a one-column dispatch is unique"); }
    }
    std::printf("%s T=%d: %d cases (%d published a request, %d with a host table, %d of more than 256 jobs), %d with "
                "the same dispatch in both runs\n",
                g.name, columns, planned_cases, published_cases, ssd_cases, multi_chunk, same_dispatch);
    check(published_cases > 0, std::string(g.name) + ": some cases publish a request");

    for (void* p : {static_cast<void*>(d_logits), static_cast<void*>(d_ids), static_cast<void*>(d_weights),
                    static_cast<void*>(d_gate), d_dispatch, d_workspace, static_cast<void*>(d_x),
                    static_cast<void*>(d_dummy), static_cast<void*>(d_frames), static_cast<void*>(d_prefetched),
                    static_cast<void*>(d_table), static_cast<void*>(d_divisor), static_cast<void*>(d_valid),
                    static_cast<void*>(d_sequence)}) {
        cuda_check(cudaFree(p), "cudaFree");
    }
    for (void* p : {static_cast<void*>(request), static_cast<void*>(messages), static_cast<void*>(mx), static_cast<void*>(cx),
                    static_cast<void*>(cy), static_cast<void*>(done)}) {
        cuda_check(cudaFreeHost(p), "cudaFreeHost");
    }
}

// The host's side of a message (miss_request.h) against a device that writes its words in any order: a thread shuffles them, the
// sequence among them or before all of them, and pauses between some; the x words of a column that no job reads land after the answer
// at times. Large requests come between, which use the other buffers. Every output equals the CPU engine's; and when a request is
// answered, the message before it holds only missing words again.
void test_messages(int requests, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    constexpr int kBank = 4;
    std::vector<fixtures::Expert> bank;
    std::vector<moe::ExpertScales> scales;
    std::uint8_t* records = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&records), kBank * moe::kRecordBytes, cudaHostAllocMapped), "cudaHostAlloc");
    for (int e = 0; e < kBank; ++e) {
        bank.push_back(fixtures::random_expert(rng, false));
        scales.push_back(bank.back().scales);
        std::memcpy(records + e * moe::kRecordBytes, bank.back().record.data(), moe::kRecordBytes);
    }
    struct Word {
        void* at;
        std::uint32_t value;
    };
    const auto write = [](const Word& w) { *static_cast<volatile std::uint32_t*>(w.at) = w.value; };
    const auto pause = [](int microseconds) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(microseconds);
        while (std::chrono::steady_clock::now() < until) {}
    };
    int messages = 0, first = 0, held_back = 0;
    {
        const std::vector<moe::CpuMissService::Layer> layers{{.records = records, .record_stride = moe::kRecordBytes, .scales = scales.data()}};
        moe::CpuMissService service(layers, {.workers = 2, .max_jobs = 4, .max_columns = 64, .cpus = {}});
        const auto channel = service.channel(0);
        const auto x_of = [&](std::uint32_t sequence) {
            return moe::is_message(sequence) ? channel.message_x + static_cast<std::size_t>(moe::message_buffer(sequence)) * moe::kMessageColumns * moe::kHidden
                                             : channel.x;
        };
        std::uint32_t last = 0;
        for (int n = 0; n < requests; ++n) {
            const bool message           = n % 7 != 3 && n % 7 != 4;
            const std::uint32_t sequence = moe::next_request(last, message);
            const int columns = pick(1, 6), jobs = pick(1, 4);
            const auto x = fixtures::random_activations(rng, columns);
            auto& request = message ? channel.message[moe::message_buffer(sequence)] : *channel.request;
            std::vector<Word> words;
            const auto put = [&](auto& field, std::uint32_t v) { words.push_back({&field, v}); };
            put(request.layer, 0); put(request.jobs, static_cast<std::uint32_t>(jobs)); put(request.tiered, 0);
            put(request.a8, 0); put(request.a16, 0); put(request.columns, static_cast<std::uint32_t>(columns));
            std::vector<std::vector<int>> of(static_cast<std::size_t>(jobs));
            std::vector<Word> late;
            std::uint32_t read = 0; // the columns the jobs read
            const int unread   = columns > 1 && pick(0, 2) == 0 ? pick(0, columns - 2) : -1;
            for (int j = 0; j < jobs; ++j) {
                auto& mine = of[static_cast<std::size_t>(j)];
                for (int t = 0; t < columns; ++t) {
                    if (t != unread && (pick(0, 2) != 0 || (t == columns - 1 && mine.empty()))) { mine.push_back(t); }
                }
                for (const int t : mine) { read |= 1U << t; }
                put(request.expert[j], static_cast<std::uint32_t>(j)); put(request.ncols[j], static_cast<std::uint32_t>(mine.size()));
                auto* record = reinterpret_cast<std::uint32_t*>(&request.record[j]);
                put(record[0], 0); put(record[1], 0);
                for (std::size_t c = 0; c < mine.size(); ++c) { put(request.column[j][c], static_cast<std::uint32_t>(mine[c])); }
            }
            auto* to = reinterpret_cast<std::uint32_t*>(x_of(sequence));
            std::vector<std::uint32_t> values(x.size() / 2);
            std::memcpy(values.data(), x.data(), x.size() * sizeof(std::uint16_t));
            for (std::size_t i = 0; i < values.size(); ++i) {
                const bool behind = message && (read >> (2 * i / moe::kHidden) & 1U) == 0;
                (behind ? late : words).push_back({&to[i], values[i]});
            }
            held_back += late.empty() ? 0 : 1;
            const Word start{&channel.request->sequence, sequence};
            if (message) {
                std::shuffle(words.begin(), words.end(), rng);
                const bool before = pick(0, 2) != 0;
                words.insert(before ? words.begin() : words.begin() + pick(0, static_cast<int>(words.size())), start);
                first += before ? 1 : 0;
                ++messages;
                const int stop = pick(0, static_cast<int>(words.size()) - 1);
                for (int i = 0; i < static_cast<int>(words.size()); ++i) {
                    write(words[static_cast<std::size_t>(i)]);
                    if ((i == 0 && before) || i == stop) { pause(pick(1, 60)); }
                }
            } else {
                for (const auto& w : words) { write(w); }
                std::atomic_thread_fence(std::memory_order_release);
                write(start);
            }
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (*reinterpret_cast<const volatile std::uint32_t*>(channel.done) != sequence && std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const std::string where = "request " + std::to_string(n) + (message ? " (a message)" : "");
            if (*reinterpret_cast<const volatile std::uint32_t*>(channel.done) != sequence) {
                check(false, where + ": answered; the service says: " + service.failure());
                break;
            }
            check(*reinterpret_cast<const volatile std::uint32_t*>(channel.status) == 0, where + ": served without an error");
            for (int j = 0; j < jobs; ++j) {
                for (std::size_t c = 0; c < of[static_cast<std::size_t>(j)].size(); ++c) {
                    std::vector<std::uint16_t> want(moe::kHidden);
                    const std::uint16_t* xp[1] = {x.data() + static_cast<std::size_t>(of[static_cast<std::size_t>(j)][c]) * moe::kHidden};
                    std::uint16_t* yp[1]       = {want.data()};
                    const auto& e              = bank[static_cast<std::size_t>(j)];
                    moe::expert_forward(moe::best_cpu_isa(), e.record.data(), e.scales, 1, xp, yp);
                    const std::uint16_t* y = channel.y + (static_cast<std::size_t>(j) * moe::kMaxCpuColumns + c) * moe::kHidden;
                    check(std::equal(want.begin(), want.end(), y),
                          where + ": job " + std::to_string(j) + " column " + std::to_string(c) + " equals the CPU engine's");
                }
            }
            pause(late.empty() ? 0 : 30);
            for (const auto& w : late) { write(w); }
            if (last != 0 && moe::is_message(last)) {
                const auto& before = channel.message[moe::message_buffer(last)];
                const auto empty   = [](const void* p, std::size_t bytes) {
                    const auto* b = static_cast<const std::uint8_t*>(p);
                    return std::all_of(b, b + bytes, [](std::uint8_t v) { return v == 0xFF; });
                };
                check(empty(&before, sizeof(before)) &&
                          empty(x_of(last), sizeof(std::uint16_t) * moe::kHidden * moe::kMessageColumns),
                      where + ": the message before it is empty again when it is answered");
            }
            last = sequence;
        }
        check(service.failure().empty(), "the service still serves: " + service.failure());
    }
    cuda_check(cudaFreeHost(records), "cudaFreeHost");
    check(messages > requests / 2 && first > messages / 3 && held_back > messages / 8, "messages, sequences that land first, late words");
    std::printf("messages: %d of %d requests, %d of them behind their sequence, %d with words that land after the answer\n", messages, requests,
                first, held_back);
}

void test_sequences() {
    std::uint32_t last = 0;
    for (const std::uint32_t at : {0U, 0x7FFFFFFDU << 1U}) {
        last = at;
        for (int n = 0; n < 8; ++n) {
            const std::uint32_t next = moe::next_request(last, n % 3 != 0);
            check(next != 0 && next != moe::kMissingWord - 1U && moe::is_message(next) == (n % 3 != 0), "a sequence says what it is");
            check(last == 0 || moe::message_buffer(next) != moe::message_buffer(last), "consecutive requests use the two buffers in turn");
            last = next;
        }
    }
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_plan) {
    if (infernix::test::cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    try {
        test_sequences();
        test_messages(700, 77);
        const Geometry geometries[] = {
            {"Qwen3.5-122B-A10B (256 experts, top-8, shared job)", 256, 8, true, infernix::ops::RouterLogits::kBf16,
             moe::kQwen3_5_122BShape, moe::ExpertActivation::kA16},
            {"Qwen3.8-Flash-Next (512 experts, top-10)", 512, 10, false, infernix::ops::RouterLogits::kFp32,
             moe::kFlashNextShape, moe::ExpertActivation::kA4},
        };
        std::uint32_t seed = 1;
        for (const auto& g : geometries) {
            for (const int columns : {1, 2, 3, 4, 8, 16, 24, 32}) {
                test_geometry(g, columns, columns == 1 ? 400 : 120, seed++);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all offloaded_moe plan checks passed\n");
    return 0;
}
