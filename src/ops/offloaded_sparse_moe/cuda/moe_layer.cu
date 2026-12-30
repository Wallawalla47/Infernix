// offloaded_sparse_moe on the GPU: routing, device-side dispatch, staging, the CPU and fetch channels, each call's
// expert pass launches, the lossless passes and the combine (docs/maintainer/qwen3_8-flash-next-design.md §8.4-8.5,
// §16.2). The other pass kernels are their own units (passes.h); the exact W4A4 kernels below are nvfp4_pass.cu's.
//
// Expert kernels read each `nvfp4_expert_rg16_v1` record straight from wherever it lives: a device
// frame, or the pinned host bank over PCIe (zero-copy). A gate/up CTA owns two row groups of one
// expert (16 intermediates: exactly one A4 block of h) and a down CTA owns four output row groups,
// so every weight unit is read once per pass of eight columns. Products are dp4a over doubled
// E2M1 codes and the block sums are exact int64, so the outputs equal the CPU engine's bits.
// Experts with more than eight columns in a call take the tensor-core wide route instead
// (wide_expert.h); these kernels skip them.

#include "ops/offloaded_sparse_moe/cuda/pass_common.cuh"
#include "ops/offloaded_sparse_moe/cuda/latent_route.cuh"
#include "infernix/ops/latent_moe.h"
#include "infernix/ops/mxfp8_activation.h"
#include "infernix/ops/mxfp8_product.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <type_traits>

namespace infernix::ops {
namespace {

using moe_nvfp4::launch_pass_mxfp4;
using moe_nvfp4::launch_pass_nvfp4;
using moe_nvfp4::launch_prepare_a16_nmma;
using moe_nvfp4::launch_prepare_a16_rows;
using moe_nvfp4::launch_prepare_a4_nmma;
using moe_nvfp4::launch_prepare_mxfp4;
using moe_nvfp4::launch_ring_prepare;
using moe_tile::launch_encode_x_fp8_a8;
using moe_tile::launch_encode_x_ggml;
using moe_tile::launch_encode_x_ggml_a8;
using moe_tile::launch_encode_x_nvfp4_a8;
using moe_tile::launch_expert_pass_fp8;
using moe_tile::launch_expert_pass_fp8_b16;
using moe_tile::launch_pass_ggml;
using moe_tile::launch_pass_ggml_a8;
using moe_tile::launch_pass_nvfp4_a8;
using moe_tile::launch_plan_ggml;

// testing::moe_forked_calls and moe_lost_forks, by column count (narrow calls: at most 16 columns,
// moe_narrow_call_columns).
constexpr int kForkCountColumns = 16;
std::atomic<std::uint64_t> g_forked_calls[kForkCountColumns + 1] = {}, g_lost_forks[kForkCountColumns + 1] = {};

// ------------------------------------------------------------------------------------- staging


// A CSF record's geometry (csf_record.h) at a bank's expert geometry.
__device__ __forceinline__ csf::Geometry csf_geometry(const moe::ExpertShape& shape) {
    return {2 * shape.intermediate / 16, shape.hidden / 16, shape.hidden / 16, shape.intermediate / 16};
}

// The copy loop of a stage launch over CSF host records: the bank's (MoeExpertSource::host_csf; kTier false) or the
// SSD tier's tagged slots (host_csf_pitch; kTier true: the table in the slot's tail, and .cv loads, as the host
// rewrites its slots). The launch's chunks of every miss (csf::Geometry chunks, each chunk_units() units, so a
// StageBytes range of whole chunks), chunk i of the concatenated misses' chunks by CTA i % gridDim.x as the expanded
// copy keeps them adjacent. Software-pipelined so the host reads never stop: each thread loads its share of the CTA's
// next chunk into registers (16-byte loads, all in flight at once; cp.async from host memory ran ~14x slower) as soon
// as its share of this chunk has landed, before the CTA's barrier, and the CTA expands this chunk from shared memory
// into the miss's destination while they fly; table words are read three chunks ahead. Measured (2026-11-09,
// Flash-Next W4A16, 1-8 columns, against the expanded copy's time): no overlap 1.24-1.26x, the next chunk issued
// after the barrier 1.085-1.09x.
// Its shared memory, declared once by the stage kernel (both forms run in one launch).
struct CsfStageShared {
    static constexpr int kSlots = 4; // table words of the CTA's items k .. k + 3 (written at k - 1, read from k + 1 on)
    // A chunk's bytes from its 128-byte line below to its line above (whole lines, as the expanded copy reads them).
    static constexpr int kBufferBytes = csf::kMaxChunkBytes + 256;
    alignas(16) std::uint8_t buffer[kBufferBytes];
    csf::ChunkScratch scratch;
    std::uint32_t words[kSlots][csf::kMaxChunkRgs + 1];
};
template <bool kTier>
__device__ void stage_csf(const MoeDispatch& dispatch, const MoeExpertSource& source, const int* miss_jobs,
                          std::uint8_t* const* miss_dst, int misses, const StageBytes& bytes, int end,
                          CsfStageShared& shared_state) {
    constexpr int kSlots       = CsfStageShared::kSlots;
    constexpr int kBufferBytes = CsfStageShared::kBufferBytes;
    std::uint8_t* const buffer = shared_state.buffer;
    csf::ChunkScratch& scratch = shared_state.scratch;
    auto& words                = shared_state.words;
    constexpr int kPerThread = (kBufferBytes / 16 + kThreads - 1) / kThreads;
    const csf::Geometry g    = csf_geometry(source.shape);
    const int table_words    = g.table_words();
    const int chunk_bytes    = g.chunk_units() * static_cast<int>(moe::kUnitBytes);
    const int first_begin    = bytes.begin / chunk_bytes, first_count = (end - bytes.begin) / chunk_bytes;
    const int second_begin   = bytes.begin2 / chunk_bytes;
    const int per_miss       = first_count + (bytes.end2 - bytes.begin2) / chunk_bytes;
    const int total          = misses * per_miss;
    const int t              = static_cast<int>(threadIdx.x);
    const int stride         = static_cast<int>(gridDim.x);
    const auto chunk_of      = [&](int i) {
        const int k = i % per_miss;
        return k < first_count ? first_begin + k : second_begin + k - first_count;
    };
    // A miss's record and table (mapped host memory), and the bytes its whole-line reads stay within (records and
    // slots start 4 KiB-aligned).
    const auto record_of = [&](int m) -> const std::uint8_t* {
        const int expert = dispatch.jobs[miss_jobs[m]];
        if constexpr (kTier) {
            return csf::untag(source.host_table[expert]);
        } else {
            return source.host_records + static_cast<std::uint64_t>(expert) * source.record_stride;
        }
    };
    const auto table_of = [&](int m) -> const std::uint32_t* {
        if constexpr (kTier) {
            return reinterpret_cast<const std::uint32_t*>(record_of(m) + csf::slot_table_offset(table_words, source.host_csf_pitch));
        } else {
            return source.host_csf + static_cast<std::size_t>(dispatch.jobs[miss_jobs[m]]) * table_words;
        }
    };
    const auto bound = static_cast<std::uint32_t>(kTier ? source.host_csf_pitch : source.record_stride);
    // Thread t <= chunk_rgs of item i's chunk reads its table word t; 0 for the other threads.
    const auto read_word = [&](int i) -> std::uint32_t {
        if (i >= total || t > csf::kMaxChunkRgs) { return 0; }
        const int c = chunk_of(i);
        if (t > g.chunk_rgs(c)) { return 0; }
        const std::uint32_t* word = table_of(i / per_miss) + g.chunk_first_rg(c) + t;
        return kTier ? __ldcv(word) : __ldcs(word);
    };
    uint4 v[kPerThread];
    int vectors = 0;
    // Issues item i's compressed bytes into v (not waited for), from its table words w: the whole 128-byte lines
    // they touch, within the record's bound.
    const auto line = [](std::uint32_t offset) { return offset & ~127U; };
    const auto issue = [&](int i, const std::uint32_t* w) {
        const std::uint8_t* record = record_of(i / per_miss);
        const std::uint32_t end    = min(line(w[g.chunk_rgs(chunk_of(i))] + 127U), bound);
        const auto* src            = reinterpret_cast<const uint4*>(record + line(w[0]));
        vectors                    = static_cast<int>((end - line(w[0])) / 16);
#pragma unroll
        for (int u = 0; u < kPerThread; ++u) {
            if (t + u * kThreads < vectors) { v[u] = kTier ? __ldcv(src + t + u * kThreads) : __ldcs(src + t + u * kThreads); }
        }
    };
    int i = static_cast<int>(blockIdx.x);
    if (i >= total) { return; }
    if (t <= csf::kMaxChunkRgs) {
        for (int s = 0; s < kSlots - 1; ++s) { words[s][t] = read_word(i + s * stride); }
    }
    __syncthreads();
    issue(i, words[0]);
    for (int k = 0; i < total; i += stride, ++k) {
        const int c = chunk_of(i), m = i / per_miss;
        auto* shared = reinterpret_cast<uint4*>(buffer);
#pragma unroll
        for (int u = 0; u < kPerThread; ++u) {
            if (t + u * kThreads < vectors) { shared[t + u * kThreads] = v[u]; }
        }
        if (i + stride < total) { issue(i + stride, words[(k + 1) % kSlots]); }
        const std::uint32_t ahead = read_word(i + 3 * stride);
        __syncthreads();
        const std::uint32_t* w = words[k % kSlots];
        if (miss_dst[m] != nullptr) { // null: a miss past one pass's slots (the round fails)
            csf::expand_chunk<kThreads>(g, c, w, buffer + (w[0] - line(w[0])), miss_dst[m], scratch); // ends with a barrier
        } else {
            __syncthreads();
        }
        // Item k + 3's words, published by item k + 1's barrier and read by item k + 2's issue.
        if (t <= csf::kMaxChunkRgs) { words[(k + 3) % kSlots][t] = ahead; }
    }
}

// Resolves the record of every job in [job_base, job_base + pass_jobs) and copies the pass's
// non-resident records that are not CPU-served (its misses) to their destinations: the n-th miss in
// job order lands in frame landing[n] when n < landing_slots and landing[n] >= 0 (block 0 logs
// landed[n] = its expert), else it takes the next staging slot (pass_jobs <= slots, so all fit).
// Every CTA ranks the misses with warp ballots; chunk c of the concatenated miss records (each miss's
// `bytes`) is copied by CTA c % gridDim.x, keeping the CTAs' reads adjacent. A fetch-served miss
// (`fetch`, the call's request) is copied from the host's answer once its record has landed; after the
// pass's copies the last CTA to finish stores `consumed` for the request's records up to the pass's
// last one (when bytes.consume).
__global__ void __launch_bounds__(kThreads)
    stage_kernel(MoeDispatch dispatch, MoeExpertSource source, int job_base, int pass_jobs,
                 const std::int32_t* __restrict__ cpu_flags, const std::uint8_t** __restrict__ job_records,
                 FetchCall* __restrict__ fetch, StageBytes bytes) {
    __shared__ int miss_jobs[kMaxPassJobs];
    __shared__ std::uint8_t* miss_dst[kMaxPassJobs];
    __shared__ int warp_misses[kWarps];
    __shared__ int landed_before[offloaded_moe::kMaxLandingSlots + 1]; // landing frames among slots [0, n)
    __shared__ int misses;
    __shared__ CsfStageShared csf_shared; // the CSF copy loops' (stage_csf)
    pdl::enter(); // a programmatic dependent of the plan on the call's own stream
    const int jobs = min(*dispatch.job_count - job_base, pass_jobs);
    if (jobs <= 0) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int landing_slots = source.landing != nullptr ? source.landing_slots : 0;
    // A longer log is only allowed for sliced MXFP4 passes.
    // Each job has a staging slot, so no prefix list is needed.
    const bool compact = landing_slots <= offloaded_moe::kMaxLandingSlots;
    if (threadIdx.x == 0) {
        misses           = 0;
        landed_before[0] = 0;
        if (compact) {
            for (int n = 0; n < landing_slots; ++n) {
                landed_before[n + 1] = landed_before[n] + (source.landing[n] >= 0 ? 1 : 0);
            }
        }
    }
    __syncthreads();
    for (int base = 0; base < jobs; base += blockDim.x) {
        const int j = base + threadIdx.x;
        bool miss = false, resolved = false;
        int expert = 0;
        const std::uint8_t* record = nullptr;
        if (j < jobs && (cpu_flags == nullptr || cpu_flags[job_base + j] == 0)) { // else served by the CPU
            resolved        = true;
            expert                       = dispatch.jobs[job_base + j];
            const std::uint8_t* resident = resident_record(source, expert);
            const int slot = resident == nullptr && source.prefetched != nullptr ? source.prefetched[expert] : -1;
            if (resident != nullptr) {
                record = resident;
            } else if (slot >= 0) { // streamed by the caller (F2)
                record = source.prefetch_base + static_cast<std::uint64_t>(slot) *
                                                    (source.prefetch_stride != 0 ? source.prefetch_stride : frame_pitch(source));
            } else if (source.staging_slots > 0) {
                miss = true;
            } else {
                record = host_record(source, expert);
                // SSD-only and not a CPU job (a fetch channel needs staging): the passes skip it.
                if (record == nullptr) { report_error(source, offloaded_moe::kErrorUnservedRecord); }
            }
        }
        const unsigned ballot = __ballot_sync(0xFFFFFFFFU, miss);
        if (lane == 0) { warp_misses[warp] = __popc(ballot); }
        __syncthreads();
        if (miss) {
            int n = misses + __popc(ballot & ((1U << lane) - 1U));
            for (int v = 0; v < warp; ++v) { n += warp_misses[v]; }
            std::uint8_t* destination;
            if (n < landing_slots && source.landing[n] >= 0) {
                // The frames are the caller's writable pool; frame_base is const for the read routes.
                destination = const_cast<std::uint8_t*>(source.frame_base) +
                              static_cast<std::uint64_t>(source.landing[n]) * frame_pitch(source);
                if (bytes.log && blockIdx.x == 0) { source.landed[n] = expert; }
            } else {
                const int slot = compact ? n - landed_before[min(n, landing_slots)] : n;
                destination    = source.staging_base + static_cast<std::uint64_t>(slot) * frame_pitch(source);
                // One pass (MoeExpertSource::one_pass) whose misses exceed the slots: the round fails, nothing overruns.
                if (slot >= source.staging_slots) {
                    report_error(source, offloaded_moe::kErrorUnservedRecord);
                    destination = nullptr;
                }
            }
            miss_jobs[n] = job_base + j;
            miss_dst[n]  = destination;
            record       = destination;
        }
        if (resolved && bytes.log && blockIdx.x == 0) { job_records[job_base + j] = record; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int v = 0; v < kWarps; ++v) { misses += warp_misses[v]; }
        }
        __syncthreads();
    }
    const int end = bytes.end < 0 ? record_copy_bytes(source) : bytes.end;
    if (source.host_csf != nullptr) {
        stage_csf<false>(dispatch, source, miss_jobs, miss_dst, misses, bytes, end, csf_shared);
        return; // CSF banks have no fetch channel
    }
    // The SSD tier's compressed slots (tagged host_table entries; MoeExpertSource::host_csf_pitch): the misses are
    // partitioned, stably, into the expanded ones [0, expanded) (fetch-served misses among them: the host answers
    // with ring slots) and the compressed ones, which this CTA expands first (their records wait for nothing).
    int expanded = misses;
    if (source.host_csf_pitch != 0 && misses > 0) {
        constexpr int kPer = kMaxPassJobs / kThreads;
        int job[kPer], rank[kPer];
        std::uint8_t* dst[kPer];
        bool compressed[kPer];
        int before = 0; // compressed misses of the earlier rounds
        for (int u = 0; u < kPer; ++u) {
            const int n = u * kThreads + static_cast<int>(threadIdx.x);
            compressed[u] = false;
            if (n < misses) {
                job[u]        = miss_jobs[n];
                dst[u]        = miss_dst[n];
                compressed[u] = fetch_index(fetch, job[u]) < 0 && csf::tagged(source.host_table[dispatch.jobs[job[u]]]);
            }
            const unsigned ballot = __ballot_sync(0xFFFFFFFFU, compressed[u]);
            __syncthreads(); // the last round's counts are read
            if (lane == 0) { warp_misses[warp] = __popc(ballot); }
            __syncthreads();
            rank[u] = before + __popc(ballot & ((1U << lane) - 1U));
            for (int w = 0; w < kWarps; ++w) {
                rank[u] += w < warp ? warp_misses[w] : 0;
                before += warp_misses[w];
            }
        }
        expanded = misses - before;
        __syncthreads(); // every entry is read before any moves
        for (int u = 0; u < kPer; ++u) {
            const int n = u * kThreads + static_cast<int>(threadIdx.x);
            if (n >= misses) { continue; }
            const int at  = compressed[u] ? expanded + rank[u] : n - rank[u];
            miss_jobs[at] = job[u];
            miss_dst[at]  = dst[u];
        }
        __syncthreads();
        if (expanded < misses) {
            stage_csf<true>(dispatch, source, miss_jobs + expanded, miss_dst + expanded, misses - expanded, bytes, end,
                            csf_shared);
        }
    }
    const int first_chunks = (end - bytes.begin + kStageChunk - 1) / kStageChunk;
    const int kChunks      = first_chunks + (bytes.end2 - bytes.begin2 + kStageChunk - 1) / kStageChunk;
    constexpr int kVec    = kStageChunk / 16;
    const int total       = expanded * kChunks;
    // Tier records live in host slots the host rewrites (RAM slots, the fetch ring): .cv loads
    // discard any L2 line of an earlier occupant. The full-mode bank never changes.
    const bool mutable_host = source.host_table != nullptr;
    __shared__ const std::uint8_t* fetched;
    for (int c = blockIdx.x; c < total; c += gridDim.x) {
        const int m = c / kChunks, k = c % kChunks;
        const int offset = k < first_chunks ? bytes.begin + k * kStageChunk : bytes.begin2 + (k - first_chunks) * kStageChunk;
        const int copied = min(kStageChunk, (k < first_chunks ? end : bytes.end2) - offset);
        const int expert = dispatch.jobs[miss_jobs[m]];
        const int f      = fetch_index(fetch, miss_jobs[m]);
        const std::uint8_t* record;
        if (f >= 0) { // uniform in the CTA: one chunk per iteration
            if (threadIdx.x == 0) { fetched = fetch_wait(source, fetch, f); }
            __syncthreads();
            record = fetched;
            __syncthreads();
        } else {
            record = host_record(source, expert);
            if (record == nullptr && threadIdx.x == 0) { report_error(source, offloaded_moe::kErrorUnservedRecord); }
        }
        if (record == nullptr || miss_dst[m] == nullptr) { continue; } // the round fails (error word)
        const auto* src = reinterpret_cast<const uint4*>(record + offset);
        auto* dst = reinterpret_cast<uint4*>(miss_dst[m] + offset);
        const int vectors = copied / 16;
        uint4 v[kVec / kThreads];
#pragma unroll
        for (int u = 0; u < kVec / kThreads; ++u) {
            const int i = threadIdx.x + u * kThreads;
            if (i < vectors) { v[u] = mutable_host ? __ldcv(src + i) : __ldcs(src + i); }
        }
#pragma unroll
        for (int u = 0; u < kVec / kThreads; ++u) {
            const int i = threadIdx.x + u * kThreads;
            if (i < vectors) { dst[i] = v[u]; }
        }
    }
    // The pass's fetch-served records [0, b) of the request are copied once every CTA is here.
    const int b = bytes.consume && fetch != nullptr && fetch->pending != 0
                      ? min(job_base + jobs, fetch->first + fetch->count) - fetch->first
                      : 0;
    if (b > 0) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            if (atomicInc(&fetch->ctas, gridDim.x - 1) == gridDim.x - 1) {
                const std::uint64_t word = static_cast<std::uint64_t>(fetch->pending) << 32U | static_cast<std::uint32_t>(b);
                *reinterpret_cast<volatile std::uint64_t*>(source.fetch.consumed) = word;
                __threadfence_system();
            }
        }
    }
}

// -------------------------------------------------------------------------------------- routing

// A router logit as the route reads it (RouterLogits): as stored, or rounded once to BF16.
__device__ __forceinline__ float router_logit(float value, bool bf16_logits) {
    return bf16_logits ? __bfloat162float(__float2bfloat16_rn(value)) : value;
}

// The order-preserving key of a non-NaN binary32 for the warp's integer max reduction: a > b exactly when
// key(a) > key(b), and -0 and +0 (equal as floats) take one key, so equal values tie on the key too.
__device__ __forceinline__ unsigned route_key(float v) {
    unsigned u = __float_as_uint(v);
    if (u == 0x80000000U) { u = 0U; }
    return (u & 0x80000000U) != 0U ? ~u : (u | 0x80000000U);
}

__device__ __forceinline__ float route_value(unsigned key) {
    return __uint_as_float((key & 0x80000000U) != 0U ? (key & 0x7FFFFFFFU) : ~key);
}

// One warp routes column t: exact top-k by repeated arg-max with lower-id ties, then the weights.
// Every array index is a compile-time constant (unrolled loops), so the values stay in registers;
// the selection and softmax order are fixed. Lane k < top_k returns the k-th selected id. Each
// selection's warp step is two hardware reductions (redux.sync) instead of a five-step shuffle tree:
// the largest key, then the lowest id among the lanes holding it, which is the tree's winner. A NaN logit
// ranks as -inf (key kNegInfKey: below every number, tied with -inf by id), so a column of NaN logits
// (a blown-up hidden state) still selects top_k real experts, at NaN weights, and every id stays below
// `experts`; a selected expert takes key 0 and is never selected again. Finite logits select as before.
// A selected -0 is returned as +0, which changes no weight. A lane's own arg-max is a depth-4 tree over
// its 16 candidates' keys (on a tie the lower index, so the lower id, wins; e >= experts ranks as -inf too,
// and loses every tie to a real expert, whose id is lower: top_k <= experts never reaches it; selected
// experts take key 0, below every candidate, and a lane left with none offers -inf and id 0x7FFFFFFF,
// which loses to any lane holding a candidate: top_k <= experts leaves one): the 16-step compare chain it
// replaced took ~7,400 of the fused route kernel's ~24,000 cycles at decode widths (2026-10-29). Each
// lane computes its own softmax term once; the sum still adds the terms in selection order.
// The selection of one column (the comment above): lane k < top_k receives the k-th winner's id in `chosen` and its
// logit in `selected`; every other lane keeps -inf and 0. With `score`, lane 0 also loads the shared gate's logit
// beside the experts' (route_column's load order). route_column and route_counts_kernel share it, so a count is the
// routing's own winner.
// kPerLane: the experts a lane ranks, 16 for up to 512.
template <int kPerLane = 16>
__device__ __forceinline__ void route_select(const float* __restrict__ column, int experts, int top_k,
                                             bool bf16_logits, float& selected, int& chosen, float* score = nullptr) {
    const int lane = threadIdx.x % 32;
    float values[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        values[i]   = e < experts ? router_logit(column[e], bf16_logits) : -INFINITY;
    }
    if (score != nullptr) { *score = lane == 0 ? router_logit(column[experts], bf16_logits) : 0.0F; }
    constexpr unsigned kNegInfKey = 0x007FFFFFU; // route_key(-INFINITY)
    unsigned key[kPerLane];
    // The keys once every logit is loaded, one select each: a NaN logit (and e >= experts, loaded as -inf) ranks as
    // -inf. Mapping NaN on the loaded values (fmaxf beside each load) had the compiler reuse each load's register
    // at once, so the 16 loads waited for one another, and keeping the experts bound in this select spilled its 16
    // predicates (P2R): the decode route kernel took 7.8 % longer (10.7 against 9.9 us under ncu).
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { key[i] = isnan(values[i]) ? kNegInfKey : route_key(values[i]); }
    // Lane k keeps the k-th selection.
    selected = -INFINITY;
    chosen   = 0;
    for (int k = 0; k < top_k; ++k) {
        unsigned bk[kPerLane / 2];
        int bi[kPerLane / 2];
#pragma unroll
        for (int p = 0; p < kPerLane / 2; ++p) {
            const bool upper = key[2 * p + 1] > key[2 * p];
            bk[p]            = upper ? key[2 * p + 1] : key[2 * p];
            bi[p]            = upper ? 2 * p + 1 : 2 * p;
        }
#pragma unroll
        for (int width = kPerLane / 4; width >= 1; width /= 2) {
#pragma unroll
            for (int p = 0; p < width; ++p) {
                const bool upper = bk[2 * p + 1] > bk[2 * p];
                bk[p]            = upper ? bk[2 * p + 1] : bk[2 * p];
                bi[p]            = upper ? bi[2 * p + 1] : bi[2 * p];
            }
        }
        const unsigned lane_key = bk[0] != 0U ? bk[0] : kNegInfKey;
        const int lane_id       = bk[0] != 0U ? lane + 32 * bi[0] : 0x7FFFFFFF;
        const unsigned top_key  = __reduce_max_sync(0xFFFFFFFFU, lane_key);
        const int best_id       = static_cast<int>(
            __reduce_min_sync(0xFFFFFFFFU, lane_key == top_key ? static_cast<unsigned>(lane_id) : 0x7FFFFFFFU));
        if (lane == k) {
            selected = route_value(top_key);
            chosen   = best_id;
        }
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if (lane + 32 * i == best_id) { key[i] = 0U; }
        }
    }
}

template <int kPerLane = 16>
__device__ __forceinline__ int route_column(const float* __restrict__ logits, int experts, int top_k, int t,
                                            bool bf16_logits, std::int32_t* __restrict__ ids,
                                            float* __restrict__ weights, float* __restrict__ shared_gate) {
    const int lane      = threadIdx.x % 32;
    const float* column = logits + static_cast<std::size_t>(t) * (experts + 1);
    float score         = 0.0F;
    float selected      = -INFINITY;
    int chosen          = 0;
    route_select<kPerLane>(column, experts, top_k, bf16_logits, selected, chosen, &score);
    // softmax over all experts then renormalized over the selected ones equals the softmax of the
    // selected logits. Every lane sums them in selection order.
    const float top  = __shfl_sync(0xFFFFFFFFU, selected, 0);
    const float term = expf(selected - top);
    float sum        = 0.0F;
    for (int k = 0; k < top_k; ++k) { sum += __shfl_sync(0xFFFFFFFFU, term, k); }
    if (lane < top_k) {
        ids[static_cast<std::size_t>(t) * top_k + lane]     = chosen;
        weights[static_cast<std::size_t>(t) * top_k + lane] = term / sum;
    }
    if (lane == 0) { shared_gate[t] = 1.0F / (1.0F + expf(-score)); }
    return chosen;
}

__global__ void route_kernel(const float* __restrict__ logits, int experts, int columns, int top_k,
                             bool bf16_logits, std::int32_t* __restrict__ ids, float* __restrict__ weights,
                             float* __restrict__ shared_gate) {
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp < columns) { route_column(logits, experts, top_k, warp, bf16_logits, ids, weights, shared_gate); }
}

// moe_route_counts: each warp selects one column's winners (route_select) and adds them into stripe blockIdx.x % 32 of
// the counters; stripes keep the atomics of different CTAs on different words (one shared array regressed the
// 4,096-column first-K case 2x, candidates RX-99).
constexpr int kRouteCountStripes = 32;
__global__ void route_counts_kernel(const float* __restrict__ logits, int experts, int columns, int top_k,
                                    bool bf16_logits, std::int32_t* __restrict__ stripes) {
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= columns) { return; }
    float selected = -INFINITY;
    int chosen     = 0;
    route_select(logits + static_cast<std::size_t>(warp) * (experts + 1), experts, top_k, bf16_logits, selected,
                 chosen);
    if (static_cast<int>(threadIdx.x % 32) < top_k) {
        atomicAdd(stripes + (blockIdx.x % kRouteCountStripes) * experts + chosen, 1);
    }
}

// Expert e's count: the sum of its stripe words, in stripe order.
__global__ void route_counts_merge_kernel(const std::int32_t* __restrict__ stripes, int experts,
                                          std::int32_t* __restrict__ counts) {
    pdl::enter();
    const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= experts) { return; }
    std::int32_t sum = 0;
    for (int s = 0; s < kRouteCountStripes; ++s) { sum += stripes[s * experts + e]; }
    counts[e] = sum;
}

// The drafter pool (candidates §22 VM-01): one warp routes column t over the experts with a
// slot (moe_route_pooled). It walks route_column's arg-max order (same reductions, ties and clearing); a pick
// without a slot is cleared and skipped, so the restricted selection is the top_k experts with a slot in that
// order, and its weights are route_column's arithmetic over them. Whether a pick has a slot comes from its
// owner lane's bit mask (one shuffle; the table is read once, coalesced), and the selected experts' slots are
// read after the walk. The first top_k picks, slot or not, are the column's demand. As there, a NaN logit
// ranks as -inf and a pick is never picked again (its key becomes 0, below every candidate), so every pick is
// a real expert: `experts` picks walk each expert once.
__device__ __forceinline__ void route_pooled_column(const float* __restrict__ logits, int experts, int top_k, int t,
                                                    bool bf16_logits, const std::int32_t* __restrict__ slot_of,
                                                    std::int32_t* __restrict__ demand, std::int32_t* __restrict__ ids,
                                                    float* __restrict__ weights, float* __restrict__ shared_gate) {
    const int lane      = threadIdx.x % 32;
    const float* column = logits + static_cast<std::size_t>(t) * (experts + 1);
    constexpr int kPerLane = 16;
    float values[kPerLane];
    unsigned pooled = 0U; // bit i: expert lane + 32 i has a slot
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        values[i]   = e < experts ? router_logit(column[e], bf16_logits) : -INFINITY;
        if (e < experts && __ldg(slot_of + e) >= 0) { pooled |= 1U << i; }
    }
    const float score = lane == 0 ? router_logit(column[experts], bf16_logits) : 0.0F;
    // route_column's keys, after every load: a NaN logit (and e >= experts, loaded as -inf) ranks as -inf
    // (kNegInfKey), a pick takes key 0, below every candidate. A lane's ties keep the lower id (its experts are
    // walked in id order), so e >= experts loses every tie to a real expert and `experts` picks never reach it.
    constexpr unsigned kNegInfKey = 0x007FFFFFU; // route_key(-INFINITY)
    unsigned key[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { key[i] = isnan(values[i]) ? kNegInfKey : route_key(values[i]); }
    float selected = -INFINITY;
    int chosen     = -1; // lane k: the k-th selected expert
    int wish       = -1; // lane k: the k-th unrestricted pick
    int taken      = 0;
    for (int pick = 0; taken < top_k && pick < experts; ++pick) {
        unsigned best_key = 0U;
        int best_id       = 0x7FFFFFFF;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if (key[i] > best_key) {
                best_key = key[i];
                best_id  = lane + 32 * i;
            }
        }
        const unsigned top_key = __reduce_max_sync(0xFFFFFFFFU, best_key);
        best_id = static_cast<int>(
            __reduce_min_sync(0xFFFFFFFFU, best_key == top_key ? static_cast<unsigned>(best_id) : 0x7FFFFFFFU));
        const float best = route_value(top_key);
        if (lane == pick) { wish = best_id; }
        const unsigned owner = __shfl_sync(0xFFFFFFFFU, pooled, best_id % 32);
        if ((owner >> (best_id / 32)) & 1U) {
            if (lane == taken) {
                selected = best;
                chosen   = best_id;
            }
            ++taken;
        }
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if (lane + 32 * i == best_id) { key[i] = 0U; }
        }
    }
    const float top = __shfl_sync(0xFFFFFFFFU, selected, 0);
    float sum       = 0.0F;
    for (int k = 0; k < top_k; ++k) { sum += expf(__shfl_sync(0xFFFFFFFFU, selected, k) - top); }
    if (lane < top_k) {
        // A selection the walk could not fill (fewer than top_k experts with a slot: a caller error) takes
        // slot 0 at weight 0.
        ids[static_cast<std::size_t>(t) * top_k + lane]     = chosen >= 0 ? __ldg(slot_of + chosen) : 0;
        weights[static_cast<std::size_t>(t) * top_k + lane] = chosen >= 0 ? expf(selected - top) / sum : 0.0F;
    }
    // Each lane's pick has its slot bit in its owner lane's mask (shuffled from that lane).
    const unsigned owner = __shfl_sync(0xFFFFFFFFU, pooled, wish >= 0 ? wish % 32 : 0);
    if (lane < top_k && wish >= 0) {
        atomicAdd(demand + wish, 1);
        if (((owner >> (wish / 32)) & 1U) == 0U) { atomicAdd(demand + experts, 1); }
    }
    if (lane == 0) { shared_gate[t] = 1.0F / (1.0F + expf(-score)); }
}

// The drafter pool: the pool's slot-table writes and demand drain (moe_pool_write, moe_pool_drain).
__global__ void pool_write_kernel(std::int32_t* __restrict__ slot_of, MoePoolWrites writes) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < writes.count) { slot_of[writes.expert[i]] = writes.value[i]; }
}

__global__ void pool_drain_kernel(std::int32_t* __restrict__ demand, std::int32_t* __restrict__ host, int n) {
    for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
        host[i]   = demand[i];
        demand[i] = 0;
    }
}

__global__ void route_pooled_kernel(const float* __restrict__ logits, int experts, int columns, int top_k,
                                    bool bf16_logits, const std::int32_t* __restrict__ slot_of,
                                    std::int32_t* __restrict__ demand, std::int32_t* __restrict__ ids,
                                    float* __restrict__ weights, float* __restrict__ shared_gate) {
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp < columns) {
        route_pooled_column(logits, experts, top_k, warp, bf16_logits, slot_of, demand, ids, weights, shared_gate);
    }
}

// ------------------------------------------------------------------------------------- dispatch

// Calls of at most this many entries are dispatched by one CTA; the dispatch serves at most this
// many experts (one scan thread each).
constexpr int kDispatchThreads = 1024;

// A copy of the dispatch in the shared memory of the CTA that makes it, for a plan in the same CTA (HeldTables); null: none.
struct DispatchCopy {
    std::int32_t* jobs      = nullptr; // [kDispatchThreads]
    std::int32_t* entries   = nullptr; // [kDispatchThreads]
    std::int32_t* job_count = nullptr;
};

// The dispatch scan, shared by both routes. Thread e of a 1024-thread CTA holds count c of expert e
// (0 for e >= experts). It writes offsets (exclusive scan, offsets[experts] = total), the scatter
// cursors (in global or shared memory), the job list in ascending expert id and the job count.
// Inclusive scans of the counts and of the used flags run within each warp by shuffles, then
// across the warp totals (in the caller's shared `warp_totals`); the results are integers, so any
// scan order gives the same values. With `split` > 0 an expert of c entries has ceil(c / split) jobs
// (MoeDispatch::split_columns), the scan counting them.
__device__ __forceinline__ void dispatch_scan(int c, int experts, int split, std::int32_t* __restrict__ offsets,
                                              std::int32_t* cursor, std::int32_t* __restrict__ jobs,
                                              std::int32_t* __restrict__ job_count,
                                              std::int32_t (&warp_totals)[2][kDispatchThreads / 32], DispatchCopy copy = {}) {
    const int e = threadIdx.x, lane = e % 32, warp = e / 32;
    const int parts = split > 0 ? (c + split - 1) / split : (c > 0 ? 1 : 0);
    int sum = c, used = parts;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int s = __shfl_up_sync(0xFFFFFFFFU, sum, offset);
        const int u = __shfl_up_sync(0xFFFFFFFFU, used, offset);
        if (lane >= offset) {
            sum += s;
            used += u;
        }
    }
    if (lane == 31) {
        warp_totals[0][warp] = sum;
        warp_totals[1][warp] = used;
    }
    __syncthreads();
    if (warp == 0) {
        int s = warp_totals[0][lane], u = warp_totals[1][lane];
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int ps = __shfl_up_sync(0xFFFFFFFFU, s, offset);
            const int pu = __shfl_up_sync(0xFFFFFFFFU, u, offset);
            if (lane >= offset) {
                s += ps;
                u += pu;
            }
        }
        warp_totals[0][lane] = s;
        warp_totals[1][lane] = u;
    }
    __syncthreads();
    if (warp > 0) {
        sum += warp_totals[0][warp - 1];
        used += warp_totals[1][warp - 1];
    }
    if (e < experts) {
        offsets[e] = sum - c;
        cursor[e]  = sum - c;
        for (int part = 0; part < parts; ++part) {
            jobs[used - parts + part] = e | part << 16;
            if (copy.jobs != nullptr) { copy.jobs[used - parts + part] = e | part << 16; }
        }
    }
    if (e == experts - 1) {
        offsets[experts] = sum;
        *job_count       = used;
        if (copy.job_count != nullptr) { *copy.job_count = used; }
    }
}

// Whether column t is live under the call's mask (MoeColumnMask).
__device__ __forceinline__ bool column_live(const MoeColumnMask& mask, int t) {
    return t % mask.width < mask.valid[t / mask.width];
}

// Whether entry i (routed entries t * top_k + slot, then a shared job's routed + t) belongs to a
// live column; every entry is live without a mask (kMasked false).
template <bool kMasked>
__device__ __forceinline__ bool entry_live(const MoeColumnMask& mask, int i, int routed, int top_k) {
    if constexpr (!kMasked) {
        return true;
    } else {
        return column_live(mask, i < routed ? i / top_k : i - routed);
    }
}

// The whole dispatch of a call of at most kDispatchThreads entries in one CTA: the count with
// shared atomics (so no array needs clearing between calls and no memset node precedes it), the
// scan, the scatter, and the optional route-log copy of the ids. Same results as the three-kernel
// route below.
// The caller has cleared `count` and synchronized; thread i < entries holds entry i's expert `id`
// and whether it is `live` (a masked column's entry is logged but not dispatched). `routed` of the
// entries are routed (the route log takes them); a shared job's follow.
__device__ __forceinline__ void dispatch_small(int id, bool live, int entries, int routed, int experts,
                                               const MoeDispatch& dispatch, std::int32_t* __restrict__ route_log,
                                               std::int32_t (&count)[kDispatchThreads],
                                               std::int32_t (&cursor)[kDispatchThreads],
                                               std::int32_t (&warp_totals)[2][kDispatchThreads / 32], DispatchCopy copy = {}) {
    const int i = threadIdx.x;
    if (i < entries) {
        if (live) { atomicAdd(&count[id], 1); }
        if (route_log != nullptr && i < routed) { route_log[i] = id; }
    }
    __syncthreads();
    const int c = count[i];
    if (i < experts) { dispatch.counts[i] = c; }
    dispatch_scan(c, experts, dispatch.split_columns, dispatch.offsets, cursor, dispatch.jobs, dispatch.job_count,
                  warp_totals, copy);
    __syncthreads();
    if (i < entries && live) {
        const int at         = atomicAdd(&cursor[id], 1);
        dispatch.entries[at] = i;
        if (copy.entries != nullptr) { copy.entries[at] = i; }
    }
}

// The dispatch's entry i: a routed id, or (i >= routed) the shared job's expert.
__device__ __forceinline__ int entry_expert(const std::int32_t* __restrict__ ids, int i, int routed, int shared_expert) {
    return i < routed ? ids[i] : shared_expert;
}

template <bool kMasked>
__global__ void __launch_bounds__(kDispatchThreads)
    dispatch_small_kernel(const std::int32_t* __restrict__ ids, int entries, int routed, int shared_expert,
                          int experts, MoeDispatch dispatch, std::int32_t* __restrict__ route_log,
                          MoeColumnMask mask, int top_k) {
    __shared__ std::int32_t count[kDispatchThreads];
    __shared__ std::int32_t cursor[kDispatchThreads];
    __shared__ std::int32_t warp_totals[2][kDispatchThreads / 32];
    pdl::enter(); // launched as a programmatic dependent of the route
    const int i = threadIdx.x;
    count[i]    = 0;
    __syncthreads();
    dispatch_small(i < entries ? entry_expert(ids, i, routed, shared_expert) : 0,
                   !kMasked || (i < entries && entry_live<kMasked>(mask, i, routed, top_k)), entries, routed, experts,
                   dispatch, route_log, count, cursor, warp_totals);
}

// Calls of at most this many columns (and kDispatchThreads entries) route and dispatch in one CTA,
// one warp per column: the dispatch reads the ids from shared memory, with no kernel boundary
// between the two. Same results as route_kernel followed by dispatch_small_kernel.
constexpr int kRouteDispatchColumns = kDispatchThreads / 32;

template <bool kMasked>
__global__ void __launch_bounds__(kDispatchThreads)
    route_dispatch_kernel(const float* __restrict__ logits, int experts, int columns, int top_k,
                          bool bf16_logits, bool shared_job, std::int32_t* __restrict__ ids,
                          float* __restrict__ weights, float* __restrict__ shared_gate, MoeDispatch dispatch,
                          std::int32_t* __restrict__ route_log, MoeColumnMask mask) {
    __shared__ std::int32_t count[kDispatchThreads];
    __shared__ std::int32_t cursor[kDispatchThreads];
    __shared__ std::int32_t routed[kDispatchThreads];
    __shared__ std::int32_t warp_totals[2][kDispatchThreads / 32];
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int i = threadIdx.x, warp = i / 32, lane = i % 32;
    count[i]    = 0;
    if (warp < columns) {
        const int id = route_column(logits, experts, top_k, warp, bf16_logits, ids, weights, shared_gate);
        if (lane < top_k) { routed[warp * top_k + lane] = id; }
    }
    __syncthreads();
    const int routed_entries = columns * top_k, entries = routed_entries + (shared_job ? columns : 0);
    dispatch_small(i < entries ? (i < routed_entries ? routed[i] : experts) : 0,
                   !kMasked || (i < entries && entry_live<kMasked>(mask, i, routed_entries, top_k)), entries,
                   routed_entries, experts + (shared_job ? 1 : 0), dispatch, route_log, count, cursor, warp_totals);
}

template <bool kMasked>
__global__ void count_kernel(const std::int32_t* __restrict__ ids, int entries, int routed, int shared_expert,
                             std::int32_t* __restrict__ counts, std::int32_t* __restrict__ route_log,
                             MoeColumnMask mask, int top_k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < entries) {
        const int id = entry_expert(ids, i, routed, shared_expert);
        if (entry_live<kMasked>(mask, i, routed, top_k)) { atomicAdd(&counts[id], 1); }
        if (route_log != nullptr && i < routed) { route_log[i] = id; }
    }
}

// One CTA: the dispatch scan of the counts into offsets, job list and scatter cursors.
__global__ void __launch_bounds__(kDispatchThreads)
    scan_kernel(const std::int32_t* __restrict__ counts, int experts, std::int32_t* __restrict__ offsets,
                std::int32_t* __restrict__ cursor, std::int32_t* __restrict__ jobs,
                std::int32_t* __restrict__ job_count) {
    __shared__ std::int32_t warp_totals[2][kDispatchThreads / 32];
    const int e = threadIdx.x;
    dispatch_scan(e < experts ? counts[e] : 0, experts, 0, offsets, cursor, jobs, job_count, warp_totals);
}

template <bool kMasked>
__global__ void scatter_kernel(const std::int32_t* __restrict__ ids, int entries, int routed, int shared_expert,
                               std::int32_t* __restrict__ cursor, std::int32_t* __restrict__ out,
                               MoeColumnMask mask, int top_k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < entries && entry_live<kMasked>(mask, i, routed, top_k)) {
        out[atomicAdd(&cursor[entry_expert(ids, i, routed, shared_expert)], 1)] = i;
    }
}

#include "ops/offloaded_sparse_moe/cuda/lossless_expert.cuh"

// One pass of the narrow kernels in the source's arithmetic, for a call of `columns` columns. W4A4
// jobs of a bank whose experts share their gate and up input scales take the tensor-core narrow kernels in calls of
// at most kMaxColumns, and at Qwen4-35B-A3B's geometry in every call (narrow_a4_mma.cuh; design §19.3.53 for the row
// pairs they replaced), else the one-column
// kernels (one pass per column over the
// staged weights); W4A16 jobs at Flash-Next's geometry the row-pair kernels in calls of at most kA16RowsMaxColumns
// columns (narrow_rows_a16.cuh), the tensor-core narrow kernels in calls of at most kMaxColumns (narrow_a16_mma.cuh);
// W4A16 jobs
// under NarrowA16::kA4Residual the two-term one-column kernels; other W4A16
// jobs take them in calls of at most kA16OneColumnCalls columns, else the multi-column kernels, and
// ring calls (moe::wide::ring_call: the workspace has their x_acts) the narrow ring. Under NarrowA16::kA8
// a call of at most kA8MaxCallColumns columns runs every W4A16 job on the 8-bit kernels
// (nvfp4_expert_a8.cuh), whatever its column count, the ring's calls included; with WideA16::kA8 a wider call
// runs its jobs of at most kMaxColumns columns there (the wide route takes the others). A GGUF import's or
// block-FP8 bank runs its own kernels (a GGUF bank's 8-bit route likewise, its wide jobs on its own 8-bit
// tiles). `part` launches only the gate/up or the down matrix (a split forked call; both by default).
void launch_pass(int columns, const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                 const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                 const moe::wide::ExpertsWorkspace& layout, int columns_out, bf16* outputs, cudaStream_t stream,
                 PassPhase phase = PassPhase::All, PassPart part = PassPart::Both) {
    // Wide calls (more than kMaxColumns columns, moe::route_width; a block-FP8 bank's fp8_wide_call) were planned by
    // moe_experts. A split call's jobs are all narrow.
    const bool wide = dispatch.split_columns == 0 && moe::route_width(source, columns) > moe::kMaxColumns;
    // An in-place pass ran no stage kernel, so job_records holds no record (moe_experts' in_place): only the NVFP4
    // narrow kernels resolve each record themselves, through pass_record. The block-FP8, GGUF and wide kernels read
    // job_records[job] directly, and would read whatever an earlier call left there.
    require((phase != PassPhase::InPlace && phase != PassPhase::InPlaceFrameless) ||
                (!wide && !ggml_bank(source) && source.ggml.gate_up_format == QType::NVFP4_MUL) || fp8_b16_call(source, columns),
            "an in-place pass reached a route whose kernels read staged records");
    const bool exact_narrow = source.wide_a16 == moe::WideA16::kBf16Wide; // its jobs of at most kMixedExactColumns columns: the exact pass
    if (mxfp4_bank(source) && (source.wide_a16 == moe::WideA16::kBf16 || exact_narrow)) {
        require((flags == nullptr || exact_narrow) && phase == PassPhase::All && part == PassPart::Both,
                "experts: the BF16 prompt route computes whole passes on the GPU");
        moe_nvfp4::launch_pass_mxfp4_b16(dispatch, source, top_k, job_records, base, jobs, layout, outputs, stream, columns);
        if (!exact_narrow) { return; }
    }
    if (mxfp4_bank(source)) { // every job of the call, whatever its column count (no wide route)
        launch_pass_mxfp4(dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase, part,
                          columns);
        return;
    }
    if (fp8_b16_call(source, columns)) {
        launch_expert_pass_fp8_b16(x, columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase, part);
        return;
    }
    if (source.ggml.gate_up_format == QType::FP8_E4M3FN_B128) {
        launch_expert_pass_fp8(dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase,
                               fp8_wide_call(source, columns) ? columns_out : 0, part);
        return;
    }
    if (ggml_bank(source)) {
        if (a8_call(source, columns)) { // every job of the call (a wide call's wide jobs on the 8-bit tiles)
            launch_pass_ggml_a8(dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase,
                                part, a8_wide_call(source, columns));
            return;
        }
        launch_pass_ggml(x, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase,
                         wide ? columns_out : 0, columns, part);
        return;
    }
    if (nvfp4_a8_call(source, columns)) { // every job of the call, whatever its column count; no ring
        launch_pass_nvfp4_a8(dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase,
                             part);
        return;
    }
    if (nvfp4_a8_wide_call(source, columns)) { // the narrow jobs; moe::wide::run_pass the others
        launch_pass_nvfp4_a8(dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase,
                             part, true);
        return;
    }
    launch_pass_nvfp4(columns, x, dispatch, source, top_k, job_records, flags, base, jobs, layout, columns_out,
                      outputs, stream, phase, part);
}

// ------------------------------------------------------------------------------ CPU-served misses

// CTAs of cpu_wait_kernel: CTA c places the outputs of jobs c, c + kWaitCtas, ..., so the mapped
// reads of several jobs are in flight at once.
constexpr int kWaitCtas = offloaded_moe::kMaxCpuJobs < 8 ? offloaded_moe::kMaxCpuJobs : 8;

// One CTA picks the CPU jobs: of the call's M misses, want = min(cap, M - M / d) of
// those with at most max_job_columns columns, the fewest-column ones first and, within a width, in
// job order; cap is max_jobs, or wide_jobs for calls of at least wide_from columns (prefill
// assist); d is pcie_divisor, or one_column_divisor (when set) in a one-column call (none for d = 0);
// with pcie_share > 0 the stage keeps (M * pcie_share) >> 8 instead of M / pcie_divisor, and in calls of at
// least wide_share_from columns (M * wide_share) >> 8.
// Each thread ranks its jobs among their width with warp ballots, so no thread walks the
// job list. The chosen jobs are marked in cpu_flags and listed in that order in call->job and the
// request. The x columns they read are published compacted, in column order (the request names
// them by compact index), then the request's sequence after a system-scope fence.
// The CPU plan of one call by the threads [0, kThreads) of a CTA: the plan kernel's whole CTA, or
// (Named) the first kThreads threads of the fused route kernel, which synchronize on a named barrier.
template <bool Named>
__device__ __forceinline__ void plan_barrier() {
    if constexpr (Named) {
        asm volatile("bar.sync 1, %0;" ::"n"(kThreads) : "memory");
    } else {
        __syncthreads();
    }
}

// What a request's column says beside its index: the service adds the experts' low-rank terms to it.
__device__ __forceinline__ int adapted_flag(const MoeExpertSource& source, int column) {
    return (source.lora.terms != nullptr || source.lora.h != nullptr) && source.lora.experts && !source.lora.always_only && expert_lora::column_on(source.lora.lanes, column)
               ? offloaded_moe::kAdaptedColumn
               : 0;
}

// A message's words (miss_request.h): each stored once, and never as kMissingWord.
__device__ __forceinline__ void send_word(void* to, std::uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(to), "r"(v) : "memory");
}
__device__ __forceinline__ void send_x(uint4* to, uint4 v) {
    // Two BF16 NaNs either way.
    const auto word = [](std::uint32_t w) { return w == offloaded_moe::kMissingWord ? 0x7FFF7FFFU : w; };
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(to), "r"(word(v.x)), "r"(word(v.y)), "r"(word(v.z)),
                 "r"(word(v.w)) : "memory");
}
__device__ __forceinline__ uint4* message_x(const MoeCpuChannel& channel, std::uint32_t sequence, int hidden) {
    return reinterpret_cast<uint4*>(channel.message_x + static_cast<std::size_t>(offloaded_moe::message_buffer(sequence)) *
                                                            offloaded_moe::kMessageColumns * static_cast<std::size_t>(hidden));
}

// The non-fused plan's column compaction. The fused route (Named) names each column by its own index and has none, so
// its static shared memory holds no column map. A column's compact index is its word's rank plus the used columns below
// it in the word, which takes one short per 32 columns where a per-column map took one per column.
template <bool Named>
struct CpuPlanColumns {
    static constexpr int kMaskWords = offloaded_moe::kMaxCpuWideCallColumns / 32;
    unsigned used[kMaskWords];                       // x columns the chosen jobs read
    short rank[kMaskWords];                          // used columns below each mask word
    short published[offloaded_moe::kMaxCpuXColumns]; // compact index -> column
    int publish_count;
    int slot_first[offloaded_moe::kMaxCpuJobs];         // a chosen job's first dispatch entry
    std::int8_t slot_width[offloaded_moe::kMaxCpuJobs]; // and its columns
};
template <>
struct CpuPlanColumns<true> {};

// The host-memory misses that several CPU jobs serve (MoeCpuChannel::max_split_columns), in classes of four columns: class s = 1, 2, .. has
// 4 s + 5 .. 4 s + 8 of them.
constexpr int kSplitClasses = (offloaded_moe::kMaxCpuSplitColumns - offloaded_moe::kMaxCpuColumns) / 4;
__device__ __forceinline__ constexpr int split_class(int columns) { return (columns - 5) / 4; }
__device__ __forceinline__ constexpr int split_jobs(int s) { return 1 + (s + 1) / 2; }
static_assert(offloaded_moe::kMaxCpuColumns == 8 && split_class(9) == 1 && split_class(offloaded_moe::kMaxCpuSplitColumns) == kSplitClasses &&
              split_jobs(split_class(16)) == 2 && split_jobs(split_class(17)) == 3 && split_jobs(kSplitClasses) == 4);

// The shared state of one CPU plan (one allocation, so the fused route kernel's static shared memory
// holds a single plan).
template <bool Named>
struct CpuPlanShared : CpuPlanColumns<Named> {
    static constexpr int kWidths    = offloaded_moe::kMaxCpuColumns;
    // A miss's category: its width w for an SSD-only expert (no host record, MoeExpertSource::
    // host_table), kWidths + w for one in host memory. SSD-only experts are chosen first (only the
    // CPU can serve them), then host-memory misses under the PCIe divisor rule; without a host table
    // every miss is in host memory and the choice is the width-ordered one alone. 2 kWidths + s: split class s.
    static constexpr int kCats      = 2 * kWidths + (Named ? 0 : kSplitClasses);
    // cpu_plan_body ranks at most kChunks chunks of kThreads jobs: the dispatch's 1,024 experts
    // (moe_dispatch requires at most kDispatchThreads), so every call fits.
    static constexpr int kChunks    = kDispatchThreads / kThreads;
    int take[kCats + 1], first_slot[kCats + 1], skip[kCats + 1];
    int chosen;
    // Each (chunk, warp)'s misses of each category, then their exclusive prefix in (chunk, warp)
    // order; each (chunk, warp)'s host-memory misses; per-warp wide (> max_width) pinned GPU misses
    // for the fused multiplicity planner.
    int chunk_misses[kChunks][kWarps][kCats + 1];
    int chunk_host[kChunks][kWarps];
    int warp_wide_jobs[kWarps];
    int warp_wide_cols[kWarps];
};

// Where a plan reads the call's dispatch and which experts have a record on the device: the tables moe_dispatch wrote. A
// plan in the block that made the dispatch reads that block's copies (HeldTables, latent_front.cuh's FrontTables).
struct PlanTables {
    const MoeDispatch& dispatch;
    const MoeExpertSource& source;
    __device__ __forceinline__ offloaded_moe::MissCostParams costs() const { return *source.plan_cost_params; }
    __device__ __forceinline__ int job_count() const { return *dispatch.job_count; }
    __device__ __forceinline__ int job(int j) const { return dispatch.jobs[j]; }
    __device__ __forceinline__ int offset(int expert) const { return dispatch.offsets[expert]; }
    __device__ __forceinline__ int count(int expert) const { return dispatch.offsets[expert + 1] - dispatch.offsets[expert]; }
    __device__ __forceinline__ int entry(int i) const { return dispatch.entries[i]; }
    __device__ __forceinline__ int route_count(int expert) const { return moe::route_count(dispatch, expert); }
    __device__ __forceinline__ bool resident(int expert) const { return resident_record(source, expert) != nullptr; }
};

// MissCostParams' words before its padding.
constexpr int kPriceWords = offsetof(offloaded_moe::MissCostParams, copied_ahead_cost) / 4 + 1;

// The same in the block that made the dispatch (dispatch_small's counts; its cursors, which end behind each expert's last
// entry; its DispatchCopy), with one read of each expert's frame and of the costs. From the device's memory each table is a trip
// that the next one waits for: eight before the choice (Flash-Next, timelines of 2026-12-22).
struct HeldTables {
    const MoeDispatch& dispatch;
    const std::int32_t *counts, *ends, *jobs, *entries, *total;
    const std::uint8_t* framed;  // whether the expert has a record on the device
    const std::uint32_t* prices; // [kPriceWords]
    std::uint32_t last;          // the last request's sequence
    __device__ __forceinline__ offloaded_moe::MissCostParams costs() const {
        std::uint32_t w[kPriceWords];
#pragma unroll
        for (int k = 0; k < kPriceWords; ++k) { w[k] = prices[k]; }
        offloaded_moe::MissCostParams out;
        out.pcie_expert_us      = __uint_as_float(w[0]);
        out.gpu_mma_per_col_us  = __uint_as_float(w[1]);
        out.cpu_base_us         = __uint_as_float(w[2]);
        out.cpu_per_col_us      = __uint_as_float(w[3]);
        out.max_cpu_jobs        = static_cast<std::uint16_t>(w[4]);
        out.max_cpu_job_columns = static_cast<std::uint16_t>(w[4] >> 16);
        out.max_forced_cpu_jobs = static_cast<std::uint16_t>(w[5]);
        out.copied_ahead_cost   = static_cast<std::uint16_t>(w[5] >> 16);
        return out;
    }
    // The block's other threads send x (route_dispatch_plan_kernel).
    __device__ __forceinline__ void send_columns(const MoeCpuChannel&, std::uint32_t, int) const {}
    __device__ __forceinline__ int job_count() const { return *total; }
    __device__ __forceinline__ int job(int j) const { return jobs[j]; }
    __device__ __forceinline__ int offset(int expert) const { return ends[expert] - counts[expert]; }
    __device__ __forceinline__ int count(int expert) const { return counts[expert]; }
    __device__ __forceinline__ int entry(int i) const { return entries[i]; }
    __device__ __forceinline__ int route_count(int expert) const {
        return dispatch.route_offsets != nullptr ? moe::route_count(dispatch, expert) : counts[expert];
    }
    __device__ __forceinline__ bool resident(int expert) const { return framed[expert] != 0; }
};

// The plan (every request field, x column, cpu_flags entry and CpuCall word; byte for byte the
// earlier serial body's, which it replaced on 2026-10-24 after Dense8 decode measured +0.8 %, 6 of 6
// pairs; candidates OR-04):
// - each thread classifies its jobs (job q * kThreads + threadIdx.x of chunk q) once and ranks them
//   within its warp by ballots, with no shared atomics and so no clearing barrier;
// - warp 0 turns the (chunk, warp) counts into exclusive prefixes and the takes and first slots
//   into closed forms of the serial walk over widths (its running count is min(cap, prefix)), so a
//   chosen job's slot is first_slot + prefix + lane rank and the chunks need no carry barriers;
// - a chosen job's width stays in shared memory (not read back from the mapped request: a PCIe read
//   the host answers behind the link's staging traffic);
// - a plan in the route's block (Named) sends a message (miss_request.h): every column at its own index, no fence, the
//   sequence as soon as the choice is made. Its second barrier is the whole block's: the threads that hold x wait there;
// - otherwise a call of at most 32 columns compacts x from the one
//   mask word in each thread (compact index = used columns below), so no thread walks the columns, and
//   wider calls compact in one warp scan;
// - then one system-scope fence, by thread 0 after the barrier that follows every thread's request and
//   x stores, then the sequence. Fences are cumulative (PTX memory model; the cooperative-groups grid
//   barrier relies on the same pattern): the stores thread 0 has synchronized with at that barrier
//   are ordered before its sequence store at system scope, and the host reads every field only
//   after it sees the sequence and an acquire fence (MissRequest, CpuMissService::serve). No fence
//   follows the sequence store: it orders nothing the host or a later kernel reads (call->pending
//   is read by the CPU wait, a later kernel in stream order), and a strong system-scope store needs
//   no fence to become visible.
// Two barriers for a message, else five at most (four for calls of at most 32 columns), against the serial body's 5 + 3 per
// chunk.
template <bool Named, class Tables>
__device__ __forceinline__ void cpu_plan_body(const Tables& tables, int shared_first, const MoeExpertSource& source,
                                              const bf16* __restrict__ x, int columns, int top_k, int max_jobs,
                                              std::int32_t* __restrict__ cpu_flags, CpuCall* __restrict__ call,
                                              CpuPlanShared<Named>& sm) {
    constexpr int kWidths = CpuPlanShared<Named>::kWidths;
    constexpr int kCats   = CpuPlanShared<Named>::kCats;
    constexpr int kChunks = CpuPlanShared<Named>::kChunks;
    const auto& channel   = source.cpu;
    const int jobs        = min(tables.job_count(), max_jobs);
    const int chunks      = (jobs + kThreads - 1) / kThreads; // at most kChunks (cpu_plan)
    const int max_width   = channel.max_job_columns;
    const int max_split   = Named ? 0 : channel.max_split_columns;
    const int cap = channel.wide_from > 0 && columns >= channel.wide_from ? channel.wide_jobs : channel.max_jobs;
    // The multiplicity planner's PCIe-vs-CPU split (ops/expert_miss_plan.h): runs in
    // place inside this same CTA (fused in route_dispatch_plan_kernel up to kRouteDispatchColumns,
    // or in cpu_plan_kernel for wider decode/verification calls) with no host feeder and no scratch
    // copy whenever the caller wires plan_cost_params.
    const bool mult_plan = source.plan_cost_params != nullptr;
    const bool count_streamed = mult_plan && source.prefetched != nullptr && tables.costs().copied_ahead_cost != 0;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int j = threadIdx.x; j < max_jobs; j += kThreads) { cpu_flags[j] = 0; }
    if constexpr (!Named) {
        const int used_words = (columns + 31) / 32;
        for (int w = threadIdx.x; w < used_words; w += kThreads) { sm.used[w] = 0; }
    }
    // A job's category (0: not a CPU candidate) | its rank among its warp's jobs of that category << 8.
    int packed[kChunks];
    int local_wide_jobs = 0, local_wide_cols = 0;
#pragma unroll
    for (int q = 0; q < kChunks; ++q) {
        packed[q] = 0;
        if (q >= chunks) { continue; }
        const int j    = q * kThreads + static_cast<int>(threadIdx.x);
        int cat        = 0;
        bool host_miss = false; // M counts every host-memory miss; only those of at most max_width columns are candidates
        if (j < jobs) {
            const int expert = tables.job(j);
            // A streamed record is neither staged nor CPU-served.
            const bool resident = tables.resident(expert);
            const bool streamed = !resident && source.prefetched != nullptr && source.prefetched[expert] >= 0;
            if (streamed && count_streamed) { ++local_wide_jobs; }
            if (!resident && !streamed) {
                const int first = tables.offset(expert);
                const int count = tables.count(expert);
                // Tail skip: flagged 2, not a miss.
                bool tail = source.tail_skip_rank > 0 && count <= moe::kMaxColumns;
                for (int c = 0; c < count && tail; ++c) {
                    const int entry = tables.entry(first + c);
                    tail = entry < shared_first && entry % top_k >= source.tail_skip_rank;
                }
                if (tail) {
                    cpu_flags[j] = 2;
                } else if (mult_plan) {
                    // Live VRAM and pinned-RAM residency come from source.frames and source.host_table.
                    // Categories 1..kWidths: misses outside pinned RAM, CPU first up to max_forced_cpu_jobs.
                    // Categories kWidths+1..2*kWidths: pinned RAM misses, cut by multiplicity at the cost balance.
                    const bool pinned_host = source.host_table == nullptr || source.host_table[expert] != nullptr;
                    const bool fits_cpu    = count <= max_width && tables.route_count(expert) <= moe::kMaxColumns;
                    if (pinned_host) {
                        host_miss = true;
                        if (fits_cpu) {
                            cat = kWidths + count;
                        } else if (count > kWidths && max(count, tables.route_count(expert)) <= max_split) {
                            cat = 2 * kWidths + split_class(count);
                        } else {
                            ++local_wide_jobs;
                            local_wide_cols += count;
                        }
                    } else if (fits_cpu) {
                        // Outside pinned RAM (an unpinned record or an SSD-only one): first to the CPU up to
                        // max_forced_cpu_jobs, which reads it through the tier, as in the divisor plan; the
                        // fetch channel takes the rest.
                        cat = count;
                    }
                } else {
                    const bool ssd = source.host_table != nullptr && source.host_table[expert] == nullptr;
                    host_miss      = !ssd;
                    // A job whose reference count sends it to the wide route (moe::route_count) is never offered:
                    // the CPU computes the narrow route only, and the GPU's wide plan takes the job.
                    cat = count <= max_width && tables.route_count(expert) <= moe::kMaxColumns
                              ? (ssd ? 0 : kWidths) + count
                              : 0;
                }
            }
        }
        const unsigned host_ballot = __ballot_sync(0xFFFFFFFFU, host_miss);
        int rank = 0;
#pragma unroll
        for (int c = 1; c <= kCats; ++c) {
            const unsigned ballot = __ballot_sync(0xFFFFFFFFU, cat == c);
            if (lane == 0) { sm.chunk_misses[q][warp][c] = __popc(ballot); }
            if (cat == c) { rank = __popc(ballot & ((1U << lane) - 1U)); }
        }
        if (lane == 0) { sm.chunk_host[q][warp] = __popc(host_ballot); }
        packed[q] = cat | rank << 8;
    }
    if (mult_plan) {
        const int wj = __reduce_add_sync(0xFFFFFFFFU, local_wide_jobs);
        const int wc = __reduce_add_sync(0xFFFFFFFFU, local_wide_cols);
        if (lane == 0) {
            sm.warp_wide_jobs[warp] = wj;
            sm.warp_wide_cols[warp] = wc;
        }
    }
    plan_barrier<Named>();
    if (warp == 0) {
        // Lane c in [1, kCats]: category c's counts become exclusive prefixes in (chunk, warp) order
        // (the rank's earlier chunks and warps) and its total.
        int total = 0;
        if (lane >= 1 && lane <= kCats) {
            for (int q = 0; q < chunks; ++q) {
                int n[kWarps]; // read before the first write: a load behind a store waits for it
#pragma unroll
                for (int w = 0; w < kWarps; ++w) { n[w] = sm.chunk_misses[q][w][lane]; }
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    sm.chunk_misses[q][w][lane] = total;
                    total += n[w];
                }
            }
        }
        if (mult_plan) {
            // Store per-category totals into sm.take[1..kCats] for lane 0's greedy cost-equalizing split.
            if (lane >= 1 && lane <= kCats) { sm.take[lane] = total; }
            __syncwarp();
            if (lane == 0) {
                const offloaded_moe::MissCostParams cfg = tables.costs();
                const int eff_cap     = cfg.max_cpu_jobs != 0 ? min(cap, static_cast<int>(cfg.max_cpu_jobs)) : cap;
                const int eff_col_cap = cfg.max_cpu_job_columns != 0
                                            ? min(max_width, static_cast<int>(cfg.max_cpu_job_columns))
                                            : max_width;
                int wide_jobs = 0, wide_cols = 0;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    wide_jobs += sm.warp_wide_jobs[w];
                    wide_cols += sm.warp_wide_cols[w];
                }
                int found[kCats + 1]; // read before the first write, as above
#pragma unroll
                for (int c = 1; c <= kCats; ++c) { found[c] = sm.take[c]; }
                float t_pcie  = static_cast<float>(wide_jobs) * cfg.pcie_expert_us +
                                static_cast<float>(wide_cols) * cfg.gpu_mma_per_col_us;
                float t_cpu   = 0.0F;
                int cpu_used  = 0;
                // Misses outside pinned RAM, up to the divisor plan's cap, pre-load t_cpu.
                const int forced_cap = cfg.max_forced_cpu_jobs != 0
                                           ? min(eff_cap, static_cast<int>(cfg.max_forced_cpu_jobs))
                                           : eff_cap;
#pragma unroll
                for (int w = 1; w <= kWidths; ++w) {
                    const int take = w <= eff_col_cap ? min(found[w], forced_cap - cpu_used) : 0;
                    sm.skip[w]       = 0;
                    sm.take[w]       = take;
                    sm.first_slot[w] = cpu_used;
                    cpu_used += take;
                    t_cpu += static_cast<float>(take) * (cfg.cpu_base_us + static_cast<float>(w) * cfg.cpu_per_col_us);
                }
                // Pinned RAM misses: optimal monotonic cut by column multiplicity.
                // 1) Fill CPU from lowest multiplicity upward (w = 1..kWidths) up to eff_cap so
                //    any overflow past eff_cap automatically stays on GPU at the highest widths.
                // 2) Promote from CPU to GPU in descending multiplicity order (w = kWidths..1)
                //    while promoting strictly reduces (or ties) makespan max(t_pcie, t_cpu). This
                //    guarantees high-m experts are never sent to CPU while lower-m tail misses
                //    remain on GPU (exact two-machine cut).
                // Behind the widths come the split classes, whose experts take several slots each.
                constexpr int kHost   = kCats - kWidths;
                const auto columns_of = [](int w) { return static_cast<float>(w <= kWidths ? w : 4 * (w - kWidths) + kWidths); };
                const auto jobs_of    = [](int w) { return w <= kWidths ? 1 : split_jobs(w - kWidths); };
                const auto cpu_cost   = [&](int w) { return static_cast<float>(jobs_of(w)) * cfg.cpu_base_us + columns_of(w) * cfg.cpu_per_col_us; };
                int cpu_take[kHost + 1];
                int pcie_take[kHost + 1];
#pragma unroll
                for (int w = 1; w <= kHost; ++w) {
                    const int take = w > kWidths || w <= eff_col_cap ? min(found[kWidths + w], (eff_cap - cpu_used) / jobs_of(w)) : 0;
                    const int stay = found[kWidths + w] - take;
                    cpu_take[w]    = take;
                    pcie_take[w]   = stay;
                    cpu_used += take * jobs_of(w);
                    t_cpu += static_cast<float>(take) * cpu_cost(w);
                    t_pcie += static_cast<float>(stay) * (cfg.pcie_expert_us + columns_of(w) * cfg.gpu_mma_per_col_us);
                }
#pragma unroll
                for (int w = kHost; w >= 1; --w) {
                    const float cost_pcie = cfg.pcie_expert_us + columns_of(w) * cfg.gpu_mma_per_col_us;
                    const float cost_cpu  = cpu_cost(w);
                    while (cpu_take[w] > 0 && t_cpu > t_pcie) {
                        const float cur_max  = fmaxf(t_pcie, t_cpu);
                        const float next_max = fmaxf(t_pcie + cost_pcie, t_cpu - cost_cpu);
                        if (next_max > cur_max) { break; }
                        t_pcie += cost_pcie;
                        t_cpu -= cost_cpu;
                        --cpu_take[w];
                        ++pcie_take[w];
                        cpu_used -= jobs_of(w);
                    }
                }
                // Assign CPU slots in descending width order (LPT) so workers start wider jobs first.
                int slot = cpu_used;
#pragma unroll
                for (int w = 1; w <= kHost; ++w) { slot -= cpu_take[w] * jobs_of(w); } // == forced CPU count
#pragma unroll
                for (int w = kHost; w >= 1; --w) {
                    const int c      = kWidths + w;
                    sm.skip[c]       = pcie_take[w];
                    sm.take[c]       = cpu_take[w];
                    sm.first_slot[c] = slot;
                    slot += cpu_take[w] * jobs_of(w);
                }
                sm.chosen  = slot;
                call->jobs = slot;
            }
        } else {
            int misses = 0;
            for (int i = lane; i < chunks * kWarps; i += 32) { misses += sm.chunk_host[i / kWarps][i % kWarps]; }
            misses = __reduce_add_sync(0xFFFFFFFFU, misses);
            int incl = total; // inclusive prefix of the totals over categories (lane 0 holds none)
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int v = __shfl_up_sync(0xFFFFFFFFU, incl, offset);
                if (lane >= offset) { incl += v; }
            }
            const int excl    = incl - total;
            const int ssd     = __shfl_sync(0xFFFFFFFFU, incl, kWidths);
            const int host    = __shfl_sync(0xFFFFFFFFU, incl, kCats) - ssd;
            const int n       = min(cap, ssd); // SSD-only, up to the cap
            const int one     = channel.one_column_divisor_device != nullptr && columns == 1 ? *channel.one_column_divisor_device
                                                                                             : channel.one_column_divisor;
            // The link keeps M / one_column_divisor in a one-column call (when set), else (M * share) >> 8 in an assisted
            // call (at least wide_from columns, when set; share: assist_share, rising from assist_ramp_from columns to
            // assist_share_wide at max_columns), else (M * wide_share) >> 8 in a call of at least wide_share_from columns,
            // else (M * pcie_share) >> 8 with a share, else M / pcie_divisor (none for 0).
            const bool by_one = columns == 1 && one > 0;
            const bool assist = channel.assist_share > 0 && channel.wide_from > 0 && columns >= channel.wide_from;
            const bool wide   = channel.wide_share_from > 0 && columns >= channel.wide_share_from;
            const int ramp    = channel.max_columns - channel.assist_ramp_from;
            const int share   = channel.assist_ramp_from > 0 && columns > channel.assist_ramp_from && ramp > 0
                                    ? channel.assist_share + (channel.assist_share_wide - channel.assist_share) *
                                                                 (min(columns, channel.max_columns) - channel.assist_ramp_from) / ramp
                                    : channel.assist_share;
            const int kept    = by_one                     ? misses / one
                                : assist                   ? (misses * share) >> 8
                                : wide                     ? (misses * channel.wide_share) >> 8
                                : channel.pcie_share > 0   ? (misses * channel.pcie_share) >> 8
                                : channel.pcie_divisor > 0 ? misses / channel.pcie_divisor
                                                           : 0;
            const int want    = min(cap - n, misses - kept);
            if (lane >= 1 && lane <= kWidths) {
                sm.skip[lane]       = 0;
                sm.first_slot[lane] = min(cap, excl);
                sm.take[lane]       = min(cap, incl) - min(cap, excl);
            } else if (lane > kWidths && lane <= kCats) {
                const int before    = excl - ssd, through = incl - ssd;
                sm.skip[lane]       = 0;
                sm.first_slot[lane] = n + min(want, before);
                sm.take[lane]       = min(want, through) - min(want, before);
            }
            if (lane == 0) {
                sm.chosen  = n + min(want, host);
                call->jobs = sm.chosen;
            }
        }
    }
    if constexpr (Named) {
        __syncthreads();
    } else {
        plan_barrier<Named>();
    }
    const int chosen = sm.chosen;
    if (chosen == 0) {
        if (threadIdx.x == 0) { call->pending = 0; }
        return;
    }
    const std::uint32_t sent = [&] {
        if constexpr (Named) { return offloaded_moe::next_request(tables.last, true); } else { return 0U; }
    }();
    offloaded_moe::MissRequest* const request = Named ? channel.message + offloaded_moe::message_buffer(sent) : channel.request;
    const auto put = [](std::int32_t* to, std::int32_t v) {
        if constexpr (Named) { send_word(to, static_cast<std::uint32_t>(v)); } else { *to = v; }
    };
    const auto header = [&] {
        put(&request->layer, channel.layer);
        put(&request->jobs, chosen);
        put(&request->tiered, source.host_table != nullptr ? 1 : 0);
        put(&request->a8, a8_route_call(source, columns) ? 1 : 0);
        put(&request->a16, source.activation == moe::ExpertActivation::kA16 ? 1 : 0);
        put(&request->columns, columns);
    };
    if constexpr (Named) {
        if (threadIdx.x == 0) {
            send_word(&channel.request->sequence, sent);
            header();
            *channel.sequence = sent;
            call->pending     = static_cast<std::int32_t>(sent);
        }
        tables.send_columns(channel, sent, columns);
    }
#pragma unroll
    for (int q = 0; q < kChunks; ++q) {
        const int cat = packed[q] & 0xFF;
        if (q >= chunks || cat == 0) { continue; }
        const int rank = (packed[q] >> 8) + sm.chunk_misses[q][warp][cat];
        const int rel  = rank - sm.skip[cat];
        if (rel < 0 || rel >= sm.take[cat]) { continue; }
        const int j      = q * kThreads + static_cast<int>(threadIdx.x);
        const int expert = tables.job(j);
        cpu_flags[j]     = 1;
        // A split class takes one job for every kWidths of the expert's columns.
        const int split  = max(cat - 2 * kWidths, 0), parts = split ? split_jobs(split) : 1;
        const int total  = split ? tables.count(expert) : (cat - 1) % kWidths + 1;
        for (int part = 0; part < parts; ++part) {
            const int first  = tables.offset(expert) + part * kWidths;
            const int width  = min(total - part * kWidths, kWidths);
            const int slot   = sm.first_slot[cat] + rel * parts + part;
            call->job[slot] = j | part << kCpuPartShift;
            put(&request->expert[slot], expert);
            put(&request->ncols[slot], width);
            const std::uint64_t record = source.host_table != nullptr ? reinterpret_cast<std::uint64_t>(source.host_table[expert]) : 0;
            if constexpr (Named) { // two words, neither of which an aligned address fills with ones
                auto* words = reinterpret_cast<std::uint32_t*>(&request->record[slot]);
                send_word(words, static_cast<std::uint32_t>(record));
                send_word(words + 1, static_cast<std::uint32_t>(record >> 32));
            } else {
                request->record[slot] = record;
                sm.slot_first[slot]   = first;
                sm.slot_width[slot]   = static_cast<std::int8_t>(width);
            }
            for (int c = 0; c < width; ++c) {
                const int column = moe::wide::entry_column(tables.entry(first + c), top_k, shared_first);
                if constexpr (Named) {
                    put(&request->column[slot][c], column | adapted_flag(source, column)); // every column at its own index
                } else {
                    atomicOr(&sm.used[column / 32], 1U << (column % 32));
                }
            }
        }
    }
    if constexpr (!Named) {
    plan_barrier<Named>();
    if (threadIdx.x == 0) { header(); }
    const int kVectors = source.shape.hidden * 2 / 16;
    const auto* src    = reinterpret_cast<const int4*>(x);
    auto* dst          = reinterpret_cast<int4*>(channel.x);
    if (columns <= 32) {
        // One mask word: column t's compact index is the number of used columns below t.
        const unsigned used = sm.used[0];
        for (int i = threadIdx.x; i < chosen * offloaded_moe::kMaxCpuColumns; i += kThreads) {
            const int slot = i / offloaded_moe::kMaxCpuColumns, c = i % offloaded_moe::kMaxCpuColumns;
            if (c < sm.slot_width[slot]) {
                const int t = moe::wide::entry_column(tables.entry(sm.slot_first[slot] + c), top_k, shared_first);
                channel.request->column[slot][c] = __popc(used & ((1U << t) - 1U)) | adapted_flag(source, t);
            }
        }
        // The k-th compact column is the lowest set bit of `rest` once k_at = k lower ones are cleared;
        // a thread's k never decreases.
        const int publish_count = __popc(used);
        unsigned rest           = used;
        int k_at                = 0;
        for (int i = threadIdx.x; i < publish_count * kVectors; i += kThreads) {
            const int k = i / kVectors, v = i % kVectors;
            for (; k_at < k; ++k_at) { rest &= rest - 1U; }
            const int t = __ffs(static_cast<int>(rest)) - 1;
            dst[static_cast<std::size_t>(k) * kVectors + v] = src[static_cast<std::size_t>(t) * kVectors + v];
        }
    } else {
        if (warp == 0) {
            // The call's mask words, an equal run per lane: lane l ranks its run after the used columns of the lower
            // lanes and names the run's columns in order.
            const int words    = (columns + 31) / 32;
            const int per_lane = (words + 31) / 32;
            const int first    = per_lane * lane;
            const int last     = min(first + per_lane, words);
            int count          = 0;
            for (int w = first; w < last; ++w) { count += __popc(sm.used[w]); }
            int incl = count;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int v = __shfl_up_sync(0xFFFFFFFFU, incl, offset);
                if (lane >= offset) { incl += v; }
            }
            int k = incl - count;
            for (int w = first; w < last; ++w) {
                sm.rank[w] = static_cast<short>(k);
                for (unsigned m = sm.used[w]; m != 0U; m &= m - 1U) {
                    sm.published[k] = static_cast<short>(w * 32 + __ffs(static_cast<int>(m)) - 1);
                    ++k;
                }
            }
            if (lane == 31) { sm.publish_count = incl; }
        }
        plan_barrier<Named>();
        for (int i = threadIdx.x; i < chosen * offloaded_moe::kMaxCpuColumns; i += kThreads) {
            const int slot = i / offloaded_moe::kMaxCpuColumns, c = i % offloaded_moe::kMaxCpuColumns;
            if (c < sm.slot_width[slot]) {
                const int t = moe::wide::entry_column(tables.entry(sm.slot_first[slot] + c), top_k, shared_first);
                channel.request->column[slot][c] = (sm.rank[t / 32] + __popc(sm.used[t / 32] & ((1U << (t % 32)) - 1U))) | adapted_flag(source, t);
            }
        }
        const int publish_count = sm.publish_count;
        for (int i = threadIdx.x; i < publish_count * kVectors; i += kThreads) {
            const int k = i / kVectors, v = i % kVectors;
            dst[static_cast<std::size_t>(k) * kVectors + v] =
                src[static_cast<std::size_t>(sm.published[k]) * kVectors + v];
        }
    }
    plan_barrier<Named>();
    if (threadIdx.x == 0) {
        const std::uint32_t sequence = offloaded_moe::next_request(*channel.sequence, false);
        __threadfence_system(); // cumulative: every thread's request and x stores before the sequence
        *reinterpret_cast<volatile std::uint32_t*>(&channel.request->sequence) = sequence;
        *channel.sequence = sequence;
        call->pending     = static_cast<std::int32_t>(sequence);
    }
    }
}

static_assert(CpuPlanShared<false>::kChunks * kThreads >= kDispatchThreads, "a call's jobs fit the plan's chunks");

__global__ void __launch_bounds__(kThreads)
    cpu_plan_kernel(MoeDispatch dispatch, MoeExpertSource source, const bf16* __restrict__ x, int columns,
                    int top_k, int max_jobs, std::int32_t* __restrict__ cpu_flags, CpuCall* __restrict__ call) {
    pdl::enter(); // launched as a programmatic dependent of the dispatch
    __shared__ CpuPlanShared<false> sm;
    cpu_plan_body<false>(PlanTables{dispatch, source}, dispatch.shared_first, source, x, columns, top_k, max_jobs, cpu_flags, call,
                         sm);
}

// The fetch plan of one call by the threads [0, kThreads) of a CTA, after its CPU plan: the call's
// fetch-served jobs (non-resident, no host record, not a CPU job, not streamed) move to the end of
// dispatch.jobs in a stable partition (cpu_flags and the CPU call's job indices move with them), and
// their experts are published as one request in job order: the payload, a system-scope fence, then the
// sequence (never 0). The plan kernel's whole CTA (fetch_plan_kernel: a call whose CPU plan, if any,
// ran in its own kernel), or (Named) the fused route kernel's planning threads after the CPU plan, so a
// decode call's fetch plan costs no kernel of its own (Dense8 decode on the SSD tier: 3 us a call).
struct FetchPlanShared {
    // One entry per job: a layer's experts and a shared job (never fetched), kMaxFetchJobs.
    int expert_of[offloaded_moe::kMaxFetchJobs];
    int flag_of[offloaded_moe::kMaxFetchJobs];
    short rank_of[offloaded_moe::kMaxFetchJobs]; // fetch jobs before this one
    unsigned char fetch_of[offloaded_moe::kMaxFetchJobs];
    int warp_fetch[kWarps];
    int carry;
};

template <bool Named>
__device__ __forceinline__ void fetch_plan_body(const MoeDispatch& dispatch, const MoeExpertSource& source,
                                                int max_jobs, std::int32_t* __restrict__ cpu_flags,
                                                CpuCall* __restrict__ cpu_call, FetchCall* __restrict__ call,
                                                FetchPlanShared& sm) {
    const int jobs = min(*dispatch.job_count, max_jobs);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (threadIdx.x == 0) {
        call->pending = 0;
        call->count   = 0;
        sm.carry      = 0;
    }
    plan_barrier<Named>();
    for (int base = 0; base < jobs; base += kThreads) {
        const int j = base + static_cast<int>(threadIdx.x);
        bool fetch  = false;
        if (j < jobs) {
            const int expert = dispatch.jobs[j];
            const int flag   = cpu_flags != nullptr ? cpu_flags[j] : 0;
            sm.expert_of[j]  = expert;
            sm.flag_of[j]    = flag;
            fetch = resident_record(source, expert) == nullptr && source.host_table[expert] == nullptr && flag == 0 &&
                    (source.prefetched == nullptr || source.prefetched[expert] < 0);
            sm.fetch_of[j] = fetch ? 1 : 0;
        }
        const unsigned ballot = __ballot_sync(0xFFFFFFFFU, fetch);
        if (lane == 0) { sm.warp_fetch[warp] = __popc(ballot); }
        plan_barrier<Named>();
        if (j < jobs) {
            int rank = sm.carry + __popc(ballot & ((1U << lane) - 1U));
            for (int w = 0; w < warp; ++w) { rank += sm.warp_fetch[w]; }
            sm.rank_of[j] = static_cast<short>(rank);
        }
        plan_barrier<Named>();
        if (threadIdx.x == 0) {
            for (int w = 0; w < kWarps; ++w) { sm.carry += sm.warp_fetch[w]; }
        }
        plan_barrier<Named>();
    }
    const int count = sm.carry;
    if (count == 0) { return; }
    const int first = jobs - count;
    // New index: fetch jobs after every other job, each group in its old order.
    for (int j = threadIdx.x; j < jobs; j += kThreads) {
        const int to = sm.fetch_of[j] != 0 ? first + sm.rank_of[j] : j - sm.rank_of[j];
        dispatch.jobs[to] = sm.expert_of[j];
        if (cpu_flags != nullptr) { cpu_flags[to] = sm.flag_of[j]; }
        if (sm.fetch_of[j] != 0) { source.fetch.request->expert[sm.rank_of[j]] = sm.expert_of[j]; }
    }
    if (cpu_call != nullptr) {
        for (int s = threadIdx.x; s < cpu_call->jobs; s += kThreads) {
            const int j     = cpu_call->job[s]; // never a fetch job: it moves down by the fetch jobs before it
            cpu_call->job[s] = j - sm.rank_of[j & ((1 << kCpuPartShift) - 1)];
        }
    }
    __threadfence_system();
    plan_barrier<Named>();
    if (threadIdx.x == 0) {
        source.fetch.request->layer = source.fetch.layer;
        source.fetch.request->count = count;
        __threadfence_system();
        std::uint32_t sequence = atomicAdd(source.fetch.sequence, 1U) + 1U;
        if (sequence == 0) { sequence = atomicAdd(source.fetch.sequence, 1U) + 1U; }
        *reinterpret_cast<volatile std::uint32_t*>(&source.fetch.request->sequence) = sequence;
        __threadfence_system();
        call->first   = first;
        call->count   = count;
        call->landed  = 0;
        call->failed  = 0;
        call->poller  = 0;
        call->ctas    = 0;
        call->beat    = *reinterpret_cast<const volatile std::uint32_t*>(source.fetch.heartbeat);
        call->beat_ns = global_ns();
        call->pending = sequence;
    }
}

__global__ void __launch_bounds__(kThreads)
    fetch_plan_kernel(MoeDispatch dispatch, MoeExpertSource source, int max_jobs, std::int32_t* __restrict__ cpu_flags,
                      CpuCall* __restrict__ cpu_call, FetchCall* __restrict__ call) {
    __shared__ FetchPlanShared sm;
    fetch_plan_body<false>(dispatch, source, max_jobs, cpu_flags, cpu_call, call, sm);
}

// route_dispatch_kernel followed by the CPU plan in the same CTA: after a barrier of the whole CTA
// makes the dispatch visible, its first kThreads threads plan as cpu_plan_kernel does (the same
// results) and the rest exit, so the plan, and the host's start, follow the dispatch with no kernel
// boundary. With `fetch` (a call with a fetch channel), the same threads then make the fetch plan as
// fetch_plan_kernel does. The other threads load x beside the logits, up to kHeldVectors a thread (warps that route a column:
// none), and send it once the plan has chosen CPU jobs.
//
// kLines (fp8_b16_lined): the plan's threads then clear the jobs' counts and write a line a job, from what the block holds: the record's
// address (a frame, or the host record of a miss that the CPU leaves to the GPU; null for a CPU job) and its entries. The passes read a line
// in one trip instead of five tables that wait for each other.
constexpr int kHeldVectors = 4;

template <bool kMasked, bool kLines = false>
__global__ void __launch_bounds__(kDispatchThreads)
    route_dispatch_plan_kernel(const float* __restrict__ logits, int experts, int columns, int top_k,
                               bool bf16_logits, bool shared_job, std::int32_t* __restrict__ ids,
                               float* __restrict__ weights,
                               float* __restrict__ shared_gate, MoeDispatch dispatch,
                               std::int32_t* __restrict__ route_log, MoeExpertSource source,
                               const bf16* __restrict__ x, int max_jobs, std::int32_t* __restrict__ cpu_flags,
                               CpuCall* __restrict__ call, FetchCall* __restrict__ fetch, MoeColumnMask mask, uint4* __restrict__ lines,
                               std::uint32_t* __restrict__ job_counts) {
    __shared__ std::int32_t count[kDispatchThreads];
    __shared__ std::int32_t frame_of[kLines ? kDispatchThreads : 1];
    __shared__ std::int32_t cursor[kDispatchThreads];
    __shared__ std::int32_t routed[kDispatchThreads];
    __shared__ std::int32_t warp_totals[2][kDispatchThreads / 32];
    __shared__ std::int32_t jobs[kDispatchThreads], entry_list[kDispatchThreads], job_count;
    __shared__ std::uint8_t framed[kDispatchThreads];
    __shared__ std::uint32_t prices[kPriceWords];
    __shared__ CpuPlanShared<true> plan;
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int i = threadIdx.x, warp = i / 32, lane = i % 32;
    const std::uint32_t last = *source.cpu.sequence;
    // x by the threads the plan leaves free: vector `mine` and every kSenders-th after it.
    constexpr int kSenders = kDispatchThreads - kThreads;
    const auto* x_vectors  = reinterpret_cast<const uint4*>(x);
    const int vectors      = columns * (source.shape.hidden * 2 / 16), mine = i - kThreads;
    const int ahead        = mine >= 0 && warp >= columns ? kHeldVectors : 0;
    uint4 held[kHeldVectors];
#pragma unroll
    for (int k = 0; k < kHeldVectors; ++k) {
        if (k < ahead && mine + k * kSenders < vectors) { held[k] = x_vectors[mine + k * kSenders]; }
    }
    // Expert i's frame, beside the logits (resident_record's test).
    const int frame = i < experts && i != source.shared_expert ? source.frames[i] : -1;
    const bool home = frame >= 0 || (i == source.shared_expert && source.shared_record != nullptr);
    // The costs likewise, a word each for the last threads.
    const int price                = i - (kDispatchThreads - kPriceWords);
    const bool priced              = source.plan_cost_params != nullptr && price >= 0;
    const std::uint32_t price_word = priced ? reinterpret_cast<const std::uint32_t*>(source.plan_cost_params)[price] : 0U;
    if (warp < columns) {
        const int id = route_column(logits, experts, top_k, warp, bf16_logits, ids, weights, shared_gate);
        if (lane < top_k) { routed[warp * top_k + lane] = id; }
    }
    count[i]  = 0;
    framed[i] = home ? 1 : 0;
    if constexpr (kLines) { frame_of[i] = frame; }
    if (priced) { prices[price] = price_word; }
    __syncthreads();
    const int routed_entries = columns * top_k, entries = routed_entries + (shared_job ? columns : 0);
    dispatch_small(i < entries ? (i < routed_entries ? routed[i] : experts) : 0,
                   !kMasked || (i < entries && entry_live<kMasked>(mask, i, routed_entries, top_k)), entries,
                   routed_entries, experts + (shared_job ? 1 : 0), dispatch, route_log, count, cursor, warp_totals,
                   DispatchCopy{jobs, entry_list, &job_count});
    __syncthreads();
    if (i >= kThreads) {
        __syncthreads(); // the plan's choice
        if (plan.chosen == 0) { return; }
        uint4* const to = message_x(source.cpu, offloaded_moe::next_request(last, true), source.shape.hidden);
#pragma unroll
        for (int k = 0; k < kHeldVectors; ++k) {
            if (k < ahead && mine + k * kSenders < vectors) { send_x(to + mine + k * kSenders, held[k]); }
        }
        for (int at = mine + ahead * kSenders; at < vectors; at += kSenders) { send_x(to + at, x_vectors[at]); }
        return;
    }
    cpu_plan_body<true>(HeldTables{dispatch, count, cursor, jobs, entry_list, &job_count, framed, prices, last}, dispatch.shared_first,
                        source, x, columns, top_k, max_jobs, cpu_flags, call, plan);
    if (fetch != nullptr) {
        __shared__ FetchPlanShared fetch_sm;
        plan_barrier<true>(); // the CPU plan's flags and job indices, which the fetch plan moves
        fetch_plan_body<true>(dispatch, source, max_jobs, cpu_flags, call, fetch, fetch_sm);
    }
    if constexpr (kLines) {
        plan_barrier<true>(); // the plan's flags
        if (i < max_jobs) {
            const std::uint8_t* record = nullptr;
            int expert = 0, first = 0, held = 0;
            std::uint64_t low = 0, high = 0;
            // No flag is set where the plan chose no CPU job and skipped none.
            const bool flagged = (plan.chosen != 0 || source.tail_skip_rank > 0) && cpu_flags[i] != 0;
            if (i < job_count && !flagged) {
                expert = jobs[i];
                held   = count[expert];
                first  = cursor[expert] - held;
                for (int c = 0; c < held; ++c) {
                    const auto entry = static_cast<std::uint64_t>(entry_list[first + c]);
                    (c < 4 ? low : high) |= entry << (16 * (c & 3));
                }
                const int at = frame_of[expert];
                record       = at >= 0 ? source.frame_base + static_cast<std::uint64_t>(at) * frame_pitch(source) : host_record(source, expert);
                if (record == nullptr) { report_error(source, offloaded_moe::kErrorUnservedRecord); }
            }
            store_scaled_line(lines, i, record, expert, first, held, low, high, moe::ExpertScales{});
            job_counts[i] = 0U;
        }
    }
}

// CTAs that warm the source's L2 spans after the waiting CTAs (design §19.3.3 Phase 2).
constexpr int kWarmCtas  = 8;
constexpr int kWarmPiece = 16384; // bytes per prefetch instruction

// CTA w of kWarmCtas: prefetches its 1/kWarmCtas share of the concatenated spans into L2, one piece
// per thread per step. Prefetches are hints: no result depends on them.
__device__ void warm_l2(const MoeL2Warm& warm, int w) {
    std::size_t total = 0;
#pragma unroll
    for (int i = 0; i < MoeL2Warm::kSpans; ++i) { total += warm.bytes[i] / 16 * 16; }
    const std::size_t share = (total / kWarmCtas + 15) / 16 * 16;
    const std::size_t begin = share * static_cast<std::size_t>(w);
    const std::size_t end   = begin + share < total ? begin + share : total;
    for (std::size_t at = begin + static_cast<std::size_t>(threadIdx.x) * kWarmPiece; at < end;
         at += static_cast<std::size_t>(blockDim.x) * kWarmPiece) {
        // Locate the span holding byte `at` of the concatenation; a piece never crosses a span.
        std::size_t offset = at;
        int span           = 0;
        while (span < MoeL2Warm::kSpans && offset >= warm.bytes[span] / 16 * 16) {
            offset -= warm.bytes[span] / 16 * 16;
            ++span;
        }
        if (span == MoeL2Warm::kSpans) { break; }
        const std::size_t left  = warm.bytes[span] / 16 * 16 - offset;
        std::size_t piece = end - at < static_cast<std::size_t>(kWarmPiece) ? end - at : static_cast<std::size_t>(kWarmPiece);
        piece             = piece < left ? piece : left;
        const auto* address = static_cast<const std::uint8_t*>(warm.ptr[span]) + offset;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(address), "r"(static_cast<unsigned>(piece))
                     : "memory");
    }
}

// Tail skip (MoeExpertSource::tail_skip_rank): no route writes a skipped expert's outputs, so they are
// zeroed for the combine. CTA b clears the entries of jobs b, b + gridDim.x, ... flagged 2.
__global__ void __launch_bounds__(kThreads)
    tail_zero_kernel(MoeDispatch dispatch, int max_jobs, const std::int32_t* __restrict__ cpu_flags, int hidden,
                     bf16* __restrict__ outputs, ExpertLoraHook lora) {
    const int jobs    = min(*dispatch.job_count, max_jobs);
    const int vectors = hidden * 2 / 16; // 16-byte vectors per column
    auto* out         = reinterpret_cast<int4*>(outputs);
    for (int j = static_cast<int>(blockIdx.x); j < jobs; j += static_cast<int>(gridDim.x)) {
        if (cpu_flags[j] != 2) { continue; }
        const int expert = dispatch.jobs[j];
        const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
        for (int i = threadIdx.x; i < count * vectors; i += blockDim.x) {
            out[static_cast<std::size_t>(dispatch.entries[first + i / vectors]) * vectors + i % vectors] =
                make_int4(0, 0, 0, 0);
        }
        if (lora.h != nullptr) { // h = 0 gives a zero down term
            const int own = lora.inter * 2 / 16;
            for (int i = threadIdx.x; i < count * own; i += blockDim.x) {
                reinterpret_cast<int4*>(lora.h)[static_cast<std::size_t>(dispatch.entries[first + i / own]) * own + i % own] = make_int4(0, 0, 0, 0);
            }
        }
    }
}

// kWaitCtas (+ kWarmCtas) CTAs: each waiting CTA with jobs to place waits for the host's answer to
// this call's request, then places the outputs of jobs blockIdx.x, blockIdx.x + kWaitCtas, ...; the
// warming CTAs prefetch the source's L2 spans while the host works.
//
// Every read of the host's memory is a round trip of about a microsecond, and the layer waits for the slowest of these CTAs, so
// what follows the answer is one trip: where its columns go (the call's dispatch) is worked out before the wait, kPollers warps ask
// for the answer's word in turn, and the other warps start the copy on the first that sees it, the answer's status beside it.
template <bool kLora>
__device__ __forceinline__ void cpu_wait_body(const MoeDispatch& dispatch, const MoeExpertSource& source, const CpuCall* __restrict__ call, int hidden,
                                              bf16* __restrict__ outputs) {
    constexpr int kJobsPerCta = (offloaded_moe::kMaxCpuJobs + kWaitCtas - 1) / kWaitCtas;
    constexpr int kSlots      = kJobsPerCta * offloaded_moe::kMaxCpuColumns;
    constexpr int kPollers    = 3;
    enum : int { kAwaited = 0, kThere = 1, kSilent = 2 };
    __shared__ int entries[kSlots];
    __shared__ volatile int answer;
    const auto sequence = static_cast<std::uint32_t>(call->pending);
    const int n         = call->jobs;
    if (static_cast<int>(blockIdx.x) >= kWaitCtas) {
        if (sequence != 0) { warm_l2(source.l2_warm, static_cast<int>(blockIdx.x) - kWaitCtas); }
        return;
    }
    if (sequence == 0 || static_cast<int>(blockIdx.x) >= n) { return; }
    // Local job k is job blockIdx.x + k * kWaitCtas; local slot k * kMaxCpuColumns + c holds the
    // output entry of its column c (-1: unused), as slot i * kMaxCpuColumns + c of y does for job i.
    for (int s = threadIdx.x; s < kSlots; s += blockDim.x) { entries[s] = -1; }
    if (threadIdx.x == 0) { answer = kAwaited; }
    __syncthreads();
    const int mine = (n - 1 - static_cast<int>(blockIdx.x)) / kWaitCtas + 1;
    if (threadIdx.x < mine) {
        const int k      = threadIdx.x;
        const int job    = call->job[blockIdx.x + k * kWaitCtas], expert = dispatch.jobs[job & ((1 << kCpuPartShift) - 1)];
        const int first  = dispatch.offsets[expert] + (job >> kCpuPartShift) * offloaded_moe::kMaxCpuColumns;
        const int count  = min(dispatch.offsets[expert + 1] - first, offloaded_moe::kMaxCpuColumns);
        for (int c = 0; c < count; ++c) { entries[k * offloaded_moe::kMaxCpuColumns + c] = dispatch.entries[first + c]; }
    }
    __syncthreads();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (warp > 0 && warp < kPollers) {
        if ((threadIdx.x & 31U) == 0) {
            const auto* done = reinterpret_cast<const volatile std::uint32_t*>(source.cpu.done);
            __nanosleep(static_cast<unsigned>(400 * warp));
            while (answer == kAwaited) {
                if (*done == sequence) {
                    __threadfence_system();
                    answer = kThere;
                    break;
                }
                __nanosleep(200);
            }
        }
        return;
    }
    if (threadIdx.x == 0) {
        // The wait lasts while the host's heartbeat changes (an SSD-served job may take seconds), at
        // most kHostAnswerBoundFactor heartbeat bounds in all; without a heartbeat it is bounded at 2 s. A silent
        // or stalled host fails the call through its error word (unreported without one), never a
        // trap: that would lose the context.
        const auto* done  = reinterpret_cast<const volatile std::uint32_t*>(source.cpu.done);
        const auto* beat  = reinterpret_cast<const volatile std::uint32_t*>(source.cpu.heartbeat);
        std::uint32_t seen = beat != nullptr ? *beat : 0;
        std::uint64_t since = global_ns();
        const std::uint64_t entered = since;
        const std::uint64_t limit = beat != nullptr ? source.heartbeat_timeout_ns : 2000000000ULL;
        std::uint64_t poll        = entered + kErrorPollNs;
        while (answer == kAwaited) {
            const std::uint32_t word = *done, pulse = beat != nullptr ? *beat : 0; // one trip for both
            if (word == sequence) {
                __threadfence_system();
                answer = kThere;
                break;
            }
            const std::uint64_t now = global_ns();
            if (beat != nullptr && pulse != seen) {
                seen  = pulse;
                since = now;
            } else if (now - since > limit) {
                report_error(source, offloaded_moe::kErrorHostSilent);
                answer = kSilent;
                break;
            }
            if (beat != nullptr && now - entered > offloaded_moe::kHostAnswerBoundFactor * limit) {
                report_error(source, offloaded_moe::kErrorHostStalled);
                answer = kSilent;
                break;
            }
            // The call has failed elsewhere: its answer is no longer of use, and the host may never give it.
            if (now >= poll) {
                poll = now + kErrorPollNs;
                if (error_set(source)) {
                    answer = kSilent;
                    break;
                }
            }
            __nanosleep(200);
        }
        if (source.wait_ns != nullptr && blockIdx.x == 0) {
            atomicAdd(source.wait_ns, static_cast<unsigned long long>(global_ns() - entered));
        }
    }
    if (warp == 0) { return; }
    while (answer == kAwaited) { __nanosleep(64); }
    if (answer == kSilent) { return; }
    __threadfence_block(); // with the poller's fence before its store: what the host wrote before its word is seen here
    const int copier = static_cast<int>(threadIdx.x) - 32 * kPollers, copiers = static_cast<int>(blockDim.x) - 32 * kPollers;
    const bool reports = copier == 0 && blockIdx.x == 0 && source.cpu.status != nullptr;
    const std::uint32_t status = reports ? *reinterpret_cast<const volatile std::uint32_t*>(source.cpu.status) : 0U;
    // The copy issues each thread's loads from mapped memory in batches before storing them, so a
    // batch costs one PCIe round trip rather than one per load. .cv loads: y is rewritten by every
    // layer's request.
    constexpr int kBatch = 8;
    const int vectors    = hidden * 2 / 16; // 16-byte vectors per column
    const int items      = mine * offloaded_moe::kMaxCpuColumns * vectors;
    const auto* y        = reinterpret_cast<const int4*>(source.cpu.y);
    auto* out            = reinterpret_cast<int4*>(outputs);
    const auto y_item    = [&](int item) {
        const int slot = item / vectors, k = slot / offloaded_moe::kMaxCpuColumns;
        const int job  = static_cast<int>(blockIdx.x) + k * kWaitCtas;
        return (static_cast<std::size_t>(job) * offloaded_moe::kMaxCpuColumns + slot % offloaded_moe::kMaxCpuColumns) *
                   vectors + item % vectors;
    };
    for (int base = copier; base < items; base += kBatch * copiers) {
        int4 loaded[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            const int item = base + b * copiers;
            if (item < items && entries[item / vectors] >= 0) { loaded[b] = __ldcv(y + y_item(item)); }
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            const int item = base + b * copiers;
            if (item >= items) { continue; }
            const int entry = entries[item / vectors];
            if (entry >= 0) { out[static_cast<std::size_t>(entry) * vectors + item % vectors] = loaded[b]; }
        }
    }
    if constexpr (kLora) { // the service's y holds the down rows' term already: h = 0 adds none here
        const int own = source.lora.inter * 2 / 16;
        for (int item = copier; item < mine * offloaded_moe::kMaxCpuColumns * own; item += copiers) {
            const int entry = entries[item / own];
            if (entry >= 0) { reinterpret_cast<int4*>(source.lora.h)[static_cast<std::size_t>(entry) * own + item % own] = make_int4(0, 0, 0, 0); }
        }
    }
    if (status != 0) { report_error(source, status); }
}

// kChained: a programmatic dependent of the experts' last pass. It reads what the plan wrote, before that pass, and writes the CPU jobs'
// outputs, which no pass writes, so it waits for the host beside them; its end is theirs (core/pdl.cuh's consumer protocol).
template <bool kLora, bool kChained>
__global__ void __launch_bounds__(kThreads)
    cpu_wait_kernel(MoeDispatch dispatch, MoeExpertSource source, const CpuCall* __restrict__ call, int hidden,
                    bf16* __restrict__ outputs) {
    cpu_wait_body<kLora>(dispatch, source, call, hidden, outputs);
    if constexpr (kChained) { pdl::wait_for_dependencies(); }
}

// --------------------------------------------------------------------------------------- combine

struct NoLora {}; // a combine without an adapter's terms
template <class Lora>
inline constexpr bool kAdapted = !std::is_same_v<Lora, NoLora>;
constexpr int kCombineInjectMaxTopK = 16, kCombineInjectMaxStreams = 4;

// The ranks of slot k (top_k: the shared expert's) of column t.
__device__ __forceinline__ const float* slot_ranks(const CombineLora& lora, int t, int top_k, int k) {
    return lora.u + (k == top_k ? static_cast<std::int64_t>(lora.entries) + t : static_cast<std::int64_t>(t) * top_k + k) * kCombineLoraMaxRank;
}

// A wider call than a grid's rows (a 122B prefill pass of 94K columns) gives each row of blocks
// several columns, each computed as alone (core/grid_rows.h).
template <bool kMasked, class Lora>
__global__ void combine_kernel(const bf16* __restrict__ outputs, const float* __restrict__ weights,
                               const float* __restrict__ shared_gate, const bf16* __restrict__ shared,
                               int hidden, int top_k, int columns, bf16* __restrict__ y, MoeColumnMask mask, Lora lora) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) { return; }
    [[maybe_unused]] float routed_b[kCombineLoraMaxRank], shared_b[kCombineLoraMaxRank];
    if constexpr (kAdapted<Lora>) {
        expert_lora::combine_row(lora.routed, hidden, d, routed_b);
        expert_lora::combine_row(lora.shared, hidden, d, shared_b);
    }
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        if constexpr (kMasked) {
            // A masked column has no outputs (no dispatch entry): its y is 0.
            if (!column_live(mask, t)) {
                y[static_cast<std::size_t>(t) * hidden + d] = __float2bfloat16_rn(0.0F);
                continue;
            }
        }
        float sum = 0.0F;
        for (int k = 0; k < top_k; ++k) { // fixed rank order: placement-invariant
            float o = __bfloat162float(outputs[(static_cast<std::size_t>(t) * top_k + k) * hidden + d]);
            if constexpr (kAdapted<Lora>) { o = expert_lora::combine_add(routed_b, slot_ranks(lora, t, top_k, k), lora.routed.rank, o); }
            sum += weights[static_cast<std::size_t>(t) * top_k + k] * o;
        }
        float own = __bfloat162float(shared[static_cast<std::size_t>(t) * hidden + d]);
        if constexpr (kAdapted<Lora>) { own = expert_lora::combine_add(shared_b, slot_ranks(lora, t, top_k, top_k), lora.shared.rank, own); }
        sum += shared_gate[t] * own;
        y[static_cast<std::size_t>(t) * hidden + d] = __float2bfloat16_rn(sum);
    }
}

// combine_kernel's y, kept in a register, injected into the residual streams as
// hyper_connection_inject does: residual[s*H+d,t] = bf16(residual + inject[s,t] * y[d,t]). A column's loads (its
// experts' outputs and weights, the shared expert, the injects and the residual streams) all issue before the sums use
// any, one L2 round trip rather than one per batch the compiler formed from a runtime-length loop (candidates TM-08,
// ninferpro 4dd57a0d9a); the sums keep their order, so the bits are those of moe_combine + hyper_connection_inject.
template <class Lora>
__global__ void combine_inject_kernel(const bf16* __restrict__ outputs, const float* __restrict__ weights,
                                      const float* __restrict__ shared_gate, const bf16* __restrict__ shared,
                                      const float* __restrict__ inject, int hidden, int top_k, int streams,
                                      int columns, bf16* __restrict__ residual, Lora lora) {
    // A programmatic dependent; its small grid lets the next mixer launch and fetch its weights at once.
    pdl::enter();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) { return; }
    for (int t = blockIdx.y; t < columns; t += gridDim.y) { // grid_rows, as combine_kernel
        const std::size_t width = static_cast<std::size_t>(streams) * hidden;
        float w[kCombineInjectMaxTopK], o[kCombineInjectMaxTopK];
#pragma unroll
        for (int k = 0; k < kCombineInjectMaxTopK; ++k) {
            if (k < top_k) {
                w[k] = weights[static_cast<std::size_t>(t) * top_k + k];
                o[k] = __bfloat162float(outputs[(static_cast<std::size_t>(t) * top_k + k) * hidden + d]);
            }
        }
        const float gate = shared_gate[t];
        float own        = __bfloat162float(shared[static_cast<std::size_t>(t) * hidden + d]);
        float a[kCombineInjectMaxStreams], r[kCombineInjectMaxStreams];
#pragma unroll
        for (int s = 0; s < kCombineInjectMaxStreams; ++s) {
            if (s < streams) {
                a[s] = inject[static_cast<std::size_t>(t) * streams + s];
                r[s] = __bfloat162float(residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d]);
            }
        }
        if constexpr (kAdapted<Lora>) {
            float routed_b[kCombineLoraMaxRank], shared_b[kCombineLoraMaxRank];
            expert_lora::combine_row(lora.routed, hidden, d, routed_b);
            expert_lora::combine_row(lora.shared, hidden, d, shared_b);
#pragma unroll
            for (int k = 0; k < kCombineInjectMaxTopK; ++k) {
                if (k < top_k) { o[k] = expert_lora::combine_add(routed_b, slot_ranks(lora, t, top_k, k), lora.routed.rank, o[k]); }
            }
            own = expert_lora::combine_add(shared_b, slot_ranks(lora, t, top_k, top_k), lora.shared.rank, own);
        }
        float sum = 0.0F;
#pragma unroll
        for (int k = 0; k < kCombineInjectMaxTopK; ++k) { // fixed rank order: placement-invariant
            if (k < top_k) { sum += w[k] * o[k]; }
        }
        sum += gate * own;
        const float v = __bfloat162float(__float2bfloat16_rn(sum));
#pragma unroll
        for (int s = 0; s < kCombineInjectMaxStreams; ++s) {
            if (s < streams) {
                residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d] =
                    __float2bfloat16_rn(r[s] + a[s] * v);
            }
        }
    }
}

void require_combine_lora(const CombineLora& lora, int top_k, int columns) {
    const auto fits = [](const CombineLora::Part& p) {
        return p.rank == 0 || (p.rank > 0 && p.rank <= kCombineLoraMaxRank && p.b != nullptr);
    };
    require(lora.present() && lora.u != nullptr && lora.entries == top_k * columns && fits(lora.routed) && fits(lora.shared),
            "combine: an adapter's down terms need their ranks (expert_lora_combine_ranks) and factors of at most four");
}

} // namespace

void moe_route(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, cudaStream_t stream,
               RouterLogits precision) {
    require(contiguous(logits, DType::FP32) && contiguous(routing.ids, DType::I32) &&
                contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32),
            "route requires contiguous FP32 logits and I32/FP32 outputs");
    const int experts = logits.ne[0] - 1, columns = logits.ne[1];
    require(experts > 0 && experts <= 512 && top_k > 0 && top_k <= 16 && top_k <= experts && columns > 0,
            "route supports up to 512 experts and top-16");
    require(routing.ids.ne[0] == top_k && routing.ids.ne[1] == columns && routing.weights.ne[0] == top_k &&
                routing.weights.ne[1] == columns && routing.shared_gate.numel() == columns,
            "route output shapes disagree");
    const int warps_per_block = kThreads / 32;
    CUDA_CHECK(pdl::launch_consumer({dim3((columns + warps_per_block - 1) / warps_per_block), dim3(kThreads), 0, stream},
                                    route_kernel, static_cast<const float*>(logits.data), experts, columns,
                                    static_cast<int>(top_k), precision == RouterLogits::kBf16,
                                    static_cast<std::int32_t*>(routing.ids.data),
                                    static_cast<float*>(routing.weights.data),
                                    static_cast<float*>(routing.shared_gate.data)));
}

std::size_t moe_route_counts_workspace_bytes(std::int32_t experts) {
    return static_cast<std::size_t>(kRouteCountStripes) * static_cast<std::size_t>(experts) * sizeof(std::int32_t);
}

void moe_route_counts(const Tensor& logits, std::int32_t top_k, std::int32_t* counts, void* workspace,
                      cudaStream_t stream, RouterLogits precision) {
    require(contiguous(logits, DType::FP32) && counts != nullptr && workspace != nullptr,
            "route counts require contiguous FP32 logits, counts and workspace");
    const int experts = logits.ne[0] - 1, columns = logits.ne[1];
    require(experts > 0 && experts <= 512 && top_k > 0 && top_k <= 16 && top_k <= experts && columns > 0,
            "route supports up to 512 experts and top-16");
    auto* stripes = static_cast<std::int32_t*>(workspace);
    require(cudaMemsetAsync(stripes, 0, moe_route_counts_workspace_bytes(experts), stream) == cudaSuccess,
            "route counts could not clear their stripes");
    const int warps_per_block = kThreads / 32;
    CUDA_CHECK(pdl::launch_consumer({dim3((columns + warps_per_block - 1) / warps_per_block), dim3(kThreads), 0, stream},
                                    route_counts_kernel, static_cast<const float*>(logits.data), experts, columns,
                                    static_cast<int>(top_k), precision == RouterLogits::kBf16, stripes));
    CUDA_CHECK(pdl::launch_consumer({dim3((experts + kThreads - 1) / kThreads), dim3(kThreads), 0, stream},
                                    route_counts_merge_kernel, static_cast<const std::int32_t*>(stripes), experts,
                                    counts));
}

void moe_route_pooled(const Tensor& logits, std::int32_t top_k, const Tensor& slot_of, std::int32_t* demand,
                      MoeRouting& routing, cudaStream_t stream, RouterLogits precision) {
    require(contiguous(logits, DType::FP32) && contiguous(slot_of, DType::I32) && contiguous(routing.ids, DType::I32) &&
                contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32),
            "pooled route requires contiguous FP32 logits, an I32 slot table and I32/FP32 outputs");
    const int experts = logits.ne[0] - 1, columns = logits.ne[1];
    require(experts > 0 && experts <= 512 && top_k > 0 && top_k <= 16 && top_k <= experts && columns > 0,
            "pooled route supports up to 512 experts and top-16");
    require(slot_of.numel() == experts && demand != nullptr, "pooled route needs a slot per expert and demand counts");
    require(routing.ids.ne[0] == top_k && routing.ids.ne[1] == columns && routing.weights.ne[0] == top_k &&
                routing.weights.ne[1] == columns && routing.shared_gate.numel() == columns,
            "pooled route output shapes disagree");
    const int warps_per_block = kThreads / 32;
    CUDA_CHECK(pdl::launch_consumer({dim3((columns + warps_per_block - 1) / warps_per_block), dim3(kThreads), 0, stream},
                                    route_pooled_kernel, static_cast<const float*>(logits.data), experts, columns,
                                    static_cast<int>(top_k), precision == RouterLogits::kBf16,
                                    static_cast<const std::int32_t*>(slot_of.data), demand,
                                    static_cast<std::int32_t*>(routing.ids.data),
                                    static_cast<float*>(routing.weights.data),
                                    static_cast<float*>(routing.shared_gate.data)));
}

void moe_pool_write(std::int32_t* slot_of, const MoePoolWrites& writes, cudaStream_t stream) {
    require(slot_of != nullptr && writes.count >= 0 && writes.count <= kMoePoolWrites, "pool writes out of range");
    if (writes.count == 0) { return; }
    pool_write_kernel<<<1, 32, 0, stream>>>(slot_of, writes);
    CUDA_CHECK(cudaGetLastError());
}

void moe_pool_drain(std::int32_t* demand, std::int32_t* host, std::int32_t n, cudaStream_t stream) {
    require(demand != nullptr && host != nullptr && n > 0, "pool drain needs demand counts and a pinned destination");
    pool_drain_kernel<<<1, 512, 0, stream>>>(demand, host, n);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t moe_dispatch_bytes(std::int32_t experts, std::int32_t entries) {
    const std::size_t words = static_cast<std::size_t>(experts) * 4 + 1 + 1 + static_cast<std::size_t>(entries);
    return (words * sizeof(std::int32_t) + 255) / 256 * 256;
}

MoeDispatch carve_moe_dispatch(void* base, std::int32_t experts, std::int32_t entries) {
    auto* p = static_cast<std::int32_t*>(base);
    MoeDispatch out;
    out.counts    = p;
    out.offsets   = out.counts + experts;
    out.cursor    = out.offsets + experts + 1;
    out.jobs      = out.cursor + experts;
    out.job_count = out.jobs + experts;
    out.entries   = out.job_count + 1;
    out.job_slots = experts;
    (void)entries;
    return out;
}

namespace {

// A column mask covers whole rows of the call's columns (MoeColumnMask); with a shared job, the
// shared entries of masked columns are dropped too, and without one (a dense shared expert beside the
// call) only routed entries exist.
bool masked_call(const MoeColumnMask& mask, int columns, bool shared_job) {
    (void)shared_job;
    if (mask.valid == nullptr) { return false; }
    require(mask.width > 0 && columns % mask.width == 0, "a column mask needs whole rows of the call's columns");
    return true;
}

} // namespace

void moe_dispatch(const MoeRouting& routing, std::int32_t experts, MoeDispatch& dispatch,
                  std::int32_t* route_log, cudaStream_t stream, bool shared_job) {
    require(contiguous(routing.ids, DType::I32), "dispatch requires contiguous I32 routed ids");
    const int routed = static_cast<int>(routing.ids.numel()), columns = routing.ids.ne[1];
    const int top_k  = routing.ids.ne[0];
    // A shared job is expert E with one entry per column after the routed ones.
    const int jobs_experts = experts + (shared_job ? 1 : 0), entries = routed + (shared_job ? columns : 0);
    const int shared       = shared_job ? experts : -1;
    require(jobs_experts > 0 && jobs_experts <= kDispatchThreads, "dispatch supports up to 1024 experts");
    const bool masked     = masked_call(routing.mask, columns, shared_job);
    dispatch.shared_first = shared_job ? routed : 0x7FFFFFFF;
    dispatch.job_lines    = nullptr;
    const auto* ids       = static_cast<const std::int32_t*>(routing.ids.data);
    if (entries <= kDispatchThreads) {
        // Decode and verification widths (k * T <= 1024): one kernel and no memset node.
        CUDA_CHECK(pdl::launch_consumer({dim3(1), dim3(kDispatchThreads), 0, stream},
                                        masked ? dispatch_small_kernel<true> : dispatch_small_kernel<false>, ids,
                                        entries, routed, shared, jobs_experts, dispatch, route_log, routing.mask,
                                        top_k));
        return;
    }
    require(cudaMemsetAsync(dispatch.counts, 0, sizeof(std::int32_t) * jobs_experts, stream) == cudaSuccess,
            "dispatch could not clear its counts");
    const int grid = (entries + kThreads - 1) / kThreads;
    if (masked) {
        count_kernel<true><<<grid, kThreads, 0, stream>>>(ids, entries, routed, shared, dispatch.counts, route_log,
                                                          routing.mask, top_k);
    } else {
        count_kernel<false><<<grid, kThreads, 0, stream>>>(ids, entries, routed, shared, dispatch.counts, route_log,
                                                           routing.mask, top_k);
    }
    check_launch("count");
    scan_kernel<<<1, kDispatchThreads, 0, stream>>>(dispatch.counts, jobs_experts, dispatch.offsets, dispatch.cursor,
                                                    dispatch.jobs, dispatch.job_count);
    check_launch("scan");
    if (masked) {
        scatter_kernel<true><<<grid, kThreads, 0, stream>>>(ids, entries, routed, shared, dispatch.cursor,
                                                            dispatch.entries, routing.mask, top_k);
    } else {
        scatter_kernel<false><<<grid, kThreads, 0, stream>>>(ids, entries, routed, shared, dispatch.cursor,
                                                             dispatch.entries, routing.mask, top_k);
    }
    check_launch("scatter");
}

void moe_route_dispatch(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, MoeDispatch& dispatch,
                        std::int32_t* route_log, cudaStream_t stream, RouterLogits precision, bool shared_job) {
    const int experts = logits.ne[0] - 1, columns = logits.ne[1];
    const std::int64_t entries = static_cast<std::int64_t>(columns) * (top_k + (shared_job ? 1 : 0));
    if (columns > kRouteDispatchColumns || entries > kDispatchThreads) {
        require(dispatch.split_columns == 0, "a split dispatch takes at most 32 columns");
        moe_route(logits, top_k, routing, stream, precision);
        moe_dispatch(routing, experts, dispatch, route_log, stream, shared_job);
        return;
    }
    require(dispatch.split_columns == 0 || entries <= dispatch.job_slots, "a split dispatch needs a job word an entry");
    require(experts + (shared_job ? 1 : 0) <= kDispatchThreads, "dispatch supports up to 1024 experts");
    dispatch.shared_first = shared_job ? columns * top_k : 0x7FFFFFFF;
    dispatch.job_lines    = nullptr;
    require(contiguous(logits, DType::FP32) && contiguous(routing.ids, DType::I32) &&
                contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32),
            "route requires contiguous FP32 logits and I32/FP32 outputs");
    require(experts > 0 && experts <= 512 && top_k > 0 && top_k <= 16 && top_k <= experts && columns > 0,
            "route supports up to 512 experts and top-16");
    require(routing.ids.ne[0] == top_k && routing.ids.ne[1] == columns && routing.weights.ne[0] == top_k &&
                routing.weights.ne[1] == columns && routing.shared_gate.numel() == columns,
            "route output shapes disagree");
    const bool masked = masked_call(routing.mask, columns, shared_job);
    CUDA_CHECK(pdl::launch_consumer({dim3(1), dim3(kDispatchThreads), 0, stream},
                                    masked ? route_dispatch_kernel<true> : route_dispatch_kernel<false>,
                                    static_cast<const float*>(logits.data), experts, columns,
                                    static_cast<int>(top_k), precision == RouterLogits::kBf16, shared_job,
                                    static_cast<std::int32_t*>(routing.ids.data),
                                    static_cast<float*>(routing.weights.data),
                                    static_cast<float*>(routing.shared_gate.data), dispatch, route_log, routing.mask));
}

std::size_t moe_experts_workspace_bytes(const moe::ExpertShape& shape, std::int32_t max_jobs, std::int32_t entries,
                                        std::int32_t columns, moe::ExpertActivation activation,
                                        moe::WideA16 wide_a16) {
    return moe::wide::experts_workspace_bytes(shape, max_jobs, entries, columns, activation, wide_a16);
}

namespace {

constexpr std::size_t kFetchCallOffset = (sizeof(CpuCall) + 63) / 64 * 64;
static_assert(kFetchCallOffset + sizeof(FetchCall) <= moe::wide::kCpuCallBytes,
              "the workspace reserves kCpuCallBytes for a call's CPU and fetch bookkeeping");

// The CPU bookkeeping of a call in its workspace.
CpuCall* cpu_call_of(void* workspace, const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                     std::int32_t entries, std::int32_t** flags) {
    const auto layout = moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, entries, x.ne[1],
                                                           source.activation, source.wide_a16);
    if (flags != nullptr) { *flags = layout.cpu_flags; }
    return static_cast<CpuCall*>(layout.cpu_call);
}

// The fetch bookkeeping of a call in its workspace, after the CPU's.
FetchCall* fetch_call_of(void* workspace, const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                         std::int32_t entries) {
    const auto layout = moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, entries, x.ne[1],
                                                           source.activation, source.wide_a16);
    return reinterpret_cast<FetchCall*>(static_cast<std::byte*>(layout.cpu_call) + kFetchCallOffset);
}

// The arithmetic the CPU route has for an MXFP4 bank: the exact A16 sums, on x and h as they are or rounded to MXFP8
// (MissRequest::a8).
bool mxfp4_cpu_route(const MoeExpertSource& source) {
    return source.activation == moe::ExpertActivation::kA16 &&
           (source.wide_a16 == moe::WideA16::kExact || source.wide_a16 == moe::WideA16::kBf16Wide || source.wide_a16 == moe::WideA16::kA8);
}

bool cpu_served(const Tensor& x, const MoeExpertSource& source) {
    return source.cpu.max_jobs > 0 && x.ne[1] <= source.cpu.max_columns;
}

// A plan in the route's block sends its request as a message (miss_request.h).
void require_cpu_message(const MoeExpertSource& source, int columns) {
    require(source.cpu.message != nullptr && source.cpu.message_x != nullptr && columns <= offloaded_moe::kMessageColumns &&
                reinterpret_cast<std::uintptr_t>(source.cpu.message_x) % 16 == 0,
            "the CPU channel has no messages");
}

void require_cpu_channel(const Tensor& x, const MoeExpertSource& source) {
    require(!mxfp4_bank(source) || mxfp4_cpu_route(source), "MXFP4 CPU misses take the exact A16 and MXFP8 routes");
    require(source.cpu.request != nullptr && source.cpu.x != nullptr && source.cpu.y != nullptr &&
                source.cpu.done != nullptr && source.cpu.sequence != nullptr &&
                source.cpu.max_jobs <= offloaded_moe::kMaxCpuJobs && source.cpu.wide_jobs >= 0 &&
                source.cpu.wide_jobs <= offloaded_moe::kMaxCpuJobs &&
                source.cpu.max_columns <= offloaded_moe::kMaxCpuWideCallColumns && source.cpu.max_job_columns >= 1 &&
                source.cpu.max_job_columns <= offloaded_moe::kMaxCpuColumns &&
                source.cpu.max_split_columns >= 0 && source.cpu.max_split_columns <= offloaded_moe::kMaxCpuSplitColumns &&
                reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(source.cpu.x) % 16 == 0,
            "CPU channel is incomplete");
    // A CPU-served W4A16 miss must take the GPU narrow route's arithmetic, or its output would depend
    // on placement. A service set up for the 8-bit route computes exactly for calls off it (MissRequest::a8 clear:
    // a decode call where --a8-activations applies to prompt calls alone).
    require(source.activation != offloaded_moe::ExpertActivation::kA16 || source.cpu.narrow_a16 == source.narrow_a16 ||
                (source.cpu.narrow_a16 == offloaded_moe::NarrowA16::kA8 &&
                 source.narrow_a16 == offloaded_moe::NarrowA16::kExact) ||
                // A fast path whose misses stay exact (narrow_b16_fp8.cuh).
                (source.cpu.narrow_a16 == offloaded_moe::NarrowA16::kExact && fp8_b16_call(source, static_cast<int>(x.ne[1]))),
            "CPU channel computes another W4A16 narrow arithmetic than the call");
    require(!ggml_bank(source) || (source.cpu.ggml_a8 != 0) == source.ggml.a8,
            "CPU channel computes another GGUF activation route than the call (--a8-activations)");
    require(source.cpu.shape == source.shape, "CPU channel computes another expert geometry than the call");
    // An MXFP4 bank's geometry is its own (wide_expert.h mxfp4_call_supported), so the check above admits only an
    // MXFP4 service (CpuMissService::Options::mxfp4) for it, and no MXFP4 service for another bank.
    require(mxfp4_bank(source) == (source.shape == offloaded_moe::kMistral5Shape),
            "CPU channel: Mistral 5's expert geometry is the MXFP4 banks' alone");
}

bool fetch_served(const MoeExpertSource& source) { return source.fetch.request != nullptr; }

void require_fetch_channel(const MoeExpertSource& source, std::int32_t max_jobs) {
    require(source.host_table != nullptr && source.fetch.response != nullptr && source.fetch.consumed != nullptr &&
                source.fetch.sequence != nullptr && source.fetch.heartbeat != nullptr && source.staging_slots > 0 &&
                max_jobs <= offloaded_moe::kMaxFetch + (source.shared_record != nullptr ? 1 : 0),
            "experts fetch channel is incomplete (it needs a host table, staging and at most kMaxFetch jobs, and one "
            "more for a shared job)");
}

// The call's routing-independent preparation, before any fork of its passes: the narrow ring's x (its job words
// and counters cleared), a ggml bank's x limbs (on the 8-bit route its codes) and its jobs' gate/up CTA counts,
// an NVFP4 bank's 8-bit codes, or an NVFP4 W4A16 call's x for the row-pair kernels (A16Act blocks, its jobs' h
// counts cleared) or the tensor-core narrow kernels (x limbs, its jobs' gate/up CTA counts cleared), each encoded
// once per call, or an NVFP4 W4A4 tensor-core narrow call's gate/up CTA counts cleared.
// Whether prepare_x launches anything for the call (a ring, a ggml bank, an 8-bit NVFP4 call, a W4A16 narrow call
// at a tensor-core narrow geometry: a16_rows_call implies a16_nmma_call, or a W4A4 narrow call with per-job counts).
bool prepares_x(const Tensor& x, const MoeExpertSource& source, const moe::wide::ExpertsWorkspace& layout) {
    const int columns   = static_cast<int>(x.ne[1]);
    const bool nvfp4_a8 = nvfp4_a8_call(source, columns);
    // x is read as given, and the kernel that plans such a call clears its counts; where none does, the experts' call clears them itself.
    if (fp8_b16_in_place(source, columns)) { return false; }
    return (layout.x_acts != nullptr && !nvfp4_a8) || ggml_bank(source) || nvfp4_a8 || nvfp4_a8_wide_call(source, columns) ||
           a16_nmma_call(source, columns, layout) || b16_narrow_call(source, layout) ||
           (a4_nmma_call(source, columns, layout) && layout.job_ctas != nullptr);
}

void prepare_x(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
               const moe::wide::ExpertsWorkspace& layout, cudaStream_t stream) {
    const int columns        = static_cast<int>(x.ne[1]);
    const bool nvfp4_a8      = nvfp4_a8_call(source, columns);
    const bool nvfp4_a8_wide = nvfp4_a8_wide_call(source, columns);
    if (layout.x_acts != nullptr && !nvfp4_a8) { launch_ring_prepare(x, layout, static_cast<int>(max_jobs), stream); }
    if (fp8_b16_call(source, columns)) { // the jobs' counts alone
        launch_prepare_a4_nmma(static_cast<int>(max_jobs), layout, stream);
        return;
    }
    if (mxfp4_bank(source)) {
        const bool b16 = source.wide_a16 == moe::WideA16::kBf16;
        if (b16 || source.wide_a16 == moe::WideA16::kBf16Wide) { moe_nvfp4::launch_encode_mxfp4_b16(x, layout.x_terms_plane, stream); }
        if (b16) { return; }
        if (source.activation == moe::ExpertActivation::kA4) {
            moe_nvfp4::launch_encode_mxfp4(x, layout.x_limbs, stream);
        } else if (source.wide_a16 == moe::WideA16::kA8) {
            Tensor q(layout.x_limbs, DType::FP8_E4M3FN, {x.ne[0], columns});
            Tensor e(layout.x_limbs + q.bytes(), DType::U8, {x.ne[0] / 32, columns});
            mxfp8_activation(x, q, e, Mxfp8ZeroScale::FlushToZero, stream);
        } else {
            launch_prepare_mxfp4(x, static_cast<int>(max_jobs), layout, stream);
        }
    } else if (ggml_bank(source) && a8_call(source, columns)) {
        launch_encode_x_ggml_a8(x, layout, stream);
    } else if (ggml_bank(source)) {
        launch_encode_x_ggml(x, source.shape, static_cast<int>(max_jobs), layout, stream);
        // A block-FP8 bank's 8-bit wide call: its wide jobs read x as MXFP8 terms, its narrow jobs the limbs above.
        if (fp8_a8_wide_call(source, columns)) { launch_encode_x_fp8_a8(x, source, layout, stream); }
    } else if (nvfp4_a8 || nvfp4_a8_wide) {
        launch_encode_x_nvfp4_a8(x, source, layout, stream);
    } else if (a16_rows_call(source, columns, layout)) {
        launch_prepare_a16_rows(x, source.shape, static_cast<int>(max_jobs), layout, stream);
    } else if (a16_nmma_call(source, columns, layout)) {
        launch_prepare_a16_nmma(x, source.shape, static_cast<int>(max_jobs), layout, stream);
    } else if (b16_narrow_call(source, layout) || (a4_nmma_call(source, columns, layout) && layout.job_ctas != nullptr)) {
        // The tensor-core narrow kernels' gate/up CTA counts (ZK-04); the BF16 passes read x as given.
        launch_prepare_a4_nmma(static_cast<int>(max_jobs), layout, stream);
    }
}

} // namespace

bool moe_experts_prepares(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs, void* workspace,
                          const Tensor& outputs) {
    // The lossless route encodes inside its passes; the BF16 prompt route reads x as given.
    if (source.wide_a16 == moe::WideA16::kLossless || source.wide_a16 == moe::WideA16::kBf16) { return false; }
    return prepares_x(x, source, moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, outputs.ne[1], x.ne[1],
                                                                     source.activation, source.wide_a16));
}

namespace {
#include "ops/offloaded_sparse_moe/cuda/latent_front.cuh"
#include "ops/offloaded_sparse_moe/cuda/moe_front.cuh"
} // namespace

std::size_t moe_front_exchange_bytes() noexcept {
    return sizeof(MoeFrontExchange) + 128 + sizeof(uint4) * kScaledLineVectors * kMoeFrontEntries; // the lines behind it, aligned
}

// Whether the front of this call also makes the CPU plan (its passes in place, its misses served by the CPU).
static bool moe_front_served(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs) {
    return fp8_b16_lined(source, static_cast<int>(x.ne[1]), max_jobs) && cpu_served(x, source);
}

bool moe_front_admits(const Tensor& x, const Tensor& router, const Tensor& score, const MoeExpertSource& source, std::int32_t top_k,
                      std::int32_t max_jobs, void* workspace, const Tensor& outputs) {
    const auto columns = static_cast<int>(x.ne[1]);
    if (moe_front_served(x, source, max_jobs)) {
        return columns >= 1 && top_k == kMoeFrontTop && x.ne[0] == kMoeFrontHidden && router.ne[0] == kMoeFrontHidden && router.ne[1] == kMoeFrontExperts &&
               score.numel() == kMoeFrontHidden && max_jobs <= kMoeFrontEntries && source.frames != nullptr && source.route_columns == 0;
    }
    if (columns > moe::kMaxColumns && moe_split_columns(source, columns, top_k * columns) == 0) { return false; } // a line holds eight entries
    if (columns < 1 || columns > kMoeFrontColumns || top_k != kMoeFrontTop || x.ne[0] != kMoeFrontHidden || router.ne[0] != kMoeFrontHidden ||
        router.ne[1] != kMoeFrontExperts || score.numel() != kMoeFrontHidden || max_jobs > kMoeFrontEntries || ggml_bank(source) ||
        source.shape != moe::kQwen4_35BShape || source.scales == nullptr || source.frames == nullptr || source.shared_record != nullptr ||
        source.route_columns > moe::kMaxColumns || cpu_served(x, source) || fetch_served(source)) {
        return false;
    }
    // Every record where it is: the calls whose passes resolve their records themselves (moe_experts' in_place).
    if (source.staging_slots != 0 || source.host_table != nullptr || source.prefetched != nullptr || source.host_records == nullptr) { return false; }
    const auto layout = moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, outputs.ne[1], columns, source.activation,
                                                           source.wide_a16);
    return a16_nmma_call(source, columns, layout) || b16_narrow_call(source, layout);
}

bool moe_front(const Tensor& x, const Tensor& router, const Tensor& score, std::int32_t top_k, void* exchange, MoeRouting& routing,
               MoeDispatch& dispatch, std::int32_t* route_log, const MoeExpertSource& source, std::int32_t max_jobs, void* workspace,
               const Tensor& outputs, cudaStream_t stream) {
    require(moe_front_admits(x, router, score, source, top_k, max_jobs, workspace, outputs), "moe_front does not take this call (moe_front_admits)");
    const auto columns = static_cast<int>(x.ne[1]);
    require(contiguous(x, DType::BF16) && contiguous(router, DType::BF16) && contiguous(score, DType::BF16) && contiguous(outputs, DType::BF16) &&
                contiguous(routing.ids, DType::I32) && contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32) &&
                routing.ids.ne[0] == top_k && routing.ids.ne[1] == columns && routing.weights.ne[0] == top_k &&
                routing.weights.ne[1] == columns && routing.shared_gate.numel() == columns && routing.mask.valid == nullptr &&
                dispatch.split_columns == (columns > moe::kMaxColumns ? moe::kMaxColumns : 0) && dispatch.route_offsets == nullptr &&
                max_jobs >= std::min(kMoeFrontExperts, top_k * columns),
            "moe_front operands disagree");
    const auto aligned = [](const void* p, std::uintptr_t bytes) { return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % bytes == 0; };
    require(aligned(x.data, 16) && aligned(router.data, 16) && aligned(score.data, 16) && aligned(exchange, 4), "moe_front needs aligned operands");
    const auto layout = moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, outputs.ne[1], columns, source.activation,
                                                           source.wide_a16);
    auto* words = static_cast<MoeFrontExchange*>(exchange);
    auto* lines = reinterpret_cast<uint4*>((reinterpret_cast<std::uintptr_t>(words + 1) + 127) / 128 * 128);
    dispatch.shared_first = 0x7FFFFFFF;
    dispatch.job_lines    = reinterpret_cast<const std::uint32_t*>(lines);
    dispatch.lines_ready  = nullptr; // the experts' passes start behind this kernel
    const MoeFrontArgs args{.dispatch   = dispatch,
                            .source     = source,
                            .x          = static_cast<const bf16*>(x.data),
                            .router     = static_cast<const bf16*>(router.data),
                            .score      = static_cast<const bf16*>(score.data),
                            .exchange   = words,
                            .ids        = static_cast<std::int32_t*>(routing.ids.data),
                            .weights    = static_cast<float*>(routing.weights.data),
                            .gate       = static_cast<float*>(routing.shared_gate.data),
                            .route_log  = route_log,
                            .job_counts = layout.job_ctas,
                            .job_lines  = lines,
                            .x_rows     = layout.x_limbs,
                            .x_emax     = layout.x_emax,
                            .columns    = columns,
                            .max_jobs   = max_jobs,
                            .cpu_flags  = layout.cpu_flags,
                            .call       = static_cast<CpuCall*>(layout.cpu_call)};
    if (moe_front_served(x, source, max_jobs)) {
        require_cpu_channel(x, source);
        require_cpu_message(source, columns);
        const std::size_t staged = static_cast<std::size_t>(std::bit_ceil(static_cast<unsigned>(columns))) * kMoeFrontHidden * sizeof(bf16);
        CUDA_CHECK(pdl::launch_consumer({dim3(kMoeFrontRowCtas + 1), dim3(kThreads), std::max(staged, sizeof(MoeFrontServedShared)), stream},
                                        moe_front_served_kernel, args));
        return true;
    }
    const int encoders = b16_narrow_call(source, layout) ? 0 : columns; // the BF16 passes read x as given
    const auto launch  = [&]<int Columns>() {
        // A row block's columns, rounded up to those it is compiled for.
        const std::size_t staged = std::bit_ceil(static_cast<unsigned>(std::min(columns, moe::kMaxColumns)));
        const std::size_t shared = std::max(staged * kMoeFrontHidden * sizeof(bf16), sizeof(MoeFrontShared<Columns>));
        CUDA_CHECK(pdl::launch_consumer({dim3(Columns / moe::kMaxColumns * kMoeFrontRowCtas + 1 + encoders), dim3(kThreads), shared, stream},
                                        a16_rows_call(source, columns, layout) ? moe_front_kernel<true, Columns> : moe_front_kernel<false, Columns>, args));
    };
    if (columns <= moe::kMaxColumns) {
        launch.template operator()<moe::kMaxColumns>();
    } else {
        launch.template operator()<kMoeFrontColumns>();
    }
    return false;
}

std::size_t latent_front_exchange_bytes() noexcept { return sizeof(FrontExchange); }

bool latent_front_admits(const Weight& router, const Weight& down, const MoeExpertSource& source, std::int32_t columns) {
    const bool shapes = router.n == kFrontExperts && router.k == kFrontInput && down.n == kFrontLatent && down.k == kFrontInput;
    const bool q8     = down.qtype == QType::Q8_G32_FP16 && down.layout == QuantLayout::RowSplit && down.padded_shape[1] == kFrontInput;
    return columns > 0 && columns <= kFrontColumns && shapes && router.qtype == QType::BF16 && (down.qtype == QType::BF16 || q8) &&
           mxfp4_bank(source) && source.shape == moe::kMistral5Shape && source.activation == moe::ExpertActivation::kA16 &&
           source.wide_a16 == moe::WideA16::kExact && !source.ggml.mxfp8_inputs && source.route_columns == 0 && !fetch_served(source) &&
           source.shared_record == nullptr && source.prefetched == nullptr;
}

void latent_front(const Tensor& input, const Weight& router, const Weight& down, const Tensor& bias, float scale, void* exchange,
                  MoeRouting& routing, MoeDispatch& dispatch, std::int32_t* route_log, Tensor& x, const MoeExpertSource& source,
                  std::int32_t max_jobs, void* workspace, const Tensor& outputs, cudaStream_t stream) {
    const int columns = static_cast<int>(input.ne[1]), entries = kFrontTop * columns;
    require(latent_front_admits(router, down, source, columns), "latent_front does not take this call (latent_front_admits)");
    require(contiguous(input, DType::BF16) && input.ne[0] == kFrontInput && contiguous(x, DType::BF16) && x.ne[0] == kFrontLatent &&
                x.ne[1] == columns && contiguous(bias, DType::FP32) && bias.numel() == kFrontExperts &&
                contiguous(outputs, DType::BF16) && outputs.ne[0] == kFrontLatent && outputs.ne[1] == entries,
            "latent_front operands disagree");
    require(contiguous(routing.ids, DType::I32) && contiguous(routing.weights, DType::FP32) &&
                contiguous(routing.shared_gate, DType::FP32) && routing.ids.ne[0] == kFrontTop && routing.ids.ne[1] == columns &&
                routing.weights.ne[0] == kFrontTop && routing.weights.ne[1] == columns && routing.shared_gate.numel() == columns &&
                routing.mask.valid == nullptr && dispatch.split_columns == 0,
            "latent_front route outputs disagree");
    const auto aligned = [](const void* p, std::uintptr_t bytes) { return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % bytes == 0; };
    require(aligned(input.data, 16) && aligned(router.qdata, 16) && aligned(down.qdata, 16) && aligned(exchange, 4) &&
                (down.qtype == QType::BF16 || aligned(down.scales, 2)) && std::isfinite(scale) && scale > 0 && max_jobs >= entries,
            "latent_front needs aligned weights, input and exchange, a positive scale and a job an entry");
    const bool cpu = cpu_served(x, source);
    if (cpu) {
        require_cpu_channel(x, source);
        require_cpu_message(source, columns);
    }
    dispatch.shared_first = 0x7FFFFFFF;
    const auto layout     = moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, outputs.ne[1], columns,
                                                               source.activation, source.wide_a16);
    dispatch.job_lines    = layout.job_lines;
    dispatch.lines_ready  = &static_cast<FrontExchange*>(exchange)->ready;
    const FrontArgs args{.dispatch   = dispatch,
                         .source     = source,
                         .x          = static_cast<const bf16*>(input.data),
                         .router     = static_cast<const bf16*>(router.qdata),
                         .down       = down.qdata,
                         .scales     = static_cast<const std::uint16_t*>(down.scales),
                         .bias       = static_cast<const float*>(bias.data),
                         .exchange   = static_cast<FrontExchange*>(exchange),
                         .ids        = static_cast<std::int32_t*>(routing.ids.data),
                         .weights    = static_cast<float*>(routing.weights.data),
                         .gate       = static_cast<float*>(routing.shared_gate.data),
                         .latent     = static_cast<bf16*>(x.data),
                         .route_log  = route_log,
                         .cpu_flags  = layout.cpu_flags,
                         .call       = cpu ? static_cast<CpuCall*>(layout.cpu_call) : nullptr,
                         .job_counts = layout.job_ctas,
                         .job_lines  = reinterpret_cast<uint4*>(layout.job_lines),
                         .x_rows     = layout.x_limbs,
                         .x_emax     = layout.x_emax,
                         .scale      = scale,
                         .columns    = columns,
                         .max_jobs   = max_jobs};
    const std::size_t shared = std::max(static_cast<std::size_t>(columns) * kFrontInput * sizeof(bf16), sizeof(FrontShared));
    CUDA_CHECK(pdl::launch_consumer({dim3(kFrontRowCtas + 1 + columns), dim3(kThreads), shared, stream},
                                    down.qtype == QType::BF16 ? latent_front_kernel<false> : latent_front_kernel<true>, args));
}

void moe_experts_prepare(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs, void* workspace,
                         const Tensor& outputs, cudaStream_t stream) {
    require(contiguous(x, DType::BF16) && contiguous(outputs, DType::BF16) && max_jobs > 0,
            "experts prepare needs BF16 x and outputs and jobs");
    // The lossless route encodes inside its passes; the BF16 prompt route reads x as given.
    if (source.wide_a16 == moe::WideA16::kLossless || source.wide_a16 == moe::WideA16::kBf16) { return; }
    const auto layout = moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, outputs.ne[1], x.ne[1],
                                                           source.activation, source.wide_a16);
    prepare_x(x, source, max_jobs, layout, stream);
}

bool moe_route_dispatch_plan(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, MoeDispatch& dispatch,
                             std::int32_t* route_log, const Tensor& x, const MoeExpertSource& source,
                             std::int32_t max_jobs, void* workspace, const Tensor& outputs, cudaStream_t stream,
                             RouterLogits precision, bool shared_job) {
    const int experts = logits.ne[0] - 1, columns = logits.ne[1];
    if (!cpu_served(x, source) || columns > kRouteDispatchColumns ||
        static_cast<std::int64_t>(columns) * (top_k + (shared_job ? 1 : 0)) > kDispatchThreads) {
        moe_route_dispatch(logits, top_k, routing, dispatch, route_log, stream, precision, shared_job);
        return false;
    }
    require(dispatch.split_columns == 0, "a CPU-served call keeps one job an expert");
    require(experts + (shared_job ? 1 : 0) <= kDispatchThreads, "dispatch supports up to 1024 experts");
    dispatch.shared_first = shared_job ? columns * top_k : 0x7FFFFFFF;
    dispatch.job_lines    = nullptr;
    require(contiguous(logits, DType::FP32) && contiguous(routing.ids, DType::I32) &&
                contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32),
            "route requires contiguous FP32 logits and I32/FP32 outputs");
    require(experts > 0 && experts <= 512 && top_k > 0 && top_k <= 16 && top_k <= experts && columns > 0,
            "route supports up to 512 experts and top-16");
    require(routing.ids.ne[0] == top_k && routing.ids.ne[1] == columns && routing.weights.ne[0] == top_k &&
                routing.weights.ne[1] == columns && routing.shared_gate.numel() == columns,
            "route output shapes disagree");
    require(contiguous(x, DType::BF16) && x.ne[1] == columns && max_jobs > 0 && max_jobs <= 65535,
            "route plan needs the experts' BF16 x and a job capacity");
    require_cpu_channel(x, source);
    require_cpu_message(source, columns);
    const bool masked       = masked_call(routing.mask, columns, shared_job);
    std::int32_t* cpu_flags = nullptr;
    CpuCall* cpu_call       = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    FetchCall* fetch        = nullptr;
    if (fetch_served(source)) {
        require_fetch_channel(source, max_jobs);
        fetch = fetch_call_of(workspace, x, source, max_jobs, outputs.ne[1]);
    }
    const bool lined          = fp8_b16_lined(source, columns, max_jobs) && !shared_job && dispatch.route_offsets == nullptr;
    uint4* lines              = nullptr;
    std::uint32_t* job_counts = nullptr;
    if (lined) {
        const auto layout = moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, outputs.ne[1], columns, source.activation, source.wide_a16);
        static_assert(sizeof(uint4) * kScaledLineVectors * 16 <= moe::wide::A16Planes<moe::Qwen4_35BExperts>::kXRowBytes, "a column's x row holds its jobs' lines");
        lines      = reinterpret_cast<uint4*>(layout.x_limbs);
        job_counts = layout.job_ctas;
    }
    CUDA_CHECK(pdl::launch_consumer({dim3(1), dim3(kDispatchThreads), 0, stream},
                                    lined ? (masked ? route_dispatch_plan_kernel<true, true> : route_dispatch_plan_kernel<false, true>)
                                          : (masked ? route_dispatch_plan_kernel<true> : route_dispatch_plan_kernel<false>),
                                    static_cast<const float*>(logits.data), experts, columns, static_cast<int>(top_k),
                                    precision == RouterLogits::kBf16, shared_job,
                                    static_cast<std::int32_t*>(routing.ids.data),
                                    static_cast<float*>(routing.weights.data),
                                    static_cast<float*>(routing.shared_gate.data), dispatch, route_log,
                                    source, static_cast<const bf16*>(x.data),
                                    static_cast<int>(max_jobs), cpu_flags, cpu_call, fetch, routing.mask, lines, job_counts));
    if (lined) { dispatch.job_lines = reinterpret_cast<const std::uint32_t*>(lines); }
    return true;
}

namespace {

// The route's experts of a call with expert terms, and what follows their entries.
Tensor lora_ids(const MoeExpertSource& source, const Tensor& x) {
    const auto columns = static_cast<std::int32_t>(x.ne[1]);
    return Tensor(const_cast<std::int32_t*>(source.lora_call->ids), DType::I32, {source.lora.entries / columns - (source.lora_call->shared.present() ? 1 : 0), columns});
}
ExpertLoraForm lora_form(const MoeExpertSource& source) { return {.shared = source.lora_call->shared.present() ? &source.lora_call->shared : nullptr}; }

// Whether the call has low-rank expert terms; checks that what it names is complete.
bool expert_lora_call(const Tensor& x, const MoeExpertSource& source, std::int32_t top_k) {
    if (!source.lora.present()) { return false; }
    const auto* call = source.lora_call;
    require(call != nullptr && call->ids != nullptr && (source.lora.terms != nullptr) == call->gate_up() && (source.lora.h != nullptr) == (call->down() && !call->down_in_experts) &&
                source.lora.entries == call->entries(top_k, static_cast<std::int32_t>(x.ne[1])) && source.lora.experts == call->factors.present() &&
                (!call->shared.present() || source.shared_expert >= 0) && source.lora.inter == source.shape.intermediate,
            "experts: the low-rank terms' hook, factors and route disagree");
    require(source.cpu.request == nullptr || source.cpu.expert_lora || !source.lora.experts, "experts: the CPU service does not hold the layer's low-rank factors");
    return true;
}

// The down rows' terms, once every output and h is in place: the last launch of a call with expert terms.
void finish_expert_lora(const Tensor& x, const MoeExpertSource& source, Tensor& outputs, cudaStream_t stream) {
    if (source.lora.h == nullptr || source.lora_call->down_in_combine) { return; }
    const Tensor h(source.lora.h, DType::BF16, {source.lora.inter, source.lora.entries});
    // Chained as the combine is behind a call without terms: the kernel before it wrote the outputs, and each job's h was stored before the count its down blocks waited for.
    ExpertLoraForm form = lora_form(source);
    form.chained        = true;
    expert_lora_down(h, lora_ids(source, x), source.lora_call->factors, source.lora.lanes, outputs, stream, form);
}

void wait_for_experts(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                      std::int32_t max_jobs, void* workspace, Tensor& outputs, cudaStream_t stream);

} // namespace

bool moe_experts_take_down(const Tensor& x, const MoeExpertLora& call, const MoeExpertSource& source, std::int32_t max_jobs, void* workspace, const Tensor& outputs) {
    const auto columns = static_cast<int>(x.ne[1]);
    if (!call.factors.down() || call.shared.down() || call.factors.down_rank > kCombineLoraMaxRank || cpu_served(x, source) || fetch_served(source) || source.tail_skip_rank > 0 ||
        source.route_columns > moe::kMaxColumns || source.shared_record != nullptr) {
        return false;
    }
    // Every job narrow: at most eight columns, or the call split into jobs of so many.
    if (columns > moe::kMaxColumns && moe_split_columns(source, columns, static_cast<std::int32_t>(outputs.ne[1])) == 0) { return false; }
    return b16_narrow_call(source, moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, outputs.ne[1], columns, source.activation, source.wide_a16));
}

void moe_experts_cpu_wait(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                          std::int32_t max_jobs, void* workspace, Tensor& outputs, cudaStream_t stream) {
    wait_for_experts(x, dispatch, source, max_jobs, workspace, outputs, stream);
    finish_expert_lora(x, source, outputs, stream);
}

namespace {

void wait_for_experts(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                      std::int32_t max_jobs, void* workspace, Tensor& outputs, cudaStream_t stream) {
    if (forked(source, max_jobs, x.ne[1])) { CUDA_CHECK(cudaStreamWaitEvent(stream, source.fork_events[1], 0)); }
    if (!cpu_served(x, source)) { return; }
    std::int32_t* cpu_flags = nullptr;
    CpuCall* call    = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    if (source.tail_skip_rank > 0) {
        tail_zero_kernel<<<kWaitCtas, kThreads, 0, stream>>>(dispatch, static_cast<int>(max_jobs), cpu_flags,
                                                             source.shape.hidden, static_cast<bf16*>(outputs.data), source.lora);
        check_launch("tail zero");
    }
    bool warm        = false;
    for (int i = 0; i < MoeL2Warm::kSpans; ++i) {
        require(source.l2_warm.bytes[i] == 0 || reinterpret_cast<std::uintptr_t>(source.l2_warm.ptr[i]) % 16 == 0,
                "experts L2 warm spans must be 16-byte aligned");
        warm = warm || source.l2_warm.bytes[i] >= 16;
    }
    const int ctas = kWaitCtas + (warm ? kWarmCtas : 0);
    // Behind a call in place, whose down pass is the kernel before (a tail skip's kernel comes between).
    const bool chained = fp8_b16_in_place(source, static_cast<int>(x.ne[1])) && source.tail_skip_rank == 0;
    const auto wait    = [&](auto kernel) {
        CUDA_CHECK(pdl::launch_with(chained ? pdl::Dependency::Programmatic : pdl::Dependency::Serialized, {dim3(ctas), dim3(kThreads), 0, stream},
                                    kernel, dispatch, source, static_cast<const CpuCall*>(call), static_cast<int>(source.shape.hidden),
                                    static_cast<bf16*>(outputs.data)));
    };
    if (source.lora.h != nullptr) {
        chained ? wait(cpu_wait_kernel<true, true>) : wait(cpu_wait_kernel<true, false>);
    } else {
        chained ? wait(cpu_wait_kernel<false, true>) : wait(cpu_wait_kernel<false, false>);
    }
    check_launch("cpu wait");
}

} // namespace

std::int32_t moe_split_columns(const MoeExpertSource& source, std::int32_t columns, std::int32_t entries) {
    const bool resident = source.staging_slots == 0 && source.cpu.request == nullptr && !fetch_served(source) &&
                          source.host_table == nullptr && source.prefetched == nullptr && source.host_records != nullptr &&
                          source.shared_record == nullptr && source.route_columns == 0;
    const bool narrow = source.narrow_a16 == moe::NarrowA16::kExact ? moe::nmma_shape(source.shape)
                                                                    : source.narrow_a16 == moe::NarrowA16::kBf16 && source.shape == moe::kQwen4_35BShape;
    const bool exact  = source.activation == moe::ExpertActivation::kA16 && !ggml_bank(source) && source.wide_a16 == moe::WideA16::kExact;
    return resident && exact && narrow && columns > moe::kMaxColumns && columns <= kRouteDispatchColumns && entries <= kDispatchThreads
               ? moe::kMaxColumns
               : 0;
}

bool moe_routes_by_width(const MoeExpertSource& source, std::int32_t columns) {
    MoeExpertSource own = source;
    own.route_columns   = 0; // the predicates below read `columns` itself
    if (columns <= moe::kMaxColumns || own.wide_a16 == moe::WideA16::kLossless) { return false; } // no wide job
    if (own.wide_a16 == moe::WideA16::kBf16Wide) { return true; }
    if (own.wide_a16 == moe::WideA16::kBf16 || mxfp4_bank(own)) { return false; } // one arithmetic at every width
    if (own.narrow_a16 == moe::NarrowA16::kBf16) { return false; }                // likewise, at every width it takes
    const bool ggml = ggml_bank(own);
    // Every job of a call of at most 128 columns on the 8-bit kernels, a narrower call's too.
    if (nvfp4_a8_call(own, columns) || (ggml && a8_call(own, columns) && !a8_wide_call(own, columns))) { return false; }
    // A block-FP8 bank: exact limb tiles and narrow kernels, or under an MXFP8 wide route (--a8-activations,
    // expert-fp8-pair) MXFP8 tiles for its wide jobs beside the exact narrow ones.
    if (own.ggml.gate_up_format == QType::FP8_E4M3FN_B128) { return moe::wide::fp8_a8_route(own.wide_a16); }
    if (ggml) {
        return own.ggml.a8 || (own.wide_a16 == moe::WideA16::kGgmlBf16 && columns >= moe::wide::kGgmlStageDecodeMinColumns);
    }
    return own.activation == moe::ExpertActivation::kA4 || own.wide_a16 != moe::WideA16::kExact ||
           own.narrow_a16 != moe::NarrowA16::kExact;
}

namespace {

void compute_experts(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                     std::int32_t top_k, std::int32_t max_jobs, void* workspace, Tensor& outputs,
                     cudaStream_t stream, bool wait_for_cpu, bool cpu_planned, bool x_prepared) {
    require(contiguous(x, DType::BF16) && contiguous(outputs, DType::BF16), "experts need BF16 x and outputs");
    const bool ggml  = ggml_bank(source);
    const bool fp8   = source.ggml.gate_up_format == QType::FP8_E4M3FN_B128;
    const bool mxfp4 = mxfp4_bank(source);
    // Exact A16 and native MX routes share the activation table.
    require(!mxfp4 || (moe::wide::mxfp4_call_supported(source.shape, source.activation, source.wide_a16) &&
                       source.ggml.down_format == QType::MXFP4_E2M1_G32_E8M0 &&
                       source.ggml.record_bytes == moe::mxfp4_record_bytes(source.shape) &&
                       (source.wide_a16 == moe::WideA16::kLossless || source.ggml.relu2 != nullptr) &&
                       !source.ggml.a8),
            "experts: MXFP4 needs Nano ungated records and either lossless or a ReLU squared table");
    require(!mxfp4 || !source.cpu.request || mxfp4_cpu_route(source),
            "MXFP4 CPU misses take the exact A16 and MXFP8 routes");
    require(!source.ggml.tall_down ||
                (mxfp4 && source.activation == moe::ExpertActivation::kA16 &&
                 (source.wide_a16 == moe::WideA16::kExact || source.wide_a16 == moe::WideA16::kBf16 ||
                  source.wide_a16 == moe::WideA16::kBf16Wide)),
            "experts: down matrices in the tall form take an MXFP4 bank's exact and BF16 routes");
    require(!source.ggml.mxfp8_inputs ||
                (mxfp4 && source.activation == moe::ExpertActivation::kA16 && source.wide_a16 == moe::WideA16::kExact &&
                 !source.ggml.tall_down && x.ne[1] < 128),
            "experts: inputs rounded to MXFP8 take an MXFP4 bank's exact route as stored, in calls of fewer than 128 columns");
    require(mxfp4 || moe::wide::shape_supported(source.shape, source.activation, source.wide_a16, ggml && !fp8, fp8),
            "experts: this expert geometry is registered for NVFP4 W4A16 banks on the exact, A4 residual, 8-bit and "
            "reference routes (and Qwen4-35B-A3B's for NVFP4 W4A4 banks off the lossless route and block-FP8 banks on the "
            "exact, lossless and MXFP8 wide routes)");
    // A shared job (design §8.6) adds one entry per column after the k*T routed ones: the shared expert of an NVFP4
    // bank in the bank's record layout and arithmetic (W4A16, or W4A4 with its own input scales in scales[E]).
    const bool shared_job = source.shared_record != nullptr;
    require(shared_job == (source.shared_expert >= 0) &&
                (!shared_job || (dispatch.shared_first == x.ne[1] * top_k && !ggml &&
                                 source.ggml.gate_up_format == QType::NVFP4_MUL)) &&
                (shared_job || dispatch.shared_first == 0x7FFFFFFF),
            "experts: a shared job needs an NVFP4 bank, its record and a dispatch made with shared_job");
    require(x.ne[0] == source.shape.hidden && outputs.ne[0] == source.shape.hidden &&
                outputs.ne[1] == x.ne[1] * top_k + (shared_job ? x.ne[1] : 0),
            "experts geometry differs from the bank's record");
    const std::uint64_t record_bytes = ggml ? source.ggml.record_bytes : moe::wide::nvfp4_record_bytes(source.shape);
    require(max_jobs > 0 && max_jobs <= 65535 && (ggml || source.scales != nullptr) && source.frames != nullptr &&
                (source.host_records != nullptr || source.host_table != nullptr) &&
                source.record_stride >= record_bytes && frame_pitch(source) >= record_bytes &&
                source.record_stride % 16 == 0 && frame_pitch(source) % 16 == 0 && source.staging_slots >= 0 &&
                (source.staging_slots == 0 || source.staging_base != nullptr),
            "experts source is incomplete");
    require(source.narrow_a16 != moe::NarrowA16::kA4Residual ||
                (source.activation == moe::ExpertActivation::kA16 && !ggml && source.shape == moe::kFlashNextShape &&
                 source.wide_a16 != moe::WideA16::kLossless),
            "experts: the two-term A4 narrow route needs an NVFP4 W4A16 bank of Flash-Next's geometry");
    require(source.narrow_a16 != moe::NarrowA16::kA8 ||
                (source.activation == moe::ExpertActivation::kA16 && !ggml && source.wide_a16 != moe::WideA16::kLossless),
            "experts: the 8-bit activation route (--a8-activations) takes NVFP4 W4A16 banks off the lossless route");
    require(source.narrow_a16 != moe::NarrowA16::kBf16 ||
                (source.activation == moe::ExpertActivation::kA16 && !ggml && source.shape == moe::kQwen4_35BShape && !shared_job &&
                 source.wide_a16 == moe::WideA16::kExact && source.cpu.request == nullptr && source.fetch.request == nullptr &&
                 source.staging_slots == 0 && source.host_table == nullptr && source.prefetched == nullptr &&
                 (x.ne[1] <= moe::kMaxColumns || dispatch.split_columns != 0)) ||
                (fp8_b16_call(source, static_cast<int>(x.ne[1])) && dispatch.split_columns == 0),
            "experts: the BF16 narrow passes take jobs of at most eight columns of Qwen4-35B-A3B's NVFP4 W4A16 bank in VRAM, or calls of at "
            "most 16 columns of its block-FP8 bank");
    require(!ggml || ((mxfp4 || source.activation == moe::ExpertActivation::kA16) && source.ggml.record_bytes % 16 == 0 &&
                      (mxfp4 || (source.ggml.gate_row_bytes > 0 && source.ggml.down_row_bytes > 0))),
            "a ggml bank takes the A16 workspace");
    require(!source.ggml.a8 || (ggml && source.ggml.gate_up_format != QType::FP8_E4M3FN_B128 &&
                                source.wide_a16 != moe::WideA16::kLossless),
            "the 8-bit activation route (--a8-activations) takes GGUF banks off the lossless route");
    // The 8-bit wide route (WideA16::kA8) keeps a wide call on 8-bit activations: its narrow jobs take the bank's
    // 8-bit narrow kernels (and its CPU-served misses the CPU route's 8-bit functions), so it needs them. A block-FP8
    // bank has none: its narrow jobs and CPU-served misses stay exact (fp8_expert_a8.cuh).
    require(source.wide_a16 != moe::WideA16::kA8 ||
                (source.activation == moe::ExpertActivation::kA16 &&
                 (fp8 || mxfp4 || (ggml ? source.ggml.a8 : source.narrow_a16 == moe::NarrowA16::kA8))),
            "experts: the 8-bit wide route (WideA16::kA8) needs the bank's 8-bit narrow route (MoeGgmlBank::a8 or "
            "NarrowA16::kA8)");
    require(!moe::wide::fp8_pair_route(source.wide_a16) || (fp8 && source.activation == moe::ExpertActivation::kA16),
            "experts: the two-term MXFP8 wide routes (WideA16::kFp8Pair, kFp8Pair2H1) take block-FP8 banks");
    require(source.host_csf == nullptr ||
                (!ggml && source.host_table == nullptr && source.host_records != nullptr && source.staging_slots > 0 &&
                 source.fetch.request == nullptr && moe::registered_shape(source.shape)),
            "experts: CSF host records need an NVFP4 bank's pinned records, staging and no fetch channel");
    require(source.host_csf_pitch == 0 ||
                (!ggml && source.host_table != nullptr && source.host_csf == nullptr && source.staging_slots > 0 &&
                 moe::registered_shape(source.shape) && source.host_csf_pitch >= moe::wide::nvfp4_record_bytes(source.shape)),
            "experts: the SSD tier's CSF slots need an NVFP4 bank's host table and staging");
    const int pass_capacity = source.overlap_stream ? source.staging_slots / 2 : source.staging_slots;
    const bool sliced_landing = mxfp4 && !source.fork_stream && !source.one_pass &&
                                pass_capacity > 0;
    require(source.landing_slots >= 0 && (sliced_landing || source.landing_slots <= offloaded_moe::kMaxLandingSlots) &&
                (source.landing_slots == 0 || (source.landing != nullptr && source.landed != nullptr)),
            "experts landing is incomplete");
    require(source.prefetched == nullptr || source.prefetch_base != nullptr, "experts prefetch table without its base");
    auto layout        = moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, outputs.ne[1], x.ne[1],
                                                            source.activation, source.wide_a16);
    // A split dispatch: every job holds at most kMaxColumns entries and takes the narrow kernels.
    const bool split = dispatch.split_columns != 0;
    require(!split || (dispatch.split_columns == moe_split_columns(source, static_cast<std::int32_t>(x.ne[1]),
                                                                   static_cast<std::int32_t>(outputs.ne[1])) &&
                       dispatch.route_offsets == nullptr &&
                       (a16_nmma_call(source, static_cast<int>(x.ne[1]), layout) || b16_narrow_call(source, layout)) &&
                       max_jobs >= outputs.ne[1]),
            "experts: a split dispatch needs a call its source splits (moe_split_columns) and a job a part");
    auto** job_records = layout.job_records;
    std::int32_t* cpu_flags = nullptr;
    CpuCall* cpu_call       = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    const bool cpu          = cpu_served(x, source);
    // The fetch channel stages the bank's native records, including
    // MXFP4. Its CPU channel is checked separately by expert geometry.
    if (cpu) {
        require_cpu_channel(x, source);
        if (!cpu_planned) { // else moe_route_dispatch_plan planned the call
            CUDA_CHECK(pdl::launch_consumer({dim3(1), dim3(kThreads), 0, stream}, cpu_plan_kernel, dispatch,
                                            source, static_cast<const bf16*>(x.data),
                                            static_cast<int>(x.ne[1]), top_k, static_cast<int>(max_jobs), cpu_flags,
                                            cpu_call));
        }
    }
    FetchCall* fetch = nullptr;
    if (fetch_served(source)) {
        require_fetch_channel(source, max_jobs);
        fetch = fetch_call_of(workspace, x, source, max_jobs, outputs.ne[1]);
        if (!cpu_planned) { // else moe_route_dispatch_plan's kernel made the fetch plan after the CPU plan
            fetch_plan_kernel<<<1, kThreads, 0, stream>>>(dispatch, source, max_jobs, cpu ? cpu_flags : nullptr,
                                                          cpu ? cpu_call : nullptr, fetch);
            check_launch("fetch plan");
        }
    }
    const std::int32_t* flags = cpu ? cpu_flags : nullptr;
    if (expert_lora_call(x, source, top_k)) {
        require(source.wide_a16 != moe::WideA16::kLossless, "experts: the lossless route has its own low-rank expert terms");
        if (source.lora.terms != nullptr) { // after the plans, which the host waits for, and before every pass
            Tensor terms(const_cast<std::uint16_t*>(source.lora.terms), DType::BF16,
                         {(source.lora_call->factors.gate_rows ? 2 : 1) * source.lora.inter, source.lora.entries});
            expert_lora_gate_up(x, lora_ids(source, x), source.lora_call->factors, source.lora.lanes, terms, stream, lora_form(source));
        }
    }
    if (source.wide_a16 == moe::WideA16::kLossless) {
        require(!cpu && source.landing_slots == 0, "the lossless route computes every expert on the GPU, in serial passes");
        lossless_experts(x, dispatch, source, top_k, max_jobs, layout, fetch, outputs, stream);
        return;
    }
    if (source.wide_a16 == moe::WideA16::kBf16 && !mxfp4) {
        // The BF16 prompt route (wide_expert_b16.cu): every job on BF16 tensor cores, whatever its column count, in
        // serial passes over records read from frames or staged (no staging overlap, fork or landing: the same bits).
        // A CPU-served or fetched miss would take another arithmetic.
        require(!cpu && fetch == nullptr, "experts: the BF16 prompt route computes every expert on the GPU from frames "
                                          "or staging (no CPU or fetch channel)");
        const int b16_pass_jobs =
            source.staging_slots > 0
                ? std::min(source.one_pass ? static_cast<int>(max_jobs) : source.staging_slots, kMaxPassJobs)
                : static_cast<int>(max_jobs);
        const moe::wide::Call call =
            moe::wide::prepare(x, dispatch, source, top_k, max_jobs, b16_pass_jobs, layout, outputs, stream);
        MoeExpertSource unlanded = source;
        unlanded.landing         = nullptr;
        unlanded.landing_slots   = 0;
        for (int base = 0; base < max_jobs; base += b16_pass_jobs) {
            const int jobs = std::min(b16_pass_jobs, static_cast<int>(max_jobs) - base);
            CUDA_CHECK(pdl::launch_consumer({dim3(source.staging_slots > 0 ? kStageCtas : 1), dim3(kThreads), 0, stream},
                                            stage_kernel, dispatch, unlanded, base, jobs, flags, job_records, fetch,
                                            StageBytes{}));
            moe::wide::run_pass(call, base / b16_pass_jobs, stream);
        }
        return;
    }
    // An NVFP4 W4A16 bank's call on the 8-bit route (NarrowA16::kA8): every job on the 8-bit kernels, so neither
    // the narrow ring nor the wide route takes part. A wider call with WideA16::kA8 keeps the wide route (its
    // 8-bit grouped GEMM) for its wide jobs and the 8-bit kernels for the others.
    const bool nvfp4_a8 = nvfp4_a8_call(source, static_cast<int>(x.ne[1]));
    // Encoded here unless the caller ran moe_experts_prepare on a stream ordered before this one.
    const bool fp8_direct = fp8_b16_in_place(source, static_cast<int>(x.ne[1]));
    if (!x_prepared && !(fp8_direct && dispatch.job_lines != nullptr)) { prepare_x(x, source, max_jobs, layout, stream); }
    const int route_columns = moe::route_width(source, static_cast<int>(x.ne[1]));
    if (ggml && !mxfp4 && !a8_call(source, static_cast<int>(x.ne[1])) &&
        (fp8 ? fp8_wide_call(source, static_cast<int>(x.ne[1])) : route_columns > moe::kMaxColumns)) {
        launch_plan_ggml(dispatch, max_jobs, layout, stream);
    }
    // Passes of at most staging_slots jobs (one pass covering every job without staging, or with one_pass).
    const int pass_jobs = source.staging_slots > 0 && !fp8_direct
                              ? std::min(source.one_pass ? static_cast<int>(max_jobs) : source.staging_slots, kMaxPassJobs)
                              : max_jobs;
    // An overlapped pass stages into the kernel's per-pass shared lists too: at most kMaxPassJobs jobs.
    const int half      = std::min(source.staging_slots / 2, kMaxPassJobs);
    // In a call of more than eight columns, experts with more than eight take the wide route, pass
    // by pass once each pass's records are resolved; it is planned and x quantized before the passes.
    const bool use_wide = !ggml && !nvfp4_a8 && !split && route_columns > moe::kMaxColumns &&
                          !forked(source, max_jobs, x.ne[1]);
    // The staging overlap is not combined with the wide route: in the Program, overlapped calls with
    // wide experts gave run-to-run differences (prefix-cache exactness failures, varying greedy ids;
    // design §19.3.8, "F1 nondeterminism") that serial passes do not; the cause is not identified.
    const bool overlap  = source.overlap_stream != nullptr && half > 0 && max_jobs > half && !use_wide && !fp8_direct;
    // Staging storage wraps but reservations never do. Both passes
    // can be in flight, so offset the log by job, not miss count.
    const auto stage_slice = [&](int base, int jobs) {
        MoeExpertSource staging = source;
        if (mxfp4 && base < source.landing_slots) {
            staging.landing += base;
            staging.landed += base;
            staging.landing_slots = std::min(jobs, source.landing_slots - base);
        } else {
            staging.landing = nullptr;
            staging.landing_slots = 0;
        }
        return staging;
    };
    std::optional<moe::wide::Call> wide;
    if (overlap) {
        // Double-buffered passes: stage pass p+1 on the side stream while pass p computes.
        const auto* events = source.overlap_events;
        CUDA_CHECK(cudaEventRecord(events[0], stream));
        CUDA_CHECK(cudaStreamWaitEvent(source.overlap_stream, events[0], 0));
        // Planned after the fork, so the first pass's staging overlaps the plan and quantization.
        if (use_wide) {
            wide = moe::wide::prepare(x, dispatch, source, top_k, max_jobs, half, layout, outputs, stream,
                                      a16_nmma_call(source, static_cast<int>(x.ne[1]), layout));
        }
        int pass = 0;
        for (int base = 0; base < max_jobs; base += half, ++pass) {
            const int jobs = std::min(half, max_jobs - base);
            const int b    = pass % 2;
            auto buffer = stage_slice(base, jobs);
            buffer.staging_base    = source.staging_base + static_cast<std::uint64_t>(b) * half * frame_pitch(source);
            buffer.staging_slots   = half;
            if (pass >= 2) { CUDA_CHECK(cudaStreamWaitEvent(source.overlap_stream, events[3 + b], 0)); }
            stage_kernel<<<kStageCtas, kThreads, 0, source.overlap_stream>>>(dispatch, buffer, base, jobs, flags,
                                                                            job_records, fetch, StageBytes{});
            check_launch("stage");
            CUDA_CHECK(cudaEventRecord(events[1 + b], source.overlap_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, events[1 + b], 0));
            launch_pass(x.ne[1], static_cast<const bf16*>(x.data), dispatch, buffer, top_k, job_records, flags, base, jobs,
                        layout, outputs.ne[1], static_cast<bf16*>(outputs.data), stream);
            if (wide) { moe::wide::run_pass(*wide, pass, stream); }
            CUDA_CHECK(cudaEventRecord(events[3 + b], stream));
        }
        if (wait_for_cpu) { wait_for_experts(x, dispatch, source, max_jobs, workspace, outputs, stream); }
        return;
    }
    const bool fork = forked(source, max_jobs, x.ne[1]);
    if (source.fork_stream != nullptr && source.staging_slots > 0 && !fp8_direct && x.ne[1] <= kForkCountColumns &&
        moe::route_width(source, static_cast<int>(x.ne[1])) <= narrow_call_columns(source)) {
        (fork ? g_forked_calls : g_lost_forks)[x.ne[1]].fetch_add(1, std::memory_order_relaxed);
    }
    if (fork) {
        // One pass: the misses are staged and then computed on the fork stream while this stream
        // computes the resident experts; both write disjoint outputs and h blocks, and every
        // expert's arithmetic is the same as in a serial pass.
        CUDA_CHECK(cudaEventRecord(source.fork_events[0], stream));
        CUDA_CHECK(cudaStreamWaitEvent(source.fork_stream, source.fork_events[0], 0));
        const auto* xs = static_cast<const bf16*>(x.data);
        auto* out      = static_cast<bf16*>(outputs.data);
        const std::optional<DownBytes> down =
            source.split_stream != nullptr ? record_down_bytes(source) : std::nullopt;
        if (down.has_value()) {
            // Split: every miss's gate/up bytes (the rest of its record but the down rows), then its
            // down rows; the misses' gate/up pass computes on the split stream beside the second copy,
            // their down pass once it is done. The join follows the down pass. Fetched records are
            // reported consumed by the second copy, their last reader. (Until 2026-10-27 a fetch-served
            // call staged unsplit; the SSD tier always has a fetch channel, so its decode lost the split:
            // Dense8 with the tier holding every expert, gate/up and down kernels +113 ms over 98 rounds.)
            stage_kernel<<<kStageCtas, kThreads, 0, source.fork_stream>>>(
                dispatch, source, 0, max_jobs, flags, job_records, fetch,
                StageBytes{0, down->begin, down->end, down->record, true, false});
            check_launch("stage gate/up");
            CUDA_CHECK(cudaEventRecord(source.split_events[0], source.fork_stream));
            stage_kernel<<<kStageCtas, kThreads, 0, source.fork_stream>>>(
                dispatch, source, 0, max_jobs, flags, job_records, fetch,
                StageBytes{down->begin, down->end, 0, 0, false, true});
            check_launch("stage down");
            CUDA_CHECK(cudaEventRecord(source.split_events[1], source.fork_stream));
            CUDA_CHECK(cudaStreamWaitEvent(source.split_stream, source.split_events[0], 0));
            launch_pass(x.ne[1], xs, dispatch, source, top_k, job_records, flags, 0, max_jobs, layout, outputs.ne[1],
                        out, source.split_stream, PassPhase::Staged, PassPart::GateUp);
            CUDA_CHECK(cudaStreamWaitEvent(source.split_stream, source.split_events[1], 0));
            launch_pass(x.ne[1], xs, dispatch, source, top_k, job_records, flags, 0, max_jobs, layout, outputs.ne[1],
                        out, source.split_stream, PassPhase::Staged, PassPart::Down);
            launch_pass(x.ne[1], xs, dispatch, source, top_k, job_records, flags, 0, max_jobs, layout, outputs.ne[1],
                        out, stream, PassPhase::Resident);
            CUDA_CHECK(cudaEventRecord(source.fork_events[1], source.split_stream));
            if (wait_for_cpu) { wait_for_experts(x, dispatch, source, max_jobs, workspace, outputs, stream); }
            return;
        }
        stage_kernel<<<kStageCtas, kThreads, 0, source.fork_stream>>>(dispatch, source, 0, max_jobs, flags,
                                                                      job_records, fetch, StageBytes{});
        check_launch("stage");
        launch_pass(x.ne[1], xs, dispatch, source, top_k, job_records, flags, 0, max_jobs, layout, outputs.ne[1], out,
                    source.fork_stream, PassPhase::Staged);
        launch_pass(x.ne[1], xs, dispatch, source, top_k, job_records, flags, 0, max_jobs, layout, outputs.ne[1], out,
                    stream, PassPhase::Resident);
        CUDA_CHECK(cudaEventRecord(source.fork_events[1], source.fork_stream));
        // Joined here, or in moe_experts_cpu_wait so the caller's unrelated work (the shared
        // expert) also overlaps the staging.
        if (wait_for_cpu) { wait_for_experts(x, dispatch, source, max_jobs, workspace, outputs, stream); }
        return;
    }
    if (use_wide) {
        // The tensor-core narrow kernels' prepare (prepare_x) encoded every token's x limbs already.
        // Qwen4-35B-A3B's W4A4 call with one A4(x) a column, from kAllJobsMinColumns columns: its narrow jobs join the
        // wide tiles (the FP4 narrow kernels compute the wide route's bits, a4_nmma_call), so no narrow kernel runs.
        // Below that a call's experts are mostly narrow and the narrow kernels are the faster pass.
        const bool all_jobs = !cpu && fetch == nullptr && source.a4_layer_input &&
                              source.shape == moe::kQwen4_35BShape && dispatch.shared_first == 0x7FFFFFFF &&
                              route_columns >= moe::wide::kAllJobsMinColumns &&
                              a4_nmma_call(source, static_cast<int>(x.ne[1]), layout);
        wide = moe::wide::prepare(x, dispatch, source, top_k, max_jobs, pass_jobs, layout, outputs, stream,
                                  a16_nmma_call(source, static_cast<int>(x.ne[1]), layout), all_jobs);
        layout.x_entries_encoded = wide->x_all_entries; // the narrow passes then skip their x encode
    }
    // An NVFP4 bank's call whose every job is narrow and every record readable where it is (resident experts read in
    // place: no staging, CPU jobs, fetch channel, host table or prefetch): the passes resolve each record themselves
    // (PassPhase::InPlace, the pointer the stage kernel would have stored), so the stage kernel and its step in the
    // chain go. Only the NVFP4 narrow kernels resolve records through pass_record (the GGUF, block-FP8 and wide
    // kernels read job_records). Qwen4-35B-A3B plain decode spent 4.8-5.1 us a layer in it; without it one request's
    // plain decode took 15.33-15.36 s against 15.64 (16 x (512 + 256), Dense8, INT8 KV, RTX 5090, 2026-12-04).
    // A block-FP8 call on BF16 tensor cores resolves them likewise, its CPU jobs left out by their flags (fp8_b16_in_place).
    const bool in_place = fp8_direct || (!ggml && source.ggml.gate_up_format == QType::NVFP4_MUL &&
                          (route_columns <= moe::kMaxColumns || split) &&
                          !use_wide && !cpu && fetch == nullptr && source.staging_slots == 0 &&
                          source.host_table == nullptr && source.prefetched == nullptr && source.host_records != nullptr);
    const PassPhase in_place_phase = source.frame_base == nullptr ? PassPhase::InPlaceFrameless : PassPhase::InPlace;
    for (int base = 0; base < max_jobs; base += pass_jobs) {
        const int jobs = std::min(pass_jobs, max_jobs - base);
        if (!in_place) {
            const auto staging = stage_slice(base, jobs);
            CUDA_CHECK(pdl::launch_consumer({dim3(source.staging_slots > 0 ? kStageCtas : 1), dim3(kThreads), 0, stream},
                                            stage_kernel, dispatch, staging, base, jobs, flags, job_records, fetch,
                                            StageBytes{}));
        }
        if (!wide || !wide->all_jobs) {
            launch_pass(x.ne[1], static_cast<const bf16*>(x.data), dispatch, source, top_k, job_records, flags, base,
                        jobs, layout, outputs.ne[1], static_cast<bf16*>(outputs.data), stream,
                        in_place ? in_place_phase : PassPhase::All);
        }
        if (wide) { moe::wide::run_pass(*wide, base / pass_jobs, stream); }
    }
    if (wait_for_cpu) { wait_for_experts(x, dispatch, source, max_jobs, workspace, outputs, stream); }
}

} // namespace

void moe_experts(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                 std::int32_t top_k, std::int32_t max_jobs, void* workspace, Tensor& outputs,
                 cudaStream_t stream, bool wait_for_cpu, bool cpu_planned, bool x_prepared) {
    compute_experts(x, dispatch, source, top_k, max_jobs, workspace, outputs, stream, wait_for_cpu, cpu_planned, x_prepared);
    if (wait_for_cpu) { finish_expert_lora(x, source, outputs, stream); }
}

std::int32_t moe_narrow_call_columns(QType gate_up_format, offloaded_moe::WideA16 wide_a16) noexcept {
    // An MXFP4 bank's every job takes the narrow kernels at every width (narrow_mxfp4.cuh); its fork route covers the
    // decode and verification widths the block-FP8 rule does.
    return (gate_up_format == QType::FP8_E4M3FN_B128 && !offloaded_moe::wide::fp8_a8_route(wide_a16)) ||
                   gate_up_format == QType::MXFP4_E2M1_G32_E8M0
               ? kFp8NarrowCallColumns
               : offloaded_moe::kMaxColumns;
}

namespace testing {
std::uint64_t moe_forked_calls(std::int32_t columns) noexcept {
    return columns >= 1 && columns <= kForkCountColumns ? g_forked_calls[columns].load(std::memory_order_relaxed) : 0;
}
std::uint64_t moe_lost_forks(std::int32_t columns) noexcept {
    return columns >= 1 && columns <= kForkCountColumns ? g_lost_forks[columns].load(std::memory_order_relaxed) : 0;
}
} // namespace testing

namespace offloaded_moe::wide {

std::size_t lossless_experts_bytes(const ExpertShape& shape, std::int32_t max_jobs, std::int32_t entries,
                                   std::int32_t columns) {
    return carve_lossless(nullptr, shape, max_jobs, entries, columns).bytes;
}

} // namespace offloaded_moe::wide

void moe_combine(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared, Tensor& y,
                 cudaStream_t stream, const CombineLora* lora) {
    require(contiguous(outputs, DType::BF16) && contiguous(shared, DType::BF16) && contiguous(y, DType::BF16) &&
                contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32),
            "combine requires contiguous BF16 tensors and FP32 routing weights");
    const int hidden = y.ne[0], columns = y.ne[1], top_k = routing.weights.ne[0];
    require(outputs.ne[0] == hidden && outputs.ne[1] == columns * top_k && shared.ne[0] == hidden &&
                shared.ne[1] == columns && routing.weights.ne[1] == columns &&
                routing.weights.numel() == static_cast<std::int64_t>(top_k) * columns &&
                routing.shared_gate.numel() == columns,
            "combine shapes disagree");
    // The dispatch checked the mask's rows and shared job; the combine needs only its rows.
    const bool masked = routing.mask.valid != nullptr;
    require(!masked || (routing.mask.width > 0 && columns % routing.mask.width == 0),
            "a column mask needs whole rows of the call's columns");
    const dim3 grid((hidden + kThreads - 1) / kThreads, grid_rows(columns));
    const auto* routed_out = static_cast<const bf16*>(outputs.data);
    const auto* weights    = static_cast<const float*>(routing.weights.data);
    const auto* gate       = static_cast<const float*>(routing.shared_gate.data);
    const auto* shared_out = static_cast<const bf16*>(shared.data);
    const auto launch = [&](auto adapter) {
        using Lora = decltype(adapter);
        if (masked) {
            combine_kernel<true, Lora><<<grid, kThreads, 0, stream>>>(routed_out, weights, gate, shared_out, hidden, top_k, columns,
                                                                      static_cast<bf16*>(y.data), routing.mask, adapter);
        } else {
            combine_kernel<false, Lora><<<grid, kThreads, 0, stream>>>(routed_out, weights, gate, shared_out, hidden, top_k,
                                                                       columns, static_cast<bf16*>(y.data), routing.mask, adapter);
        }
    };
    if (lora != nullptr) {
        require_combine_lora(*lora, top_k, columns);
        launch(*lora);
    } else {
        launch(NoLora{});
    }
    check_launch("combine");
}

void moe_combine_inject(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared,
                        const Tensor& inject, Tensor& residual, cudaStream_t stream, const CombineLora* lora) {
    require(contiguous(outputs, DType::BF16) && contiguous(shared, DType::BF16) &&
                contiguous(residual, DType::BF16) && contiguous(inject, DType::FP32) &&
                contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32),
            "combine inject requires contiguous BF16 tensors and FP32 inject and routing weights");
    require(routing.mask.valid == nullptr, "combine inject takes no column mask");
    const int hidden = shared.ne[0], columns = shared.ne[1], top_k = routing.weights.ne[0];
    const int streams = inject.ne[0];
    require(outputs.ne[0] == hidden && outputs.ne[1] == columns * top_k && routing.weights.ne[1] == columns &&
                routing.weights.numel() == static_cast<std::int64_t>(top_k) * columns &&
                routing.shared_gate.numel() == columns && inject.ne[1] == columns && streams > 0 &&
                streams <= kCombineInjectMaxStreams && top_k > 0 && top_k <= kCombineInjectMaxTopK &&
                residual.ne[0] == streams * hidden && residual.ne[1] == columns,
            "combine inject shapes disagree (at most 4 streams and top-16)");
    const auto launch = [&](auto adapter) {
        CUDA_CHECK(pdl::launch_consumer({dim3((hidden + kThreads - 1) / kThreads, grid_rows(columns)),
                                         dim3(kThreads), 0, stream},
                                        combine_inject_kernel<decltype(adapter)>, static_cast<const bf16*>(outputs.data),
                                        static_cast<const float*>(routing.weights.data),
                                        static_cast<const float*>(routing.shared_gate.data),
                                        static_cast<const bf16*>(shared.data), static_cast<const float*>(inject.data),
                                        hidden, top_k, streams, columns, static_cast<bf16*>(residual.data), adapter));
    };
    if (lora != nullptr) {
        require_combine_lora(*lora, top_k, columns);
        launch(*lora);
    } else {
        launch(NoLora{});
    }
}

} // namespace infernix::ops
