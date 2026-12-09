// offloaded_sparse_moe on the GPU: routing, device-side dispatch, the exact W4A4 expert kernels
// and the combine (docs/maintainer/qwen3_8-flash-next-design.md §8.4-8.5, §16.2).
//
// Expert kernels read each `nvfp4_expert_rg16_v1` record straight from wherever it lives: a device
// frame, or the pinned host bank over PCIe (zero-copy). A gate/up CTA owns two row groups of one
// expert (16 intermediates: exactly one A4 block of h) and a down CTA owns four output row groups,
// so every weight unit is read once per pass of eight columns. Products are dp4a over doubled
// E2M1 codes and the block sums are exact int64, so the outputs equal the CPU engine's bits.
// Experts with more than eight columns in a call take the tensor-core wide route instead
// (wide_expert.h); these kernels skip them.

#include "infernix/ops/offloaded_sparse_moe.h"

#include "core/device.h"
#include "core/grid_rows.h"
#include "core/pdl.cuh"
#include "core/temporary_switches.h"

#include "ops/common/a4_mma.cuh"
#include "ops/common/canonical_math.h"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/ggml/ggml_a8.h"
#include "ops/ggml/ggml_a8_tile.cuh"
#include "ops/ggml/ggml_dp4a.cuh"
#include "ops/ggml/ggml_exact.h"
#include "ops/ggml/ggml_bf16_tile.cuh"
#include "ops/ggml/ggml_narrow_mma.cuh"
#include "ops/ggml/ggml_tile.cuh"
#include "ops/fp8_block/fp8_exact.h"
#include "ops/offloaded_sparse_moe/cuda/a16_limbs.cuh"
#include "ops/offloaded_sparse_moe/cuda/csf_expand.cuh"
#include "ops/offloaded_sparse_moe/cuda/rg16_fragments.cuh"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/offloaded_sparse_moe/nvfp4_a8.h"
#include "infernix/ops/lossless_linear.h"
#include "infernix/ops/lossless_quantize.h"
#include "ops/lossless/cr_math.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::ops {
namespace {

namespace moe = offloaded_moe;
namespace csf = offloaded_moe::csf;
using bf16    = __nv_bfloat16;

constexpr int kThreads      = 256;
constexpr int kWarps        = kThreads / 32;
constexpr int kGateUpGroups = 2; // row groups per gate/up CTA: one 16-wide block of h
constexpr int kDownGroups   = 4; // row groups per down CTA: 64 output rows
constexpr int kGateUpCtas   = moe::kGateUpRowGroups / kGateUpGroups; // 40
constexpr int kDownCtas     = moe::kDownRowGroups / kDownGroups;     // 40
constexpr int kHBlocks      = moe::kHBlocks;                         // 40

static_assert(kGateUpCtas == kHBlocks, "a gate/up CTA produces one A4 block of h");

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("offloaded_sparse_moe: ") + message); }
}

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("offloaded_sparse_moe ") + what + ": " +
                                 cudaGetErrorString(error));
    }
}

bool contiguous(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous();
}

// Doubled E2M1 codes of row r (0..15) at k = 4q..4q+3 of a unit, as four signed bytes.
__device__ __forceinline__ int row_quad(const std::uint8_t* unit, int r, int q) {
    const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(unit + 32 * q + 4 * (r & 7));
    const int shift          = r < 8 ? 0 : 4;
    return static_cast<int>(canon::e2m1_x2_quad((word >> shift) & 0x0F0F0F0FU));
}

// A CTA's weight slice is contiguous in the record. Every thread issues 16-byte asynchronous copies
// of it into shared memory, so the whole slice is in flight at once instead of one 144-byte unit
// per warp iteration; this matters most for records read zero-copy over PCIe.
__device__ __forceinline__ void stage_async(const std::uint8_t* src, std::uint8_t* dst, int bytes) {
    for (int i = static_cast<int>(threadIdx.x) * 16; i < bytes; i += static_cast<int>(blockDim.x) * 16) {
        const auto s = static_cast<unsigned>(__cvta_generic_to_shared(dst + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src + i) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void stage_wait() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// The pitch of frames, staging slots and landings (MoeExpertSource::frame_stride; prefetch slots
// take prefetch_stride when it is set).
__host__ __device__ __forceinline__ std::uint64_t frame_pitch(const MoeExpertSource& source) {
    return source.frame_stride != 0 ? source.frame_stride : source.record_stride;
}

// Bytes a stage copies: a ggml bank's record, else the NVFP4 record of the bank's geometry.
__device__ __forceinline__ int record_copy_bytes(const MoeExpertSource& source) {
    return source.ggml.record_bytes != 0 ? static_cast<int>(source.ggml.record_bytes)
                                         : static_cast<int>(moe::wide::nvfp4_record_bytes(source.shape));
}

__host__ __device__ __forceinline__ bool ggml_bank(const MoeExpertSource& source) {
    return source.ggml.gate_up_format != QType::NVFP4_MUL;
}

// The record bytes one stage launch copies of every miss: [begin, end), then [begin2, end2) (end < 0:
// the record's end). A split forked call (MoeExpertSource::split_stream) stages every miss's down rows
// in a second launch and the rest of its record in the first; only the first writes the call's job
// records and landing log, and only the second reports the call's fetched records consumed (the host
// may rewrite a consumed record's slot, and the second launch still reads it).
struct StageBytes {
    int begin = 0, end = -1, begin2 = 0, end2 = 0;
    bool log = true, consume = true;
};

// A record's down rows, the bytes a split call stages second: an NVFP4 record's down matrix (after its
// gate/up units), a GGUF record's down rows (after its gate and up rows, to the record's end) and a
// block-FP8 record's down rows (before the tile scales, which its gate/up pass reads too), and the bytes a
// stage copies of the whole record (record_copy_bytes). Nullopt when they are not on 16-byte boundaries
// (no split).
struct DownBytes {
    int begin, end, record;
};

std::optional<DownBytes> record_down_bytes(const MoeExpertSource& source) {
    const auto hidden = static_cast<std::int64_t>(source.shape.hidden);
    const auto inter  = static_cast<std::int64_t>(source.shape.intermediate);
    std::int64_t begin = 0, end = 0, record = 0;
    if (source.ggml.gate_up_format == QType::FP8_E4M3FN_B128) {
        begin  = 2 * inter * hidden;
        end    = 3 * inter * hidden;
        record = static_cast<std::int64_t>(source.ggml.record_bytes);
    } else if (ggml_bank(source)) {
        begin  = 2 * inter * source.ggml.gate_row_bytes;
        record = static_cast<std::int64_t>(source.ggml.record_bytes);
        end    = record;
    } else {
        begin  = static_cast<std::int64_t>(source.shape.gate_up_row_groups()) * (hidden / 16) *
                static_cast<std::int64_t>(moe::kUnitBytes);
        record = static_cast<std::int64_t>(moe::wide::nvfp4_record_bytes(source.shape));
        end    = record;
    }
    if (begin <= 0 || begin >= end || end > record || begin % 16 != 0 || end % 16 != 0 || record % 16 != 0 ||
        record > std::numeric_limits<int>::max()) {
        return std::nullopt;
    }
    return DownBytes{static_cast<int>(begin), static_cast<int>(end), static_cast<int>(record)};
}

// Which matrices a pass launch computes: both, or (a split forked call's two launches) the gate/up
// matrix or the down matrix. A Down launch is an ordinary launch: an event wait precedes it.
enum class PassPart : int { Both = 0, GateUp = 1, Down = 2 };

// A non-resident expert's host record (MoeExpertSource::host_table, else the pinned bank).
__device__ __forceinline__ const std::uint8_t* host_record(const MoeExpertSource& source, int expert) {
    return source.host_table != nullptr ? source.host_table[expert]
                                        : source.host_records + static_cast<std::uint64_t>(expert) * source.record_stride;
}

// The widest call whose every job takes the narrow kernels (moe_narrow_call_columns).
[[nodiscard]] int narrow_call_columns(const MoeExpertSource& source) {
    return moe_narrow_call_columns(source.ggml.gate_up_format, source.wide_a16);
}

// A call takes the fork route when it has a fork stream, fits one staging pass and is narrow (every job on the
// narrow kernels, narrow_call_columns); moe_experts and moe_experts_cpu_wait decide it identically.
bool forked(const MoeExpertSource& source, std::int32_t max_jobs, std::int32_t columns) {
    // The BF16 prompt route runs its own serial passes (moe_experts).
    return source.fork_stream != nullptr && source.staging_slots > 0 && source.wide_a16 != moe::WideA16::kBf16 &&
           max_jobs <= std::min(source.staging_slots, 512) && moe::route_width(source, columns) <= narrow_call_columns(source);
}

// testing::moe_forked_calls and moe_lost_forks, by column count (narrow calls: at most 16 columns,
// moe_narrow_call_columns).
constexpr int kForkCountColumns = 16;
std::atomic<std::uint64_t> g_forked_calls[kForkCountColumns + 1] = {}, g_lost_forks[kForkCountColumns + 1] = {};

// Which jobs a pass launch computes: all of them, only those resident in frames (their record is
// resolved directly, so they need not wait for the stage kernel), or only the others. InPlace: all of
// them, each record resolved directly (a frame-resident expert's, else the bank's own record, read in
// place): a call whose every record is already readable on the device (resident experts: the bank in
// device memory, no staging, CPU, fetch or prefetch) needs no stage kernel at all.
// InPlaceFrameless is InPlace for a source without a frame pool (frame_base null: Qwen4's resident experts), whose
// routed records are all the bank's, so a record's address needs no load of the frame table first: one dependent L2
// read off the start of a one-column call's chain. Same bits. Qwen4-35B-A3B Dense8, INT8 KV, RTX 5090, 16 x (512 +
// 256), two runs each (2026-12-04): plain decode 15.30-15.31 -> 15.20-15.24 s, DFlash2 one request 9.44-9.45 ->
// 9.39-9.40, four requests 4.971 -> 4.979-4.992 (that width's run-to-run round counts move it by as much).
enum class PassPhase : int { All = 0, Resident = 1, Staged = 2, InPlace = 3, InPlaceFrameless = 4 };

// A job's record when no copy serves it: the layer's shared expert (MoeExpertSource::shared_record) or
// a frame-resident expert; null otherwise.
__device__ __forceinline__ const std::uint8_t* resident_record(const MoeExpertSource& source, int expert) {
    if (expert == source.shared_expert) { return source.shared_record; }
    const int frame = source.frames[expert];
    return frame >= 0 ? source.frame_base + static_cast<std::uint64_t>(frame) * frame_pitch(source) : nullptr;
}

__device__ __forceinline__ const std::uint8_t* pass_record(PassPhase phase, const MoeExpertSource& source,
                                                           int expert, const std::uint8_t* const* job_records,
                                                           int job) {
    if (phase == PassPhase::All) { return job_records[job]; }
    if (phase == PassPhase::InPlaceFrameless) {
        return expert == source.shared_expert ? source.shared_record : host_record(source, expert);
    }
    const std::uint8_t* resident = resident_record(source, expert);
    if (phase == PassPhase::InPlace) { return resident != nullptr ? resident : host_record(source, expert); }
    if ((resident != nullptr) != (phase == PassPhase::Resident)) { return nullptr; }
    return resident != nullptr ? resident : job_records[job];
}

// ------------------------------------------------------------ call bookkeeping, fetch channel

// Device bookkeeping of a call's CPU jobs, in the caller's workspace.
struct CpuCall {
    std::int32_t pending; // the published sequence, 0 when nothing was published
    std::int32_t jobs;
    std::int32_t job[offloaded_moe::kMaxCpuJobs];
};

// Device bookkeeping of a call's fetch request (MoeFetchChannel), in the caller's workspace after
// its CpuCall. Written by fetch_plan_kernel; the stage kernels of the call's passes share it.
struct FetchCall {
    std::uint32_t pending; // the published sequence, 0 when nothing was published
    std::int32_t first;    // job index of the first fetch-served job (they are the call's last jobs)
    std::int32_t count;
    std::uint32_t landed;  // device mirror of the host's landed count for `pending`
    std::uint32_t failed;  // nonzero once the request failed (host status or silent host)
    std::uint32_t poller;  // 1 while a CTA polls the mapped response
    std::uint32_t ctas;    // stage CTAs of the current pass that finished (wraps per pass)
    std::uint32_t beat;    // the host heartbeat last seen, and when (%globaltimer)
    std::uint64_t beat_ns;
};

__device__ __forceinline__ std::uint64_t global_ns() {
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

// A word another CTA publishes with a release (a narrow down pass's per-job count), read with acquire.
__device__ __forceinline__ std::uint32_t load_acquire_gpu(const std::uint32_t* p) {
    std::uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// The call's error word: layer << 16 | code (MoeExpertSource::error).
__device__ __forceinline__ void report_error(const MoeExpertSource& source, std::uint32_t code) {
    if (source.error == nullptr) { return; }
    const int layer = source.fetch.request != nullptr ? source.fetch.layer : source.cpu.layer;
    *reinterpret_cast<volatile std::uint32_t*>(source.error) = (static_cast<std::uint32_t>(layer) << 16U) | (code & 0xFFFFU);
}

// A bounded wait that has lasted kErrorPollNs reads the call's error word once every kErrorPollNs (mapped host memory:
// one PCIe read a millisecond a waiting CTA, never on a wait that ends sooner) and gives up at once when it is set: the
// call has already failed, so its later waits (other CTAs, later layers of the same graph) each cost a millisecond, not
// their own bound (candidates JM-02).
constexpr std::uint64_t kErrorPollNs = 1'000'000ULL;

__device__ __forceinline__ bool error_set(const MoeExpertSource& source) {
    return source.error != nullptr && *reinterpret_cast<const volatile std::uint32_t*>(source.error) != 0U;
}

// A narrow down CTA's thread 0: waits until its job's count at `count` equals `ready` (reaches it with `at_least`),
// acquiring every store the count's releases cover. The bound (MoeExpertSource::down_ready_timeout_ns) is GPU time
// without progress: each change of the count restarts it, so a job whose gate/up CTAs are descheduled for a while (a
// GPU shared with another process) is not failed for being slow (the fix sweep's FS-02: the former 2 s bound on
// elapsed time fired on 11-08 under contention, and kErrorDownStalled fails every running and paused request).
// Returns false, with kErrorDownStalled in the call's error word, once the bound passes without progress, and at once
// when a wait that has lasted kErrorPollNs finds the word already set (error_set).
__device__ inline bool wait_job_count(const MoeExpertSource& source, const std::uint32_t* count, std::uint32_t ready,
                                      bool at_least = false) {
    const auto done = [&](std::uint32_t v) { return at_least ? v >= ready : v == ready; };
    std::uint32_t seen = load_acquire_gpu(count);
    if (done(seen)) { return true; }
    std::uint64_t entered = global_ns();
    std::uint64_t poll    = entered + kErrorPollNs;
    for (;;) {
        __nanosleep(64);
        const std::uint32_t now = load_acquire_gpu(count);
        if (done(now)) { return true; }
        const std::uint64_t at = global_ns();
        if (now != seen) {
            seen    = now;
            entered = at;
        } else if (at - entered > source.down_ready_timeout_ns) {
            report_error(source, offloaded_moe::kErrorDownStalled);
            return false;
        }
        if (at >= poll) {
            poll = at + kErrorPollNs;
            if (error_set(source)) { return false; }
        }
    }
}

// The fetch index of `job` in the call's request, or -1 when the job is not fetch-served.
__device__ __forceinline__ int fetch_index(const FetchCall* call, int job) {
    if (call == nullptr || call->pending == 0 || job < call->first || job >= call->first + call->count) { return -1; }
    return job - call->first;
}

// One poll of the host's answer by the CTA holding the poller token: mirrors `landed` into the
// device word the other CTAs read in L2 (keeping PCIe reads to one poller), and fails the request
// on a host status or when the heartbeat has not changed for source.heartbeat_timeout_ns.
__device__ void poll_fetch(const MoeExpertSource& source, FetchCall* call) {
    volatile FetchCall* v = call;
    const auto* response  = reinterpret_cast<const volatile offloaded_moe::FetchResponse*>(source.fetch.response);
    if (response->sequence == v->pending) {
        __threadfence_system();
        const std::uint32_t status = response->status;
        const std::uint32_t landed = response->landed;
        if (status != 0) {
            report_error(source, status);
            v->failed = 1;
            return;
        }
        if (landed > v->landed) {
            __threadfence_system();
            v->landed = landed;
        }
    }
    const std::uint32_t beat = *reinterpret_cast<const volatile std::uint32_t*>(source.fetch.heartbeat);
    const std::uint64_t now  = global_ns();
    if (beat != v->beat) {
        v->beat    = beat;
        v->beat_ns = now;
    } else if (now - v->beat_ns > source.heartbeat_timeout_ns) {
        report_error(source, offloaded_moe::kErrorFetchSilent);
        v->failed = 1;
    }
}

// Thread 0 of a stage CTA: waits until record f of the call's request has landed and returns its
// host address, or null once the request has failed. A host that keeps beating without landing the
// record fails the request after kHostAnswerBoundFactor heartbeat bounds (kErrorFetchStalled) instead
// of holding the GPU forever. That bound is judged by the CTA holding the poller token, after its poll:
// a host whose heartbeat stood still is reported silent even when both bounds passed at once (a GPU that
// did not run for seconds, shared with other processes), and only one CTA reports. (Judged by every CTA
// without the token, one wrote kErrorFetchStalled over the poller's kErrorFetchSilent.)
__device__ const std::uint8_t* fetch_wait(const MoeExpertSource& source, FetchCall* call, int f) {
    volatile FetchCall* v = call;
    const std::uint64_t entered = global_ns();
    for (;;) {
        if (v->failed != 0) { return nullptr; }
        if (static_cast<int>(v->landed) > f) { break; }
        if (atomicCAS(&call->poller, 0U, 1U) == 0U) {
            poll_fetch(source, call);
            if (v->failed == 0 && static_cast<int>(v->landed) <= f &&
                global_ns() - entered > offloaded_moe::kHostAnswerBoundFactor * source.heartbeat_timeout_ns) {
                report_error(source, offloaded_moe::kErrorFetchStalled);
                v->failed = 1;
            }
            __threadfence();
            atomicExch(&call->poller, 0U);
        }
        __nanosleep(256);
    }
    __threadfence_system();
    const auto* record = reinterpret_cast<const volatile std::uint64_t*>(&source.fetch.response->record[f]);
    return reinterpret_cast<const std::uint8_t*>(*record);
}

// ------------------------------------------------------------------------------------- staging

constexpr int kStageCtas  = 16;    // with 16 KiB chunks, a 256 KiB window of host reads in flight
constexpr int kStageChunk = 16384;
constexpr int kMaxPassJobs = 512;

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
    if (threadIdx.x == 0) {
        misses           = 0;
        landed_before[0] = 0;
        for (int n = 0; n < landing_slots; ++n) { landed_before[n + 1] = landed_before[n] + (source.landing[n] >= 0 ? 1 : 0); }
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
                const int slot = n - landed_before[min(n, landing_slots)];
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
__device__ __forceinline__ int route_column(const float* __restrict__ logits, int experts, int top_k, int t,
                                            bool bf16_logits, std::int32_t* __restrict__ ids,
                                            float* __restrict__ weights, float* __restrict__ shared_gate) {
    const int lane      = threadIdx.x % 32;
    const float* column = logits + static_cast<std::size_t>(t) * (experts + 1);
    // 512 experts: 16 per lane.
    constexpr int kPerLane = 16;
    float values[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        values[i]   = e < experts ? router_logit(column[e], bf16_logits) : -INFINITY;
    }
    const float score = lane == 0 ? router_logit(column[experts], bf16_logits) : 0.0F;
    constexpr unsigned kNegInfKey = 0x007FFFFFU; // route_key(-INFINITY)
    unsigned key[kPerLane];
    // The keys once every logit is loaded, one select each: a NaN logit (and e >= experts, loaded as -inf) ranks as
    // -inf. Mapping NaN on the loaded values (fmaxf beside each load) had the compiler reuse each load's register
    // at once, so the 16 loads waited for one another, and keeping the experts bound in this select spilled its 16
    // predicates (P2R): the decode route kernel took 7.8 % longer (10.7 against 9.9 us under ncu).
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { key[i] = isnan(values[i]) ? kNegInfKey : route_key(values[i]); }
    // Lane k keeps the k-th selection.
    float selected = -INFINITY;
    int chosen     = 0;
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

// The dispatch scan, shared by both routes. Thread e of a 1024-thread CTA holds count c of expert e
// (0 for e >= experts). It writes offsets (exclusive scan, offsets[experts] = total), the scatter
// cursors (in global or shared memory), the job list in ascending expert id and the job count.
// Inclusive scans of the counts and of the used flags run within each warp by shuffles, then
// across the warp totals (in the caller's shared `warp_totals`); the results are integers, so any
// scan order gives the same values.
__device__ __forceinline__ void dispatch_scan(int c, int experts, std::int32_t* __restrict__ offsets,
                                              std::int32_t* cursor, std::int32_t* __restrict__ jobs,
                                              std::int32_t* __restrict__ job_count,
                                              std::int32_t (&warp_totals)[2][kDispatchThreads / 32]) {
    const int e = threadIdx.x, lane = e % 32, warp = e / 32;
    int sum = c, used = c > 0 ? 1 : 0;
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
        if (c > 0) { jobs[used - 1] = e; }
    }
    if (e == experts - 1) {
        offsets[experts] = sum;
        *job_count       = used;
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
                                               std::int32_t (&warp_totals)[2][kDispatchThreads / 32]) {
    const int i = threadIdx.x;
    if (i < entries) {
        if (live) { atomicAdd(&count[id], 1); }
        if (route_log != nullptr && i < routed) { route_log[i] = id; }
    }
    __syncthreads();
    const int c = count[i];
    if (i < experts) { dispatch.counts[i] = c; }
    dispatch_scan(c, experts, dispatch.offsets, cursor, dispatch.jobs, dispatch.job_count, warp_totals);
    __syncthreads();
    if (i < entries && live) { dispatch.entries[atomicAdd(&cursor[id], 1)] = i; }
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
    dispatch_scan(e < experts ? counts[e] : 0, experts, offsets, cursor, jobs, job_count, warp_totals);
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

// --------------------------------------------------------------------------------------- experts
//
// The W4A4 narrow kernels compute one column of a job at a time (a job of n columns makes n passes
// over its staged weights): at op level (frames, cold L2, uniform routing) they beat an eight-column
// form 1.26-2.3x at every width from one to 64 columns per expert, which was removed 2026-10-11.
// Taking a job's columns two at a time ("column pairs": each weight unit converted once per pair) measured
// flat (recipe C two-term MTP-3 0.9995x, Dense8 W4A4 1.000x; removed 2026-10-28): decode is bound by staging
// and the link, not this arithmetic.
//
// Half2 unit products. A unit's code byte 32q + 4i + j holds rows i (low nibble) and i + 8 (high nibble) at k = 4q + j.
// cvt.rn.f16x2.e2m1x2 turns it into the two E2M1 values as a half2 (low nibble in .x), so lane
// l = 8q + i of a warp takes code word q, i of a unit and accumulates rows i and i + 8 over its four
// k with three HFMA2 against the activation codes, stored with each code in both nibbles so the
// same conversion broadcasts them. Every value is a multiple of 1/2 at most 6 in magnitude, so the
// products are multiples of 1/4 at most 36 and a lane's four-term sum, at most 144, is exact in
// FP16 (ulp 1/8 below 256). Four times it is the lane's share of the doubled-code product sum
// P_b of design §16.2, an integer of at most 576: (P_q * Sw) * Sa summed over the four lanes of a
// row equals (P_b * Sw) * Sa, so the int64 row sums are exactly the CPU engine's.

// One column's A4 block: in byte j of dup[q] the E2M1 code of element
// 4q + j in both nibbles, and the block's e4m3_scaled scale.
struct ActCodes {
    std::uint32_t dup[4];
    std::int32_t scale;
};

__device__ __forceinline__ std::uint32_t dup_nibbles(std::uint32_t codes) { return codes | (codes << 4); }

// The E2M1 code of a doubled value c2 (e2m1_x2's inverse; zero maps to code 0).
__device__ __forceinline__ std::uint32_t e2m1_code_of_x2(int c2) {
    const int m = c2 < 0 ? -c2 : c2; // 0, 1, 2, 3, 4, 6, 8, 12
    const std::uint32_t idx = m <= 4 ? static_cast<std::uint32_t>(m) : m == 6 ? 5U : m == 8 ? 6U : 7U;
    return idx | (c2 < 0 ? 8U : 0U);
}

__device__ __forceinline__ ActCodes act_codes_of(const canon::A4Block& a) {
    ActCodes out;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        std::uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) { w |= e2m1_code_of_x2(a.c2[4 * q + j]) << (8 * j); }
        out.dup[q] = dup_nibbles(w);
    }
    out.scale = a.scale_scaled;
    return out;
}

// The four bytes of a word converted from E2M1 pairs to half2 (low nibble in .x).
__device__ __forceinline__ void e2m1x2_word_to_half2(std::uint32_t word, std::uint32_t (&h)[4]) {
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(word));
}

// Lane l = 8q + i's integer shares (P_q of rows i and i + 8) of one unit against one activation word.
__device__ __forceinline__ void unit_shares(std::uint32_t code_word, std::uint32_t act_word, int& lo, int& hi) {
    std::uint32_t w[4], a[4];
    e2m1x2_word_to_half2(code_word, w);
    e2m1x2_word_to_half2(act_word, a);
    __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&w[0]), *reinterpret_cast<const __half2*>(&a[0]));
#pragma unroll
    for (int j = 1; j < 4; ++j) {
        acc = __hfma2(*reinterpret_cast<const __half2*>(&w[j]), *reinterpret_cast<const __half2*>(&a[j]), acc);
    }
    const __half2 four = __hmul2(acc, __float2half2_rn(4.0F));
    lo = __half2int_rn(__low2half(four));
    hi = __half2int_rn(__high2half(four));
}

// Compact activations (the two-term kernels): a 16-element block's E2M1
// codes with element j at nibble j % 8 of word j / 8.

// Lane q's activation word of a block (ActCodes::dup's layout): byte j holds the code of element
// 4q + j in both nibbles. One byte permute spreads the lane's two code bytes, two masks split their
// nibbles and the shifts duplicate them.
__device__ __forceinline__ std::uint32_t compact_act_word(const std::uint32_t (&codes)[2], int q) {
    const std::uint32_t v  = __byte_perm(codes[q >> 1], 0U, (q & 1) != 0 ? 0x3322U : 0x1100U);
    const std::uint32_t lo = v & 0x000F000FU, hi = v & 0xF000F000U;
    return lo | (lo << 4) | hi | (hi >> 4);
}

// Four times the half2 values of an activation word: exact (at most 24), and a lane's four-term sums
// of products with the weights' E2M1 values are then integers of at most 576, exact in FP16, equal to
// unit_shares's 4 * acc.
__device__ __forceinline__ void act_half2_x4(std::uint32_t word, __half2 (&a)[4]) {
    std::uint32_t h[4];
    e2m1x2_word_to_half2(word, h);
    const __half2 four = __float2half2_rn(4.0F);
#pragma unroll
    for (int j = 0; j < 4; ++j) { a[j] = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), four); }
}

// A lane's integer shares (rows i and i + 8) of one converted weight word against one activation
// word converted by act_half2_x4: unit_shares's integers.
__device__ __forceinline__ void term_shares(const std::uint32_t (&w)[4], const __half2 (&a)[4], int& lo, int& hi) {
    __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&w[0]), a[0]);
#pragma unroll
    for (int j = 1; j < 4; ++j) { acc = __hfma2(*reinterpret_cast<const __half2*>(&w[j]), a[j], acc); }
    lo = __half2int_rn(__low2half(acc));
    hi = __half2int_rn(__high2half(acc));
}

// Lanes 0..15 of each row group's int64 sums: rows i (lo) and i + 8 (hi) per lane, the four lanes
// of a row reduced, as unit_sums leaves them.
template <int Groups, int Columns>
__device__ __forceinline__ void reduce_row_sums(std::int64_t (&lo)[Groups][Columns], std::int64_t (&hi)[Groups][Columns],
                                                std::int64_t (&s)[Groups][Columns]) {
    const int lane = static_cast<int>(threadIdx.x) % 32;
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
#pragma unroll
            for (int offset = 8; offset <= 16; offset <<= 1) {
                lo[g][c] += __shfl_xor_sync(0xFFFFFFFFU, lo[g][c], offset);
                hi[g][c] += __shfl_xor_sync(0xFFFFFFFFU, hi[g][c], offset);
            }
            s[g][c] = (lane & 8) != 0 ? hi[g][c] : lo[g][c];
        }
    }
}

// Exact sums of one column against `Groups` row groups: this warp's units over blocks b = warp,
// warp + kWarps, ... of every group (the groups of a block share its activation word), the int64
// sums of rows i and i + 8 per lane, then the four lanes of a row reduced so that lanes 0..15 hold
// row (lane & 15) of each group.
template <int Groups>
__device__ void unit_sums(const std::uint8_t* matrix, int blocks, const ActCodes* acts, std::int64_t (&s)[Groups]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int q = lane >> 3, i = lane & 7;
    std::int64_t lo[Groups], hi[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) { lo[g] = hi[g] = 0; }
    for (int b = warp; b < blocks; b += kWarps) {
        const ActCodes& a = acts[b];
        const std::uint32_t act_word = a.dup[q];
        const std::int32_t sa        = a.scale;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const std::uint8_t* unit = matrix + (static_cast<std::size_t>(g) * blocks + b) * moe::kUnitBytes;
            const std::uint32_t code_word = *reinterpret_cast<const std::uint32_t*>(unit + 32 * q + 4 * i);
            int p_lo, p_hi;
            unit_shares(code_word, act_word, p_lo, p_hi);
            // |P_q| <= 576 and Sw < 2^18: P_q * Sw fits int32.
            lo[g] += static_cast<std::int64_t>(p_lo * canon::e4m3_scaled(unit[128 + i])) * sa;
            hi[g] += static_cast<std::int64_t>(p_hi * canon::e4m3_scaled(unit[136 + i])) * sa;
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int offset = 8; offset <= 16; offset <<= 1) {
            lo[g] += __shfl_xor_sync(0xFFFFFFFFU, lo[g], offset);
            hi[g] += __shfl_xor_sync(0xFFFFFFFFU, hi[g], offset);
        }
        s[g] = (lane & 8) != 0 ? hi[g] : lo[g];
    }
}

// Quantizes column x[:, t] of entry `first` to A4 codes of blocks [0, blocks) with `scale` into smem (t the entry's
// column: a shared job's entries follow the routed ones, MoeDispatch::shared_first).
__device__ void quantize_column_codes(const bf16* __restrict__ x, int hidden, const std::int32_t* entries, int first,
                                      int top_k, int shared_first, float scale, ActCodes* acts, int blocks) {
    const int t = moe::wide::entry_column(entries[first], top_k, shared_first);
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const auto* v = reinterpret_cast<const std::uint16_t*>(x + static_cast<std::size_t>(t) * hidden + 16 * b);
        const canon::A4Codes c = canon::quantize_a4_codes(v, scale);
        ActCodes out;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const std::uint32_t w = static_cast<std::uint32_t>(c.code[4 * q]) |
                                    (static_cast<std::uint32_t>(c.code[4 * q + 1]) << 8) |
                                    (static_cast<std::uint32_t>(c.code[4 * q + 2]) << 16) |
                                    (static_cast<std::uint32_t>(c.code[4 * q + 3]) << 24);
            out.dup[q] = dup_nibbles(w);
        }
        out.scale = canon::e4m3_scaled(c.scale_word);
        acts[b]   = out;
    }
}

constexpr int kGateUpSliceBytes = kGateUpGroups * moe::kGateUpBlocks * static_cast<int>(moe::kUnitBytes); // 46,080
constexpr int kDownSliceBytes   = kDownGroups * moe::kDownBlocks * static_cast<int>(moe::kUnitBytes);     // 23,040
static_assert(kGateUpSliceBytes % 16 == 0 && kDownSliceBytes % 16 == 0);

// The W4A4 one-column kernels at geometry G (a4_shape): a gate/up CTA's slice of kGateUpGroups row groups (Flash-Next
// 46,080 bytes, Qwen4-35B-A3B 36,864) and a down CTA's of kDownGroups (23,040 and 18,432).
template <class G>
inline constexpr int kGateUpSliceBytesA4 = kGateUpGroups * G::kGateUpBlocks * static_cast<int>(moe::kUnitBytes);
template <class G>
inline constexpr int kDownSliceBytesA4 = kDownGroups * G::kDownBlocks * static_cast<int>(moe::kUnitBytes);

template <class G>
struct GateUpShared {
    alignas(16) std::uint8_t stage[kGateUpSliceBytesA4<G>];
    // The activations are read only by unit_sums and the partial sums are written
    // only after the barrier that follows it, so they share storage. That keeps the CTA (50,112 B
    // at Flash-Next's geometry) under half of an SM's 100 KB, so two of them fit per SM.
    union {
        ActCodes acts[G::kGateUpBlocks];
        std::int64_t partial[kWarps][16 * kGateUpGroups];
    };
    std::uint16_t y[16 * kGateUpGroups];
    std::uint16_t h[16];
};

static_assert(sizeof(GateUpShared<moe::FlashNextExperts>) + 1024 <= 102400 / 2 &&
                  sizeof(GateUpShared<moe::Qwen4_35BExperts>) + 1024 <= 102400 / 2,
              "two gate/up CTAs must fit an SM");

template <class G>
__global__ void __launch_bounds__(kThreads, 2)
    gate_up_kernel(const bf16* __restrict__ x, int hidden, MoeDispatch dispatch,
                   MoeExpertSource source, int top_k, const std::uint8_t* const* __restrict__ job_records,
                   const std::int32_t* __restrict__ cpu_flags, int job_base, canon::A4Block* __restrict__ h_blocks,
                   PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm       = *reinterpret_cast<GateUpShared<G>*>(smem_raw);
    const int job  = job_base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (cpu_flags != nullptr && cpu_flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int slice  = blockIdx.x; // row groups 2*slice, 2*slice+1; h block `slice`
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }
    const moe::ExpertScales scales = source.scales[expert];
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const bool split_input = scales.input_up != scales.input_gate;
    stage_async(record + static_cast<std::size_t>(kGateUpGroups * slice) * G::kGateUpBlocks * moe::kUnitBytes,
                sm.stage, kGateUpSliceBytesA4<G>);
    for (int c = 0; c < count; ++c) { // one pass per column of the job
        // Gate rows are even, up rows odd; with distinct input scales the up rows use their own A4.
        for (int parity = 0; parity < (split_input ? 2 : 1); ++parity) {
            __syncthreads();
            const float input_scale = parity == 0 ? scales.input_gate : scales.input_up;
            quantize_column_codes(x, hidden, dispatch.entries, first + c, top_k, dispatch.shared_first, input_scale,
                                  sm.acts, G::kGateUpBlocks);
            stage_wait();
            // The down pass (a programmatic dependent in captured graphs) may launch once every CTA has its
            // slice: its CTAs then fetch their weights while this pass computes and finishes.
            pdl::trigger_dependents();
            __syncthreads();
            std::int64_t s[kGateUpGroups];
            unit_sums<kGateUpGroups>(sm.stage, G::kGateUpBlocks, sm.acts, s);
            __syncthreads(); // every warp has read sm.acts before sm.partial overwrites it
            if (lane < 16) {
#pragma unroll
                for (int g = 0; g < kGateUpGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
            }
            __syncthreads();
            for (int row = threadIdx.x; row < 16 * kGateUpGroups; row += blockDim.x) {
                const bool gate = (row & 1) == 0;
                if (split_input && gate != (parity == 0)) { continue; }
                std::int64_t total = 0;
                for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
                sm.y[row] = canon::a4_row_output(total, gate ? scales.alpha_gate : scales.alpha_up);
            }
        }
        __syncthreads();
        for (int k = threadIdx.x; k < 16; k += blockDim.x) {
            sm.h[k] = canon::swiglu_bf16(sm.y[2 * k], sm.y[2 * k + 1]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            h_blocks[static_cast<std::size_t>(first + c) * G::kHBlocks + slice] =
                canon::quantize_a4_block(sm.h, scales.input_down);
        }
    }
}

template <class G>
struct DownShared {
    alignas(16) std::uint8_t stage[kDownSliceBytesA4<G>];
    ActCodes acts[G::kHBlocks];
    std::int64_t partial[kWarps][16 * kDownGroups];
};

template <class G>
__global__ void __launch_bounds__(kThreads)
    down_kernel(MoeDispatch dispatch, MoeExpertSource source, int hidden,
                const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ cpu_flags,
                int job_base, const canon::A4Block* __restrict__ h_blocks, int columns_out,
                bf16* __restrict__ outputs, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<DownShared<G>*>(smem_raw);
    const int job = job_base + static_cast<int>(blockIdx.y);
    const int tile = blockIdx.x; // down row groups 4*tile .. 4*tile+3
    // Launched as a programmatic dependent of the gate/up pass: everything read before the PDL wait (the
    // dispatch, the CPU flags, the job records, the frames and the weights) was written before that pass
    // started; only h_blocks, its output, is read after the wait. Every CTA waits, so this grid's
    // completion implies the gate/up pass's.
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    if (job < *dispatch.job_count && (cpu_flags == nullptr || cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(phase, source, expert, job_records, job);
    }
    moe::ExpertScales scales{};
    if (record != nullptr) {
        scales = source.scales[expert];
        first  = dispatch.offsets[expert];
        count  = dispatch.offsets[expert + 1] - first;
        if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { record = nullptr; }
    }
    if (record != nullptr) {
        stage_async(record + G::kGateUpBytes +
                        static_cast<std::size_t>(kDownGroups * tile) * G::kDownBlocks * moe::kUnitBytes,
                    sm.stage, kDownSliceBytesA4<G>);
    }
    pdl::wait_for_dependencies();
    if (record == nullptr) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int c = 0; c < count; ++c) { // one pass per column of the job
        __syncthreads();
        for (int i = threadIdx.x; i < G::kHBlocks; i += blockDim.x) {
            sm.acts[i] = act_codes_of(h_blocks[static_cast<std::size_t>(first + c) * G::kHBlocks + i]);
        }
        stage_wait();
        __syncthreads();
        std::int64_t s[kDownGroups];
        unit_sums<kDownGroups>(sm.stage, G::kDownBlocks, sm.acts, s);
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kDownGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
        }
        __syncthreads();
        const int column = dispatch.entries[first + c];
        for (int row = threadIdx.x; row < 16 * kDownGroups; row += blockDim.x) {
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
            const std::uint16_t y = canon::a4_row_output(total, scales.alpha_down);
            reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * hidden +
                                                      16 * kDownGroups * tile + row] = y;
        }
    }
    (void)columns_out;
}

// One pass of the W4A4 one-column kernels at geometry G (a4_shape): a gate/up CTA per 16 intermediates (one A4 block
// of h) and a down CTA per 64 output rows of each job.
template <class G>
void launch_expert_pass_a4(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                           const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                           canon::A4Block* h_blocks, int columns_out, bf16* outputs, cudaStream_t stream, PassPhase phase,
                           PassPart part) {
    static_assert(G::kGateUpRowGroups / kGateUpGroups == G::kHBlocks, "a gate/up CTA produces one A4 block of h");
    static_assert(G::kDownRowGroups % kDownGroups == 0, "every down CTA owns whole row groups");
    static const bool configured = [] {
        return cudaFuncSetAttribute(gate_up_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(GateUpShared<G>))) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(DownShared<G>))) == cudaSuccess &&
               cudaFuncSetAttribute(gate_up_kernel<G>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel<G>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    }();
    if (!configured) { throw std::runtime_error("offloaded_sparse_moe: the W4A4 narrow kernels' shared memory"); }
    if (part != PassPart::Down) {
        gate_up_kernel<G><<<dim3(G::kGateUpRowGroups / kGateUpGroups, jobs), kThreads, sizeof(GateUpShared<G>), stream>>>(
            x, G::kHidden, dispatch, source, top_k, job_records, flags, base, h_blocks, phase);
        check_launch("gate/up");
    }
    if (part == PassPart::GateUp) { return; }
    // A programmatic dependent of the gate/up pass in captured graphs (down_kernel's PDL contract).
    CUDA_CHECK(pdl::launch_with(part == PassPart::Down ? pdl::Dependency::Serialized : pdl::Dependency::Programmatic,
                                {dim3(G::kDownRowGroups / kDownGroups, jobs), dim3(kThreads), sizeof(DownShared<G>), stream},
                                down_kernel<G>, dispatch, source, static_cast<int>(G::kHidden), job_records, flags, base,
                                static_cast<const canon::A4Block*>(h_blocks), columns_out, outputs, phase));
}

void launch_expert_pass(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                        const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                        canon::A4Block* h_blocks, int columns_out, bf16* outputs, cudaStream_t stream,
                        PassPhase phase = PassPhase::All, PassPart part = PassPart::Both) {
    moe::with_nmma_geometry(source.shape, [&]<class G>() { // a4_shape (moe_experts checks)
        launch_expert_pass_a4<G>(x, dispatch, source, top_k, job_records, flags, base, jobs, h_blocks, columns_out,
                                 outputs, stream, phase, part);
    });
}

// ------------------------------------------------------------------------ A16 narrow route (§16.2.1)
//
// Experts stored without activation scales: x and h are encoded per column (canon::a16_value) and
// every product is three dp4a (signed codes times the unsigned lo and mid bytes and the signed hi
// bytes of X), so P_b and the int64 row sums are the CPU engine's bit for bit. Gate/up CTAs write
// h in BF16 to the entry's row of the workspace's h rows (wide_expert.h); down CTAs encode it under
// its own column exponent.

constexpr int kA16PassColumns = 4; // columns per pass of the multi-column A16 kernels
// Calls of at most this many columns take the one-column A16 kernels. They are faster only for an
// expert of one column (op level, frames, cold L2, uniform routing: 18-22 % at one column, 8-34 %
// slower at 2-8), and a call wider than four columns mostly holds experts of several (an MTP row's
// drafts route alike): C = 2 MTP decode measured 0.8 % faster at 4 than at 8 (C = 8 plain decode,
// independent rows, 1.7 % slower; C = 1 equal), 2026-10-11.
constexpr int kA16OneColumnCalls = 4;

// An encoded A16 block in the layout the dp4a loop reads: four elements' bytes per word.
struct A16Act {
    std::uint32_t lo[4];
    std::uint32_t mid[4];
    std::int32_t hi[4];
};

// Signed bytes of a times unsigned bytes of b, plus c (PTX dp4a.s32.u32).
__device__ __forceinline__ int dp4a_su(int a, std::uint32_t b, int c) {
    int d;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// A 16-byte load, through L2 when the data was written by other CTAs of the running kernel.
template <bool kL2>
__device__ __forceinline__ uint4 load16(const uint4* p) {
    if constexpr (kL2) { return __ldcg(p); }
    return *p;
}

// The thread group a cooperative routine runs in: every thread of a kThreads-thread CTA.
struct CtaGroup {
    static constexpr int kThreads = ::infernix::ops::kThreads;
    __device__ static int thread() { return static_cast<int>(threadIdx.x); }
    __device__ static void sync() { __syncthreads(); }
};

// Encodes `n` <= Columns BF16 columns of `length` elements, column c at base(c), into acts
// [c][length / 16] with their exponents in emax[c]. Every thread of `Group` (kWarps warps) calls it;
// it ends with the group's barrier. kL2 reads the columns through L2 (written by other CTAs of this
// kernel).
template <int Columns, bool kL2 = false, class Group = CtaGroup, class Base>
__device__ void encode_a16_columns(Base base, int n, int length, A16Act* acts, int* emax,
                                   unsigned (&key)[kWarps][Columns]) {
    static_assert(Group::kThreads == kThreads, "the encode reduces over kWarps warps");
    const int tid  = Group::thread();
    const int lane = tid % 32, warp = tid / 32;
    const int vectors = length / 8; // uint4 loads of 8 elements
    unsigned m[Columns];
#pragma unroll
    for (int c = 0; c < Columns; ++c) { m[c] = 0; }
    for (int i = tid; i < n * vectors; i += Group::kThreads) {
        const int c   = i / vectors;
        const uint4 v = load16<kL2>(reinterpret_cast<const uint4*>(base(c)) + i % vectors);
        const unsigned words[4] = {v.x, v.y, v.z, v.w};
        unsigned mm = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) { mm = max(mm, max(words[w] & 0x7FFFU, (words[w] >> 16) & 0x7FFFU)); }
#pragma unroll
        for (int cc = 0; cc < Columns; ++cc) {
            if (cc == c) { m[cc] = max(m[cc], mm); }
        }
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        m[c] = __reduce_max_sync(0xFFFFFFFFU, m[c]);
        if (lane == 0) { key[warp][c] = m[c]; }
    }
    Group::sync();
    if (tid < n) {
        unsigned k = 0;
        for (int w = 0; w < kWarps; ++w) { k = max(k, key[w][tid]); }
        emax[tid] = k >= 0x7F80U ? canon::kA16NonFinite : max(static_cast<int>(k >> 7), 1);
    }
    Group::sync();
    const int blocks = length / 16;
    for (int i = tid; i < n * blocks; i += Group::kThreads) {
        const int c = i / blocks, b = i % blocks;
        const int e = emax[c];
        const auto* src = reinterpret_cast<const uint4*>(base(c) + 16 * b);
        const uint4 v0 = load16<kL2>(src), v1 = load16<kL2>(src + 1);
        const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        A16Act out{};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const auto h  = static_cast<std::uint16_t>(j % 2 == 0 ? words[j / 2] & 0xFFFFU : words[j / 2] >> 16);
            const auto xv = static_cast<std::uint32_t>(e == canon::kA16NonFinite ? 0 : canon::a16_value(h, e));
            const int q = j / 4, s = 8 * (j % 4);
            out.lo[q] |= (xv & 0xFFU) << s;
            out.mid[q] |= ((xv >> 8) & 0xFFU) << s;
            out.hi[q] = static_cast<std::int32_t>(static_cast<std::uint32_t>(out.hi[q]) | (((xv >> 16) & 0xFFU) << s));
        }
        acts[c * blocks + b] = out;
    }
    Group::sync();
}

// Exact sums S[g][c] of row (lane & 15) of `Groups` row groups, A16 activations (§16.2.1). P is
// assembled in wrapping arithmetic: its true value fits int32.
template <int Groups, int Columns>
__device__ void unit_sums_a16(const std::uint8_t* matrix, int blocks, const A16Act* acts, int n,
                              std::int64_t (&s)[Groups][Columns]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = lane & 15, half = lane >> 4;
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int c = 0; c < Columns; ++c) { s[g][c] = 0; }
    }
    for (int u = warp; u < Groups * blocks; u += kWarps) {
        const int g = u / blocks, b = u % blocks;
        const std::uint8_t* unit = matrix + (static_cast<std::size_t>(g) * blocks + b) * moe::kUnitBytes;
        const int w0 = row_quad(unit, r, 2 * half);
        const int w1 = row_quad(unit, r, 2 * half + 1);
        const int sw = canon::e4m3_scaled(unit[128 + r]);
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            if (c < n) { // n is uniform across the warp
                const A16Act& a = acts[c * blocks + b];
                const int lo  = dp4a_su(w1, a.lo[2 * half + 1], dp4a_su(w0, a.lo[2 * half], 0));
                const int mid = dp4a_su(w1, a.mid[2 * half + 1], dp4a_su(w0, a.mid[2 * half], 0));
                const int hi  = __dp4a(w1, a.hi[2 * half + 1], __dp4a(w0, a.hi[2 * half], 0));
                unsigned p = static_cast<unsigned>(lo) + (static_cast<unsigned>(mid) << 8) + (static_cast<unsigned>(hi) << 16);
                p += static_cast<unsigned>(__shfl_xor_sync(0xFFFFFFFFU, static_cast<int>(p), 16));
                const std::int64_t term = static_cast<std::int64_t>(static_cast<int>(p)) * sw;
#pragma unroll
                for (int gg = 0; gg < Groups; ++gg) {
                    if (gg == g) { s[gg][c] += term; }
                }
            }
        }
    }
}

// A gate/up CTA's slice (kGateUpGroups row groups) and a down CTA's (kDownGroups) of geometry G.
template <class G>
inline constexpr int kGateUpSliceBytesOf = kGateUpGroups * G::kGateUpBlocks * static_cast<int>(moe::kUnitBytes);
template <class G>
inline constexpr int kDownSliceBytesOf = kDownGroups * G::kDownBlocks * static_cast<int>(moe::kUnitBytes);

template <class G, int Columns>
struct GateUpShared16 {
    alignas(16) std::uint8_t stage[kGateUpSliceBytesOf<G>];
    union { // acts are read only before the barrier that precedes the partial sums
        A16Act acts[Columns * G::kGateUpBlocks];
        std::int64_t partial[kWarps][16 * kGateUpGroups][Columns];
    };
    std::uint16_t y[Columns][16 * kGateUpGroups];
    int emax[Columns];
    unsigned key[kWarps][Columns];
};

template <class G, int Columns>
__device__ __forceinline__ void gate_up_a16_body(const bf16* __restrict__ x, int hidden, const MoeDispatch& dispatch,
                                                 const MoeExpertSource& source, int top_k,
                                                 const std::uint8_t* const* __restrict__ job_records,
                                                 const std::int32_t* __restrict__ cpu_flags, int job_base,
                                                 std::uint16_t* __restrict__ h_plane, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<GateUpShared16<G, Columns>*>(smem_raw);
    const int job = job_base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (cpu_flags != nullptr && cpu_flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int slice  = blockIdx.x; // row groups 2*slice, 2*slice+1; h block `slice`
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }
    const moe::ExpertScales scales = source.scales[expert];
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    stage_async(record + static_cast<std::size_t>(kGateUpGroups * slice) * G::kGateUpBlocks * moe::kUnitBytes,
                sm.stage, kGateUpSliceBytesOf<G>);
    for (int pass = 0; pass < count; pass += Columns) {
        const int n = min(Columns, count - pass);
        __syncthreads();
        const auto column = [&](int c) {
            return reinterpret_cast<const std::uint16_t*>(x) +
                   static_cast<std::size_t>(moe::wide::entry_column(dispatch.entries[first + pass + c], top_k,
                                                                    dispatch.shared_first)) *
                       hidden;
        };
        encode_a16_columns<Columns>(column, n, G::kHidden, sm.acts, sm.emax, sm.key);
        stage_wait();
        // The down pass (a programmatic dependent in captured graphs) may launch once every CTA has
        // its slice.
        pdl::trigger_dependents();
        __syncthreads();
        std::int64_t s[kGateUpGroups][Columns];
        unit_sums_a16<kGateUpGroups, Columns>(sm.stage, G::kGateUpBlocks, sm.acts, n, s);
        __syncthreads(); // every warp has read sm.acts before sm.partial overwrites it
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kGateUpGroups; ++g) {
#pragma unroll
                for (int c = 0; c < Columns; ++c) { sm.partial[warp][g * 16 + lane][c] = s[g][c]; }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * kGateUpGroups * n; i += blockDim.x) {
            const int row = i % (16 * kGateUpGroups), c = i / (16 * kGateUpGroups);
            const bool gate = (row & 1) == 0;
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row][c]; }
            sm.y[c][row] = canon::a16_row_output(total, sm.emax[c], gate ? scales.alpha_gate : scales.alpha_up);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * n; i += blockDim.x) {
            const int k = i % 16, c = i / 16;
            h_plane[static_cast<std::size_t>(first + pass + c) * moe::wide::A16Planes<G>::kHRowElements + 16 * slice + k] =
                canon::swiglu_bf16(sm.y[c][2 * k], sm.y[c][2 * k + 1]);
        }
    }
}

template <class G, int Columns>
__global__ void __launch_bounds__(kThreads)
    gate_up_kernel_a16(const bf16* __restrict__ x, int hidden, MoeDispatch dispatch, MoeExpertSource source,
                       int top_k, const std::uint8_t* const* __restrict__ job_records,
                       const std::int32_t* __restrict__ cpu_flags, int job_base, std::uint16_t* __restrict__ h_plane,
                       PassPhase phase) {
    gate_up_a16_body<G, Columns>(x, hidden, dispatch, source, top_k, job_records, cpu_flags, job_base, h_plane, phase);
}

template <class G, int Columns>
struct DownShared16 {
    alignas(16) std::uint8_t stage[kDownSliceBytesOf<G>];
    A16Act acts[Columns * G::kHBlocks];
    std::int64_t partial[kWarps][16 * kDownGroups][Columns];
    int emax[Columns];
    unsigned key[kWarps][Columns];
};

template <class G, int Columns>
__global__ void __launch_bounds__(kThreads)
    down_kernel_a16(MoeDispatch dispatch, MoeExpertSource source, int hidden,
                    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ cpu_flags,
                    int job_base, const std::uint16_t* __restrict__ h_plane, bf16* __restrict__ outputs,
                    PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<DownShared16<G, Columns>*>(smem_raw);
    const int job = job_base + static_cast<int>(blockIdx.y);
    const int tile = blockIdx.x; // down row groups 4*tile .. 4*tile+3
    // A programmatic dependent of the gate/up pass, under down_kernel's contract: only h_plane is read
    // after the PDL wait, and every CTA waits.
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    if (job < *dispatch.job_count && (cpu_flags == nullptr || cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(phase, source, expert, job_records, job);
    }
    moe::ExpertScales scales{};
    if (record != nullptr) {
        scales = source.scales[expert];
        first  = dispatch.offsets[expert];
        count  = dispatch.offsets[expert + 1] - first;
        if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { record = nullptr; }
    }
    if (record != nullptr) {
        stage_async(record + G::kGateUpBytes +
                        static_cast<std::size_t>(kDownGroups * tile) * G::kDownBlocks * moe::kUnitBytes,
                    sm.stage, kDownSliceBytesOf<G>);
    }
    pdl::wait_for_dependencies();
    if (record == nullptr) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int pass = 0; pass < count; pass += Columns) {
        const int n = min(Columns, count - pass);
        __syncthreads();
        const auto column = [&](int c) {
            return h_plane + static_cast<std::size_t>(first + pass + c) * moe::wide::A16Planes<G>::kHRowElements;
        };
        encode_a16_columns<Columns>(column, n, G::kIntermediate, sm.acts, sm.emax, sm.key);
        stage_wait();
        __syncthreads();
        std::int64_t s[kDownGroups][Columns];
        unit_sums_a16<kDownGroups, Columns>(sm.stage, G::kDownBlocks, sm.acts, n, s);
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kDownGroups; ++g) {
#pragma unroll
                for (int c = 0; c < Columns; ++c) { sm.partial[warp][g * 16 + lane][c] = s[g][c]; }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * kDownGroups * n; i += blockDim.x) {
            const int row = i % (16 * kDownGroups), c = i / (16 * kDownGroups);
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row][c]; }
            const int column = dispatch.entries[first + pass + c];
            reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * hidden + 16 * kDownGroups * tile + row] =
                canon::a16_row_output(total, sm.emax[c], scales.alpha_down);
        }
    }
}

// One pass of the A16 narrow kernels at geometry G: a gate/up CTA per 16 intermediates (one h block)
// and a down CTA per 64 output rows of each job. At Qwen3.5-122B-A10B's geometry the four-column
// gate/up CTA holds its 55,296-byte slice and 36,864 bytes of encoded x (one CTA per SM, as the
// Flash-Next four-column CTA's 77 KB).
template <class G, int Columns>
void launch_expert_pass_a16(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                            const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                            std::uint16_t* h_plane, bf16* outputs, cudaStream_t stream,
                            PassPhase phase = PassPhase::All, PassPart part = PassPart::Both) {
    constexpr int kGateUpBytes = static_cast<int>(sizeof(GateUpShared16<G, Columns>));
    constexpr int kDownBytes   = static_cast<int>(sizeof(DownShared16<G, Columns>));
    static_assert(kGateUpBytes <= 99 * 1024 && kDownBytes <= 99 * 1024, "an A16 CTA must fit an SM");
    static_assert(G::kGateUpRowGroups / kGateUpGroups == G::kHBlocks, "a gate/up CTA produces one h block");
    static const bool configured = [] {
        return cudaFuncSetAttribute(gate_up_kernel_a16<G, Columns>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kGateUpBytes) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel_a16<G, Columns>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kDownBytes) == cudaSuccess &&
               cudaFuncSetAttribute(gate_up_kernel_a16<G, Columns>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel_a16<G, Columns>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    }();
    if (!configured) { throw std::runtime_error("offloaded_sparse_moe: the A16 narrow kernels' shared memory"); }
    if (part != PassPart::Down) {
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized,
            {dim3(G::kGateUpRowGroups / kGateUpGroups, jobs), dim3(kThreads), static_cast<std::size_t>(kGateUpBytes),
             stream},
            gate_up_kernel_a16<G, Columns>, x, static_cast<int>(G::kHidden), dispatch, source, top_k, job_records, flags,
            base, h_plane, phase));
        check_launch("A16 gate/up");
    }
    if (part == PassPart::GateUp) { return; }
    // A programmatic dependent of the gate/up pass in captured graphs (down_kernel's PDL contract).
    CUDA_CHECK(pdl::launch_with(
        part == PassPart::Down ? pdl::Dependency::Serialized : pdl::Dependency::Programmatic,
        {dim3(G::kDownRowGroups / kDownGroups, jobs), dim3(kThreads), static_cast<std::size_t>(kDownBytes), stream},
        down_kernel_a16<G, Columns>, dispatch, source, static_cast<int>(G::kHidden), job_records, flags, base,
        static_cast<const std::uint16_t*>(h_plane), outputs, phase));
}

// ------------------------------------------- two-term A4 narrow route (expert-a4-residual-decode)
//
// NVFP4 W4A16 experts under NarrowA16::kA4Residual (canonical_math.h, a4r_*; design §19.3.23): a
// gate/up CTA encodes its column's x as two NVFP4 terms per block under the column's row scale, and
// writes h in BF16 to the entry's row of the workspace's h rows as the A16 route does; a down CTA
// encodes that h row the same way (its row scale spans all 640 elements, so no gate/up CTA can). The
// products are the W4A4 kernels' half2 unit products, both terms against the same converted weight
// word, and every block sum is the exact (P_1 Sa_1 + P_2 Sa_2) Sw in int64: the CPU engine's S
// (a4r_expert.h) bit for bit, so a CPU-served miss changes no output. As the W4A4 kernels, one pass
// per column over the staged weights, two gate/up CTAs per SM.
//
// Per 64-element unit run a lane does one weight-word conversion and two term products (eight HFMA2,
// four conversions to int, two int32 and two int64 multiply-adds) against the W4A4 kernels' one;
// the activations' conversions are made once per block and shared by its row groups.

constexpr int kA4rTerms = canon::kA4ResidualTerms;
static_assert(kA4rTerms == 2, "the unit products are written for two terms");

// One 16-element block of a row as its terms: term t's E2M1 codes (element j at nibble j % 8 of word
// j / 8) and its e4m3_scaled scale.
struct A4rAct {
    std::uint32_t codes[kA4rTerms][2];
    std::int32_t scale[kA4rTerms];
};
static_assert(sizeof(A4rAct) == 24);

// The 16 BF16 values of a block at v (16-byte aligned) into e; returns their largest magnitude key.
__device__ __forceinline__ unsigned load_a4r_block(const std::uint16_t* __restrict__ v, std::uint16_t (&e)[16]) {
    const auto* src = reinterpret_cast<const uint4*>(v);
    const uint4 v0 = src[0], v1 = src[1];
    const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    unsigned key = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        e[2 * w]     = static_cast<std::uint16_t>(words[w] & 0xFFFFU);
        e[2 * w + 1] = static_cast<std::uint16_t>(words[w] >> 16);
        key          = max(key, max(words[w] & 0x7FFFU, (words[w] >> 16) & 0x7FFFU));
    }
    return key;
}

// A block's two terms under row scale rs (canon::a4r_block_terms).
__device__ __forceinline__ A4rAct encode_a4r_block(const std::uint16_t (&e)[16], float rs) {
    canon::A4Codes terms[kA4rTerms];
    canon::a4r_block_terms<kA4rTerms>(e, canon::a4r_multiplier(rs), terms);
    A4rAct out;
#pragma unroll
    for (int t = 0; t < kA4rTerms; ++t) {
        std::uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            lo |= static_cast<std::uint32_t>(terms[t].code[j]) << (4 * j);
            hi |= static_cast<std::uint32_t>(terms[t].code[8 + j]) << (4 * j);
        }
        out.codes[t][0] = lo;
        out.codes[t][1] = hi;
        out.scale[t]    = canon::e4m3_scaled(terms[t].scale_word);
    }
    return out;
}

// Encodes the BF16 row v of Blocks 16-element blocks into acts and its row scale: thread b loads and
// encodes block b (canon::a4r_block_terms), after a CTA-wide maximum of the row's magnitude keys.
// Every thread of the CTA calls it; it ends with a barrier.
template <int Blocks>
__device__ void encode_a4r_row(const std::uint16_t* __restrict__ v, A4rAct* acts, unsigned* keys, float* row_scale) {
    static_assert(Blocks <= kThreads);
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    std::uint16_t e[16] = {};
    unsigned key = 0;
    if (tid < Blocks) { key = load_a4r_block(v + 16 * tid, e); }
    key = __reduce_max_sync(0xFFFFFFFFU, key);
    if (lane == 0) { keys[warp] = key; }
    __syncthreads();
    unsigned all = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { all = max(all, keys[w]); }
    const float rs = canon::a4r_row_scale(all);
    if (tid == 0) { *row_scale = rs; }
    if (tid < Blocks) { acts[tid] = encode_a4r_block(e, rs); }
    __syncthreads();
}

// unit_sums for two-term activations: lanes 0..15 return row (lane & 15) of each of the Groups row
// groups, S = sum_b (P_1 Sa_1 + P_2 Sa_2) Sw over this warp's blocks, reduced as unit_sums does.
template <int Groups>
__device__ void unit_sums_a4r(const std::uint8_t* matrix, int blocks, const A4rAct* acts, std::int64_t (&s)[Groups]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int q = lane >> 3, i = lane & 7;
    std::int64_t lo[Groups], hi[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) { lo[g] = hi[g] = 0; }
    for (int b = warp; b < blocks; b += kWarps) {
        const A4rAct& a = acts[b];
        __half2 x0[4], x1[4];
        act_half2_x4(compact_act_word(a.codes[0], q), x0);
        act_half2_x4(compact_act_word(a.codes[1], q), x1);
        const std::int32_t sa0 = a.scale[0], sa1 = a.scale[1];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const std::uint8_t* unit = matrix + (static_cast<std::size_t>(g) * blocks + b) * moe::kUnitBytes;
            std::uint32_t w[4];
            e2m1x2_word_to_half2(*reinterpret_cast<const std::uint32_t*>(unit + 32 * q + 4 * i), w);
            int p0_lo, p0_hi, p1_lo, p1_hi;
            term_shares(w, x0, p0_lo, p0_hi);
            term_shares(w, x1, p1_lo, p1_hi);
            // |P| <= 576 and Sa < 2^18: P_1 Sa_1 + P_2 Sa_2 < 2^28 fits int32.
            lo[g] += static_cast<std::int64_t>(p0_lo * sa0 + p1_lo * sa1) * canon::e4m3_scaled(unit[128 + i]);
            hi[g] += static_cast<std::int64_t>(p0_hi * sa0 + p1_hi * sa1) * canon::e4m3_scaled(unit[136 + i]);
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int offset = 8; offset <= 16; offset <<= 1) {
            lo[g] += __shfl_xor_sync(0xFFFFFFFFU, lo[g], offset);
            hi[g] += __shfl_xor_sync(0xFFFFFFFFU, hi[g], offset);
        }
        s[g] = (lane & 8) != 0 ? hi[g] : lo[g];
    }
}

struct GateUpSharedA4r {
    alignas(16) std::uint8_t stage[kGateUpSliceBytes];
    // As in GateUpShared: the activations (one column's blocks) are read only
    // by the unit sums and the partial sums written only after the barrier that follows them.
    union {
        A4rAct acts[moe::kGateUpBlocks];
        std::int64_t partial[kWarps][16 * kGateUpGroups];
    };
    std::uint16_t y[16 * kGateUpGroups];
    unsigned keys[kWarps];
    float row_scale;
};

static_assert(sizeof(GateUpSharedA4r) + 1024 <= 102400 / 2, "two two-term gate/up CTAs must fit an SM");

__global__ void __launch_bounds__(kThreads, 2)
    gate_up_kernel_a4r(const bf16* __restrict__ x, MoeDispatch dispatch, MoeExpertSource source, int top_k,
                       const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ cpu_flags,
                       int job_base, std::uint16_t* __restrict__ h_plane, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<GateUpSharedA4r*>(smem_raw);
    const int job = job_base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (cpu_flags != nullptr && cpu_flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int slice  = blockIdx.x; // row groups 2*slice, 2*slice+1; h elements 16*slice..16*slice+15
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }
    const moe::ExpertScales scales = source.scales[expert];
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    stage_async(record + static_cast<std::size_t>(kGateUpGroups * slice) * moe::kGateUpBlocks * moe::kUnitBytes,
                sm.stage, kGateUpSliceBytes);
    for (int c = 0; c < count; ++c) { // one pass per column of the job
        __syncthreads();
        const auto* column = reinterpret_cast<const std::uint16_t*>(x) +
                             static_cast<std::size_t>(moe::wide::entry_column(dispatch.entries[first + c], top_k,
                                                                              dispatch.shared_first)) *
                                 moe::kHidden;
        encode_a4r_row<moe::kGateUpBlocks>(column, sm.acts, sm.keys, &sm.row_scale);
        stage_wait();
        // The down pass (a programmatic dependent in captured graphs) may launch once every CTA has
        // its slice.
        pdl::trigger_dependents();
        __syncthreads();
        std::int64_t s[kGateUpGroups];
        unit_sums_a4r<kGateUpGroups>(sm.stage, moe::kGateUpBlocks, sm.acts, s);
        __syncthreads(); // every warp has read sm.acts before sm.partial overwrites it
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kGateUpGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
        }
        __syncthreads();
        for (int row = threadIdx.x; row < 16 * kGateUpGroups; row += blockDim.x) {
            const bool gate    = (row & 1) == 0;
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
            sm.y[row] = canon::a4r_row_output(total, sm.row_scale, gate ? scales.alpha_gate : scales.alpha_up);
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const int k = static_cast<int>(threadIdx.x);
            h_plane[static_cast<std::size_t>(first + c) * moe::wide::kA16HRowElements + 16 * slice + k] =
                canon::swiglu_bf16(sm.y[2 * k], sm.y[2 * k + 1]);
        }
    }
}

struct DownSharedA4r {
    alignas(16) std::uint8_t stage[kDownSliceBytes];
    A4rAct acts[kHBlocks];
    std::int64_t partial[kWarps][16 * kDownGroups];
    unsigned keys[kWarps];
    float row_scale;
};

__global__ void __launch_bounds__(kThreads)
    down_kernel_a4r(MoeDispatch dispatch, MoeExpertSource source, const std::uint8_t* const* __restrict__ job_records,
                    const std::int32_t* __restrict__ cpu_flags, int job_base, const std::uint16_t* __restrict__ h_plane,
                    bf16* __restrict__ outputs, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm       = *reinterpret_cast<DownSharedA4r*>(smem_raw);
    const int job  = job_base + static_cast<int>(blockIdx.y);
    const int tile = blockIdx.x; // down row groups 4*tile .. 4*tile+3
    // A programmatic dependent of the gate/up pass, under down_kernel's contract: only h_plane is read
    // after the PDL wait, and every CTA waits.
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    if (job < *dispatch.job_count && (cpu_flags == nullptr || cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(phase, source, expert, job_records, job);
    }
    moe::ExpertScales scales{};
    if (record != nullptr) {
        scales = source.scales[expert];
        first  = dispatch.offsets[expert];
        count  = dispatch.offsets[expert + 1] - first;
        if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { record = nullptr; }
    }
    if (record != nullptr) {
        stage_async(record + moe::kGateUpBytes +
                        static_cast<std::size_t>(kDownGroups * tile) * moe::kDownBlocks * moe::kUnitBytes,
                    sm.stage, kDownSliceBytes);
    }
    pdl::wait_for_dependencies();
    if (record == nullptr) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int c = 0; c < count; ++c) { // one pass per column of the job
        __syncthreads();
        encode_a4r_row<kHBlocks>(h_plane + static_cast<std::size_t>(first + c) * moe::wide::kA16HRowElements, sm.acts,
                                 sm.keys, &sm.row_scale);
        stage_wait();
        __syncthreads();
        std::int64_t s[kDownGroups];
        unit_sums_a4r<kDownGroups>(sm.stage, moe::kDownBlocks, sm.acts, s);
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kDownGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
        }
        __syncthreads();
        const int column = dispatch.entries[first + c];
        for (int row = threadIdx.x; row < 16 * kDownGroups; row += blockDim.x) {
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
            reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * moe::kHidden +
                                                      16 * kDownGroups * tile + row] =
                canon::a4r_row_output(total, sm.row_scale, scales.alpha_down);
        }
    }
}

// One pass of the two-term narrow kernels: a gate/up CTA per 16 intermediates and a down CTA per 64
// output rows of each job; h_plane is the workspace's h rows (BF16, wide::kA16HRowElements apart).
void launch_expert_pass_a4r(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                            const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                            std::uint16_t* h_plane, bf16* outputs, cudaStream_t stream, PassPhase phase,
                            PassPart part) {
    static const bool configured = [] {
        return cudaFuncSetAttribute(gate_up_kernel_a4r, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(GateUpSharedA4r))) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel_a4r, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(DownSharedA4r))) == cudaSuccess &&
               cudaFuncSetAttribute(gate_up_kernel_a4r, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel_a4r, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    }();
    if (!configured) { throw std::runtime_error("offloaded_sparse_moe: the two-term narrow kernels' shared memory"); }
    if (part != PassPart::Down) {
        gate_up_kernel_a4r<<<dim3(kGateUpCtas, jobs), kThreads, sizeof(GateUpSharedA4r), stream>>>(
            x, dispatch, source, top_k, job_records, flags, base, h_plane, phase);
        check_launch("A4 residual gate/up");
    }
    if (part == PassPart::GateUp) { return; }
    // A programmatic dependent of the gate/up pass in captured graphs (down_kernel's PDL contract).
    CUDA_CHECK(pdl::launch_with(part == PassPart::Down ? pdl::Dependency::Serialized : pdl::Dependency::Programmatic,
                                {dim3(kDownCtas, jobs), dim3(kThreads), sizeof(DownSharedA4r), stream},
                                down_kernel_a4r, dispatch, source, job_records, flags, base,
                                static_cast<const std::uint16_t*>(h_plane), outputs, phase));
}

#include "ops/offloaded_sparse_moe/cuda/ggml_expert.cuh"
#include "ops/offloaded_sparse_moe/cuda/ggml_expert_a8.cuh"
#include "ops/offloaded_sparse_moe/cuda/nvfp4_expert_a8.cuh"
#include "ops/offloaded_sparse_moe/cuda/fp8_expert.cuh"
#include "ops/offloaded_sparse_moe/cuda/lossless_expert.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_ring_a16.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_a16_mma.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_rows_a16.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_a4_mma.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_a4_fp4.cuh"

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
    // moe_experts.
    const bool wide = moe::route_width(source, columns) > moe::kMaxColumns;
    // An in-place pass ran no stage kernel, so job_records holds no record (moe_experts' in_place): only the NVFP4
    // narrow kernels resolve each record themselves, through pass_record. The block-FP8, GGUF and wide kernels read
    // job_records[job] directly, and would read whatever an earlier call left there.
    require((phase != PassPhase::InPlace && phase != PassPhase::InPlaceFrameless) ||
                (!wide && !ggml_bank(source) && source.ggml.gate_up_format == QType::NVFP4_MUL),
            "an in-place pass reached a route whose kernels read staged records");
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
    if (layout.x_acts != nullptr) {
        launch_ring_pass(columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream,
                         phase, part);
        return;
    }
    if (a16_rows_call(source, columns, layout)) {
        launch_expert_pass_a16_rows(dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream,
                                    phase, part);
        return;
    }
    if (a16_nmma_call(source, columns, layout)) {
        launch_expert_pass_a16_nmma(columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs,
                                    stream, phase, part);
        return;
    }
    if (source.activation == moe::ExpertActivation::kA16) {
        auto* h_plane = reinterpret_cast<std::uint16_t*>(layout.h_rows);
        if (source.narrow_a16 == moe::NarrowA16::kA4Residual) { // Flash-Next's geometry (moe_experts checks)
            launch_expert_pass_a4r(x, dispatch, source, top_k, job_records, flags, base, jobs, h_plane, outputs, stream,
                                   phase, part);
            return;
        }
        moe::with_expert_geometry(source.shape, [&]<class G>() {
            if (columns <= kA16OneColumnCalls) {
                launch_expert_pass_a16<G, 1>(x, dispatch, source, top_k, job_records, flags, base, jobs, h_plane,
                                             outputs, stream, phase, part);
            } else {
                launch_expert_pass_a16<G, kA16PassColumns>(x, dispatch, source, top_k, job_records, flags, base, jobs,
                                                           h_plane, outputs, stream, phase, part);
            }
        });
        return;
    }
    if (a4_nmma_call(source, columns, layout)) {
        launch_expert_pass_a4_nmma(x, columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs,
                                   stream, phase, part);
        return;
    }
    launch_expert_pass(x, dispatch, source, top_k, job_records, flags, base, jobs, layout.h_blocks, columns_out, outputs,
                       stream, phase, part);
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
};
template <>
struct CpuPlanColumns<true> {};

// The shared state of one CPU plan (one allocation, so the fused route kernel's static shared memory
// holds a single plan).
template <bool Named>
struct CpuPlanShared : CpuPlanColumns<Named> {
    static constexpr int kWidths    = offloaded_moe::kMaxCpuColumns;
    // A miss's category: its width w for an SSD-only expert (no host record, MoeExpertSource::
    // host_table), kWidths + w for one in host memory. SSD-only experts are chosen first (only the
    // CPU can serve them), then host-memory misses under the PCIe divisor rule; without a host table
    // every miss is in host memory and the choice is the width-ordered one alone.
    static constexpr int kCats      = 2 * kWidths;
    // cpu_plan_body ranks at most kChunks chunks of kThreads jobs: the dispatch's 1,024 experts
    // (moe_dispatch requires at most kDispatchThreads), so every call fits.
    static constexpr int kChunks    = kDispatchThreads / kThreads;
    int take[kCats + 1], first_slot[kCats + 1], skip[kCats + 1];
    int slot_first[offloaded_moe::kMaxCpuJobs];         // a chosen job's first dispatch entry
    int chosen;
    // Each (chunk, warp)'s misses of each category, then their exclusive prefix in (chunk, warp)
    // order; each (chunk, warp)'s host-memory misses; per-warp wide (> max_width) pinned GPU misses
    // for the fused multiplicity planner; a chosen job's width.
    int chunk_misses[kChunks][kWarps][kCats + 1];
    int chunk_host[kChunks][kWarps];
    int warp_wide_jobs[kWarps];
    int warp_wide_cols[kWarps];
    std::int8_t slot_width[offloaded_moe::kMaxCpuJobs];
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
// - the fused route (Named) names each column by its own index (its idle warps published every column
//   before the routing, publish_x_columns); otherwise a call of at most 32 columns compacts x from the one
//   mask word in each thread (compact index = used columns below), so no thread walks the columns, and
//   wider calls compact in one warp scan;
// - one system-scope fence, by thread 0 after the barrier that follows every thread's request and
//   x stores, then the sequence. Fences are cumulative (PTX memory model; the cooperative-groups grid
//   barrier relies on the same pattern): the stores thread 0 has synchronized with at that barrier
//   are ordered before its sequence store at system scope, and the host reads every field only
//   after it sees the sequence and an acquire fence (MissRequest, CpuMissService::serve). No fence
//   follows the sequence store: it orders nothing the host or a later kernel reads (call->pending
//   is read by the CPU wait, a later kernel in stream order), and a strong system-scope store needs
//   no fence to become visible.
// Five barriers at most (four for calls of at most 32 columns), against the serial body's 5 + 3 per
// chunk.
template <bool Named>
__device__ __forceinline__ void cpu_plan_body(const MoeDispatch& dispatch, const MoeExpertSource& source,
                                              const bf16* __restrict__ x, int columns, int top_k, int max_jobs,
                                              std::int32_t* __restrict__ cpu_flags, CpuCall* __restrict__ call,
                                              CpuPlanShared<Named>& sm) {
    constexpr int kWidths = CpuPlanShared<Named>::kWidths;
    constexpr int kCats   = CpuPlanShared<Named>::kCats;
    constexpr int kChunks = CpuPlanShared<Named>::kChunks;
    const auto& channel   = source.cpu;
    const int jobs        = min(*dispatch.job_count, max_jobs);
    const int chunks      = (jobs + kThreads - 1) / kThreads; // at most kChunks (cpu_plan)
    const int max_width   = channel.max_job_columns;
    const int cap = channel.wide_from > 0 && columns >= channel.wide_from ? channel.wide_jobs : channel.max_jobs;
    // The multiplicity planner's PCIe-vs-CPU split (ops/expert_miss_plan.h): runs in
    // place inside this same CTA (fused in route_dispatch_plan_kernel up to kRouteDispatchColumns,
    // or in cpu_plan_kernel for wider decode/verification calls) with no host feeder and no scratch
    // copy whenever the caller wires plan_cost_params.
    const bool mult_plan = source.plan_cost_params != nullptr;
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
            const int expert = dispatch.jobs[j];
            // A streamed record counts as resident: neither staged nor CPU-served.
            if (resident_record(source, expert) == nullptr &&
                (source.prefetched == nullptr || source.prefetched[expert] < 0)) {
                const int first = dispatch.offsets[expert];
                const int count = dispatch.offsets[expert + 1] - first;
                // Tail skip: flagged 2, not a miss.
                bool tail = source.tail_skip_rank > 0 && count <= moe::kMaxColumns;
                for (int c = 0; c < count && tail; ++c) {
                    const int entry = dispatch.entries[first + c];
                    tail = entry < dispatch.shared_first && entry % top_k >= source.tail_skip_rank;
                }
                if (tail) {
                    cpu_flags[j] = 2;
                } else if (mult_plan) {
                    // Live VRAM and pinned-RAM residency come from source.frames and source.host_table.
                    // Categories 1..kWidths: misses outside pinned RAM, CPU first up to max_forced_cpu_jobs.
                    // Categories kWidths+1..2*kWidths: pinned RAM misses, cut by multiplicity at the cost balance.
                    const bool pinned_host = source.host_table == nullptr || source.host_table[expert] != nullptr;
                    const bool fits_cpu    = count <= max_width && moe::route_count(dispatch, expert) <= moe::kMaxColumns;
                    if (pinned_host) {
                        host_miss = true;
                        if (fits_cpu) {
                            cat = kWidths + count;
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
                    cat = count <= max_width && moe::route_count(dispatch, expert) <= moe::kMaxColumns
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
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    const int n                 = sm.chunk_misses[q][w][lane];
                    sm.chunk_misses[q][w][lane] = total;
                    total += n;
                }
            }
        }
        if (mult_plan) {
            // Store per-category totals into sm.take[1..kCats] for lane 0's greedy cost-equalizing split.
            if (lane >= 1 && lane <= kCats) { sm.take[lane] = total; }
            __syncwarp();
            if (lane == 0) {
                const offloaded_moe::MissCostParams cfg = *source.plan_cost_params;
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
                float t_pcie  = static_cast<float>(wide_jobs) * cfg.pcie_expert_us +
                                static_cast<float>(wide_cols) * cfg.gpu_mma_per_col_us;
                float t_cpu   = 0.0F;
                int cpu_used  = 0;
                // Misses outside pinned RAM, up to the divisor plan's cap, pre-load t_cpu.
                const int forced_cap = cfg.max_forced_cpu_jobs != 0
                                           ? min(eff_cap, static_cast<int>(cfg.max_forced_cpu_jobs))
                                           : eff_cap;
                for (int w = 1; w <= kWidths; ++w) {
                    const int cnt  = sm.take[w];
                    const int take = w <= eff_col_cap ? min(cnt, forced_cap - cpu_used) : 0;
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
                int cpu_take[kWidths + 1];
                int pcie_take[kWidths + 1];
                for (int w = 1; w <= kWidths; ++w) {
                    const int cnt  = sm.take[kWidths + w];
                    const int take = w <= eff_col_cap ? min(cnt, eff_cap - cpu_used) : 0;
                    const int stay = cnt - take;
                    cpu_take[w]    = take;
                    pcie_take[w]   = stay;
                    cpu_used += take;
                    t_cpu += static_cast<float>(take) * (cfg.cpu_base_us + static_cast<float>(w) * cfg.cpu_per_col_us);
                    t_pcie += static_cast<float>(stay) * (cfg.pcie_expert_us + static_cast<float>(w) * cfg.gpu_mma_per_col_us);
                }
                for (int w = kWidths; w >= 1; --w) {
                    const float cost_pcie = cfg.pcie_expert_us + static_cast<float>(w) * cfg.gpu_mma_per_col_us;
                    const float cost_cpu  = cfg.cpu_base_us + static_cast<float>(w) * cfg.cpu_per_col_us;
                    while (cpu_take[w] > 0 && t_cpu > t_pcie) {
                        const float cur_max  = fmaxf(t_pcie, t_cpu);
                        const float next_max = fmaxf(t_pcie + cost_pcie, t_cpu - cost_cpu);
                        if (next_max > cur_max) { break; }
                        t_pcie += cost_pcie;
                        t_cpu -= cost_cpu;
                        --cpu_take[w];
                        ++pcie_take[w];
                        --cpu_used;
                    }
                }
                // Assign CPU slots in descending width order (LPT) so workers start wider jobs first.
                int slot = cpu_used;
                for (int w = 1; w <= kWidths; ++w) { slot -= cpu_take[w]; } // == forced CPU count
                for (int w = kWidths; w >= 1; --w) {
                    const int c      = kWidths + w;
                    sm.skip[c]       = pcie_take[w];
                    sm.take[c]       = cpu_take[w];
                    sm.first_slot[c] = slot;
                    slot += cpu_take[w];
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
    plan_barrier<Named>();
    const int chosen = sm.chosen;
    if (chosen == 0) {
        if (threadIdx.x == 0) { call->pending = 0; }
        return;
    }
#pragma unroll
    for (int q = 0; q < kChunks; ++q) {
        const int cat = packed[q] & 0xFF;
        if (q >= chunks || cat == 0) { continue; }
        const int rank = (packed[q] >> 8) + sm.chunk_misses[q][warp][cat];
        const int rel  = rank - sm.skip[cat];
        if (rel < 0 || rel >= sm.take[cat]) { continue; }
        const int j      = q * kThreads + static_cast<int>(threadIdx.x);
        const int expert = dispatch.jobs[j];
        const int first  = dispatch.offsets[expert];
        const int width  = (cat - 1) % kWidths + 1;
        const int slot   = sm.first_slot[cat] + rel;
        cpu_flags[j]                  = 1;
        call->job[slot]               = j;
        channel.request->expert[slot] = expert;
        channel.request->record[slot] =
            source.host_table != nullptr ? reinterpret_cast<std::uint64_t>(source.host_table[expert]) : 0;
        channel.request->ncols[slot]  = width;
        sm.slot_first[slot]           = first;
        sm.slot_width[slot]           = static_cast<std::int8_t>(width);
        for (int c = 0; c < width; ++c) {
            const int column = moe::wide::entry_column(dispatch.entries[first + c], top_k, dispatch.shared_first);
            if constexpr (Named) {
                channel.request->column[slot][c] = column; // the fused route published every column at its index
            } else {
                atomicOr(&sm.used[column / 32], 1U << (column % 32));
            }
        }
    }
    plan_barrier<Named>();
    if (threadIdx.x == 0) {
        channel.request->layer  = channel.layer;
        channel.request->jobs   = chosen;
        channel.request->tiered = source.host_table != nullptr ? 1 : 0;
        channel.request->a8     = a8_route_call(source, columns) ? 1 : 0;
        channel.request->a16    = source.activation == moe::ExpertActivation::kA16 ? 1 : 0;
    }
    const int kVectors = source.shape.hidden * 2 / 16;
    const auto* src    = reinterpret_cast<const int4*>(x);
    auto* dst          = reinterpret_cast<int4*>(channel.x);
    if constexpr (Named) {
        // publish_x_columns ran before the routing.
    } else if (columns <= 32) {
        // One mask word: column t's compact index is the number of used columns below t.
        const unsigned used = sm.used[0];
        for (int i = threadIdx.x; i < chosen * offloaded_moe::kMaxCpuColumns; i += kThreads) {
            const int slot = i / offloaded_moe::kMaxCpuColumns, c = i % offloaded_moe::kMaxCpuColumns;
            if (c < sm.slot_width[slot]) {
                const int t = moe::wide::entry_column(dispatch.entries[sm.slot_first[slot] + c], top_k, dispatch.shared_first);
                channel.request->column[slot][c] = __popc(used & ((1U << t) - 1U));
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
                const int t = moe::wide::entry_column(dispatch.entries[sm.slot_first[slot] + c], top_k, dispatch.shared_first);
                channel.request->column[slot][c] = sm.rank[t / 32] + __popc(sm.used[t / 32] & ((1U << (t % 32)) - 1U));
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
        __threadfence_system(); // cumulative: every thread's request and x stores before the sequence
        // 0 means "nothing published" to the wait (CpuCall::pending): skip it when the counter wraps.
        std::uint32_t sequence = atomicAdd(channel.sequence, 1U) + 1U;
        if (sequence == 0) { sequence = atomicAdd(channel.sequence, 1U) + 1U; }
        *reinterpret_cast<volatile std::uint32_t*>(&channel.request->sequence) = sequence;
        call->pending = static_cast<std::int32_t>(sequence);
    }
}

// The CPU plan of one call.
template <bool Named>
__device__ __forceinline__ void cpu_plan(const MoeDispatch& dispatch, const MoeExpertSource& source,
                                         const bf16* __restrict__ x, int columns, int top_k, int max_jobs,
                                         std::int32_t* __restrict__ cpu_flags, CpuCall* __restrict__ call) {
    static_assert(CpuPlanShared<Named>::kChunks * kThreads >= kDispatchThreads, "a call's jobs fit the plan's chunks");
    __shared__ CpuPlanShared<Named> sm;
    cpu_plan_body<Named>(dispatch, source, x, columns, top_k, max_jobs, cpu_flags, call, sm);
}

__global__ void __launch_bounds__(kThreads)
    cpu_plan_kernel(MoeDispatch dispatch, MoeExpertSource source, const bf16* __restrict__ x, int columns,
                    int top_k, int max_jobs, std::int32_t* __restrict__ cpu_flags, CpuCall* __restrict__ call) {
    pdl::enter(); // launched as a programmatic dependent of the dispatch
    cpu_plan<false>(dispatch, source, x, columns, top_k, max_jobs, cpu_flags, call);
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
            cpu_call->job[s] = j - sm.rank_of[j];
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

// The fused route's x for the CPU channel: every column at its own index (the request names columns
// by their index), by threads [first, first + count) of the CTA.
__device__ __forceinline__ void publish_x_columns(const MoeCpuChannel& channel, const bf16* __restrict__ x, int hidden,
                                                  int columns, int first, int count) {
    const int vectors = hidden * 2 / 16;
    const auto* src   = reinterpret_cast<const int4*>(x);
    auto* dst         = reinterpret_cast<int4*>(channel.x);
    for (int i = static_cast<int>(threadIdx.x) - first; i < columns * vectors; i += count) { dst[i] = src[i]; }
}

// route_dispatch_kernel followed by the CPU plan in the same CTA: after a barrier of the whole CTA
// makes the dispatch visible, its first kThreads threads plan as cpu_plan_kernel does (the same
// results) and the rest exit, so the plan, and the host's start, follow the dispatch with no kernel
// boundary. With `fetch` (a call with a fetch channel), the same threads then make the fetch plan as
// fetch_plan_kernel does. The warps that route no column publish x for the CPU while the others route (a
// call of 32 columns: every thread, after the routing), so the copy, ~4,300 cycles after the plan's
// decision before, overlaps the routing and the request goes out that much sooner (2026-10-29); the
// plan's system fence orders these stores too (every thread passed the barriers before it).
template <bool kMasked>
__global__ void __launch_bounds__(kDispatchThreads)
    route_dispatch_plan_kernel(const float* __restrict__ logits, int experts, int columns, int top_k,
                               bool bf16_logits, bool shared_job, std::int32_t* __restrict__ ids,
                               float* __restrict__ weights,
                               float* __restrict__ shared_gate, MoeDispatch dispatch,
                               std::int32_t* __restrict__ route_log, MoeExpertSource source,
                               const bf16* __restrict__ x, int max_jobs, std::int32_t* __restrict__ cpu_flags,
                               CpuCall* __restrict__ call, FetchCall* __restrict__ fetch, MoeColumnMask mask) {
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
    } else {
        publish_x_columns(source.cpu, x, source.shape.hidden, columns, 32 * columns, kDispatchThreads - 32 * columns);
    }
    __syncthreads();
    if (32 * columns == kDispatchThreads) {
        publish_x_columns(source.cpu, x, source.shape.hidden, columns, 0, kDispatchThreads);
    }
    const int routed_entries = columns * top_k, entries = routed_entries + (shared_job ? columns : 0);
    dispatch_small(i < entries ? (i < routed_entries ? routed[i] : experts) : 0,
                   !kMasked || (i < entries && entry_live<kMasked>(mask, i, routed_entries, top_k)), entries,
                   routed_entries, experts + (shared_job ? 1 : 0), dispatch, route_log, count, cursor, warp_totals);
    __syncthreads();
    if (i >= kThreads) { return; }
    cpu_plan<true>(dispatch, source, x, columns, top_k, max_jobs, cpu_flags, call);
    if (fetch != nullptr) {
        __shared__ FetchPlanShared fetch_sm;
        plan_barrier<true>(); // the CPU plan's flags and job indices, which the fetch plan moves
        fetch_plan_body<true>(dispatch, source, max_jobs, cpu_flags, call, fetch, fetch_sm);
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
                     bf16* __restrict__ outputs) {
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
    }
}

// kWaitCtas (+ kWarmCtas) CTAs: each waiting CTA with jobs to place waits for the host's answer to
// this call's request, then places the outputs of jobs blockIdx.x, blockIdx.x + kWaitCtas, ...; the
// warming CTAs prefetch the source's L2 spans while the host works.
__global__ void __launch_bounds__(kThreads)
    cpu_wait_kernel(MoeDispatch dispatch, MoeExpertSource source, const CpuCall* __restrict__ call, int hidden,
                    bf16* __restrict__ outputs) {
    constexpr int kJobsPerCta = (offloaded_moe::kMaxCpuJobs + kWaitCtas - 1) / kWaitCtas;
    constexpr int kSlots      = kJobsPerCta * offloaded_moe::kMaxCpuColumns;
    __shared__ int entries[kSlots];
    const auto sequence = static_cast<std::uint32_t>(call->pending);
    const int n         = call->jobs;
    if (static_cast<int>(blockIdx.x) >= kWaitCtas) {
        if (sequence != 0) { warm_l2(source.l2_warm, static_cast<int>(blockIdx.x) - kWaitCtas); }
        return;
    }
    if (sequence == 0 || static_cast<int>(blockIdx.x) >= n) { return; }
    __shared__ bool silent;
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
        silent = false;
        while (*done != sequence) {
            const std::uint64_t now = global_ns();
            if (beat != nullptr && *beat != seen) {
                seen  = *beat;
                since = now;
            } else if (now - since > limit) {
                report_error(source, offloaded_moe::kErrorHostSilent);
                silent = true;
                break;
            }
            if (beat != nullptr && now - entered > offloaded_moe::kHostAnswerBoundFactor * limit) {
                report_error(source, offloaded_moe::kErrorHostStalled);
                silent = true;
                break;
            }
            __nanosleep(200);
        }
        if (source.wait_ns != nullptr && blockIdx.x == 0) {
            atomicAdd(source.wait_ns, static_cast<unsigned long long>(global_ns() - entered));
        }
        __threadfence_system();
        if (!silent && blockIdx.x == 0 && source.cpu.status != nullptr) {
            const std::uint32_t status = *reinterpret_cast<const volatile std::uint32_t*>(source.cpu.status);
            if (status != 0) { report_error(source, status); }
        }
    }
    __syncthreads();
    if (silent) { return; }
    // Local job k is job blockIdx.x + k * gridDim.x; local slot k * kMaxCpuColumns + c holds the
    // output entry of its column c (-1: unused), as slot i * kMaxCpuColumns + c of y does for job i.
    for (int s = threadIdx.x; s < kSlots; s += blockDim.x) { entries[s] = -1; }
    __syncthreads();
    const int mine = (n - 1 - static_cast<int>(blockIdx.x)) / kWaitCtas + 1;
    if (threadIdx.x < mine) {
        const int k      = threadIdx.x;
        const int expert = dispatch.jobs[call->job[blockIdx.x + k * kWaitCtas]];
        const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
        for (int c = 0; c < count; ++c) { entries[k * offloaded_moe::kMaxCpuColumns + c] = dispatch.entries[first + c]; }
    }
    __syncthreads();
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
    for (int base = threadIdx.x; base < items; base += kBatch * blockDim.x) {
        int4 loaded[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            const int item = base + b * blockDim.x;
            if (item < items && entries[item / vectors] >= 0) { loaded[b] = __ldcv(y + y_item(item)); }
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            const int item = base + b * blockDim.x;
            if (item >= items) { continue; }
            const int entry = entries[item / vectors];
            if (entry >= 0) { out[static_cast<std::size_t>(entry) * vectors + item % vectors] = loaded[b]; }
        }
    }
}

// --------------------------------------------------------------------------------------- combine

// A wider call than a grid's rows (a 122B prefill pass of 94K columns) gives each row of blocks
// several columns, each computed as alone (core/grid_rows.h).
template <bool kMasked>
__global__ void combine_kernel(const bf16* __restrict__ outputs, const float* __restrict__ weights,
                               const float* __restrict__ shared_gate, const bf16* __restrict__ shared,
                               int hidden, int top_k, int columns, bf16* __restrict__ y, MoeColumnMask mask) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) { return; }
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
            sum += weights[static_cast<std::size_t>(t) * top_k + k] *
                   __bfloat162float(outputs[(static_cast<std::size_t>(t) * top_k + k) * hidden + d]);
        }
        sum += shared_gate[t] * __bfloat162float(shared[static_cast<std::size_t>(t) * hidden + d]);
        y[static_cast<std::size_t>(t) * hidden + d] = __float2bfloat16_rn(sum);
    }
}

// combine_kernel's y, kept in a register, injected into the residual streams as
// hyper_connection_inject does: residual[s*H+d,t] = bf16(residual + inject[s,t] * y[d,t]). A column's loads (its
// experts' outputs and weights, the shared expert, the injects and the residual streams) all issue before the sums use
// any, one L2 round trip rather than one per batch the compiler formed from a runtime-length loop (candidates TM-08,
// ninferpro 4dd57a0d9a); the sums keep their order, so the bits are those of moe_combine + hyper_connection_inject.
constexpr int kCombineInjectMaxTopK = 16, kCombineInjectMaxStreams = 4;
__global__ void combine_inject_kernel(const bf16* __restrict__ outputs, const float* __restrict__ weights,
                                      const float* __restrict__ shared_gate, const bf16* __restrict__ shared,
                                      const float* __restrict__ inject, int hidden, int top_k, int streams,
                                      int columns, bf16* __restrict__ residual) {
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
        const float own  = __bfloat162float(shared[static_cast<std::size_t>(t) * hidden + d]);
        float a[kCombineInjectMaxStreams], r[kCombineInjectMaxStreams];
#pragma unroll
        for (int s = 0; s < kCombineInjectMaxStreams; ++s) {
            if (s < streams) {
                a[s] = inject[static_cast<std::size_t>(t) * streams + s];
                r[s] = __bfloat162float(residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d]);
            }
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
        moe_route(logits, top_k, routing, stream, precision);
        moe_dispatch(routing, experts, dispatch, route_log, stream, shared_job);
        return;
    }
    require(experts + (shared_job ? 1 : 0) <= kDispatchThreads, "dispatch supports up to 1024 experts");
    dispatch.shared_first = shared_job ? columns * top_k : 0x7FFFFFFF;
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

bool cpu_served(const Tensor& x, const MoeExpertSource& source) {
    return source.cpu.max_jobs > 0 && x.ne[1] <= source.cpu.max_columns;
}

void require_cpu_channel(const Tensor& x, const MoeExpertSource& source) {
    require(source.cpu.request != nullptr && source.cpu.x != nullptr && source.cpu.y != nullptr &&
                source.cpu.done != nullptr && source.cpu.sequence != nullptr &&
                source.cpu.max_jobs <= offloaded_moe::kMaxCpuJobs && source.cpu.wide_jobs >= 0 &&
                source.cpu.wide_jobs <= offloaded_moe::kMaxCpuJobs &&
                source.cpu.max_columns <= offloaded_moe::kMaxCpuWideCallColumns && source.cpu.max_job_columns >= 1 &&
                source.cpu.max_job_columns <= offloaded_moe::kMaxCpuColumns &&
                reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(source.cpu.x) % 16 == 0,
            "CPU channel is incomplete");
    // A CPU-served W4A16 miss must take the GPU narrow route's arithmetic, or its output would depend
    // on placement. A service set up for the 8-bit route computes exactly for calls off it (MissRequest::a8 clear:
    // a decode call where --a8-activations applies to prompt calls alone).
    require(source.activation != offloaded_moe::ExpertActivation::kA16 || source.cpu.narrow_a16 == source.narrow_a16 ||
                (source.cpu.narrow_a16 == offloaded_moe::NarrowA16::kA8 &&
                 source.narrow_a16 == offloaded_moe::NarrowA16::kExact),
            "CPU channel computes another W4A16 narrow arithmetic than the call");
    require(!ggml_bank(source) || (source.cpu.ggml_a8 != 0) == source.ggml.a8,
            "CPU channel computes another GGUF activation route than the call (--a8-activations)");
    require(source.cpu.shape == source.shape, "CPU channel computes another expert geometry than the call");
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
    return (layout.x_acts != nullptr && !nvfp4_a8) || ggml_bank(source) || nvfp4_a8 || nvfp4_a8_wide_call(source, columns) ||
           a16_nmma_call(source, columns, layout) || (a4_nmma_call(source, columns, layout) && layout.job_ctas != nullptr);
}

void prepare_x(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
               const moe::wide::ExpertsWorkspace& layout, cudaStream_t stream) {
    const int columns        = static_cast<int>(x.ne[1]);
    const bool nvfp4_a8      = nvfp4_a8_call(source, columns);
    const bool nvfp4_a8_wide = nvfp4_a8_wide_call(source, columns);
    if (layout.x_acts != nullptr && !nvfp4_a8) { launch_ring_prepare(x, layout, static_cast<int>(max_jobs), stream); }
    if (ggml_bank(source) && a8_call(source, columns)) {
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
    } else if (a4_nmma_call(source, columns, layout) && layout.job_ctas != nullptr) {
        // The tensor-core narrow kernels' gate/up CTA counts (ZK-04).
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
    require(experts + (shared_job ? 1 : 0) <= kDispatchThreads, "dispatch supports up to 1024 experts");
    dispatch.shared_first = shared_job ? columns * top_k : 0x7FFFFFFF;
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
    const bool masked       = masked_call(routing.mask, columns, shared_job);
    std::int32_t* cpu_flags = nullptr;
    CpuCall* cpu_call       = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    FetchCall* fetch        = nullptr;
    if (fetch_served(source)) {
        require_fetch_channel(source, max_jobs);
        fetch = fetch_call_of(workspace, x, source, max_jobs, outputs.ne[1]);
    }
    CUDA_CHECK(pdl::launch_consumer({dim3(1), dim3(kDispatchThreads), 0, stream},
                                    masked ? route_dispatch_plan_kernel<true> : route_dispatch_plan_kernel<false>,
                                    static_cast<const float*>(logits.data), experts, columns, static_cast<int>(top_k),
                                    precision == RouterLogits::kBf16, shared_job,
                                    static_cast<std::int32_t*>(routing.ids.data),
                                    static_cast<float*>(routing.weights.data),
                                    static_cast<float*>(routing.shared_gate.data), dispatch, route_log,
                                    source, static_cast<const bf16*>(x.data),
                                    static_cast<int>(max_jobs), cpu_flags, cpu_call, fetch, routing.mask));
    return true;
}

void moe_experts_cpu_wait(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                          std::int32_t max_jobs, void* workspace, Tensor& outputs, cudaStream_t stream) {
    if (forked(source, max_jobs, x.ne[1])) { CUDA_CHECK(cudaStreamWaitEvent(stream, source.fork_events[1], 0)); }
    if (!cpu_served(x, source)) { return; }
    std::int32_t* cpu_flags = nullptr;
    CpuCall* call    = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    if (source.tail_skip_rank > 0) {
        tail_zero_kernel<<<kWaitCtas, kThreads, 0, stream>>>(dispatch, static_cast<int>(max_jobs), cpu_flags,
                                                             source.shape.hidden, static_cast<bf16*>(outputs.data));
        check_launch("tail zero");
    }
    bool warm        = false;
    for (int i = 0; i < MoeL2Warm::kSpans; ++i) {
        require(source.l2_warm.bytes[i] == 0 || reinterpret_cast<std::uintptr_t>(source.l2_warm.ptr[i]) % 16 == 0,
                "experts L2 warm spans must be 16-byte aligned");
        warm = warm || source.l2_warm.bytes[i] >= 16;
    }
    const int ctas = kWaitCtas + (warm ? kWarmCtas : 0);
    cpu_wait_kernel<<<ctas, kThreads, 0, stream>>>(dispatch, source, call, source.shape.hidden,
                                                   static_cast<bf16*>(outputs.data));
    check_launch("cpu wait");
}

bool moe_routes_by_width(const MoeExpertSource& source, std::int32_t columns) {
    MoeExpertSource own = source;
    own.route_columns   = 0; // the predicates below read `columns` itself
    if (columns <= moe::kMaxColumns || own.wide_a16 == moe::WideA16::kLossless) { return false; } // no wide job
    if (own.wide_a16 == moe::WideA16::kBf16) { return false; } // one arithmetic for every job at every width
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

void moe_experts(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                 std::int32_t top_k, std::int32_t max_jobs, void* workspace, Tensor& outputs,
                 cudaStream_t stream, bool wait_for_cpu, bool cpu_planned, bool x_prepared) {
    require(contiguous(x, DType::BF16) && contiguous(outputs, DType::BF16), "experts need BF16 x and outputs");
    const bool ggml = ggml_bank(source);
    const bool fp8  = source.ggml.gate_up_format == QType::FP8_E4M3FN_B128;
    require(moe::wide::shape_supported(source.shape, source.activation, source.wide_a16, ggml && !fp8, fp8),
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
    require(!ggml || (source.activation == moe::ExpertActivation::kA16 && source.ggml.record_bytes % 16 == 0 &&
                      source.ggml.gate_row_bytes > 0 && source.ggml.down_row_bytes > 0),
            "a ggml bank takes the A16 workspace");
    require(!source.ggml.a8 || (ggml && source.ggml.gate_up_format != QType::FP8_E4M3FN_B128 &&
                                source.wide_a16 != moe::WideA16::kLossless),
            "the 8-bit activation route (--a8-activations) takes GGUF banks off the lossless route");
    // The 8-bit wide route (WideA16::kA8) keeps a wide call on 8-bit activations: its narrow jobs take the bank's
    // 8-bit narrow kernels (and its CPU-served misses the CPU route's 8-bit functions), so it needs them. A block-FP8
    // bank has none: its narrow jobs and CPU-served misses stay exact (fp8_expert_a8.cuh).
    require(source.wide_a16 != moe::WideA16::kA8 ||
                (source.activation == moe::ExpertActivation::kA16 &&
                 (fp8 || (ggml ? source.ggml.a8 : source.narrow_a16 == moe::NarrowA16::kA8))),
            "experts: the 8-bit wide route (WideA16::kA8) needs the bank's 8-bit narrow route (MoeGgmlBank::a8 or "
            "NarrowA16::kA8)");
    require(source.wide_a16 != moe::WideA16::kFp8Pair || (fp8 && source.activation == moe::ExpertActivation::kA16),
            "experts: the two-term MXFP8 wide route (WideA16::kFp8Pair, expert-fp8-pair) takes block-FP8 banks");
    require(source.host_csf == nullptr ||
                (!ggml && source.host_table == nullptr && source.host_records != nullptr && source.staging_slots > 0 &&
                 source.fetch.request == nullptr && moe::registered_shape(source.shape)),
            "experts: CSF host records need an NVFP4 bank's pinned records, staging and no fetch channel");
    require(source.host_csf_pitch == 0 ||
                (!ggml && source.host_table != nullptr && source.host_csf == nullptr && source.staging_slots > 0 &&
                 moe::registered_shape(source.shape) && source.host_csf_pitch >= moe::wide::nvfp4_record_bytes(source.shape)),
            "experts: the SSD tier's CSF slots need an NVFP4 bank's host table and staging");
    require(source.landing_slots >= 0 && source.landing_slots <= offloaded_moe::kMaxLandingSlots &&
                (source.landing_slots == 0 || (source.landing != nullptr && source.landed != nullptr)),
            "experts landing is incomplete");
    require(source.prefetched == nullptr || source.prefetch_base != nullptr, "experts prefetch table without its base");
    auto layout        = moe::wide::carve_experts_workspace(workspace, source.shape, max_jobs, outputs.ne[1], x.ne[1],
                                                            source.activation, source.wide_a16);
    auto** job_records = layout.job_records;
    std::int32_t* cpu_flags = nullptr;
    CpuCall* cpu_call       = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    const bool cpu          = cpu_served(x, source);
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
    if (source.wide_a16 == moe::WideA16::kLossless) {
        require(!cpu && source.landing_slots == 0, "the lossless route computes every expert on the GPU, in serial passes");
        lossless_experts(x, dispatch, source, top_k, max_jobs, layout, fetch, outputs, stream);
        return;
    }
    if (source.wide_a16 == moe::WideA16::kBf16) {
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
    if (!x_prepared) { prepare_x(x, source, max_jobs, layout, stream); }
    const int route_columns = moe::route_width(source, static_cast<int>(x.ne[1]));
    if (ggml && !a8_call(source, static_cast<int>(x.ne[1])) &&
        (fp8 ? fp8_wide_call(source, static_cast<int>(x.ne[1])) : route_columns > moe::kMaxColumns)) {
        launch_plan_ggml(dispatch, max_jobs, layout, stream);
    }
    // Passes of at most staging_slots jobs (one pass covering every job without staging, or with one_pass).
    const int pass_jobs = source.staging_slots > 0
                              ? std::min(source.one_pass ? static_cast<int>(max_jobs) : source.staging_slots, kMaxPassJobs)
                              : max_jobs;
    // An overlapped pass stages into the kernel's per-pass shared lists too: at most kMaxPassJobs jobs.
    const int half      = std::min(source.staging_slots / 2, kMaxPassJobs);
    // In a call of more than eight columns, experts with more than eight take the wide route, pass
    // by pass once each pass's records are resolved; it is planned and x quantized before the passes.
    const bool use_wide = !ggml && !nvfp4_a8 && route_columns > moe::kMaxColumns && !forked(source, max_jobs, x.ne[1]);
    // The staging overlap is not combined with the wide route: in the Program, overlapped calls with
    // wide experts gave run-to-run differences (prefix-cache exactness failures, varying greedy ids;
    // design §19.3.8, "F1 nondeterminism") that serial passes do not; the cause is not identified.
    const bool overlap  = source.overlap_stream != nullptr && half > 0 && max_jobs > half && !use_wide;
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
            MoeExpertSource buffer = source;
            buffer.staging_base    = source.staging_base + static_cast<std::uint64_t>(b) * half * frame_pitch(source);
            buffer.staging_slots   = half;
            buffer.landing         = nullptr; // landing is for forked calls only
            buffer.landing_slots   = 0;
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
        if (wait_for_cpu) { moe_experts_cpu_wait(x, dispatch, source, max_jobs, workspace, outputs, stream); }
        return;
    }
    const bool fork = forked(source, max_jobs, x.ne[1]);
    if (source.fork_stream != nullptr && source.staging_slots > 0 && x.ne[1] <= kForkCountColumns &&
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
            if (wait_for_cpu) { moe_experts_cpu_wait(x, dispatch, source, max_jobs, workspace, outputs, stream); }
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
        if (wait_for_cpu) { moe_experts_cpu_wait(x, dispatch, source, max_jobs, workspace, outputs, stream); }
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
    MoeExpertSource unlanded = source; // landing is for forked calls only
    unlanded.landing         = nullptr;
    unlanded.landing_slots   = 0;
    // An NVFP4 bank's call whose every job is narrow and every record readable where it is (resident experts read in
    // place: no staging, CPU jobs, fetch channel, host table or prefetch): the passes resolve each record themselves
    // (PassPhase::InPlace, the pointer the stage kernel would have stored), so the stage kernel and its step in the
    // chain go. Only the NVFP4 narrow kernels resolve records through pass_record (the GGUF, block-FP8 and wide
    // kernels read job_records). Qwen4-35B-A3B plain decode spent 4.8-5.1 us a layer in it; without it one request's
    // plain decode took 15.33-15.36 s against 15.64 (16 x (512 + 256), Dense8, INT8 KV, RTX 5090, 2026-12-04).
    const bool in_place = !ggml && source.ggml.gate_up_format == QType::NVFP4_MUL && route_columns <= moe::kMaxColumns &&
                          !use_wide && !cpu && fetch == nullptr && source.staging_slots == 0 &&
                          source.host_table == nullptr && source.prefetched == nullptr && source.host_records != nullptr;
    const PassPhase in_place_phase = source.frame_base == nullptr ? PassPhase::InPlaceFrameless : PassPhase::InPlace;
    for (int base = 0; base < max_jobs; base += pass_jobs) {
        const int jobs = std::min(pass_jobs, max_jobs - base);
        if (!in_place) {
            CUDA_CHECK(pdl::launch_consumer({dim3(source.staging_slots > 0 ? kStageCtas : 1), dim3(kThreads), 0, stream},
                                            stage_kernel, dispatch, unlanded, base, jobs, flags, job_records, fetch,
                                            StageBytes{}));
        }
        if (!wide || !wide->all_jobs) {
            launch_pass(x.ne[1], static_cast<const bf16*>(x.data), dispatch, source, top_k, job_records, flags, base,
                        jobs, layout, outputs.ne[1], static_cast<bf16*>(outputs.data), stream,
                        in_place ? in_place_phase : PassPhase::All);
        }
        if (wide) { moe::wide::run_pass(*wide, base / pass_jobs, stream); }
    }
    if (wait_for_cpu) { moe_experts_cpu_wait(x, dispatch, source, max_jobs, workspace, outputs, stream); }
}

std::int32_t moe_narrow_call_columns(QType gate_up_format, offloaded_moe::WideA16 wide_a16) noexcept {
    return gate_up_format == QType::FP8_E4M3FN_B128 && !offloaded_moe::wide::fp8_a8_route(wide_a16)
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

std::size_t lossless_experts_bytes(const ExpertShape& shape, std::int32_t max_jobs, std::int32_t entries) {
    return carve_lossless(nullptr, shape, max_jobs, entries).bytes;
}

} // namespace offloaded_moe::wide

void moe_combine(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared, Tensor& y,
                 cudaStream_t stream) {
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
    if (masked) {
        combine_kernel<true><<<grid, kThreads, 0, stream>>>(routed_out, weights, gate, shared_out, hidden, top_k, columns,
                                                            static_cast<bf16*>(y.data), routing.mask);
    } else {
        combine_kernel<false><<<grid, kThreads, 0, stream>>>(routed_out, weights, gate, shared_out, hidden, top_k,
                                                             columns, static_cast<bf16*>(y.data), routing.mask);
    }
    check_launch("combine");
}

void moe_combine_inject(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared,
                        const Tensor& inject, Tensor& residual, cudaStream_t stream) {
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
    CUDA_CHECK(pdl::launch_consumer({dim3((hidden + kThreads - 1) / kThreads, grid_rows(columns)),
                                     dim3(kThreads), 0, stream},
                                    combine_inject_kernel, static_cast<const bf16*>(outputs.data),
                                    static_cast<const float*>(routing.weights.data),
                                    static_cast<const float*>(routing.shared_gate.data),
                                    static_cast<const bf16*>(shared.data), static_cast<const float*>(inject.data),
                                    hidden, top_k, streams, columns, static_cast<bf16*>(residual.data)));
}

} // namespace infernix::ops
