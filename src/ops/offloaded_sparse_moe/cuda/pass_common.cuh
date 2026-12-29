#pragma once

// The front every GPU unit of offloaded_sparse_moe shares (passes.h lists them): the Op's geometry, the record,
// stage and pass helpers the pass kernels use, the call bookkeeping and its waits, and the route predicates that
// moe_layer.cu's planning and the units both read. Internal linkage, as when the units were one: each unit compiles
// its own copy of the device helpers into its kernels.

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
#include "ops/expert_lora/expert_lora.cuh"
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
#include "ops/offloaded_sparse_moe/cuda/passes.h"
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

using moe_pass::PassPart;
using moe_pass::PassPhase;
using moe_pass::with_expert_lora;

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

inline void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("offloaded_sparse_moe: ") + message); }
}

inline void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("offloaded_sparse_moe ") + what + ": " +
                                 cudaGetErrorString(error));
    }
}

inline bool contiguous(const Tensor& t, DType dtype) {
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

// An MXFP4 bank (Mistral 5; MoeGgmlBank): one of the ggml_bank kinds by record, with routes of its own (narrow_mxfp4.cuh),
// so every branch that serves GGUF or block-FP8 banks tests this first.
__host__ __device__ __forceinline__ bool mxfp4_bank(const MoeExpertSource& source) {
    return source.ggml.gate_up_format == QType::MXFP4_E2M1_G32_E8M0;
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
// gate/up units), a GGUF record's down rows (after its gate and up rows, to the record's end), a
// block-FP8 record's down rows (before the tile scales, which its gate/up pass reads too) and an MXFP4
// record's down matrix (after its up matrix, to the record's end), and the bytes a
// stage copies of the whole record (record_copy_bytes). Nullopt when they are not on 16-byte boundaries
// (no split).
struct DownBytes {
    int begin, end, record;
};

inline std::optional<DownBytes> record_down_bytes(const MoeExpertSource& source) {
    const auto hidden = static_cast<std::int64_t>(source.shape.hidden);
    const auto inter  = static_cast<std::int64_t>(source.shape.intermediate);
    std::int64_t begin = 0, end = 0, record = 0;
    if (mxfp4_bank(source)) {
        begin  = static_cast<std::int64_t>(moe::mxfp4_up_bytes(source.shape));
        record = static_cast<std::int64_t>(source.ggml.record_bytes);
        end    = record;
    } else if (source.ggml.gate_up_format == QType::FP8_E4M3FN_B128) {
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


// A non-resident expert's host record (MoeExpertSource::host_table, else the pinned bank).
__device__ __forceinline__ const std::uint8_t* host_record(const MoeExpertSource& source, int expert) {
    return source.host_table != nullptr ? source.host_table[expert]
                                        : source.host_records + static_cast<std::uint64_t>(expert) * source.record_stride;
}

// The widest call whose every job takes the narrow kernels (moe_narrow_call_columns).
[[nodiscard]] inline int narrow_call_columns(const MoeExpertSource& source) {
    return moe_narrow_call_columns(source.ggml.gate_up_format, source.wide_a16);
}

// Whether a block-FP8 bank's call runs its jobs on BF16 tensor cores (NarrowA16::kBf16, narrow_b16_fp8.cuh), one arithmetic at every width
// the route takes: every job of it, so no wide tiles. The misses that the CPU computes stay exact.
inline constexpr int kFp8B16Columns = 16;
inline bool fp8_b16_call(const MoeExpertSource& source, int columns) {
    return source.narrow_a16 == moe::NarrowA16::kBf16 && source.activation == moe::ExpertActivation::kA16 &&
           source.ggml.gate_up_format == QType::FP8_E4M3FN_B128 && source.wide_a16 == moe::WideA16::kExact &&
           source.shape == moe::kQwen4_35BShape && source.shared_record == nullptr &&
           moe::route_width(source, columns) <= kFp8B16Columns;
}

// Such a call whose passes read every record where it lies (MoeExpertSource::misses_in_place): a frame, or for a miss that the CPU leaves to
// the GPU its host record, over the link. It stages nothing and forks nothing. A call with a fetch channel (an expert may be on the SSD
// alone) or streamed records stages them.
inline bool fp8_b16_in_place(const MoeExpertSource& source, int columns) {
    return source.misses_in_place && fp8_b16_call(source, columns) && source.fetch.request == nullptr && source.prefetched == nullptr;
}

// Such a call whose jobs' lines (kScaledLineVectors a job, in the workspace's unused x rows) and cleared counts come from the kernel that
// routes and plans it (route_dispatch_plan_kernel<.., true>): a line holds eight entries.
inline bool fp8_b16_lined(const MoeExpertSource& source, int columns, int max_jobs) {
    return fp8_b16_in_place(source, columns) && columns <= 8 && max_jobs <= kThreads;
}

// A call takes the fork route when it has a fork stream, fits one staging pass and is narrow (every job on the
// narrow kernels, narrow_call_columns); moe_experts and moe_experts_cpu_wait decide it identically.
inline bool forked(const MoeExpertSource& source, std::int32_t max_jobs, std::int32_t columns) {
    // The BF16 prompt route runs its own serial passes (moe_experts).
    return source.fork_stream != nullptr && source.staging_slots > 0 && source.wide_a16 != moe::WideA16::kBf16 &&
           source.wide_a16 != moe::WideA16::kBf16Wide &&
           !fp8_b16_in_place(source, columns) && max_jobs <= std::min(source.staging_slots, 512) && moe::route_width(source, columns) <= narrow_call_columns(source);
}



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

// Job lines (MoeDispatch::job_lines): what a narrow pass of at most kJobLineColumns columns reads of a job, in one load. The
// tables take three that depend on each other, and beside a stream of weights such a trip costs 2 to 3 us (Mistral 5 Nano's
// decode, timelines of 2026-12-22: 5 trips at the start of every tile of an up pass). latent_front writes them.
//   line 0:                the call's jobs, and how many of them have a frame
//   lines 1 .. M:          the jobs in order (M: the call's max_jobs)
//   lines M + 1 .. 2 M:    the jobs with a frame from the first line on, the others from the last one back, so that a pass over
//                          either kind numbers its own jobs alone
// A line: the expert's frame or -1; its first entry | its entries << 16; the column of entry k in bits 4 k; the expert | the job << 16.
constexpr int kJobLineColumns = 8;

__device__ __forceinline__ uint4 job_line(int frame, int first, int count, std::uint32_t columns, int expert, int job) {
    return make_uint4(static_cast<unsigned>(frame), static_cast<unsigned>(first) | static_cast<unsigned>(count) << 16, columns,
                      static_cast<unsigned>(expert) | static_cast<unsigned>(job) << 16);
}

// The 16-bit NVFP4 passes' job lines (moe_front.cuh), kScaledLineVectors a job, 64 bytes on a 64-byte boundary:
//   the record's address (null: no such job), first entry | entries << 16, the expert; the entries, 16 bits each; alpha_gate, alpha_up,
//   alpha_down; unused
constexpr int kScaledLineVectors = 4;

__device__ __forceinline__ void store_scaled_line(uint4* lines, int job, const std::uint8_t* record, int expert, int first, int count,
                                                  std::uint64_t low, std::uint64_t high, const moe::ExpertScales& scales) {
    static_assert(kJobLineColumns == 8, "two 64-bit words hold the entries");
    const auto at = reinterpret_cast<std::uint64_t>(record);
    uint4* to     = lines + kScaledLineVectors * job;
    to[0] = make_uint4(static_cast<unsigned>(at), static_cast<unsigned>(at >> 32), static_cast<unsigned>(first) | static_cast<unsigned>(count) << 16,
                       static_cast<unsigned>(expert));
    to[1] = make_uint4(static_cast<unsigned>(low), static_cast<unsigned>(low >> 32), static_cast<unsigned>(high), static_cast<unsigned>(high >> 32));
    to[2] = make_uint4(__float_as_uint(scales.alpha_gate), __float_as_uint(scales.alpha_up), __float_as_uint(scales.alpha_down), 0U);
}

// A job's expert and its entries [first, first + count): an expert's whole run, or its part of a split dispatch
// (MoeDispatch::split_columns). `whole` is false for a part, whose route is the narrow one whatever its expert's count.
struct JobEntries {
    int expert, first, count;
    bool whole;
};
__device__ __forceinline__ JobEntries job_entries(const MoeDispatch& dispatch, int job) {
    const int word   = dispatch.jobs[job];
    const int expert = word & 0xFFFF;
    JobEntries out{expert, dispatch.offsets[expert], 0, dispatch.split_columns == 0};
    out.count = dispatch.offsets[expert + 1] - out.first;
    if (!out.whole) {
        const int skip = (word >> 16) * dispatch.split_columns;
        out.first += skip;
        out.count = min(out.count - skip, static_cast<int>(dispatch.split_columns));
    }
    return out;
}

// What a block of a 16-bit NVFP4 narrow pass reads of its job, from the job lines (one trip) or the dispatch's tables (four that depend
// on each other). No record: nothing to compute (no such job, a CPU or wide job, or one of another pass).
struct PassJob {
    const std::uint8_t* record = nullptr;
    int expert = 0, first = 0, count = 0;
    float alpha_gate = 0.0F, alpha_up = 0.0F, alpha_down = 0.0F;
    const std::int32_t* table = nullptr;       // the entries, or null:
    std::uint64_t low = 0, high = 0;           // entries 0 to 3 and 4 to 7, 16 bits each
    __device__ __forceinline__ int entry(int c) const {
        return table != nullptr ? table[first + c] : static_cast<int>(((c < 4 ? low : high) >> (16 * (c & 3))) & 0xFFFFU);
    }
};

// Args: RowsArgs or Nmma16Args. `line` is shared memory of the block. All blocks of a grid read their lines at once, dozens of them the same
// one, and an L2 slice answers a request a cycle: so one warp asks for a block's line, whole (another grid wrote it: not from L1).
template <class Args>
__device__ __forceinline__ PassJob pass_job(const Args& a, int job, uint4 (&line)[kScaledLineVectors]) {
    PassJob out;
    const MoeDispatch& dispatch = a.dispatch;
    if (dispatch.job_lines != nullptr) {
        const int t = static_cast<int>(threadIdx.x);
        if (t < kScaledLineVectors) { line[t] = __ldcg(reinterpret_cast<const uint4*>(dispatch.job_lines) + kScaledLineVectors * job + t); }
        __syncthreads();
        const uint4 v0 = line[0], v1 = line[1], v2 = line[2];
        out.record     = reinterpret_cast<const std::uint8_t*>(static_cast<std::uint64_t>(v0.x) | static_cast<std::uint64_t>(v0.y) << 32);
        out.expert     = static_cast<int>(v0.w);
        out.first      = static_cast<int>(v0.z & 0xFFFFU);
        out.count      = static_cast<int>(v0.z >> 16);
        out.low        = static_cast<std::uint64_t>(v1.x) | static_cast<std::uint64_t>(v1.y) << 32;
        out.high       = static_cast<std::uint64_t>(v1.z) | static_cast<std::uint64_t>(v1.w) << 32;
        out.alpha_gate = __uint_as_float(v2.x);
        out.alpha_up   = __uint_as_float(v2.y);
        out.alpha_down = __uint_as_float(v2.z);
        return out;
    }
    if (job >= *dispatch.job_count || (a.cpu_flags != nullptr && a.cpu_flags[job] != 0)) { return out; }
    const JobEntries entries       = job_entries(dispatch, job);
    const std::uint8_t* record     = pass_record(a.phase, a.source, entries.expert, a.job_records, job);
    if (record == nullptr) { return out; }
    const moe::ExpertScales scales = a.source.scales[entries.expert];
    if (entries.whole && moe::wide_route(moe::route_count(dispatch, entries.expert), scales)) { return out; }
    out.record     = record;
    out.expert     = entries.expert;
    out.first      = entries.first;
    out.count      = entries.count;
    out.table      = dispatch.entries;
    out.alpha_gate = scales.alpha_gate;
    out.alpha_up   = scales.alpha_up;
    out.alpha_down = scales.alpha_down;
    return out;
}

// ------------------------------------------------------------ call bookkeeping, fetch channel

// Device bookkeeping of a call's CPU jobs, in the caller's workspace.
struct CpuCall {
    std::int32_t pending; // the published sequence, 0 when nothing was published
    std::int32_t jobs;
    std::int32_t job[offloaded_moe::kMaxCpuJobs]; // | which kMaxCpuColumns of its entries << kCpuPartShift
};
constexpr int kCpuPartShift = 24;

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

// A front kernel's word (MoeDispatch::lines_ready: latent_front's) once its planner and its `columns` encoders are
// through; 0, with kErrorDownStalled in the call's error word, when the bound passes first.
__device__ __forceinline__ std::uint32_t wait_front(const MoeDispatch& dispatch, const MoeExpertSource& source, int columns) {
    const auto parts = static_cast<std::uint32_t>(columns) + 1U;
    std::uint32_t v  = load_acquire_gpu(dispatch.lines_ready);
    if ((v & 0xFFU) == parts) { return v; }
    const std::uint64_t entered = global_ns();
    for (;;) {
        __nanosleep(64);
        v = load_acquire_gpu(dispatch.lines_ready);
        if ((v & 0xFFU) == parts) { return v; }
        if (global_ns() - entered > source.down_ready_timeout_ns) {
            report_error(source, moe::kErrorDownStalled);
            return 0U;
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
__device__ inline void poll_fetch(const MoeExpertSource& source, FetchCall* call) {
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
__device__ inline const std::uint8_t* fetch_wait(const MoeExpertSource& source, FetchCall* call, int f) {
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

constexpr int kStageCtas  = 16;    // with 16 KiB chunks, a 256 KiB window of host reads in flight
constexpr int kStageChunk = 16384;
constexpr int kMaxPassJobs = 512;

// ------------------------------------------------------------ routes the planning and the units share

// Whether a call's W4A16 jobs take these kernels (moe_experts' prepare and launch_pass decide it identically).
inline bool a16_nmma_call(const MoeExpertSource& source, int columns, const moe::wide::ExpertsWorkspace& layout) {
    return source.activation == moe::ExpertActivation::kA16 && !ggml_bank(source) &&
           source.narrow_a16 == moe::NarrowA16::kExact && source.wide_a16 != moe::WideA16::kLossless &&
           source.wide_a16 != moe::WideA16::kA8 && moe::nmma_shape(source.shape) &&
           moe::wide::a16_nmma_columns(columns) && layout.x_limbs != nullptr && layout.job_ctas != nullptr &&
           layout.x_acts == nullptr;
}

// The narrow 16-bit passes' weights leave L2 before anything else (l2_weight_policy): nothing reads an expert twice in a round, and the
// dense weights brought ahead of their projections (ops::l2_prefetch) stay.
constexpr bool kExpertsLeaveL2 = true;

// Whether a call's jobs run on BF16 tensor cores (NarrowA16::kBf16, narrow_b16_mma.cuh), one arithmetic at every width the route takes.
inline bool b16_narrow_call(const MoeExpertSource& source, const moe::wide::ExpertsWorkspace& layout) {
    return source.narrow_a16 == moe::NarrowA16::kBf16 && source.activation == moe::ExpertActivation::kA16 && !ggml_bank(source) &&
           source.wide_a16 == moe::WideA16::kExact && source.shape == moe::kQwen4_35BShape && layout.job_ctas != nullptr &&
           layout.h_rows != nullptr && layout.x_acts == nullptr;
}

// Calls of at most this many columns take these kernels. Op bench, the call as the engine replays it (a CUDA graph,
// cold L2, every record in frames), against the tensor-core kernels, same hashes: T = 1 28.1 -> 21.6 us, 2 44.5 ->
// 36.9, 3 52.9 -> 50.8; level from 4 (64.9 / 65.0, 5 74.8 / 75.1, 6 90.3 / 91.6, 8 108.3 / 107.9) where both stream
// at the bytes' floor (1.59 TB/s here). Design §19.3.52.
constexpr int kA16RowsMaxColumns = 3;

// Whether a call's W4A16 jobs take these kernels (moe_experts' prepare and launch_pass decide it identically). Their x
// rows are the workspace's x limb rows as A16Act blocks, so a call with jobs on the exact wide route (a trimmed call on
// a wider call's routes, moe::route_width), which reads those rows as its limbs, keeps the tensor-core kernels: their
// prepare writes the wide route's limbs, and their outputs are these kernels' bits. The product never builds that
// call (Qwen4 sets a reference width only where ops::moe_routes_by_width holds, never on a bank whose narrow and
// wide routes are both exact; only the op tests set one there): the check keeps the Op correct for any reference width.
inline bool a16_rows_call(const MoeExpertSource& source, int columns, const moe::wide::ExpertsWorkspace& layout) {
    return columns <= kA16RowsMaxColumns && a16_nmma_call(source, columns, layout) &&
           !(source.wide_a16 == moe::WideA16::kExact && moe::route_width(source, columns) > moe::kMaxColumns);
}

// Whether a call's W4A4 jobs take these kernels (launch_pass decides it): calls of at most kMaxColumns columns, which
// have no wide jobs. (Wider calls' narrow jobs here instead of on the one-column kernels: op -12 to -44 %, but
// FP4-Local's prefill measured 0.2-1.0 % slower at pp1024 and pp4096 in two of three blocks and level in the third,
// 2026-11-02.) One-column calls stay here although the one-column kernels are a little faster alone (2026-12-03,
// frames, cold L2, CUDA graph, same output: event medians 34.8 / 34.8 against 33.4 / 33.9 us; traced from the stage
// kernel's start 31.7-31.8 against 31.0-31.1 us), because decode did not resolve it (infernix_bench --spec none, two
// runs of each, the one-column kernels' tok/s over these: QAD 0.987x at 2K and 1.008x at 32K, Dense8 inside the
// spread) and the row pairs at one column fell into bc8bd7da's slow state under VRAM pressure, which neither
// measurement can see. Moving them back needs that probe (served Dense8, drafting on, another process taking 400 MiB,
// fresh processes).
inline bool a4_nmma_call(const MoeExpertSource& source, int columns, const moe::wide::ExpertsWorkspace& layout) {
    // Qwen4-35B-A3B's wider calls run their narrow jobs here too (the same bits as the one-column kernels): RTX 5090,
    // offloaded_moe_wide_bench --geometry 35b --activation a4, frames, 2026-12-05, with them on the one-column kernels a
    // 512-column call took 769 us against 415-451 us for the two-term route's (whose narrow jobs take the A16
    // tensor-core kernels), its 92 narrow jobs a pass per column.
    return source.activation == moe::ExpertActivation::kA4 && source.a4_shared_input && !ggml_bank(source) &&
           source.wide_a16 != moe::WideA16::kLossless && moe::a4_shape(source.shape) &&
           (columns <= moe::kMaxColumns || source.shape == moe::kQwen4_35BShape) && layout.h_blocks != nullptr &&
           layout.x_acts == nullptr;
}

constexpr int kFp8Tile = fp8b128::kTile;

// The widest call whose every job takes the narrow kernels on the exact route (moe_narrow_call_columns): no plan, tiles
// or h encode, and the fork route when its jobs fit the staging slots. The narrow kernels take any column count in
// passes of kGgmlColumns and give the tiles' bits (both exact; every width of test_offloaded_moe_fp8 is checked bit for
// bit against the exact host expert). A decode or verification call of up to 16 columns from several rows seldom has a
// job past eight, so its tiles, planned and launched for every pass, nearly always ran empty: 16-column verification
// rounds of Qwen4-35B-A3B FP8 at eight rows spent ~0.73 ms a round in them (plan, gate/up tiles, h encode and down
// tiles at 2.6-4.8 us a launch; nsys node trace, RTX 5090, 2026-12-06).
inline constexpr int kFp8NarrowCallColumns = 16;
static_assert(kFp8B16Columns == kFp8NarrowCallColumns, "a block-FP8 call without wide tiles takes either narrow route whole");

// Whether a block-FP8 bank's call plans the wide tiles for its jobs of more than kMaxColumns columns: past
// kFp8NarrowCallColumns columns on the exact route, past kMaxColumns on the MXFP8 wide routes (WideA16::kA8,
// kFp8Pair), whose wide jobs take another arithmetic, so the width that sends a job there stays the qualified one.
[[nodiscard]] inline bool fp8_wide_call(const MoeExpertSource& source, int columns) {
    return moe::route_width(source, columns) > narrow_call_columns(source);
}

// Whether the call is a block-FP8 bank's wide call on an MXFP8 route (WideA16::kA8 or kFp8Pair): its x also takes
// MXFP8 terms (launch_encode_x_fp8_a8) and its wide jobs the MXFP8 tiles.
inline bool fp8_a8_wide_call(const MoeExpertSource& source, int columns) {
    return source.ggml.gate_up_format == QType::FP8_E4M3FN_B128 && moe::wide::fp8_a8_route(source.wide_a16) &&
           moe::route_width(source, columns) > moe::kMaxColumns;
}

constexpr int kA8MaxCallColumns = 128; // the widest call the 8-bit narrow kernels take whole (8 lanes of 16)

// Whether a call takes the 8-bit route (moe_experts, the CPU plan and launch_pass decide it identically): every
// call of at most kA8MaxCallColumns columns, and with WideA16::kA8 every wider one.
// `columns`: the call's; the route follows moe::route_width.
__host__ __device__ __forceinline__ bool a8_call(const MoeExpertSource& source, int columns) {
    return source.ggml.a8 && (moe::route_width(source, columns) <= kA8MaxCallColumns || source.wide_a16 == moe::WideA16::kA8);
}

// Whether an 8-bit call runs its wide jobs (more than moe::kMaxColumns columns) on the wide tiles.
__host__ __device__ __forceinline__ bool a8_wide_call(const MoeExpertSource& source, int columns) {
    return a8_call(source, columns) && moe::route_width(source, columns) > kA8MaxCallColumns;
}

// Whether an NVFP4 W4A16 bank's call takes these kernels for every job (moe_experts, the CPU plan and launch_pass
// decide it identically).
// `columns`: the call's; the route follows moe::route_width.
__host__ __device__ __forceinline__ bool nvfp4_a8_call(const MoeExpertSource& source, int columns) {
    return source.narrow_a16 == moe::NarrowA16::kA8 && source.activation == moe::ExpertActivation::kA16 &&
           !ggml_bank(source) && moe::route_width(source, columns) <= kA8MaxCallColumns;
}

// Whether a wider call stays on 8-bit activations (WideA16::kA8): its jobs of at most moe::kMaxColumns columns on
// these kernels, its wider jobs on the wide route's 8-bit grouped GEMM (wide_expert_a8.cuh).
__host__ __device__ __forceinline__ bool nvfp4_a8_wide_call(const MoeExpertSource& source, int columns) {
    return source.narrow_a16 == moe::NarrowA16::kA8 && source.wide_a16 == moe::WideA16::kA8 &&
           source.activation == moe::ExpertActivation::kA16 && !ggml_bank(source) &&
           moe::route_width(source, columns) > kA8MaxCallColumns;
}

// Whether a call takes the 8-bit activation route on either bank kind (MissRequest::a8): its CPU-served misses
// (at most kMaxCpuColumns columns each, so narrow jobs) then take the CPU route's 8-bit functions.
__host__ __device__ __forceinline__ bool a8_route_call(const MoeExpertSource& source, int columns) {
    return a8_call(source, columns) || nvfp4_a8_call(source, columns) || nvfp4_a8_wide_call(source, columns) ||
           (mxfp4_bank(source) && (source.wide_a16 == moe::WideA16::kA8 || source.ggml.mxfp8_inputs));
}

} // namespace
} // namespace infernix::ops
