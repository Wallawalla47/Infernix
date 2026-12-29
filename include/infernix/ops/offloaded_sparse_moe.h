#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/expert_lora.h"
#include "infernix/ops/expert_miss_plan.h"
#include "ops/offloaded_sparse_moe/cpu/fetch_request.h"
#include "ops/offloaded_sparse_moe/cpu/miss_request.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace infernix::ops {

/**
 * Routed experts of one MoE layer with experts held outside device memory
 * (docs/maintainer/qwen3_8-flash-next-design.md §8.4-8.5, §16.2). For each column t:
 *
 *   logits     = FP32 [router; shared gate] x[:, t]             -> projection_fp32
 *   p          = softmax(router logits[0:E, t]);  ids = top-k of p (lower id wins exact ties)
 *   w_i        = p[ids_i] / sum_j p[ids_j]                      -> moe_route
 *   s          = sigmoid(logits[E, t])  (the shared-expert gate)  -> moe_route
 *   y_i        = expert ids_i applied to x[:, t] with the W4A4 arithmetic of design §16.2
 *   y[:, t]    = bf16(sum_i w_i * y_i + s * y_shared[:, t])       -> moe_combine
 *
 * Expert placement is an execution resource, not a semantic input: an expert's record is read
 * from a device frame when `frames[e] >= 0` and from the pinned host bank otherwise, and its
 * BF16 output bits are identical either way. An expert with at most eight columns in a call takes
 * the narrow route, whose products are exact integer sums: no batch shape, split or order changes
 * a bit of its output, and the CPU engine (ops/offloaded_sparse_moe/cpu/w4a4_expert.h) returns
 * the same bits. An expert with more columns (and one shared gate/up input scale) takes the wide
 * route: the same A4 activations and BF16 boundaries, with the block products summed by FP32
 * tensor cores (qualified against FP64; design §8.5, §13). Both routes depend only on the column
 * count and the stored scales, never on placement. W4A16 experts (§16.2.1) are exact on every
 * route, the wide one included (integer tensor cores), so their bits depend on neither placement
 * nor column count. The opt-in 8-bit activation route (`--a8-activations`: MoeGgmlBank::a8,
 * NarrowA16::kA8; LOSSY) keeps both invariances in the calls of at most 128 columns it takes (every
 * job on its kernels, CPU-served misses in the same order); with WideA16::kA8 a wider call stays on the
 * same 8-bit activations, its experts of at most eight columns on those kernels and its wider ones on
 * int8 tensor-core tiles whose FP32 sums take a fixed order per output (placement- and column-count-
 * invariant among them, but not the narrow kernels' bits). The route reads each router logit as its
 * model's forward does (RouterLogits): FP32 for Qwen3.8-Flash-Next, or rounded once to BF16 for
 * Qwen3.5-122B-A10B, whose router projection writes BF16 (Transformers' Qwen3_5MoeSparseMoeBlock; ties at that
 * precision go to the lower id, as in the resident Qwen3.5 sparse MoE). Each logit is one FP32 dot
 * product whose order depends only on H, so a column's routing is identical in every batch shape.
 * Routing weights, the shared gate and the combine are FP32 evaluations rounded once; their oracle
 * is the formula in FP64 over the logits as read.
 */

/// An optional column mask of a call laid out as rows of `width` columns (a verification round's
/// [width, rows] columns): column t is live when t % width < valid[t / width] (device I32 [T /
/// width], read at execution, so a captured call follows it). A masked column (a round's padding past
/// a row's drafts) routes nowhere: it adds no dispatch entry, routed or shared, so no job, miss or
/// prefetch, its ids, weights, gate and route-log ids are still the router's, and the combine writes
/// y = 0 for it. Every live column's bits are those of the unmasked call. A call with a mask may have
/// a shared job (MoeDispatch::shared_first) or not (a dense shared expert computed beside the call).
struct MoeColumnMask {
    const std::int32_t* valid = nullptr; // null: every column is live
    std::int32_t width        = 0;
};

struct MoeRouting {
    Tensor ids;         // I32 [k, T]
    Tensor weights;     // FP32 [k, T]
    Tensor shared_gate; // FP32 [T]
    MoeColumnMask mask; // read by the dispatch and the combine
};

/// How the route reads the FP32 router logits: as stored, or each rounded once to BF16 (round to
/// nearest even) before selection, the routing weights and the shared gate.
enum class RouterLogits : std::uint8_t { kFp32, kBf16 };

/// logits: FP32 [E + 1, T], the router rows followed by the shared-expert gate row.
void moe_route(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, cudaStream_t stream,
               RouterLogits precision = RouterLogits::kFp32);

/// The per-expert counts of moe_route's selection (the same keys, order and ties, with the same `precision`), without
/// its weights, shared gate or a dispatch: counts[e] (device I32 [E]) = the number of columns whose top_k selects e.
/// A forecast that reads only these multiplicities (gated prefill's guess of the next layer) needs nothing else.
/// `workspace` holds moe_route_counts_workspace_bytes(E) bytes of transient device storage, cleared by the call.
[[nodiscard]] std::size_t moe_route_counts_workspace_bytes(std::int32_t experts);
void moe_route_counts(const Tensor& logits, std::int32_t top_k, std::int32_t* counts, void* workspace,
                      cudaStream_t stream, RouterLogits precision = RouterLogits::kFp32);

/// The drafter pool (candidates §22 VM-01 variant B): moe_route over a pool of device
/// slots. `slot_of` (device I32 [E]) maps each expert to its slot, or -1 when it has none; each column's
/// top-k is taken among the experts with a slot, by moe_route's selection and weights arithmetic, and
/// routing.ids receive their slots (the shared gate is moe_route's). `demand` (device I32 [E + 1]): word e
/// gains 1 for each column whose unrestricted top-k holds expert e, slot or not, and word E for each such
/// expert without a slot. When every expert has a slot and slot_of is the identity, the outputs are
/// moe_route's bit for bit (with the same `precision`). At least top_k experts must have a slot.
void moe_route_pooled(const Tensor& logits, std::int32_t top_k, const Tensor& slot_of, std::int32_t* demand,
                      MoeRouting& routing, cudaStream_t stream, RouterLogits precision = RouterLogits::kFp32);

/// The drafter pool: the pool's slot-table writes in stream order, by the SMs (no copy
/// engine, so they never queue behind other streams' bulk copies): slot_of[expert[i]] = value[i], i < count.
inline constexpr std::int32_t kMoePoolWrites = 8;
struct MoePoolWrites {
    std::int32_t count = 0;
    std::int32_t expert[kMoePoolWrites]{};
    std::int32_t value[kMoePoolWrites]{};
};
void moe_pool_write(std::int32_t* slot_of, const MoePoolWrites& writes, cudaStream_t stream);

/// The drafter pool: moves n demand counts (device I32) into `host` (pinned, written by
/// the SMs through its device mapping) and zeroes them, in stream order.
void moe_pool_drain(std::int32_t* demand, std::int32_t* host, std::int32_t n, cudaStream_t stream);

/// Device-side dispatch of the routed (column, slot) entries by expert. Every array is
/// caller-owned device memory sized for `max_entries = k * T` entries and E experts.
struct MoeDispatch {
    std::int32_t* counts  = nullptr; // [E]
    std::int32_t* offsets = nullptr; // [E + 1]
    std::int32_t* cursor  = nullptr; // [E] scratch
    std::int32_t* entries = nullptr; // [k*T]: t * k + slot, grouped by expert
    std::int32_t* jobs    = nullptr; // [job_slots]: experts with entries, ascending id
    std::int32_t* job_count = nullptr; // [1]
    // A dispatch with a shared job (shared_job of moe_dispatch): expert E (one past the routed ones)
    // holds entries shared_first + t for every column t, after the k*T routed entries
    // (shared_first = k*T); the arrays are then sized for E + 1 experts and k*T + T entries.
    // Set by the dispatch call; 0x7FFFFFFF without a shared job.
    std::int32_t shared_first = 0x7FFFFFFF;
    // The offsets [E + 1 (+ 1 with a shared job)] of a reference call's dispatch whose entry counts choose each job's
    // route (wide or narrow) instead of this call's: a trimmed last layer's call over the reference call's trailing
    // columns (MoeExpertSource::route_columns), so each of its entries takes the arithmetic the reference call gives it
    // (every wide route computes an entry from its own column alone). Null: this call's counts. Jobs still compute
    // only this call's entries.
    const std::int32_t* route_offsets = nullptr;
    // Set by the caller before the dispatch (moe_split_columns): the most entries a job may hold. An expert with more then has
    // several jobs: jobs[j] = expert | part << 16, part p the entries [offsets[expert] + p * split_columns, + split_columns) of it,
    // and job_count counts parts. 0: one job an expert, jobs[j] = expert.
    std::int32_t split_columns = 0;
    // The words `jobs` holds (carve_moe_dispatch: its `experts`). A split dispatch may need one an entry.
    std::int32_t job_slots = 0;
    // Set by latent_front, null after every other dispatch call: what a narrow pass reads of a job as one line of four words, in
    // the experts' workspace (ops/offloaded_sparse_moe/cuda/pass_common.cuh, "job lines").
    const std::uint32_t* job_lines = nullptr;
    // With them: the word that kernel counts up as it writes the lines and the experts' input, for a pass that starts beside it.
    const std::uint32_t* lines_ready = nullptr;
};

[[nodiscard]] std::size_t moe_dispatch_bytes(std::int32_t experts, std::int32_t entries);
[[nodiscard]] MoeDispatch carve_moe_dispatch(void* base, std::int32_t experts, std::int32_t entries);
/// Fills `dispatch` from routing.ids: counts, offsets (exclusive scan, offsets[E] = k*T), jobs in
/// ascending expert id, job_count, and entries grouped by expert (their order within an expert is
/// unspecified). When `route_log` is not null it also receives a copy of the k*T ids. The arrays need
/// no clearing between calls, so a captured call replays correctly. With `shared_job` the layer's
/// shared expert is the last job: expert E with entries k*T + t (MoeDispatch::shared_first; the
/// route log keeps the routed ids only).
void moe_dispatch(const MoeRouting& routing, std::int32_t experts, MoeDispatch& dispatch,
                  std::int32_t* route_log, cudaStream_t stream, bool shared_job = false);
/// projection_fp32 of the router and the shared expert's score, moe_route_dispatch and moe_experts_prepare in one kernel, for a call
/// of at most kMoeFrontColumns columns on a Qwen4-35B-A3B bank whose experts all lie in VRAM: the same routing, dispatch and experts'
/// input (NarrowA16::kBf16 reads x as given), bit for bit, and with them the jobs' lines, from which the narrow passes read what they need of a job at once. `x` BF16
/// [H, T] is the MoE's input, `router` BF16 [H, E], `score` BF16 [H, 1]. `exchange` is device memory of moe_front_exchange_bytes()
/// that the caller keeps between calls and fills with 0xFF bytes before the first; two calls may not use it at once. The call's moe_experts
/// follows on the same stream with x_prepared. A call of more than eight columns must split its larger experts (moe_split_columns, set in
/// `dispatch`): a job's line holds eight entries.
/// It also takes a call of at most eight columns on the block-FP8 bank whose misses the CPU serves and whose passes read the others in place
/// (MoeExpertSource::misses_in_place, no fetch channel). It then makes moe_route_dispatch_plan's plan too and returns true: moe_experts follows
/// with cpu_planned.
struct MoeExpertSource;
inline constexpr std::int32_t kMoeFrontColumns = 16;
[[nodiscard]] std::size_t moe_front_exchange_bytes() noexcept;
[[nodiscard]] bool moe_front_admits(const Tensor& x, const Tensor& router, const Tensor& score, const MoeExpertSource& source, std::int32_t top_k,
                                    std::int32_t max_jobs, void* workspace, const Tensor& outputs);
bool moe_front(const Tensor& x, const Tensor& router, const Tensor& score, std::int32_t top_k, void* exchange, MoeRouting& routing,
               MoeDispatch& dispatch, std::int32_t* route_log, const MoeExpertSource& source, std::int32_t max_jobs, void* workspace,
               const Tensor& outputs, cudaStream_t stream);
/// moe_route then moe_dispatch (experts = E of the logits), in one kernel for decode and
/// verification widths.
void moe_route_dispatch(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, MoeDispatch& dispatch,
                        std::int32_t* route_log, cudaStream_t stream,
                        RouterLogits precision = RouterLogits::kFp32, bool shared_job = false);

/// The layer's routed expert records: expert e's record is at frame_base + frames[e] *
/// record_stride when frames[e] >= 0, else at host_records + e * record_stride (pinned host
/// memory). scales: device [E] ExpertScales of the layer.
///
/// Non-resident records are first copied to `staging_slots` device slots (staging_base + i *
/// record_stride) by a few CTAs that keep their reads within a compact address window, then read
/// from there: pinned memory read by many CTAs at scattered offsets, as the expert kernels would,
/// runs at under half the copy rate on the RTX 5090 (design section 8.6). The jobs run in passes
/// of staging_slots jobs, so every miss is staged; staging_slots == 0 reads misses zero-copy.
/// The staging slots are scratch of this call and are shared by every layer.
/// CPU-served misses (design section 10.3). When enabled for a call (max_jobs > 0 and the call
/// has at most max_columns <= kMaxCpuWideCallColumns columns), up to max_jobs <= kMaxCpuJobs of its
/// non-resident experts with at most max_job_columns columns, the fewest-column ones first, are
/// published as a request in mapped host memory, with the x columns they read (compacted: the
/// request's column k is x's k-th column read by a chosen job, in column order), and computed by
/// the host's expert engine (offloaded_moe::CpuMissService) while the GPU computes the other jobs.
/// Calls of at least wide_from columns (prefill; 0: none) take wide_jobs as their cap instead.
/// moe_experts returns after placing the host's outputs. The arithmetic is the same exact W4A4,
/// so where an expert is computed never changes a bit. The wait lasts as long as the host's
/// heartbeat word keeps changing; when it stops for MoeExpertSource::heartbeat_timeout_ns (2 s without
/// a heartbeat) the call writes kErrorHostSilent to the source's error word and leaves its CPU outputs
/// unwritten; without an error word that goes unreported, as the fetch channel's failures do.
struct MoeCpuChannel {
    offloaded_moe::MissRequest* request = nullptr; // mapped host memory
    std::uint16_t* x                    = nullptr; // mapped BF16 [H, kMaxCpuXColumns]
    const std::uint16_t* y              = nullptr; // mapped BF16 [H, max(max_jobs, wide_jobs) * kMaxCpuColumns]
    const std::uint32_t* done           = nullptr; // mapped; the host writes the answered sequence
    // Mapped; written before `done`: 0, or an errno value when an expert could not be computed (its
    // record could not be read). Null for services without one.
    const std::uint32_t* status         = nullptr;
    const std::uint32_t* heartbeat      = nullptr; // mapped; changes at least every few ms while the host is alive
    std::uint32_t* sequence             = nullptr; // device: the last request's MissRequest::sequence
    // Calls of at most offloaded_moe::kMessageColumns columns (miss_request.h): [kMessageBuffers] mapped requests, and their x,
    // BF16 [H, kMessageColumns, kMessageBuffers].
    offloaded_moe::MissRequest* message = nullptr;
    std::uint16_t* message_x            = nullptr;
    std::int32_t layer                  = 0;
    std::int32_t max_jobs               = 0;       // 0 disables
    std::int32_t max_columns            = 0;
    // misses / pcie_divisor of a call's misses stay on the GPU stage (0: the CPU takes up to
    // max_jobs of them), so the CPU and the PCIe stage share the call's misses.
    std::int32_t pcie_divisor           = 3;
    // When > 0, (misses * pcie_share) >> 8 of them stay on the GPU stage instead of misses /
    // pcie_divisor (a share in 256ths: Strata's measured link share, a temporary A/B of the Flash-Next
    // design §19.3.12 divisor rule). One-column calls with a one-column divisor keep theirs.
    std::int32_t pcie_share             = 0;
    // Calls of at least wide_share_from columns (0: none) keep (misses * wide_share) >> 8 on the stage instead (a
    // share in 256ths): wide verification rounds, whose CPU experts cost less a column than the rules' one-column
    // rate implies (Flash-Next's Program: NVFP4 banks 51/256 from eight columns).
    std::int32_t wide_share             = 0;
    std::int32_t wide_share_from        = 0;
    // One-column calls (plain decode) use this divisor instead (0: pcie_divisor). When
    // one_column_divisor_device is set, they read it there at execution instead (a device I32 the
    // caller rewrites between rounds, so captured graphs follow it: Qwen4's plain decode by
    // context; 0 or less: pcie_divisor).
    std::int32_t one_column_divisor     = 0;
    const std::int32_t* one_column_divisor_device = nullptr;
    std::int32_t max_job_columns        = offloaded_moe::kMaxCpuColumns; // 1..kMaxCpuColumns
    // Host-memory misses of more than kMaxCpuColumns and at most this many columns (0: none; at most kMaxCpuSplitColumns) are offered too, as
    // one job for every kMaxCpuColumns columns, in calls that plan in a kernel of their own (more than kRouteDispatchColumns columns) with
    // plan_cost_params.
    std::int32_t max_split_columns      = 0;
    // Whether the service holds this layer's low-rank expert factors: it adds all three terms of an expert it computes itself, so the y it returns is whole
    // (the same bits as the GPU's). moe_experts requires it of a call with such terms.
    bool expert_lora                    = false;
    // Prefill CPU assist (design §19.3.1 P7): calls of at least wide_from columns (0: none) take up
    // to wide_jobs <= kMaxCpuJobs CPU-served misses.
    std::int32_t wide_from              = 0;
    std::int32_t wide_jobs              = 0;
    // When assist_share > 0, an assisted call (at least wide_from columns) keeps (misses * share) >> 8 on the stage
    // instead of the shares above (in 256ths): share is assist_share up to assist_ramp_from columns (0: at every
    // width), then moves linearly to assist_share_wide at max_columns. A prompt call's CPU experts carry more columns
    // than a verification round's, the more the wider the call, so a slow CPU arithmetic wants more of them on the
    // link (Flash-Next's Program: W4A16 banks on the exact route).
    std::int32_t assist_share           = 0;
    std::int32_t assist_share_wide      = 0;
    std::int32_t assist_ramp_from       = 0;
    // The arithmetic the service computes W4A16 jobs with (CpuMissService::Options::narrow_a16);
    // moe_experts requires it to equal the source's narrow_a16, so a CPU-served miss keeps the GPU's bits (but beside a block-FP8 bank's
    // kBf16 passes, whose misses stay exact).
    offloaded_moe::NarrowA16 narrow_a16 = offloaded_moe::NarrowA16::kExact;
    // Whether the service computes 8-bit activation requests (CpuMissService::Options::ggml_a8); moe_experts
    // requires it to equal the source's MoeGgmlBank::a8 for a GGUF bank.
    std::int32_t ggml_a8 = 0;
    // The expert geometry the service's jobs compute (CpuMissService::Options::shape); moe_experts requires it to
    // equal the source's shape, since a service of another geometry would read the records as other matrices.
    offloaded_moe::ExpertShape shape = offloaded_moe::kFlashNextShape;
};

/// Device memory a call warms into L2 while it waits for its CPU-served misses (design §19.3.3
/// Phase 2): typically the next layer's first weights. Spans start 16-byte aligned; a span's bytes
/// are rounded down to 16. Warming changes no result.
struct MoeL2Warm {
    static constexpr int kSpans = 12;
    const void* ptr[kSpans]   = {};
    std::size_t bytes[kSpans] = {};
};

/// The SSD expert tier's fetch channel (design §19.3.7; protocol in
/// ops/offloaded_sparse_moe/cpu/fetch_request.h). With a host table, a call's SSD-only experts that
/// no CPU job takes (and no F2 stream holds) are fetch-served: the call moves them to the end of
/// dispatch.jobs (a stable partition; outputs are indexed by entry, so no bit changes), publishes
/// them as one request before any pass, and its stage kernels copy each record from the host's
/// answer as soon as it lands, so a pass waits only for its own records and the reads run under
/// the earlier passes. One request is outstanding at a time (layers run in stream order).
struct MoeFetchChannel {
    offloaded_moe::FetchRequest* request        = nullptr; // mapped host memory
    const offloaded_moe::FetchResponse* response = nullptr; // mapped host memory
    std::uint64_t* consumed                     = nullptr; // mapped: sequence << 32 | records copied
    std::uint32_t* sequence                     = nullptr; // device counter of published requests
    const std::uint32_t* heartbeat              = nullptr; // mapped; changes while the host is alive
    std::int32_t layer                          = 0;
};

/// The record geometry of an exact-arithmetic expert bank: a GGUF (ggml) bank
/// (docs/maintainer/qwen3_8-flash-next-design.md §19.3.25, storage layouts §8: gate rows, up rows in gate_up_format, then
/// down rows in down_format, every row verbatim ggml blocks) or a block-FP8 bank (fp8_expert_b128_v1,
/// both formats FP8_E4M3FN_B128: the rows, one byte per weight, then their BF16 tile scales;
/// storage layouts §9), or an MXFP4 bank (mxfp4_expert_rg16_v1, both formats MXFP4_E2M1_G32_E8M0: Mistral 5's ungated
/// experts at kMistral5Shape, the up then the down matrix as 272-byte units; no row bytes; `relu2` its activation table,
/// docs/maintainer/mistral5_nano-design.md §9.8). gate_up_format == NVFP4_MUL selects the NVFP4 record and its
/// routes. The exact A16 route is independent of placement and column count.
/// For MXFP4, WideA16::kA8 selects MXFP8 activations at every width. Groups of 32 use
/// mxfp8_activation with FlushToZero. Each matrix accumulates native scaled E4M3
/// products in FP32 by ascending K32, rounding to BF16. Apply the routed clamped ReLU²
/// table to the rounded up output before encoding h. The CPU rounds x and h alike and sums exactly,
/// so its outputs agree within that rounding only: MoeGgmlBank::mxfp8_inputs gives both the same bits.
/// ExpertActivation::kA4 (wide_a16 left at kExact) selects one MXFP4 activation
/// per 32 values for x and h. Use the smallest power of two covering max(abs)/6,
/// flush groups with exponent code zero, round E2M1 ties to even. Same BF16
/// boundaries and GPU-only execution as MXFP8, with K64 FP32 accumulation.
struct MoeGgmlBank {
    QType gate_up_format       = QType::NVFP4_MUL;
    QType down_format          = QType::NVFP4_MUL;
    std::uint32_t gate_row_bytes = 0;
    std::uint32_t down_row_bytes = 0;
    std::uint64_t record_bytes = 0; // bytes a stage copies: the record rounded up to 16 (within its stride)
    // --a8-activations (LOSSY, opt-in; ops/ggml/ggml_a8.h): a call of at most 128 columns runs every job on the
    // 8-bit activation kernels, and its CPU-served misses take the CPU route's 8-bit functions (the same bits);
    // wider calls keep the exact and BF16 routes, or with MoeExpertSource::wide_a16 = WideA16::kA8 stay on 8-bit
    // activations (their wide experts on int8 tiles, ops/ggml/ggml_a8_tile.cuh). A GGUF bank only (not block-FP8).
    bool a8 = false;
    // An MXFP4 bank's clamped ReLU² of every BF16 input (device [65,536] BF16, cpu/mxfp4_expert.h mxfp4_relu2_table).
    // Optional on kLossless, which keeps full BF16 operands, rounds both linear outputs directly to BF16,
    // and uses correctly rounded FP32 tanh with a BF16 cast before the routed square.
    const std::uint16_t* relu2 = nullptr;
    // An MXFP4 bank under --a8-activations in calls the CPU shares (fewer than 128 columns, WideA16::kExact, down matrices as
    // stored): h is rounded to MXFP8's values (ops::mxfp8_round; the caller rounds x) and both matrices take the exact route, as the
    // CPU's 8-bit jobs do. Placement and column count then change no bit.
    bool mxfp8_inputs = false;
    // An MXFP4 bank whose records, frames and landings hold their down matrices in the load's tall form
    // (src/ops/offloaded_sparse_moe/mxfp4_tall.h): kExact and kBf16 calls of kA16 experts. The same outputs either way.
    bool tall_down = false;
};

/// A call's low-rank expert terms (--lora and --dynamic-lora on a mixture's routed experts), launched by moe_experts around its passes.
struct MoeExpertLora {
    ExpertLoraFactors factors; // the routed experts'
    ExpertLoraFactors shared;  // the shared job's (MoeExpertSource::shared_expert)
    const std::int32_t* ids = nullptr; // the route's experts, device I32 [top_k, T]
    bool down_in_combine    = false;   // the caller's combine adds the down rows' terms (combine_lora below): moe_experts leaves the outputs without them
    bool down_in_experts    = false;   // the experts' own down pass adds them (moe_experts_take_down): the hook then has no h

    [[nodiscard]] bool gate_up() const noexcept { return factors.gate_up() || shared.gate_up(); }
    [[nodiscard]] bool down() const noexcept { return factors.down() || shared.down(); }
    [[nodiscard]] bool present() const noexcept { return factors.present() || shared.present(); }
    // The entries of a call of `columns` columns that have a row in the hook's planes.
    [[nodiscard]] std::int32_t entries(std::int32_t top_k, std::int32_t columns) const noexcept { return (top_k + (shared.present() ? 1 : 0)) * columns; }
};

// Whether a call's combine can add its down terms, and that combine's operands.
[[nodiscard]] inline bool combine_lora_takes(const MoeExpertLora& call) noexcept { return call.down() && combine_lora_takes(call.factors) && combine_lora_takes(call.shared); }
[[nodiscard]] inline CombineLora combine_lora(const MoeExpertLora& call, const ExpertLoraHook& hook, std::int32_t top_k, std::int32_t columns) noexcept {
    const auto part = [](const ExpertLoraFactors& f) { return f.down() ? CombineLora::Part{f.down_a, f.down_b, f.down_rank, f.down_a_shared, f.down_always} : CombineLora::Part{}; };
    return {.routed = part(call.factors), .shared = part(call.shared), .h = hook.h, .ids = call.ids, .inter = hook.inter, .entries = top_k * columns, .lanes = hook.lanes};
}

struct MoeExpertSource {
    const std::uint8_t* frame_base   = nullptr;
    const std::int32_t* frames       = nullptr; // device [E]
    // A non-resident expert's host record: host_table[e] when host_table is set (device [E] of
    // host pointers, the SSD tier's RAM slots, design §19.3.7; a null entry is an SSD-only expert:
    // CPU jobs take those first and read them through the service's RecordProvider, and the fetch
    // channel serves the rest), else host_records + e *
    // record_stride. A record is read from a frame, a host pointer or a landing; its bits are
    // identical in each.
    const std::uint8_t* host_records = nullptr;
    const std::uint8_t* const* host_table = nullptr;
    // An NVFP4 bank whose host records are CSF records (ops/offloaded_sparse_moe/csf_record.h; host_records, no
    // host_table): record e's table at host_csf + e * (row groups + 1) (mapped host memory). A staged miss is
    // expanded as it is copied (staging slot or landing), so every expert kernel reads the expanded record; the
    // call needs staging_slots > 0 and no fetch channel. Null: the host records are expanded.
    const std::uint32_t* host_csf = nullptr;
    // With host_table (the SSD tier's RAM slots of this pitch; runtime/expert_offload/host_expert_tier.h): an entry with
    // bit 0 set (csf::kTag) is a compressed record with its table in its slot's tail (csf::slot_table_offset), staged
    // as host_csf's are; the call needs staging_slots > 0. 0: every host_table record is expanded.
    std::uint64_t host_csf_pitch = 0;
    // Optional mapped word: a call that cannot serve an expert (an SSD-only record with no CPU job
    // and no fetch channel, a record the host could not read, or a host whose heartbeat stopped)
    // writes layer << 16 | code there (offloaded_moe::kError* or an errno); that call's outputs are
    // undefined and the caller must fail the round. The word is the caller's to clear.
    std::uint32_t* error = nullptr;
    // How long the CPU wait and the fetch poller wait on a heartbeat that stands still (GPU time)
    // before they write kErrorHostSilent / kErrorFetchSilent.
    // Either wait also ends once it has lasted kHostAnswerBoundFactor times this in all, whatever the heartbeat does
    // (kErrorHostStalled / kErrorFetchStalled).
    std::uint64_t heartbeat_timeout_ns = offloaded_moe::kHeartbeatTimeoutNs;
    // How long a narrow down pass waits for its own job's h (GPU time) before it writes kErrorDownStalled and
    // reads none (the per-job waits of the A16 tensor-core, rows, ring and GGUF down CTAs). Tests shorten it to
    // reach that failure path.
    std::uint64_t down_ready_timeout_ns = offloaded_moe::kDownReadyTimeoutNs;
    // TEMPORARY (INFERNIX_TMP_REPLAY_BENCH): optional device word; each call's CPU wait adds the GPU
    // nanoseconds it waited for the host's answer (the replay bench's waits, subtracted from its
    // round time).
    unsigned long long* wait_ns = nullptr;
    std::uint64_t record_stride      = 0;
    const offloaded_moe::ExpertScales* scales = nullptr;
    // The layer's expert arithmetic: W4A4 with stored input scales (§16.2) or dynamic
    // scales on MXFP4 banks (see MoeGgmlBank), or W4A16 for experts
    // stored without activation scales (§16.2.1; scales then hold the multipliers in alpha_*). The
    // CPU channel's service must compute with the same arithmetic.
    offloaded_moe::ExpertActivation activation = offloaded_moe::ExpertActivation::kA4;
    // W4A16 experts' wide route: exact (default) or the two-term A4 fast path (design §19.3.23); the
    // workspace must be sized for the same choice. Narrow routes and W4A4 experts ignore it. kA8
    // (`--a8-activations` at prefill widths, LOSSY, opt-in; needs MoeGgmlBank::a8 for a GGUF bank or
    // NarrowA16::kA8 for an NVFP4 W4A16 bank): a call of more than 128 columns stays on the 8-bit activations,
    // its experts of at most kMaxColumns columns on the 8-bit narrow kernels (CPU-served misses on the CPU
    // route's 8-bit functions) and its wider experts on int8 tensor-core tiles (offloaded_moe::WideA16). kBf16 (a prompt
    // call of an NVFP4 W4A16 bank at offloaded_moe::b16_shape's geometry, no CPU or fetch channel): every job of the
    // call, whatever its column count, on the BF16 prompt route (offloaded_moe::WideA16).
    offloaded_moe::WideA16 wide_a16 = offloaded_moe::WideA16::kExact;
    // W4A16 experts' narrow route (experts of at most kMaxColumns columns in the call): exact (default)
    // or expert-a4-residual-decode's two-term A4 with exact sums (offloaded_moe::NarrowA16; NVFP4 banks
    // at Flash-Next's geometry, any wide route but kLossless). kA8 is `--a8-activations` (LOSSY, opt-in;
    // NVFP4 banks at either registered geometry, any wide route but kLossless): x and h as ggml_a8.h's
    // 8-bit slices, ops/offloaded_sparse_moe/nvfp4_a8.h's arithmetic; a call of at most
    // nvfp4_a8::kMaxCallColumns (128) columns then runs every job on the 8-bit kernels, whatever its
    // column count (no wide route, no narrow ring, the shared job included), so an expert's output depends
    // on neither its placement nor its column count; wider calls keep wide_a16's routes (WideA16::kA8: the 8-bit
    // wide route). The workspace is
    // the one wide_a16 sizes; a CPU channel must carry the same choice. W4A4 experts ignore it. kBf16: a call of at most
    // kMaxColumns columns, or one whose dispatch splits its larger experts (moe_split_columns), on an NVFP4 bank that lies in VRAM; or a
    // call of at most 16 columns on a block-FP8 bank of Qwen4-35B-A3B's geometry, whose CPU channel computes its misses exactly (so an
    // entry's rounding depends on where its expert lies).
    offloaded_moe::NarrowA16 narrow_a16 = offloaded_moe::NarrowA16::kExact;
    // Such a block-FP8 call without a fetch channel reads the records of the misses that its CPU plan leaves to the GPU where they lie in
    // host memory, in the resident experts' pass: nothing is staged, so none lands in a frame, and the fork is not used.
    bool misses_in_place = false;
    // The reference call's column count (with MoeDispatch::route_offsets): every route choice made from the call's
    // width (a wide call, ggml-bf16-prefill's BF16 tiles, the 8-bit wide route) takes it instead of this call's. The
    // narrow kernels, the workspace and the CPU channel's width stay this call's. 0: this call's.
    std::int32_t route_columns = 0;
    // With kLossless: the design reference's expert activations (offloaded_moe::LosslessExpertDesign).
    offloaded_moe::LosslessExpertDesign lossless_design = offloaded_moe::LosslessExpertDesign::kNone;
    // W4A4 banks whose every expert shares its gate and up input scales (every NVIDIA export): their narrow jobs
    // then take the tensor-core narrow kernels (one A4 x per entry); otherwise the one-column kernels.
    bool a4_shared_input = false;
    // With a4_shared_input: every routed expert's gate (= up) input scale is one value (Qwen4-35B-A3B's checkpoint: one
    // per layer), so a column's A4(x) is the same for all its routed entries and the W4A4 routes quantize it once per
    // column (the shared job's entries take its own scale, scales[E]). Qwen4-35B-A3B's geometry only.
    bool a4_layer_input = false;
    std::uint8_t* staging_base  = nullptr;
    std::int32_t staging_slots  = 0;
    // With staging: the caller knows the call's misses fit the staging slots (a streamed chunk's experts evicted since
    // the chunk began: ExpertStream::uncovered), so the call runs one pass over every job instead of passes of
    // staging_slots jobs; a miss past the slots fails the call (kErrorUnservedRecord in the error word). For CSF host
    // records, which cannot be read in place (zero-copy).
    bool one_pass               = false;
    MoeCpuChannel cpu;
    // With host_table only; needs staging_slots > 0 and max_jobs <= kMaxFetch (+1 with a shared job, never fetched).
    MoeFetchChannel fetch;
    // Optional overlap of staging with compute for calls of several passes (prefill chunks): the
    // slots are split in two halves and pass p+1 is staged on `overlap_stream` while pass p
    // computes. The stream and the five events (start, staged[2], consumed[2]) are caller-owned;
    // the stream is otherwise idle. Not for calls captured into a CUDA graph.
    cudaStream_t overlap_stream = nullptr;
    cudaEvent_t overlap_events[5] = {};
    // Optional fork for calls of one pass (decode and verification widths; may be captured into a
    // CUDA graph): the pass's misses are staged and computed on `fork_stream` while the calling
    // stream computes the resident experts. The calling stream joins the fork in
    // moe_experts_cpu_wait (immediately when wait_for_cpu is true). The stream and both events
    // (fork, join) are caller-owned; the stream is otherwise idle.
    cudaStream_t fork_stream = nullptr;
    cudaEvent_t fork_events[2] = {};
    // Optional with the fork: a forked call without a fetch channel stages its misses in two launches on
    // `fork_stream`, every miss's gate/up bytes and then its down bytes, and computes them on
    // `split_stream`: the gate/up pass once the first launch is done (beside the second), the down pass
    // once the second is (the events: gate/up staged, down staged); the join (fork_events[1]) is then
    // recorded on `split_stream`. The same bytes and kernels, so the same outputs. Caller-owned; the
    // stream is otherwise idle.
    cudaStream_t split_stream = nullptr;
    cudaEvent_t split_events[2] = {};
    // Optional landing for forked calls and MXFP4 A16 calls (design §19.3.5 S4). The n-th
    // staged miss in job order (CPU-served misses excluded) is copied into frame landing[n]
    // (frame_base + landing[n] * record_stride) instead of a staging slot when n < landing_slots
    // and landing[n] >= 0, and stage block 0 writes landed[n] = its expert; other entries of
    // `landed` are left as they are. Device arrays of landing_slots entries. At most kMaxLandingSlots
    // per pass except for non-forked, multi-pass MXFP4 with staging for every job in the pass.
    // Then each pass takes a disjoint slice starting at its first job index
    // and counts misses from zero inside that slice, even while the preceding pass still runs.
    // The frames must be free (no expert, not read by this call); the caller adopts the landed
    // experts afterwards. Results are unchanged: a landed record is read exactly as a staged one.
    const std::int32_t* landing = nullptr;
    std::int32_t* landed        = nullptr;
    std::int32_t landing_slots  = 0;
    // Prefetched into L2 by extra CTAs of the CPU wait while the host computes this call's misses
    // (only when a request was published).
    MoeL2Warm l2_warm;
    // Optional streamed records (design §19.3.8 F2): prefetched (device [E]) gives, for a
    // non-resident expert, the slot whose record the caller has already copied to prefetch_base +
    // slot * prefetch_stride (ordered before this call), or -1. Such an expert is read there like a
    // resident one: never staged and never CPU-served (the CPU takes misses the stream left out).
    const std::int32_t* prefetched     = nullptr;
    const std::uint8_t* prefetch_base  = nullptr;
    std::uint64_t prefetch_stride      = 0; // 0 means frame_stride's
    // The pitch of device frames, staging slots and landings; 0 means record_stride. The caller's
    // frames of a layer's bank have that bank's record stride (a frame pool per record size).
    std::uint64_t frame_stride = 0;
    MoeGgmlBank ggml;
    // The bank's expert geometry (offloaded_moe::ExpertShape): Qwen3.8-Flash-Next's H 2560 / I 640
    // for every bank, or Qwen3.5-122B-A10B's H 3072 / I 1024 for NVFP4 W4A16 banks on the exact, A4
    // residual and lossless routes. x and outputs have shape.hidden rows; the CPU channel's service serves the
    // same geometry.
    offloaded_moe::ExpertShape shape = offloaded_moe::kFlashNextShape;
    // The layer's shared expert as the call's last job (design §8.6; NVFP4 banks, W4A16 or W4A4: Qwen3.5-122B's,
    // NVIDIA's Qwen3.8-Flash-Next NVFP4-QAD): expert index shared_expert (= E, one past the routed experts; -1: none)
    // of a dispatch made with shared_job, its record shared_record (device memory, the bank's record layout: always
    // resident, never staged or CPU-served) and scales[E] its scalars (multipliers, and a W4A4 bank's input scales;
    // so scales holds E + 1).
    // Its outputs are the last T columns of outputs, which has k*T + T columns.
    std::int32_t shared_expert         = -1;
    const std::uint8_t* shared_record  = nullptr;
    // Approximate tail skip (0: off; 1..top_k-1): in a CPU-served call (moe_experts' CPU plan runs), an
    // expert neither resident nor prefetched, of at most kMaxColumns columns, that every column of the
    // call routes at top-k slot >= tail_skip_rank (the smallest router weights) is neither staged,
    // fetched nor computed: its outputs are zero and the other experts keep their weights (no
    // renormalisation). It changes the output; the routing and route log are unchanged, so the
    // expert is still credited as routed.
    std::int32_t tail_skip_rank = 0;
    // Low-rank terms on the routed experts (ops/expert_lora.h): what every gate/up kernel adds and hands out, and what the call launches for them: the terms before its
    // passes, and the down rows' terms on `outputs` once every output is in place (moe_experts_cpu_wait). `lora_call` is the caller's host memory for the length of the
    // call; the hook's planes are device memory that stays until `outputs` is read.
    ExpertLoraHook lora;
    const MoeExpertLora* lora_call = nullptr;
    // Multiplicity miss planner (ops/expert_miss_plan.h): when `plan_cost_params` is non-null on a
    // CPU-served generation call (decode or verification, across single or multiple lanes),
    // `cpu_plan_body` cuts the PCIe-vs-CPU split by its cost model, fused inside
    // `route_dispatch_plan_kernel` up to 32 columns and inside `cpu_plan_kernel` for wider
    // verification calls. Null: the divisor/share plan.
    const offloaded_moe::MissCostParams* plan_cost_params = nullptr;
};

/// Workspace of one moe_experts call of `columns` (T) columns and `entries` (k*T) routed entries
/// with the layer's expert geometry (MoeExpertSource::shape) and arithmetic.
[[nodiscard]] std::size_t moe_experts_workspace_bytes(const offloaded_moe::ExpertShape& shape, std::int32_t max_jobs,
                                                      std::int32_t entries, std::int32_t columns,
                                                      offloaded_moe::ExpertActivation activation,
                                                      offloaded_moe::WideA16 wide_a16 = offloaded_moe::WideA16::kExact);

/// Whether a call of `columns` columns of this source's arithmetic (its bank kind, activation, ggml.a8, wide_a16 and
/// narrow_a16; the rest is ignored) can give an entry other bits than a call of at most 8 columns would: a job of more
/// than 8 entries on a wide route that is not the narrow kernels' arithmetic (A4 residual terms, W4A4's FP32 sums,
/// ggml-bf16-prefill's BF16 tiles from 512 columns, the 8-bit tiles), or a call of more than 128 columns leaving the
/// 8-bit routes. A call over such a call's trailing columns then takes its routes (MoeDispatch::route_offsets,
/// MoeExpertSource::route_columns) to give its entries the same bits. The exact wide routes (W4A16's limbs, the GGUF
/// and block-FP8 integer tiles) give the narrow kernels' bits; the BF16 prompt route (WideA16::kBf16) gives every job
/// one arithmetic at every width.
[[nodiscard]] bool moe_routes_by_width(const MoeExpertSource& source, std::int32_t columns);

/// The most entries a job may hold in a call of `columns` columns and `entries` routed entries whose dispatch splits its larger
/// experts (MoeDispatch::split_columns), or 0 where the call keeps one job an expert. It is 8 for a call of 9 to 32 columns on a
/// resident NVFP4 W4A16 bank (every record readable where it is, no CPU or fetch channel, no shared job) whose narrow and wide
/// routes are both exact and whose narrow kernels are the tensor-core ones: every part takes them, which give an entry the wide
/// route's bits, so the call plans no wide tiles, stages nothing and runs one pass, as a call of at most 8 columns does. Under
/// NarrowA16::kBf16 likewise: every part takes that route's passes, whose bits a call of at most 8 columns gives too.
[[nodiscard]] std::int32_t moe_split_columns(const MoeExpertSource& source, std::int32_t columns, std::int32_t entries);

/// The widest moe_experts call of a bank of this gate/up plane format under this wide route whose every job takes the
/// narrow kernels: 16 columns for a block-FP8 bank on its exact route (its narrow kernels give the integer tiles' bits)
/// and for an MXFP4 bank (narrow kernels at every width), 8 (offloaded_moe::kMaxColumns) for every other. Only such a call takes the fork route (a fork stream and staging
/// slots for every job), so a Program sizes its staging for its widest decode call within this width.
[[nodiscard]] std::int32_t moe_narrow_call_columns(QType gate_up_format, offloaded_moe::WideA16 wide_a16) noexcept;

/// x: BF16 [H, T]. outputs: BF16 [H, k*T], column t*k + slot receives expert ids[slot, t]'s
/// output for column t. max_jobs bounds the job count the grid covers (min(E, k*T)).
///
/// With wait_for_cpu == false the call returns before placing CPU-served outputs; the caller may
/// enqueue unrelated work (the shared expert) and must call moe_experts_cpu_wait with the same
/// arguments before reading `outputs`. The workspace stays reserved until then.
/// With x_prepared the caller ran moe_experts_prepare for this call, ordered before it.
void moe_experts(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                 std::int32_t top_k, std::int32_t max_jobs, void* workspace, Tensor& outputs,
                 cudaStream_t stream, bool wait_for_cpu = true, bool cpu_planned = false, bool x_prepared = false);

/// The routing-independent part of the moe_experts call with these x, source, max_jobs, workspace and outputs
/// (its activation encoding), which needs neither the dispatch nor the CPU plan: run on any stream after x's
/// producer, so it overlaps the router and the route, and ordered before that call, which passes x_prepared.
void moe_experts_prepare(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs, void* workspace,
                         const Tensor& outputs, cudaStream_t stream);

/// Whether moe_experts_prepare launches anything for that call (a fork that moves no work only adds dependencies).
[[nodiscard]] bool moe_experts_prepares(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                                        void* workspace, const Tensor& outputs);

/// moe_route_dispatch and, for a CPU-served call of decode or verification width, the CPU plan of
/// the moe_experts call with these x, source, max_jobs, workspace and outputs (and, with a fetch
/// channel, its fetch plan), in one kernel. Returns true when it planned; that moe_experts call then
/// passes cpu_planned = true.
[[nodiscard]] bool moe_route_dispatch_plan(const Tensor& logits, std::int32_t top_k, MoeRouting& routing,
                                           MoeDispatch& dispatch, std::int32_t* route_log, const Tensor& x,
                                           const MoeExpertSource& source, std::int32_t max_jobs, void* workspace,
                                           const Tensor& outputs, cudaStream_t stream,
                                           RouterLogits precision = RouterLogits::kFp32,
                                           bool shared_job = false);

/// Whether every expert of the call takes its down term in its own down pass, with expert_lora_down's bits: calls whose jobs all run on the BF16 narrow passes
/// (NarrowA16::kBf16), at most kCombineLoraMaxRank ranks and no shared job's term. The operands are moe_experts'.
[[nodiscard]] bool moe_experts_take_down(const Tensor& x, const MoeExpertLora& call, const MoeExpertSource& source, std::int32_t max_jobs, void* workspace,
                                         const Tensor& outputs);

/// Waits for the host's answer to a moe_experts call made with wait_for_cpu == false and places
/// its outputs; a no-op when that call published no request.
void moe_experts_cpu_wait(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                          std::int32_t max_jobs, void* workspace, Tensor& outputs, cudaStream_t stream);

/// y = bf16(sum_slot w * outputs + shared_gate * shared), BF16 [H, T]; 0 in a column
/// routing.mask masks. `lora` (null: none): the down terms of every output and of `shared` first (CombineLora with its `u`).
void moe_combine(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared, Tensor& y,
                 cudaStream_t stream, const CombineLora* lora = nullptr);
/// moe_combine followed by hyper_connection_inject(y, inject, residual) without materializing y:
/// residual[s*H+d, t] = bf16(residual[s*H+d, t] + inject[s, t] * y[d, t]), y the BF16 combine of
/// column t, with the same bits as the two calls. inject: FP32 [S, T]; residual: BF16 [S*H, T]; at most
/// 4 streams and top-16 routing (the kernel holds a column's loads in registers). `lora`: moe_combine's.
void moe_combine_inject(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared,
                        const Tensor& inject, Tensor& residual, cudaStream_t stream, const CombineLora* lora = nullptr);

namespace testing {
/// Process-wide counts of moe_experts calls of `columns` columns (1..16; 0 outside) offered the fork route (a fork
/// stream and staging slots, off the lossless route, every job on the narrow kernels: at most 8 columns, a block-FP8
/// bank's exact route 16), counted when enqueued or captured into a graph: those that took it, and those that lost it
/// because their jobs did not fit the staging slots. Engine-level tests of a Program's staging rule.
[[nodiscard]] std::uint64_t moe_forked_calls(std::int32_t columns) noexcept;
[[nodiscard]] std::uint64_t moe_lost_forks(std::int32_t columns) noexcept;
} // namespace testing

} // namespace infernix::ops
