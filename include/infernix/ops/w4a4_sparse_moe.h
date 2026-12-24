#pragma once

// Inkling 2's routed experts (docs/maintainer/inkling2_mini-design.md §10): 128 experts, top 8, softcapped SwiGLU,
// every expert device-resident. The trained arithmetic of a layer:
//
//   NVFP4 (four-over-six W4A4, nvfp4_expert_rg16_v1): x and h are four-over-six NVFP4 rows (canon::four_over_six_*,
//     a per-row amax and an E4M3 scale per 16 elements), rs = (amax_row * amax_w[e]) * rcp_rn(1536 * denominator);
//   MXFP8 (W8A8, mxfp8_expert_rg16_v1): x and h are MXFP8 rows (E4M3 codes, a UE8M0 power of two per 32 elements).
//
// Prompt calls run it by default (moe_experts_prompt, ExpertActivation::Checkpoint). Decode and verify calls (the narrow
// route: moe_experts, moe_single) run A16 (below).
//
//   h = bf16(((softcap_c(g, gate_cap) * sigmoid_c(g)) * softcap_c(u, up_cap)) * gamma), each product rounded,
//   g and u the BF16 gate and up outputs, gamma the entry's routing weight.
//
// Every entry (column t, slot j) is computed from its own column alone, in an order fixed by the bank's geometry, so
// a column's outputs never depend on the call's other columns (decode and verify columns agree bit for bit). The
// routed outputs are BF16 [entries][H], entry t * top_k + j; the caller combines a column's top_k outputs.

#include "infernix/ops/expert_lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::w4a4_moe {

inline constexpr std::int32_t kTopK       = 8;
inline constexpr std::int32_t kMaxColumns = 128; // decode and verify: B lanes x T columns (a workspace may hold
                                                 // more: its capacity)
inline constexpr std::int32_t kMaxCapacity = 8191; // the dispatch's 16-bit entry counts: 8191 * 8 entries

enum class ExpertFormat : std::uint8_t { Nvfp4FourOverSix, Mxfp8 };

inline constexpr std::uint32_t kErrorDownStalled = 1U;

// One layer's experts [E, H, I]: records at records + e * record_stride (the bank's layout), and for NVFP4 the
// checkpoint's FP32 amax [E][2] (gate/up, down) and denominators [2].
struct Bank {
    const std::uint8_t* records  = nullptr;
    std::uint64_t record_stride  = 0;
    ExpertFormat format          = ExpertFormat::Nvfp4FourOverSix;
    const float* amax            = nullptr;
    const float* denominators    = nullptr;
    std::int32_t experts         = 0;
    std::int32_t hidden          = 0;
    std::int32_t intermediate    = 0;
    float gate_softcap           = 4.0F;
    float up_softcap             = 25.0F;
};

// The bytes of one activation row of `width` elements: NVFP4 codes (two a byte, element 2j in byte j's low nibble)
// then one E4M3 scale word per 16 elements; MXFP8 one E4M3 code a byte then one UE8M0 word per 32 elements.
[[nodiscard]] constexpr std::int32_t row_bytes(ExpertFormat format, std::int32_t width) noexcept {
    return format == ExpertFormat::Nvfp4FourOverSix ? width / 2 + width / 16 : width + width / 32;
}

// The activations the experts take: the checkpoint's (above; prompt calls only) or 16-bit ones, x and h BF16
// (A16: Activations::x16, no rows), in every decode and verify call and, with --a16-activations (EngineOptions::
// expert_a16_activations), in prompt calls:
//   NVFP4 layers, the decode and verify kernels (moe_experts, every width; moe_single): BF16 tensor cores on the exact
//     weights c S 2^-10 (BF16); per output four FP32 chains over K's 16-element blocks from +0, chain (q, p) over the
//     blocks of K half q whose index has parity p in ascending order, acc = ((c00 + c01) + (c10 + c11)), y =
//     bf16(fl32(acc * fl32(1024 * fl32(amax_w[e] / denominator)))). A column's bits depend on its own inputs alone.
//     (The prompt route's grouped GEMM keeps one chain: moe_experts_prompt.)
//   MXFP8 layers: W8A16.
// A8 (prompt calls only, with --a8-activations: EngineOptions::a8_activations; LOSSY): the NVFP4 layers' x and h as sums
// of two FP4 terms of the BF16 rows (moe_experts_prompt), the MXFP8 layers the checkpoint's W8A8.
// A4R3 (prompt calls only: the 16-bit-class fast path expert-a4-residual-3 of 16-bit prompts; moe_experts_prompt): the
// NVFP4 layers' x and h as sums of three FP4 terms of the BF16 rows (A8's two-term rule with a third term encoding what
// the second left), the MXFP8 layers W8A16 as under A16.
enum class ExpertActivation : std::uint8_t { Checkpoint, A16, A8, A4R3 };

// The columns' x (the MoE mixer's output). Checkpoint: rows [T][row_bytes(H)], and for NVFP4 each row's amax [T].
// A16, A8 and A4R3: x16, the BF16 rows [T][H], alone.
struct Activations {
    const std::uint8_t* rows    = nullptr;
    const float* amax           = nullptr;
    std::int32_t columns        = 0;
    ExpertActivation activation = ExpertActivation::Checkpoint;
    const std::uint16_t* x16    = nullptr;
};

// The routing of the call's columns: experts [T][top_k] in slot order and their weights gamma [T][top_k].
struct Routing {
    const std::int32_t* experts = nullptr;
    const float* gamma          = nullptr;
};

// Device scratch of one call, carved by carve_workspace (sized for `capacity` columns and E experts): the router's
// logits and routing, the dispatch (entries grouped by expert, jobs in ascending expert id), h rows and their amax, and
// the jobs' completion counts. The dispatch rebuilds every word a call reads and the router's last
// CTA resets its counter, so a captured call replays correctly; the memory must be zeroed once before its first use.
struct Workspace {
    std::int32_t capacity     = 0;       // the columns a call may have
    std::int32_t swiglu_ready = 0;       // set by moe_fill_swiglu_tables: swiglu holds its tables
    float* logits             = nullptr; // [capacity][E] the router's logits
    std::int32_t* routed      = nullptr; // [capacity * kTopK] the router's experts (moe_route's Routing)
    float* gamma              = nullptr; // [capacity * kTopK] their weights
    std::uint32_t* route_done = nullptr; // [1] router CTAs done (its last CTA resets it)
    std::int32_t* counts      = nullptr; // [E]
    std::int32_t* offsets     = nullptr; // [E + 1]
    std::int32_t* entries     = nullptr; // [capacity * kTopK]: t * kTopK + j, grouped by expert
    std::int32_t* jobs        = nullptr; // [E]: experts with entries, ascending
    std::int32_t* job_count   = nullptr; // [1]
    std::uint32_t* job_done   = nullptr; // [E]: per job, gate/up CTAs done (the narrow route's)
    std::uint16_t* h          = nullptr; // [capacity * kTopK][I] BF16
    std::uint32_t* h_amax     = nullptr; // [capacity * kTopK]: binary32 bits of max |h| (the prompt route's NVFP4 h)
    // [1]: kErrorDownStalled once a down CTA's wait for its job made no progress for 2 s (zero: no error).
    std::uint32_t* error      = nullptr;
    // [10]: moe_single's counters (router CTAs, finished CTAs, each job's gate/up row groups), reset by its last CTA.
    std::uint32_t* single     = nullptr;
    // The prompt route's planes (moe_experts_prompt): every dispatched entry's A4(x) and A4(h) rows in dispatch order
    // (the grouped GEMM's tensor-map layout: kPromptXRowBytes and kPromptHRowBytes a row; none in a workspace carved for
    // A16, whose prompt calls quantize no row), its work tiles and each job's record.
    std::uint8_t* x_plane             = nullptr; // [capacity * kTopK][kPromptXRowBytes]
    std::uint8_t* h_plane             = nullptr; // [capacity * kTopK][kPromptHRowBytes]
    // A workspace carved for A8 (A4R3): the planes' rows hold two (three) terms (2 (3) x the row bytes), each entry's
    // position and the columns' largest |x|.
    std::int32_t* slots               = nullptr; // [capacity * kTopK]
    float* x_amax                     = nullptr; // [capacity]
    std::int32_t* tiles               = nullptr; // [2 * (E + capacity * kTopK / 16 + 1)]
    std::int32_t* pass_tiles          = nullptr; // [4]: the pass's tile range, then the grouped GEMMs' gate/up and down tiles handed out
    const std::uint8_t** job_records  = nullptr; // [E]
    // [2][65,536] FP32: the softcapped SwiGLU's two factors of every BF16 input (gate: softcap(g) sigmoid(g), up: softcap(u)) for the
    // model's caps, written once by moe_fill_swiglu_tables (the prompt gate/up epilogues read them: the bits of swiglu_fast; a call before it throws).
    float* swiglu                     = nullptr;
    // A call's low-rank expert terms (--lora on the routed experts), which the caller sets for that call: `terms` (expert_lora_gate_up's, of this workspace's
    // routing) join the gate and up outputs before the SwiGLU; `h` where moe_h_by_entry is false. The caller adds the down rows' terms to the outputs from the
    // call's h, which holds the routing weight as the experts' down projection reads it (expert_lora_down). moe_single takes no gate or up terms.
    ExpertLoraHook lora{};
};

// Whether a call leaves its experts' h in Workspace::h by entry ([entry][I]): every route but the 16-bit prompt GEMMs, which keep it in dispatch order and
// write ExpertLoraHook::h by entry instead. `prompt`: moe_experts_prompt.
[[nodiscard]] constexpr bool moe_h_by_entry(ExpertFormat format, ExpertActivation activation, bool prompt) noexcept {
    return !prompt || !(activation == ExpertActivation::A16 || (activation == ExpertActivation::A4R3 && format == ExpertFormat::Mxfp8));
}

// The prompt route's plane rows (NVFP4 layers, H = 2304, I = 1152): codes then E4M3 scales, 16-byte strides.
inline constexpr std::int32_t kPromptXRowBytes = 2304 / 2 + 2304 / 16;     // 1,296
inline constexpr std::int32_t kPromptHRowBytes = 1152 / 2 + 80;            // 576 code bytes, an 80-byte scale map

// The router of `columns` columns of x (BF16 [T][H], the MoE input), then the dispatch (moe_dispatch's) of its routing
// in its last CTA: logits l_e = sum_k x_k W[e, k] in binary32 (BF16 products are exact; one fixed order per column: a
// lane's strided elements in order, then a fixed warp tree); selection keys sigmoid_c(l_e) + bias_e (FP32; a NaN key,
// from a non-finite x, ranks below every other, so the slots always hold kTopK distinct experts); the top
// kTopK by key, ties to the lower expert index, in slots of descending key; gamma_j = (s_j / sum8(s)) * route_scale
// over the selected sigmoids s, sum8 the pairwise ((s0 + s2) + (s1 + s3)) + ((s4 + s6) + (s5 + s7)). W: BF16 [E][H]
// (kTopK <= E <= 256), bias FP32 [E]. The routing lands in the workspace (routed_routing).
// `record`, if set, receives the last column's kTopK experts in slot order (relaxed stores: a later call's prefetch
// hint, moe_prefetch_l2 reads it with relaxed loads, so a record rewritten while it is read is a defined, stale hint).
void moe_route(const std::uint16_t* x, std::int32_t columns, const std::uint16_t* router, const float* bias,
               std::int32_t experts, std::int32_t hidden, float route_scale, const Workspace& workspace,
               cudaStream_t stream, std::int32_t* record = nullptr);

// The workspace's routing (moe_route's output) as a Routing.
[[nodiscard]] inline Routing routed_routing(const Workspace& workspace) noexcept {
    return Routing{workspace.routed, workspace.gamma};
}

// A workspace for calls of up to `capacity` columns (1..kMaxCapacity), its prompt planes for `activation`'s prompt calls.
[[nodiscard]] std::size_t workspace_bytes(std::int32_t experts, std::int32_t intermediate,
                                         std::int32_t capacity = kMaxColumns,
                                         ExpertActivation activation = ExpertActivation::Checkpoint);
[[nodiscard]] Workspace carve_workspace(void* base, std::int32_t experts, std::int32_t intermediate,
                                        std::int32_t capacity = kMaxColumns,
                                        ExpertActivation activation = ExpertActivation::Checkpoint);

// Fills a carved workspace's SwiGLU tables (Workspace::swiglu) and waits for them: once after the workspace's memory is
// zeroed and before its first prompt call.
void moe_fill_swiglu_tables(Workspace& workspace, cudaStream_t stream);

// Groups the call's (column, slot) entries by expert and clears the per-job counts the narrow route's passes accumulate
// into (job_done), so the call depends on nothing a previous call left.
void moe_dispatch(const Routing& routing, std::int32_t columns, std::int32_t experts, const Workspace& workspace,
                  cudaStream_t stream);

// The routed experts of the dispatched entries under A16 (Activations::x16; the decode and verify calls' arithmetic):
// outputs BF16 [columns * kTopK][H]. NVFP4 layers: at most kMaxColumns columns.
void moe_experts(const Activations& x, const Routing& routing, const Bank& bank, const Workspace& workspace,
                 std::uint16_t* outputs, cudaStream_t stream);

// A decode call of one column (128 experts) in one launch: moe_route's routing (workspace.routed and gamma for the
// column; not its dispatch) and moe_experts' outputs, bit for bit, as one persistent grid of 144 CTAs (one an SM; the
// router's rows on the first 16, every CTA then selecting the column itself, a job's 144 gate/up and down row groups on
// 18 CTAs of 8 warps, each warp streaming both through one ring). x: the router's BF16 row; rows: A16, the column's
// BF16 row (Activations::x16); the separate A16 kernels' bits (NVFP4 the BF16 chains, MXFP8 W8A16). Needs
// moe_single_supported(bank.format, A16): the device holds the grid resident (otherwise moe_route and moe_experts).
[[nodiscard]] bool moe_single_supported(ExpertFormat format, ExpertActivation activation);

// The expert prefetch (a decode visit's guessed experts into L2 ahead of its experts' launch; models issue it on a
// side stream). The bytes of an expert record's gate/up part (its first part: the gate/up row groups, then down's).
[[nodiscard]] constexpr std::uint64_t gate_up_record_bytes(ExpertFormat format, std::int32_t hidden,
                                                           std::int32_t intermediate) noexcept {
    const bool mx = format == ExpertFormat::Mxfp8;
    return std::uint64_t(2 * intermediate / 16) * std::uint64_t(hidden / (mx ? 32 : 16)) * std::uint64_t(mx ? 528 : 144);
}
// The first `bytes` (a multiple of 16, at most a record) of the records of the distinct experts among experts[0, count)
// (count 1-16; ids outside the bank skipped; read with relaxed loads) into L2, as cp.async.bulk.prefetch.L2 in 16 KB
// pieces from a grid of 12 CTAs (few SM slots beside the call's own kernels). A hint: no output depends on it.
void moe_prefetch_l2(const std::int32_t* experts, std::int32_t count, const Bank& bank, std::uint64_t bytes,
                     cudaStream_t stream);
void moe_single(const std::uint16_t* x, const Activations& rows, const std::uint16_t* router, const float* bias,
                float route_scale, const Bank& bank, const Workspace& workspace, std::uint16_t* outputs,
                cudaStream_t stream);

// After a call that set kErrorDownStalled: a CTA that gave up returned before it counted itself, so the counters a
// call's last CTA resets (route_done, single) may hold that call's counts, and the next call would pass its waits on
// them. Zeroes both on `stream` (the dispatch rebuilds every other word a call reads). The caller runs it once the
// stalled call has finished (after its synchronization) and before any later call.
void moe_clear_counters(const Workspace& workspace, cudaStream_t stream);

namespace testing {
// What a moe_single call whose job 0 stalled at its last row group leaves in the workspace's counters (the router done,
// every CTA but job 0's finished, the other jobs complete), written on `stream` and waited for: the Engine's forced
// stall pairs it with the error word, so a test sees the stall's real aftermath.
void leave_stalled_single_counters(const Workspace& workspace, cudaStream_t stream);
} // namespace testing

// The prompt route (a prefill call's columns, any width). Its arithmetic differs from the narrow route's in the
// router's logits and the experts' sums, and each column is still computed from its own inputs alone, so a prompt
// column's outputs never depend on the call's width or other columns.
//
// moe_select: each column's selection (moe_route's keys, ranks and gamma) from logits FP32 [T][E] computed by the
// caller, into the workspace's routing, then the dispatch.
void moe_select(const float* logits, std::int32_t columns, const float* bias, std::int32_t experts, float route_scale,
                const Workspace& workspace, cudaStream_t stream);

// moe_experts_prompt: NVFP4 layers on block-scaled tensor cores (mma mxf4nvf4, a grouped GEMM over the dispatched
// entries): a gate/up or down output is bf16(acc * rs) with acc the FP32 tensor-core sum of the decoded block
// products in its own fixed K order (the exact sum up to the accumulation's rounding) and rs the row scale above; h's
// four-over-six rows from the BF16 h (canon::four_over_six_block, the row's amax). MXFP8 layers: a
// grouped GEMM on block-scaled FP8 tensor cores (mma mxf8f6f4, UE8M0 per 32), each output the FP32 sum over K's
// 32-blocks in ascending order, g, u = bf16(acc), h's MXFP8 groups (canon::mxfp8_group), y = bf16(acc). NVFP4
// layers under A16: the BF16 x and h themselves on BF16 tensor cores (w4a4_sparse_moe/b16.cu): per output one chain
// over K's 16-blocks in order from +0, acc the hardware's FP32 accumulate of the exact weights c S 2^-10 times the BF16
// row, y = bf16(fl32(acc * fl32(1024 * fl32(amax_w / denominator)))), the same bits at every width. No activation is
// quantized, so nothing but the FP32 accumulation and the BF16 output rounding differs from the exact sum. MXFP8 layers
// under A16: a grouped GEMM of the narrow kernels' W8A16 chains (w4a4_sparse_moe/mx_a16_math.cuh), so its outputs are
// moe_experts' A16 bits. NVFP4 layers under A8: x and h (each BF16) as sums of two FP4 terms (wide.cu two_terms: per 16 elements
// of the row times fl32(2688 / its amax), two E4M3 scales of max |rem| / 6 and their E2M1 codes, the second term encoding what the
// first left), the block-scaled GEMM over both terms' codes in K64 steps (a step's two terms in order) as the checkpoint
// layers', rs = (amax_row * amax_w) * rcp_rn(2688 * denominator); the same bits at every width. NVFP4 layers under A4R3:
// the same with three terms (the third encoding what the second left; a step's three terms in order); MXFP8 layers under
// A4R3 as under A16. Outputs as moe_experts'.
void moe_experts_prompt(const Activations& x, const Routing& routing, const Bank& bank, const Workspace& workspace,
                        std::uint16_t* outputs, cudaStream_t stream);

} // namespace infernix::ops::w4a4_moe
