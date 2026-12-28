#pragma once

// The Qwen4 forward pass (docs/maintainer/qwen3_8-flash-next-design.md §2, §8): embedding,
// the PLE injection, 48 hyper-connection blocks of GDN or QSA plus the offloaded MoE, the final
// mixer and the LM head. One call runs `batch` sequences of `width` consecutive positions: a
// prefill chunk is one sequence of many positions, a decode round several sequences of one.

#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "models/qwen4/expert_offload.h"
#include "models/qwen4/execution/parameters.h"
#include "models/qwen4/execution/activation_scan.h"
#include "models/qwen4/execution/fast_path_flags.h"
#include "infernix/ops/certified_head.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "infernix/ops/qsa.h"
#include "infernix/ops/rope.h"
#include "infernix/ops/sampling.h"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

namespace infernix::models::qwen4::execution {

// Columns of one MTP call inside a prefill chunk (bounds the drafter's share of the workspace);
// the Program stages the chunk's RoPE positions per sub-chunk of this many cells.
inline constexpr std::int32_t kMtpChunkColumns = 512;

// Packed BF16 KV: attention calls of more columns than this (one sequence's prefill chunks, which run in the arena
// lent from the expert frames, the Program's wide arena) unpack the sequence's K/V once a call
// (ops::qsa_attention's `unpack`); the narrower ones decode as they gather. Same bits.
inline constexpr std::int32_t kQsaUnpackColumns = 512;

// The n-gram producer may block on disk. Where WDDM schedules the card (Windows and WSL2: gpu_under_wddm) give the GPU
// poll a fraction of its default two-second timeout, leaving room for the rest of the submitted work. This bounds the
// wait at PLE, not the host read or the duration of the whole graph.
[[nodiscard]] std::uint64_t row_gate_timeout_ns() noexcept;

// Faults the Forward's own kernels report in the experts' error word (ForwardExperts::error) instead
// of trapping (core DeviceFault), as layer << 16 | code like the MoE's: codes above the MoE's
// (ops/offloaded_sparse_moe/cpu/fetch_request.h) and every errno.
inline constexpr std::uint32_t kErrorRowGateTimeout    = 0xFF10; // the n-gram rows were not published within row_gate_timeout_ns()
inline constexpr std::uint32_t kErrorTokenId           = 0xFF11; // an id outside the vocabulary reached the token embedding
inline constexpr std::uint32_t kErrorCommitGateTimeout = 0xFF12; // a gated commit was not released within kPinnedGateTimeoutNs

// Program-owned recurrent state of every slot.
struct ForwardState {
    LinearAttentionStatePool* gdn = nullptr; // one layer per GDN block
    Tensor ple_conv;                         // BF16 [S*H, span, slots]
    std::vector<Tensor> qsa_tails;           // per attention block: BF16 [Di, R - 1, slots]
    Tensor mtp_tails;                        // the MTP block's tails (empty without MTP)
    Tensor mtp_ones;                         // FP32 [S, columns] of 1: broadcasts the embedding
};

// Program-owned paged KV of the attention blocks.
struct ForwardKV {
    std::vector<ops::QsaKVLayer> layers; // per attention block
    std::optional<ops::QsaKVLayer> mtp;  // the MTP block's layer, through the same tables
    Tensor block_tables;                 // I32 [pages per row, rows]
};

// The CPU's share of a gated prefill call's experts (design §19.3.12) is the shared component's
// CpuSplitPolicy (runtime/expert_offload/expert_offload.h): the experts it marks must be non-resident
// and have at most ops::offloaded_moe::kMaxCpuColumns columns (the narrow route, placement-invariant).
// Owned by the Program, which knows the link and the CPU's rates.

// Where each layer's routed experts live: device frames for resident experts, the pinned host
// bank otherwise.
struct ForwardExperts {
    // Per layer: its frame pool's base and pitch (frame f at frame_bases[l] + f * frame_pitches[l];
    // empty: no frames), and its device I32 [E] table (frame or -1).
    std::vector<const std::uint8_t*> frame_bases;
    std::vector<std::uint64_t> frame_pitches;
    std::vector<const std::int32_t*> frames;
    // Optional route log for the expert cache: layer l's routed ids (I32 [k, T]) are copied to
    // route_log + l * route_stride.
    std::int32_t* route_log  = nullptr;
    std::size_t route_stride = 0;
    // Device slots the MoE stages non-resident records into before computing them (shared by
    // every layer; see ops::MoeExpertSource).
    std::uint8_t* staging_base  = nullptr;
    std::int32_t staging_slots  = 0;
    // Per layer: the channel to the host expert engine for CPU-served misses (empty disables).
    std::vector<ops::MoeCpuChannel> cpu;
    // SSD tier (design §19.3.7; empty in full mode): per layer, the device table of host record
    // pointers (null: SSD-only; replaces the pinned bank) and the fetch channel its SSD-only
    // experts without a CPU job are read through.
    std::vector<const std::uint8_t* const*> host_tables;
    std::vector<ops::MoeFetchChannel> fetch;
    // The tier's CSF slots' pitch (ops::MoeExpertSource::host_csf_pitch; 0: its records are expanded).
    std::uint64_t tier_csf_pitch = 0;
    // Mapped word a call that could not serve an expert writes (ops::MoeExpertSource::error), and the
    // token embedding and the n-gram gate their faults (kErrorTokenId, kErrorRowGateTimeout); the
    // Program checks it after each synchronization. Null: none.
    std::uint32_t* error = nullptr;
    // TEMPORARY (INFERNIX_TMP_REPLAY_BENCH): device word the CPU waits add their nanoseconds to
    // (ops::MoeExpertSource::wait_ns). Null: not counted.
    unsigned long long* wait_ns = nullptr;
    // Decode and verification calls of expert-fp8-decode leave their misses where they lie (ops::MoeExpertSource::misses_in_place). The Program
    // decides it with the cache's own rule (ExpertLayout::decode_lands), which keeps frames free where they land.
    bool misses_in_place = false;
    // Prefill chunks stage their next pass of misses on this stream while one pass computes.
    cudaStream_t overlap_stream = nullptr;
    std::array<cudaEvent_t, 5> overlap_events{};
    // Decode and verification calls run the shared expert on this stream (forked at the layer's
    // input, joined before the combine) while the routed experts compute. Null: in order.
    cudaStream_t shared_stream = nullptr;
    // [0..3] the shared expert's and the routed experts' encoding forks and joins; [4], [5] the GDN control
    // projection's fork and join (the stream is idle then).
    std::array<cudaEvent_t, 6> shared_events{};
    // Device memory ops::moe_front keeps between calls (its moe_front_exchange_bytes()); null: the MoE's steps before its experts are
    // kernels of their own.
    void* front_exchange = nullptr;
    // The stream on which decode and verification calls bring the weights they read next into L2 (Forward::weights_ahead), its fork
    // (recorded again by every layer) and the call's join. Null: none is brought.
    cudaStream_t ahead_stream = nullptr;
    std::array<cudaEvent_t, 2> ahead_events{};
    // The shared expert forks onto shared_stream at the layer's input (after the routed experts' early encoding,
    // where the call has one), beside the router and the route's plan, instead of after the plan beside the routed
    // experts (ProgramOptions::shared_expert_early).
    bool shared_early = false;
    // Decode and verification calls compute their staged misses on this stream while the overlap stream
    // stages their down rows (ops::MoeExpertSource::split_stream). Null: not split.
    cudaStream_t split_stream = nullptr;
    std::array<cudaEvent_t, 2> split_events{};
    // Landing frames of decode and verification calls (design §19.3.5 S4; see
    // ops::MoeExpertSource::landing): layer l uses landing + l * landing_slots and landed + l *
    // landing_slots. Null disables.
    const std::int32_t* landing = nullptr;
    std::int32_t* landed        = nullptr;
    std::int32_t landing_slots  = 0;
    // Prefill chunks read the experts this stream copied ahead while it is active (design §19.3.8
    // F2; owned by the Program, which starts it per chunk).
    ExpertStream* stream = nullptr;
    // A gated stream's split of each layer's experts between the link and the CPU (§19.3.12).
    const CpuSplitPolicy* split = nullptr;
    // A gated call of fewer columns keeps the CPU channel's assisted link share of the experts the split marked
    // (ops::MoeCpuChannel::assist_share and its ramp, continued to the split's widest call): the widest of them
    // are staged inside the call, the rest computed on the CPU (design §19.3.50). 0: no call keeps that share.
    std::int32_t split_keep_columns = 0;
    // A gated call of at least split_keep_columns and fewer than split_wide_keep_below columns keeps the channel's
    // wide link share of the experts the split marked (ops::MoeCpuChannel::wide_share from wide_share_from: 51/256
    // on the NVFP4 banks); a wider one gives them all to the CPU (design §19.3.50).
    std::int32_t split_wide_keep_below = 0;
    // --expert-tail-skip (approximate, 0: off): the generation rounds' ops::MoeExpertSource::
    // tail_skip_rank.
    std::int32_t tail_skip_rank = 0;
    // The drafter pool (candidates §22 VM-01): the MTP drafter's routed experts in a pool of
    // drafter_slots device slots (runtime/expert_offload/drafter_pool.h): its banks ([slots * 2I, H], [slots * H, I]), its slot table
    // (device I32 [E]: slot or -1) and its demand counts (device I32 [E + 1]); the draft steps route among the pooled
    // experts (ops::moe_route_pooled). drafter_slots = 0: the bank is device-resident (MtpParameters).
    std::int32_t drafter_slots = 0;
    Weight drafter_gate_up, drafter_down;
    Tensor drafter_slot_of;
    std::int32_t* drafter_demand = nullptr;
    // Multiplicity miss planner (ops/expert_miss_plan.h; the Program's mult_miss_plan): when
    // mult_cost_params is non-null, generation rounds of at most the CPU channel's max_columns run the
    // planner's cost cut inside `cpu_plan_body` (fused in `moe_route_dispatch_plan` up to 32 columns)
    // in place of the divisor/share plan. Null: the divisor/share plan.
    const ops::offloaded_moe::MissCostParams* mult_cost_params = nullptr;
    // With the planner the channels' max_jobs is raised for the planner's rounds; every call the planner
    // does not plan (prefill, forced and scored calls, or no planner) keeps this cap. 0: no change.
    std::int32_t unplanned_cpu_jobs = 0;
};

// A speculative verification call (design §11): `batch` sequences of `width` >= 2 positions. It
// leaves every recurrent state, PLE history and QSA tail unchanged and records what the commit of
// an accepted prefix needs instead; K/V and pooled keys are written as usual, since positions past
// the accepted prefix are rewritten before any later query reads them.
struct ForwardVerify {
    GdnReplayRecords gdn; // narrowed to the call's width; physical record row b = sequence b
    Tensor ple_inputs;    // BF16 [S*H, W, B]: the PLE convolution inputs
    Tensor qsa_keys;      // BF16 [Di, W, B, attention layers]: the raw index keys
    // A call whose sequences are paths over one lane, on a KV storage with an exact window: where the paths' own exact
    // rows go (ops::QsaKVLayer::held), attention layer l's block at held_rows + l * held_stride
    // (core/kv_window_rows.h). Null: the call writes its sequences' windows.
    std::byte* held_rows    = nullptr;
    std::size_t held_stride = 0;
    // A packed round, whose sequences hold different numbers of columns (ops/packed_rows.h): the call's `batch` is its columns and its
    // `width` 1, with each column's sequence's slot, table row and block start; the records hold the columns as one row.
    const ops::PackedRows* packed = nullptr;
    Tensor sequence_slots; // I32 [sequences], with `packed`: each sequence's state slot
};

// Visual embeddings of a call's image columns (design §19.3.2): they replace those columns' token
// embeddings before the stream expand (transformers' masked_scatter precedes repeat).
struct VisionInput {
    Tensor embeddings; // BF16 [H, m]: the columns' embeddings, in column order
    Tensor columns;    // I32 [m]: call-local columns, ascending; empty (no data) when m = 0
};

// The MTP cells of a prefill or forced-token chunk (one sequence), written from the chunk's own
// residuals while they are live: cell c pairs the residual at position c with the token at c + 1.
// The columns are `saved` (the residual of the position before the chunk) when `prepend`, then
// the chunk's first `columns` residuals; the chunk's last residual then replaces `saved`. Cells
// run in sub-chunks of kMtpChunkColumns; sub-chunk k's RoPE positions are the [n_k, 3] block at
// word 3 * kMtpChunkColumns * k of `rope_positions`, its pooled-block start the three words at
// 3 * k of `block_start_rope`.
struct MtpChunk {
    Tensor saved;     // BF16 [S*H]: the sequence's pending residual
    bool prepend = false;
    std::int32_t columns = 0;
    Tensor ids;       // I32 [prepend + columns]: the token after each cell
    Tensor positions; // I32 [prepend + columns]: the cells
    std::int32_t* rope_positions   = nullptr; // device words, per sub-chunk [n_k, 3]
    std::int32_t* block_start_rope = nullptr; // device words, [3] per sub-chunk
    // Per sub-chunk: the visual embeddings of cells whose next token is an image token (empty
    // columns when none); null for a prompt without media.
    const VisionInput* vision = nullptr;
};

// A call whose n-gram rows the host writes after the launch (design §12.3, n-gram S2): before
// ple_embed, the rows are copied from `pinned_rows` into ForwardBatch::ngram_rows once the pinned
// `ready` word equals the device word `expected` (core upload_pinned_when).
struct NgramRowGate {
    const void* pinned_rows        = nullptr;
    const std::uint32_t* ready     = nullptr; // pinned
    const std::uint32_t* expected  = nullptr; // device
    std::uint64_t* wait_stats      = nullptr; // device U64 [rows, 2]: wait ns and waits, per row
    const std::int32_t* wait_row   = nullptr; // device: the row to add to
};

struct ForwardBatch {
    Tensor ids;        // I32 [T]
    // When set: BF16 [H, T], the columns' token embeddings already gathered (a prompt call's, on a side stream the
    // call's stream waits for, while the call before it ran); the call embeds nothing and records
    // `embedded_consumed` on its stream once it has read them.
    Tensor embedded;
    CudaCompletionEvent* embedded_consumed = nullptr;
    Tensor positions;  // I32 [T]: KV position of each column
    Tensor rope_positions;   // I32 [T, 3] axis-major: RoPE position of each column
    Tensor block_start_rope; // I32 [batch, 3] axis-major: RoPE position of each sequence's first
                             // pooled-block token (ops::QsaBatch::block_start_rope)
    Tensor ngram_rows; // U8 [row bytes, heads, T]: each column's n-gram rows
    // The rows' format when it is not the artifact's table's (another volume, resolve_ngram_volume),
    // and an FP8 volume's scale (BF16 [1]) or an NVFP4 volume's multiplier (FP32 [1]) when it is not
    // the artifact's ngram_scale.
    std::optional<NgramRowFormat> ngram_format;
    Tensor ngram_scale;
    const NgramRowGate* ngram_gate = nullptr; // when set: ngram_rows are written by the gate
    Tensor slots;      // I32 [batch]: state slot of each sequence, updated in place
    Tensor table_rows; // I32 [batch]: KV block-table row of each sequence
    Tensor logit_columns; // I32 [n]: the columns whose logits are produced (each sequence's last
                          // for generation, every column for teacher-forced scoring)
    std::span<const std::int32_t> host_slots;      // the same slots on the host
    std::span<const std::int32_t> host_table_rows; // the same rows on the host
    std::int32_t batch = 0;
    std::int32_t width = 0;
    const ForwardVerify* verify = nullptr; // set for a speculative verification call
    // A generation round (decode or verification), not a prefill chunk, forced token or scored
    // position: the only calls ForwardExperts::tail_skip_rank and mult_cost_params apply to.
    bool decode_round = false;
    // A prompt-form call over tokens of a reply (block-copies): the prompt kernels, in the 16-bit class that decoding keeps (reply_class).
    bool reply_tokens = false;
    // A round whose draws read the best rows of its logit columns alone (at most ops::kCertifiedHeadMaxColumns): the head is ops::certified_head_logits, whose
    // best rows are the whole head's (Parameters::certified_head).
    bool screened_head = false;
    // With screened_head, device arrays read when the call runs: how many best rows each column's draw reads (I32) and how far below the last of them a
    // penalty may reach (FP32), and the rows each column may take (a grammar's masks; empty masks: every row).
    Tensor head_ranks, head_slack;
    ops::CertifiedHeadRows head_rows;
    Tensor residual_out;                   // when set: BF16 [S*H, T] copy of the final residual
    // A prompt's hidden states (ScoreOptions::prompt_hidden_states; --dynamic-ablation's gate probes): for each call
    // column hidden_columns[c] (ascending, inside the call), the call writes layer L + 1's mixer input into hidden_out's
    // column c * layers + L and the last layer's MoE input into column c * layers + layers - 1 (BF16 [H, layers * n]),
    // counting each row it writes in (*hidden_rows)[L]. `layers` and L count stored layers: with a loop adapter a core
    // layer's row is its last pass's output (TextConfig::visit_of). Empty: none.
    Tensor hidden_out;
    std::span<const std::int32_t> hidden_columns;
    std::vector<std::uint8_t>* hidden_rows    = nullptr;
    // DFlash2 target features (docs/maintainer/dflash.md): when set, BF16 [taps * H, n] receives,
    // for the call's last n columns, the stream mean of each tapped layer's completed residual
    // (tap i at rows [i * H, (i + 1) * H)). n <= T.
    Tensor draft_features;
    // When set (BF16 [index heads * index head dim, n, layers]): the prepared index queries (normalized and rotated, as
    // qsa_select reads them) of the call's last n columns, attention layer (compact index) l into slice l. n <= T.
    // A DSpine2 drafter's (docs/maintainer/dspine2.md) land in its feature rows instead (draft_features, MixerCapture).
    Tensor index_queries;
    const MtpChunk* mtp_chunk = nullptr;   // when set: the chunk's MTP cells (one sequence)
    // Prefix-cache copies of the call's lane in flight (a restore into it, a copy-out of it): each
    // empty or one event per decoder layer, then one for the MTP block. Layer l waits for entry l
    // before it reads or writes its state or KV planes; the MTP block waits for the last entry.
    std::array<std::span<const cudaEvent_t>, 2> layer_waits{};
    const VisionInput* vision = nullptr;   // when set: image columns of a prefill call
    // Prefill expert streaming (ExpertStream): the call's MoE reads the active stream's ring, and
    // with `release_stream` frees each layer's half once its experts are enqueued. A layer walk sets
    // release_stream on the span's last chunk only (every chunk reads the same layer copies).
    bool stream         = false;
    bool release_stream = true;
    // The SSD tier lost no expert (left both tiers) since the stream's span began: a complete layer's experts are
    // all in VRAM, the ring, a held frame or RAM, so its call runs as one pass, as without the tier.
    bool stream_whole   = false;
    // With a gated stream (ExpertStream::gated): each layer's routing decides, through
    // ForwardExperts::split, which experts the stream copies and which the CPU serves.
    bool split          = false;
    // The lossless route (TextConfig::lossless): 0 for a scored window (one sequence from zero state over
    // its own keys); for generation, a bound on every column's position + 1, and the call runs the cache
    // form: K/V, pooled keys and tails, PLE history and GDN state through the lanes' slots and rows.
    std::int32_t lossless_keys = 0;
    // YC-01 (candidates; a prefill chunk or forced tokens of one sequence whose final residuals only the logits of its
    // last column read: no MTP cells, residual_out or tap): the last decoder layer's MoE runs over the call's trailing
    // Forward::last_layer_kept(T) columns only. The other columns' final residuals keep the attention half alone and
    // are not read; the layer's route log holds -1 for them.
    bool trim_last_layer = false;
    // An eager prompt call's bound on every column's position + 1 (ops::QsaBatch::context_bound), from the host's own
    // staged positions: it sizes the QSA selection's score rows. 0 (decode and verification rounds, which CUDA Graphs
    // replay with new positions, and every call that does not know it): the max_context bound.
    std::int32_t context_bound = 0;
};

// One call of the MTP drafter (design §11.2). Cell c of a sequence pairs a residual at position c
// (the main model's, or the drafter's own output for a chained step) with the token at c + 1, at
// the target's RoPE position of c; the block's output predicts the token at c + 2.
struct MtpCall {
    Tensor residuals;  // BF16 [S*H, T]
    Tensor ids;        // I32 [T]
    Tensor positions;  // I32 [T]: the cells
    Tensor rope_positions;   // I32 [T, 3] axis-major
    Tensor block_start_rope; // I32 [batch, 3] axis-major
    Tensor slots;      // I32 [batch]
    Tensor table_rows; // I32 [batch]
    std::int32_t batch = 0, width = 0;
    // K/V and index keys only (prompt, forced and verified cells). The index-key tails advance,
    // unless key_records ([Di, W, B]) receives the keys for a later qsa_commit_tails.
    bool kv_only = true;
    Tensor key_records;
    // A full step (one column per sequence, tails unchanged): the block's output residual and the
    // draft head's argmax token of each column.
    Tensor residual_out; // BF16 [S*H, T]
    Tensor drafts;       // I32 [T]
    // Optional: each draft's log-probability under the draft head (FP32 [1, T]), the confidence
    // a draft-length cut reads.
    Tensor draft_logprobs;
    // Sampled drafts (the sampled-mtp-drafts fast path): with sample_configs (device, one per
    // column), each draft is drawn from the draft head's top sample_rows.ne[0] rows under its
    // column's sampler, keyed by `positions` and the round's draft step (positions clamp at the
    // lane's last mapped cell, so steps may share one; ops::speculative_sample_sparse_drafts; a
    // greedy column keeps the argmax). sample_rows / sample_logprobs (I32 / FP32 [n, T]) are the
    // top-n scratch; draft_candidates / draft_q (I32 / FP32 [16, T]) receive the proposal the sparse
    // acceptance verifies, and draft_logprobs the top row's log-probability.
    const ops::SamplingConfig* sample_configs = nullptr;
    std::uint32_t draft_step                  = 0;
    Tensor sample_rows, sample_logprobs, draft_candidates, draft_q;
    // Cells whose next token is an image token take its visual embedding (prompt cells only).
    const VisionInput* vision = nullptr;
};

// Where a DFlash2 drafter tapping mixer inputs (DFlash2Tap::MixerInput) takes its features from a call that forms the
// mixer inputs chunk by chunk (run_split's pair, run_joint's chunks, a layer walk's chunks): `features` (BF16
// [taps * H, n], any column pitch) holds the call's columns [first, first + n), and the chunk at hand starts at call
// column `offset`. run() takes ForwardBatch::draft_features as the call's last n columns.
struct MixerCapture {
    Tensor features;
    std::int32_t first  = 0;
    std::int32_t offset = 0;
};

// Optional observation of every block, for reference comparison.
struct ForwardTap {
    std::vector<Tensor>* residuals = nullptr; // receives BF16 [S*H, T] copies, one per block
    std::vector<Tensor>* routes    = nullptr; // receives I32 [top k, T] routed expert ids, one per block
    // BF16 [H, T] copies per block of the mixer (GDN/QSA) input and output and the MoE input
    // and output, so each op chain can be checked against the reference on identical inputs.
    std::vector<Tensor>* mixer_inputs  = nullptr;
    std::vector<Tensor>* mixer_outputs = nullptr;
    std::vector<Tensor>* moe_inputs    = nullptr;
    std::vector<Tensor>* moe_outputs   = nullptr;
};

// The QSA geometry of the configuration.
[[nodiscard]] ops::QsaGeometry qsa_geometry(const TextConfig& config);

// A trimmed last layer's MoE (YC-01) over the trailing columns of a wider call: the calls its parts run as, so the kept
// columns get that call's bits (Forward::last_layer_kept).
// `shared`: the dense shared expert's input. Its projections pick their routes by the columns they are given (a Q8
// projection SIMT at decode widths and tensor-core beyond, BF16's tuned GEMM by width), so over the kept columns alone
// they gave other bits. Null: the MoE's own columns. A shared expert in the routed bank is a job of the routed call.
// `routes`: the untrimmed call's MoE input (the kept columns are its trailing ones), `routes_chunk` its first chunk's
// columns when it holds a pair call's two chunks. Its router and dispatch choose each kept entry's expert route: a
// routed expert job of more than 8 columns takes its bank's wide arithmetic, which on some routes is not the narrow
// kernels' (Forward::trimmed_routes), so a kept entry runs it whenever the untrimmed call's job would. Null: the kept
// columns' own routes.
struct TrimmedCall {
    const Tensor* shared = nullptr;
    const Tensor* routes = nullptr;
    std::int32_t routes_chunk = 0;
};

// A joint call's chunks in column order: Forward::run_split's two (a pair call), Forward::run_joint's one or two a
// lane (a prefill group of up to eight lanes). count 0: the call is one chunk. The MoE's router and dense shared
// expert pick their routes by the columns they are given, so they run per chunk, as each chunk's own call runs them.
inline constexpr std::int32_t kMaxCallChunks = 16;
struct CallChunks {
    std::array<std::int32_t, kMaxCallChunks> widths{};
    std::int32_t count = 0;
};

class Forward {
public:
    Forward(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work,
            ForwardState state, ForwardKV kv, ForwardExperts experts, std::int32_t max_context,
            ForwardFastPaths fast_paths);
    ~Forward();
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    // FP32 logits [V, n] of batch.logit_columns (or BF16 on the lossless route: head_logits_dtype). A logits
    // tensor without data projects no head: the call exports its residuals and MTP cells only (a scored prompt's
    // calls, which keep no generated token; candidates RX-304).
    void run(const ForwardBatch& batch, Tensor& logits, const ForwardTap* tap = nullptr);

    // The steps run() composes, for a layer walk over a prefill span (design §19.3.8 F4): the
    // same chunks executed layer-major instead of chunk-major. Each step of a chunk starts with
    // begin_call (it resets the workspace); `residual` (BF16 [S*H, T]) lives outside the
    // workspace. embed writes the chunk's expanded embedding into it; layer runs one decoder
    // layer; finish runs the chunk's MTP cells and, when logits is set, the final mixer and the
    // LM head. Outputs are run()'s bit for bit: every step's kernels, inputs and order within the
    // chunk are the same.
    void begin_call(const ForwardBatch& batch, const Tensor* logits);
    // Throws unless `batch` (with `logits`, when set) is a valid call; whether its steps run eagerly (a prefill
    // chunk or forced tokens) rather than as a capturable decode or verification round.
    [[nodiscard]] bool check_call(const ForwardBatch& batch, const Tensor* logits) const;
    // --dynamic-ablation on (docs/ablate.md#dynamic-ablation): `device` holds one byte a lane (ops::DirectionCut::
    // lane_on) and `host` its copy, which the Program keeps equal to what the stream last wrote. An eager call (a prompt
    // call or forced tokens, check_call) whose lanes are all cut runs the --ablate cuts, one with none cut the plain
    // injects (the stock model's kernels and bits), and one mixing both, or any decode and verification round (a CUDA
    // Graph replays it for whichever lanes it holds), the cut injects switched per column by the bytes. Set once, before
    // any graph is captured. Null (the default): every call runs the sidecar's cuts (--ablate always on).
    void set_lane_cut(const std::uint8_t* device, const std::uint8_t* host) noexcept {
        lane_cut_device_ = device;
        lane_cut_host_   = host;
    }
    void embed(const ForwardBatch& batch, Tensor& residual);
    void layer(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual, const ForwardTap* tap = nullptr);
    // layer() in two halves, for a walk whose MoE runs once over several chunks' columns (the router, routed
    // experts and combine act column by column, and the dense shared expert over a group of walked chunks gave each
    // chunk's bits in every walk infernix_qwen4_forward_real_test --trim-last-layer runs, so the outputs are
    // layer()'s bit for bit).
    // layer_mixer runs everything before the MoE and writes its input xm (BF16 [H, T]) and its
    // inject weights (FP32 [S, T]) into the caller's tensors; layer_moe runs the MoE over xm (any
    // T, after begin_call of any of its chunks) and injects its output into `residual` (the same
    // columns), its route log holding the trailing `route_columns` columns (-1: all).
    // `capture` (a DFlash2 drafter tapping mixer inputs): where this chunk's columns of a tapped layer's features land.
    void layer_mixer(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual, Tensor& xm, Tensor& inject,
                     const MixerCapture* capture = nullptr);
    // `route_skipped`: columns before the call's own that the route log holds as -1 (a trimmed last layer's call
    // over the trailing columns of a wider one, ForwardBatch::trim_last_layer).
    // `chunks` (run_split's pair call, run_joint's prefill group): xm's chunks; the router and the shared expert then
    // run per chunk (moe). `trimmed`: a trimmed last layer's calls (TrimmedCall).
    void layer_moe(std::uint32_t layer, const ForwardBatch& batch, const Tensor& xm, const Tensor& inject,
                   Tensor& residual, std::int32_t route_columns, std::int32_t route_skipped = 0,
                   const CallChunks& chunks = {}, TrimmedCall trimmed = {});
    // A QSA layer whose outputs no one reads (a trimmed walk's last layer for the chunks before its last MoE group:
    // ZC-01): layer_mixer's steps up to the attention's K/V, pooled-key and tail writes, which are layer_mixer's
    // bytes (the same mix, projection and prepare), then nothing more: no selection, attention, output gate or
    // projection, inject or MLP mix; `residual` keeps the PLE and the attention input's mix only. `inject` is
    // scratch (FP32 [S, T]). Throws for a GDN layer (its state update is the mixer's whole work).
    void layer_kv_only(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual, Tensor& inject,
                       const MixerCapture* capture = nullptr);
    // ForwardBatch::trim_last_layer's width for a call (or a layer walk's chunk) of `columns` columns: 0 when the last
    // layer runs whole (the lossless route, a DFlash2 target layer, the activation scan, or no column to save), else
    // the trailing columns its router, routed experts and combine run over: kRouterMmaMinColumns where the full call's
    // router takes its MMA form (router-mma), else 1. A dense shared expert still runs over the whole call
    // (TrimmedCall::shared), whose routes go by width. Those steps act column by column and the router keeps its form;
    // a routed expert job's route goes by its entry count in the call, so where the bank's wide arithmetic is not the
    // narrow kernels' (trimmed_routes) the kept entries take the untrimmed call's routes (TrimmedCall::routes). So the
    // kept columns' outputs are the untrimmed call's bit for bit on every route (infernix_qwen4_forward_real_test
    // --trim-last-layer, also with --default-fast-paths).
    [[nodiscard]] std::int32_t last_layer_kept(std::int32_t columns) const noexcept;
    // Whether a trimmed last layer's routed experts must follow the untrimmed call's routes (TrimmedCall::routes) when
    // that call has `columns` columns: where a job of more than 8 entries takes arithmetic other than the narrow
    // kernels' (expert-a4-residual's terms, W4A4's FP32 sums, ggml-bf16-prefill's BF16 tiles from 512 columns) or a
    // call of more than 128 columns leaves the 8-bit routes (--a8-activations). The exact wide routes (W4A16, GGUF
    // and block-FP8 integer tiles) give the narrow kernels' bits.
    [[nodiscard]] bool trimmed_routes(const MoeParameters& p, std::int32_t columns) const;
    // `capture` (a DSpine2 drafter's features, as a layer walk's chunk captures its mixer inputs): the final mixer
    // outputs of the logit columns it holds (the chunk's trailing columns) land in its final-hidden rows.
    void finish(const ForwardBatch& batch, Tensor& residual, Tensor* logits, const MixerCapture* capture = nullptr);
    // A pair call (design §19.3.1, the zero-split tap): two consecutive chunks of one lane, `head` then
    // `tail`, as one call whose prefix tap between them costs no second pass. Per layer the mixers run
    // chunk by chunk, each on its own columns as its chunk-major call runs it (so the layer's KV, GDN, PLE
    // and QSA state after `head` and after `tail` are the chunk-major calls' bit for bit), `at_split(l)`
    // between them (the tap copies layer l's state there, before `tail` overwrites it), and the MoE once
    // over both chunks' columns. `at_split(L)` follows the head's finish. The final residuals feed the
    // tail's logits; `draft_features` (when set: BF16 [taps * H, n]) takes the last n columns' DFlash2
    // features, as ForwardBatch::draft_features does for run(). The route log holds every column.
    // Both chunks are one-row prefill calls without an MTP chunk, verification records or a stream.
    void run_split(const ForwardBatch& head, const ForwardBatch& tail, Tensor& logits, const Tensor& draft_features,
                   const std::function<void(std::uint32_t)>& at_split);
    // A prefill group's joint call (engine-architecture "Prefill groups"): 2 to kMaxCallChunks one-row prefill chunks in
    // column order, each lane's one or two (a lane's last call, or the two of its pair call). Per layer each chunk's
    // mixer runs on its own columns as its own call runs it, then `after(chunk, layer)` (a pair call's tap copies its
    // head's state there, as run_split's at_split), then one MoE over every chunk's columns: its routing, routed
    // experts and combine act column by column, and its router and dense shared expert, whose routes go by width, run
    // per chunk. So each lane's KV, GDN, PLE and QSA state and logits are its own calls' bit for bit wherever no routed
    // expert job takes its kernel by the call's width (routes_by_width); elsewhere a lane's entries take the kernels of
    // their experts' joint jobs, as a pair call's tail takes its head's (the Program forms such groups only under the
    // prefill-groups fast path). Each chunk's finish follows, chunk by chunk:
    // `logit_columns[c]` >= 0 puts chunk c's logits in that column of `logits` (FP32 [V, n]), -1 none.
    // `draft_features` (when set: BF16 [taps * H, n]) takes the call's last n columns' DFlash2 features. No layer is
    // trimmed (the kept columns are the untrimmed call's anyway: last_layer_kept); the route log holds every column.
    // The chunks are one-row prefill calls of two or more columns without an MTP chunk, verification records, a
    // stream, a residual export, features of their own or vision input.
    void run_joint(std::span<const ForwardBatch> chunks, std::span<const std::int32_t> logit_columns, Tensor& logits,
                   const Tensor& draft_features, const std::function<void(std::size_t, std::uint32_t)>& after);
    // Whether some layer's routed experts take a job's kernel by the call's width in a prefill call of `columns` columns
    // (trimmed_routes, with the prefill routes whatever call ran last): then a joint call's lanes do not keep their own
    // calls' bits.
    [[nodiscard]] bool routes_by_width(std::int32_t columns);
    // DFlash2 tapping stream means (DFlash2Tap::StreamMean): when `layer` is one of the drafter's target layers, the
    // stream mean of its completed residual columns (BF16 [S*H, n]) into that tap's rows of `features` (BF16
    // [taps * H, n], any column pitch); layer() applies it to ForwardBatch::draft_features, a layer walk to its spans.
    // Nothing for a drafter tapping mixer inputs, whose features the next layer's mixer input gives where it is formed
    // (MixerCapture).
    void capture_draft_features(std::uint32_t layer, const Tensor& residual, const Tensor& features);
    // Whether the bound DFlash2 drafter taps mixer inputs (DFlash2Tap::MixerInput).
    [[nodiscard]] bool taps_mixer_inputs() const noexcept {
        return draft_tap_ == DFlash2Tap::MixerInput && !draft_taps_.empty();
    }
    // ForwardBatch::hidden_out: each column batch.hidden_columns[c] of `x` (BF16 [H, T]) into hidden_out's column
    // c * layers + row.
    // The output of visit `visit` into its stored layer's row, when it is that layer's last visit.
    void capture_hidden(const ForwardBatch& batch, std::uint32_t visit, const Tensor& x);

    // Runs the MTP drafter (requires MTP parameters and state).
    void run_mtp(const MtpCall& call);

    // FP32 logits [V, n] (or BF16 on the lossless route) of n final residuals (BF16 [S*H, n], ForwardBatch::residual_out): the final
    // mixer and the LM head, as finish() applies them to a call's logit columns. Teacher-forced
    // scoring runs it in tiles over a prompt's saved residuals. Uses the workspace (no call open).
    void head_logits(const Tensor& residuals, Tensor& logits);

    [[nodiscard]] static std::size_t workspace_bytes(
        const TextConfig& config, std::int32_t columns, std::int32_t max_context, KvCacheStorage storage,
        ops::offloaded_moe::WideA16 wide_a16 = ops::offloaded_moe::WideA16::kExact);
    // The lossless route's workspace for a call of `columns` (TextConfig::lossless): a scored window, or with
    // key_capacity > 0 the cache form over up to `sequences` sequences with keys up to key_capacity.
    [[nodiscard]] static std::size_t lossless_workspace_bytes(const TextConfig& config, std::int32_t columns,
                                                              std::int32_t key_capacity = 0, std::int32_t sequences = 1);
    // Extra workspace of the MTP drafter: K/V-only calls over up to `kv_columns` columns (chunks
    // run them inside run()) and full steps over `draft_columns` sequences.
    [[nodiscard]] static std::size_t mtp_workspace_bytes(const TextConfig& config, std::int32_t kv_columns,
                                                         std::int32_t draft_columns, std::int32_t vocabulary_rows,
                                                         std::int32_t max_context, KvCacheStorage storage);

    // ---- the wide workspace's plan (candidates QG-01; design §19.3.7) ----
    // A prefill call wider than the Program's static arena runs in an arena lent from the expert frames. Its plan is
    // the arena's peak over the call's steps, found by running their own allocation code on a WorkspaceLayoutBuilder
    // (nothing launches) from the parameters, the fast paths and the KV storage alone, so it holds whatever the
    // Program's state, cache or stream: every allocation's guard reads those or the planned call's shape. Prefill
    // steps only (one sequence of two or more columns, no verification); not the lossless route. A planner
    // (Forward::planner) is built before the Program's state and expert cache exist and plans only; each result is
    // memoized per shape.
    struct PrefillPlan {
        std::int32_t columns   = 0;
        std::int32_t mtp_cells = 0;     // the MTP cells its finish writes (0: none)
        bool logits            = true;  // its finish writes the logits of its last column
        bool may_gate          = false; // a gated streamed call: its MoE also routes the copy-ahead's guess
        // The call trims its last layer (ForwardBatch::trim_last_layer). That layer's MoE takes none of the call's
        // carried buffers (MoeCarry), so on a bank whose routed experts' workspace is small it needs more than the
        // untrimmed layer: a 551-column call on Qwen4-35B-A3B's FP8 experts outgrew its untrimmed plan by 1.1 MiB
        // (GitHub #115).
        bool trim_last_layer   = false;
    };
    // run(): a chunk-major call.
    [[nodiscard]] std::size_t plan_run(const PrefillPlan& call);
    // run_split(): a pair call of a `head`- and a `tail`-column chunk.
    [[nodiscard]] std::size_t plan_split(std::int32_t head, std::int32_t tail);
    // A layer walk's steps: a chunk's embedding and every layer's layer_mixer; every layer's layer_moe over a group
    // of `columns` columns; a chunk's finish.
    [[nodiscard]] std::size_t plan_walk_mixer(std::int32_t columns);
    [[nodiscard]] std::size_t plan_walk_moe(std::int32_t columns);
    [[nodiscard]] std::size_t plan_walk_finish(std::int32_t columns, std::int32_t mtp_cells, bool logits);
    [[nodiscard]] static std::unique_ptr<Forward> planner(const Parameters& parameters, DeviceContext& device,
                                                          WorkspaceArena& work, std::int32_t max_context,
                                                          ForwardFastPaths fast_paths, KvCacheStorage storage);

private:
    struct PlanOnly {};
    // A planner: the parameters, fast paths and KV storage; no state, KV or experts (plans read none).
    Forward(PlanOnly, const Parameters& parameters, DeviceContext& device, WorkspaceArena& work, std::int32_t max_context,
            ForwardFastPaths fast_paths, KvCacheStorage storage);
    // A call's shape as its workspace allocations see it: what decides them besides the parameters, the fast paths
    // and the KV storage. Run mode derives it from the batch (call_shape), a plan from the planned call.
    struct CallShape {
        std::int32_t batch    = 1;
        std::int32_t width    = 0;
        bool verify           = false;
        bool bf16_rows        = false; // BF16 n-gram rows, read in place (no decoded embedding)
        bool trim_last_layer  = false; // ForwardBatch::trim_last_layer
        bool may_gate         = false; // plans: PrefillPlan::may_gate (run mode routes the guess when its stream says)
    };
    [[nodiscard]] CallShape call_shape(const ForwardBatch& batch) const;
    // finish()'s shape: the MTP cells it writes (0: none) and the logit columns (0: no logits).
    struct FinishShape {
        std::int32_t mtp_cells     = 0;
        std::int32_t logit_columns = 0;
        bool screened_head         = false;
    };
    // An attention call's shape (AttentionCall's, and the KV storage).
    struct AttentionShape {
        std::int32_t batch = 1;
        std::int32_t width = 0;
        bool kv_only       = false;
        bool key_records   = false;
        KvCacheStorage storage{};
    };
    // The routed experts' activation in this call: the bank's, but W4A4 in a prompt call of a bank whose prompt
    // calls run W4A4 (MoeConfig::a4_prompts; MoeParameters::prompt_scales). One expression for run and plan.
    [[nodiscard]] ops::offloaded_moe::ExpertActivation expert_call_activation(const MoeParameters& p) const noexcept;
    // The routed experts' wide route for this layer's bank (moe's, one expression for run and plan).
    [[nodiscard]] ops::offloaded_moe::WideA16 expert_wide_a16(const MoeParameters& p) const;
    [[nodiscard]] ops::offloaded_moe::NarrowA16 expert_narrow_a16(const MoeParameters& p) const;
    // The steps on an allocator A: WorkspaceArena runs them, WorkspaceLayoutBuilder plans their allocations (a plan
    // passes no batch, call or tap and launches nothing).
    template <class A> void run_impl(A& a, const ForwardBatch* batch, const CallShape& shape, const FinishShape& finish,
                                     Tensor* logits, const ForwardTap* tap);
    template <class A> void run_split_impl(A& a, const ForwardBatch* head, const ForwardBatch* tail, const CallShape& head_shape,
                                           const CallShape& tail_shape, Tensor& logits, const Tensor& draft_features,
                                           const std::function<void(std::uint32_t)>* at_split);
    template <class A> void embed_impl(A& a, const ForwardBatch* batch, Tensor& residual);
    // --loop-adapter (Parameters::loop): the anchor and the previous pass's output over a call's columns (empty without
    // a loop), and the loop's steps before visit `visit` (LoopVisitParameters) on the call's residual. The stack Ops
    // run in slices of at most ops' 64 columns, so a column's bytes do not depend on its call's width.
    struct LoopBuffers {
        Tensor anchor, previous;
    };
    template <class A> LoopBuffers loop_buffers(A& a, std::int32_t columns);
    template <class A>
    void loop_before(A& a, std::uint32_t visit, Tensor& residual, const LoopBuffers& buffers, bool prompt);
    // Whether visit `visit` starts with a loop step (loop_before: the anchor's copy, the entry or a mixer).
    [[nodiscard]] bool loop_step_at(std::uint32_t visit) const {
        return parameters_.loop && parameters_.loop->visits.at(visit).acts();
    }
    // --loop-prompt-split (LoopConfig::prompt_split): a prompt call runs the prelude, the core's pass 0 and the coda.
    // After a pass-0 core visit's mixer, split_state gives its layer's later visits that pass's state: an attention
    // visit writes its K/V and index keys from the same input (its weights are the stored layer's), a Gated DeltaNet
    // visit copies the convolution and recurrent states of the call's slot. The later passes then hold what the
    // reference's later prompt passes compute with their bridges off (entered from the anchor, no mixers).
    template <class A>
    void split_state(A& a, std::uint32_t visit, const ForwardBatch* batch, const CallShape& shape, const Tensor& xa,
                     const Tensor* xa_a8);
    // In such a call a pass-0 core visit's output stands for its stored layer's: the visit the drafter taps and the
    // hidden-state rows know it by (its layer's last visit), else `visit` itself.
    [[nodiscard]] std::uint32_t tap_visit(std::uint32_t visit) const noexcept {
        if (!split_call_) { return visit; }
        const LoopConfig& loop = *config_.loop;
        const LoopVisit& v     = loop.visits[visit];
        return v.layer >= loop.core_begin && v.layer < loop.core_end ? loop.visit_of(v.layer) : visit;
    }
    // A loop visit's low-rank updates of its projections (LowRankUpdates; Flash-Next's adapters): each target's
    // update of input x (BF16 [K, T] contiguous) added into its destination (the projection's output, BF16 or the
    // router's FP32 logits, over x's columns). Targets that share a down share its rank rows. Decode and verification
    // calls run slices of at most 64 columns (ops/loop.h), so a column's bytes do not depend on its round's width; a
    // prompt call runs wide slices (the loop's prompt rule, loop_before).
    // A --lora adapter's updates (the stored layer's, on every call of the layer) come after the loop visit's, through
    // lora_terms: the targets are one site's modules (LowRankUpdate::site).
    struct LowRankTarget {
        const std::optional<LowRankUpdate>* update;
        Tensor destination;
    };
    template <class A>
    void low_rank(A& a, const Tensor& x, std::span<const LowRankTarget> targets, cudaStream_t s);
    // A --lora site's terms where the projection took none in its epilogue (added after the projection's rounding):
    // U = A x of the site's stacked A (lora_shrink_site), then lora_add_terms. A column's bits do not depend on the
    // call's width or its place in it.
    template <class A>
    void lora_terms(A& a, const Tensor& x, std::span<const LowRankTarget> targets, cudaStream_t s);
    // The --lora site of the targets' fast-route modules (LowRankUpdate::site), or null where none is one.
    [[nodiscard]] static const LoraSite* lora_site_of(std::span<const LowRankTarget> targets);
    // The site's A as the current call reads it: every ops::lora_shrink of a call takes it from here. A call that may
    // hold selected and unselected lanes (--dynamic-lora, CutCall::Switched) masks the gated ranks of the unselected ones.
    [[nodiscard]] ops::LoraShrinkWeight lora_call_weight(const LoraSite& site) const;
    // A --lora site's U = A x (ops::lora_shrink over all of x's columns, BF16 [site rows, T]) in `a`'s current scope.
    template <class A>
    Tensor lora_shrink_site(A& a, const Tensor& x, const LoraSite& site, cudaStream_t s);
    // Each target's s B U over `u` (lora_shrink_site's) added into its destination (BF16, or the shared expert's FP32
    // score) by ops::lora_term_add, one launch per output type and eight targets.
    static void lora_add_terms(const Tensor& u, const LoraSite& site, std::span<const LowRankTarget> targets,
                               cudaStream_t s);
    // One module part of an adapted parent projection: its update (none: rows the adapter leaves alone) and its rows.
    struct LoraPart {
        const std::optional<LowRankUpdate>* update;
        std::int32_t rows;
    };
    // The term (ops::LoraAddend: the projection adds it in its epilogue, before its BF16 rounding) of a parent made of
    // `parts` in row order over `u` (lora_shrink_site's): a segment a part, adjacent parts of one U range and scale
    // merged; B from the parent's first row (a parent's B holds all of its rows: LoraSiteLayout). None when no part is
    // a fast-route module or the parts need more than the addend's four segments.
    [[nodiscard]] static std::optional<ops::LoraAddend> lora_parent(const Tensor& u, std::span<const LoraPart> parts);
    // An output projection (out_proj, o_proj, the shared expert's down) of x into y with its updates: a --lora
    // module's term in the projection's epilogue on a decode or verification call (at most kInvariantCallColumns
    // columns) where linear() has an adapter instance for it (linear_lora_supported), else after the projection
    // (lora_terms); then a loop visit's update (low_rank). Either update may be null or empty.
    template <class A>
    void project_output(A& a, const Tensor& x, const LinearParameters& p, Tensor& y,
                        const std::optional<LowRankUpdate>* lora, const std::optional<LowRankUpdate>* loop,
                        cudaStream_t s);
    // The low-rank updates the current layer's projections take, in the order they add: the --lora adapter's (`lora`,
    // the mixer's or MoE's parameters': in the projection's epilogue where it has an adapter instance, so first), then
    // the loop visit's (updates_); either may be null.
    [[nodiscard]] std::array<const LowRankUpdates*, 2> low_ranks(const LowRankUpdates* lora) const noexcept {
        return {call_updates(lora), updates_};
    }
    // The adapter's updates this call runs: in a call without a request that the gate selected the always-on adapter's, if there is one.
    [[nodiscard]] const LowRankUpdates* call_updates(const LowRankUpdates* lora) const noexcept {
        return !stock_lora_call() || lora == nullptr ? lora : lora->always;
    }
    template <class Pred>
    [[nodiscard]] static bool any_low_rank(const std::array<const LowRankUpdates*, 2>& sets, Pred pred) {
        for (const LowRankUpdates* u : sets) {
            if (u != nullptr && pred(*u)) { return true; }
        }
        return false;
    }
    template <class A> void layer_impl(A& a, std::uint32_t layer, const ForwardBatch* batch, const CallShape& shape,
                                       Tensor& residual, const ForwardTap* tap);
    template <class A> void layer_mixer_impl(A& a, std::uint32_t layer, const ForwardBatch* batch, const CallShape& shape,
                                             Tensor& residual, Tensor& xm, Tensor& inject,
                                             const MixerCapture* capture = nullptr);
    // DFlash2Tap::MixerInput: `xa` is layer `layer`'s mixer input over a chunk; when layer - 1 is a target layer, the
    // columns `capture` places in its features are copied there (a strided device copy, no kernel).
    void capture_mixer_input(std::uint32_t layer, const Tensor& xa, const MixerCapture& capture);
    template <class A> void layer_moe_impl(A& a, std::uint32_t layer, const ForwardBatch* batch, const CallShape& shape,
                                           const Tensor& xm, const Tensor& inject, Tensor& residual,
                                           std::int32_t route_columns, std::int32_t route_skipped, const CallChunks& chunks,
                                           TrimmedCall trimmed = {});
    // --gpu-step-trace: `part` of visit `layer` is launched. For work outside a graph (core/gpu_steps.h mark).
    void note_step(std::uint32_t layer, const char* part) const;
    // A lane's output injected into the residual streams: hyper_connection_inject, or with an --ablate cut on this
    // layer's lane (Parameters::ablate_cut) its cut inject. Without --ablate it is the plain inject, unchanged.
    // `batch`: the call whose columns `y` holds (all of them), for --dynamic-ablation's lane switch.
    void inject_lane(const Tensor& y, std::uint32_t layer, AblateParameters::Lane lane, const Tensor& inject,
                     Tensor& residual, cudaStream_t stream, const ForwardBatch* batch) const;
    // How the current call cuts (set_lane_cut): Always without dynamic ablation (the sidecar's cuts, or none without
    // --ablate), else None, All or Switched (per column, by the lane bytes).
    enum class CutCall : std::uint8_t { Always, None, All, Switched };
    [[nodiscard]] CutCall cut_call_for(const ForwardBatch& batch, bool eager) const;
    // A lane's cut at `layer` for the current call (cut_call_): inactive where it runs the plain inject; with the lane
    // switch over `batch`'s sequences when Switched (`batch` must then hold every column the inject writes).
    [[nodiscard]] ops::DirectionCut ablate_cut(std::uint32_t layer, AblateParameters::Lane lane,
                                               const ForwardBatch* batch) const;
    template <class A> void finish_impl(A& a, const ForwardBatch* batch, const FinishShape& shape, Tensor& residual,
                                        Tensor* logits, const MixerCapture* capture = nullptr);
    template <class A> void ple_impl(A& a, const PleParameters& p, Tensor& residual, const ForwardBatch* batch,
                                     const CallShape& shape);
    template <class A> Tensor ple_embedding_impl(A& a, const PleParameters& p, const ForwardBatch* batch,
                                                 const CallShape& shape, std::int32_t columns);
    // A mix takes hc_routes (--a8-activations' Q8Int8 reaches its prefill route in prefill calls).
    template <class A> Tensor mix_impl(A& a, const HyperConnectionParameters& p, const Tensor& residual, Tensor* inject,
                                       Tensor* into = nullptr);
    // Whether `p`'s mix of T columns takes the attention half's inject itself (ops::hyper_connection_mix_takes_inject).
    [[nodiscard]] bool mix_takes_inject(const HyperConnectionParameters& p, std::int32_t T) const;
    // The attention half's inject (inject_lane) of the mixer output y, then the MLP half's mix of `p` (into `into` when
    // given). Where that mix takes the inject and no --ablate cut acts on the lane, one Op does both
    // (ops::hyper_connection_inject_mix): the residual is read once.
    template <class A> Tensor inject_mix_impl(A& a, const Tensor& y, std::uint32_t layer, const HyperConnectionParameters& p,
                                              Tensor& inject, Tensor& residual, const ForwardBatch* batch, Tensor* into);
    template <class A> Tensor mix_mixer_input_impl(A& a, const BlockParameters& block, Tensor& residual, Tensor& inject,
                                                   Tensor& x_a8);
    // `capture`: where the call's columns' features land (a DSpine2 drafter's index queries are its rows).
    template <class A> Tensor mixer_impl(A& a, std::uint32_t layer, const ForwardBatch* batch, const CallShape& shape,
                                         const Tensor& xa, const Tensor* xa_a8, const MixerCapture* capture = nullptr);
    // A DSpine2 drafter's rows [row, row + rows) of the feature columns `capture` holds of a chunk of T columns whose
    // last `tail` columns the source holds (tail = T: every column): the destination view (empty where none) and the
    // first source column it takes.
    [[nodiscard]] std::pair<Tensor, std::int32_t> dspine2_rows(const MixerCapture& capture, std::int32_t T,
                                                               std::int32_t tail, std::int32_t row,
                                                               std::int32_t rows) const;
    template <class A> Tensor gdn_impl(A& a, const GdnParameters& p, const Tensor& x, std::uint32_t index,
                                       const ForwardBatch* batch, const CallShape& shape, const Tensor* x_a8);
    struct AttentionCall;
    [[nodiscard]] static FinishShape finish_shape(const ForwardBatch& batch, const Tensor* logits);
    [[nodiscard]] static AttentionShape attention_shape(const AttentionCall& call);
    template <class A> Tensor attention_impl(A& a, const AttentionParameters& p, const Tensor& x, const AttentionCall* call,
                                             const AttentionShape& shape, const Tensor* x_a8);
    template <class A> Tensor moe_impl(A& a, const MoeParameters& p, const Tensor& x, std::uint32_t layer,
                                       Tensor* route_tap, const ForwardBatch* batch, const CallShape& shape,
                                       std::int32_t route_columns, const Tensor* inject, Tensor* residual,
                                       std::int32_t route_skipped, const Tensor* streams, const CallChunks& chunks,
                                       TrimmedCall trimmed = {});
    template <class A> void mtp_block_impl(A& a, const MtpCall* call, std::int32_t columns, bool kv_only, Tensor& rows);
    // A memoized plan (`kind` names the plan function).
    template <class F> std::size_t memoized(int kind, std::int32_t a, std::int32_t b, std::int32_t c, const F& plan);

    // Head logits are FP32, or BF16 on the lossless route (lossless_linear rounds each exact sum once).
    [[nodiscard]] bool head_logits_dtype(const Tensor& logits) const noexcept {
        return logits.dtype == DType::FP32 || (config_.lossless && logits.dtype == DType::BF16);
    }
    // The call's PLE embedding (BF16 [embed, T]): its n-gram rows, decoded exactly and rounded to BF16.
    Tensor ple_embedding(const PleParameters& p, const ForwardBatch& batch);
    // The layer's routed-expert source without a call's scheduling (frames, host records, staging, the
    // CPU channel, the SSD tier, the bank's formats).
    [[nodiscard]] ops::MoeExpertSource expert_source(const MoeParameters& p, std::uint32_t layer) const;
    // The --lossless route (forward_lossless.cpp; docs/maintainer/lossless-route.md §2a, §3a): every
    // operation correctly rounded, a scored window per call or (ForwardBatch::lossless_keys) the cache form.
    void check_lossless_call(const ForwardBatch& batch) const;
    void lossless_project(const Tensor& x, const LinearParameters& p, std::int32_t row_begin, std::int32_t rows,
                          Tensor& out, std::int32_t out_row);
    // Projections of one input (rows of a LinearParameters, or of a plain Weight) that share its encode:
    // those with the same input permutation run as one ops::lossless_linear_shared call.
    struct LosslessPart {
        const LinearParameters* p = nullptr; // or
        const Weight* weight      = nullptr;
        std::int32_t row_begin    = 0;
        std::int32_t rows         = 0;
        Tensor* out               = nullptr;
        std::int32_t out_row      = 0;
    };
    void lossless_project_shared(const Tensor& x, std::span<const LosslessPart> parts);
    // A --lora adapter's updates of projections of x, each added to its rounded output (PEFT's FP32 adapter path, each
    // operation correctly rounded): one ops::lossless_lora_shrink a down (q_proj's query and gate share one), then
    // ops::lossless_lora_add each target. Absent updates are skipped.
    struct LosslessLoraTarget {
        const std::optional<LowRankUpdate>* update = nullptr;
        Tensor* destination                        = nullptr;
    };
    void lossless_lora(const Tensor& x, std::span<const LosslessLoraTarget> targets);
    Tensor lossless_mix(const HyperConnectionParameters& p, const Tensor& residual, Tensor* inject);
    void lossless_ple(const PleParameters& p, Tensor& residual, const ForwardBatch& batch);
    Tensor lossless_gdn(const GdnParameters& p, const Tensor& x, std::uint32_t index, const ForwardBatch& batch);
    Tensor lossless_attention_block(const AttentionParameters& p, const Tensor& x, std::uint32_t index,
                                    const ForwardBatch& batch);
    Tensor lossless_cached_attention(const AttentionParameters& p, const Tensor& qn, const Tensor& kn, const Tensor& v,
                                     const Tensor& iqn, const Tensor& ik, const Tensor& inv_freq, std::uint32_t index,
                                     const ForwardBatch& batch);
    Tensor lossless_moe(const MoeParameters& p, const Tensor& x, std::uint32_t layer);
    void lossless_layer(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual);
    // The final mixer and the LM head over residuals (BF16 [S*H, n]) into FP32 logits [V, n].
    void lossless_head(const Tensor& residuals, Tensor& logits);
    // The block's mixed input (into `into` when given, else the workspace): mix_impl on the call's arena.
    Tensor mix(const HyperConnectionParameters& p, const Tensor& residual, Tensor* inject, Tensor* into = nullptr);
    // mix_mixer_input_impl: the attention half's mix, and (--a8-activations, where it applies) its mixer input
    // projection's 8-bit columns into x_a8 (empty otherwise).
    [[nodiscard]] std::vector<ops::GgmlSegment> mixer_input_segments(const BlockParameters& block) const;
    // mixer_impl: the layer's token mixer (GDN or QSA attention) over its mixed input (and, when given, the 8-bit
    // columns of its GGUF input projection, mix_mixer_input's).
    // INFERNIX_TMP_ACTIVATION_SCAN: scans a prefill call's projection input (no-op when off).
    void scan_input(const Tensor& x, std::uint32_t layer, ActivationScan::Site site);
    // attention_impl: one QSA block's attention through `layer` and `tails`. Index keys go to `key_records` when
    // set (verification and MTP catch-up: tails unchanged) or advance the tails when update_tails;
    // kv_only stops after the K/V and index-key writes and returns an empty tensor.
    struct AttentionCall {
        const ops::QsaKVLayer& layer;
        Tensor& tails;
        Tensor key_records;
        bool update_tails = true;
        bool kv_only      = false;
        const Tensor& positions;
        const Tensor& rope_positions;
        const Tensor& block_start_rope;
        const Tensor& slots;
        const Tensor& table_rows;
        std::int32_t batch = 0, width = 0;
        std::int32_t context_bound = 0; // ForwardBatch::context_bound
        // BF16 view [index rows, n] at its nb[1] pitch (or empty): the prepared index queries of the call's columns
        // [index_query_column, index_query_column + n).
        Tensor index_query_out;
        std::int32_t index_query_column = 0;
        PagedKVWindowView held; // ops::QsaKVLayer::held
        const ops::PackedRows* packed = nullptr; // ForwardVerify::packed
    };
    // moe_impl: `route_columns` >= 0: a layer walk's grouped call, whose route log keeps its last that many
    // columns. With inject and residual, the output is injected into the residual streams (and not
    // returned).
    // `route_skipped` (layer_moe's): the route log's leading -1 columns before the call's own.
    // `streams`: the call's residual streams as x was mixed from them (before this MoE's inject), the copy-ahead's guess
    // input; a gated call without them copies nothing ahead.
    void wait_layer(const ForwardBatch& batch, std::size_t entry);
    void weights_ahead(std::uint32_t layer, std::int32_t columns);
    bool ahead_open_ = false; // the call has forked ForwardExperts::ahead_stream
    // mtp_block_impl: the MTP block over `rows` (BF16 [S*H, columns]); a plan covers its K/V-only form.
    // The dense projections' route flags for the current call: ForwardFastPaths::prefill_routes
    // (ggml-bf16-prefill, f16-accumulate-prefill, --a8-activations' prefill routes) only in eager calls
    // (prefill chunks, forced tokens), so decode and verification rounds keep their routes whatever their
    // column count.
    [[nodiscard]] ops::LinearRoutes dense_routes() const noexcept;
    // The routes a hyper-connection mix takes: --a8-activations' Q8Int8 in prefill calls (ForwardFastPaths::a8_hc_prefill).
    [[nodiscard]] ops::LinearRoutes hc_routes() const noexcept;

    const Parameters& parameters_;
    const TextConfig& config_;
    DeviceContext& device_;
    WorkspaceArena& work_;
    ForwardState state_;
    ForwardKV kv_;
    ForwardExperts experts_;
    std::int32_t max_context_;
    // The selected fast paths (program/fast_paths.h); all off on the exact route.
    ForwardFastPaths fast_;
    KvCacheStorage storage_{}; // the attention blocks' KV storage (a plan's AttentionShape)
    std::map<std::tuple<int, std::int32_t, std::int32_t, std::int32_t>, std::size_t> plans_; // memoized plans
    ops::PreparedRope rope_; // the text rotation (YaRN-scaled when the factor is above 1)
    std::vector<std::uint32_t> draft_taps_; // the DFlash2 drafter's target layers (empty without it)
    DFlash2Tap draft_tap_ = DFlash2Tap::StreamMean; // what each target layer gives
    // A DSpine2 drafter (config().dspine2): its features hold the taps, then the final hidden and the index queries
    // (ops::kDSpine2FeatureRows); feature_rows_ is the feature column's height either way.
    bool dspine2_                = false;
    std::int32_t feature_rows_   = 0;
    std::uint32_t dspine2_index_first_ = 0; // the compact index of the first attention layer it reads (layer 23)
    void bind_draft_taps(); // the bound drafter's taps (DFlash2 or DSpine2) and feature height
    // INFERNIX_TMP_ACTIVATION_SCAN (activation_scan.h): null when off; the layer mixer() last entered.
    std::unique_ptr<ActivationScan> scan_;
    std::uint32_t scan_layer_ = 0;
    bool eager_chunk_ = false;
    bool reply_call_  = false; // ForwardBatch::reply_tokens, for the length of run()
    // The call runs its loop's core once (LoopConfig::prompt_split on a prompt call): see split_state and tap_visit.
    bool split_call_ = false;
    // The low-rank updates of the visit whose mixer and MoE layer_impl runs (LoopVisitParameters::updates), else null:
    // set around those two calls only, so the MTP block's attention after the last layer never reads them.
    const LowRankUpdates* updates_ = nullptr;
    bool experts_marked_ = false; // moe_impl recorded ahead_events[0] behind its experts, for the next weights_ahead
    // A prompt call's MoE combine left for the next layer's attention mix (ops::hyper_connection_combine_mix), which
    // folds it into its norm: the residual streams are read and written once. The buffers live for the whole
    // Forward::run_impl call (beyond a layer's workspace scope) and each layer's MoE writes its outputs into them in
    // place; `enabled` only inside that call. A layer defers its combine only where the next layer's mix takes it
    // (combine_mix_takes) and nothing reads the residual between; otherwise it combines at once (moe_combine_inject).
    struct MoeCarry {
        bool enabled = false;
        bool pending = false;
        Tensor inject;                // FP32 [S, T]: every layer's inject coefficients (the pending ones are read first)
        Tensor outputs;               // BF16 [H, (top_k + shared job) * T]
        Tensor weights;               // FP32 [top_k, T]
        Tensor gate;                  // FP32 [T]
        Tensor shared;                // BF16 [H, T]: the dense shared expert's output (unused with a shared job)
        Tensor ids, expert_h;         // with a --lora adapter's down terms on experts: I32 [top_k, T], BF16 [I, (top_k + shared job) * T]
        ops::MoeCombinePending moe;   // the deferred combine's operands
    } carry_;
    [[nodiscard]] bool combine_mix_takes(const HyperConnectionParameters& p, std::int32_t T) const;
    const std::uint8_t* lane_cut_device_ = nullptr; // set_lane_cut
    const std::uint8_t* lane_cut_host_   = nullptr;
    CutCall cut_call_                    = CutCall::Always;
    ops::LoraLaneMask lora_lanes_{}; // device mapping for a switched decode or verification batch
    [[nodiscard]] bool stock_lora_call() const noexcept {
        return cut_call_ == CutCall::None && parameters_.model.options().dynamic_lora;
    }
    // A gated call's layer routing on the host: the dispatch offsets (pinned I32 [2 (E + 1)]: the
    // layer's, then the copy-ahead's guessed columns of the next layer's experts), the event that lands them, the
    // per-expert columns and CPU marks derived from them, the columns the CPU split prices (those copied ahead
    // masked) and the guessed columns.
    PinnedHostBuffer split_offsets_{1};
    cudaEvent_t split_ready_ = nullptr;
    // GdnHeadNorm::arrivals of the recurrence calls, for up to kGdnArrivalRows sequences.
    static constexpr std::int32_t kGdnArrivalRows = 64;
    DeviceBuffer gdn_arrivals_;
    std::vector<std::int32_t> split_columns_;
    std::vector<std::uint8_t> split_cpu_;
    std::vector<std::int32_t> split_priced_;
    std::vector<std::int32_t> guess_columns_;
    // The CPU-served and streamed experts of gated calls (diagnostics).
    std::uint64_t split_cpu_experts_ = 0, split_streamed_experts_ = 0;

public:
    struct SplitStats {
        std::uint64_t cpu_experts      = 0;
        std::uint64_t streamed_experts = 0;
    };
    [[nodiscard]] SplitStats split_stats() const noexcept { return {split_cpu_experts_, split_streamed_experts_}; }
};

} // namespace infernix::models::qwen4::execution
