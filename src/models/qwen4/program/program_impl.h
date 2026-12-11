#pragma once

#include "models/qwen4/program/program.h"

#include "core/arena.h"
#include "core/cuda_vmm.h"
#include "core/cyclic_kv_cache.h"
#include "core/vmm_arena.h"
#include "core/decode_graph.h"
#include "core/round_clock.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/link_probe.h"
#include "core/linear_attention_state.h"
#include "core/nvtx.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"
#include "core/tensor.h"
#include "core/vram_budget.h"
#include "core/weight_view.h"
#include "models/ablate/gate.h"
#include "models/ablate/request_gate.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/ngram_proposer.h"
#include "models/qwen3_5/program/ngram_tree.h"
#include "models/qwen4/execution/dflash2.h"
#include "models/qwen4/execution/forward.h"
#include "models/qwen4/program/ngram_tree_testing.h"
#include "models/qwen4/program/mult_miss_plan.h"
#include "models/qwen4/program/prefix/test_taps.h"
#include "runtime/speculative/draft_length.h"
#include "models/qwen4/execution/parameters.h"
#include "models/qwen4/frontend/ngram_hash.h"
#include "models/qwen4/expert_offload.h"
#include "runtime/expert_offload/placement.h"
#include "models/qwen4/program/calibrated_order.h"
#include "runtime/expert_offload/drafter_pool.h"
#include "runtime/expert_offload/ram_monitor.h"
#include "models/qwen4/program/ngram_volume.h"
#include "models/qwen4/program/prefix/call_plan.h"
#include "models/qwen4/program/prefix/pause_capture.h"
#include "models/qwen4/program/prefix/prefix_cache.h"
#include "models/qwen4/program/prefix/state_image.h"
#include "models/qwen4/program/rope_positions.h"
#include "models/qwen4/program/vision_window.h"
#include "models/qwen3_5/execution/vision_tower.h"
#include "models/qwen3_5/execution/vision_weight_stream.h"
#include "models/qwen3_5/program/vision_control.h"
#include "ops/offloaded_sparse_moe/cpu/fetch_channel.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/gdn_replay.h"
#include "infernix/ops/ple.h"
#include "infernix/ops/qsa.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/token_constraint.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace infernix::models::qwen4 {
namespace detail {

// A prompt with media: its items' control plan and the encode window it needs (design §19.3.2).
struct VisionAdmission {
    qwen3_5::VisionControlPlan control;
    VisionWindowPlan window;
};

// A TokenConstraint compiled for ops::constrain_logits: its distinct multi-token sets (written into
// the lane's set columns when it is first constrained) and each output step's descriptor relative to
// the lane (a set index, or the forced-token encoding -2 - token), and each step's observed tokens
// (empty when the request observes nothing).
struct ConstraintPlan {
    std::vector<std::vector<TokenId>> sets;
    std::vector<std::int32_t> steps;
    std::vector<std::vector<TokenId>> observe;
    bool capture_logits  = false; // TokenConstraint::capture_logits
    std::uint64_t serial = 0; // unique per planned request: a lane's uploaded sets name their plan
};

// --dynamic-ablation (docs/ablate.md#dynamic-ablation; dynamic_ablation.cpp): a user message's end in a prompt.
using GateTurn = ablate::GateTurn;

// A request's gate (models/ablate/request_gate.h), as planned from the decision table and then carried by its lane and a
// pause, with the prompt keyed for the cut (its blocks and snapshots apart from the stock model's): set once the
// request is cut.
struct AblationGate : ablate::RequestGate {
    std::shared_ptr<const qwen3_5::PreparedPromptData> cut_prompt;
};

struct BasePlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::vector<TokenId> readout_tokens;               // read at the prompt's frontier (/v1/decide)
    std::shared_ptr<const ConstraintPlan> constraint;  // null: unconstrained
    std::uint32_t pages     = 0; // KV page groups the request needs at most (its extent)
    std::uint32_t positions = 0; // the extent: prompt + effective output, at most max_context
    bool reuse              = false; // the prefix cache may resume and publish this request
    std::shared_ptr<const VisionAdmission> vision;
    std::shared_ptr<const PreparedPrompt> prompt; // the request's prompt, moved in by plan_request
    AblationGate ablation; // --dynamic-ablation: the gate as the decision table left it at planning
};

// The copy-on-write source of a resume (design §19.3.1, rule MR6): the snapshot's tail page (the
// frontier inside a block), the anchor block when its last MTP cell encodes another continuation,
// or none.
enum class PrefixCow : std::uint8_t { None, Tail, Anchor };

// What a resume source shows about the conversation (design §19.3.1, "Forward snapshots"): its prompt
// continued an endpoint (the client echoes its generated turns, so the next turn resumes after this
// one's endpoint), continued only a generation opener (it does not: the next turn resumes at this one's
// opener), or neither (a first turn, a shared boundary, the root).
enum class PrefixFollow : std::uint8_t { Unknown, Endpoint, Opener };

// A resume source chosen by the quote: a snapshot at `frontier` over `path`, or the root.
struct PrefixSelection {
    std::optional<runtime::prefix_cache::SnapshotRef> snapshot;
    PrefixFollow follow    = PrefixFollow::Unknown;
    std::vector<runtime::prefix_cache::NodeRef> path; // matched blocks up to the snapshot's anchor
    std::uint32_t frontier = 0;
    std::uint32_t shared   = 0; // leading blocks mapped from the cache
    PrefixCow cow          = PrefixCow::None;
    std::uint32_t need     = 0; // pages the admission newly takes (private + restored)
    bool image_restore     = false;
    std::vector<std::uint32_t> existing; // frontiers of every matched snapshot (tap spacing)
    std::uint32_t cached_tokens = 0;     // the prompt prefix held as cached blocks (diagnostics)
    prefix::CallPlan plan;               // the suffix's prefill calls and taps from `frontier`
};

// One lane's prefix-cache state.
struct LanePrefix {
    bool reuse = false;
    std::vector<runtime::prefix_cache::NodeRef> path; // pinned once each: mapped, then published blocks
    std::uint32_t page_base = 0;                       // logical block of lane.pages[0]
    std::uint32_t deepest   = 0;                       // frontier of the lineage's deepest snapshot
    std::uint32_t reused    = 0;
    std::optional<runtime::prefix_cache::SnapshotRef> resume;
    std::optional<prefix::RestoreTicket> restore;     // the first call waits on it per layer
    std::uint64_t capture          = 0;               // its copy-out gates the next call per layer
    // The current request has captured (its first capture superseded the resume snapshot). `capture`
    // may still name an earlier request's capture on this slot (its copy-out must land before the slot
    // is rewritten).
    bool captured                  = false;
    std::uint64_t resident_capture = 0;               // the endpoint the slot still holds
    // The endpoint is captured however close it lies past the deepest snapshot (PrefixFollow: the next
    // turn may resume there).
    bool close_endpoint = false;
    // What the request's source showed of its conversation, and whether the request resumed from an endpoint
    // (StateImageHeader::lineage_echo of its captures). A paused request's resume keeps its first binding's.
    PrefixFollow follow = PrefixFollow::Unknown;
    bool lineage_echo   = false;
    std::vector<runtime::prefix_cache::PlannedTap> taps;
    // A tap refused for room is queued again (prefix_retry_tap); its capture at a later boundary counts in
    // taps_retried.
    bool retried_tap = false;
    std::vector<runtime::prefix_cache::TapHint> hints;
    std::vector<runtime::prefix_cache::TapExclusion> exclusions; // Vision spans: no snapshot inside
    // Block lookup hashes: the prompt's, extended by publication over the generated blocks; the
    // prompt's cumulative Vision keys, and the key every block after the prompt carries.
    std::vector<std::uint64_t> hashes, extras;
    std::uint64_t trailing_extra = 0;
    // The admission's diagnostics: the prompt prefix held as cached blocks, and the bytes its
    // restore copied back from the Host tier.
    std::uint32_t cached_tokens  = 0;
    std::uint64_t restored_bytes = 0;
    // What the current request published that a non-finite failure withdraws (prefix_withdraw;
    // hybrid-prefix-cache-spec §7.8): the blocks whose Device copy is its page, and its captures
    // before the latest (`capture`). `withdraw` marks that failure (set by the commit that releases
    // its row); `saves` counts the cache file's saves at admission.
    std::vector<runtime::prefix_cache::NodeRef> owned;
    std::vector<std::uint64_t> captures;
    // The resume snapshot its first capture superseded: the withdrawal restores it (superseded snapshots are
    // evicted first), so a resend resumes from it.
    std::optional<runtime::prefix_cache::SnapshotRef> superseded;
    bool withdraw       = false;
    // The request was cancelled or failed before its end: its endpoint is no state its conversation continues.
    bool abandoned      = false;
    std::uint64_t saves = 0;
};

struct QuoteImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::uint32_t pages = 0;
    std::uint32_t lane  = 0;
    std::optional<PrefixSelection> prefix;
    std::shared_ptr<const VisionAdmission> vision;
};

// A media prompt's encode window and handoff (design §19.3.2): filled at reserve, encoded over
// admission steps, released once the prompt's last call is enqueued or the lane is released.
struct LaneVision {
    std::shared_ptr<const VisionAdmission> admission;
    qwen3_5::VisionControl control;            // the encoded items' controls
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads; // per encoded item
    std::vector<std::uint32_t> visual;         // the encoded visual tokens' positions, ascending
    ExpertResidency::FrameLease lease;         // the handoff (W), or handoff and window (L)
    Tensor handoff;                            // BF16 [out, V_encoded]
    std::unique_ptr<qwen3_5::execution::VisionWeightStream> stream;
    std::optional<qwen3_5::execution::VisionParameters> weights; // the stream's rebased view
    std::unique_ptr<qwen3_5::execution::VisionPassLayout> layout;
    std::unique_ptr<qwen3_5::execution::VisionTowerPass> pass;
    std::optional<CudaEventTimer> timer;
    bool encoded = false;
};

struct ContractAccess {
    static SequenceHandle make_sequence(const void* owner, std::uint32_t lane, std::uint64_t epoch) noexcept {
        SequenceHandle out;
        out.owner_ = owner;
        out.lane_  = lane;
        out.epoch_ = epoch;
        return out;
    }
    static const void* owner(const SequenceHandle& h) noexcept { return h.owner_; }
    static std::uint32_t lane(const SequenceHandle& h) noexcept { return h.lane_; }
    static std::uint64_t epoch(const SequenceHandle& h) noexcept { return h.epoch_; }

    static PendingBatch make_pending(const void* owner, std::uint64_t transaction,
                                     std::span<const SequenceHandle> rows, std::span<const TokenId> tokens,
                                     runtime::ExecutionTiming timing, std::span<const std::int32_t> counts = {},
                                     std::uint32_t stride = 1) {
        PendingBatch out;
        out.owner_       = owner;
        out.transaction_ = transaction;
        out.row_count_   = rows.size();
        for (std::size_t i = 0; i < rows.size(); ++i) { out.rows_[i] = rows[i]; }
        out.tokens_     = tokens;
        out.row_counts_ = counts;
        out.row_stride_ = stride;
        out.timing_     = timing;
        return out;
    }
    static void set_row_failure(PendingBatch& p, std::size_t row, runtime::PendingRowFailure failure) noexcept {
        p.row_failures_[row] = failure;
    }
    static const void* owner(const PendingBatch& p) noexcept { return p.owner_; }
    static std::uint64_t transaction(const PendingBatch& p) noexcept { return p.transaction_; }
    static std::span<const SequenceHandle> rows(const PendingBatch& p) noexcept {
        return {p.rows_.data(), p.row_count_};
    }
    static void consume(PendingBatch& p) noexcept {
        p.owner_       = nullptr;
        p.transaction_ = 0;
        p.row_count_   = 0;
        p.tokens_      = {};
        p.row_counts_  = {};
        p.row_stride_  = 0;
    }
};

using Clock = std::chrono::steady_clock;

inline std::size_t align(std::size_t v) { return (v + 255) / 256 * 256; }

// Per-call inputs staged through pinned memory, one device copy. Decode and verification rounds
// upload only the prefix before `ngram` plus their rows (io_prefix), so every array they read,
// the RoPE positions and pooled-block starts included, precedes `ngram`. `rope` holds a call's
// [columns, 3] axis-major RoPE positions, `block_rope` its [batch, 3] block starts; `mtp_rope` and
// `mtp_block_rope` the MTP chunk's per sub-chunk (execution::MtpChunk). `gate` is the U32 a gated
// verification round's rows wait for (design §12.3): it precedes `ngram`, so the round uploads it
// with the prefix and its rows go through the gate instead.
struct IoLayout {
    std::size_t ids = 0, positions = 0, rope = 0, block_rope = 0, slots = 0, rows = 0, columns = 0, gate = 0, divisor = 0,
                ngram = 0,
                mtp_ids = 0, mtp_cells = 0, mtp_rope = 0, mtp_block_rope = 0, vision_columns = 0,
                mtp_vision_columns = 0, bytes = 0;
};
// The widest tail chunk of a pair call (ProgramImpl::pair_step): a CPU-served call's width.
inline constexpr std::int32_t kPairTailColumns = 8;

// A request's verification rounds whose rows were read behind the n-gram gate, and those reads.
struct GateTraffic {
    std::uint64_t rounds = 0, reads = 0, read_ns = 0;
};
inline constexpr std::size_t kGateStatsBytes     = 16;          // per lane: U64 wait ns, U64 waits
inline constexpr std::uint64_t kSlowGatedReadNs  = 100000000;   // a gated round's reads warn past 100 ms

// Device I32 arrays of a verification round, each with room for every lane and width; `gate` is the
// commit gate's expected word (CommitGate), uploaded with everything before `licensed`.
struct SpecLayout {
    std::size_t target = 0, drafts = 0, extents = 0, lengths = 0, anchors = 0, gate = 0, licensed = 0, counts = 0,
                accepted = 0, commit = 0, words = 0;
};

// I32/FP32 words of an n-gram tree round's acceptance (one row, N = the tree's most columns): the target
// argmax [N], drafts [N - 1], candidates and FP32 laws [16, N - 1], the extent, round length and anchor, the
// tree row (ops::SpeculativeTreeRow), then the outputs: licensed tokens [N], count, accepted drafts, accepted
// path [N] and branch. Everything before `licensed` is uploaded per round, everything from it read back.
// With DFlash2 trees, the builder's ancestor masks [N], live columns [1] and tree extent [1] (N - 1) follow.
struct TreeIo {
    std::size_t target = 0, drafts = 0, candidates = 0, q = 0, extents = 0, lengths = 0, anchors = 0, row = 0,
                licensed = 0, counts = 0, accepted = 0, path = 0, branch = 0, masks = 0, valid = 0, current = 0,
                words = 0;
};

// A tree round's paths together verify at most this many columns (verify_paths; DeviceLayout::tree_pages).
inline constexpr std::int32_t kTreeRoundColumns = 16;

// I32 MTP drafter io: chain ids [B], cells [K, B], per draft step the cells' RoPE positions and
// pooled-block starts [K][3][B] (axis-major per step), the draft rows' state slots and table rows
// [B] each, the one-row round's FP32 cumulative threshold [1] (MtpCumulative),
// drafts [K, B], catch-up ids [W, B], gather columns [B], catch-up cells [W, B], the
// drafts' FP32 log-probabilities [K, B]. Everything before `drafts` is uploaded per draft round.
// Sampled drafts add, per draft step, the head's top ranks and their FP32 log-probabilities
// [kSampledDraftRanks, B] and the proposal's candidates and FP32 q [16, B] (step j at j * rows * B),
// then the verify layout of candidates and q [16, W - 1, B], then the draft rows' samplers
// (ops::SamplingConfig [B], 8-byte aligned). The draft's slots, rows and samplers are its own, so a
// draft never shares an input with the target's io.
struct MtpIo {
    std::size_t ids = 0, cells = 0, rope_cells = 0, block_rope_cells = 0, slots = 0, rows = 0, cumulative = 0,
                drafts = 0, up_ids = 0, gather = 0, up_cells = 0, logprobs = 0, sample_rows = 0, sample_logprobs = 0,
                draft_candidates = 0, draft_q = 0, verify_candidates = 0, verify_q = 0, configs = 0, words = 0;
};

// I32 DFlash2 drafter io (FP32 words where noted): per row its anchor, frontier, live block columns
// and ring lane [L] (L lanes; a round of B rows uses the first B of each); the block's ids and
// positions [W, L] (W = drafts + 1); the drafts [K, L] and their FP32 selector probabilities [K, L],
// their candidates and FP32 laws [16, K, L];
// the verification layout of candidates and laws [16, V - 1, L] (V the widest round: a round
// verifying fewer drafts than proposed, n-gram rows' one-hot laws); then a prefill call's, forced
// tokens' or layer walk's context positions [window], its count and its lane. Everything before `ids`
// is uploaded per proposal.
// With DFlash2 trees, a one-row proposal's kept lattice follows: its FP32 head scores [16, K] and BF16 selector
// projection [rank, K] (DFlash2ProposalCall::lattice_scores, lattice_projected).
struct DFlash2Io {
    std::size_t anchors = 0, frontiers = 0, valid = 0, slots = 0, ids = 0, positions = 0, drafts = 0, confidence = 0,
                candidates = 0,
                q = 0, verify_candidates = 0, verify_q = 0, context_positions = 0, context_count = 0, context_slot = 0,
                lattice_scores = 0, lattice_projected = 0, words = 0;
};

// Sampled MTP drafts (sampled-mtp-drafts) draw from the draft head's four most probable tokens:
// measured against 8 and 16 at T 1.0 / top-p 0.95 / top-k 20 (design §19.3.24).
inline constexpr std::int32_t kSampledDraftRanks = 4;

// Every fixed device allocation of a Program and the layouts in it (design §19.3.7). One function
// (ProgramImpl::plan_device) computes it from the options and the configuration alone: before the
// weights are read, for the startup check, and in the constructor, which allocates exactly it.
struct DeviceLayout {
    std::int32_t lanes = 0, token_domain = 0, head_rows = 0, chunk = 0, mtp_k = 0, max_width = 1, columns = 0,
                 pages_per_row = 0, mtp_columns = 0;
    // The widest rounds decode() forms (ProgramImpl::verify_rows / verify_columns / round_columns): the rows and
    // columns of its widest verification (0 without speculation), and every round's columns.
    std::int32_t verify_rows = 0, verify_columns = 0, round_columns = 0;
    // N-gram trees (ProgramOptions::ngram_tree_nodes): the most paths (verification rows) and columns of a tree
    // round, 0 without them; the rows a round's io holds (the lanes, or a tree round's paths); the side rows'
    // copy-on-write KV pages and the tree's acceptance io (its gathered logits are workspace).
    std::int32_t tree_paths = 0, tree_nodes = 0, io_rows = 0;
    std::uint32_t tree_pages = 0;
    TreeIo tree_io;
    // The chains' widest round (1 + the most drafts of a copy, MTP or DFlash2 chain), which bounds every chain and
    // copy; max_width is wider only with DFlash2 trees. Each tree kind's paths and nodes (0 without it; the
    // tree_ fields above are their maxima): n-gram trees (ProgramOptions::ngram_tree_nodes) and DFlash2 trees
    // (ProgramOptions::draft_tree_nodes), and the columns a DFlash2 tree round's paths verify together at most
    // (kTreeRoundColumns on resident experts, kOffloadedTreeColumns on offloaded ones).
    std::int32_t chain_width = 1;
    std::int32_t ngram_tree_paths = 0, ngram_tree_nodes = 0, neural_tree_paths = 0, neural_tree_nodes = 0;
    std::int32_t neural_tree_columns = 0;
    bool mtp = false;
    std::uint32_t kv_pages = 0, kv_layers = 0;
    std::uint64_t record_stride = 0; // the largest expert record
    std::uint64_t frame_bytes   = 0; // the expert cache's average frame
    LinearAttentionStatePoolLayout gdn;
    DeviceKVPagePoolLayout pool;
    KVExecutionTableLayout tables;
    GdnReplayRecordLayout records;
    IoLayout io;
    SpecLayout spec;
    MtpIo mtp_io;
    std::size_t gdn_bytes = 0, ple = 0, tails = 0, kv = 0, records_bytes = 0, ple_records = 0, qsa_records = 0;
    // The vq2/k4v2 exact window of every KV layer and lane (prefix::KvWindowGeometry; zero otherwise).
    std::size_t window = 0;
    std::size_t logits32 = 0, logits16 = 0, token_counts = 0, work = 0, staging = 0;
    // A pair call's tail chunk: its staged inputs' own image (the io prefix of kPairTailColumns columns).
    std::size_t pair_io = 0;
    // A prompt call's token embeddings gathered beside the call before it (ProgramImpl::gather_beside): a chunk's
    // BF16 columns; 0 unless experts are resident (prefill's overlap_next) and the embedding is packed (the gather
    // reads bf16_p12 rows only).
    std::size_t embed_rows = 0;
    std::int32_t staging_slots = 0; // misses staged per pass of a layer's experts
    // Offloaded experts whose staging covers the widest decode call's jobs (no SSD tier, or the exclusive layout's:
    // plan_device): the widest call the fork route takes, the bank's widest narrow call (ops::moe_narrow_call_columns);
    // 0 otherwise (resident experts, or a tier that keeps kStagingSlots).
    std::int32_t fork_columns  = 0;
    // The arena wide prefill calls swap in (columns above static_columns), lent from expert frames
    // while a prompt runs such calls; zero when the static arena covers every call.
    std::size_t wide_work = 0;
    std::int32_t static_columns = 0;
    // Elastic KV (design §19.3.11): the backing reserves `kv` bytes of address space and maps the
    // chunks pages [0, n) of every plane (and the block tables) need; `kv_base_pages` are mapped at
    // startup and counted as fixed, the rest grows from the expert frames when admissions need it.
    bool kv_elastic             = false;
    std::uint32_t kv_base_pages = 0;
    // A topped-up pool (ProgramOptions::kv_top_up): the same reserved backing, with its first `kv_floor_pages`
    // mapped at construction and the rest, up to kv_pages, at most once by top_up_kv. 0: not topped up.
    std::uint32_t kv_floor_pages = 0;
    std::size_t mtp_column_bytes = 0, mtp_ones = 0;
    // The drafter pool: the drafter pool's device bytes (runtime::expert_offload::DrafterExpertPool::device_bytes; 0: none).
    std::size_t drafter_pool = 0;
    // DFlash2 (docs/maintainer/dflash.md): drafts per proposal; the feature columns, a round region
    // (every column of a decode or verification round) then a call region (a prefill call's or layer
    // walk's last window), and their bytes; the context ring of every lane, the drafter's io and its
    // configuration.
    bool dflash2 = false;
    std::int32_t dflash_k = 0, dflash_round_columns = 0, dflash_columns = 0;
    std::size_t dflash_features = 0, dflash_ring = 0;
    CyclicKVCacheLayout dflash_ring_layout;
    DFlash2Io dflash_io;
    std::optional<DFlash2Config> dflash2_config;
    // Causal scoring: the window's final residuals (BF16 [S*H, max_context]), one tile's FP32 logits
    // and its targets, log-probabilities and distributions, and the last prompt token's hidden states
    // (BF16 [H, layers], ScoreOptions::prompt_hidden_states) (ProgramImpl::causal_score).
    std::size_t score_residuals = 0, score_logits = 0, score_logits16 = 0, score_io = 0, score_hidden = 0;
    // --dynamic-ablation: the gate probe's hidden states (BF16 [H, layers, kGateProbeColumns]) and the lanes' cut bytes.
    std::size_t gate_probe = 0, gate_lanes = 0;
    ProgramDevicePlan bytes;
};

// Causal scoring's logits tile: 64 columns of FP32 logits (64 MB at 248,320 rows).
inline constexpr std::int32_t kScoreTileColumns = 64;
// --dynamic-ablation: the user messages' ends one prompt call probes at most (a call holding more reads the first
// kGateProbeColumns and warns: each needs the call's columns in a prompt of at least ~6 tokens a message).
inline constexpr std::int32_t kGateProbeColumns = 64;
// The tile's I32/FP32 words: targets and their log-probabilities, then top ids and log-probabilities
// and candidate ids and log-probabilities of up to kMaximumScoreTopTokens per column.
inline constexpr std::size_t kScoreIoWords =
    static_cast<std::size_t>(kScoreTileColumns) * (2 + 4 * kMaximumScoreTopTokens);

inline std::uint64_t elapsed_ns(Clock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

inline std::int32_t dim(std::uint64_t v) { return static_cast<std::int32_t>(v); }

inline ops::SamplingConfig translate(const ResolvedSamplingParameters& s) {
    if (!(s.temperature >= 0.0F) || !(s.top_p > 0.0F && s.top_p <= 1.0F) || s.min_p < 0.0F || s.min_p > 1.0F) {
        throw std::invalid_argument("Qwen4: sampling parameters are out of range");
    }
    ops::SamplingConfig out;
    out.temperature       = s.temperature;
    out.top_k             = s.top_k;
    out.top_p             = s.top_p;
    out.min_p             = s.min_p;
    out.presence_penalty  = s.presence_penalty;
    out.frequency_penalty = s.frequency_penalty;
    out.seed              = s.seed;
    return out;
}

// The cumulative cut of an argmax MTP chain (candidates §7 D8; Basalt draft_cum.hpp): the chain keeps
// draft j while the product over i <= j of the observed acceptance rate of draft i's probability bin
// stays at or above the request's threshold. The bins' edges are Basalt's, as log-probability edges (the
// drafter's stored values, compared without exp, so host and device classify alike:
// core/decode_graph.h). The threshold starts at kMtpCumulativeBase and falls toward 0.25 as the
// request's drafts are accepted more often than the table predicts (observed / expected accepted,
// decayed 0.97 per round, mapped linearly over 0.9..1.1). Draft-only: verification and outputs are
// unchanged. It is the cut of `--draft-tokens auto` (Dense8 MTP auto, ABBA x5: conv 1.0529x, 5/5, worst 1.0296;
// struct 1.0009x); a fixed draft length keeps the --spec-min-p cut (MTP-3 under this cut: conv 1.0423x, struct
// 0.9919x, worse in every pair; 2026-10-28).
// The rates are the acceptance of Qwen4-35B-A3B's verified argmax drafts per bin with the cut off (Qwen's 2026-12-07
// MTP heads, Dense8, greedy, 16 segments of 512 + 256 tokens, ~3,500 drafts, 2026-12-08); Qwen3.8-Flash-Next's heads
// measured alike (0.29..0.99 over 2,962 drafts). Against Basalt's rates (0.12..0.96), MTP auto at one lane on text
// the table was not fitted on: Qwen4-35B-A3B greedy +1.4 % (Dense8) and +2.0 % (FP8), sampled -0.7 % and -0.4 %,
// all within run spread; Qwen3.8-Flash-Next (QAD Dense8) greedy +2.9 %, clear of it (qwen4_35b_a3b-design.md §12.1).
inline constexpr GraphGateBins kMtpCumulativeBins{
    {-1.20397280F, -0.693147181F, -0.356674944F, -0.223143551F, -0.105360516F, -0.0512932944F, -0.0100503359F},
    {0.258F, 0.437F, 0.544F, 0.615F, 0.779F, 0.836F, 0.888F, 0.984F}};
inline constexpr float kMtpCumulativeBase = 0.35F;

struct MtpCumulative {
    float threshold = kMtpCumulativeBase;
    double observed = 0.0, expected = 0.0;

    void reset() { *this = MtpCumulative{}; }
    // One verified chain: `offered` drafts with these log-probabilities, `accepted` of them taken.
    void observe(const float* logprobs, std::int32_t offered, std::int32_t accepted) {
        if (offered <= 0) { return; }
        constexpr double kDecay = 0.97, kLowRatio = 0.9, kHighRatio = 1.1;
        constexpr float kFloor  = 0.25F;
        double chance = 1.0, sum = 0.0;
        for (std::int32_t j = 0; j < offered; ++j) {
            chance *= static_cast<double>(graph_gate_rate(logprobs[j], kMtpCumulativeBins));
            sum += chance;
        }
        observed = observed * kDecay + static_cast<double>(accepted);
        expected = expected * kDecay + sum;
        if (expected < 0.5) { return; }
        const double t = std::clamp((observed / expected - kLowRatio) / (kHighRatio - kLowRatio), 0.0, 1.0);
        threshold      = kMtpCumulativeBase + static_cast<float>(t) * (kFloor - kMtpCumulativeBase);
    }
};

// A paused request (design §19.3.13): what its lane held besides model state. The pause published
// the state at `target` to the prefix cache (a request the cache publishes); a resume binds the
// ledger from the deepest cached state up to `target` and replays the rest without sampling.
struct ResumeStateImpl {
    std::uint32_t target = 0;   // the paused frontier: the positions the lane's state held
    bool generated       = false; // paused after its first token (the ledger runs past the prompt)
    std::uint32_t counted = 0;  // a prompt pause: the prompt frontier the Engine had counted as prefilled
    std::vector<std::int32_t> history; // prompt, then committed output
    std::uint32_t prompt_tokens = 0;
    // Prefix-cache lookup keys over the ledger (the prompt's, extended over published output
    // blocks), and the capture the pause published.
    std::vector<std::uint64_t> hashes;
    std::uint64_t capture = 0;
    // What the request's first binding learnt of its conversation (LanePrefix::follow, lineage_echo). The pause's
    // resume point is published as an endpoint, which says nothing about the client: a resume keeps these.
    PrefixFollow follow = PrefixFollow::Unknown;
    bool lineage_echo   = false;
    // The ledger as a prompt (ProgramImpl::ledger_of), built at its first use: quotes, queue holds and the
    // binding share it instead of copying the history each time.
    std::shared_ptr<const qwen3_5::PreparedPromptData> ledger;
    runtime::BeginSummary begin;
    std::uint64_t prefill_ns = 0, decode_ns = 0, decode_share_ns = 0;
    double vision_seconds = 0;
    SpeculativeStats speculative;
    std::array<double, 8> mtp_accept{};
    std::uint64_t mtp_policy_rounds = 0;
    MtpCumulative mtp_cumulative;
    runtime::speculative::DraftCalibration dflash_calibration; // DFlash2: acceptance by selector-probability decile
    std::array<double, 4> ngram_accept{}; // the n-gram copies' acceptance per match-length bucket
    double drafter_tokens = 0.0, drafter_columns = 0.0, tree_gain = 0.0; // copy_choice / tree_score inputs
    double neural_tree_gain = 0.0; // neural_tree_choice
    std::uint64_t drafter_rounds = 0;
    double copyable_tokens = 0.0, copyable_columns = 0.0;
    std::uint64_t copyable_rounds = 0;
    std::vector<ConstrainedDraw> constraint_trace;
    ExpertResidency::Stats cache_at_admission;
    std::uint64_t cpu_served_at_admission = 0;
    NgramVolume::Counters ngram;
    GateTraffic gate;
    AblationGate ablation; // --dynamic-ablation: the request's gate (its decision survives the pause)
};

// A pair call's head (ProgramImpl::pair_step): its columns and the promotions its own call starts. Outside the class
// so that it is complete where ProgramImpl's members take it by default (GCC rejects a defaulted argument of a nested
// type with default member initializers while the enclosing class is incomplete).
struct PairHead {
    std::int32_t columns   = 0;
    std::size_t promotions = 0;
};

class ProgramImpl {
public:
    // Published: finished beside an open context transaction (finish_held). Its report and its prefix publication
    // are done; the lane keeps its pages, state slot and pins until release_finished, after the transaction.
    enum class Phase : std::uint8_t { Free, Prefill, Decode, Finishable, Published };

    struct Lane {
        Phase phase          = Phase::Free;
        std::uint64_t epoch  = 0;
        runtime::BeginSummary begin; // the Begin of the binding
        std::vector<std::int32_t> history; // prompt, then committed output
        std::uint32_t prompt_tokens = 0;
        std::uint32_t state_tokens  = 0; // positions already in the model state
        // Where the prefill phase ends: the prompt, or a resumed lane's paused frontier, which its
        // replay reaches without sampling (design §19.3.13).
        std::uint32_t prefill_end = 0;
        bool replay               = false;
        // The prompt frontier reported to the Engine as prefilled. A lane resumed inside its prompt
        // from a state below it walks those tokens again without reporting them twice.
        std::uint32_t counted_tokens = 0;
        std::uint32_t extent      = 0; // the positions the request may ever hold (prompt + output)
        // The prompt's planned prefill calls (design §19.3.1): exclusive ends, the last prompt_tokens.
        std::vector<std::uint32_t> calls;
        std::size_t next_call = 0;
        LaneRope rope;                    // RoPE positions of the lane's tokens (design §19.3.2)
        std::unique_ptr<LaneVision> vision; // the encode window and handoff of a media prompt
        double vision_seconds = 0;          // the tower's GPU time
        // The tower's timer when its stop had not completed at release: read later
        // (vision_seconds_of), never waited for.
        std::optional<CudaEventTimer> vision_timer;
        ops::SamplingConfig sampling;
        // /v1/decide: the tokens the prompt's readout names, the constraint, the draws of the pending
        // round's tokens (one per licensed token) and the committed trace they move into.
        std::vector<TokenId> readout;
        std::shared_ptr<const ConstraintPlan> constraint;
        std::shared_ptr<const PreparedPrompt> prompt; // a waiting sibling compares its media
        std::vector<ConstrainedDraw> constraint_round, constraint_trace;
        std::optional<DeviceKVPageReservation> reservation;
        std::vector<DeviceKVPageLease> pages;
        KVExecutionRowLease row;
        std::uint64_t prefill_ns      = 0;
        std::uint64_t decode_ns       = 0;
        std::uint64_t decode_share_ns = 0;
        ExpertResidency::Stats cache_at_admission;
        std::uint64_t cpu_served_at_admission = 0;
        HostExpertTier::Stats tier_at_admission{}; // SSD tier mode
        expert_cache::HostTier::Losses losses_at_admission{};
        NgramVolume::Counters ngram; // this request's n-gram row traffic
        GateTraffic gate;            // its verification rounds' rows read behind the n-gram gate
        std::unique_ptr<qwen3_5::detail::NgramProposer> proposer; // copy proposals over history
        SpeculativeStats speculative;
        // MTP drafter (design 11.2; rule MR1 of 19.3.1): its KV cells [0, mtp_cells) are final. At
        // every settled point the lane's saved column holds the residual of position
        // state_tokens - 1, whose cell is written (mtp_cells == state_tokens) or pending
        // (state_tokens - 1: the next call or round writes it).
        std::uint32_t mtp_cells = 0;
        bool mtp_live           = false;
        // DFlash2: the context ring holds every position below this one (state_tokens at every
        // settled point, except after a resume from a tap inside a prefill layer walk).
        std::uint32_t dflash_frontier = 0;
        // Draft-length policy (design 11.3): conditional acceptance of each draft position.
        std::array<double, 8> mtp_accept{};
        std::uint64_t mtp_policy_rounds = 0;
        MtpCumulative mtp_cumulative; // the argmax chains' cumulative cut
        // DFlash2 (--draft-tokens auto): a draft's acceptance (given the earlier ones') by its
        // selector probability's decile.
        runtime::speculative::DraftCalibration dflash_calibration;
        // Conditional acceptance of an n-gram copy
        // position by the proposal's match length (kNgramBuckets).
        std::array<double, 4> ngram_accept{};
        // The drafter's one-row rounds (copy_choice): EWMAs of their tokens and verified columns, over
        // `drafter_rounds` rounds, and over the `copyable_rounds` of them in which a copy was available (text a
        // copy covers is text the drafter predicts better than its average); and an n-gram tree round's tokens
        // over its main chain's (tree_score).
        double drafter_tokens = 0.0, drafter_columns = 0.0;
        std::uint64_t drafter_rounds = 0;
        double copyable_tokens = 0.0, copyable_columns = 0.0;
        std::uint64_t copyable_rounds = 0;
        double tree_gain = 0.0;
        // A DFlash2 tree round's tokens over its main chain's (neural_tree_choice).
        double neural_tree_gain       = 0.0;
        LanePrefix prefix;
        // Prompt seeding (design §19.3.27): of the prompt's prefilled tokens counted, how many
        // routed to each (layer, expert); [layers][experts], allocated on first use.
        std::vector<std::uint32_t> prompt_uses;
        std::uint32_t prompt_counted = 0;
        // --dynamic-ablation (dynamic_ablation.cpp): the request's gate, and the plan it was bound with (the cut pass
        // selects its source as a binding would).
        AblationGate ablation;
        std::shared_ptr<const BasePlanImpl> ablation_base;
    };

    // Everything the Program allocates on the device besides the expert frames; validates the
    // options.
    static DeviceLayout plan_device(const ProgramOptions& o, const Config& config, std::int32_t public_tokens) {
        DeviceLayout d = plan_device_pages(o, config, public_tokens, 0);
        if (!o.kv_top_up || !o.resident_experts || d.pool.spec.geometry.device_plane_order != PagedKVPlaneOrder::PageMajor) {
            return d;
        }
        // A topped-up pool's range: its floor and the pages the graph reserve past its fixed 128 MiB would hold (the
        // most top_up_kv can find free, every graph captured at startup taking nothing).
        std::uint64_t page_bytes = 0;
        for (const auto& plane : d.pool.planes) { page_bytes += plane.storage.region.bytes / d.pool.spec.page_group_count; }
        const std::uint64_t reserve =
            internal_reserve(d.bytes.graph_bound, runtime::expert_offload::kGraphExecutableBytes, false);
        const std::uint64_t spare = reserve - std::min(reserve, kTopUpKeptBytes);
        const auto extra = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            (spare + page_bytes - 1) / std::max<std::uint64_t>(1, page_bytes), std::uint64_t{0x7FFF0000} / kPagedKVPageSize));
        return extra != 0 ? plan_device_pages(o, config, public_tokens, extra) : d;
    }
    // plan_device with `top_up_pages` above the pool's floor reserved for top_up_kv (0: none).
    static DeviceLayout plan_device_pages(const ProgramOptions& o, const Config& config, std::int32_t public_tokens,
                                          std::uint32_t top_up_pages) {
        const TextConfig& c = config.text;
        // TEMPORARY (INFERNIX_TMP_ROWS_MAX_COLUMNS): a malformed value refuses the plan and the start here, before
        // rows_max_columns() (noexcept, read in the rounds) would fall back to kRowsMaxColumns without a word.
        (void)temporary_switches::integer("INFERNIX_TMP_ROWS_MAX_COLUMNS", kRowsMaxColumns, 2, kRowsColumnLimit);
        if (o.max_concurrency == 0 || o.max_concurrency > kMaximumConcurrency) {
            throw std::invalid_argument("Qwen4: max_concurrency must be in [1,8]");
        }
        if (o.max_context == 0 || o.prefill_chunk == 0) {
            throw std::invalid_argument("Qwen4: max_context and prefill_chunk must be nonzero");
        }
        if (o.max_context > c.context_ceiling()) {
            throw std::invalid_argument("Qwen4: max_context " + std::to_string(o.max_context) + " exceeds the " +
                                        std::to_string(c.context_ceiling()) +
                                        " positions of the model (native positions x the YaRN factor, at most "
                                        "1,048,576)");
        }
        if (o.ngram_draft_tokens > 15 ||
            (o.ngram_draft_tokens > 0 && (o.ngram_min_match < 4 || o.ngram_min_match > 64))) {
            throw std::invalid_argument("Qwen4: n-gram drafts must be 0..15 with a minimum match of 4..64");
        }
        if (config.mtp && (o.mtp_draft_tokens == 0 || o.mtp_draft_tokens > 7)) {
            throw std::invalid_argument("Qwen4: MTP needs 1..7 draft tokens");
        }
        // Verification widths up to 8 keep the dense routes column-invariant (design 11.3).
        if (config.dflash2 && (o.dflash2_draft_tokens == 0 || o.dflash2_draft_tokens > 7 || config.mtp)) {
            throw std::invalid_argument("Qwen4: DFlash2 needs 1..7 draft tokens and no MTP drafter");
        }
        // Its drafts are verified with their laws (sparse acceptance, which serves one token domain).
        if (config.dflash2 &&
            !sparse_acceptance(public_tokens, 1 + std::max(static_cast<std::int32_t>(o.ngram_draft_tokens),
                                                          static_cast<std::int32_t>(o.dflash2_draft_tokens)),
                               static_cast<std::int32_t>(o.max_concurrency))) {
            throw std::invalid_argument("Qwen4: DFlash2 needs the sparse acceptance's token domain");
        }
        DeviceLayout d;
        d.lanes         = static_cast<std::int32_t>(o.max_concurrency);
        d.token_domain  = public_tokens;
        d.mtp           = config.mtp;
        d.head_rows     = config.proposal_rows != 0 ? dim(config.proposal_rows) : dim(c.vocab_size);
        d.chunk         = static_cast<std::int32_t>(std::min(o.prefill_chunk, o.max_context));
        // Without free cache resume every prefill call starts on the GDN prefill's 16-token grid.
        if (!o.free_cache_resume) {
            constexpr auto grid = static_cast<std::int32_t>(kGdnGrid);
            d.chunk             = std::max(grid, d.chunk / grid * grid);
        }
        d.mtp_k         = d.mtp ? static_cast<std::int32_t>(o.mtp_draft_tokens) : 0;
        d.dflash2       = config.dflash2.has_value();
        d.dflash_k      = d.dflash2 ? static_cast<std::int32_t>(o.dflash2_draft_tokens) : 0;
        d.dflash2_config = config.dflash2;
        d.chain_width   = 1 + std::max({static_cast<std::int32_t>(o.ngram_draft_tokens), d.mtp_k, d.dflash_k});
        d.max_width     = d.chain_width;
        if (o.ngram_tree_nodes != 0 &&
            (o.ngram_draft_tokens == 0 || o.ngram_tree_nodes < 4 || o.ngram_tree_nodes > 32 || o.ngram_tree_paths < 2 ||
             o.ngram_tree_paths > kNgramTreeMaximumPaths)) {
            throw std::invalid_argument("Qwen4: n-gram trees need n-gram copies, 4..32 tokens and 2.." +
                                        std::to_string(kNgramTreeMaximumPaths) + " paths");
        }
        if (o.draft_tree_nodes != 0 &&
            (!d.dflash2 || d.dflash_k < 1 || o.draft_tree_nodes < static_cast<std::uint32_t>(d.dflash_k) + 2U ||
             o.draft_tree_nodes > static_cast<std::uint32_t>(ops::kSpeculativeTreeMaxNodes) || o.draft_tree_paths < 2 ||
             o.draft_tree_paths > kNgramTreeMaximumPaths)) {
            throw std::invalid_argument("Qwen4: DFlash2 trees need the DFlash2 drafter, draft tokens + 2..32 tokens "
                                        "and 2.." + std::to_string(kNgramTreeMaximumPaths) + " paths");
        }
        // A tree round verifies one row's paths as rows whose columns together fit one row's widest round
        // (verify_paths), so its records, logits and io need no more columns than a one-row round's. N-gram trees
        // fit the chains' widest round; DFlash2 trees widen it to their paths' columns, at most 16 on resident experts
        // (a round's positions then span at most two KV pages, tree_pages) and 8 on offloaded ones
        // (kOffloadedTreeColumns, within the chains' widest), while copies stay at the chains' (chain_width).
        d.ngram_tree_paths = o.ngram_tree_nodes != 0 ? static_cast<std::int32_t>(o.ngram_tree_paths) : 0;
        d.ngram_tree_nodes = d.ngram_tree_paths != 0
                                 ? static_cast<std::int32_t>(std::min<std::uint32_t>(o.ngram_tree_nodes,
                                                                                     static_cast<std::uint32_t>(d.chain_width)))
                                 : 0;
        if (o.draft_tree_nodes != 0) {
            const auto paths = static_cast<std::int32_t>(o.draft_tree_paths);
            d.neural_tree_paths   = paths;
            d.neural_tree_columns = std::min(o.resident_experts ? kTreeRoundColumns : kOffloadedTreeColumns,
                                             paths * (1 + d.dflash_k));
            // The most a tree of `paths` leaves holds (the main chain and a full-depth branch for each other leaf),
            // and what fits the round's columns: R >= 2 rows of W columns hold at most 1 + R (W - 1) tokens.
            d.neural_tree_nodes = std::min({static_cast<std::int32_t>(o.draft_tree_nodes), 1 + paths * d.dflash_k,
                                            d.neural_tree_columns - 1, ops::kSpeculativeTreeMaxNodes});
            d.max_width         = std::max(d.chain_width, d.neural_tree_columns);
        }
        d.tree_paths    = std::max(d.ngram_tree_paths, d.neural_tree_paths);
        d.tree_nodes    = std::max(d.ngram_tree_nodes, d.neural_tree_nodes);
        // A prefill group's chunks take a row each, two a lane in a pair call (ProgramImpl::prefill_joins).
        d.io_rows       = std::max(2 * d.lanes, d.tree_paths);
        d.columns       = std::max(d.chunk, d.lanes * d.max_width);
        d.pages_per_row = (dim(o.max_context) + kPagedKVPageSize - 1) / kPagedKVPageSize;
        const auto kv_tokens = o.kv_capacity_tokens != 0 ? o.kv_capacity_tokens : o.max_context * o.max_concurrency;
        d.kv_pages      = (kv_tokens + kPagedKVPageSize - 1) / kPagedKVPageSize;
        const std::int32_t lanes = d.lanes, W = d.max_width;
        // The fork is a decode and verification question: those calls keep a block-FP8 bank's exact route whatever the
        // prompt fast paths (Forward::expert_wide_a16: expert-fp8-pair and --a8-activations change prompt calls only),
        // so wide_a16(o), the prompt calls' route, would give the MXFP8 routes' 8 columns and 64 slots.
        d.fork_columns   = !o.resident_experts && (o.expert_ram_bytes == 0 || o.expert_ram_exclusive)
                               ? ops::moe_narrow_call_columns(c.expert_format, ops::offloaded_moe::WideA16::kExact)
                               : 0;
        d.verify_rows    = verify_rows(o, d, lanes);
        d.verify_columns = verify_columns(o, d, lanes);
        d.round_columns  = round_columns(o, d, lanes);
        // One copy-on-write page per lane, so a whole-extent resume always fits (design §19.3.1).
        if (o.prefix_cache) { d.kv_pages += static_cast<std::uint32_t>(lanes); }
        // A tree round's side rows write their columns into copies of the row's last pages: two per side row (a
        // round's max_width <= 16 columns span at most two 64-position pages).
        d.tree_pages = d.tree_paths > 1 ? 2U * static_cast<std::uint32_t>(d.tree_paths - 1) : 0U;
        d.kv_pages += d.tree_pages;
        if (top_up_pages != 0) {
            d.kv_floor_pages = d.kv_pages;
            d.kv_pages += top_up_pages;
        }
        const std::size_t width = c.residual_width(), di = c.qsa.index_head_dim, r = c.qsa.compress_ratio;

        // Recurrent state: one slot per lane; the PLE history; one QSA tail slab per attention
        // layer, and one more for the MTP block.
        LayoutBuilder state_builder;
        d.gdn       = plan_linear_attention_state_pool(state_builder, {
                                                                    .layers         = c.gdn_layers,
                                                                    .conv_channels  = dim(c.gdn.conv_channels()),
                                                                    .conv_width     = dim(c.gdn.conv_kernel - 1),
                                                                    .value_heads    = dim(c.gdn.value_heads),
                                                                    .value_head_dim = dim(c.gdn.value_head_dim),
                                                                    .key_head_dim   = dim(c.gdn.key_head_dim),
                                                                    .slot_count     = lanes,
                                                                    .recurrent_dtype = o.fp16_gdn_state ? DType::FP16
                                                                                                        : DType::FP32,
                                                                });
        d.gdn_bytes = state_builder.finish(256);
        d.ple       = width * c.ple.conv_span() * lanes * 2;
        d.kv_layers = c.attention_layers + (d.mtp ? 1U : 0U);
        d.tails     = d.kv_layers * di * (r - 1) * lanes * 2;
        d.window    = prefix::kv_window_geometry(c, o.kv_cache, d.mtp, static_cast<std::uint32_t>(lanes)).bytes();

        // Paged KV: one page group holds 64 positions of every attention layer.
        // The page group's planes, in the order the prefix cache's records also use.
        const prefix::KvPageGeometry kv_geometry = prefix::kv_page_geometry(c, o.kv_cache, d.mtp);
        LayoutBuilder kv_builder;
        d.pool   = plan_device_kv_page_pool(kv_builder, {.page_group_count = d.kv_pages, .geometry = kv_geometry.geometry});
        // Side rows of a tree round map through table rows of their own after the lanes'.
        d.tables = plan_kv_execution_tables(
            kv_builder, {.logical_page_capacity = static_cast<std::uint32_t>(d.pages_per_row),
                         .table_rows            = lanes + std::max(0, d.tree_paths - 1)});
        d.kv = kv_builder.finish(256);
        // Pages [0, n) are a prefix of each page-major plane, so growth maps whole chunks at each plane's end.
        // Resident experts have no frames to grow KV from: the pool is allocated whole.
        d.kv_elastic = !o.resident_experts && d.pool.spec.geometry.device_plane_order == PagedKVPlaneOrder::PageMajor;
        d.kv_base_pages = std::min<std::uint32_t>(d.kv_pages, kKvBaseTokens / kPagedKVPageSize);

        // Per-call inputs, logits and sampling counts.
        const std::size_t heads     = NgramHash(c.ple.ngram, 0).heads();
        const std::size_t row_bytes = (o.ngram_table ? *o.ngram_table : c.ple.table).row_bytes;
        const std::size_t columns   = static_cast<std::size_t>(d.columns);
        const std::size_t mtp_subchunks = (columns + 1 + execution::kMtpChunkColumns - 1) / execution::kMtpChunkColumns;
        d.io.ids            = 0;
        d.io.positions      = align(d.io.ids + 4ULL * columns);
        d.io.rope           = align(d.io.positions + 4ULL * columns);
        d.io.block_rope     = align(d.io.rope + 12ULL * columns);
        const auto io_rows  = static_cast<std::size_t>(d.io_rows);
        d.io.slots          = align(d.io.block_rope + 12ULL * io_rows);
        d.io.rows           = align(d.io.slots + 4ULL * io_rows);
        d.io.columns        = align(d.io.rows + 4ULL * io_rows);
        d.io.gate           = align(d.io.columns + 4ULL * columns);
        d.io.divisor        = d.io.gate + 4; // I32: plain decode's one-column CPU divisor this round
        d.io.ngram          = align(d.io.divisor + 4);
        d.io.mtp_ids        = align(d.io.ngram + row_bytes * heads * columns);
        d.io.mtp_cells      = align(d.io.mtp_ids + 4ULL * (columns + 1));
        d.io.mtp_rope       = align(d.io.mtp_cells + 4ULL * (columns + 1));
        d.io.mtp_block_rope = align(d.io.mtp_rope + 12ULL * (columns + 1));
        d.io.vision_columns     = align(d.io.mtp_block_rope + 12ULL * mtp_subchunks);
        d.io.mtp_vision_columns = align(d.io.vision_columns + 4ULL * columns);
        d.io.bytes              = align(d.io.mtp_vision_columns + 4ULL * (columns + 1));
        if (d.io.block_rope + 12ULL * io_rows > d.io.ngram || d.io.columns + 4ULL * columns > d.io.ngram) {
            throw std::logic_error("Qwen4: decode io must precede the n-gram rows");
        }
        d.pair_io = align(d.io.ngram + row_bytes * heads * static_cast<std::size_t>(kPairTailColumns));
        d.embed_rows = o.resident_experts && o.packed_embedding && !o.causal_scoring
                           ? align(2ULL * c.hidden_size * static_cast<std::size_t>(d.chunk))
                           : 0;
        // The head's FP32 logits, which the sampler, verification, constraints and the prompt readout read; with
        // BF16 logits their BF16 rounding beside them (the lossless head writes only that).
        const bool bf16_head = o.bf16_logits && c.lossless;
        const auto round_columns = static_cast<std::size_t>(d.round_columns);
        d.logits32     = bf16_head ? 0 : sizeof(float) * c.vocab_size * round_columns;
        d.logits16     = o.bf16_logits ? 2ULL * c.vocab_size * round_columns : 0;
        d.token_counts = 4ULL * static_cast<std::size_t>(d.token_domain) * lanes;
        if (o.causal_scoring) {
            d.score_residuals = align(2ULL * width * o.max_context);
            d.score_logits    = bf16_head ? 0 : align(sizeof(float) * c.vocab_size * kScoreTileColumns);
            d.score_logits16  = o.bf16_logits ? align(2ULL * c.vocab_size * kScoreTileColumns) : 0;
            d.score_io        = align(4ULL * kScoreIoWords);
            d.score_hidden    = align(2ULL * c.hidden_size * c.stored_layers()); // a loop's: a row a stored layer
        }
        if (o.ablation_gate != nullptr) {
            d.gate_probe = o.causal_scoring ? 0 : align(2ULL * c.hidden_size * c.stored_layers() * kGateProbeColumns); // a row a stored layer
            d.gate_lanes = align(static_cast<std::size_t>(lanes));
        }

        // The workspace arena (the forward pass, sampling, draft acceptance and the drafter) covers
        // decode, verification and calls of up to kStaticWorkColumns columns; a wider prefill call
        // swaps in an arena of the chunk's size lent from expert frames (design §19.3.7, VRAM item 1).
        // Resident experts lend nothing, so their arena covers the whole chunk.
        d.static_columns = o.resident_experts ? std::max(d.round_columns, d.chunk)
                                              : std::max(d.round_columns, std::min(d.chunk, kStaticWorkColumns));
        d.work           = workspace_bytes(c, o, d, lanes, d.static_columns);
        d.wide_work      = d.chunk > d.static_columns ? workspace_bytes(c, o, d, lanes, d.chunk) : 0;

        // Verification (W > 1): GDN replay records (verify_rows rows of up to W columns a layer), PLE and QSA records
        // (verify_columns columns), the round's I32 arrays.
        if (W > 1) {
            LayoutBuilder records_builder;
            d.records       = plan_gdn_replay_records(records_builder, {.layers          = dim(c.gdn_layers),
                                                                        .record_capacity = d.verify_rows,
                                                                        .width           = W,
                                                                        .conv_channels   = dim(c.gdn.conv_channels()),
                                                                        .qk_heads        = dim(c.gdn.key_heads),
                                                                        .value_heads     = dim(c.gdn.value_heads),
                                                                        .key_dim         = dim(c.gdn.key_head_dim),
                                                                        .value_dim       = dim(c.gdn.value_head_dim)});
            d.records_bytes = records_builder.finish(256);
            d.ple_records   = 2ULL * width * static_cast<std::size_t>(d.verify_columns);
            d.qsa_records   = 2ULL * di * static_cast<std::size_t>(d.verify_columns) * c.attention_layers;
            const std::size_t cells = static_cast<std::size_t>(lanes) * W;
            std::size_t at          = 0;
            const auto take         = [&](std::size_t words) {
                const std::size_t begin = at;
                at += (words + 63) / 64 * 64;
                return begin;
            };
            d.spec.target   = take(cells);
            d.spec.drafts   = take(cells);
            d.spec.extents  = take(lanes);
            d.spec.lengths  = take(lanes);
            d.spec.anchors  = take(lanes);
            d.spec.gate     = take(1);
            d.spec.licensed = take(cells);
            d.spec.counts   = take(lanes);
            d.spec.accepted = take(lanes);
            d.spec.commit   = take(lanes);
            d.spec.words    = at;
        }
        if (d.tree_paths != 0) {
            const auto N   = static_cast<std::size_t>(d.tree_nodes);
            const auto C   = static_cast<std::size_t>(ops::kSparseSpeculativeCandidates);
            auto take_tree = [at = std::size_t{0}](std::size_t words) mutable {
                const std::size_t begin = at;
                at += (words + 63) / 64 * 64;
                return begin;
            };
            d.tree_io.target     = take_tree(N);
            d.tree_io.drafts     = take_tree(N - 1);
            d.tree_io.candidates = take_tree(C * (N - 1));
            d.tree_io.q          = take_tree(C * (N - 1));
            d.tree_io.extents    = take_tree(1);
            d.tree_io.lengths    = take_tree(1);
            d.tree_io.anchors    = take_tree(1);
            d.tree_io.row        = take_tree(static_cast<std::size_t>(ops::kSpeculativeTreeRowWords));
            d.tree_io.licensed   = take_tree(N);
            d.tree_io.counts     = take_tree(1);
            d.tree_io.accepted   = take_tree(1);
            d.tree_io.path       = take_tree(N);
            d.tree_io.branch     = take_tree(1);
            if (d.neural_tree_paths != 0) {
                d.tree_io.masks   = take_tree(N);
                d.tree_io.valid   = take_tree(1);
                d.tree_io.current = take_tree(1);
            }
            d.tree_io.words      = take_tree(0);
        }

        // The MTP drafter (design 11.2): residual columns, the saved and chain columns, its QSA
        // records, the HC ones and its io.
        if (d.mtp) {
            d.mtp_columns      = std::max(d.round_columns, std::min(d.chunk, 512));
            d.mtp_column_bytes = 2ULL * width;
            d.mtp_ones         = sizeof(float) * c.hc.streams * static_cast<std::size_t>(d.mtp_columns);
            const auto k       = static_cast<std::size_t>(d.mtp_k);
            d.mtp_io.ids              = 0;
            d.mtp_io.cells            = d.mtp_io.ids + lanes;
            d.mtp_io.rope_cells       = d.mtp_io.cells + lanes * k;
            d.mtp_io.block_rope_cells = d.mtp_io.rope_cells + 3 * lanes * k;
            d.mtp_io.slots            = d.mtp_io.block_rope_cells + 3 * lanes * k;
            d.mtp_io.rows             = d.mtp_io.slots + lanes;
            // The cumulative cut: the one-row round's FP32 threshold (uploaded with the round).
            d.mtp_io.cumulative       = d.mtp_io.rows + lanes;
            d.mtp_io.drafts           = d.mtp_io.cumulative + 1;
            d.mtp_io.up_ids    = d.mtp_io.drafts + lanes * k;
            d.mtp_io.gather    = d.mtp_io.up_ids + static_cast<std::size_t>(lanes) * W;
            d.mtp_io.up_cells  = d.mtp_io.gather + lanes;
            d.mtp_io.logprobs  = d.mtp_io.up_cells + static_cast<std::size_t>(lanes) * W;
            // Sampled drafts (sampled-mtp-drafts; planned whether or not it runs, a few KiB).
            const auto ranks      = static_cast<std::size_t>(kSampledDraftRanks);
            const auto candidates = static_cast<std::size_t>(ops::kSparseSpeculativeCandidates);
            const auto verified   = static_cast<std::size_t>(lanes) * static_cast<std::size_t>(W - 1);
            d.mtp_io.sample_rows       = d.mtp_io.logprobs + lanes * k;
            d.mtp_io.sample_logprobs   = d.mtp_io.sample_rows + ranks * lanes * k;
            d.mtp_io.draft_candidates  = d.mtp_io.sample_logprobs + ranks * lanes * k;
            d.mtp_io.draft_q           = d.mtp_io.draft_candidates + candidates * lanes * k;
            d.mtp_io.verify_candidates = d.mtp_io.draft_q + candidates * lanes * k;
            d.mtp_io.verify_q          = d.mtp_io.verify_candidates + candidates * verified;
            static_assert(alignof(ops::SamplingConfig) <= 8 && sizeof(ops::SamplingConfig) % 8 == 0);
            d.mtp_io.configs = (d.mtp_io.verify_q + candidates * verified + 1) / 2 * 2;
            d.mtp_io.words   = d.mtp_io.configs + sizeof(ops::SamplingConfig) / 4 * lanes;
            // The drafter pool: the drafter's pooled experts (their banks are pinned, not in the
            // model's device bytes).
            if (config.mtp_expert_slots > 0) {
                d.drafter_pool = runtime::expert_offload::DrafterExpertPool::device_bytes(config.mtp_expert_bytes, dim(config.mtp_expert_slots),
                                                                 dim(c.moe.experts));
            }
        }

        // The DFlash2 drafter: the target features of every verification column or a call's last
        // window, every lane's context ring and the drafter's io.
        if (d.dflash2) {
            const DFlash2Config& f = *config.dflash2;
            d.dflash_round_columns = lanes * W;
            d.dflash_columns       = d.dflash_round_columns + dim(f.window);
            d.dflash_features      = align(2ULL * f.feature_width(c.hidden_size) * static_cast<std::size_t>(d.dflash_columns));
            LayoutBuilder ring_builder;
            d.dflash_ring_layout = plan_cyclic_kv_cache(ring_builder, f.layers, f.window, dim(f.attention.kv_heads),
                                                        dim(f.attention.head_dim), lanes);
            d.dflash_ring        = ring_builder.finish(256);
            const auto L = static_cast<std::size_t>(lanes), K = static_cast<std::size_t>(d.dflash_k);
            const auto C = static_cast<std::size_t>(ops::kSparseSpeculativeCandidates);
            auto take = [at = std::size_t{0}](std::size_t words) mutable {
                const std::size_t begin = at;
                at += (words + 63) / 64 * 64;
                return begin;
            };
            d.dflash_io.anchors           = take(L);
            d.dflash_io.frontiers         = take(L);
            d.dflash_io.valid             = take(L);
            d.dflash_io.slots             = take(L);
            d.dflash_io.ids               = take((K + 1) * L);
            d.dflash_io.positions         = take((K + 1) * L);
            d.dflash_io.drafts            = take(K * L);
            d.dflash_io.confidence        = take(K * L);
            d.dflash_io.candidates        = take(C * K * L);
            d.dflash_io.q                 = take(C * K * L);
            d.dflash_io.verify_candidates = take(C * static_cast<std::size_t>(W - 1) * L);
            d.dflash_io.verify_q          = take(C * static_cast<std::size_t>(W - 1) * L);
            d.dflash_io.context_positions = take(f.window);
            d.dflash_io.context_count     = take(1);
            d.dflash_io.context_slot      = take(1);
            if (d.neural_tree_paths != 0) {
                d.dflash_io.lattice_scores    = take(C * K);
                d.dflash_io.lattice_projected = take((static_cast<std::size_t>(f.selector_rank) * K + 1) / 2);
            }
            d.dflash_io.words             = take(0);
        }

        // Staging slots for each layer call's misses (design 8.6), one expert record each.
        const std::uint64_t shape[] = {c.moe.experts, c.hidden_size, c.moe.intermediate};
        // The largest record (staging, stream-ring and RAM slots): the NVFP4 record's, or an exact
        // bank's largest per-layer record; and the expert cache's average frame (its sizing unit).
        d.record_stride = c.expert_frame_stride != 0
                              ? c.expert_frame_stride
                              : weight_geometry(QType::NVFP4_MUL, QuantLayout::ExpertRg16, shape).record_stride;
        d.frame_bytes   = c.expert_frame_bytes != 0 ? c.expert_frame_bytes : d.record_stride;
        // Without the SSD tier, a verification call's misses (up to top_k per column) stage in one
        // pass, so it keeps the fork route (ops::moe_experts): eight columns (seven drafts) route up
        // to 80 experts, and 80 slots ran MTP 4 + n-gram 7 on the IQ3_S import at 204.0 tok/s
        // against 190.3 with 64 (+7.2 %, 3 runs, 2026-10-16). With the tier the larger staging and
        // its ring took RAM and frames from the cache: the FP8 import with n-gram 7 ran 48.6-49.8
        // against 51.2 with 64 (SSD reads 59.0 against 35.2 GiB), so a tier short of RAM keeps 64. The
        // exclusive layout's tier holds every expert VRAM does not, and with 64 slots its eight-column
        // verification calls lost the fork: IQ3_S struct decode 363.7 -> 419.4 tok/s with 80 (2026-10-28).
        // INFERNIX_TMP_STAGING_SLOTS fixes the count (a temporary A/B: n-gram 15 asks for 160 slots).
        // A shared expert bank (MoeConfig::shared_bank) adds the call's last job, so a call of the widest width has one
        // job more than it routes; the fork needs every job within the slots (ops::moe_experts), so it takes one slot
        // more: without it NVIDIA NVFP4-QAD's eight-column verification calls lost the fork, MTP decode 15 % behind
        // FP4-Local's (2026-11-17).
        // dflash2-rows' rounds verify every row in one call of up to round_columns columns: within the bank's widest
        // narrow call (fork_columns) the slots cover that call's jobs too: Qwen4-35B-A3B's FP8 artifact (no shared bank)
        // takes 112 at seven lanes and 128 at eight. Measured on it (exclusive layout, own FP8 n-gram volume, INT8 KV,
        // 16 segments of 512 + 256 tokens, temperature 1, wall seconds, A B B A, RTX 5090, 2026-12-06) with 113 slots
        // set by a switch (rounds of up to seven rows, 14 columns) against the 64 that top_k x max_width gave: five lanes
        // 9.67-9.71 -> 9.71-9.72 s, six 9.56-9.61 -> 9.42-9.43, seven 9.52-9.60 -> 9.25-9.26, eight 9.72-9.73 ->
        // 9.56-9.60 (not explained: its rounds of eight rows were plain, which 64 slots hold, and its 137 drafted rows as
        // the batch drained, at seven lanes' 0.6-0.9 ms a round of 409, account for at most 0.09-0.12 s); one lane of
        // eight 16.26-16.45 -> 16.29-16.31 and four 9.81-9.83 -> 9.78-9.80 (48 frames fewer of 8,175).
        const std::int32_t fixed_slots = temporary_switches::offload().staging_slots;
        const std::int32_t shared_job  = c.moe.shared_bank ? 1 : 0;
        const auto fork_slots          = [&](std::int32_t columns) {
            return std::clamp(static_cast<std::int32_t>(c.moe.top_k) * columns + shared_job, kStagingSlots,
                              kMaxStagingSlots);
        };
        const std::int32_t rows_width = row_rounds(o, d, lanes) ? std::min(d.round_columns, d.fork_columns) : 0;
        d.staging_slots               = o.resident_experts                                   ? 0
                                        : fixed_slots > 0                                     ? fixed_slots
                                        : o.expert_ram_bytes != 0 && !o.expert_ram_exclusive ? kStagingSlots
                                                                                             : fork_slots(std::max(d.max_width, rows_width));
        d.staging       = static_cast<std::size_t>(d.staging_slots) * d.record_stride;

        auto& b     = d.bytes;
        // Each of the constructor's allocate() calls, once: its bytes, and their place in the block (the constructor
        // carves them in its own order; the sum does not depend on it).
        std::uint64_t block = 0;
        const auto part     = [&block](std::uint64_t bytes) {
            block += (bytes + kProgramBlockAlignment - 1) / kProgramBlockAlignment * kProgramBlockAlignment;
            return bytes;
        };
        b.kv_pages     = d.kv_floor_pages != 0 ? d.kv_floor_pages : d.kv_pages;
        b.kv_pages_max = d.kv_pages;
        b.kv_mapped    = d.kv_elastic       ? kv_mapped_bytes(d, d.kv_base_pages)
                         : d.kv_floor_pages ? kv_mapped_bytes(d, d.kv_floor_pages)
                                            : 0;
        b.kv           = d.kv_elastic || d.kv_floor_pages != 0 ? b.kv_mapped : part(d.kv);
        b.kv_max       = d.kv_floor_pages != 0 ? kv_mapped_bytes(d, d.kv_pages) : d.kv;
        b.workspace = part(d.work);
        b.staging   = part(d.staging);
        const std::uint64_t mtp_column = d.mtp ? d.mtp_column_bytes * lanes : 0;
        const std::uint64_t drafter_state =
            (d.mtp ? part(mtp_column * W) + part(mtp_column) + part(mtp_column) + part(2ULL * di * W * lanes) : 0) +
            part(d.dflash_features) + part(d.dflash_ring) + part(d.drafter_pool);
        const std::uint64_t drafter_io = part(d.mtp_ones) + part(4ULL * d.mtp_io.words) + part(4ULL * d.dflash_io.words);
        b.state   = part(d.gdn_bytes) + part(d.ple) + part(d.tails) + part(d.window) + part(d.records_bytes) +
                    part(d.ple_records) + part(d.qsa_records) + drafter_state;
        b.drafter = drafter_state + drafter_io;
        b.io = part(d.io.bytes) + part(d.pair_io) + part(d.embed_rows) + part(d.logits32) + part(d.logits16) + part(4ULL * d.tree_io.words) +
               part(4ULL * lanes) + part(4ULL * lanes) + part(sizeof(ops::SamplingConfig) * lanes) + part(d.token_counts) +
               part(4ULL * d.spec.words) + drafter_io + part(kGateStatsBytes * lanes) +
               part(o.ngram_table && o.ngram_table->fp8_scale ? sizeof(std::uint16_t) : 0) +
               part(o.ngram_table && o.ngram_table->nvfp4_scale ? sizeof(std::uint32_t) : 0) +
               part(constraint_bytes(lanes, W)) + part(grammar_mask_bytes(d.token_domain, lanes, W)) +
               part(d.score_residuals) + part(d.score_logits) + part(d.score_logits16) + part(d.score_io) +
               part(d.score_hidden) + part(d.gate_probe) + part(d.gate_lanes);
        // A resident residency holds only its tables (no route log or landing frames); they are its own allocations.
        b.residency            = o.resident_experts ? 4ULL * c.stored_layers() * c.moe.experts
                                                    : ExpertResidency::table_bytes(expert_layout(c), d.columns);
        b.residency_route      = o.resident_experts ? 0U : ExpertResidency::route_bytes(expert_layout(c), d.columns);
        // The resident mode's Vision encode window (design §15B): an offloaded Program lends its frames instead.
        b.vision_window        = part(o.resident_experts ? o.resident_vision_window_bytes : 0U);
        b.block                = block;
        b.expert_record_stride = d.record_stride;
        b.expert_tier_list_slots =
            tier_ring_slots(o, d.staging_slots) + HostExpertTier::Options{}.prefetch + HostExpertTier::Options{}.demotion;
        b.expert_tier_stream_slots = o.prefill_stream && o.expert_cache ? kStreamReadSlots : 0;
        b.expert_frame_bytes   = o.resident_experts ? 0U : d.frame_bytes;
        b.max_frames           = o.resident_experts ? 0U : ExpertResidency::max_frames(expert_layout(c));
        // Captured widths are the chains' (chain_width): a tree round's commit is its accepted path's one-row round,
        // at most the chain's width, and its forward has graphs of its own (tree_graph, counted below).
        const auto captured    = static_cast<std::uint32_t>(d.chain_width);
        b.graph_bound          = graph_bound(o.max_concurrency, captured,
                                             static_cast<std::uint32_t>(d.mtp_k), o.sampled_mtp_drafts && d.mtp,
                                             static_cast<std::uint32_t>(d.dflash_k));
        // screened-lm-head's rounds keep their own decode and verification graphs.
        if (o.screened_lm_head) { b.graph_bound += o.max_concurrency * (captured + 1U); }
        // A commit graph per batch size and width of the speculative rounds (commit_verified).
        if (captured > 1) { b.graph_bound += o.max_concurrency * captured; }
        // On resident experts a tree option's forwards by shape (tree_graph); offloaded experts run them eagerly.
        if (d.tree_paths >= 2 && o.resident_experts) { b.graph_bound += tree_shapes(d.tree_paths, d.max_width, o.screened_lm_head); }
        return d;
    }

    // The SSD tier's ring: a call's CPU jobs hold their ring slots until the call's answer, and a pass's
    // fetched records until the pass has copied them, so it holds both with a pass to spare.
    static std::uint32_t tier_ring_slots(const ProgramOptions& o, std::int32_t staging_slots) {
        const std::uint32_t cpu_cap =
            o.cpu_expert_workers > 0 && o.cpu_expert_jobs > 0
                ? std::min<std::uint32_t>(std::max(o.cpu_expert_jobs, o.cpu_assist_jobs),
                                          static_cast<std::uint32_t>(ops::offloaded_moe::kMaxCpuJobs))
                : 0U;
        return std::max<std::uint32_t>(128, cpu_cap + 2U * static_cast<std::uint32_t>(staging_slots));
    }

    // The chunks of the KV backing that pages [0, pages) of every plane and the block tables need.
    static std::vector<std::uint8_t> kv_chunks(const DeviceLayout& d, std::uint32_t pages) {
        std::vector<std::uint8_t> need((d.kv + kKvChunkBytes - 1) / kKvChunkBytes, 0);
        const auto mark = [&](std::size_t offset, std::size_t bytes) {
            if (bytes == 0) { return; }
            for (std::size_t c = offset / kKvChunkBytes; c <= (offset + bytes - 1) / kKvChunkBytes; ++c) { need[c] = 1; }
        };
        for (const auto& plane : d.pool.planes) { // page-major: the page is the outermost dimension
            const auto total = static_cast<std::size_t>(d.pool.spec.page_group_count);
            mark(plane.storage.region.offset, plane.storage.region.bytes / total * pages);
        }
        mark(d.tables.block_tables.region.offset, d.tables.block_tables.region.bytes);
        return need;
    }
    static std::size_t kv_mapped_bytes(const DeviceLayout& d, std::uint32_t pages) {
        const auto need = kv_chunks(d, pages);
        return static_cast<std::size_t>(std::count(need.begin(), need.end(), std::uint8_t{1})) * kKvChunkBytes;
    }

    // 16-bit-activation experts' wide route under these options, which sizes the workspace: --a8-activations'
    // (GGUF, NVFP4 W4A16 and block-FP8 banks; the exact layout, with a block-FP8 bank's MXFP8 x plane),
    // expert-fp8-pair's (block-FP8 banks; the same layout), the expert-a4-residual fast paths' (NVFP4 W4A16 banks, two
    // or three terms, or three x terms with two h terms) or ggml-bf16-prefill's (GGUF banks' BF16 stage-decode tiles;
    // the exact layout), in the Forward's order.
    static ops::offloaded_moe::WideA16 wide_a16(const ProgramOptions& o) noexcept {
        if (o.fast_paths.a8_experts_wide || o.fast_paths.fp8_a8_experts_wide) { return ops::offloaded_moe::WideA16::kA8; }
        if (o.fast_paths.expert_fp8_pair) { return ops::offloaded_moe::WideA16::kFp8Pair; }
        if (o.fast_paths.expert_a4_terms == 3) {
            return o.fast_paths.expert_a4_h_terms == 2 ? ops::offloaded_moe::WideA16::kA4Residual3H2
                                                       : ops::offloaded_moe::WideA16::kA4Residual3;
        }
        if (o.fast_paths.expert_a4_terms == 2) { return ops::offloaded_moe::WideA16::kA4Residual; }
        return ops::has_route(o.fast_paths.prefill_routes, ops::LinearRoutes::GgmlBf16Wide) ? ops::offloaded_moe::WideA16::kGgmlBf16
                                                                                            : ops::offloaded_moe::WideA16::kExact;
    }

    // The CPU expert engine's W4A16 arithmetic: expert-a4-residual-decode's two terms on NVFP4 W4A16
    // banks when it is selected, else --a8-activations' 8-bit route (the Forward gives those banks' GPU narrow
    // calls the same), else exact.
    ops::offloaded_moe::NarrowA16 cpu_narrow_a16() const noexcept {
        const auto& bank     = *parameters_.layers.front().moe.bank;
        const bool nvfp4_a16 = bank.activation == ops::offloaded_moe::ExpertActivation::kA16 &&
                               bank.planes.gate_up_format == QType::NVFP4_MUL;
        return nvfp4_a16 && options_.fast_paths.expert_a4_narrow ? ops::offloaded_moe::NarrowA16::kA4Residual
               : nvfp4_a16 && options_.fast_paths.a8_experts ? ops::offloaded_moe::NarrowA16::kA8
                                                             : ops::offloaded_moe::NarrowA16::kExact;
    }

    // --a8-activations on a GGUF import: the CPU expert engine computes the 8-bit route's requests (the Forward
    // gives the banks' calls MoeGgmlBank::a8 with the same choice).
    bool cpu_ggml_a8() const noexcept {
        const auto& bank = *parameters_.layers.front().moe.bank;
        return options_.fast_paths.a8_experts && bank.planes.gate_up_format != QType::NVFP4_MUL &&
               bank.planes.gate_up_format != QType::FP8_E4M3FN_B128;
    }

    // The widest rounds decode() forms with `lanes` lanes and the plan's drafter (design 19.3.5): one verifying
    // row of up to max_width columns and, with pair speculation and a neural drafter, two rows at one width of at
    // most 1 + min(kPairMaxDrafts, its drafts); rounds of three or more rows, and every round without
    // speculation, decode plain (one column a row). Verification buffers hold verify_rows rows and verify_columns
    // columns, the logits and the arena round_columns columns, not lanes x max_width (candidates VM-02).
    static bool pair_rounds(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes) noexcept {
        return d.max_width > 1 && o.pair_speculation && lanes >= 2 && (d.mtp || d.dflash2);
    }
    // dflash2-rows and mtp-rows (row_speculation, the bound neural drafter): rounds of two to rows_max_rows() rows within
    // rows_columns() columns, in place of pair rounds.
    static bool row_rounds(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes) noexcept {
        return d.max_width > 1 && o.row_speculation && (d.dflash2 || d.mtp) && lanes >= 2;
    }
    static std::int32_t verify_rows(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes) noexcept {
        if (d.max_width <= 1) { return 0; }
        if (row_rounds(o, d, lanes)) { return std::min(lanes, rows_max_rows(o, d)); }
        return pair_rounds(o, d, lanes) ? 2 : 1;
    }
    static std::int32_t verify_columns(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes) noexcept {
        if (d.max_width <= 1) { return 0; }
        const std::int32_t drafts = d.mtp ? d.mtp_k : d.dflash_k;
        const std::int32_t rounds = row_rounds(o, d, lanes)    ? rows_columns(verify_rows(o, d, lanes))
                                    : pair_rounds(o, d, lanes) ? 2 * (1 + std::min(kPairMaxDrafts, drafts))
                                                               : 0;
        return std::max(d.max_width, rounds);
    }
    static std::int32_t round_columns(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes) noexcept {
        return std::max(lanes, verify_columns(o, d, lanes));
    }

    // The workspace arena of a Program with `lanes` lanes and the plan's widths: the forward at its
    // widest call (a prefill chunk or the widest round), sampling, acceptance and the drafter. The
    // plan sizes the arena with the Program's lane count; the per-lane report compares lane counts.
    static std::size_t workspace_bytes(const TextConfig& c, const ProgramOptions& o, const DeviceLayout& d,
                                       std::int32_t lanes, std::int32_t columns) {
        const std::int32_t W      = d.max_width;
        const std::int32_t rounds = round_columns(o, d, lanes);
        std::size_t bytes =
            execution::Forward::workspace_bytes(c, std::max(columns, rounds), dim(o.max_context), o.kv_cache,
                                                wide_a16(o)) +
            ops::sampling_workspace_capacity_bytes(d.token_domain, 1, lanes);
        // A prefill projection's input encoded for its prefill route, K up to the GDN/QSA value width (the output
        // projections' input): f16-accumulate-prefill's FP16 columns, or the two E4M3 planes of --a8-activations'
        // block-scaled pair (MXFP8 dense, in place of f16-accumulate-prefill).
        {
            const std::size_t k = std::max<std::size_t>({std::size_t(c.hidden_size), std::size_t(c.gdn.value_width()),
                                                         std::size_t(c.attention.query_width())});
            if (ops::has_route(o.fast_paths.prefill_routes, ops::LinearRoutes::F16Accumulate)) {
                bytes += ops::linear_f16_accumulate_workspace_bytes(dim(k), std::max(columns, rounds));
            }
            if (ops::has_route(o.fast_paths.prefill_routes, ops::LinearRoutes::Fp8A8PairBlock32)) {
                bytes += ops::linear_fp8_a8_pair_block32_workspace_bytes(dim(k), std::max(columns, rounds));
            }
        }
        if (W > 1) {
            // Acceptance runs on a verification's rows only.
            const std::int32_t rows = verify_rows(o, d, lanes);
            std::size_t accept =
                ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(d.token_domain, 1, W - 1, 1, rows);
            if (((o.sampled_mtp_drafts && d.mtp) || d.dflash2) && sparse_acceptance(d.token_domain, W, lanes)) {
                accept = std::max(accept, ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                                              d.token_domain, ops::SpeculativeAcceptExecutionEnvelope{}, 1, W - 1, 1,
                                              rows));
            }
            // An n-gram tree round's gathered logits [vocab, tree_nodes] beside its acceptance (verify_paths).
            if (d.tree_paths != 0) {
                const std::size_t gathered = (o.bf16_logits ? 2ULL : 4ULL) * static_cast<std::size_t>(c.vocab_size) *
                                             static_cast<std::size_t>(d.tree_nodes);
                accept = std::max(accept, align(gathered) + ops::speculative_accept_sparse_tree_workspace_capacity_bytes(
                                                                d.token_domain, d.tree_nodes, 1, 1));
            }
            bytes += accept;
        }
        if (d.mtp) {
            bytes += execution::Forward::mtp_workspace_bytes(c, std::max(rounds, std::min(d.chunk, 512)), lanes,
                                                             d.head_rows, dim(o.max_context), o.kv_cache);
        }
        // The lossless route's calls: a scored window, or (generation) the cache form over the lanes.
        if (c.lossless) {
            bytes = std::max(bytes, execution::Forward::lossless_workspace_bytes(
                                        c, std::max(columns, rounds), o.causal_scoring ? 0 : dim(o.max_context), lanes) +
                                        ops::sampling_workspace_capacity_bytes(d.token_domain, 1, lanes));
        }
        // The DFlash2 drafter runs between Forward calls, in the same arena.
        if (d.dflash2) {
            bytes = std::max(bytes, execution::DFlash2::workspace_bytes(c, *d.dflash2_config, lanes, d.dflash_k + 1,
                                                                        dim(d.dflash2_config->window), o.max_context,
                                                                        d.neural_tree_paths != 0));
        }
        return bytes;
    }

    // Whether the sparse acceptance Op (sampled drafts' verifier) serves this token domain and these
    // verify widths and row counts.
    static bool sparse_acceptance(std::int32_t token_domain, std::int32_t W, std::int32_t lanes) {
        try {
            (void)ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                token_domain, ops::SpeculativeAcceptExecutionEnvelope{}, 1, W - 1, 1, lanes);
            return true;
        } catch (const std::invalid_argument&) {
            return false;
        }
    }

    // The next `bytes` of the block (a view; the block is freed with the Program); none for 0 bytes, as DeviceBuffer(0).
    DeviceSpan carve(std::size_t bytes) {
        if (bytes == 0) { return {}; }
        const std::uint64_t taken = (bytes + kProgramBlockAlignment - 1) / kProgramBlockAlignment * kProgramBlockAlignment;
        if (block_carved_ + taken > block_.bytes) {
            throw std::logic_error("Qwen4: the Program's allocations exceed its device block");
        }
        const DeviceSpan span{static_cast<std::byte*>(block_.p) + block_carved_, bytes};
        block_carved_ += taken;
        return span;
    }
    void allocate(DeviceBuffer& buffer, std::size_t bytes, std::uint64_t& tally) {
        buffer = DeviceBuffer::borrowed(carve(bytes));
        tally += bytes;
    }

    // The startup failure for device allocations the driver placed in system memory, with the
    // readings that found it (SpillGuard::readings).
    static std::string spill_message(std::uint64_t bytes, const std::string& readings) {
        return std::to_string(bytes >> 20) +
               " MiB of Infernix's VRAM allocations were placed in shared system memory by the driver's sysmem "
               "fallback: free VRAM, or lower --max-context, --max-concurrency or --prefill-chunk. Setting the NVIDIA "
               "Control Panel 'CUDA - Sysmem Fallback Policy' to 'Prefer No Sysmem Fallback' for this program makes "
               "this fail at allocation instead. Readings: " + readings + ".";
    }

    ProgramImpl(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
        : parameters_(parameters), device_(device), c_(parameters.model.config().text),
          options_(std::move(options)),
          volume_(options_.ngram_volume, ngram_table(), options_.ngram_in_ram), hash_(c_.ple.ngram, 0),
          plan_(plan_device(options_, parameters.model.config(), dim(parameters.model.resources().public_token_count))) {
        const auto& head = parameters_.draft_head;
        mtp_             = parameters_.mtp.has_value();
        dflash2_         = parameters_.dflash2.has_value();
        if (dflash2_ != plan_.dflash2) { throw std::logic_error("Qwen4: the bound DFlash2 drafter differs from its configuration"); }
        if (mtp_ != plan_.mtp || (mtp_ && (head.rows ? dim(head.rows->weight.n) : dim(c_.vocab_size)) != plan_.head_rows)) {
            throw std::logic_error("Qwen4: the bound drafter differs from its configuration");
        }
        const std::int32_t lanes = plan_.lanes;
        vocab_         = dim(c_.vocab_size);
        token_domain_  = plan_.token_domain;
        chunk_         = plan_.chunk;
        smallest_chunk_ = plan_.chunk;
        nominal_chunk_ = plan_.chunk;
        mtp_k_         = plan_.mtp_k;
        dflash_k_      = plan_.dflash_k;
        max_width_     = plan_.max_width;
        chain_width_   = plan_.chain_width;
        row_speculation_ = row_rounds(options_, plan_, plan_.lanes);
        columns_       = plan_.columns;
        kv_pages_      = plan_.kv_pages;
        width_         = dim(c_.residual_width());
        span_          = dim(c_.ple.conv_span());
        di_            = dim(c_.qsa.index_head_dim);
        r_             = dim(c_.qsa.compress_ratio);
        draft_min_logprob_ = options_.draft_min_p > 0.0 ? std::log(options_.draft_min_p)
                                                        : -std::numeric_limits<double>::infinity();
        sampled_drafts_ = options_.sampled_mtp_drafts && plan_.mtp && max_width_ > 1 &&
                          sparse_acceptance(plan_.token_domain, max_width_, plan_.lanes);
        if (options_.sampled_mtp_drafts && plan_.mtp && !sampled_drafts_) {
            diagnostic("sampled MTP drafts need the sparse acceptance's token domain; drafts stay one-hot",
                       DiagnosticLevel::Warning);
        }
        dflash_process_calibration_.reset();
        screened_head_ = options_.screened_lm_head;
        if (screened_head_ && !parameters_.output_head_screen) {
            throw std::logic_error("Qwen4: screened-lm-head needs the LM head's bound screen");
        }
        probe_ngram_volume();

        // Every fixed allocation below is checked against the plan and against device free memory
        // (an allocation the driver placed in system memory fails startup, design §19.3.7).
        vram_ = open_vram_budget_source(device_.device, options_.vram_past_budget);
        SpillGuard guard(*vram_);
        guard.begin();
        std::uint64_t allocated = 0;
        block_ = DeviceBuffer(plan_.bytes.block);
        // What the step page-locks beside its device allocations (the io images and the expert cache's host tables),
        // which the guard takes off the shared system memory use it reads (SpillGuard::end).
        const std::uint64_t pinned_before = pinned_buffer_bytes();

        allocate(state_backing_, plan_.gdn_bytes, allocated);
        state_backing_.fill(0);
        gdn_ = std::make_unique<LinearAttentionStatePool>(DeviceSpan{state_backing_.p, state_backing_.bytes}, plan_.gdn);
        allocate(ple_backing_, plan_.ple, allocated);
        ple_backing_.fill(0);
        allocate(tails_backing_, plan_.tails, allocated);
        tails_backing_.fill(0);
        window_geometry_ = prefix::kv_window_geometry(c_, options_.kv_cache, mtp_,
                                                      static_cast<std::uint32_t>(options_.max_concurrency));
        if (window_geometry_.present()) {
            allocate(window_backing_, plan_.window, allocated);
            window_backing_.fill(0); // zero tags never match a row's (tags are odd)
        }

        kv_geometry_ = prefix::kv_page_geometry(c_, options_.kv_cache, mtp_);
        if (plan_.kv_elastic) {
            kv_vmm_  = std::make_unique<VmmRange>(device_.device, plan_.kv, kKvChunkBytes);
            kv_span_ = DeviceSpan{kv_vmm_->base(), plan_.kv};
            if (!map_kv(*kv_vmm_, plan_.kv_base_pages)) { throw std::runtime_error("Qwen4: the KV pool's base pages do not fit"); }
            allocated += kv_vmm_->mapped_bytes();
        } else if (plan_.kv_floor_pages != 0) {
            // A topped-up pool's range (a member of its own: none of the elastic pool's growth and shrinking applies).
            kv_top_up_vmm_ = std::make_unique<VmmRange>(device_.device, plan_.kv, kKvChunkBytes);
            kv_span_       = DeviceSpan{kv_top_up_vmm_->base(), plan_.kv};
            if (!map_kv(*kv_top_up_vmm_, plan_.kv_floor_pages)) {
                throw std::runtime_error("Qwen4: the KV pool's pages do not fit");
            }
            allocated += kv_top_up_vmm_->mapped_bytes();
        } else {
            allocate(kv_backing_, plan_.kv, allocated);
            kv_backing_.fill(0);
            kv_span_ = DeviceSpan{kv_backing_.p, kv_backing_.bytes};
        }
        pool_   = std::make_unique<DeviceKVPagePool>(kv_span_, plan_.pool);
        tables_ = std::make_unique<KVExecutionTablePool>(kv_span_, plan_.tables, *pool_);
        if (plan_.kv_elastic) { pool_->set_backed_pages(plan_.kv_base_pages); }
        if (plan_.kv_floor_pages != 0) { pool_->set_backed_pages(plan_.kv_floor_pages); }
        // N-gram trees: each side row's table row and copy-on-write pages, held for the Program's life (the lowest
        // pages, inside an elastic pool's base).
        if (plan_.tree_paths > 1) {
            for (std::int32_t r = 1; r < plan_.tree_paths; ++r) { tree_rows_.push_back(tables_->acquire(lanes + r - 1)); }
            std::optional<DeviceKVPageReservation> reservation = pool_->reserve(plan_.tree_pages);
            if (!reservation) { throw std::runtime_error("Qwen4: the KV pool holds no n-gram tree pages"); }
            tree_reservation_ = std::move(*reservation);
            tree_pages_.reserve(plan_.tree_pages);
            pool_->materialize(tree_reservation_, plan_.tree_pages, tree_pages_);
        }

        io_layout_ = plan_.io;
        allocate(io_device_, io_layout_.bytes, allocated);
        io_host_ = PinnedHostBuffer(io_layout_.bytes);
        allocate(pair_io_, plan_.pair_io, allocated);
        pair_host_ = PinnedHostBuffer(plan_.pair_io);
        if (plan_.embed_rows != 0) {
            allocate(embed_rows_, plan_.embed_rows, allocated);
            embed_ids_host_ = PinnedHostBuffer(4ULL * static_cast<std::size_t>(plan_.chunk));
            // The least priority: the call it runs beside keeps its SMs first.
            int least_priority = 0, greatest_priority = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
            CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.embed_stream, cudaStreamNonBlocking, least_priority));
        }
        allocate(logits32_, plan_.logits32, allocated);
        allocate(logits16_, plan_.logits16, allocated);
        if (plan_.tree_paths != 0) {
            allocate(tree_device_, 4ULL * plan_.tree_io.words, allocated);
            tree_host_ = PinnedHostBuffer(4ULL * plan_.tree_io.words);
        }
        allocate(sampled_, 4ULL * lanes, allocated);
        allocate(sample_pos_, 4ULL * lanes, allocated);
        allocate(configs_, sizeof(ops::SamplingConfig) * lanes, allocated);
        allocate(token_counts_, plan_.token_counts, allocated);
        token_counts_.fill(0);
        host_sampled_ = PinnedHostBuffer(4ULL * lanes);
        host_configs_ = PinnedHostBuffer(sizeof(ops::SamplingConfig) * lanes);
        allocate(gate_stats_, kGateStatsBytes * lanes, allocated);
        gate_stats_.fill(0);
        // Another FP8 volume's per-tensor scale or NVFP4 volume's multiplier (resolve_ngram_volume): the
        // artifact's ngram_scale serves only its own table.
        if (const auto scale = ngram_table().fp8_scale) {
            allocate(ngram_scale_, sizeof(*scale), allocated);
            ngram_scale_.copy_from_host(&*scale, sizeof(*scale), 0);
        }
        if (const auto scale = ngram_table().nvfp4_scale) {
            allocate(ngram_scale_, sizeof(*scale), allocated);
            ngram_scale_.copy_from_host(&*scale, sizeof(*scale), 0);
        }
        allocate(constraint_, constraint_bytes(lanes, max_width_), allocated);
        constraint_pinned_ = PinnedHostBuffer(constraint_bytes(lanes, max_width_));
        allocate(grammar_masks_, grammar_mask_bytes(token_domain_, lanes, max_width_), allocated);
        grammar_host_ = PinnedHostBuffer(grammar_mask_bytes(token_domain_, lanes, max_width_));
        grammar_held_.assign(static_cast<std::size_t>(lanes) * static_cast<std::size_t>(max_width_), nullptr);
        if (options_.causal_scoring) {
            allocate(score_residuals_, plan_.score_residuals, allocated);
            allocate(score_logits_, plan_.score_logits, allocated);
            allocate(score_logits16_, plan_.score_logits16, allocated);
            allocate(score_io_, plan_.score_io, allocated);
            allocate(score_hidden_, plan_.score_hidden, allocated);
            score_host_ = PinnedHostBuffer(plan_.score_io);
        }
        init_ablation(allocated);
        constraint_host_.assign(static_cast<std::size_t>(lanes * max_width_), -1);
        publish_pinned_word(gate_ready(), 0); // pinned memory starts undefined; 0 is never a round's word
        publish_pinned_word(commit_gate_ready(), 0);

        execution::ForwardState state;
        state.gdn      = gdn_.get();
        state.ple_conv = Tensor(ple_backing_.p, DType::BF16, {width_, span_, lanes});
        for (std::uint32_t l = 0; l < c_.attention_layers; ++l) {
            state.qsa_tails.push_back(Tensor(static_cast<std::byte*>(tails_backing_.p) +
                                                 static_cast<std::size_t>(l) * di_ * (r_ - 1) * lanes * 2,
                                             DType::BF16, {di_, r_ - 1, lanes}));
        }
        const auto layout   = c_.lossless ? paged_kv_lossless_storage_layout(dim(c_.attention.head_dim))
                                          : paged_kv_storage_layout(options_.kv_cache, dim(c_.attention.head_dim));
        const auto kv_heads = dim(c_.attention.kv_heads);
        execution::ForwardKV kv;
        kv.block_tables  = tables_->matrix();
        std::fill_n(unpackable_flag(0), kUnpackableFlags, 0);
        for (std::uint32_t l = 0; l < plan_.kv_layers; ++l) {
            const prefix::PlaneRange planes = prefix::kv_layer_planes(kv_geometry_, l);
            std::size_t plane               = planes.begin;
            ops::QsaKVLayer layer;
            layer.kv.storage      = options_.kv_cache;
            layer.kv.head_dim     = dim(c_.attention.head_dim);
            layer.kv.num_kv_heads = kv_heads;
            layer.kv.unpackable   = unpackable_flag(0); // indexed by table row (ops::QsaKVLayer)
            layer.kv.k_pages      = pool_->plane(plane++);
            if (layout.key.has_scale()) { layer.kv.k_scale_pages = pool_->plane(plane++); }
            layer.kv.v_pages = pool_->plane(plane++);
            if (layout.value.has_scale()) { layer.kv.v_scale_pages = pool_->plane(plane++); }
            layer.pooled_pages = pool_->plane(plane++);
            if (window_geometry_.present()) { layer.kv.window = prefix::kv_window_view(window_geometry_, window_backing_.p, l); }
            if (plane != planes.end) { throw std::logic_error("Qwen4: KV planes do not match the page geometry"); }
            if (l < c_.attention_layers) {
                kv.layers.push_back(layer);
            } else {
                kv.mtp = layer;
            }
        }
        if (mtp_) {
            state.mtp_tails = Tensor(static_cast<std::byte*>(tails_backing_.p) +
                                         static_cast<std::size_t>(c_.attention_layers) * di_ * (r_ - 1) * lanes * 2,
                                     DType::BF16, {di_, r_ - 1, lanes});
            allocate_mtp(lanes, allocated);
            state.mtp_ones = Tensor(mtp_ones_.p, DType::FP32, {dim(c_.hc.streams), mtp_columns_});
        }
        execution::ForwardExperts experts;
        experts.frames.assign(c_.num_hidden_layers, nullptr);
        if (max_width_ > 1) { allocate_verification(lanes, allocated); }
        if (plan_.dflash2) { allocate_dflash2(lanes, allocated); }
        if (plan_.drafter_pool > 0) { create_drafter_pool(experts, allocated); }
        work_capacity_ = plan_.work;
        wide_work_     = plan_.wide_work;
        work_          = std::make_unique<WorkspaceArena>(carve(work_capacity_));
        allocated += work_capacity_;
        // The wide arena's planner (candidates QG-01), from the parameters alone: the load-time chunk fits below run
        // before the Forward exists. The lossless route keeps its workspace formula.
        if (!c_.lossless) {
            planner_ = execution::Forward::planner(parameters_, device_, *work_, dim(options_.max_context),
                                                   options_.fast_paths, options_.kv_cache);
            // The chunk's wide arena by the forward's plan (the device plan's figure is the formula's, made before
            // the parameters bound).
            if (wide_work_ > 0) { wide_work_ = wide_need(chunk_); }
        }

        // The promotions' copy sources: the banks where the device reads them (cudaMemcpyBatchAsync
        // faults on a registered block's host address where the device maps it elsewhere: WDDM).
        std::vector<const std::uint8_t*> banks;
        std::vector<std::uint64_t> host_strides; // each bank's own record stride (a GGUF import's vary)
        std::uint64_t record_stride = 0;
        // The pinned banks' CSF tables (runtime::expert_offload::compress_banks; empty when none is compressed):
        // promotions and the prefill ring copy those records' compressed bytes and expand them on the device.
        std::vector<ops::offloaded_moe::csf::BankTables> csf_banks;
        if (options_.resident_experts != parameters_.model.resident_experts() ||
            (options_.resident_experts && (options_.expert_cache || options_.prefill_stream || options_.prefill_cpu_split ||
                                           options_.cpu_expert_jobs != 0 || options_.cpu_assist_jobs != 0 ||
                                           options_.expert_ram_bytes != 0 || plan_.drafter_pool > 0))) {
            throw std::logic_error("Qwen4: the resident expert mode needs resident banks and no offload service");
        }
        if (options_.resident_experts) {
            // Every routed expert is read in place from its device-resident bank (forward.cpp's expert source passes the
            // bank as the records, an all -1 frame table and no staging): the residency keeps only its tables.
            for (const execution::BlockParameters* stored : stored_layer_parameters()) {
                const execution::BlockParameters& layer = *stored;
                if (layer.moe.bank->planes.records != nullptr || layer.moe.bank->planes.device_records == nullptr) {
                    throw std::logic_error("Qwen4: a resident expert bank holds device records only");
                }
            }
            allocate(staging_, plan_.staging, allocated);
            residency_ = std::make_unique<ExpertResidency>(ExpertResidency::Resident{}, expert_layout(c_));
            // The Vision encode window an offloaded Program lends from its frames (vision_lend).
            if (plan_.bytes.vision_window != 0) { allocate(vision_window_, plan_.bytes.vision_window, allocated); }
        } else {
            for (const execution::BlockParameters* stored : stored_layer_parameters()) {
                const execution::BlockParameters& layer = *stored;
                banks.push_back(reinterpret_cast<const std::uint8_t*>(layer.moe.bank->planes.device_records));
                host_strides.push_back(layer.moe.bank->planes.record_stride);
                record_stride = std::max(record_stride, layer.moe.bank->planes.record_stride);
                bank_host_bytes_ += layer.moe.bank->planes.record_stride * c_.moe.experts;
                csf_banks.push_back(layer.moe.bank->planes.records != nullptr ? layer.moe.bank->csf
                                                                               : ops::offloaded_moe::csf::BankTables{});
            }
            if (std::none_of(csf_banks.begin(), csf_banks.end(), [](const auto& t) { return static_cast<bool>(t); })) {
                csf_banks.clear();
            }
            if (record_stride != plan_.record_stride ||
                (!c_.exact_experts && std::any_of(host_strides.begin(), host_strides.end(),
                                                 [&](std::uint64_t s) { return s != record_stride; }))) {
                throw std::logic_error("Qwen4: the expert banks' record stride differs from their format's");
            }
            // Staging slots for each layer call's misses (copied with a compact read window, design
            // 8.6), allocated before the frames take the remaining memory.
            allocate(staging_, plan_.staging, allocated);
            experts.staging_base  = static_cast<std::uint8_t*>(staging_.p);
            experts.staging_slots = plan_.staging_slots;
            // The expert cache's tables and route log; its frames come last (below).
            // A GGUF import's experts take Basalt's adaptive tier (IQ3_S decode 1.070-1.076x the LFRU in four A/Bs,
            // 2026-10-27/28, hit rate 84.6 against 85.1 % with half the promotions); NVFP4 and block-FP8 banks keep the LFRU
            // (Dense8 0.971x adaptive; FP4-Local with the candidate floor 1, 2026-10-30, 3 interleaved runs: 16K decode
            // 0.979x and struct 0.993x, slower in every pair, hit rate 88.9 against 89.4 %).
            const QType experts_format = parameters_.layers.front().moe.bank->planes.gate_up_format;
            const auto policy = experts_format != QType::NVFP4_MUL && experts_format != QType::FP8_E4M3FN_B128
                                    ? ExpertResidency::VramPolicy::Adaptive
                                    : ExpertResidency::VramPolicy::Lfru;
            residency_ = std::make_unique<ExpertResidency>(expert_layout(c_), std::move(banks), record_stride, columns_,
                                                           device_.device, host_strides, policy);
            if (!csf_banks.empty()) { residency_->set_csf(csf_banks, parameters_.layers.front().moe.bank->shape()); }
        }
        allocated += plan_.bytes.residency;
        if (allocated != plan_.bytes.fixed_bytes() || block_carved_ != plan_.bytes.block) {
            throw std::logic_error("Qwen4: the Program's device allocations differ from its device plan");
        }
        // The Program's own pinned buffers as they grew in the step, and the residency's (built in it). The drafter
        // pool's drain word and each buffer's rounding to pages are not counted: kilobytes, inside the guard's
        // tolerance.
        const std::uint64_t pinned_now  = pinned_buffer_bytes() + residency_->pinned_bytes();
        const std::uint64_t pinned_step = pinned_now > pinned_before ? pinned_now - pinned_before : 0;
        if (const std::uint64_t spilled = guard.end(allocated, pinned_step); spilled != 0) {
            throw std::runtime_error(spill_message(spilled, guard.readings(allocated)));
        }
        // The staging, shared-expert and split streams at the device's greatest priority (the decode graphs keep
        // it as node priorities, core/decode_graph.cpp), so their short kernels take an SM as the routed experts'
        // CTAs retire: the tensor-core gate/up holds ~90 % of an SM's registers and shared memory, and the shared
        // expert's SwiGLU waited ~30 us a layer for an SM. IQ3_S full layout, 2 runs each (2026-10-29): 16K
        // 263.6 -> 265.3 tok/s, struct 456.5 -> 463.3; the shared stream alone 265.8 / 455.4. (With the dp4a
        // kernels' smaller CTAs this measured 0.999x and was removed on 2026-10-28.) The 8-bit GGUF expert route and
        // FP4-Local's default route take the least priority instead (ProgramOptions::side_streams_least_priority).
        int least_priority = 0, greatest_priority = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
        const int side_priority = options_.side_streams_least_priority ? least_priority : greatest_priority;
        CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.stream, cudaStreamNonBlocking, side_priority));
        for (auto& event : overlap_.events) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
        experts.overlap_stream = overlap_.stream;
        experts.overlap_events = overlap_.events;
        CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.shared_stream, cudaStreamNonBlocking, side_priority));
        for (auto& event : overlap_.shared_events) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
        experts.shared_stream = overlap_.shared_stream;
        experts.shared_events = overlap_.shared_events;
        experts.shared_early  = options_.shared_expert_early;
        // The stream on which a forked call's staged misses compute (their down rows stage beside the gate/up pass;
        // Dense8 MTP decode +6.7 / +1.3 / +10.3 %, Ornith +1.6 / +8.0 / +4.6 %, IQ3_S within spread, 2026-10-27).
        {
            CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.split_stream, cudaStreamNonBlocking, side_priority));
            for (auto& event : overlap_.split_events) {
                CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
            experts.split_stream = overlap_.split_stream;
            experts.split_events = overlap_.split_events;
        }
        // The prefill chunk the expert cache can lend a wide workspace for, from the frames the
        // cache would start with now (sized below with the same demand, after the allocations
        // between); before the SSD tier, whose tickets are sized by the chunk.
        const std::int32_t planned_chunk = chunk_;
        const std::size_t planned_work   = wide_work_;
        if (options_.expert_cache) {
            const VramDemand demand = expert_frame_demand(residency_->frame_bytes());
            const VramSnapshot now  = vram_->query();
            const auto fit_start    = Clock::now();
            fit_wide_work_to_cache(size_expert_frames(now, demand).frames,
                                   size_expert_frames(nominal_snapshot(now), demand).frames);
            // The forward's plans are made here first (Forward::plan_run and its siblings, memoized per shape).
            diagnostic("prefill chunk fitted to the expert cache in " +
                           std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - fit_start).count()) +
                           " ms (wide arena " + std::to_string(wide_work_ >> 20) + " MiB at " + std::to_string(chunk_) +
                           " tokens)",
                       DiagnosticLevel::Debug);
        }
        // The SSD expert tier (design §19.3.7): the banks were not pinned; RAM slots hold the
        // records the tier keeps and the rest are read from the artifact when a round needs them.
        if (const auto& store = parameters_.model.expert_store(); store.has_value()) {
            for (std::uint32_t l = 0; l < store->layers(); ++l) {
                if (store->record_bytes(l) != host_strides[l]) {
                    throw std::logic_error("Qwen4: the expert store's records differ from the banks' strides");
                }
            }
            // Slots pooled by record size (a GGUF import's layers differ; HostExpertTier): a VRAM victim's
            // demotion copies its frame (its layer's pitch) into a slot of that size.
            HostExpertTier::Options tier;
            tier.ring = tier_ring_slots(options_, plan_.staging_slots);
            const std::uint32_t lists = tier.ring + tier.prefetch + tier.demotion;
            const std::uint64_t keys  = static_cast<std::uint64_t>(store->layers()) * store->experts();
            // Pinned slots up to every key besides the lists; unpinned records for the keys they leave.
            // With unpinned records, tier.bounce of the pinned slots stage their promotions and
            // tier.stream_bounce the prefill stream's copies of them.
            if (options_.prefill_stream && options_.expert_cache) {
                // A wide chunk streams about a layer's unpinned share of its experts.
                const double share = std::min(1.0, static_cast<double>(options_.expert_unpinned_bytes / record_stride) /
                                                       static_cast<double>(keys));
                const auto per_part = std::clamp<std::uint32_t>(
                    (static_cast<std::uint32_t>(std::ceil(share * store->experts())) + 15U) / 16U * 16U,
                    kStreamBounceMin, kStreamBounceMax);
                tier.stream_bounce = ExpertStream::kBounceParts * per_part;
            }
            tier.slots    = HostExpertTier::slots_for_bytes(*store, options_.expert_ram_bytes, tier);
            // The prefill stream's reads of SSD-only experts (one per layer walk span instead of one
            // per call) borrow RAM slots for the span (the lowest-ranked residents leave RAM).
            if (options_.prefill_stream && options_.expert_cache) { tier.stream = std::min(kStreamReadSlots, tier.slots / 8); }
            // The exclusive layout keeps RAM copies of as many VRAM experts as the RAM plan's reserve for a prefill's
            // loan and the KV growth (a loan takes shadowed experts first): without a floor the
            // shadows were RAM's first victims, a loan found 804 of its ~3,250 and the experts it evicted without a copy
            // came back from the SSD (2026-10-28, IQ3_S at 16K).
            if (options_.expert_ram_exclusive && options_.expert_cache) {
                // The frames the cache is sized to: its average frame, as every other sizing (a GGUF import's records
                // differ by layer, and the largest record undercounted the frames, and so the shadows, by their ratio).
                const std::uint64_t frames =
                    size_expert_frames(vram_->query(), expert_frame_demand(residency_->frame_bytes())).frames;
                tier.shadow_floor =
                    static_cast<std::uint32_t>(std::llround(static_cast<double>(frames) * options_.expert_shadow_share));
            }
            const std::uint32_t reserved =
                options_.expert_unpinned_bytes >= record_stride ? lists + tier.bounce + tier.stream_bounce : lists;
            tier.unpinned = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                options_.expert_unpinned_bytes / record_stride, keys - std::min<std::uint64_t>(keys, tier.slots - std::min(tier.slots, reserved))));
            tier.min_slots    = std::max<std::uint32_t>(kMinTierSlots, lists + kMinTierSlots / 2);
            tier.pin_reserve  = options_.later_pinned_bytes;
            const std::uint32_t needed = tier.min_slots + (tier.unpinned > 0 ? tier.bounce + tier.stream_bounce : 0U);
            if (tier.slots < needed) {
                throw std::runtime_error(
                    who() + ": the SSD expert tier needs RAM for at least " + std::to_string(needed) +
                    " pinned expert slots (" + std::to_string(tier.slots) +
                    " fit in the RAM ledger's page-locked expert share; on Windows page-locked memory is limited to "
                    "the GPU's shared memory, so lower --host-context-mib or close programs that use it)");
            }
            fetch_channel_ = std::make_unique<ops::offloaded_moe::FetchChannel>();
            tier.fetch     = fetch_channel_.get();
            // A layer walk's step calls ceil(layers / n) layers once per chunk of its n-chunk span (one
            // tier round per step): at most layers + n - 1 layer calls, with the narrowest chunk the KV
            // pool's growth cuts the default route's to.
            tier.layer_calls = store->layers() + kWalkMaxTokens / static_cast<std::uint32_t>(std::max(smallest_chunk_, 1)) + 1U;
            // An expert stripe on a second drive: each record's tail is read from it while its head
            // is read from the artifact, at the same depth per drive.
            const ExpertStore* records = &*store;
            if (!options_.expert_stripe.empty()) {
                striped_store_.emplace(with_stripe(*store, read_expert_stripe(options_.expert_stripe),
                                                   parameters_.model.info().artifact_id));
                records = &*striped_store_;
                tier.io.demand_depth *= 2;
                tier.io.total_depth = tier.io.demand_depth + tier.io.restore_depth + tier.io.prefetch_depth;
                diagnostic("SSD tier: expert record tails from " + options_.expert_stripe.string(),
                           DiagnosticLevel::Info);
            }
            // An EngineHost's slots: the records a chunk holds are this artifact's (its id), read whole; a stripe reads
            // the same bytes, so it shares them.
            if (options_.expert_slot_pool) {
                tier.pool          = options_.expert_slot_pool;
                tier.pool_identity = pool_identity();
            }
            // --expert-csf (LoadOptions::expert_csf) with NVFP4 banks: the RAM slots hold CSF records (the fill's and the
            // refills', compressed on the copy threads), ~5 % fewer bytes for each promotion, staged miss and CPU walk.
            if (parameters_.model.options().expert_csf) {
                std::vector<const runtime::expert_offload::ExpertBank*> banks;
                for (const execution::BlockParameters* stored : stored_layer_parameters()) {
                    banks.push_back(stored->moe.bank);
                }
                tier.csf = runtime::expert_offload::tier_csf_shape(banks);
            }
            // The slots page-lock beside the startup fill's reads (HostExpertTier::fill_pool, candidates QK-06): a pool of
            // this start's own holds the chunks with the first keys of the fill order read into them, and the tier takes
            // them and keeps those records. Not with an EngineHost's pool (its chunks already hold records), an expert
            // stripe or CSF records.
            if (!options_.expert_slot_pool && options_.expert_stripe.empty() && !tier.csf) {
                const auto [load, source] = startup_expert_state(false);
                (void)source;
                const std::vector<std::uint32_t> order = tier_fill_order(load.state ? &*load.state : nullptr);
                startup_pool_ = std::make_shared<runtime::expert_offload::HostSlotPool>([](void* p) { (void)cudaFreeHost(p); });
                startup_fill_ = HostExpertTier::fill_pool(*records, tier, order, *startup_pool_, pool_identity());
                tier.pool          = startup_pool_;
                tier.pool_identity = pool_identity();
                char line[256];
                std::snprintf(line, sizeof(line),
                              "SSD expert tier: %u records (%.1f GiB) read into %u slot chunks while they were "
                              "page-locked, in %.1f s (page-locking %.1f s), %u reads failed",
                              startup_fill_.records,
                              static_cast<double>(startup_fill_.records) * static_cast<double>(records->record_bytes()) /
                                  (1ULL << 30),
                              startup_fill_.chunks, startup_fill_.seconds, startup_fill_.pin_seconds, startup_fill_.failed);
                diagnostic(line, DiagnosticLevel::Debug);
            }
            tier_ = std::make_unique<HostExpertTier>(*records, std::move(tier));
            // What the tier did not take (another size, more than it pins) is released before anything else is
            // page-locked, so the Program ends with the memory a start without the host would hold.
            if (options_.expert_slot_pool) { options_.expert_slot_pool->release_idle(); }
            if (startup_pool_) { startup_pool_->release_idle(); }
            residency_->attach_tier(tier_.get(), options_.expert_ram_exclusive);
            if (tier_->refused_slots() > 0) {
                diagnostic("SSD expert tier: Windows refused to page-lock " + std::to_string(tier_->refused_slots()) +
                               " of the planned expert slots (its limit is the GPU's shared memory); they are kept as "
                               "unpinned records the CPU serves",
                           DiagnosticLevel::Warning);
            }
            if (!tier_->unpinned_lock_failure().empty()) {
                diagnostic("SSD expert tier: the OS would not lock the " + std::to_string(tier_->unpinned_records()) +
                               " unpinned expert records in RAM (" + tier_->unpinned_lock_failure() +
                               "); they still work, but under memory pressure the OS may page them out and responses slow down",
                           DiagnosticLevel::Warning);
            }
        }
        // After the tier (whose pinned slots are the probe's source when the banks stay in the
        // artifact), before the CPU service and the split take the measured rate.
        measure_link();
        device_error_ = PinnedHostBuffer(64);
        std::memset(device_error_.data(), 0, 64);
        experts.error = static_cast<std::uint32_t*>(device_error_.data());
        // TEMPORARY (INFERNIX_TMP_REPLAY_BENCH): the replay bench's round clock and CPU-wait word.
        if (temporary_switches::integer("INFERNIX_TMP_REPLAY_BENCH", -1, -1, std::int64_t{1} << 40) >= 0) {
            replay_clock_ = std::make_unique<RoundClock>();
            replay_wait_  = DeviceBuffer(256); // outside the planned ledger: one word, bench runs only
            replay_wait_.fill(0);
            experts.wait_ns = static_cast<unsigned long long*>(replay_wait_.p);
        }
        // The prefill stream copies records into ring slots of the frame pitch; a GGUF import's
        // banks keep their own (smaller) strides.
        if (options_.prefill_stream && options_.expert_cache) {
            ExpertStream::RecordOf record_of;
            if (tier_) {
                record_of = [tier = tier_.get()](std::uint32_t layer, std::uint32_t expert) {
                    return tier->record(tier->key(layer, expert));
                };
            } else {
                std::vector<const std::uint8_t*> banks; // device addresses: the stream batches its copies
                for (const execution::BlockParameters* stored : stored_layer_parameters()) {
                    banks.push_back(reinterpret_cast<const std::uint8_t*>(stored->moe.bank->planes.device_records));
                }
                record_of = [banks = std::move(banks), host_strides](std::uint32_t layer, std::uint32_t expert) {
                    return banks[layer] + static_cast<std::size_t>(expert) * host_strides[layer];
                };
            }
            ExpertStream::Hold hold;
            ExpertStream::SsdReads ssd;
            if (tier_) {
                hold = [tier = tier_.get()](std::uint32_t layer, std::uint32_t expert) {
                    tier->stream_pin(tier->key(layer, expert));
                };
                ssd.read = [tier = tier_.get()](std::uint32_t layer, std::uint32_t expert) {
                    return tier->stream_read(tier->key(layer, expert));
                };
                ssd.wait    = [tier = tier_.get()](std::int32_t slot) { return tier->stream_wait(slot); };
                ssd.release = [tier = tier_.get()](std::int32_t slot) { tier->stream_release(slot); };
                ssd.layer_cap = [tier = tier_.get()](std::uint32_t layer) { return tier->stream_layer_cap(layer); };
            }
            expert_stream_ = std::make_unique<ExpertStream>(c_.stored_layers(), c_.moe.experts, record_stride,
                                                                       std::move(record_of), !tier_, std::move(hold),
                                                                       host_strides, std::move(ssd));
            if (!csf_banks.empty()) { expert_stream_->set_csf(csf_banks, parameters_.layers.front().moe.bank->shape()); }
            if (tier_ && tier_->csf()) {
                expert_stream_->set_tier_csf(
                    [tier = tier_.get()](std::uint32_t layer, std::uint32_t expert) {
                        return tier->record_csf(tier->key(layer, expert));
                    },
                    *tier_->csf());
            }
            if (tier_ && tier_->stream_bounce_slots() > 0) {
                // Unpinned records stream through the tier's bounce slots, still two layers ahead.
                HostExpertTier* tier = tier_.get();
                expert_stream_->set_staging(ExpertStream::Staging{
                    .unpinned = [tier](std::uint32_t layer, std::uint32_t expert) {
                        return tier->unpinned_record(tier->key(layer, expert));
                    },
                    .slot     = [tier](std::uint32_t i) { return tier->stream_bounce_slot(i); },
                    .copy     = [tier](std::span<const std::pair<std::uint8_t*, const std::uint8_t*>> copies) {
                        tier->copy_records(copies);
                    },
                    .per_part = tier->stream_bounce_slots() / ExpertStream::kBounceParts});
            }
            experts.stream = expert_stream_.get();
        }
        // Without the expert stream, a prompt call enqueued on an idle device reads its n-gram rows behind the gate
        // into a pinned image of its own (run_rows_behind): the io image's rows are restaged for the next call while
        // this call's gated copy may still wait at ple.layer.
        if (!expert_stream_ && io_layout_.mtp_ids > io_layout_.ngram) {
            gate_rows_host_ = PinnedHostBuffer(io_layout_.mtp_ids - io_layout_.ngram);
        }
        // CPU-served misses for decode and verify calls, and for every call of at most
        // kMaxCpuColumns columns (short prompts, chunk remainders, forced tokens), whose experts are
        // all thin and so give the same bits on either device (design 16.2); wider prefill chunks
        // stay on the GPU.
        // A GGUF import's records are computed by the ggml CPU route (ops/offloaded_sparse_moe/cpu/ggml_expert.h).
        // What the offload switches resolved to (their values are in the startup log's temporary switches line).
        {
            // Every expert in RAM (no SSD tier) or the exclusive layout's tier: the staging rule's own case (plan).
            testing::note_staging(plan_.staging_slots, options_.expert_ram_bytes == 0 || options_.expert_ram_exclusive);
            std::string line = "expert offload (temporary switches resolved): staging slots " +
                               std::to_string(plan_.staging_slots);
            if (one_column_divisor() != 0) {
                line += "; plain decode one-column divisor " + std::to_string(plain_divisor(0)) + " below " +
                        std::to_string(runtime::expert_offload::kPlainDivisorContext) + " context tokens, " +
                        std::to_string(plain_divisor(runtime::expert_offload::kPlainDivisorContext)) + " from there";
            }
            diagnostic(line, DiagnosticLevel::Debug);
        }
        // The team's size and CPUs (INFERNIX_TMP_CPU_PLACEMENT; today unpinned). The engine thread is not
        // isolated: Dense8 +0.15 %, IQ3_S -0.14 % (2026-10-28).
        placement_ = runtime::expert_offload::cpu_placement(
            temporary_switches::offload(),
            c_.exact_experts ? options_.cpu_ggml_expert_workers : options_.cpu_expert_workers);
        const std::uint32_t cpu_workers = this->cpu_workers();
        const std::uint32_t cpu_jobs    = options_.cpu_expert_jobs;
        const std::uint32_t assist_jobs = options_.cpu_assist_jobs;
        if (cpu_workers > 0 && cpu_jobs > 0) {
            // An A/B arm of the placement, or a team the host cut, shows without debug logging.
            if (!placement_.text.empty()) {
                diagnostic(placement_.text, placement_.announce ? DiagnosticLevel::Info : DiagnosticLevel::Debug);
            }
            // The team's rate sets the decode miss split (design §19.3.12): the service starts on the
            // reference rates, and its channels take the measured split after the warm start (below).
            // Decode and verification calls are CPU-served up to decode_columns; prefill calls up to
            // assist_max_columns take the assist cap (wider chunks stream or stage on the GPU).
            const int decode_columns = std::max(ops::offloaded_moe::kMaxCpuColumns, lanes * max_width_);
            const bool assist        = assist_jobs > 0 && decode_columns < assist_max_columns();
            // With the multiplicity planner (mult_miss_plan) the channels' job cap scales
            // with the round's column budget (lanes * max_width_ * top_k, at most min(E, kMaxCpuJobs)), so
            // the planner's cost cut, not the cap of cpu_expert_jobs, decides how many thin misses go to the
            // CPU. The calls the planner does not plan keep cpu_expert_jobs (ForwardExperts::unplanned_cpu_jobs).
            const std::uint32_t decode_cpu_jobs = [&]() -> std::uint32_t {
                const std::uint32_t limit = static_cast<std::uint32_t>(ops::offloaded_moe::kMaxCpuJobs);
                if (!mult_miss_plan()) { return std::min<std::uint32_t>(cpu_jobs, limit); }
                const std::uint64_t upper = static_cast<std::uint64_t>(lanes) *
                                            static_cast<std::uint64_t>(max_width_) *
                                            static_cast<std::uint64_t>(c_.moe.top_k);
                const std::uint64_t cap   = std::min<std::uint64_t>(c_.moe.experts, limit);
                return static_cast<std::uint32_t>(std::min<std::uint64_t>(cap, std::max<std::uint64_t>(cpu_jobs, upper)));
            }();
            std::vector<ops::offloaded_moe::CpuMissService::Layer> service_layers;
            for (const execution::BlockParameters* stored : stored_layer_parameters()) {
                const execution::BlockParameters& layer = *stored;
                service_layers.push_back({.records       = reinterpret_cast<const std::uint8_t*>(layer.moe.bank->planes.records),
                                          .record_stride = layer.moe.bank->planes.record_stride,
                                          .csf           = layer.moe.bank->planes.records != nullptr ? layer.moe.bank->csf.host
                                                                                                     : nullptr,
                                          .scales        = layer.moe.bank->scales.data(),
                                          .ggml          = ggml_format(*layer.moe.bank),
                                          .decode_scales = layer.moe.bank->decode_scales.empty()
                                                               ? nullptr
                                                               : layer.moe.bank->decode_scales.data()});
            }
            cpu_service_ = std::make_unique<ops::offloaded_moe::CpuMissService>(
                std::move(service_layers),
                ops::offloaded_moe::CpuMissService::Options{
                    .workers     = static_cast<int>(cpu_workers),
                    .max_jobs    = static_cast<int>(decode_cpu_jobs),
                    .max_columns = assist ? assist_max_columns() : decode_columns,
                    .pcie_divisor = pcie_divisor(),
                    .one_column_divisor = one_column_divisor(),
                    .pcie_share  = pcie_share(),
                    .wide_from   = assist ? decode_columns + 1 : 0,
                    .wide_jobs   = assist ? static_cast<int>(std::min<std::uint32_t>(assist_jobs, ops::offloaded_moe::kMaxCpuJobs)) : 0,
                    .cpus        = placement_.cpus,
                    .activation  = parameters_.layers.front().moe.bank->activation,
                    .narrow_a16  = cpu_narrow_a16(),
                    .ggml_a8     = cpu_ggml_a8(),
                    .nvfp4_a8    = cpu_narrow_a16() == ops::offloaded_moe::NarrowA16::kA8,
                    // W4A4 banks' W4A16 decode and verification calls (MoeConfig::a16_decode).
                    .a16_requests = c_.moe.a16_decode,
                    // The banks' geometry (Flash-Next's, or Qwen4-35B-A3B's with its experts offloaded): the
                    // default, Flash-Next's, made the 35B's smaller records read as an incomplete layer.
                    .shape       = parameters_.layers.front().moe.bank->shape(),
                    .records     = tier_.get(), // tier mode: SSD-only jobs read through the tier
                    .tier_csf_pitch = tier_ && tier_->csf() ? tier_->csf_pitch() : 0,
                    // Reported when it happens; check_device_error then stops the Engine with it.
                    .on_failure  = [this](const std::string& why) {
                        diagnostic(who() + ": the CPU expert service stopped serving misses: " + why,
                                   DiagnosticLevel::Error);
                    }});
            for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
                experts.cpu.push_back(cpu_service_->channel(static_cast<int>(c_.stored_layer(l))));
                // Plain decode's divisor follows the context (plain_divisor): the calls read it from
                // the io word each round uploads.
                if (one_column_divisor() != 0) {
                    experts.cpu.back().one_column_divisor_device =
                        reinterpret_cast<const std::int32_t*>(static_cast<std::byte*>(io_device_.p) + io_layout_.divisor);
                }
            }
            if (decode_cpu_jobs != std::min<std::uint32_t>(cpu_jobs, ops::offloaded_moe::kMaxCpuJobs)) {
                experts.unplanned_cpu_jobs = static_cast<std::int32_t>(std::min<std::uint32_t>(cpu_jobs, ops::offloaded_moe::kMaxCpuJobs));
            }
            if (assist && expert_stream_ && options_.prefill_cpu_split) {
                split_policy_                 = std::make_unique<SplitPolicy>(*this);
                experts.split                 = split_policy_.get();
                experts.split_keep_columns    = split_keep_columns();
                experts.split_wide_keep_below = split_wide_keep_below();
            }
        }
        create_prefix_cache();

        // The VRAM expert cache takes what the fixed allocations, the reserve for graph
        // executables and the display headroom leave (design §19.3.7). Its frames are the one
        // elastic allocation: a chunk the driver places in system memory (another program took
        // memory since the reading) is given back and the cache stops growing there.
        std::optional<std::uint64_t> free_after_frames; // the debug line before the graphs' capture
        // Resident experts size no frames: their reserve is the one Engine::plan's sizing kept beside the KV pool
        // (plan_device_memory: a fixed pool's internal_reserve for the plan's graphs), which the memory summary and
        // the VRAM ledger report.
        if (!options_.expert_cache) { sizing_.reserve = internal_reserve(plan_.bytes.graph_bound, VramDemand{}.graph_bytes, false); }
        if (options_.expert_cache) {
            const VramDemand demand = expert_frame_demand(residency_->frame_bytes());
            sizing_                 = size_expert_frames(vram_->query(), demand);
            // Each pool maps whole chunks: one chunk of slack per pool (Engine::plan's too).
            const std::uint32_t slack =
                pool_slack_frames(residency_->pools(), ExpertResidency::kChunkBytes, residency_->frame_bytes());
            sizing_.frames = sizing_.frames > slack ? sizing_.frames - slack : 0U;
            diagnostic(sizing_.describe(), DiagnosticLevel::Debug); // its frames are the "of M frames" below
            const auto grown =
                residency_->resize(sizing_.frames, device_.stream, *vram_, GrowthLimit{sizing_.headroom, sizing_.reserve});
            if (grown.spilled != 0) {
                diagnostic(std::to_string(grown.spilled >> 20) + " MiB of the expert frames were placed in system memory "
                       "and given back; the expert cache starts with " + std::to_string(grown.frames) + " of " +
                       std::to_string(sizing_.frames) + " frames", DiagnosticLevel::Warning);
                diagnostic("expert frames: the chunk read as placed in system memory: " + grown.spill_readings,
                           DiagnosticLevel::Debug);
            } else if (grown.short_of_room) {
                diagnostic(short_of_room_line(grown.frames, sizing_.frames), DiagnosticLevel::Info);
            } else if (grown.refused) {
                diagnostic("the GPU refused expert-cache memory; the cache starts with " +
                                                     std::to_string(grown.frames) + " of " +
                                                     std::to_string(sizing_.frames) + " frames", DiagnosticLevel::Warning);
            }
            sizing_.frames = grown.frames;
            free_after_frames = vram_->query().device_free;
            start_vram_monitor(demand);
            const std::uint32_t nominal = size_expert_frames(nominal_snapshot(sizing_.snapshot), demand).frames;
            const std::uint64_t lends   = fit_wide_work_to_cache(grown.frames, nominal > slack ? nominal - slack : 0U);
            if (chunk_ != planned_chunk) {
                const bool narrows = options_.free_cache_resume && smallest_chunk_ < chunk_;
                diagnostic("prefill chunk " + std::to_string(planned_chunk) + " needs " + std::to_string(planned_work >> 20) +
                               " MiB of workspace, more than the expert cache can lend" +
                               (options_.free_cache_resume ? "" : " with the KV pool at its capacity") + " (" +
                               std::to_string(lends >> 20) + " MiB); prefilling at " + std::to_string(chunk_) + " tokens" +
                               (narrows ? ", and down to " + std::to_string(smallest_chunk_) + " as contexts fill the KV pool" : ""),
                           DiagnosticLevel::Warning);
            }
            if (options_.reproducible && options_.vram_in_use_before_load && chunk_ < nominal_chunk_) {
                diagnostic("the expert cache is smaller than the one the reproducible route fits its prefill chunk to (" +
                               std::to_string(*options_.vram_in_use_before_load >> 20) + " MiB of VRAM were in use before "
                               "loading, against a nominal " + std::to_string(runtime::expert_offload::kNominalInUseBytes >> 20) +
                               "): this launch prefills at " + std::to_string(chunk_) + " tokens instead of " +
                               std::to_string(nominal_chunk_) + ", so its output can differ from a launch that fits " +
                               std::to_string(nominal_chunk_) + " (free VRAM, or set --prefill-chunk " +
                               std::to_string(chunk_) + " on every launch)",
                           DiagnosticLevel::Warning);
            }
        }
        if (!options_.resident_experts) { // resident: no frames (ForwardExperts::frame_bases empty)
            for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
                experts.frame_bases.push_back(residency_->frame_base(c_.stored_layer(l)));
                experts.frame_pitches.push_back(residency_->frame_pitch(c_.stored_layer(l)));
            }
        }
        experts.route_log    = residency_->route_log();
        experts.route_stride = residency_->route_stride();
        for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) { experts.frames[l] = residency_->table(c_.stored_layer(l)); }
        experts.landing       = residency_->landing_table();
        experts.landed        = residency_->landed_log();
        experts.landing_slots = static_cast<std::int32_t>(ExpertResidency::kLandingSlots);
        experts.tail_skip_rank = static_cast<std::int32_t>(options_.expert_tail_skip);
        if (tier_) {
            for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
                experts.host_tables.push_back(residency_->record_table(c_.stored_layer(l)));
                experts.fetch.push_back(fetch_channel_->channel(static_cast<int>(c_.stored_layer(l))));
            }
            experts.tier_csf_pitch = tier_->csf() ? tier_->csf_pitch() : 0;
        }
        if (!options_.resident_experts) { warm_start_experts(); }
        // The CPU team's rates, read until they settle (cpu_rates.cpp) on the pinned banks or the SSD tier's
        // RAM copies (it has none before its fill), so the decode miss split follows this record size and CPU,
        // not the reference.
        if (cpu_service_) {
            measure_cpu_rate_settled(record_stride);
            const auto [wide_share, wide_from] = wide_link_share();
            const AssistShare assist           = assist_link_share();
            for (auto& channel : experts.cpu) {
                channel.pcie_divisor      = pcie_divisor();
                channel.pcie_share        = pcie_share();
                channel.wide_share        = wide_share;
                channel.wide_share_from   = wide_from;
                channel.assist_share      = assist.share;
                channel.assist_share_wide = assist.wide;
                channel.assist_ramp_from  = assist.ramp_from;
            }
        }
        if (mult_miss_plan()) { init_mult_miss_plan(experts); }
        if (!options_.route_trace.empty() && !options_.resident_experts) { // resident: no route log to trace
            trace_ = std::make_unique<RouteTrace>(
                options_.route_trace,
                RouteTraceSetup{.layers             = c_.num_hidden_layers,
                                .experts            = c_.moe.experts,
                                .top_k              = c_.moe.top_k,
                                .frames             = residency_->frames(),
                                .max_columns        = static_cast<std::uint32_t>(columns_),
                                .lanes              = options_.max_concurrency,
                                .max_width          = static_cast<std::uint32_t>(max_width_),
                                .mtp_draft_tokens   = static_cast<std::uint32_t>(mtp_k_),
                                .ngram_draft_tokens = options_.ngram_draft_tokens,
                                .prefill_chunk      = static_cast<std::uint32_t>(chunk_)});
        }
        forward_ = std::make_unique<execution::Forward>(parameters_, device_, *work_, std::move(state), std::move(kv),
                                                        std::move(experts), dim(options_.max_context), options_.fast_paths);
        // --dynamic-ablation: every cut reads the lanes' bytes, before any graph captures a call.
        if (gate_lanes_.p != nullptr) {
            forward_->set_lane_cut(static_cast<const std::uint8_t*>(gate_lanes_.p), gate_lanes_host_.data());
        }
        if (dflash2_) { create_dflash2_drafter(); }
        if (free_after_frames) {
            // What startup takes from the device after the frames' sizing, before the graphs (the sizing planned for
            // the graphs' reserve and the headroom only).
            device_.synchronize();
            diagnostic("VRAM after the expert frames: " + std::to_string(*free_after_frames >> 20) + " MiB free; " +
                           std::to_string(vram_->query().device_free >> 20) + " MiB before the CUDA graphs' capture",
                       DiagnosticLevel::Debug);
        }
        capture_graph_set();
        device_.synchronize();
        report_lane_cost(lanes, residency_->frame_bytes());
        report_prefill_groups();
    }

    const DeviceLayout& device_layout() const noexcept { return plan_; }
    const VramSizing& vram_sizing() const noexcept { return sizing_; }
    [[nodiscard]] ExpertRamFill expert_ram_fill() const noexcept {
        if (!tier_) { return {}; }
        return {.read = tier_->stats().prefill_reads, .kept = tier_->stats().kept};
    }
    // The expert cache's counters since startup and its size now (the per-request figures in
    // finish() are deltas of the same counters); nothing when the cache is off.
    [[nodiscard]] std::optional<ExpertCacheTotals> expert_cache_totals() const noexcept {
        if (!residency_) { return std::nullopt; }
        const ExpertResidency::Stats& s = residency_->stats();
        return ExpertCacheTotals{.frames     = residency_->frames(),
                                 .routed     = s.routed,
                                 .hits       = s.hits,
                                 .promotions = s.promotions,
                                 .landed     = s.landed,
                                 .cpu_served = cpu_service_ ? cpu_service_->served_experts() : 0};
    }

    // ---------------------------------------------------------------- admission
    RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
        const auto& data = qwen3_5::PreparedPromptAccess::view(prompt);
        std::shared_ptr<const VisionAdmission> vision;
        if (data.has_media()) { vision = plan_vision(data); }
        const auto n = static_cast<std::uint32_t>(data.token_ids.size());
        if (n == 0 || n > options_.max_context) {
            throw std::invalid_argument("Qwen4: the prompt is empty or exceeds max_context");
        }
        for (const TokenId id : options.readout_tokens) {
            if (id < 0 || id >= token_domain_) {
                throw std::invalid_argument("readout token is outside the public token domain");
            }
        }
        auto base                       = std::make_unique<BasePlanImpl>();
        base->readout_tokens            = options.readout_tokens;
        base->constraint                = compile_constraint(options.constraint);
        base->summary.prompt_tokens     = n;
        base->summary.requested_output_tokens = options.requested_output_tokens;
        const std::uint32_t capacity_output   = options_.max_context - n + 1U;
        base->summary.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
        base->summary.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                                    ? FinishReason::OutputLimit
                                                    : FinishReason::ContextCapacity;
        base->reuse                           = prefix_ != nullptr && options.allow_prefix_reuse && data.identity.reusable;
        base->summary.publish_continuation    = base->reuse;
        base->vision   = std::move(vision);
        base->sampling            = translate(options.sampling);
        base->sampling.gumbel_max = options_.gumbel_sampling;
        const std::uint32_t positions = std::min(options_.max_context, n + base->summary.effective_output_tokens);
        base->positions = positions;
        base->pages     = (positions + kPagedKVPageSize - 1) / kPagedKVPageSize;
        base->prompt = std::make_shared<const PreparedPrompt>(std::move(prompt));
        ablation_plan(*base, qwen3_5::PreparedPromptAccess::view(*base->prompt), options);
        return RequestBasePlan(std::move(base));
    }

    // The positions one round may write past the lane's frontier: a verification's columns and the
    // MTP drafter's cells (design §19.3.13).
    std::uint32_t round_positions() const noexcept {
        return static_cast<std::uint32_t>(std::max(max_width_, mtp_ ? mtp_k_ + 1 : 1)) + 1U;
    }

    // The KV pages a binding of `base` whose prefill ends at `end` reserves: through one round past
    // it, within the request's extent.
    std::uint32_t binding_pages(const BasePlanImpl& base, std::uint32_t end) const noexcept {
        std::uint32_t positions = std::min(base.positions, end + round_positions());
        // Without preemption the request holds its whole extent from admission (less a page of the
        // pool), so no unit of it grows and nothing pauses it.
        if (!options_.preemption) {
            const std::uint32_t pool = pool_->capacity_pages() > 1 ? pool_->capacity_pages() - 1U : 1U;
            positions = std::max(positions, std::min(base.positions, pool * static_cast<std::uint32_t>(kPagedKVPageSize)));
        }
        return (positions + kPagedKVPageSize - 1) / kPagedKVPageSize;
    }

    static PrefixReusePath reuse_path_for(runtime::prefix_cache::SnapshotKind kind) noexcept {
        return kind == runtime::prefix_cache::SnapshotKind::Endpoint ? PrefixReusePath::HybridEndpoint
                                                                     : PrefixReusePath::HybridSnapshot;
    }

    // A source over `selection` (absent: a root start without a prefix cache).
    SourceCandidate make_source(const BasePlanImpl& base, const qwen3_5::PreparedPromptData& data,
                                std::optional<PrefixSelection> selection) const {
        auto impl      = std::make_shared<QuoteImpl>();
        impl->summary  = base.summary;
        impl->sampling = base.sampling;
        impl->pages    = binding_pages(base, base.summary.prompt_tokens);
        impl->vision   = base.vision;
        SourceCandidate out;
        if (selection) {
            out.cached_block_tokens = selection->cached_tokens;
            if (selection->snapshot) {
                // Items inside the reused prefix are not encoded again (design §19.3.2).
                // An undecided --dynamic-ablation request keeps every item: a cut pass may start below its source.
                if (impl->vision && selection->frontier > 0 && !base.ablation.undecided()) {
                    impl->vision = plan_vision(data, selection->frontier);
                }
                out.reused_tokens = selection->frontier;
                out.reuse_path    = reuse_path_for(prefix_->index().snapshot(*selection->snapshot).kind);
            }
            impl->prefix = std::move(selection);
        }
        out.hybrid = std::move(impl);
        return out;
    }

    // The prefix cache's choice for the request (without a lane: a lane-resident snapshot is credited
    // at start_binding), then a root start.
    // A paused request (`paused`) is quoted as its binding will choose: one paused after its first token over
    // its ledger (bind_replay), whose deepest state is its pause's capture past the prompt. Quoted over the prompt
    // alone, it waited for the SSD tier to promote a prompt snapshot its binding never used.
    std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan& base, const ResumeState* paused) {
        const BasePlanImpl& b  = *base.impl_;
        ResumeStateImpl* resume = paused ? paused->impl_.get() : nullptr;
        const std::uint32_t maximum_frontier = resume ? resume->target : UINT32_MAX;
        const auto& prompt     = keyed_prompt(b, resume); // a cut request's keys are the cut's
        const bool over_ledger = resume && resume->generated && prefix_ && b.reuse;
        const auto& data       = over_ledger ? ledger_of(prompt, *resume) : prompt;
        std::vector<SourceCandidate> out;
        if (prefix_) {
            std::optional<PrefixSelection> chosen = prefix_select(data, b, kNoLane, resume);
            // The source it chose is being read from the SSD tier (hybrid-prefix-cache-spec §5.7): no
            // source yet; the Engine quotes it again when the read lands.
            if (prefix_ssd_wait_) { return {}; }
            const std::uint32_t reuse = chosen && chosen->snapshot ? chosen->frontier : 0U;
            // Coalescing only defers a fresh request (an empty list: the Engine asks again).
            if (b.reuse && maximum_frontier == UINT32_MAX && prefix_await_sibling(data, reuse)) { return {}; }
            // A root start over cached blocks says so (their state to resume from is gone): the log and the request
            // record report what the prefill computed again.
            PrefixSelection root      = prefix_root(data, b);
            root.cached_tokens        = chosen ? chosen->cached_tokens : 0U;
            if (chosen && chosen->snapshot && chosen->frontier > 0 && chosen->frontier <= maximum_frontier) {
                out.push_back(make_source(b, data, std::move(chosen)));
            }
            out.push_back(make_source(b, data, std::move(root)));
        } else {
            out.push_back(make_source(b, data, std::nullopt));
        }
        return out;
    }

    // How far a binding (start_binding, bind_replay) got: what a failure part-way must give back.
    enum class BindingStage : std::uint8_t { Taking, Pinned, Activating, Activated };

    // Gives back a binding that failed part-way on lane `index` (out of device memory at a slot reset or a
    // restore copy, fix sweep FS-01): the selection's own pins before its activation, the lane and what it
    // took (release), and, after a failed activation, whose pins lie split between the selection and the
    // lane, the cache, emptied once no lane maps it. The lane is free again, so the Engine's recovery finds
    // nothing half bound.
    void abandon_binding(std::uint32_t index, const std::optional<PrefixSelection>& selection,
                         BindingStage stage) noexcept {
        if (stage == BindingStage::Pinned && selection) { prefix_unpin(*selection); }
        if (stage == BindingStage::Activating) { clear_prefix_on_release_ = true; }
        release(index);
    }

    // Runs abandon_binding when its scope ends by an exception; a normal return (a shortage, a refusal, a
    // staged binding) gives back what it must itself.
    class BindingFailureGuard {
    public:
        BindingFailureGuard(ProgramImpl& self, std::uint32_t index, const std::optional<PrefixSelection>& selection,
                            const BindingStage& stage) noexcept
            : self_(self), index_(index), selection_(selection), stage_(stage) {}
        ~BindingFailureGuard() {
            if (std::uncaught_exceptions() > exceptions_) { self_.abandon_binding(index_, selection_, stage_); }
        }
        BindingFailureGuard(const BindingFailureGuard&)            = delete;
        BindingFailureGuard& operator=(const BindingFailureGuard&) = delete;

    private:
        ProgramImpl& self_;
        std::uint32_t index_;
        const std::optional<PrefixSelection>& selection_;
        const BindingStage& stage_;
        int exceptions_ = std::uncaught_exceptions();
    };

    // Stages the binding of `source` on `lane`: re-selects against the cache as it is now (crediting
    // a lane-resident snapshot), reserves the prompt plus one round, lends the Vision window
    // (vision_lend) and maps the cached blocks. The Begin the Engine published names the source's
    // frontier, so a changed choice is refused and the Engine falls back to the next source (the root).
    BindingReservation start_binding(const RequestBasePlan& base, runtime::LaneId destination,
                                     const SourceCandidate& source, ResumeState* resume) {
        if (source.hybrid == nullptr) { throw std::logic_error("Qwen4: a binding source carries no quote"); }
        if (resume != nullptr && resume->impl_ == nullptr) { throw std::logic_error("Qwen4: a resume carries no state"); }
        const QuoteImpl& q = *source.hybrid;
        const std::uint32_t index = destination.value;
        if (index >= options_.max_concurrency || lanes_[index].phase != Phase::Free || in_transaction()) {
            throw std::logic_error("Qwen4: the binding destination is not free");
        }
        // A request paused after its first token binds its ledger; one paused inside its prompt binds
        // the prompt again, from the deepest cached state (its pause published the frontier, but the
        // publication may have been refused or evicted since, so the state can lie below it).
        if (resume != nullptr && resume->impl_->generated) { return bind_replay(*base.impl_, index, *resume->impl_); }
        Lane& lane = lanes_[index];
        kv_busy();
        refit_chunk_for_binding(q.vision ? q.vision->window.lease_bytes : 0U);
        const BasePlanImpl& b = *base.impl_;
        ResumeStateImpl* paused = resume != nullptr ? resume->impl_.get() : nullptr;
        const auto& data      = keyed_prompt(b, paused); // a cut request's keys are the cut's
        const bool cut        = paused != nullptr && paused->ablation.state != AblationGate::State::Off
                                    ? paused->ablation.cut()
                                    : b.ablation.cut();
        std::optional<PrefixSelection> selection;
        BindingStage stage = BindingStage::Taking;
        const BindingFailureGuard guard(*this, index, selection, stage);
        if (prefix_) {
            if (q.prefix && q.prefix->snapshot) {
                selection = prefix_select(data, b, index, resume != nullptr ? resume->impl_.get() : nullptr);
                if (!selection || !selection->snapshot || selection->frontier != source.reused_tokens) {
                    return {}; // the quoted snapshot changed: no shortage, the Engine moves to the root source
                }
            } else {
                selection = prefix_root(data, b);
                if (resume != nullptr && resume->impl_->follow != PrefixFollow::Unknown) {
                    // A paused request starting over keeps its conversation's evidence (as prefix_select does).
                    selection->follow = resume->impl_->follow;
                    selection->plan   = plan_prefill(data, 0, {}, b.reuse, 0, selection->follow);
                }
            }
            prefix_pin(*selection);
            stage = BindingStage::Pinned;
        }
        lane.history.assign(data.token_ids.begin(), data.token_ids.end());
        lane.history.reserve(lane.history.size() + q.summary.effective_output_tokens + 1);
        lane.prompt_tokens  = static_cast<std::uint32_t>(lane.history.size());
        // A prompt with media keeps its M-RoPE positions; every other token is its index + delta.
        lane.rope.prompt_tokens = lane.prompt_tokens;
        lane.rope.delta         = data.rope_delta;
        if (data.has_media()) {
            lane.rope.prompt.assign(data.positions.begin(), data.positions.end());
        } else {
            lane.rope.prompt.clear();
        }
        // Reset before activation: a resume's activation sets the lane's frontier and state.
        lane.state_tokens   = 0;
        lane.vision_seconds = 0;
        lane.vision_timer.reset();
        lane.speculative    = {};
        lane.mtp_cells      = 0;
        lane.mtp_live       = mtp_;
        lane.dflash_frontier = 0;
        lane.row = tables_->acquire(static_cast<std::int32_t>(index));
        const auto shortage_of = [&](std::uint32_t need) {
            BindingReservation out;
            out.shortage.main_kv_pages = need > pool_->available_pages() ? need - pool_->available_pages() : 0;
            return out;
        };
        vision_make_room(q.vision.get());
        if (selection) {
            lane.prefix.reuse  = q.summary.publish_continuation;
            lane.prefix.hashes = data.block_hashes;
            lane.prefix.extras = data.block_extras;
            lane.prefix.trailing_extra = ablation_trailing_extra(data, cut);
            lane.prefix.hints  = data.tap_hints.hints;
            lane.prefix.exclusions = prefix_exclusions(data);
            // Make room before reserving: an elastic pool grows only for what eviction cannot free, so
            // idle cache blocks never hold memory the expert frames could use (design §19.3.11). Only room
            // the cache can give (binding_room_possible) is made.
            const bool room_possible = binding_room_possible(index, selection->need);
            if (room_possible) {
                pc_make_room(selection->need);
                if (pool_->available_pages() < selection->need) { (void)grow_kv(selection->need); }
            }
            auto reservation = room_possible ? pool_->reserve(selection->need) : std::nullopt;
            if (!reservation) {
                auto out          = shortage_of(selection->need);
                out.reclaim_cache = room_possible;
                prefix_unpin(*selection);
                lane.row = KVExecutionRowLease{};
                return out;
            }
            if (q.vision) {
                vision_reserve(lane, q.vision, data);
                if (auto refused = vision_lend(lane, index)) {
                    lane.vision.reset(); // nothing was lent
                    prefix_unpin(*selection);
                    lane.row = KVExecutionRowLease{};
                    return std::move(*refused);
                }
            }
            const std::uint64_t restored = prefix_->counters().host_restore_bytes;
            stage = BindingStage::Activating;
            prefix_activate(lane, index, *selection, *reservation, q.pages, resume != nullptr);
            stage = BindingStage::Activated;
            lane.prefix.cached_tokens  = selection->cached_tokens;
            lane.prefix.restored_bytes = prefix_->counters().host_restore_bytes - restored;
            lane.reservation    = std::move(*reservation);
            lane.prefix.reused  = selection->frontier;
            lane.calls          = selection->plan.ends;
            // A cut request takes no snapshot inside its prompt's first block (keyed by its tokens alone).
            if (cut) {
                std::erase_if(lane.prefix.taps, [](const runtime::prefix_cache::PlannedTap& tap) {
                    return tap.position < runtime::prefix_cache::kBlockTokens;
                });
            }
        } else {
            if (pool_->available_pages() < q.pages) { (void)grow_kv(q.pages); }
            auto reservation = pool_->reserve(q.pages);
            if (!reservation) {
                const auto out = shortage_of(q.pages);
                lane.row = KVExecutionRowLease{};
                return out;
            }
            if (q.vision) {
                vision_reserve(lane, q.vision, data);
                if (auto refused = vision_lend(lane, index)) {
                    lane.vision.reset(); // nothing was lent
                    lane.row = KVExecutionRowLease{};
                    return std::move(*refused);
                }
            }
            lane.pages.clear();
            lane.pages.reserve(q.pages);
            pool_->materialize(*reservation, q.pages, lane.pages);
            lane.reservation = std::move(*reservation);
            tables_->publish(lane.row.handle(), 0, std::span<const DeviceKVPageLease>(lane.pages), device_.stream);
            reset_slot(index);
            lane.calls = plan_prefill(data, 0, {}, false).ends;
        }
        lane.next_call = 0;
        clear_prompt_uses(lane);
        lane.mtp_accept.fill(kAcceptancePrior);
        lane.mtp_policy_rounds = 0;
        lane.mtp_cumulative.reset();
        lane.dflash_calibration = dflash_process_calibration_;
        lane.ngram_accept       = kNgramAcceptancePriors;
        // A new request's drafter rounds start from the process's (copy_choice), its tree gain from the prior.
        lane.drafter_tokens     = process_drafter_tokens_;
        lane.drafter_columns    = process_drafter_columns_;
        lane.drafter_rounds     = process_drafter_rounds_ > 0 ? 1U : 0U;
        lane.copyable_tokens    = process_copyable_tokens_;
        lane.copyable_columns   = process_copyable_columns_;
        lane.copyable_rounds    = process_copyable_rounds_ > 0 ? 1U : 0U;
        lane.tree_gain          = kTreeGainPrior;
        lane.neural_tree_gain   = process_neural_tree_gain_;
        if (max_width_ > 1) {
            // The n-gram proposer is built once the prompt's last call is enqueued (build_proposer).
            lane.proposer.reset();
            lane.speculative.enabled      = true;
            lane.speculative.backend      = mtp_       ? SpeculativeBackend::Mtp
                                            : dflash2_ ? SpeculativeBackend::DFlash2
                                                       : SpeculativeBackend::None;
            lane.speculative.draft_window = static_cast<std::uint32_t>(chain_width_ - 1);
            lane.speculative.accepted_per_position.assign(static_cast<std::size_t>(chain_width_ - 1), 0);
        }
        lane.sampling       = q.sampling;
        lane.readout        = b.readout_tokens;
        lane.prompt         = b.prompt;
        lane.constraint     = b.constraint;
        lane.constraint_round.clear();
        lane.constraint_trace.clear();
        lane.sampling.token_counts =
            static_cast<std::int32_t*>(token_counts_.p) + static_cast<std::size_t>(index) * token_domain_;
        *nonfinite_flag(index)  = 0; // the lane's earlier rounds have completed
        *unpackable_flag(index) = 0;
        lane.sampling.nonfinite = nonfinite_flag(index);
        lane.epoch           = ++next_epoch_;
        lane.phase           = Phase::Prefill;
        lane.prefill_ns      = 0;
        lane.decode_ns       = 0;
        lane.decode_share_ns = 0;
        lane.cache_at_admission = residency_->stats();
        lane.cpu_served_at_admission = cpu_service_ ? cpu_service_->served_experts() : 0;
        if (tier_) {
            lane.tier_at_admission   = tier_->stats();
            lane.losses_at_admission = tier_->controller().losses();
        }
        lane.ngram                   = {};
        lane.gate                    = {};
        lane.begin = runtime::BeginSummary{.prompt_tokens        = lane.prompt_tokens,
                                           .reused_prompt_tokens = source.reused_tokens,
                                           .prefix_reuse_path =
                                               source.reused_tokens ? source.reuse_path : PrefixReusePath::Root};
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(gate_stats_.p) + kGateStatsBytes * index, 0, kGateStatsBytes,
                                   device_.stream));
        lane.prefill_end    = lane.prompt_tokens;
        lane.replay         = false;
        lane.extent         = b.positions;
        lane.counted_tokens = lane.state_tokens;
        // A request paused inside its prompt keeps what it had measured, decided and reported.
        if (resume != nullptr) {
            restore_request(lane, *resume->impl_);
            lane.counted_tokens = resume->impl_->counted;
        }
        ablation_bind(lane, index, b, paused);
        transaction_lane_ = index;
        replaying_        = false;
        ++revision_;
        BindingReservation out;
        out.reserved = true;
        return out;
    }

    // ---------------------------------------------------------------- pause and replay (design §19.3.13)

    // The lane's request-level state a pause keeps (everything but the model state and the pages).
    void save_request(const Lane& lane, ResumeStateImpl& r) const {
        r.begin                   = lane.begin;
        r.prefill_ns              = lane.prefill_ns;
        r.decode_ns               = lane.decode_ns;
        r.decode_share_ns         = lane.decode_share_ns;
        r.vision_seconds          = vision_seconds_of(lane);
        r.speculative             = lane.speculative;
        r.mtp_accept              = lane.mtp_accept;
        r.mtp_policy_rounds       = lane.mtp_policy_rounds;
        r.mtp_cumulative          = lane.mtp_cumulative;
        r.dflash_calibration      = lane.dflash_calibration;
        r.ngram_accept            = lane.ngram_accept;
        r.drafter_tokens          = lane.drafter_tokens;
        r.drafter_columns         = lane.drafter_columns;
        r.drafter_rounds          = lane.drafter_rounds;
        r.copyable_tokens         = lane.copyable_tokens;
        r.copyable_columns        = lane.copyable_columns;
        r.copyable_rounds         = lane.copyable_rounds;
        r.tree_gain               = lane.tree_gain;
        r.neural_tree_gain        = lane.neural_tree_gain;
        r.constraint_trace        = lane.constraint_trace;
        r.cache_at_admission      = lane.cache_at_admission;
        r.cpu_served_at_admission = lane.cpu_served_at_admission;
        r.ngram                   = lane.ngram;
        r.gate                    = lane.gate;
        r.ablation                = lane.ablation;
        r.follow                  = lane.prefix.follow;
        r.lineage_echo            = lane.prefix.lineage_echo;
    }

    void restore_request(Lane& lane, const ResumeStateImpl& r) {
        lane.begin                   = r.begin;
        lane.prefill_ns              = r.prefill_ns;
        lane.decode_ns               = r.decode_ns;
        lane.decode_share_ns         = r.decode_share_ns;
        lane.vision_seconds          = r.vision_seconds;
        lane.speculative             = r.speculative;
        lane.mtp_accept              = r.mtp_accept;
        lane.mtp_policy_rounds       = r.mtp_policy_rounds;
        lane.mtp_cumulative          = r.mtp_cumulative;
        lane.dflash_calibration      = r.dflash_calibration;
        lane.ngram_accept            = r.ngram_accept;
        lane.drafter_tokens          = r.drafter_tokens;
        lane.drafter_columns         = r.drafter_columns;
        lane.drafter_rounds          = r.drafter_rounds;
        lane.copyable_tokens         = r.copyable_tokens;
        lane.copyable_columns        = r.copyable_columns;
        lane.copyable_rounds         = r.copyable_rounds;
        lane.tree_gain               = r.tree_gain;
        lane.neural_tree_gain        = r.neural_tree_gain;
        lane.constraint_trace        = r.constraint_trace;
        lane.cache_at_admission      = r.cache_at_admission;
        lane.cpu_served_at_admission = r.cpu_served_at_admission;
        lane.ngram                   = r.ngram;
        lane.gate                    = r.gate;
        lane.ablation                = r.ablation;
        // Its resume point is an endpoint by kind only: the lineage is what the first binding found.
        lane.prefix.follow           = r.follow;
        lane.prefix.lineage_echo     = r.lineage_echo;
    }

    // The resumed request's ledger as a prompt: its tokens through the next input, their RoPE
    // positions, and its lookup keys (the prompt's, chained over the output blocks as
    // prefix_publish chains them); no tap hints (a replay publishes blocks, not taps).
    qwen3_5::PreparedPromptData ledger_prompt(const qwen3_5::PreparedPromptData& prompt,
                                              const ResumeStateImpl& r) const;
    // The same, built once per pause and kept with it (ResumeStateImpl::ledger).
    const qwen3_5::PreparedPromptData& ledger_of(const qwen3_5::PreparedPromptData& prompt, ResumeStateImpl& r) const;

    // Binds a request paused after its first token: the deepest cached state of its ledger up to
    // the paused frontier (the pause's own capture when it is still cached), then a replay of the
    // ledger to that frontier, without sampling. The pages cover the replay and one round.
    BindingReservation bind_replay(const BasePlanImpl& b, std::uint32_t index, ResumeStateImpl& r) {
        Lane& lane = lanes_[index];
        kv_busy();
        refit_chunk_for_binding(0U);
        const auto& prompt = keyed_prompt(b, &r); // a cut request's keys are the cut's
        const qwen3_5::PreparedPromptData& ledger = ledger_of(prompt, r);
        const std::uint32_t pages = binding_pages(b, r.target + 1U);
        std::optional<PrefixSelection> selection;
        BindingStage stage = BindingStage::Taking;
        const BindingFailureGuard guard(*this, index, selection, stage);
        if (prefix_) {
            // The pause's capture lands first, so the selection can see it: that copy alone (and what the transfer
            // stream queued before it). Draining both streams here also waited for every other lane's write-through
            // and the queue head's prefetch, on each attempt, with the residents' rounds held meanwhile.
            (void)prefix_->await_capture(r.capture);
            selection = b.reuse ? prefix_select(ledger, b, index, &r) : prefix_root(ledger, b);
            if (!selection) {
                BindingReservation out;
                out.shortage.main_kv_pages = pages > pool_->available_pages() ? pages - pool_->available_pages() : 1U;
                return out;
            }
            // A state cached at the paused frontier itself leaves nothing to replay.
            selection->plan = selection->frontier < r.target
                                  ? prefix::plan_calls(selection->frontier, r.target, static_cast<std::uint32_t>(chunk_), {},
                                                       call_cost())
                                  : prefix::CallPlan{};
            prefix_pin(*selection);
            stage = BindingStage::Pinned;
        }
        lane.history       = r.history;
        lane.prompt_tokens = r.prompt_tokens;
        lane.rope.prompt_tokens = r.prompt_tokens;
        lane.rope.delta         = prompt.rope_delta;
        if (prompt.has_media()) {
            lane.rope.prompt.assign(prompt.positions.begin(), prompt.positions.end());
        } else {
            lane.rope.prompt.clear();
        }
        lane.state_tokens   = 0;
        lane.vision_seconds = 0;
        lane.vision_timer.reset();
        lane.speculative    = {};
        lane.mtp_cells      = 0;
        lane.mtp_live       = mtp_;
        lane.dflash_frontier = 0;
        lane.row            = tables_->acquire(static_cast<std::int32_t>(index));
        // The items past the resume frontier are encoded again.
        std::shared_ptr<const VisionAdmission> vision;
        if (b.vision) { vision = plan_vision(ledger, selection ? selection->frontier : 0U); }
        vision_make_room(vision.get());
        if (selection) {
            lane.prefix.reuse          = b.reuse;
            lane.prefix.hashes         = ledger.block_hashes;
            lane.prefix.extras         = prompt.block_extras;
            lane.prefix.trailing_extra = ablation_trailing_extra(prompt, r.ablation.cut());
            lane.prefix.hints.clear();
            lane.prefix.exclusions = prefix_exclusions(prompt);
            const bool room_possible = binding_room_possible(index, selection->need);
            if (room_possible) {
                pc_make_room(selection->need);
                if (pool_->available_pages() < selection->need) { (void)grow_kv(selection->need); }
            }
            auto reservation = room_possible ? pool_->reserve(selection->need) : std::nullopt;
            if (!reservation) {
                BindingReservation out;
                out.shortage.main_kv_pages = selection->need - std::min(selection->need, pool_->available_pages());
                out.reclaim_cache          = room_possible;
                prefix_unpin(*selection);
                lane.row = KVExecutionRowLease{};
                return out;
            }
            if (vision) {
                vision_reserve(lane, vision, ledger);
                if (auto refused = vision_lend(lane, index)) {
                    lane.vision.reset(); // nothing was lent
                    prefix_unpin(*selection);
                    lane.row = KVExecutionRowLease{};
                    return std::move(*refused);
                }
            }
            const std::uint64_t restored = prefix_->counters().host_restore_bytes;
            stage = BindingStage::Activating;
            prefix_activate(lane, index, *selection, *reservation, pages, true);
            stage = BindingStage::Activated;
            lane.prefix.cached_tokens  = selection->cached_tokens;
            lane.prefix.restored_bytes = prefix_->counters().host_restore_bytes - restored;
            lane.prefix.taps.clear();
            lane.prefix.retried_tap = false;
            lane.reservation   = std::move(*reservation);
            lane.prefix.reused = selection->frontier;
            lane.calls         = selection->plan.ends;
        } else {
            if (pool_->available_pages() < pages) { (void)grow_kv(pages); }
            auto reservation = pool_->reserve(pages);
            if (!reservation) {
                BindingReservation out;
                out.shortage.main_kv_pages = pages - std::min(pages, pool_->available_pages());
                lane.row = KVExecutionRowLease{};
                return out;
            }
            if (vision) {
                vision_reserve(lane, vision, ledger);
                if (auto refused = vision_lend(lane, index)) {
                    lane.vision.reset(); // nothing was lent
                    lane.row = KVExecutionRowLease{};
                    return std::move(*refused);
                }
            }
            lane.pages.clear();
            lane.pages.reserve(pages);
            pool_->materialize(*reservation, pages, lane.pages);
            lane.reservation = std::move(*reservation);
            tables_->publish(lane.row.handle(), 0, std::span<const DeviceKVPageLease>(lane.pages), device_.stream);
            reset_slot(index);
            lane.calls = prefix::plan_calls(0, r.target, static_cast<std::uint32_t>(chunk_), {}, call_cost()).ends;
        }
        lane.next_call = 0;
        clear_prompt_uses(lane);
        // A lane that decodes at once needs its proposer now; a replay's is built at its last call (build_proposer).
        lane.proposer.reset();
        if (lane.state_tokens >= r.target) { build_proposer(lane); }
        lane.sampling = b.sampling;
        lane.sampling.token_counts =
            static_cast<std::int32_t*>(token_counts_.p) + static_cast<std::size_t>(index) * token_domain_;
        *nonfinite_flag(index)  = 0;
        *unpackable_flag(index) = 0;
        lane.sampling.nonfinite = nonfinite_flag(index);
        rebuild_token_counts(lane);
        lane.readout.clear(); // the prompt's readout was delivered before the pause
        lane.prompt     = b.prompt;
        lane.constraint = b.constraint;
        lane.constraint_round.clear();
        lane.epoch = ++next_epoch_;
        restore_request(lane, r);
        ablation_bind(lane, index, b, &r);
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(gate_stats_.p) + kGateStatsBytes * index, 0, kGateStatsBytes,
                                   device_.stream));
        lane.extent      = b.positions;
        lane.prefill_end = r.target;
        // The cached state may reach the paused frontier itself: then nothing replays.
        lane.replay = lane.state_tokens < r.target;
        lane.phase  = lane.replay ? Phase::Prefill : Phase::Decode;
        // A replay's first prefill call waits per layer for the restore (prefix_waits); a lane that decodes at once
        // has no such call, and its rounds (decode, verification, drafting) are graphs that wait for nothing: the
        // compute stream waits here for the whole restore, which the lane's first round reads.
        if (!lane.replay && lane.prefix.restore) { prefix_->order_after_restore(*lane.prefix.restore, device_.stream); }
        if (!lane.replay && lane.vision) { vision_release(lane); }
        transaction_lane_ = index;
        replaying_        = lane.replay;
        ++revision_;
        BindingReservation out;
        out.reserved = true;
        return out;
    }

    // The lane's n-gram copy proposer over its whole history: O(context) host work, so it runs once the prompt's (or
    // a replay's) last call is enqueued and the device is busy with it, not inside the binding before the first
    // call. Its first readers are the first decode round's proposal and the commits' appends (forced tokens append
    // only to a proposer that exists), all after that call; nothing before it reads the proposer.
    void build_proposer(Lane& lane) {
        if (max_width_ <= 1 || options_.ngram_draft_tokens == 0 || lane.proposer) { return; }
        lane.proposer = std::make_unique<qwen3_5::detail::NgramProposer>(proposer_tokens_, proposer_tokens_ / 2);
        for (const auto token : lane.history) { lane.proposer->append(token); }
    }

    // Penalty counts over the request's output so far (the sampler counts output tokens only),
    // counted on the host: a binding may overlap a round that still uses the workspace. upload_pinned copies the
    // table at the call (its staging ring), so the next lane's binding rewrites penalty_host_ without waiting for
    // the device: no stream synchronization holds the Engine thread behind the queued rounds.
    void rebuild_token_counts(const Lane& lane) {
        const cudaStream_t s = device_.stream;
        auto* counts         = lane.sampling.token_counts;
        if (lane.sampling.presence_penalty == 0.0F && lane.sampling.frequency_penalty == 0.0F) {
            CUDA_CHECK(cudaMemsetAsync(counts, 0, 4ULL * token_domain_, s));
            return;
        }
        // A pinned table read by the SMs (upload_pinned), so the upload never waits on the copy engine.
        const std::size_t bytes = 4ULL * static_cast<std::size_t>(token_domain_);
        if (penalty_host_.size() < bytes) { penalty_host_ = PinnedHostBuffer(bytes); }
        auto* host = static_cast<std::int32_t*>(penalty_host_.data());
        std::fill(host, host + token_domain_, 0);
        for (std::size_t i = lane.prompt_tokens; i < lane.history.size(); ++i) {
            const std::int32_t token = lane.history[i];
            if (token >= 0 && token < token_domain_) { ++host[static_cast<std::size_t>(token)]; }
        }
        upload_pinned(counts, host, bytes, s);
    }

    // Forced tokens are output tokens: the penalties count them (qwen3_5's append_forced_tokens), as the rebuild
    // above counts them for a resumed request, so a request's logits do not depend on whether it was paused.
    // Only a lane with penalties reads its counts (sampling_adjusts); the ids are the rebuild's (in the domain).
    void count_forced_tokens(const Lane& lane, std::span<const TokenId> forced) {
        if (lane.sampling.presence_penalty == 0.0F && lane.sampling.frequency_penalty == 0.0F) { return; }
        std::vector<std::int32_t> ids;
        ids.reserve(forced.size());
        for (const TokenId token : forced) {
            if (token >= 0 && token < token_domain_) { ids.push_back(static_cast<std::int32_t>(token)); }
        }
        if (ids.empty()) { return; }
        const cudaStream_t s = device_.stream;
        auto scope           = work_->scope();
        Tensor device_ids    = work_->alloc(DType::I32, {static_cast<std::int32_t>(ids.size())});
        upload_pinned(device_ids.data, ids.data(), 4ULL * ids.size(), s); // copied at the call (its staging ring)
        Tensor counts(lane.sampling.token_counts, DType::I32, {token_domain_});
        ops::increment_token_counts(device_ids, counts, s);
    }

    // Pauses a resident at its committed boundary (design §19.3.13): the prefix cache receives the
    // lane's blocks and its state at the frontier, exactly as a consistent abort leaves them, the
    // lane is released and a Pause transaction hands the Engine the ResumeState.
    bool start_pause(SequenceHandle sequence) {
        if (in_transaction() || pending_transaction_ != 0) {
            diagnostic(std::string("Qwen4: pause refused: ") +
                           (in_transaction() ? "a context transaction is open" : "a round awaits its commit"),
                       DiagnosticLevel::Warning);
            return false;
        }
        const std::uint32_t index = lane_of(sequence);
        Lane& lane                = lanes_[index];
        if (lane.phase != Phase::Prefill && lane.phase != Phase::Decode) {
            diagnostic("Qwen4: pause refused: lane " + std::to_string(index) + " is in phase " +
                           std::to_string(static_cast<int>(lane.phase)),
                       DiagnosticLevel::Warning);
            return false;
        }
        // Inside a layer walk's span the layers are at different positions: the pause publishes
        // nothing past the span's start (its taps did), and the walk is abandoned with the lane.
        const bool walking = walk_.active && walk_.lane == index;
        device_.synchronize();
        auto saved           = std::make_unique<ResumeStateImpl>();
        saved->generated     = lane.replay || lane.phase == Phase::Decode;
        saved->target        = lane.replay ? lane.prefill_end : lane.state_tokens;
        saved->history       = lane.history;
        saved->prompt_tokens = lane.prompt_tokens;
        saved->counted       = lane.counted_tokens;
        save_request(lane, *saved);
        // A replaying lane short of its frontier publishes what it has rebuilt so far.
        if (!walking) { prefix_finish(lane, index, true); }
        saved->capture = lane.prefix.capture;
        release(index);
        pause_.emplace(ResumeState(std::move(saved)));
        ++revision_;
        return true;
    }

    // The tokens a pause of `sequence` now would recompute on its resume (Program::pause_replay_tokens):
    // none where prefix_finish captures the lane's endpoint at its frontier, otherwise the frontier past
    // the lineage's deepest snapshot (inside a layer walk's span, without free cache resume, or while
    // the MTP blocks are unfinished).
    std::uint32_t pause_replay_tokens(SequenceHandle sequence) const noexcept {
        const auto slot = ContractAccess::lane(sequence);
        if (ContractAccess::owner(sequence) != this || slot >= options_.max_concurrency ||
            lanes_[slot].phase == Phase::Free || lanes_[slot].epoch != ContractAccess::epoch(sequence)) {
            return 0;
        }
        const Lane& lane           = lanes_[slot];
        const std::uint32_t target = lane.replay ? lane.prefill_end : lane.state_tokens;
        if (!prefix_ || !lane.prefix.reuse) { return target; }
        const std::uint32_t F  = lane.state_tokens;
        const bool walking     = walk_.active && walk_.lane == slot;
        // As the pause itself would leave the lane (prefix_finish): after its MTP flush and block publication. Read
        // before them, a frontier on a block boundary looked uncaptured (the last block unpublished, its last cell
        // pending) and the lane was priced as a full replay one position in 64.
        const bool captures = !walking && options_.free_cache_resume &&
                              prefix::pause_captures_frontier(
                                  {.frontier    = F,
                                   .deepest     = lane.prefix.deepest,
                                   .history     = static_cast<std::uint32_t>(lane.history.size()),
                                   .path_blocks = static_cast<std::uint32_t>(lane.prefix.path.size()),
                                   .mtp_live    = lane.mtp_live,
                                   .mtp_cells   = lane.mtp_cells});
        const std::uint32_t cached = captures ? F : std::min(lane.prefix.deepest, F);
        return target > cached ? target - cached : 0U;
    }

    // One prefill call of a resumed lane's ledger toward its paused frontier, without sampling.
    ReplayProgress advance_replay(SequenceHandle sequence) {
        const std::uint32_t index = lane_of(sequence);
        if (!lanes_[index].replay || lanes_[index].phase != Phase::Prefill) {
            throw std::logic_error("Qwen4: replay on a lane that is not replaying");
        }
        const PrefillProgress progress = advance_prefill(sequence, nullptr); // replay samples nothing
        ReplayProgress out;
        out.processed_tokens = progress.processed_prompt_tokens;
        out.complete         = progress.complete;
        out.timing           = progress.timing;
        return out;
    }

    // Grows each unit's lane to its next round (design §19.3.13): a decode or control unit needs the
    // positions it writes, a verification's columns and the drafter's cells, within the request's
    // extent. A shortage cached blocks and the elastic pool cannot cover is reported, and the Engine
    // reclaims or pauses a resident (Scheduler::preemption_victim).
    runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units) {
        runtime::ResourceReservation out;
        for (const ExecutionUnit& unit : units) {
            const std::uint32_t index = lane_of(unit.sequence);
            Lane& lane                = lanes_[index];
            std::uint32_t end         = lane.state_tokens + round_positions();
            if (unit.kind == ExecutionUnitKind::Control) { end += unit.tokens; }
            if (unit.kind == ExecutionUnitKind::Prefill || unit.kind == ExecutionUnitKind::Replay) {
                end = lane.prefill_end + round_positions();
            }
            const std::uint32_t needed = (std::min(end, lane.extent) + kPagedKVPageSize - 1) / kPagedKVPageSize;
            const std::uint32_t have   = lane.prefix.page_base + static_cast<std::uint32_t>(lane.pages.size());
            if (needed <= have) { continue; }
            const std::uint32_t missing = needed - have;
            settle_round(); // growing the KV pool may take expert frames: a deferred cache update lands first
            kv_busy();
            if (prefix_) { pc_make_room(missing); }
            if (pool_->available_pages() < missing) { (void)grow_kv(missing); }
            // Blocks pinned only by their in-flight Host writes (a lane just paused or finished) become evictable once
            // those land: wait for them one at a time, oldest first, until the pages are there, before reporting a
            // shortage (never for every transfer at once: another lane's restore is not waited for).
            while (pool_->available_pages() < missing && prefix_ && prefix_->settle_oldest_transfer()) {
                pc_make_room(missing);
            }
            auto reservation = pool_->reserve(missing);
            if (!reservation) {
                out.shortage.main_kv_pages += std::max(1U, missing - std::min(missing, pool_->available_pages()));
                return out;
            }
            std::vector<DeviceKVPageLease> grown;
            grown.reserve(missing);
            pool_->materialize(*reservation, missing, grown);
            tables_->publish(lane.row.handle(), static_cast<std::int32_t>(have), std::span<const DeviceKVPageLease>(grown),
                             device_.stream);
            for (DeviceKVPageLease& page : grown) { lane.pages.push_back(std::move(page)); }
            ++revision_;
        }
        out.reserved = true;
        return out;
    }

    // Advances the binding: a media prompt's encode window one step per call (design §19.3.2; other
    // lanes run between steps), then the lane is published.
    ContextProgress poll_context(runtime::CancellationFlagView cancellation) {
        if (pause_) {
            ContextProgress out{.kind = ContextOperationKind::Pause};
            out.advanced  = true;
            out.complete  = true;
            out.published = true;
            out.paused.emplace(std::move(*pause_));
            pause_.reset();
            return out;
        }
        if (!transaction_lane_) { throw std::logic_error("Qwen4: there is no context operation"); }
        ContextProgress out{.kind = ContextOperationKind::Bind};
        Lane& admitted = lanes_[*transaction_lane_];
        if (cancellation.requested()) {
            release(*transaction_lane_);
            transaction_lane_.reset();
            out.complete = true;
            return out;
        }
        if (admitted.vision && !vision_encoded(admitted)) {
            try {
                vision_step(admitted);
            } catch (...) {
                release(*transaction_lane_);
                transaction_lane_.reset();
                throw;
            }
            out.advanced = true;
            if (!vision_encoded(admitted)) { return out; }
        }
        if (testing::binding_held()) { // a test's longer binding (testing::set_binding_hold)
            out.advanced = true;
            return out;
        }
        out.advanced  = true;
        out.complete  = true;
        out.published = true;
        out.replaying = replaying_;
        out.sequence  = handle(*transaction_lane_);
        transaction_lane_.reset();
        return out;
    }

    [[nodiscard]] bool in_transaction() const noexcept { return transaction_lane_.has_value() || pause_.has_value(); }

    // Whether the open binding holds `sequence` back (its lane is still being published).
    // A lane's context is blocked while it is being bound, and a prefilling lane while another
    // lane's layer walk holds the expert stream and the lent workspace (the walk's layers are at
    // different positions until its span ends, so no other prefill call may run in between).
    [[nodiscard]] bool context_blocks(SequenceHandle sequence) const noexcept {
        const std::uint32_t index = ContractAccess::lane(sequence);
        if (transaction_lane_ && *transaction_lane_ == index) { return true; }
        return walk_.active && walk_.lane != index && index < lanes_.size() && lanes_[index].phase == Phase::Prefill;
    }

    // The Engine's reclaim for a binding shortage: evict cached Device blocks until it is covered,
    // then grow the elastic pool, taking back a prefill's loans first if only they block growth.
    bool hybrid_reclaim(runtime::ContextResourceUsage shortage) {
        if (shortage.main_kv_pages == 0) { return false; }
        const std::uint32_t before = pool_->available_pages();
        const std::uint32_t target = before + shortage.main_kv_pages;
        if (prefix_) {
            pc_make_room(target);
            // Blocks pinned only by in-flight Host writes become evictable once those land: the oldest first, one at a
            // time, until the target is met.
            while (pool_->available_pages() < target && prefix_->settle_oldest_transfer()) { pc_make_room(target); }
        }
        // A long prompt's stream ring and wide arena stay lent until its last call, and growth is
        // refused while frames are lent, so a request queued behind it waited out its prefill (issue
        // #24). Between calls they can go back: the prompt's next streamed call lends again from
        // the smaller cache, or stages its experts (the same bytes either way, design §19.3.8 F3).
        // Only when the pool's capacity leaves room for the growth: a return that cannot grow the pool
        // only makes the prompt's next walk span lend again (a full --max-context returned 4,221
        // frames for nothing, 2026-10-16).
        const bool room = pool_->capacity_pages() - pool_->backed_pages() >=
                          target - std::min(target, pool_->available_pages());
        if (pool_->available_pages() < target && room && leases_returnable()) {
            return_stream_lease();
            return_wide_work();
            (void)grow_kv(target);
        }
        return pool_->available_pages() > before;
    }

    // Whether every lent frame is held by a lease a round boundary can return (the prefill stream
    // ring and the wide arena; not a layer walk's area or a vision window), so growth needs only
    // their return (hybrid_reclaim).
    [[nodiscard]] bool leases_returnable() const noexcept {
        if (!kv_vmm_ || !residency_ || walk_.active || wide_active_) { return false; }
        const std::uint64_t lent = residency_->stats().lent_frames;
        return lent != 0 && lent == returnable_frames();
    }
    // The frames return_stream_lease and return_wide_work give back: the stream's ring, wide arena and walk
    // area, and the wide workspace. (Counting the ring alone, after the arena and the walk area became leases
    // of their own, kept every streamed prompt's loans from going back, so a request short of KV waited out
    // the whole prompt: 16 s behind a cold 182K one, 2026-11-16.)
    [[nodiscard]] std::uint64_t returnable_frames() const noexcept {
        const auto count = [](const ExpertResidency::FrameLease& lease) -> std::uint64_t {
            return lease.valid() ? lease.count : 0U;
        };
        return count(stream_lease_) + count(stream_wide_lease_) + count(stream_walk_lease_) + count(work_lease_);
    }

    // ---------------------------------------------------------------- execution
    PrefillProgress advance_prefill(SequenceHandle sequence, runtime::TokenMaskProvider* masks) {
        const GrammarScope grammar(*this, masks);
        const auto start  = Clock::now();
        const auto index  = lane_of(sequence);
        Lane& lane        = lanes_[index];
        if (lane.phase != Phase::Prefill) { throw std::logic_error("Qwen4: prefill on a lane that is not prefilling"); }
        if (walk_.active) {
            if (walk_.lane != index) { throw std::logic_error("Qwen4: another lane's prefill holds the layer walk"); }
            return walk_step(lane, index, start);
        }
        const std::int32_t begin = static_cast<std::int32_t>(lane.state_tokens);
        if (lane.next_call >= lane.calls.size() || lane.calls[lane.next_call] <= lane.state_tokens) {
            throw std::logic_error(
                "Qwen4: the lane's prefill plan does not continue its state (lane " + std::to_string(index) +
                ", call " + std::to_string(lane.next_call) + " of " + std::to_string(lane.calls.size()) +
                (lane.next_call < lane.calls.size() ? ", ending at " + std::to_string(lane.calls[lane.next_call]) : "") +
                ", state " + std::to_string(lane.state_tokens) + ", prompt end " + std::to_string(lane.prefill_end) + ")");
        }
        fit_calls_to_cache();
        ablation_fit_call(lane);
        if (const std::size_t end = walk_span_end(lane, index); end > lane.next_call) {
            walk_begin(lane, index, end);
            return walk_step(lane, index, start);
        }
        if (pair_ready(lane)) { return pair_step(lane, index, start); }
        const std::int32_t width = static_cast<std::int32_t>(lane.calls[lane.next_call++] - lane.state_tokens);
        const bool last          = begin + width == static_cast<std::int32_t>(lane.prefill_end);
        // The lossless route's call reads only its own keys and starts from zero state: it is the whole
        // window (TextConfig::lossless).
        if (c_.lossless && options_.causal_scoring && (begin != 0 || !last)) {
            throw std::logic_error("Qwen4: the lossless route scores a window in one call from its first token");
        }
        // A call the CPU serves (an opener tail, a tiny suffix) promotes at the decode rate (design
        // §19.3.1). Wider prefill calls promote nothing: the answer's staged misses land in free
        // frames and pick its experts, while the prompt's would displace them (16 per layer per
        // call measured slower than none in every regime: serve C = 4 fill -4.3 %, warm -5.6 %;
        // design §19.3.17). Their routes still count toward the cache's scores.
        const std::size_t promotions =
            width <= kServedCallColumns ? decode_budget(static_cast<std::uint32_t>(width)) : 0;
        // Host phases of a chunk for nsys attribution (the GPU side is in the CUDA trace).
        const nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                            static_cast<std::uint64_t>(width));
        // A call wide enough to stream reads its n-gram rows behind the gate once it is enqueued (run_rows_behind);
        // the others, and a call the stream turns down, read them first.
        // FP4-Local from a volume (2026-10-30, three interleaved runs): pp16413 6,829 -> 6,999 tok/s, pp4096
        // 2,727 -> 2,802 (every pair ahead).
        // Without the expert stream, a call enqueued while no prompt call runs (a prompt's first) reads its rows behind
        // the gate into gate_rows_host_, so the GPU embeds and runs the layers before ple.layer meanwhile: it otherwise
        // waited for the whole read (Qwen4-35B-A3B, 4,096-token calls from an n-gram volume: 2.7-6.8 ms before the
        // first kernel, nsys 2026-12-06). A later call's rows are read while the call before it runs.
        const bool rows_gated = !expert_stream_ && io_prefix(width) > io_layout_.ngram &&
                                gate_rows_host_.size() >= io_prefix(width) - io_layout_.ngram &&
                                width >= kStreamMinColumns && !walk_.active && prompt_call_done_.ready() &&
                                gate_rows_done_.ready();
        const bool rows_behind = (expert_stream_ && width >= stream_min_columns() && !walk_.active) || rows_gated;
        // Before the host reads the call's n-gram rows, so the gather has that time beside the running call too.
        const bool gathered = !rows_behind && gather_beside(lane.history, begin, width);
        {
            const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                               static_cast<std::uint64_t>(rows_behind ? 0 : width));
            stage_sequence(index, begin, width, lane.history, !rows_behind);
        }
        const auto chunk = stage_mtp_chunk(lane, index, begin, width);
        // --dynamic-ablation: the call reads the gate at the user messages' ends it holds (ablation_arm).
        const bool probing = ablation_probe(lane, begin, width) != 0;
        // A resumed lane's first call waits per layer for its restore; any call waits per layer for
        // a copy-out of this lane's state still in flight (design §19.3.1).
        next_waits_ = prefix_waits(lane);
        const bool streamed = !walk_.active && stream_chunk(width);
        score_column_       = begin;
        const execution::VisionInput* vision = stage_vision(lane, static_cast<std::uint32_t>(begin), width);
        if (rows_gated) {
            run_rows_behind(lane, begin, width, chunk ? &*chunk : nullptr, vision, false,
                            static_cast<std::byte*>(gate_rows_host_.data()), &gate_rows_done_);
        } else if (rows_behind && streamed) {
            run_rows_behind(lane, begin, width, chunk ? &*chunk : nullptr, vision, true, host_io() + io_layout_.ngram);
        } else {
            if (rows_behind) {
                const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                                   static_cast<std::uint64_t>(width));
                stage_ngram(lane, lane.history, begin, width, 0);
            }
            embed_gathered_ = gathered; // forward_call takes the rows (and clears it)
            try {
                run(1, width, 1, chunk ? &*chunk : nullptr, vision, streamed);
            } catch (...) {
                embed_gathered_ = false;
                throw;
            }
            embed_gathered_ = false;
        }
        if (last && !prefilling_besides(index)) {
            return_stream_lease();
            return_wide_work();
        }
        lane.state_tokens += static_cast<std::uint32_t>(width);
        if (dflash2_) { lane.dflash_frontier = lane.state_tokens; }
        prefix_after_prefill_call(lane, index, last);
        // The probe decides before anything is sampled: a cut request prefills its prompt again with the cut.
        if (probing && ablation_decide(lane, index)) {
            // The stock call's routes reach the residency as any prompt call's (the stream is synchronized).
            trace_round(RouteTraceKind::PrefillChunk, 1, width, static_cast<std::uint32_t>(width), promotions,
                        static_cast<std::uint32_t>(begin));
            apply_prompt_routes(lane, width, promotions);
            return ablation_restarted(lane, index, start);
        }
        // The handoff is read only by the prompt's calls: it returns once the last is enqueued.
        if (last && lane.vision) { vision_release(lane); }
        // A non-last call's routes reach the residency once the device has run it. Resident experts (Qwen4-35B-A3B in
        // VRAM) keep no route log, frames or VRAM control, so with no route trace and no busy KV shrink nothing here
        // reads the call's results: the host goes on to stage the next call (its n-gram rows; eager uploads copy
        // through the pinned staging ring, so the io image is free at once) while this one runs. The sync left the
        // GPU idle ~4 ms at every 4,096-token chunk boundary (nsys 2026-12-06: device wait, 2.2 ms of n-gram rows,
        // then the launches). The prompt's last call still synchronizes (sample) and checks the device. The host still
        // waits for the call before this one (prompt_call_done_), so at most two prompt calls are in flight: the device
        // never runs more than one call ahead of the host, as a decode round or another lane's call enqueued next waits
        // behind at most this call and the one before it.
        const bool overlap_next = residency_->resident() && !trace_ && !kv_shrink_busy_;
        if (!last && overlap_next) {
            const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
            prompt_call_done_.synchronize(); // the previous call (a no-op once it has run, or before any call)
            prompt_call_done_.record(device_.stream);
        }
        if (!last && !overlap_next) {
            {
                const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
                device_.synchronize();
            }
            check_device_error();
            const nvtx::ScopedRange residency_range(nvtx::Name::PrefillResidency, nvtx::Category::Moe,
                                                    static_cast<std::uint64_t>(width));
            trace_round(RouteTraceKind::PrefillChunk, 1, width, static_cast<std::uint32_t>(width), promotions,
                        static_cast<std::uint32_t>(begin));
            apply_prompt_routes(lane, width, promotions);
            apply_vram_target(false);
        } else if (!last) {
            apply_vram_target(false); // host-only for resident experts: no VRAM control, and no KV shrink while busy
        }

        return prefill_progress(lane, index, begin, width, static_cast<std::uint32_t>(width), last, promotions, start);
    }

    // A prefill call's routes into the residency: the lane's prompt uses (note_prompt_routes), then the
    // round's policies. TEMPORARY (INFERNIX_TMP_CONTINUING_PROMPT=<fraction>, candidates CF-01): a prompt
    // whose reused prefix covers at least that fraction of it is a continuing conversation turn. Its
    // calls count toward neither the cache's scores nor the prompt seed and start no promotions (every
    // column passes as not live), so the conversation's decode experts keep their ranks against the
    // turn's new tokens (a tool result, a pasted file).
    // A pair call passes its head: the residency runs the two calls' rounds (ExpertResidency::after_parts), each
    // with the promotions its own call starts.
    void apply_prompt_routes(Lane& lane, std::int32_t width, std::size_t promotions, PairHead head = {}) {
        const double continuing = temporary_switches::continuing_prompt();
        if (continuing > 0.0 && lane.prompt_tokens != 0 &&
            static_cast<double>(lane.prefix.reused) >= continuing * static_cast<double>(lane.prompt_tokens)) {
            prompt_silent_.assign(static_cast<std::size_t>(width), 0);
            residency_->after_round(device_.stream, width, 0, prompt_silent_, staged_lane());
            ++continuing_calls_;
            return;
        }
        note_prompt_routes(lane, width);
        if (head.columns > 0) {
            const ExpertResidency::RoundPart parts[] = {
                {.columns = head.columns, .budget = head.promotions, .lane = host_lanes_[0]},
                {.columns = width - head.columns, .budget = promotions, .lane = host_lanes_[0]}};
            residency_->after_parts(device_.stream, parts);
        } else {
            residency_->after_round(device_.stream, width, promotions, {}, staged_lane());
        }
    }

    // Prompt seeding (design §19.3.27): a prefill call's per-token routes, read from the route log
    // its after_round is about to apply, add to the lane's prompt uses. A layer walk's span counts
    // its last chunk, the one its route log holds; a prefill group's lane its columns from `first_column`.
    void note_prompt_routes(Lane& lane, std::int32_t width, std::int32_t first_column = 0) {
        if (width <= 0 || residency_->route_host() == nullptr) { return; } // resident experts keep no route log
        const std::uint32_t L = c_.stored_layers(), E = c_.moe.experts, K = c_.moe.top_k;
        if (lane.prompt_uses.size() != static_cast<std::size_t>(L) * E) {
            lane.prompt_uses.assign(static_cast<std::size_t>(L) * E, 0);
            lane.prompt_counted = 0;
        }
        const std::int32_t* routes = residency_->route_host() + static_cast<std::size_t>(K) * static_cast<std::size_t>(first_column);
        const std::size_t stride   = residency_->route_stride();
        for (std::uint32_t l = 0; l < L; ++l) {
            const std::int32_t* ids = routes + static_cast<std::size_t>(l) * stride;
            std::uint32_t* uses     = lane.prompt_uses.data() + static_cast<std::size_t>(l) * E;
            for (std::size_t i = 0; i < static_cast<std::size_t>(width) * K; ++i) {
                const std::int32_t expert = ids[i];
                if (expert >= 0 && static_cast<std::uint32_t>(expert) < E) { ++uses[expert]; }
            }
        }
        lane.prompt_counted += static_cast<std::uint32_t>(width);
    }

    // At the prompt's end, after its last after_round: an expert that every counted token routed to
    // gains kPromptSeedCredit of LFRU count, the others in proportion.
    void seed_prompt_experts(Lane& lane) {
        if (lane.prompt_counted == 0) { return; }
        residency_->seed_prompt(lane.prompt_uses, kPromptSeedCredit / lane.prompt_counted);
        clear_prompt_uses(lane);
    }
    static void clear_prompt_uses(Lane& lane) {
        std::fill(lane.prompt_uses.begin(), lane.prompt_uses.end(), 0U);
        lane.prompt_counted = 0;
    }

    // The progress of a prefill unit whose calls were enqueued (the last ends at `begin + width`,
    // `tokens` prompt tokens in all): for the prompt's last call the first token is sampled and the
    // pending batch returned. Non-last units have already synchronized and applied their routes (resident experts:
    // nothing to apply, and the device runs on while the next unit is staged).
    // `head`: a pair call's head (apply_prompt_routes).
    PrefillProgress prefill_progress(Lane& lane, std::uint32_t index, std::int32_t begin, std::int32_t width,
                                     std::uint32_t tokens, bool last, std::size_t promotions,
                                     Clock::time_point start, PairHead head = {}) {
        PrefillProgress out;
        out.summary                 = prefill_summary(lane);
        out.processed_prompt_tokens = tokens;
        out.recut_prompt_tokens     = ablation_recut(lane, begin, width);
        out.complete                = last;
        out.capacity_released       = !last && leases_returnable();
        // A tap lands a copy time after the unit that took it: the unit that sees it published says so, the
        // prompt's last unit included, so a request coalesced onto it is quoted again without waiting for more.
        out.snapshot_published      = prefix_publications_observed();
        if (last && lane.replay) {
            // A replay ends at its paused frontier, whose next input the ledger already holds: the
            // lane decodes from there (design §19.3.13).
            build_proposer(lane); // while the device runs the replay's last call
            {
                const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
                device_.synchronize();
            }
            trace_round(RouteTraceKind::PrefillChunk, 1, width, static_cast<std::uint32_t>(width), promotions,
                        static_cast<std::uint32_t>(begin));
            apply_prompt_routes(lane, width, promotions);
            seed_prompt_experts(lane);
            apply_vram_target(false);
            lane.replay = false;
            lane.phase  = Phase::Decode;
            out.timing.submit_host_ns = elapsed_ns(start);
            lane.prefill_ns += out.timing.submit_host_ns;
            return out;
        }
        // The Engine counts the prompt past the frontier it was told of: a lane resumed below it
        // reports nothing until its walk passes it again. A replay's calls are all recomputation, which
        // the Engine counts as replayed tokens, every call's (only its last call counted when they ran
        // chunk-major: 317 of 1,341 tokens, FP8 Flash-Next, 2026-11-18).
        if (!lane.replay) {
            out.processed_prompt_tokens = lane.state_tokens > lane.counted_tokens ? lane.state_tokens - lane.counted_tokens : 0U;
            lane.counted_tokens         = std::max(lane.counted_tokens, lane.state_tokens);
        }
        if (last) {
            const std::uint32_t lanes[] = {index};
            const std::int32_t positions[] = {begin + width - 1};
            // The readout reads the logits before the sampler's constraints mask them.
            if (!lane.readout.empty()) { out.readout = read_prompt_frontier(lane); }
            build_proposer(lane); // while the device runs the prompt's last call (sample waits for it)
            sample(lanes, positions);
            {
                const nvtx::ScopedRange residency_range(nvtx::Name::PrefillResidency, nvtx::Category::Moe,
                                                        static_cast<std::uint64_t>(width));
                if (head.columns > 0) { // the trace holds the two calls' rounds, as the residency runs them
                    trace_round(RouteTraceKind::PrefillChunk, 1, head.columns, static_cast<std::uint32_t>(head.columns),
                                head.promotions, static_cast<std::uint32_t>(begin));
                }
                const std::int32_t rest = width - head.columns;
                trace_round(RouteTraceKind::PrefillChunk, 1, rest, static_cast<std::uint32_t>(rest), promotions,
                            static_cast<std::uint32_t>(begin + head.columns), {}, {}, head.columns);
                apply_prompt_routes(lane, width, promotions, head);
                seed_prompt_experts(lane);
                apply_vram_target(false);
            }
            const SequenceHandle rows[] = {handle(index)};
            out.timing.submit_host_ns = elapsed_ns(start);
            lane.prefill_ns += out.timing.submit_host_ns;
            out.pending.emplace(ContractAccess::make_pending(this, ++next_transaction_, rows,
                                                             {pending_tokens_.data(), 1}, out.timing));
            mark_row_failures(*out.pending, {});
            plain_round_ = false;
            pending_transaction_ = next_transaction_;
        } else {
            out.timing.submit_host_ns = elapsed_ns(start);
            lane.prefill_ns += out.timing.submit_host_ns;
        }
        return out;
    }

    // The Begin the Engine admitted the request with, fixed at binding (a snapshot evicted since
    // must not change it).
    const runtime::BeginSummary& prefill_summary(const Lane& lane) const noexcept { return lane.begin; }

    PendingBatch decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                        runtime::TokenMaskProvider* masks) {
        const GrammarScope grammar(*this, masks);
        const auto start = Clock::now();
        const auto batch = static_cast<std::int32_t>(sequences.size());
        if (batch <= 0 || batch > static_cast<std::int32_t>(options_.max_concurrency)) {
            throw std::logic_error("Qwen4: decode batch is empty or too large");
        }
        if (replay_clock_) { replay_clock_->begin(device_.stream); } // ends after its commit (end_round_clock)
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<std::int32_t, kMaximumConcurrency> positions{};
        for (std::int32_t b = 0; b < batch; ++b) {
            lanes[b]   = lane_of(sequences[b]);
            Lane& lane = lanes_[lanes[b]];
            if (lane.phase != Phase::Decode || lane.history.size() != lane.state_tokens + 1ULL) {
                throw std::logic_error("Qwen4: decode row is not at a committed frontier");
            }
            positions[b] = static_cast<std::int32_t>(lane.state_tokens);
        }
        // Proposals: a round verifies 1 + the longest row's drafts; a row may draft at most one token
        // fewer than it may still emit, so every verified position lies in its reservation. A longer
        // n-gram copy proposal replaces a row's MTP drafts. By round size (design 11.3, 19.3.5):
        // - one row: its own draft length, maximizing its expected tokens per round time;
        // - two rows, with the adaptive-speculation fast path: one draft length for both
        //   (choose_pair_draft_length), so no row is padded to the other's; its at most 2 x 3 = 6
        //   columns stay on the column-invariant dense routes, so greedy output equals C = 1, and
        //   below the 7-column fork and CPU-job limits; the shared length couples the rows, and a
        //   pair round's output differed from the rows alone in 1-4 of 96 segments (2026-10-14);
        //   with DFlash2 (dflash2-pairs) both rows take the proposal's first drafts and, with
        //   --draft-tokens auto, the round's one width is chosen after it (dflash2_pair_width);
        // - otherwise two or more rows decode plain (one MTP draft each measured slower at four rows on
        //   Qwen3.8-Flash-Next, 197 against 155 tok/s, 2026-10; design 19.3.5), but with dflash2-rows or mtp-rows.
        // A plain round's W = 1 catch-up keeps each drafter current.
        // DFlash2 rounds of three or four rows at one shared length lost on offloaded experts (4 rows 0.78x, removed
        // 2026-10-28). dflash2-rows takes rounds of two to rows_max_rows() rows (rows_ceiling, rows_width): a round of
        // at most rows_columns() columns, its drafts per row chosen after the proposal, and a plain round without a
        // proposal where the rows' recent rounds expect drafting not to pay (rows_propose). mtp-rows takes the same
        // rounds with MTP, whose draft steps cost by their count: one chain length for every row, chosen before
        // drafting (mtp_rows_length), 0 a plain round.
        const bool rows_round = row_speculation_ && batch >= 2 && batch <= plan_.verify_rows;
        const bool pair_round = !rows_round && options_.pair_speculation && batch == 2 && (mtp_ || dflash2_);
        const std::span<const std::uint32_t> round_rows(lanes.data(), static_cast<std::size_t>(batch));
        const std::int32_t pair_k = rows_round   ? (mtp_ ? mtp_rows_length(round_rows)
                                                         : (rows_propose(batch) ? rows_ceiling(batch) : 0))
                                    : pair_round ? choose_pair_draft_length(lanes_[lanes[0]], lanes_[lanes[1]])
                                                 : 0;
        const bool speculate = batch == 1 || pair_k > 0;
        std::array<std::int32_t, kMaximumConcurrency> wanted{};
        std::int32_t steps = 0;
        if (mtp_ || dflash2_) {
            for (std::int32_t b = 0; b < batch; ++b) {
                Lane& lane = lanes_[lanes[b]];
                wanted[b]  = speculate && drafter_live(lane) ? (batch == 1 ? choose_draft_length(lane) : pair_k) : 0;
                steps      = std::max(steps, wanted[b]);
            }
        }
        observe_round(start, batch);
        // Each row's draft count and source are fixed before the drafter runs (an MTP row's count
        // is its draft length; a longer n-gram copy proposal replaces its drafts), so the round's
        // width, and with it every row's n-gram landing columns, is known while it drafts.
        std::array<std::int32_t, kMaximumConcurrency> extents{};
        std::int32_t width = 1;
        for (std::int32_t b = 0; b < batch && max_width_ > 1; ++b) {
            Lane& lane = lanes_[lanes[b]];
            drafts_[b].clear();
            from_ngram_[b]     = false;
            copy_available_[b] = false;
            const std::uint32_t remaining =
                static_cast<std::size_t>(b) < budgets.size() ? budgets[b].generated_tokens_remaining : 0U;
            if (remaining < 2) { continue; }
            auto limit = std::min<std::uint32_t>(static_cast<std::uint32_t>(chain_width_ - 1), remaining - 1U);
            if (batch > 1) { limit = std::min<std::uint32_t>(limit, static_cast<std::uint32_t>(pair_k)); }
            if (drafter_live(lane) && wanted[b] > 0) {
                extents[b] = static_cast<std::int32_t>(std::min<std::uint32_t>(limit, static_cast<std::uint32_t>(wanted[b])));
            }
            ngram_bucket_[b] = -1;
            if (speculate && lane.proposer) {
                auto match = lane.proposer->propose(lane.history, limit, options_.ngram_min_match);
                const int bucket   = ngram_bucket(match.matched);
                copy_available_[b] = !match.tokens.empty();
                // A longer copy proposal replaces a pair round's drafts. A one-row round takes the copy's first
                // drafts that maximize its expected tokens per measured round time (its bucket's learned
                // acceptance per position), when they beat the drafter's round (copy_choice).
                bool take = match.tokens.size() > static_cast<std::size_t>(extents[b]);
                if (batch == 1) {
                    const std::int32_t copy = copy_choice(lane, bucket, match.tokens.size(), extents[b]);
                    take = copy > 0;
                    if (take) { match.tokens.resize(static_cast<std::size_t>(copy)); }
                }
                if (take) {
                    drafts_[b]       = std::move(match.tokens);
                    from_ngram_[b]   = true;
                    ngram_bucket_[b] = bucket;
                    extents[b]       = static_cast<std::int32_t>(drafts_[b].size());
                }
            }
            width = std::max(width, 1 + extents[b]);
        }
        if (batch == 1 && mtp_ && !from_ngram_[0]) { last_round_steps_ = steps; }
        // Columns of each verification row whose n-gram rows are already staged: the drafter's
        // wait reads every committed-token column (the anchor's) and all of a copy row's.
        std::array<std::int32_t, kMaximumConcurrency> staged{};
        if (mtp_) {
            mtp_draft(std::span<const std::uint32_t>(lanes.data(), batch), steps, [&] {
                if (width == 1) { return; }
                for (std::int32_t b = 0; b < batch; ++b) {
                    staged[b] = from_ngram_[b] ? width : 1;
                    stage_verify_ngram(lanes_[lanes[b]], static_cast<std::size_t>(b), positions[b], width, 0, staged[b]);
                }
            });
            for (std::int32_t b = 0; b < batch && max_width_ > 1; ++b) {
                if (!from_ngram_[b] && extents[b] > 0) {
                    drafts_[b].assign(mtp_drafts_[b].begin(), mtp_drafts_[b].begin() + extents[b]);
                }
            }
            // A one-row round verifies only its confident drafts: those its cumulative cut keeps
            // (read_mtp_drafts; every draft of a sampled row with sampled-mtp-drafts). Its width may
            // still shrink, as the drafter staged only column 0's n-gram rows; a pair or mtp-rows round's
            // columns are staged at their offsets, so it keeps its length (and its measured cycle its width's).
            if (batch == 1 && !from_ngram_[0] && extents[0] > 0) {
                extents[0] = std::min(extents[0], mtp_confident_[0]);
                drafts_[0].resize(static_cast<std::size_t>(extents[0]));
                width = 1 + extents[0];
            }
        } else if (dflash2_ && width > 1) {
            // One proposal for every row that takes the drafter's tokens (none when every speculating
            // row copies an n-gram), while the host stages the verification's n-gram rows.
            bool neural = false;
            for (std::int32_t b = 0; b < batch; ++b) { neural = neural || (!from_ngram_[b] && extents[b] > 0); }
            // While the proposal drafts, the host settles the previous round's cache update (DeferredRound), then stages
            // the verification's n-gram rows.
            const auto stage_rows = [&] {
                settle_round();
                for (std::int32_t b = 0; b < batch; ++b) {
                    staged[b] = from_ngram_[b] ? width : 1;
                    stage_verify_ngram(lanes_[lanes[b]], static_cast<std::size_t>(b), positions[b], width, 0, staged[b]);
                }
            };
            if (!neural) { settle_round(); }
            if (neural) {
                dflash2_propose(std::span<const std::uint32_t>(lanes.data(), batch), stage_rows);
                for (std::int32_t b = 0; b < batch; ++b) {
                    if (!from_ngram_[b] && extents[b] > 0) {
                        drafts_[b].assign(dflash_drafts_[b].begin(), dflash_drafts_[b].begin() + extents[b]);
                    }
                }
                // A one-row round verifies its drafts up to the first whose selector probability is
                // below --spec-min-p, and with --draft-tokens auto only the calibrated length of them
                // (draft_length.h). The proposal staged only column 0's n-gram rows.
                if (batch == 1 && !from_ngram_[0] && extents[0] > 0) {
                    extents[0] = std::min(extents[0], dflash_confident_[0]);
                    if (options_.auto_draft_length) { extents[0] = dflash2_auto_length(lanes_[lanes[0]], extents[0]); }
                    drafts_[0].resize(static_cast<std::size_t>(extents[0]));
                    width = 1 + extents[0];
                } else if (batch >= 2 && options_.auto_draft_length) {
                    // A pair round (dflash2-pairs) or a rows round (dflash2-rows) verifies one width for every
                    // row, chosen from all rows' drafts (dflash2_pair_width, rows_width); its drafter rows keep
                    // that many.
                    const auto rows = static_cast<std::size_t>(batch);
                    const std::span<const std::uint32_t> round_lanes(lanes.data(), rows);
                    const std::span<const std::int32_t> round_extents(extents.data(), rows);
                    const std::int32_t k = rows_round ? rows_width(round_lanes, round_extents)
                                                      : dflash2_pair_width(round_lanes, round_extents);
                    std::int32_t pair_width = 1;
                    for (std::int32_t b = 0; b < batch; ++b) {
                        if (!from_ngram_[b] && extents[b] > k) {
                            extents[b] = k;
                            drafts_[b].resize(static_cast<std::size_t>(k));
                        }
                        pair_width = std::max(pair_width, 1 + extents[b]);
                    }
                    // The proposal staged row b's columns at b x the earlier width: row 0's stay in
                    // place, row 1's are read again at the round's width.
                    if (pair_width != width) {
                        for (std::int32_t b = 1; b < batch; ++b) { staged[b] = 0; }
                        width = pair_width;
                    }
                }
                neural = false;
                for (std::int32_t b = 0; b < batch; ++b) { neural = neural || (!from_ngram_[b] && extents[b] > 0); }
            }
            dflash_round_ = neural && width > 1;
        }
        // N-gram trees: a one-row copy round whose sources continue differently verifies their tree when it beats
        // the copy by expected tokens per measured round time (never a grammar's or a constraint's row: their
        // masks follow one chain).
        if (width > 1 && batch == 1 && from_ngram_[0] && plan_.ngram_tree_paths > 1 &&
            (grammar_ == nullptr || !grammar_->constrained(0)) && lanes_[lanes[0]].constraint == nullptr) {
            const qwen3_5::detail::NgramTree tree = ngram_tree_for(lanes[0], budgets[0]);
            if (tree.tree()) { return verify_paths(sequences, lanes[0], positions[0], tree, start, false); }
        }
        // DFlash2 trees: a one-row DFlash2 round verifies its drafter's tree over the chain it would verify (its
        // drafts after the cut, so the budget's and the calibrated length's bounds hold) when the tree beats the
        // chain by expected tokens per measured round time (never a grammar's or a constraint's row).
        if (width > 1 && batch == 1 && dflash_round_ && !from_ngram_[0] && plan_.neural_tree_paths > 1 &&
            (grammar_ == nullptr || !grammar_->constrained(0)) && lanes_[lanes[0]].constraint == nullptr) {
            const NeuralTreeShape shape = neural_tree_choice(lanes_[lanes[0]], extents[0]);
            if (shape.paths > 1) {
                const qwen3_5::detail::NgramTree tree = dflash2_tree(lanes[0], extents[0], shape);
                if (tree.tree()) { return verify_paths(sequences, lanes[0], positions[0], tree, start, true); }
            }
        }
        // The round's kind and columns, whose cycle the next one-row round measures (copy_choice).
        if (batch == 1) {
            last_kind_    = from_ngram_[0] ? CycleKind::Copy : width > 1 ? CycleKind::Drafter : CycleKind::Plain;
            last_columns_ = width;
        }
        // A rows round's width, whose cycle the next round of as many rows measures (rows_cost); a plain round counts
        // only when it proposed nothing.
        if (rows_round) {
            rows_last_         = batch;
            rows_last_width_   = width;
            rows_last_drafted_ = pair_k > 0;
        }
        if (width > 1) {
            return verify(sequences, std::span<const std::uint32_t>(lanes.data(), batch),
                          std::span<const std::int32_t>(positions.data(), batch), width,
                          std::span<const std::int32_t>(staged.data(), batch), start);
        }
        for (std::int32_t b = 0; b < batch; ++b) { ++lanes_[lanes[b]].speculative.fallback_steps; }
        round_width_ = 1;
        plain_round_ = true;
        const std::span<const std::uint32_t> round_lanes(lanes.data(), static_cast<std::size_t>(batch));
        const std::span<const std::int32_t> round_positions(positions.data(), static_cast<std::size_t>(batch));
        // A replayed round reads its rows after the launch, while the GPU embeds and runs layer 0,
        // and releases them to the gate before ple_embed (design §12.3, n-gram S4b); a round that
        // warms or captures its graph reads them first.
        // A round whose rows are all in the host cache reads nothing, so it stages them first.
        const bool screened = screened_round(round_lanes, batch);
        DecodeGraph& graph  = decode_graph(batch, screened);
        const bool gated    = graph.executable.ready() && !decode_rows_cached(round_lanes, round_positions);
        stage_decode(round_lanes, round_positions);
        const std::uint32_t word = next_gate_word();
        if (!gated) {
            stage_decode_rows(round_lanes, round_positions);
            publish_pinned_word(gate_ready(), word);
        }
        run_decode(batch, round_positions[0], graph, screened);
        if (gated) {
            read_behind_gate(lanes_[lanes[0]], word, io_prefix(batch) - io_layout_.ngram,
                             [&] { stage_decode_rows(round_lanes, round_positions); });
        }
        residency_->enqueue_route_download(device_.stream, batch);
        for (std::int32_t b = 0; b < batch; ++b) { ++lanes_[lanes[b]].state_tokens; }
        sample(round_lanes, round_positions);
        defer_round(batch, 1, false, 1, round_lanes);
        runtime::ExecutionTiming timing;
        timing.submit_host_ns = elapsed_ns(start);
        for (std::int32_t b = 0; b < batch; ++b) {
            lanes_[lanes[b]].decode_ns += timing.submit_host_ns;
            lanes_[lanes[b]].decode_share_ns += timing.submit_host_ns / static_cast<std::uint64_t>(batch);
        }
        pending_transaction_  = ++next_transaction_;
        auto pending = ContractAccess::make_pending(this, pending_transaction_, sequences,
                                                    {pending_tokens_.data(), static_cast<std::size_t>(batch)}, timing);
        mark_row_failures(pending, {});
        return pending;
    }

    runtime::ExecutionTiming append_forced(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens,
                                           std::uint32_t stride) {
        const auto start = Clock::now();
        if (stride == 0 || tokens.size() != static_cast<std::size_t>(stride) * sequences.size()) {
            throw std::invalid_argument("Qwen4: forced tokens do not match their rows");
        }
        for (std::size_t row = 0; row < sequences.size(); ++row) {
            const auto index = lane_of(sequences[row]);
            Lane& lane       = lanes_[index];
            if (lane.phase != Phase::Decode || lane.history.size() != lane.state_tokens + 1ULL) {
                throw std::logic_error("Qwen4: forced tokens on a lane that is not at a committed frontier");
            }
            const auto forced = tokens.subspan(row * stride, stride);
            // The model reads the pending input token and every forced token but the last, which
            // becomes the next decode input.
            lane.history.insert(lane.history.end(), forced.begin(), forced.end());
            if (lane.proposer) {
                for (const auto token : forced) { lane.proposer->append(token); }
            }
            count_forced_tokens(lane, forced);
            const auto begin = static_cast<std::int32_t>(lane.state_tokens);
            stage_sequence(index, begin, static_cast<std::int32_t>(stride), lane.history);
            const auto chunk = stage_mtp_chunk(lane, index, begin, static_cast<std::int32_t>(stride));
            run(1, static_cast<std::int32_t>(stride), 1, chunk ? &*chunk : nullptr);
            device_.synchronize();
            check_device_error();
            trace_round(RouteTraceKind::ForcedTokens, 1, static_cast<std::int32_t>(stride), stride,
                        kDecodePromotionsPerLayer, static_cast<std::uint32_t>(begin));
            residency_->after_round(device_.stream, static_cast<std::int32_t>(stride), kDecodePromotionsPerLayer, {},
                                    staged_lane());
            apply_vram_target(false);
            lane.state_tokens += stride;
            if (dflash2_) { lane.dflash_frontier = lane.state_tokens; }
        }
        runtime::ExecutionTiming timing;
        timing.submit_host_ns = elapsed_ns(start);
        return timing;
    }

    // The request's cumulative speculative work, which the Engine differences per commit into its
    // live counters. The round's drafts and acceptance were counted when it was submitted. Without
    // speculation (max_width_ == 1) every plain round still counts a fallback step in the request's
    // stats; that is no speculative work, so the live counters stay at zero.
    CommitRowResult::SpeculativeCounters speculative_counters(const SpeculativeStats& stats) const noexcept {
        if (max_width_ <= 1) { return {}; }
        return {.rounds          = stats.rounds,
                .drafted_tokens  = stats.drafted_tokens,
                .accepted_tokens = stats.accepted_tokens,
                .fallback_steps  = stats.fallback_steps};
    }

    CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions) {
        const auto start = Clock::now();
        if (ContractAccess::owner(pending) != this || ContractAccess::transaction(pending) != pending_transaction_ ||
            pending_transaction_ == 0) {
            throw std::logic_error("Qwen4: commit of a foreign or stale pending batch");
        }
        const auto rows = ContractAccess::rows(pending);
        if (decisions.size() != rows.size()) { throw std::logic_error("Qwen4: commit decisions are not row aligned"); }
        // A failed row (its PendingRowFailure) commits nothing and is released like a cancelled one.
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const auto& d = decisions[row];
            if ((d.cancelled && d.failed) ||
                (!d.cancelled && d.failed != (pending.row_failure(row) != runtime::PendingRowFailure::None)) ||
                (d.failed && (d.accepted_tokens != 0 || !d.terminal))) {
                throw std::logic_error("Qwen4: a commit decision is invalid");
            }
        }
        if (round_width_ > 1) { return commit_verified(std::move(pending), decisions, start); }
        CommitResult out;
        out.row_count = rows.size();
        // After a plain decode round the drafter writes the round's cell (its pending cell moves
        // one position); after the prefill's first token the pending cell stays the prompt's last.
        const bool catch_up = (mtp_ || dflash2_) && plain_round_;
        std::int32_t* commit = catch_up ? spec_host(spec_layout_.commit) : nullptr;
        bool any_cell        = false;
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const auto index = lane_of(rows[row]);
            Lane& lane       = lanes_[index];
            const auto& d    = decisions[row];
            if (commit != nullptr) { commit[row] = 0; }
            out.rows[row].speculative_counters = speculative_counters(lane.speculative);
            if (d.cancelled || d.failed) {
                if (catch_up && lane.mtp_live) {
                    // MR2: decode() advanced the state past the round's position at submission and
                    // a cancelled row skips the catch-up, so that position's cell becomes the
                    // pending one: its residual, which the round exported, becomes the saved one.
                    CUDA_CHECK(cudaMemcpyAsync(saved_column(index).data,
                                               static_cast<const std::byte*>(mtp_residuals_.p) + 2ULL * width_ * row,
                                               2ULL * width_, cudaMemcpyDeviceToDevice, device_.stream));
                    lane.mtp_cells = lane.state_tokens - 1;
                }
                // Non-finite logits, or KV with no packed form: what the request published may hold that state,
                // so its release withdraws it (prefix_withdraw).
                lane.prefix.withdraw =
                    pending.row_failure(row) == runtime::PendingRowFailure::NonFiniteLogits ||
                    pending.row_failure(row) == runtime::PendingRowFailure::UnpackableKv;
                lane.constraint_round.clear();
                out.rows[row].speculative = lane.speculative;
                out.rows[row].disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                                     : runtime::CommitDisposition::CancelledReleased;
                continue;
            }
            if (d.accepted_tokens != 1) { throw std::logic_error("Qwen4: a row commits exactly one token"); }
            commit_constraint_draws(lane, 1);
            lane.history.push_back(pending_tokens_[row]);
            if (commit != nullptr && (lane.mtp_live || dflash2_)) {
                commit[row] = 1;
                any_cell    = true;
            }
            if (lane.proposer) { lane.proposer->append(pending_tokens_[row]); }
            if (lane.phase == Phase::Prefill) { lane.phase = Phase::Decode; }
            if (d.terminal) {
                lane.phase                = Phase::Finishable;
                out.rows[row].disposition = runtime::CommitDisposition::Finishable;
            } else {
                out.rows[row].disposition = runtime::CommitDisposition::Active;
            }
        }
        if (any_cell) {
            upload_pinned(spec_device(spec_layout_.commit), commit, 4ULL * rows.size(), device_.stream);
            if (mtp_) {
                mtp_catch_up(rows, 1, commit);
            } else {
                dflash2_catch_up(rows, 1, commit);
            }
        }
        for (const auto& row : rows) { require_mtp_settled(lanes_[ContractAccess::lane(row)]); }
        for (std::size_t row = 0; row < rows.size(); ++row) {
            if (!decisions[row].cancelled && !decisions[row].failed) {
                Lane& lane = lanes_[ContractAccess::lane(rows[row])];
                prefix_publish(lane, prefix_frontier(lane, false));
            }
        }
        settle_round();
        if (replay_clock_) { replay_clock_->end(device_.stream); }
        charge_commit(rows, start, plain_round_);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            if (decisions[row].cancelled || decisions[row].failed) {
                out.rows[row].timings = timings(lanes_[ContractAccess::lane(rows[row])]);
                release(ContractAccess::lane(rows[row]));
            }
        }
        plain_round_ = false;
        ContractAccess::consume(pending);
        pending_transaction_ = 0;
        return out;
    }

    DiscardResult discard(PendingBatch&& pending) noexcept {
        DiscardResult out;
        if (ContractAccess::owner(pending) != this || ContractAccess::transaction(pending) != pending_transaction_) {
            return out;
        }
        abandon_commit_gate(); // before a release may wait for the device
        const auto rows = ContractAccess::rows(pending);
        for (const auto& row : rows) {
            const auto index = ContractAccess::lane(row);
            if (index < options_.max_concurrency && lanes_[index].phase != Phase::Free) { release(index); }
        }
        out.status    = runtime::ConsumeStatus::Consumed;
        out.row_count = rows.size();
        ContractAccess::consume(pending);
        pending_transaction_ = 0;
        round_width_         = 1;
        deferred_.pending    = false;
        return out;
    }

    FinishResult finish(SequenceHandle sequence) noexcept { return finish_lane(sequence, true); }

    // A finish beside an open context transaction (a vision binding's encode, which runs over several Engine
    // cycles): everything finish() reports and publishes, the same prefix publication (a terminal lane runs no
    // more units, and its endpoint capture and block writes are the Host-born snapshot and D2H copies a prefill
    // tap of another lane takes during the transaction too), but the lane is not released: a release returns pages
    // and frames the transaction's reservation was planned beside. The lane is Published until release_finished.
    // Only a Finishable lane the transaction does not hold back (can_finish_held).
    [[nodiscard]] bool can_finish_held(SequenceHandle sequence) const noexcept {
        const std::uint32_t index = ContractAccess::lane(sequence);
        return index < lanes_.size() && lanes_[index].phase == Phase::Finishable &&
               lanes_[index].epoch == ContractAccess::epoch(sequence) && !context_blocks(sequence);
    }
    FinishResult finish_held(SequenceHandle sequence) noexcept { return finish_lane(sequence, false); }
    void release_finished(SequenceHandle sequence) noexcept {
        try {
            const auto index = lane_of(sequence);
            if (lanes_[index].phase != Phase::Published) {
                diagnostic("Qwen4: release of a lane that is not published", DiagnosticLevel::Error);
                return;
            }
            release(index);
        } catch (...) {
            diagnostic("Qwen4: release of a published lane failed", DiagnosticLevel::Error);
        }
    }

    FinishResult finish_lane(SequenceHandle sequence, bool release_lane) noexcept {
        FinishResult out;
        try {
            const auto index = lane_of(sequence);
            if (lanes_[index].phase != Phase::Finishable) {
                diagnostic("Qwen4: finish of a lane that is not finishable", DiagnosticLevel::Error);
                return out;
            }
            if (!mtp_settled(lanes_[index])) {
                diagnostic("Qwen4: a finished request's MTP cells are out of step with its state", DiagnosticLevel::Warning);
            }
            out.timings           = timings(lanes_[index]);
            out.speculative       = lanes_[index].speculative;
            out.ablation_gate     = ablation_decision(lanes_[index]);
            out.constrained_draws = std::move(lanes_[index].constraint_trace);
            if (residency_) {
                const auto& s = residency_->stats();
                const auto& a = lanes_[index].cache_at_admission;
                out.expert_cache = ExpertCacheStats{.routed        = s.routed - a.routed,
                                                    .hits          = s.hits - a.hits,
                                                    .decode_routed = s.decode_routed - a.decode_routed,
                                                    .decode_hits   = s.decode_hits - a.decode_hits};
            }
            report_cache(lanes_[index]);
            report_ngram(lanes_[index]);
            prefix_finish(lanes_[index], index);
            // The prompt tokens past the reused prefix that this request's accepted captures made
            // reusable for a later request (Anthropic's cache_creation_input_tokens).
            if (const Lane& lane = lanes_[index]; prefix_ && lane.prefix.reuse) {
                const std::uint32_t deepest     = std::min(lane.prefix.deepest, lane.prompt_tokens);
                out.cache_created_prompt_tokens = deepest > lane.prefix.reused ? deepest - lane.prefix.reused : 0U;
            }
            if (release_lane) {
                release(index);
            } else {
                lanes_[index].phase = Phase::Published;
                testing::count_held_finish();
            }
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (...) {
            // The reply is whole on the host; finishing failed (the device under the enqueued work, a publication).
            // The lane is released (or held published) without more publication, the request completes, and the
            // Engine then recovers the device with this error. A lane that cannot be released fails the Engine.
            out.device_error = std::current_exception();
            try {
                const auto index = lane_of(sequence);
                if (lanes_[index].phase == Phase::Finishable) {
                    if (release_lane) {
                        release(index);
                    } else {
                        lanes_[index].phase = Phase::Published;
                        testing::count_held_finish();
                    }
                }
                out.status = runtime::ConsumeStatus::Consumed;
            } catch (const std::exception& error) {
                diagnostic(std::string("Qwen4: a lane whose finish failed could not be released: ") + error.what(),
                           DiagnosticLevel::Error);
            } catch (...) {
                diagnostic("Qwen4: a lane whose finish failed could not be released", DiagnosticLevel::Error);
            }
        }
        return out;
    }

    AbortResult abort(SequenceHandle sequence) noexcept {
        AbortResult out;
        try {
            const auto index = lane_of(sequence);
            out.timings      = timings(lanes_[index]);
            out.speculative  = lanes_[index].speculative;
            out.ablation_gate = ablation_decision(lanes_[index]);
            // A consistent abort (no unit in flight) leaves an endpoint a resend resumes from; inside
            // a layer walk the layers are at different positions, so it leaves none. A published lane
            // has already published its endpoint.
            if (pending_transaction_ == 0 && lanes_[index].phase != Phase::Free &&
                lanes_[index].phase != Phase::Published && !(walk_.active && walk_.lane == index)) {
                lanes_[index].prefix.abandoned = true;
                prefix_finish(lanes_[index], index);
            }
            release(index);
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (...) {
            // A device failure while the lane published its endpoint or was released: released here without one,
            // and the Engine recovers the device once this request is answered (FinishResult::device_error).
            out.device_error = std::current_exception();
            try {
                const auto index = lane_of(sequence);
                if (lanes_[index].phase != Phase::Free) { release(index); }
                out.status = runtime::ConsumeStatus::Consumed;
            } catch (...) {}
        }
        return out;
    }

    // After a RecoverableExecutionError: every lane is released without publishing anything (the
    // failed round's state is unknown), the cache's transfers in flight land, and a cache the
    // failure may have published into is emptied. False when that fails (the device itself failed;
    // the Engine then fails everything).
    bool recover_after_failure() noexcept {
        abandon_commit_gate(); // a failed round's gated commit, before anything waits for the device
        try {
            for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
                if (lanes_[i].phase != Phase::Free) { release(i); }
            }
            transaction_lane_.reset();
            pause_.reset(); // an open Pause the failure kept poll_context from collecting: in_transaction() would stay true
            pending_transaction_ = 0;
            round_width_         = 1;
            deferred_.pending    = false; // the failed round's cache update
            device_.synchronize();
            if (prefix_) {
                prefix_->drain();
                if (clear_prefix_on_release_) {
                    prefix_->clear();
                    prefix_withdrawal_ = {}; // its references would name the rebuilt index's entries
                }
            }
            clear_prefix_on_release_ = false;
            return true;
        } catch (...) {
            return false;
        }
    }

    void release_all() noexcept {
        abandon_commit_gate(); // a failed round's gated commit, before anything waits for the device
        for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
            if (lanes_[i].phase != Phase::Free) { release(i); }
        }
        transaction_lane_.reset();
        pause_.reset(); // likewise an open Pause
        pending_transaction_ = 0;
        round_width_         = 1; // an abandoned verification round leaves no width behind (candidates QA-16)
        deferred_.pending    = false; // after a failure the last round's cache update is dropped (shutdown settles it first)
        try { device_.synchronize(); } catch (...) {}
        if (clear_prefix_on_release_) { // a failed round may have published state it never computed
            if (prefix_) { prefix_->clear(); }
            prefix_withdrawal_       = {};
            clear_prefix_on_release_ = false;
        }
    }

    PhysicalUsageSnapshot usage() const noexcept {
        PhysicalUsageSnapshot out;
        for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
            if (lanes_[i].phase != Phase::Free) { ++out.occupied.state_slots; }
        }
        out.capacity.state_slots   = options_.max_concurrency;
        out.occupied.main_kv_pages = pool_->allocated_pages();
        out.capacity.main_kv_pages = pool_->capacity_pages();
        return out;
    }

    MemorySummary memory() const noexcept {
        MemorySummary out;
        out.max_context             = options_.max_context;
        out.kv_capacity             = kv_pages_ * static_cast<std::uint32_t>(kPagedKVPageSize);
        out.kv_capacity_page_groups = kv_pages_;
        out.kv_capacity_max_page_groups = kv_pages_;
        out.kv_cache                = options_.kv_cache;
        out.kv_payload_bytes        = kv_vmm_ ? kv_vmm_->mapped_bytes() : kv_backing_.bytes;
        out.workspace_logical_peak_bytes = work_capacity_;
        const std::uint64_t weights = parameters_.model.device_weight_bytes();
        out.weights                 = ArenaMemorySummary{weights, weights, weights};
        out.workspace               = ArenaMemorySummary{work_capacity_, work_capacity_, work_capacity_};
        // --ablate's direction and a --lora adapter's factors beside the weights' arena (0 without either).
        out.adapter_bytes           = parameters_.ablate_bytes() + parameters_.lora_bytes();
        // The graphs' share of the frames' sizing reserve, and what their startup capture took (serve warns when it
        // took more).
        out.cuda_graph_measured_bytes  = graph_set_.bytes > 0 ? static_cast<std::size_t>(graph_set_.bytes) : 0;
        // A topped-up pool (top_up_kv) was sized after the startup capture: what that took is in its allowance, and
        // the reserve top_up_kv kept is for the graphs still uncaptured; before the top-up, the frames' reserve.
        out.cuda_graph_allowance_bytes =
            sizing_.reserve + (kv_top_up_vmm_ && kv_topped_up_ ? out.cuda_graph_measured_bytes : 0);
        // An elastic pool keeps a fixed reserve and takes the rest back by chunks (internal_reserve, VM-04).
        out.cuda_graph_excess_absorbed = residency_ && residency_->elastic();
        if (residency_) {
            // As the 122B's ExpertOffload::memory_summary reports its cache; the cache only resizes
            // under the VRAM monitor, so without it the startup frames are today's.
            ExpertCacheMemorySummary cache;
            cache.frames         = residency_->frames();
            cache.startup_frames = monitor_ ? startup_frames_ : cache.frames;
            cache.routed_experts = static_cast<std::uint64_t>(c_.stored_layers()) * c_.moe.experts;
            cache.frame_bytes    = residency_->frame_bytes();
            cache.staging_bytes  = plan_.staging;
            cache.ssd_tier       = tier_ != nullptr;
            cache.host_ram_bytes = tier_ ? options_.expert_ram_bytes + options_.expert_unpinned_bytes : bank_host_bytes_;
            if (kv_vmm_ && residency_->elastic()) {
                cache.kv_backed_pages   = pool_->backed_pages();
                cache.kv_capacity_pages = pool_->capacity_pages();
                cache.kv_backed_bytes   = kv_vmm_->mapped_bytes();
            }
            out.expert_cache = cache;
        }
        return out;
    }

    // RuntimeStats::memory (the prefix cache's Host and SSD tiers are the Engine's to fill).
    MemoryUsage memory_usage() const noexcept {
        MemoryUsage out;
        const auto& model           = parameters_.model;
        const std::uint64_t draft   = model.draft_device_bytes();
        out.device.weights          = model.device_weight_bytes() - draft;
        out.device.drafter          = draft + plan_.bytes.drafter;
        out.device.adapter          = parameters_.ablate_bytes() + parameters_.lora_bytes(); // --ablate, --lora
        out.device.state            = plan_.bytes.state + plan_.bytes.io - plan_.bytes.drafter;
        out.device.workspace        = work_capacity_;
        out.device.staging          = plan_.bytes.staging + plan_.bytes.residency;
        out.device.cuda_graphs      = graph_set_.bytes > 0 ? static_cast<std::uint64_t>(graph_set_.bytes) : 0;
        out.device.kv               = kv_vmm_ ? kv_vmm_->mapped_bytes()
                                      : kv_top_up_vmm_ ? kv_top_up_vmm_->mapped_bytes()
                                                       : kv_backing_.bytes;
        if (const std::uint32_t backed = kv_vmm_ ? pool_->backed_pages() : pool_->capacity_pages(); backed != 0) {
            // The pages only the prefix cache holds are its part (each page's share of the pool with its tables).
            const std::uint64_t page      = out.device.kv / backed;
            const std::uint32_t allocated = std::min(pool_->allocated_pages(), backed);
            const std::uint32_t cached    = prefix_ ? std::min(prefix_->index().device_evictable_blocks(), allocated) : 0;
            out.device.prefix  = page * cached;
            out.device.kv     -= out.device.prefix;
            out.device.kv_used = page * (allocated - cached);
        }
        if (residency_) {
            // Frames lent to a prompt's wide arena, its stream ring or a vision window are workspace while lent.
            const std::uint64_t lent  = std::min<std::uint64_t>(residency_->stats().lent_frames, residency_->frames());
            const std::uint64_t pools = residency_->pool_bytes();
            const std::uint64_t lent_bytes = std::min(pools, lent * residency_->frame_bytes());
            out.device.experts       = pools - lent_bytes;
            out.device.expert_frames = residency_->frames() - static_cast<std::uint32_t>(lent);
            out.device.workspace += lent_bytes;
            const std::uint64_t keys = static_cast<std::uint64_t>(c_.stored_layers()) * c_.moe.experts;
            if (tier_) {
                // The pinned slots and the committed unpinned records; the keys they hold (a slot's resident or shadow,
                // a record's) are disjoint. The rest are read from the artifact on the SSD (at the largest record).
                const std::uint64_t record = tier_->record_bytes();
                out.host.experts           = tier_->pinned_bytes() + static_cast<std::uint64_t>(tier_->unpinned_committed()) * record;
                const std::uint64_t held =
                    std::min<std::uint64_t>(keys, tier_->controller().resident_count() + tier_->unpinned_held());
                out.host.expert_records = held;
                out.ssd.expert_records  = keys - held;
                out.ssd.experts         = out.ssd.expert_records * record;
            } else {
                out.host.experts        = bank_host_bytes_;
                out.host.expert_records = keys;
            }
        }
        // The banks' records are among the model's host objects when every expert is loaded into RAM.
        const std::uint64_t host_weights = model.host_weight_bytes();
        out.host.weights = tier_ || !residency_ ? host_weights : host_weights - std::min(host_weights, bank_host_bytes_);
        // The n-gram table: in RAM whole, or (--ngram-residency volume) on the SSD behind a row cache, whose filled rows
        // are the table's only part in RAM.
        const NgramTableConfig& table      = volume_.table();
        const std::uint64_t table_bytes    = NgramVolume::resident_bytes(table);
        const std::uint64_t rows_in_ram    = std::min(volume_.rows_in_ram(), table.rows);
        out.host.ngram      = volume_.resident() ? table_bytes : NgramVolume::cache_bytes(table);
        out.host.ngram_used = volume_.resident() ? table_bytes : rows_in_ram * table.row_bytes;
        if (!volume_.resident() && table.rows != 0) {
            out.ssd.ngram = table_bytes - static_cast<std::uint64_t>(static_cast<double>(table_bytes) *
                                                                     (static_cast<double>(rows_in_ram) /
                                                                      static_cast<double>(table.rows)));
        }
        out.host.staging = kUploadStagingRingBytes + pinned_buffer_bytes();
        out.vram_headroom = sizing_.headroom; // the frames' sizing kept it free
        return out;
    }

    std::uint64_t revision() const noexcept { return revision_; }

private:
    // The Program's own pinned host buffers (memory_usage's staging).
    std::uint64_t pinned_buffer_bytes() const noexcept {
        std::uint64_t bytes = 0;
        for (const PinnedHostBuffer* buffer :
             {&score_host_, &gate_probe_host_, &nonfinite_flags_, &unpackable_flags_, &grammar_host_, &io_host_, &host_sampled_, &host_configs_,
              &pair_host_, &penalty_host_, &constraint_pinned_, &tree_host_, &device_error_, &walk_host_, &mtp_host_,
              &dflash_host_, &spec_host_, &gate_host_, &gate_rows_host_, &embed_ids_host_, &commit_gate_host_, &flush_host_}) {
            bytes += buffer->size();
        }
        return bytes;
    }

    // Promotions per layer call (design section 19.2): one per decode round measured fastest; a
    // promotion moves as many PCIe bytes as serving the expert once zero-copy.
    static constexpr std::size_t kDecodePromotionsPerLayer  = 1;
    // Once the frames are full, decode promotes only every kDecodePromotionInterval-th round on the
    // reference link (promotion_interval scales it to the measured one): a promotion moves as many
    // PCIe bytes as serving its expert once, and fewer of them measured faster at 512 tokens (design
    // section 19.2). Until then every round promotes, so a cold cache fills at the full rate.
    static constexpr std::uint64_t kDecodePromotionInterval = 4;
    // Misses staged per pass of a layer's experts: every decode and verify call's misses in one
    // pass; a prefill chunk's in several. The least, and with the SSD tier the count (plan_device);
    // the fork route takes at most 512 (ops::moe_experts).
    static constexpr std::int32_t kStagingSlots = 64, kMaxStagingSlots = 512;
    // The SSD tier's smallest RAM (design §19.3.7 H_min: 1,024 slots, 2.6 GiB).
    static constexpr std::uint32_t kMinTierSlots = 1024;
    // RAM slots a layer walk's span borrows for its stream reads (at most 1/8 of the SSD tier's): with
    // reads kReadAhead layers ahead, each layer streams up to 1,280 / 4 = 320 SSD-only experts. 640
    // left about a quarter of the FP8 artifact's SSD-only experts to the tier's demand reads in a 32K
    // prefill (7,680 of 10,156 streamed); 1,280 streams them all: 32K prefill 2,850-2,867 -> 3,945-3,986
    // tok/s, and the decode after it no slower (2026-10-16). A fixed pool measured -8 % F-A decode
    // (fewer RAM residents); lent per span it costs decode nothing.
    static constexpr std::uint32_t kStreamReadSlots = 1280;
    // Unpinned records a layer may stream through the bounce, per part: the layer's unpinned share
    // of its experts, within these bounds (the bounce comes out of the pinned share). RTX 5090 at
    // x8, 8K-token prefill: 25.4 GiB of 63.3 unpinned ran at 2,350 tok/s with 160 and 2,673 with 256;
    // 18.4 of 42.8 GiB unpinned (24.4 pinned) at 1,144 with 160 and 1,082 with 256.
    static constexpr std::uint32_t kStreamBounceMin = 64, kStreamBounceMax = 256;
    // Promotions follow the tokens a round advances (the longest row's), not rounds: a verification
    // round that advances four tokens promotes what four decode rounds would, so a speculative
    // round's cache warms per token as plain decode does.
    std::size_t decode_budget(std::uint32_t tokens) {
        // The fill phase: until this session promoted or landed as many experts as there are frames.
        // Seeded frames (a warm start) do not end it: promotions only follow misses, so a workload
        // the saved state matches promotes little anyway, while one it does not match replaces the
        // seeded experts at the fill rate instead of the steady-state rate.
        const ExpertResidency::Stats& stats = residency_->stats();
        if (stats.promotions + stats.landed < residency_->frames()) {
            return kDecodePromotionsPerLayer * tokens;
        }
        const std::uint64_t interval = promotion_interval();
        budget_tokens_ += tokens;
        const std::uint64_t due = budget_tokens_ / interval;
        budget_tokens_ %= interval;
        return static_cast<std::size_t>(due) * kDecodePromotionsPerLayer;
    }
    // The interval at the measured link (design §19.3.12): a promotion's bytes cost less wall time
    // on a faster link, whose rounds leave it more idle, so it promotes proportionally more often
    // (x8 4, x16 2; the x16 value is derived, not measured).
    std::uint64_t promotion_interval() const noexcept {
        const double scaled = static_cast<double>(kDecodePromotionInterval) * kReferenceLinkBytesPerSecond / link_bytes_per_second_;
        return static_cast<std::uint64_t>(std::clamp(std::lround(scaled), 1L, 8L));
    }
    std::uint64_t budget_tokens_ = 0;

    // A decode or verification round's cache update (routes, LFRU, promotions) runs on the host
    // after its commit has enqueued its GPU work (the GDN fold, tail commits, the drafter's
    // catch-up), so the policy overlaps that work instead of idling the GPU after the round. A
    // DFlash2 verification's update waits longer: the commit graph is shorter than the update
    // (IQ3_S: 180 against ~234 us of host time), so the next round's proposal settles it while it
    // drafts (dflash2_propose's while_drafting), the proposal being the next GPU work. Every other
    // path settles it first: each round's launch before its residency's before_round, the
    // assignment of the next round's update, and the Program's other entry points (program.cpp).
    // The update reads the round's routes, which no proposal or commit overwrites, its live
    // columns (live_, rewritten only by the next verification's acceptance) and the width and
    // lanes it was submitted with. Outputs never depend on it: expert placement is bitwise
    // invariant.
    struct DeferredRound {
        std::int32_t columns  = 0;
        std::uint32_t tokens  = 0;
        bool live             = false; // only the verification's accepted columns count
        bool pending          = false;
        std::int32_t width    = 1;     // the round's columns per row
        std::array<std::int32_t, kMaximumConcurrency> lanes{}; // its rows' lanes
        // A DFlash2 proposal drafted the round (MTP off): its commit leaves the update to the next proposal.
        bool to_proposal      = false;
    };
    DeferredRound deferred_;

    // The round's update, registered after any earlier one has settled.
    void defer_round(std::int32_t columns, std::uint32_t tokens, bool live, std::int32_t width,
                     std::span<const std::uint32_t> lanes, bool to_proposal = false) {
        settle_round();
        deferred_ = {.columns     = columns,
                     .tokens      = tokens,
                     .live        = live,
                     .pending     = true,
                     .width       = width,
                     .to_proposal = to_proposal};
        for (std::size_t b = 0; b < lanes.size() && b < deferred_.lanes.size(); ++b) {
            deferred_.lanes[b] = static_cast<std::int32_t>(lanes[b]);
        }
    }

    void settle_round() {
        if (!deferred_.pending) { return; }
        deferred_.pending = false;
        const std::size_t budget = decode_budget(deferred_.tokens);
        if (trace_) {
            const std::int32_t width = deferred_.live ? deferred_.width : 1;
            trace_round(deferred_.live ? RouteTraceKind::Verify : RouteTraceKind::Decode, deferred_.columns / width,
                        width, deferred_.tokens, budget, RouteTrace::kUnknownPosition,
                        deferred_.live ? std::span<const std::uint8_t>(live_.data(),
                                                                       static_cast<std::size_t>(deferred_.columns))
                                       : std::span<const std::uint8_t>{},
                        std::span<const std::int32_t>(deferred_.lanes.data(),
                                                      static_cast<std::size_t>(deferred_.columns / width)));
        }
        const std::int32_t rows = deferred_.live ? deferred_.columns / deferred_.width : deferred_.columns;
        residency_->after_round(device_.stream, deferred_.columns, budget,
                                deferred_.live ? std::span<const std::uint8_t>(live_.data(),
                                                                               static_cast<std::size_t>(deferred_.columns))
                                               : std::span<const std::uint8_t>{},
                                std::span<const std::int32_t>(deferred_.lanes.data(), static_cast<std::size_t>(rows)));
        if (drafter_pool_) { // the drafter pool: before the next round's drafts
            drafter_pool_->step(device_.stream);
            report_drafter_pool();
        }
        apply_vram_target(false);
    }

public:
    // The Program's entry points that can touch the expert cache, launch a forward or report on it settle a deferred
    // update first (program.cpp; DeferredRound), after releasing a gated commit (CommitGate), as settling may wait for
    // the device. Planning and accessors do neither.
    void settle_deferred() {
        abandon_commit_gate();
        settle_round();
    }
    // The same for an entry point that may not throw: an update that fails is dropped, as a failed round's is.
    void settle_deferred_or_drop() noexcept {
        abandon_commit_gate();
        try {
            settle_round();
        } catch (...) {
            deferred_.pending = false;
        }
    }

private:
    // ---------------------------------------------------------------- VRAM monitor (design §19.3.7)
    // What a grow of the frames must still leave (memory_plan's growth_room): the elastic controller's bound now,
    // else the startup sizing's headroom and reserve.
    GrowthLimit growth_limit() {
        if (control_) { return control_->growth_limit(vram_->query(), residency_->pool_bytes()); }
        return GrowthLimit{sizing_.headroom, sizing_.reserve};
    }

    void start_vram_monitor(const VramDemand& demand) {
        if (!options_.vram_monitor) { return; }
        const VramSnapshot now = vram_->query();
        if (residency_->elastic()) {
            control_.emplace(demand, ExpertResidency::kChunkBytes, now.local_usage, residency_->pool_bytes(),
                             options_.vram_grow_delay_seconds);
            control_->set_frame_sizing([this](std::uint32_t frames) { return residency_->bytes_for_frames(frames); });
        }
        frames_now_     = residency_->frames();
        pool_now_       = residency_->pool_bytes();
        startup_frames_ = frames_now_;
        vram_epoch_     = Clock::now();
        monitor_ = std::make_unique<VramMonitor>(device_.device, *vram_,
                                                 [this](const VramSnapshot& snapshot) { on_vram_snapshot(snapshot); });
    }

    double vram_seconds() const {
        return std::chrono::duration<double>(Clock::now() - vram_epoch_).count();
    }

    // The monitor thread: wakes an idle engine when the cache should resize; without an elastic
    // pool, warns once per pressure episode that nothing absorbs it.
    void on_vram_snapshot(const VramSnapshot& snapshot) {
        const std::lock_guard<std::mutex> lock(vram_mutex_);
        if (kv_idle_due() && waker_) { waker_(); }
        if (control_) {
            const auto d = control_->decide(snapshot, pool_now_, frames_now_, vram_seconds(), true);
            if ((d.shrink || d.grow) && waker_) { waker_(); }
            return;
        }
        const std::uint64_t headroom = display_headroom(snapshot.display, false, options_.vram_headroom);
        const bool pressure = snapshot.device_free < headroom / 2 ||
                              (snapshot.has_budget && snapshot.local_usage > snapshot.local_budget);
        if (pressure && !pressure_warned_) {
            const std::uint64_t short_by = headroom > snapshot.device_free ? headroom - snapshot.device_free : 0;
            diagnostic("free VRAM is " + std::to_string(snapshot.device_free >> 20) + " MiB, below the " +
                       std::to_string(headroom >> 20) + " MiB headroom by " + std::to_string(short_by >> 20) +
                       " MiB; the expert cache cannot shrink on this system, so Infernix memory may move to system "
                       "memory and slow down. Raise --vram-headroom-mib to " +
                       std::to_string((headroom + short_by + (256ULL << 20)) >> 20), DiagnosticLevel::Warning);
        }
        pressure_warned_ = pressure;
    }

public:
    void set_maintenance_waker(std::function<void()> waker) {
        const std::lock_guard<std::mutex> lock(vram_mutex_);
        if (ram_) { ram_->set_waker(waker); }
        if (prefix_ && prefix_->ssd() != nullptr) { prefix_->ssd()->set_waker(waker); }
        waker_ = std::move(waker);
    }
    // The SSD tier's transfers land while the Engine is idle: applied, and its write-back continued.
    void maintain_storage() {
        if (prefix_) { prefix_->service_ssd(); }
    }

    // ---- RAM pressure (Program::start_ram_resize, runtime::expert_offload::RamMonitor) ----
    void start_ram_resize(std::uint64_t reserve_bytes, bool trim_host_tier) {
        if (!(prefix_ && prefix_->host_tier()) && !tier_) { return; }
        ram_ = std::make_unique<runtime::expert_offload::RamMonitor>(reserve_bytes, device_.device);
        ram_->set_room(ram_shrinkable(), ram_growable());
        ram_reserve_ = reserve_bytes;
        ram_trim_    = trim_host_tier && prefix_ && prefix_->host_tier();
        ram_->set_busy(ram_trim_); // the first maintenance trims
        const std::lock_guard<std::mutex> lock(vram_mutex_);
        if (waker_) { ram_->set_waker(waker_); }
    }

    // What the RAM tiers (the prefix cache's Host tier, the SSD tier's slots and records) could give back and take
    // back now.
    [[nodiscard]] std::uint64_t ram_shrinkable() const {
        return (prefix_ ? prefix_->host_tier_shrinkable_bytes() : 0U) + (tier_ ? tier_->shrinkable_bytes() : 0U);
    }
    [[nodiscard]] std::uint64_t ram_growable() const {
        return (prefix_ ? prefix_->host_tier_growable_bytes() : 0U) +
               (tier_ && !tier_->growth_pending() ? tier_->growable_bytes() : 0U);
    }

    // The SSD tier when it may resize now: no binding open, the deferred round settled (no round open), no prompt
    // stream holding its slots, and the promotions that have landed published, which drops their slots' H2D pins, with
    // none queued (the device's record table is uploaded from the dirty keys before the next round).
    HostExpertTier* quiet_expert_tier() {
        if (!tier_ || !residency_ || in_transaction()) { return nullptr; }
        settle_deferred();
        if (tier_->round_open() || tier_->stream_slots() != 0 || residency_->loads_pending()) { return nullptr; }
        residency_->publish_promotions();
        return tier_.get();
    }
    // The SSD tier when a landed growth may be linked: no binding open and no round open (the deferred round settled).
    // Linking only adds empty slots and records, which no promotion, stream or transfer in flight touches.
    HostExpertTier* closed_expert_tier() {
        if (!tier_ || in_transaction()) { return nullptr; }
        settle_deferred();
        return tier_->round_open() ? nullptr : tier_.get();
    }

    // The RAM tiers' resize (--ram-resize auto), idle (maintain) and between rounds while requests run (maintain_busy:
    // the Engine calls it when the monitor or the worker woke it). It advances the resize under way: the prefix
    // cache's Host tier commits its moves and links or releases its chunks as the worker finishes them
    // (PrefixCache::step_host_resize), and the SSD tier links a landed growth where it is quiet; rounds then fill the
    // slots (admissions) and records (record fills, HostExpertTier::begin_round) it took back with the experts they
    // read, and what is still empty is filled from the artifact once the Engine is idle. With none under way, a resize
    // the monitor finds due starts: a release from the Host tier first, then, where it is quiet (after a device
    // synchronization: a kernel may still read a slot), the SSD tier's records and chunks; a growth of one piece (a
    // step, or the SSD tier's largest chunk), the SSD tier first. The memory work (copies, page-locking, releases)
    // runs on the monitor's worker, so a round waits for no more than the bookkeeping. A release is logged once it
    // completed, the growth pieces together once they stop.
    static constexpr std::uint64_t kRoomFillPieceBytes = 1ULL << 30; // one idle refill piece of the SSD tier's room
    void maintain_ram(bool idle) {
        if (!ram_) { return; }
        HostMemoryWorker& worker = ram_->worker();
        if (prefix_ && prefix_->host_resizing()) {
            const auto step = prefix_->step_host_resize(worker);
            if (ram_resize_) { ram_resize_->prefix += step.released + step.grown; }
            // Landed moves wait only for the restores in flight, which this round finishes: the next step before the
            // next round, not at the monitor's next wake.
            if (step.waiting && !idle) { ram_->poke(); }
        }
        if (tier_ && tier_->growth_landed()) {
            if (HostExpertTier* tier = closed_expert_tier()) {
                const std::uint64_t linked = tier->link_growth();
                if (ram_resize_) { ram_resize_->experts += linked; }
            }
        }
        if (idle && tier_ && tier_->room_unfilled() && !tier_->growth_pending()) {
            if (HostExpertTier* tier = quiet_expert_tier()) {
                const std::int32_t* frames = residency_->host_table();
                // One piece a maintenance (the best-ranked keys first): the reads wait on this thread, and the whole
                // room at once held the Engine from a request that arrived meanwhile. More is asked for at once.
                (void)tier->fill_room([frames](std::uint32_t key) { return frames[key] >= 0; }, kRoomFillPieceBytes);
                if (tier->room_unfilled()) { ram_->poke(); }
            }
        }
        // A resize lasts until its memory work has run: a release until the worker has given the memory back, so the
        // next reading counts it and no second release starts on a stale one.
        const bool busy = (prefix_ && prefix_->host_resizing()) ||
                          (tier_ && (tier_->growth_pending() || tier_->releasing()));
        ram_->set_busy(busy);
        if (busy) { return; }
        if (ram_resize_) {
            const RamResize done = *std::exchange(ram_resize_, std::nullopt);
            const bool took      = done.prefix + done.experts != 0;
            const bool more      = ram_->resized(done.release || !took, ram_shrinkable(), ram_growable());
            if (done.trim) {
                report_trim(done.asked_at, done.prefix);
            } else if (done.release) {
                report_ram(true, done.asked_at, done.prefix, done.experts);
            } else {
                ram_grown_prefix_ += done.prefix;
                ram_grown_experts_ += done.experts;
                if (!more) {
                    report_ram(false, ram_->available(), std::exchange(ram_grown_prefix_, 0),
                               std::exchange(ram_grown_experts_, 0));
                }
            }
            return; // the next piece, if due, at the wake resized() asked for
        }
        if (ram_trim_ && trim_host_tier(worker)) { return; }
        if (!idle && !ram_->due()) { return; }
        const runtime::expert_offload::RamDecision decision = ram_->decide(ram_shrinkable(), ram_growable());
        if (decision.grow == 0) {
            report_ram(false, ram_->available(), std::exchange(ram_grown_prefix_, 0), std::exchange(ram_grown_experts_, 0));
        }
        if (decision.release == 0 && decision.grow == 0) { return; }
        RamResize resize{.release = decision.release != 0, .asked_at = ram_->available()};
        if (decision.release != 0) {
            const std::uint64_t aim = prefix_ ? prefix_->begin_host_release(decision.release, worker) : 0U;
            if (aim < decision.release) {
                if (HostExpertTier* tier = quiet_expert_tier()) {
                    device_.synchronize();
                    resize.experts = tier->shrink(decision.release - aim, worker);
                }
            }
        } else {
            // While requests run a retired expert chunk comes back at most every kChunkGrowthSpacing: page-locking it
            // holds the driver (cudaHostAlloc, about 0.1 s per GiB), so a round waits for one chunk at a time, not
            // several in a row; nothing else grows meanwhile, so the RAM stays for it.
            if (!idle && tier_ && tier_->retired_chunk_bytes() != 0 && Clock::now() < ram_next_chunk_growth_) { return; }
            const std::uint64_t piece =
                std::min(decision.grow, std::max(runtime::expert_offload::RamControl::kStepBytes,
                                                 tier_ ? tier_->largest_chunk_bytes() : std::uint64_t{0}));
            const std::uint64_t experts = tier_ ? tier_->begin_growth(piece, worker) : 0U;
            if (!idle && tier_ && tier_->growth_pins_chunks()) { ram_next_chunk_growth_ = Clock::now() + kChunkGrowthSpacing; }
            if (prefix_ && experts < piece) { (void)prefix_->begin_host_growth(piece - experts, worker); }
        }
        ram_resize_ = resize;
        ram_->set_busy(true);
    }

    // Once, at the first maintenance after the start (the Engine is ready): an automatic Host tier was sized from the
    // start's plan, and the process holds more than the plan counts once it runs (its CUDA context and runtime
    // buffers: 2.4 GiB beyond the plan's "other" for Qwen3.8-Flash-Next FP4-Local, 2026-11-13), so it gives back what
    // keeps less than --ram-free-mib available, whole chunks, to leave the reserve free as auto promises. Whether a
    // release started.
    bool trim_host_tier(HostMemoryWorker& worker) {
        ram_trim_                     = false;
        const std::uint64_t available = ram_->measure();
        if (available >= ram_reserve_ || !prefix_) { return false; }
        if (prefix_->begin_host_release(ram_reserve_ - available, worker) == 0) { return false; }
        ram_resize_ = RamResize{.release = true, .trim = true, .asked_at = available};
        ram_->set_busy(true);
        return true;
    }
    void report_trim(std::uint64_t available, std::uint64_t prefix) {
        if (prefix == 0) { return; }
        const double gib = 1024.0 * 1024.0 * 1024.0;
        char text[256];
        std::snprintf(text, sizeof(text),
                      "RAM after the start: %.1f GiB available, under --ram-free-mib %.1f GiB: the automatic prefix "
                      "cache gave back %.2f GiB",
                      static_cast<double>(available) / gib, static_cast<double>(ram_reserve_) / gib,
                      static_cast<double>(prefix) / gib);
        diagnostic(text, DiagnosticLevel::Info);
    }

    // A release with the reading that asked for it; a growth with what is available after it.
    void report_ram(bool release, std::uint64_t available, std::uint64_t prefix, std::uint64_t experts) {
        if (prefix + experts == 0) { return; }
        const double gib   = 1024.0 * 1024.0 * 1024.0;
        const double total = static_cast<double>(prefix + experts) / gib, in_prefix = static_cast<double>(prefix) / gib,
                     in_experts = static_cast<double>(experts) / gib, left = static_cast<double>(available) / gib;
        char text[256];
        if (release) {
            std::snprintf(text, sizeof(text),
                          "RAM pressure: %.1f GiB available; gave back %.1f GiB (prefix cache %.1f, experts %.1f)", left,
                          total, in_prefix, in_experts);
        } else {
            std::snprintf(text, sizeof(text),
                          "RAM free: took %.1f GiB (prefix cache %.1f, experts %.1f); %.1f GiB available",
                          total, in_prefix, in_experts, left);
        }
        diagnostic(text, DiagnosticLevel::Info);
    }

    // Where the warm start's ranking and counts came from.
    enum class SeedSource { None, Saved, Calibrated };

    // The saved state the warm start seeds from (or the calibrated order), and its source. The SSD tier's slot pool
    // (HostExpertTier::fill_pool) reads it before the tier exists, for the same fill order.
    std::pair<expert_cache::ExpertStateLoad, SeedSource> startup_expert_state(bool report) {
        const auto keys = c_.stored_layers() * c_.moe.experts;
        expert_cache::ExpertStateLoad load;
        SeedSource source = SeedSource::None;
        if (options_.expert_cache) {
            if (!options_.expert_state.empty()) {
                load = expert_cache::load_expert_state(options_.expert_state, options_.expert_state_identity, keys);
            }
            if (load.state) {
                source = SeedSource::Saved;
            } else if (options_.expert_seed && calibrated_order() != nullptr) {
                if (report && !options_.expert_state.empty()) {
                    diagnostic("expert cache: no saved state used: " + load.message, DiagnosticLevel::Debug);
                }
                load.state = *calibrated_order();
                source     = SeedSource::Calibrated;
            }
        }
        return {std::move(load), source};
    }

    // ---- warm start (design §19.3.5 S4b) ----
    // Fills the frames from the saved state, before the first request; without one (a first start, a
    // state of another artifact, or no file given: the bench and the tools), from the calibrated expert
    // order when the model has its shape, unless --expert-state off asked for an empty cache. With the
    // SSD tier, RAM is filled first (the frames load from it), then the seeds' RAM copies are released
    // and their slots refilled with the next keys of the fill order, so the two levels hold different
    // experts. Only a given file is read or saved.
    void warm_start_experts() {
        auto [load, source] = startup_expert_state(true);
        const expert_cache::SavedState* state = load.state ? &*load.state : nullptr;
        TierFill fill;
        if (tier_) {
            fill = prefill_tier(state, source);
            // The frames seed along the whole fill order, which starts with the saved ranking: when that ranking
            // holds fewer experts than the frames' share (a session of the full layout, whose warm start seeds half
            // the frames), the next keys of the order take the rest, so the frames and RAM together hold every expert
            // as the exclusive layout sizes RAM for (2026-10-27: Dense8 seeded 5,188 of its 6,306 and left 796 experts
            // on the SSD).
            if (load.state && load.state->ranked.size() < fill.order.size()) { load.state->ranked = fill.order; }
        }
        const std::uint32_t seeded = warm_start_frames(load, source);
        if (tier_) { finish_tier_fill(fill, seeded); }
    }

private:
    // The built-in calibrated order of this model's geometry (program/calibrated_order.h: Qwen3.8-Flash-Next's, or
    // Qwen4-35B-A3B's), whatever the artifact's formats; null for a geometry without one.
    [[nodiscard]] const expert_cache::SavedState* calibrated_order() const {
        return calibrated_expert_order({.hidden              = static_cast<std::uint32_t>(c_.hidden_size),
                                        .layers              = static_cast<std::uint32_t>(c_.stored_layers()),
                                        .experts             = static_cast<std::uint32_t>(c_.moe.experts),
                                        .top_k               = static_cast<std::uint32_t>(c_.moe.top_k),
                                        .intermediate        = static_cast<std::uint32_t>(c_.moe.intermediate),
                                        .shared_intermediate = static_cast<std::uint32_t>(c_.moe.shared_intermediate)});
    }

    // Calibrates the fused multiplicity planner's cost parameters from the startup link rate (with its link factor,
    // runtime/expert_offload/mult_miss_controller.h) and the settled CPU rates (no VRAM scratch, no host feeder
    // thread).
    // Whether generation rounds split their misses by the multiplicity planner: by default on NVFP4 W4A4 banks (the
    // Dense8 and NVFP4-QAD artifacts and recipe A, whose CPU route the planner was measured on), the divisor/share
    // plan elsewhere; INFERNIX_TMP_MULT_MISS_PLAN=off (or 0) keeps the divisor/share plan, =on (or 1) runs the planner
    // on every bank; another value is reported and ignored.
    [[nodiscard]] bool mult_miss_plan() {
        if (!mult_miss_plan_) {
            const auto& bank = *parameters_.layers.front().moe.bank;
            mult_miss_plan_  = bank.planes.gate_up_format == QType::NVFP4_MUL && a4_bank() && !c_.moe.a16_decode;
            if (const auto value = temporary_switches::value("INFERNIX_TMP_MULT_MISS_PLAN")) {
                if (*value == "off" || *value == "0") {
                    mult_miss_plan_ = false;
                } else if (*value == "on" || *value == "1") {
                    mult_miss_plan_ = true;
                } else {
                    diagnostic("INFERNIX_TMP_MULT_MISS_PLAN=" + *value + " ignored (on, off, 1 or 0)",
                               DiagnosticLevel::Warning);
                }
            }
        }
        return *mult_miss_plan_;
    }

    void init_mult_miss_plan(execution::ForwardExperts& experts) {
        if (cpu_service_ == nullptr || experts.cpu.empty()) { return; } // no CPU team: nothing to split
        if (tier_ == nullptr && parameters_.layers.front().moe.bank->planes.records == nullptr) { return; }
        const std::uint64_t record_bytes = parameters_.layers.front().moe.bank->planes.record_stride;
        const auto& ch0                  = experts.cpu.front();
        // The link factor follows the measured link rate (mult_link_factor); INFERNIX_TMP_MULT_LINK_FACTOR fixes it.
        const double link_factor = temporary_switches::number(
            "INFERNIX_TMP_MULT_LINK_FACTOR", runtime::expert_offload::mult_link_factor(link_bytes_per_second_), 0.1, 20.0);
        auto calibrated = runtime::expert_offload::calibrate_mult_cost_params(
            record_bytes, link_bytes_per_second_, link_factor, cpu_decode_expert_rate(), cpu_decode_column_rate(),
            static_cast<std::uint16_t>(ch0.max_jobs), static_cast<std::uint16_t>(ch0.max_job_columns));
        // Misses outside pinned RAM (tier mode) keep the divisor plan's cap, for which the tier's ring is sized; the
        // CPU reads them through the tier (HostExpertTier::demand).
        calibrated.max_forced_cpu_jobs = static_cast<std::uint16_t>(
            std::min<std::uint32_t>(options_.cpu_expert_jobs, ops::offloaded_moe::kMaxCpuJobs));
        mult_plans_              = std::make_unique<MultMissPlanBuffers>(calibrated, options_.reproducible);
        experts.mult_cost_params = mult_plans_->cost_params();
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "expert misses split by the multiplicity planner: link %.1f us/expert (factor %.2f at %.1f GB/s), "
                      "CPU %.1f + %.1f us/column, up to %u CPU jobs",
                      calibrated.pcie_expert_us, link_factor, link_bytes_per_second_ / 1e9, calibrated.cpu_base_us,
                      calibrated.cpu_per_col_us, static_cast<unsigned>(calibrated.max_cpu_jobs));
        diagnostic(msg, DiagnosticLevel::Info);
    }

    // The SSD tier's startup fill: its key order, how many keys the first pass read, and its time.
    struct TierFill {
        std::vector<std::uint32_t> order;
        std::uint32_t filled = 0;
        double seconds       = 0;
        SeedSource source    = SeedSource::None;
    };

    // The SSD tier's RAM fill order (design §19.3.7 §4.9): the saved state's ranking (the last
    // session's VRAM residents, best first), then every other key that session used, most used
    // first, then the calibrated order's ranking of the rest (unless --expert-state off), then the keys
    // left one expert of every layer in turn, so that no layer is left wholly on the SSD (file order
    // filled the first layers and left the last ones on disk).
    [[nodiscard]] std::vector<std::uint32_t> tier_fill_order(const expert_cache::SavedState* state) const {
        const std::uint32_t layers = c_.stored_layers(), experts = c_.moe.experts, keys = layers * experts;
        if (tier_ && tier_->keys() != keys) { throw std::logic_error(who() + ": the SSD tier has another key count"); }
        // A key's place in the layer-interleaved order: expert e of every layer before expert e + 1.
        const auto spread = [&](std::uint32_t key) { return (key % experts) * layers + key / experts; };
        std::vector<std::uint32_t> order;
        order.reserve(keys);
        std::vector<std::uint8_t> listed(keys, 0);
        if (state != nullptr) {
            for (const std::uint32_t key : state->ranked) {
                if (key < keys && listed[key] == 0) {
                    order.push_back(key);
                    listed[key] = 1;
                }
            }
            if (state->counts.size() == keys) {
                std::vector<std::uint32_t> used;
                for (std::uint32_t key = 0; key < keys; ++key) {
                    if (listed[key] == 0 && state->counts[key] != 0) { used.push_back(key); }
                }
                std::sort(used.begin(), used.end(), [&](std::uint32_t a, std::uint32_t b) {
                    const std::uint32_t ca = state->counts[a], cb = state->counts[b];
                    return ca != cb ? ca > cb : spread(a) < spread(b);
                });
                for (const std::uint32_t key : used) {
                    order.push_back(key);
                    listed[key] = 1;
                }
            }
        }
        // Then the calibrated order (unless --expert-state off): it ranks every key, so the keys a saved session
        // never used follow its ranking rather than the file's.
        if (const auto* calibrated = options_.expert_seed ? calibrated_order() : nullptr; calibrated != nullptr) {
            for (const std::uint32_t key : calibrated->ranked) {
                if (key < keys && listed[key] == 0) {
                    order.push_back(key);
                    listed[key] = 1;
                }
            }
        }
        for (std::uint32_t i = 0; i < keys; ++i) {
            const std::uint32_t key = (i % layers) * experts + i / layers; // spread(key) == i
            if (listed[key] == 0) { order.push_back(key); }
        }
        return order;
    }

    // The SSD tier's first RAM pass, before the frames' warm start reads from it.
    TierFill prefill_tier(const expert_cache::SavedState* state, SeedSource source) {
        const auto start = std::chrono::steady_clock::now();
        TierFill fill;
        fill.source = source;
        fill.order = tier_fill_order(state);
        if (state != nullptr && state->counts.size() == tier_->keys()) {
            tier_->controller().seed_uses(state->counts, kSeedCountCap);
        }
        fill.filled  = tier_->prefill(fill.order);
        fill.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return fill;
    }

    // After the frames' warm start: the seeds are in VRAM, so their RAM copies (shadows) give their
    // slots to the next keys of the fill order, most-used first, and the least-used keep theirs. A
    // seed VRAM later evicts is demoted into RAM when it outranks the coldest resident (T4), as any
    // key without a host copy. Slots still free once every other key has a host copy (the exclusive
    // layout's reserve) hold shadows of the least-used seeds, the first a prefill's loan or decode
    // evicts, so those evictions keep a RAM copy instead of leaving the expert to the SSD.
    void finish_tier_fill(const TierFill& fill, std::uint32_t seeded) {
        const auto start        = std::chrono::steady_clock::now();
        std::uint32_t refilled  = 0;
        const std::int32_t* in_vram = residency_->host_table();
        const auto vram_holds = [in_vram](std::uint32_t key) { return in_vram != nullptr && in_vram[key] >= 0; };
        // The seeds' RAM copies the first pass read; the slots the others hold are the order's other keys.
        const auto seed_copies = static_cast<std::uint32_t>(tier_->controller().shadow_count());
        if (seeded > 0 && seed_copies > 0) {
            // The whole order again, past the keys VRAM holds: with record-size classes the first pass passed over
            // the keys of a class it had filled, wherever they rank, so the freed slots are theirs first. From the
            // position the first pass stopped at, IQ3_S kept 17 experts on the SSD beside 2,895 shadows, and the
            // first 16K prefill read them (6,700-6,723 against 6,836-6,845 tok/s, 2026-10-29). Only the copies those
            // keys need go; releasing them all read the least-used again as shadows below (1,860 records a start).
            refilled = tier_->refill_over_seeds(fill.order, vram_holds).refilled;
        }
        // The unpinned records take the next keys of the order that neither the slots nor the frames
        // hold: they keep them for good, so a copy of a VRAM seed would be wasted.
        const std::uint32_t unpinned = tier_->fill_unpinned(fill.order, vram_holds);
        if (seeded > 0 && in_vram != nullptr) {
            std::vector<std::uint32_t> least_used_seeds;
            for (auto it = fill.order.rbegin(); it != fill.order.rend(); ++it) {
                if (in_vram[*it] >= 0) { least_used_seeds.push_back(*it); }
            }
            (void)tier_->prefill_shadows(least_used_seeds);
        }
        const auto shadows = static_cast<std::uint32_t>(tier_->controller().shadow_count());
        const double seconds =
            fill.seconds + std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const std::uint32_t keys = tier_->keys(), in_ram = fill.filled - seed_copies + refilled;
        const std::uint32_t slots = tier_->pinned_slots();
        const double gib          = static_cast<double>(tier_->record_bytes()) / (1ULL << 30); // an unpinned record: the largest
        char split[160] = "";
        if (tier_->unpinned_records() > 0) {
            std::snprintf(split, sizeof(split), " and %u unpinned records (%.1f GiB, served by the CPU) hold %u more",
                          tier_->unpinned_records(), gib * tier_->unpinned_records(), unpinned);
        }
        char shadow_text[96] = "";
        if (shadows > 0) {
            std::snprintf(shadow_text, sizeof(shadow_text), " and copies of the %u least-used in VRAM", shadows);
        }
        const std::uint32_t on_ssd = keys - in_ram - seed_copies - unpinned;
        // An EngineHost's slots: the records still there from its last Engine were kept, the rest read. This start's own
        // pool (fill_pool): the records read while their slots were page-locked, then the rest.
        char read[128];
        if (startup_pool_ && tier_->stats().kept > 0) {
            std::snprintf(read, sizeof(read), "%llu read in %.1f s as their slots were page-locked, the rest in %.1f s",
                          static_cast<unsigned long long>(tier_->stats().kept), startup_fill_.seconds, seconds);
        } else if (tier_->stats().kept > 0) {
            std::snprintf(read, sizeof(read), "%llu kept from the last Engine, the rest read in %.1f s",
                          static_cast<unsigned long long>(tier_->stats().kept), seconds);
        } else {
            std::snprintf(read, sizeof(read), "read in %.1f s", seconds);
        }
        char line[640];
        if (on_ssd == 0) {
            std::snprintf(line, sizeof(line),
                          "experts in RAM: %u (%s); with the expert cache they hold all %u experts, so none "
                          "is read from the model files",
                          in_ram + unpinned, read, keys);
        } else {
            std::snprintf(line, sizeof(line),
                          "experts in RAM: %u (%s); %u of the %u experts are read from the model files when "
                          "used",
                          in_ram + unpinned, read, on_ssd, keys);
        }
        diagnostic(line);
        std::snprintf(line, sizeof(line),
                      "SSD expert tier: %u RAM slots (%.1f GiB) hold %u experts (%s)%s%s%s, read in %.1f s; %u of %u "
                      "experts are read from the artifact when used",
                      slots, static_cast<double>(tier_->pinned_bytes()) / (1ULL << 30), in_ram,
                      fill.source == SeedSource::Saved        ? "the saved ranking, then the last session's use counts"
                      : fill.source == SeedSource::Calibrated ? "the calibrated expert order"
                                                              : "spread across the layers",
                      seed_copies > 0 ? (", none of them among the " + std::to_string(seed_copies) + " in VRAM").c_str() : "",
                      shadow_text, split, seconds, on_ssd, keys);
        diagnostic(line, DiagnosticLevel::Debug);
        if (const std::string csf = tier_->csf_summary(); !csf.empty()) { diagnostic(csf, DiagnosticLevel::Debug); }
    }

    // The frames' warm start from the saved state or the calibrated order; returns how many experts
    // it loaded.
    std::uint32_t warm_start_frames(const expert_cache::ExpertStateLoad& load, SeedSource source) {
        if (!options_.expert_cache) { return 0; }
        if (source == SeedSource::None) {
            diagnostic(!options_.expert_seed ? "expert cache: --expert-state off, so it starts empty and fills as requests arrive"
                                             : "expert cache: no saved state yet, so it starts empty and fills as requests arrive");
            if (!load.message.empty()) { diagnostic("expert cache starts empty: " + load.message, DiagnosticLevel::Debug); }
            expert_state_saved_ = std::chrono::steady_clock::now();
            return 0;
        }
        const auto start           = std::chrono::steady_clock::now();
        const auto max_keys = static_cast<std::uint32_t>(options_.expert_seed_share * residency_->frames());
        const std::uint32_t loaded = residency_->warm_start(*load.state, kSeedCountCap, max_keys, device_.stream);
        device_.synchronize();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double loaded_gib =
            static_cast<double>(loaded) * static_cast<double>(residency_->frame_bytes()) / (1ULL << 30);
        char line[256];
        if (source == SeedSource::Saved) {
            std::snprintf(line, sizeof(line),
                          "expert cache: restored the %u most-used experts from the last session (%.1f GiB in %.2f s)",
                          loaded, loaded_gib, seconds);
        } else {
            std::snprintf(line, sizeof(line),
                          "expert cache: no saved state yet, so it starts with the %u highest-ranked experts of "
                          "the calibrated order (%.1f GiB in %.2f s)",
                          loaded, loaded_gib, seconds);
        }
        diagnostic(line);
        std::snprintf(line, sizeof(line), "expert cache warm start: %u of %u frames from %s", loaded,
                      residency_->frames(),
                      source == SeedSource::Saved ? options_.expert_state.string().c_str() : "the calibrated order");
        diagnostic(line, DiagnosticLevel::Debug);
        expert_state_saved_  = std::chrono::steady_clock::now();
        expert_state_routed_ = residency_->stats().routed;
        return loaded;
    }

    // The model a message names: the architecture's (Qwen4MoeForCausalLM is Qwen4-35B-A3B).
    [[nodiscard]] std::string who() const {
        return c_.architecture_name == "Qwen4MoeForCausalLM" ? "Qwen4-35B-A3B" : "Qwen3.8-Flash-Next";
    }

public:
    // After every synchronization of a round: a call that could not serve an expert (design §19.3.7:
    // an unreadable record, a host service that stopped answering), an n-gram gate whose rows were
    // never published or a token id outside the vocabulary left undefined outputs, so the round's
    // requests fail and the engine keeps serving (no device trap: the context survives). Prefix-cache
    // entries the round may have published are dropped when the lanes are released.
    void check_device_error() {
        auto* word           = static_cast<volatile std::uint32_t*>(device_error_.data());
        std::uint32_t value  = *word;
        if (value == 0 && runtime::expert_offload::testing::take_expert_fault()) { value = EIO; } // layer 0
        if (value == 0) { return; }
        *word                    = 0;
        clear_prefix_on_release_ = true;
        // A stopped service or read agent fails every later call too: stop the Engine with its cause.
        if (cpu_service_) {
            if (const std::string why = cpu_service_->failure(); !why.empty()) {
                throw std::runtime_error(who() + ": the CPU expert service stopped (" + why + ")");
            }
        }
        if (tier_) {
            if (const std::string why = tier_->failure(); !why.empty()) {
                throw std::runtime_error(who() + ": the SSD expert tier's read agent stopped (" + why + ")");
            }
        }
        const std::uint32_t code = value & 0xFFFFU;
        if (code == execution::kErrorTokenId) {
            throw runtime::RecoverableExecutionError(who() + ": a token id outside the vocabulary reached the "
                                                     "token embedding");
        }
        if (code == execution::kErrorRowGateTimeout) {
            throw runtime::RecoverableExecutionError(
                who() + " layer " + std::to_string(value >> 16U) + ": the n-gram rows were not published within " +
                std::to_string(kPinnedGateTimeoutNs / 1000000000ULL) + " s (the host thread reading them stalled)");
        }
        if (code == execution::kErrorCommitGateTimeout) {
            throw runtime::RecoverableExecutionError(who() + ": a verification round's commit was not released within " +
                                                     std::to_string(kPinnedGateTimeoutNs / 1000000000ULL) + " s");
        }
        // ECANCELED comes only from the SSD tier's round-change backstop (HostExpertTier::fetch_cancel_report).
        const bool cancelled     = code == static_cast<std::uint32_t>(ECANCELED) && tier_ != nullptr;
        std::string what         = code == ops::offloaded_moe::kErrorUnservedRecord ? "an SSD-only expert had no path to it"
                                   : code == ops::offloaded_moe::kErrorHostSilent   ? "the CPU expert service stopped answering"
                                   : code == ops::offloaded_moe::kErrorFetchSilent  ? "the SSD expert tier's read agent stopped answering"
                                   : code == ops::offloaded_moe::kErrorDownStalled  ? "an expert's down pass waited past its bound for its h"
                                   : code == ops::offloaded_moe::kErrorHostStalled  ? "the CPU expert service did not answer within its bound"
                                   : code == ops::offloaded_moe::kErrorFetchStalled ? "the SSD expert tier's read agent did not land a record within its bound"
                                   : cancelled ? "the SSD expert tier cancelled a fetch request still open when the next tier round began"
                                               : "an expert record could not be read (" +
                                                     std::generic_category().message(static_cast<int>(code)) + ")";
        if (tier_ && (code == ops::offloaded_moe::kErrorFetchStalled || cancelled)) {
            const std::string report = cancelled ? tier_->fetch_cancel_report() : tier_->fetch_stall_report();
            if (!report.empty()) { what += " [" + report + "]"; }
        }
        throw runtime::RecoverableExecutionError(who() + " layer " + std::to_string(value >> 16U) + ": " + what);
    }

public:
    // Writes the saved state (at stop, and from maintain_expert_state). Never throws.
    void save_expert_state() noexcept {
        if (options_.expert_state.empty() || !residency_ || residency_->frames() == 0) { return; }
        try {
            const std::string error =
                expert_cache::save_expert_state(options_.expert_state, options_.expert_state_identity, residency_->saved_state());
            if (!error.empty()) { diagnostic("expert state not saved: " + error, DiagnosticLevel::Warning); }
            expert_state_saved_  = std::chrono::steady_clock::now();
            expert_state_routed_ = residency_->stats().routed;
        } catch (const std::exception& error) {
            diagnostic(std::string("expert state not saved: ") + error.what(), DiagnosticLevel::Warning);
        } catch (...) {}
    }
    // Between requests: saves when rounds ran since the last save and 10 minutes have passed.
    void maintain_expert_state() noexcept {
        if (options_.expert_state.empty() || !residency_ || residency_->stats().routed == expert_state_routed_) { return; }
        if (std::chrono::steady_clock::now() - expert_state_saved_ < kExpertStateInterval) { return; }
        save_expert_state();
    }

    // At the end of a run: reports the expert cache's routed uses and hits per layer (the whole
    // run, not one request) as one Engine diagnostic, beside report_cache's per-request line.
    void report_cache_layers() noexcept {
        if (!residency_) { return; }
        try {
            const std::span<const std::uint64_t> routed = residency_->routed_by_layer();
            const std::span<const std::uint64_t> hits   = residency_->hits_by_layer();
            if (routed.empty()) { return; }
            std::string text = "expert cache per layer (hit% of routed uses):";
            char part[40];
            std::uint64_t total_routed = 0, total_hits = 0;
            for (std::size_t layer = 0; layer < routed.size(); ++layer) {
                total_routed += routed[layer];
                total_hits += hits[layer];
                std::snprintf(part, sizeof(part), " %zu:%.1f%%(%llu)", layer,
                              routed[layer] ? 100.0 * static_cast<double>(hits[layer]) / static_cast<double>(routed[layer]) : 0.0,
                              static_cast<unsigned long long>(routed[layer]));
                text += part;
            }
            std::snprintf(part, sizeof(part), "; run %.1f%% of %llu",
                          total_routed ? 100.0 * static_cast<double>(total_hits) / static_cast<double>(total_routed) : 0.0,
                          static_cast<unsigned long long>(total_routed));
            text += part;
            diagnostic(text, DiagnosticLevel::Debug);
        } catch (...) {}
    }

private:
    // A seeded count is capped, so an expert used heavily in an old session yields to new uses.
    static constexpr std::uint32_t kSeedCountCap = 16;
    // ProgramOptions::expert_seed_share: the share of the frames a warm start fills (the best-ranked
    // experts); the rest stay free for the fill phase's landing (S4), so a workload unlike the saved state
    // still fills quickly.
    static constexpr std::chrono::minutes kExpertStateInterval{10};
    std::chrono::steady_clock::time_point expert_state_saved_{};
    std::uint64_t expert_state_routed_ = 0;

public:
    // Prefill calls up to this width are CPU-assisted (design §19.3.1 P7); wider chunks route nearly
    // every expert, and their misses stream or stage on the GPU.
    static constexpr int kAssistMaxColumns = 255;

    // FP4-Local (an NVFP4 bank, W4A16 on the exact CPU arithmetic or W4A4: wide_assist) CPU-assists prompt calls up to
    // kWideAssistMaxColumns (past it, assisted to 767 against gated on the 16-bit route, three rotated pairs each, every
    // one behind, 2026-11-05: pp640 -6.7 %, pp704 -8.8 %, pp767 -10.9 %). Its gated calls narrower than split_keep_columns plan the CPU split at
    // kSplitKeepRateShare of the team's rates (about "every narrow miss to the CPU") and keep the assisted calls'
    // link share of those experts, staged inside the call (ForwardExperts::split_keep_columns); wider ones plan at
    // split_rate_share and keep the wide share below split_wide_keep_below, else give the split's experts all to the
    // CPU. Design §19.3.50; -p N -n 1 from a warm state, two rotated runs a point, pairs within 0.5 % (2026-11-04):
    //   16-bit, assisted to 575 against gated from 257 (pure split at 10x): pp320 +21.7 %, pp384 +18.2 %, pp448
    //   +14.7 %, pp512 +9.0 %, pp575 +4.1 %. Gated, the kept share against the best pure split: pp768 651.5 against
    //   632.0 tok/s (1x; 0.3 / 0.5 / 0.7: 588.7 / 608.4 / 621.1; with 3,990 CPU experts at 0.7 against the kept form's
    //   4,091 the count is not the cause), pp1023 759.8 / 747.0 (1x), pp1536 994.1 / 981.4 (0.7), pp2048 1,237.0 /
    //   1,240.5 (0.5), pp3072 1,730.7 / 1,769.1 (0.3), pp4096 2,219.8 / 2,302.9 (0.3), pp8192 level (the walk).
    //   4-bit (--expert-a4-activations), assisted against gated from 257: pp384 +26 %, pp512 +21 %, pp575 +17 %; the
    //   kept share (77/256) against the best pure split: pp1023 789.6 / 781.4 (3x), pp1536 1,038.0 / 1,018.1 (1.5x),
    //   pp2048 1,295.8 / 1,277.0 (1x), pp3072 1,816.0 / 1,811.0 (1x), pp4096 2,340.9 / 2,349.5 (0.3).
    //   The wide share (51/256) kept in the pure split against none, the same binary: 16-bit pp2048 (0.5) +1.9 %,
    //   pp3072 (0.3) -0.5 %, pp4096 (0.3) +0.1 % (level); 4-bit pp4096 (0.3) +0.4 % (three pairs, every one ahead).
    // The other banks keep kSplitRateShare with the wide share kept (unmeasured); the GGUF and block-FP8 ones assist
    // to kWideAssistMaxColumns too (assist_max_columns), the other NVFP4 ones to kAssistMaxColumns.
    static constexpr int kWideAssistMaxColumns    = 575;
    // The 4-bit route (a4_bank: Dense8, or FP4-Local with --expert-a4-activations) with every expert in RAM (no SSD tier)
    // CPU-assists prompt calls to kA4AssistMaxColumns: its CPU team serves ~83K expert columns/s against the exact 16-bit
    // route's ~48K, so assisting 576-1,023-column calls beats gating them there, where on FP4-Local's 16-bit route
    // assisting to 1,023 lost 6-33 % (resumed and cold). RTX 5090 on PCIe 5.0 x8, INT8 KV, ABBA, four samples a width,
    // prefill against assisting to 575 (2026-11-24): Dense8 resumed 600-1,000 tokens 0.891-0.971x, cold 0.860-0.923x;
    // FP4-Local with --expert-a4-activations 0.848-0.930x; 300-575 and 1,100-1,500 level (0.993-1.012x). Assisting to
    // 1,535 lost at 1,500 tokens (1.033x). An SSD tier was not measured, so it keeps 575.
    static constexpr int kA4AssistMaxColumns      = 1023;
    static constexpr double kSplitKeepRateShare   = 10.0;
    static constexpr std::int32_t kSplitKeepA16Columns = 2048;
    static constexpr std::int32_t kSplitKeepA4Columns  = 4096;
    [[nodiscard]] bool wide_assist() const {
        const auto& bank       = *parameters_.layers.front().moe.bank;
        const bool nvfp4       = bank.planes.gate_up_format == QType::NVFP4_MUL;
        const bool exact_a16   = nvfp4 && bank.activation == ops::offloaded_moe::ExpertActivation::kA16 &&
                                 cpu_narrow_a16() == ops::offloaded_moe::NarrowA16::kExact;
        return exact_a16 || (nvfp4 && bank.activation == ops::offloaded_moe::ExpertActivation::kA4);
    }
    [[nodiscard]] bool a4_bank() const {
        return parameters_.layers.front().moe.bank->activation == ops::offloaded_moe::ExpertActivation::kA4;
    }
    // The GGUF (IQ3_S) banks assist prompt calls to kWideAssistMaxColumns and the block-FP8 ones every call the CPU
    // path takes (kMaxCpuCallColumns, 4,096), their link shares as they were (candidates XB-02; -p N -n 1 from the
    // artifact's warm state, rotated pairs). Assisted against streamed from 256 (2026-11-04): IQ3_S pp256 +18.8 %,
    // pp320 +23.2 %, pp384 +11.2 % and pp512 +8.2 % (five pairs each, one slower: the CPU team's bimodal state), pp448
    // +16.8 %, pp575 +7.8 %; the FP8 import pp256 +27.7 %, pp320 +27.1 %, pp384 +21.8 %, pp448 +20.1 %, pp512 +23.6 %,
    // pp575 +11.4 %. Past 575, assisted against streamed (2026-11-05): IQ3_S pp640 -7.2 % (one assisted run +7.5 %, two
    // -14 %, the bimodal state), pp704 +1.1 %, pp767 -0.3 %, pp896 +2.6 %, pp1023 +3.7 % (three pairs, mixed: it keeps
    // 575); the FP8 import pp640 +26.2 %, pp704 +23.2 %, pp767 +22.9 %, pp896 +20.1 %, pp1023 +17.5 %, pp1280 +14.7 %,
    // pp1536 +12.4 %, pp2048 +11.1 %, pp3072 +11.4 %, pp4096 +12.6 % (two pairs each, every one ahead). The NVFP4 banks
    // off FP4-Local's routes keep kAssistMaxColumns (unmeasured).
    [[nodiscard]] int assist_max_columns() const {
        const QType format = parameters_.layers.front().moe.bank->planes.gate_up_format;
        if (format == QType::FP8_E4M3FN_B128) { return ops::offloaded_moe::kMaxCpuCallColumns; }
        if (!tier_ && wide_assist() && a4_bank()) { return kA4AssistMaxColumns; }
        return wide_assist() || format != QType::NVFP4_MUL ? kWideAssistMaxColumns : kAssistMaxColumns;
    }
    [[nodiscard]] std::int32_t stream_min_columns() const { return assist_max_columns() + 1; }
    [[nodiscard]] std::int32_t split_keep_columns() const {
        if (!wide_assist() || assist_link_share().share == 0) { return 0; }
        return a4_bank() ? kSplitKeepA4Columns : kSplitKeepA16Columns;
    }
    // Gated calls from split_keep_columns up to this width keep the bank's wide link share of the split's experts
    // (wide_link_share: 51/256): on the NVFP4 banks FP4-Local's 16-bit route in its 0.5 range and every other at every
    // width (the split call's form from 2026-11-02 to 11-04, there by accident); the block-FP8 banks' decode share
    // stays out of their prompt split (never measured there).
    [[nodiscard]] std::int32_t split_wide_keep_below() const {
        if (parameters_.layers.front().moe.bank->planes.gate_up_format != QType::NVFP4_MUL) { return 0; }
        if (wide_assist() && !a4_bank()) { return kSplitRateShareA16MidTo; }
        return std::numeric_limits<std::int32_t>::max();
    }

    // At a boundary (no round's kernels in flight; `idle`: no request active): resizes the expert
    // cache to the control law's decision.
    void apply_vram_target(bool idle) {
        if (idle && kv_idle_due() &&
            std::all_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.phase == Phase::Free; })) {
            kv_busy(); // one attempt per idle period: blocks without host copies may still hold the top
            shrink_kv(true);
        } else if (kv_shrink_busy_ && !idle && kv_idle_due()) {
            // TEMPORARY (INFERNIX_TMP_KV_SHRINK_BUSY, candidates §8.3 CF-06): while requests decode, a pool
            // grown past its base with no admission or release for kKvIdleShrink gives back what other
            // conversations' idle blocks hold: their host-backed device copies (unpinned: no lane maps
            // them) are released and the free top returns to the expert frames. Once per idle period.
            kv_busy();
            shrink_kv(true);
        }
        if (!control_) { return; }
        const std::lock_guard<std::mutex> lock(vram_mutex_);
        const VramSnapshot reading = monitor_->latest();
        const auto d               = control_->decide(reading, pool_now_, frames_now_, vram_seconds(), idle);
        if (!d.grow && !d.shrink) { return; } // a grow may keep the count: an uneven pool evened at more bytes
        const std::uint32_t before = frames_now_;
        const auto resized         = residency_->resize(d.frames, device_.stream, *vram_, growth_limit());
        if (resized.spilled != 0) { control_->note_spill(reading, pool_now_); }
        frames_now_                = resized.frames;
        pool_now_                  = residency_->pool_bytes();
        const VramSnapshot after   = monitor_->refresh();
        diagnostic(std::string(d.shrink ? "free VRAM fell to " : "free VRAM rose to ") +
                   std::to_string(after.device_free >> 20) + " MiB: expert cache " + std::to_string(before) +
                   " -> " + std::to_string(frames_now_) + " frames" +
                   (resized.spilled != 0 ? " (a chunk placed in system memory was given back)"
                    : resized.short_of_room ? " (free memory went while it grew)" : ""), DiagnosticLevel::Info);
        if (resized.spilled != 0) {
            diagnostic("expert frames: the chunk read as placed in system memory: " + resized.spill_readings,
                       DiagnosticLevel::Debug);
        }
        if (d.shrink && frames_now_ * 4 < startup_frames_ && !low_frames_warned_) {
            diagnostic("another program holds VRAM: the expert cache is down to " + std::to_string(frames_now_) + " of " +
                       std::to_string(startup_frames_) +
                       " frames, so decode is slower until that memory is released", DiagnosticLevel::Warning);
            low_frames_warned_ = true;
        }
        if (frames_now_ * 4 >= startup_frames_) { low_frames_warned_ = false; }
    }

private:
    // Calls this narrow are CPU-served (design §16.2, prefix P0 step 3).
    static constexpr std::int32_t kServedCallColumns = 8;
    // Prefill calls up to this many columns run in the static workspace; wider ones in the wide arena.
    static constexpr std::int32_t kStaticWorkColumns = 512;
    // The grid a fitted prefill chunk lands on: --prefill-chunk's (serve_options), which also keeps the
    // reproducible route's chunk on the GDN grid (kGdnGrid).
    static constexpr std::int32_t kChunkFitGrid = 128;

    // A one-row call's lane as staged (for the residency's route predictor, INFERNIX_TMP_ROUTE_PROTECT).
    [[nodiscard]] std::span<const std::int32_t> staged_lane() const noexcept { return {host_lanes_.data(), 1}; }

    // Appends the round whose routes after_round is about to apply to the internal route trace
    // (ProgramOptions::route_trace); rows' lanes are `lanes`, else host_lanes_ as staged for the round.
    void trace_round(RouteTraceKind kind, std::int32_t rows, std::int32_t width, std::uint32_t tokens,
                     std::size_t budget, std::uint32_t position, std::span<const std::uint8_t> live = {},
                     std::span<const std::int32_t> lanes = {}, std::int32_t first_column = 0) {
        if (!trace_) { return; }
        // `first_column`: the round's first column of the route log (a pair call's tail).
        const std::int32_t* routes =
            residency_->route_host() + static_cast<std::size_t>(c_.moe.top_k) * static_cast<std::size_t>(first_column);
        trace_->append({.kind     = kind,
                        .rows     = static_cast<std::uint32_t>(rows),
                        .width    = static_cast<std::uint32_t>(width),
                        .tokens   = tokens,
                        .budget   = static_cast<std::uint32_t>(std::min<std::size_t>(budget, 0xFFFFFFFFU)),
                        .position = position,
                        .frames   = residency_->frames()},
                       lanes.empty() ? std::span<const std::int32_t>(host_lanes_.data(), static_cast<std::size_t>(rows))
                                     : lanes,
                       live, routes, residency_->route_stride());
    }

    // Reports the expert cache over the finished request (and since start) as an Engine diagnostic,
    // or on stderr without an observer.
    void report_cache(const Lane& lane) noexcept {
        try {
            const auto& at_admission = lane.cache_at_admission;
            const auto& s       = residency_->stats();
            const auto routed   = s.routed - at_admission.routed;
            const auto hits     = s.hits - at_admission.hits;
            const auto promoted = s.promotions - at_admission.promotions;
            const auto landed   = s.landed - at_admission.landed;
            const auto cpu      = cpu_service_ ? cpu_service_->served_experts() - lane.cpu_served_at_admission : 0;
            // The free memory the frames are sized against: past the OS budget (--vram-past-budget) the driver's own
            // reading is 0.
            std::size_t free_vram = 0, total_vram = 0;
            if (vram_) {
                free_vram = static_cast<std::size_t>(vram_->query().device_free);
            } else if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
                free_vram = 0;
            }
            // The process's RAM beside the plan (candidates §22 RAM comparison: the engines' totals were only derived).
            const HostMemorySnapshot ram = host_memory_snapshot();
            constexpr double kGiB        = 1024.0 * 1024.0 * 1024.0;
            char text[640];
            std::snprintf(text, sizeof(text),
                          "expert cache: %u frames; request %.1f%% of %llu routed experts hit, %llu promotions, "
                          "%llu landed, %llu misses CPU-served (the CPU team at %.2fx its measured rates' time); since "
                          "start %.1f%%; VRAM free %zu MiB; RAM: process %.1f GiB private, %.1f GiB resident, %.1f of "
                          "%.1f GiB free",
                          residency_->frames(), routed ? 100.0 * static_cast<double>(hits) / static_cast<double>(routed) : 0.0,
                          static_cast<unsigned long long>(routed), static_cast<unsigned long long>(promoted),
                          static_cast<unsigned long long>(landed),
                          static_cast<unsigned long long>(cpu), cpu_service_ ? cpu_service_->speed_ratio() : 1.0,
                          s.routed ? 100.0 * static_cast<double>(s.hits) / static_cast<double>(s.routed) : 0.0,
                          free_vram >> 20, static_cast<double>(ram.process_private) / kGiB,
                          static_cast<double>(ram.process_resident) / kGiB, static_cast<double>(ram.available_physical) / kGiB,
                          static_cast<double>(ram.total_physical) / kGiB);
            diagnostic(text, DiagnosticLevel::Debug);
            if (tier_) {
                // The tier's counters as of the last round boundary.
                const auto& t = tier_->stats();
                const auto& a = lane.tier_at_admission;
                const auto reads = t.demand_reads - a.demand_reads;
                std::snprintf(text, sizeof(text),
                              "SSD expert tier: request %llu expert reads (%.2f GiB, mean %.2f ms), %llu failed; %llu "
                              "read for the prefill stream (%.2f GiB); %llu "
                              "fetched (%llu from RAM slots, %llu copied from unpinned records); %llu served in place "
                              "from unpinned records; %llu admitted to RAM, %llu kept in free unpinned records, %llu demoted "
                              "from VRAM, %llu promoted from unpinned records",
                              static_cast<unsigned long long>(reads),
                              static_cast<double>(reads) * static_cast<double>(residency_->frame_bytes()) / (1ULL << 30),
                              reads ? 1e-6 * static_cast<double>(t.read_ns - a.read_ns) / static_cast<double>(reads) : 0.0,
                              static_cast<unsigned long long>(t.demand_failures - a.demand_failures),
                              static_cast<unsigned long long>(t.stream_reads - a.stream_reads),
                              static_cast<double>(t.stream_reads - a.stream_reads) *
                                  static_cast<double>(residency_->frame_bytes()) / (1ULL << 30),
                              static_cast<unsigned long long>(t.fetch_records - a.fetch_records),
                              static_cast<unsigned long long>(t.fetch_from_ram - a.fetch_from_ram),
                              static_cast<unsigned long long>(t.unpinned_copies - a.unpinned_copies),
                              static_cast<unsigned long long>(t.unpinned_served - a.unpinned_served),
                              static_cast<unsigned long long>(t.admitted - a.admitted),
                              static_cast<unsigned long long>(t.record_fills - a.record_fills),
                              static_cast<unsigned long long>(s.demotions - at_admission.demotions),
                              static_cast<unsigned long long>(s.unpinned_promotions - at_admission.unpinned_promotions));
                diagnostic(text, DiagnosticLevel::Debug);
                // Where the reads came from: the keys that left both tiers this request, by cause.
                const auto& l  = tier_->controller().losses();
                const auto& la = lane.losses_at_admission;
                std::snprintf(text, sizeof(text),
                              "SSD expert tier: request lost %llu experts to the SSD: %llu VRAM victims unpublished "
                              "(loans, shrinks, evicted loading), %llu without a demotion slot, %llu not worth one; %llu "
                              "RAM-only experts evicted",
                              static_cast<unsigned long long>((l.unpublished - la.unpublished) + (l.no_slot - la.no_slot) +
                                                              (l.unworthy - la.unworthy) +
                                                              (l.residents_evicted - la.residents_evicted)),
                              static_cast<unsigned long long>(l.unpublished - la.unpublished),
                              static_cast<unsigned long long>(l.no_slot - la.no_slot),
                              static_cast<unsigned long long>(l.unworthy - la.unworthy),
                              static_cast<unsigned long long>(l.residents_evicted - la.residents_evicted));
                diagnostic(text, DiagnosticLevel::Debug);
                std::snprintf(text, sizeof(text),
                              "SSD expert tier: request's loans and shrinks evicted %llu experts with a RAM copy and %llu "
                              "without; %llu shadows before the last loan, %zu now, %zu RAM-only; %llu refill reads failed "
                              "(copied over the link); %llu demotions copied over the link since start",
                              static_cast<unsigned long long>(s.loan_victims_kept - at_admission.loan_victims_kept),
                              static_cast<unsigned long long>(s.loan_victims_lost - at_admission.loan_victims_lost),
                              static_cast<unsigned long long>(s.shadows_at_loan), tier_->controller().shadow_count(),
                              tier_->controller().resident_count() - tier_->controller().shadow_count(),
                              static_cast<unsigned long long>(s.refill_fallbacks),
                              static_cast<unsigned long long>(s.d2h_demotions));
                diagnostic(text, DiagnosticLevel::Debug);
            }
        } catch (...) {}
    }

    // The workspace arena of a Program with `lanes` lanes: the forward at its widest call (a prefill
    // chunk or every lane's widest round), sampling, acceptance and the drafter.
    std::size_t workspace_capacity(std::int32_t lanes) const {
        return workspace_bytes(c_, options_, plan_, lanes, plan_.static_columns);
    }

    // Reports at startup what each lane of --max-concurrency takes from the expert cache, in frames
    // (design 19.3.5): its KV extent unless --kv-capacity fixes the pool; its recurrent, convolution
    // and QSA-tail state; its verification and drafter records (DFlash2: its context ring and round
    // feature columns); its logit columns and penalty counts; and its share of the workspace. Every
    // other allocation is independent of the lane count, so one more lane costs these frames.
    void report_lane_cost(std::int32_t lanes, std::uint64_t record_stride) noexcept {
        if (record_stride == 0) { return; } // resident experts: no expert cache, no frames to count
        try {
            const auto n         = static_cast<std::size_t>(lanes);
            const bool fixed_kv  = options_.kv_capacity_tokens != 0;
            const std::size_t kv = fixed_kv ? 0 : kv_span_.bytes / n;
            // The feature buffer's call region (one window) is shared; its round region is per lane.
            const std::size_t dflash_round =
                plan_.dflash2 ? 2ULL * plan_.dflash2_config->feature_width(c_.hidden_size) *
                                    static_cast<std::size_t>(plan_.dflash_round_columns)
                              : 0;
            const std::size_t state =
                (state_backing_.bytes + ple_backing_.bytes + tails_backing_.bytes + logits32_.bytes + logits16_.bytes +
                 token_counts_.bytes + records_backing_.bytes + ple_records_.bytes + qsa_records_.bytes +
                 mtp_residuals_.bytes + mtp_saved_.bytes + mtp_chain_.bytes + mtp_records_.bytes +
                 dflash_ring_backing_.bytes + dflash_round) /
                n;
            // The workspace grows with the lane count by its sampling, acceptance and drafter rows:
            // the mean step from one lane to this count, or the second lane's at one lane.
            const std::size_t wide   = workspace_capacity(lanes > 1 ? lanes : 2);
            const std::size_t narrow = workspace_capacity(1);
            const std::size_t workspace = wide > narrow ? (wide - narrow) / (lanes > 1 ? n - 1 : 1) : 0;
            const double lane_frames = static_cast<double>(kv + state + workspace) /
                                       static_cast<double>(std::max<std::uint64_t>(record_stride, 1));
            char kv_text[64];
            if (fixed_kv) {
                std::snprintf(kv_text, sizeof(kv_text), "KV in the fixed --kv-capacity pool");
            } else {
                std::snprintf(kv_text, sizeof(kv_text), "KV %zu MiB", kv >> 20);
            }
            char text[320];
            std::snprintf(text, sizeof(text),
                          "expert cache: %u frames of %.2f MiB at %d lane%s; each lane holds %.1f frames (%s; "
                          "recurrent state, records and workspace %zu MiB)",
                          residency_->frames(), static_cast<double>(record_stride) / 1048576.0, lanes,
                          lanes == 1 ? "" : "s", lane_frames, kv_text, (state + workspace) >> 20);
            diagnostic(text, DiagnosticLevel::Debug);
        } catch (...) {}
    }

    // Reports the finished request's n-gram row traffic (design 12.4). Every row is read on the host
    // before the call that consumes it is launched.
    void report_ngram(const Lane& lane) noexcept {
        try {
            const auto& n = lane.ngram;
            char text[192];
            std::snprintf(text, sizeof(text),
                          "n-gram rows: %llu requested, %.1f%% host-cache hits, %llu NVMe reads, %.1f ms of reads",
                          static_cast<unsigned long long>(n.rows),
                          n.rows ? 100.0 * static_cast<double>(n.hits) / static_cast<double>(n.rows) : 0.0,
                          static_cast<unsigned long long>(n.reads), static_cast<double>(n.read_ns) * 1e-6);
            std::string line = text;
            if (const auto& g = lane.gate; g.rounds > 0) {
                std::uint64_t waits[2] = {};
                CUDA_CHECK(cudaMemcpyAsync(waits, static_cast<const std::byte*>(gate_stats_.p) + kGateStatsBytes * lane_index(lane),
                                           sizeof(waits), cudaMemcpyDeviceToHost, device_.stream));
                device_.synchronize();
                std::snprintf(text, sizeof(text),
                              "; %llu gated rounds: %llu NVMe reads (%.1f ms) behind the gate, the GPU waited in %llu "
                              "(mean %.1f us)",
                              static_cast<unsigned long long>(g.rounds), static_cast<unsigned long long>(g.reads),
                              static_cast<double>(g.read_ns) * 1e-6, static_cast<unsigned long long>(waits[1]),
                              waits[1] ? static_cast<double>(waits[0]) * 1e-3 / static_cast<double>(waits[1]) : 0.0);
                line += text;
            }
            diagnostic(line, DiagnosticLevel::Debug);
        } catch (...) {}
    }

    std::uint32_t* gate_ready() const { return static_cast<std::uint32_t*>(gate_host_.data()); }

    // The n-gram gate of a decode or verification graph: the pinned rows behind the round's word.
    execution::NgramRowGate row_gate() const {
        auto* io_device = static_cast<std::byte*>(io_device_.p);
        return {.pinned_rows = host_io() + io_layout_.ngram,
                .ready       = gate_ready(),
                .expected    = reinterpret_cast<const std::uint32_t*>(io_device + io_layout_.gate),
                .wait_stats  = static_cast<std::uint64_t*>(gate_stats_.p),
                .wait_row    = reinterpret_cast<const std::int32_t*>(io_device + io_layout_.slots)};
    }

    std::uint32_t lane_index(const Lane& lane) const noexcept {
        return static_cast<std::uint32_t>(&lane - lanes_.data());
    }

    // Publishes a gated round's word if reading its rows fails: the rows are zeroed (the round's
    // results are discarded with the error), so the enqueued gate passes and the stream drains.
    struct GateRelease {
        ProgramImpl* owner = nullptr;
        std::uint32_t word = 0;
        std::size_t bytes  = 0;
        GateRelease(ProgramImpl* o, std::uint32_t w, std::size_t b) : owner(o), word(w), bytes(b) {}
        GateRelease(const GateRelease&)            = delete;
        GateRelease& operator=(const GateRelease&) = delete;
        ~GateRelease() {
            if (owner == nullptr) { return; }
            std::memset(owner->host_io() + owner->io_layout_.ngram, 0, bytes);
            publish_pinned_word(owner->gate_ready(), word);
        }
    };

    // A diagnostic (Info unless stated) for the Engine's observer, or stderr without one.
    void diagnostic(const std::string& text, DiagnosticLevel level = DiagnosticLevel::Info) const noexcept {
        try {
            if (options_.diagnostics.callback) {
                options_.diagnostics.callback(Diagnostic{.level = level, .message = text});
            } else {
                std::fprintf(stderr, "[engine] %s\n", text.c_str());
            }
        } catch (...) {}
    }

    // Times random 4 KiB reads of a volume that is read on use, as a prompt chunk's misses are read
    // (NgramVolume::probe_reads), and says when a long prompt would wait on them. A 128K-token prompt
    // read 1.27M blocks (about 10 a token, design §19.3.8 F9); at the 1.11M reads/s of a Samsung 990
    // PRO or an Optane P5800X that is about a second and prefill ran at the same speed on both, while
    // one thread's ~213K reads/s left 5.9 s exposed and prefill 19 % slower (F7). Below 200K reads/s a
    // 100K-token prompt waits 5 s or more. It never changes placement; the table stays where the
    // ledger put it.
    void probe_ngram_volume() const noexcept {
        constexpr double kSlowReadsPerSecond = 200000.0;
        constexpr double kReadsPerPromptToken = 10.0;
        if (options_.ngram_in_ram) {
            try {
                if (const std::string why = volume_.resident_lock_failure(); !why.empty()) {
                    diagnostic("the n-gram table is in RAM but the OS would not lock it there (" + why +
                                   "); it still serves rows, but under memory pressure the OS may page part of it out "
                                   "and long prompts slow down",
                               DiagnosticLevel::Warning);
                }
            } catch (...) {}
            return;
        }
        try {
            const NgramVolume::ReadProbe probe = volume_.probe_reads();
            if (probe.reads == 0) { return; }
            const double rate = probe.reads_per_second();
            // Seconds a 100K-token prompt spends reading rows at this rate.
            const double per_100k = 1e5 * kReadsPerPromptToken / rate;
            char text[480];
            if (rate >= kSlowReadsPerSecond) {
                std::snprintf(text, sizeof text,
                              "n-gram volume read probe: %.0f reads/s (%zu threads, %zu reads in flight each; %zu reads), "
                              "about %.1f s of reads per 100K prompt tokens",
                              rate, NgramVolume::kReadThreads, NgramVolume::kParallelInFlight, probe.reads, per_100k);
                diagnostic(text, DiagnosticLevel::Debug);
            } else {
                std::snprintf(text, sizeof text,
                              "n-gram volume reads are slow: %.0f reads/s (%zu reads; fast NVMe drives read over 1,000,000), "
                              "so a 100K-token prompt spends about %.0f s reading n-gram rows; keep the table in RAM with "
                              "--ngram-residency ram if the experts fit beside it, or move the volume to a faster drive",
                              rate, probe.reads, per_100k);
                diagnostic(text, DiagnosticLevel::Warning);
            }
        } catch (...) {}
    }

    // The io bytes a decode or verification round of `columns` columns reads: everything before
    // the n-gram rows (ids, positions, slots, table rows, logit columns) and its columns' rows.
    // Prefill and forced-token calls copy the whole layout (their MTP cells follow the rows).
    std::size_t io_prefix(std::int32_t columns) const {
        return io_layout_.ngram + static_cast<std::size_t>(columns) * hash_.heads() * ngram_table().row_bytes;
    }

    SequenceHandle handle(std::uint32_t lane) const noexcept {
        return ContractAccess::make_sequence(this, lane, lanes_[lane].epoch);
    }

    std::uint32_t lane_of(const SequenceHandle& sequence) const {
        const auto lane = ContractAccess::lane(sequence);
        if (ContractAccess::owner(sequence) != this || lane >= options_.max_concurrency ||
            lanes_[lane].phase == Phase::Free || lanes_[lane].epoch != ContractAccess::epoch(sequence)) {
            throw std::logic_error("Qwen4: stale or foreign sequence handle");
        }
        return lane;
    }

    static double vision_seconds_of(const Lane& lane) {
        if (lane.vision_timer) {
            if (const auto ms = lane.vision_timer->try_elapsed_ms()) { return *ms * 1e-3; }
        }
        return lane.vision_seconds;
    }

    GenerationTimings timings(const Lane& lane) const {
        GenerationTimings out;
        out.prefill_seconds      = static_cast<double>(lane.prefill_ns) * 1e-9;
        out.decode_seconds       = static_cast<double>(lane.decode_ns) * 1e-9;
        out.decode_share_seconds = static_cast<double>(lane.decode_share_ns) * 1e-9;
        out.vision_seconds       = vision_seconds_of(lane);
        return out;
    }

    // A round's commit is part of its execution: its host span joins its rows' decode time (the prefill's for the
    // prefill's first token), as decode() and the prefill calls charge theirs.
    void charge_commit(std::span<const SequenceHandle> rows, Clock::time_point start, bool decode_round) {
        const std::uint64_t ns = elapsed_ns(start);
        for (const auto& row : rows) {
            Lane& lane = lanes_[ContractAccess::lane(row)];
            if (decode_round) {
                lane.decode_ns += ns;
                lane.decode_share_ns += ns / rows.size();
            } else {
                lane.prefill_ns += ns;
            }
        }
    }

    void release(std::uint32_t index) noexcept {
        Lane& lane = lanes_[index];
        if (continuing_calls_ != 0) {
            // TEMPORARY (INFERNIX_TMP_CONTINUING_PROMPT, CF-01): the positive control of the arm.
            try {
                diagnostic("continuing prompts: " + std::to_string(continuing_calls_) +
                           " prefill calls left out of the expert cache's scores");
            } catch (...) {}
        }
        if (replay_clock_) {
            // TEMPORARY (INFERNIX_TMP_REPLAY_BENCH): the decode rounds' device time since startup, the
            // CPU waits inside it, and the residency's state (frozen once its warm rounds passed).
            try {
                replay_clock_->drain();
                unsigned long long wait_ns = 0;
                CUDA_CHECK(cudaMemcpy(&wait_ns, replay_wait_.p, sizeof(wait_ns), cudaMemcpyDeviceToHost));
                const double round_ms = replay_clock_->milliseconds(), wait_ms = static_cast<double>(wait_ns) * 1e-6;
                const auto rounds     = replay_clock_->rounds();
                diagnostic("replay bench: " + std::to_string(rounds) + " rounds, " + std::to_string(round_ms) +
                           " ms device time, " + std::to_string(wait_ms) + " ms CPU waits, " +
                           std::to_string(round_ms - wait_ms) + " ms less waits (" +
                           std::to_string(rounds != 0 ? (round_ms - wait_ms) / static_cast<double>(rounds) : 0.0) +
                           " ms a round); residency " + (residency_ && residency_->frozen() ? "frozen" : "not frozen"));
            } catch (...) {}
        }
        if (walk_.active && walk_.lane == index) { walk_abandon(); }
        if (stream_lease_.valid() && !prefilling_besides(index)) {
            try { return_stream_lease(); } catch (...) {}
        }
        if (!prefilling_besides(index)) {
            try { return_wide_work(); } catch (...) {}
        }
        prefix_release(lane);
        lane.pages.clear();
        lane.reservation.reset();
        lane.row = KVExecutionRowLease{};
        lane.history.clear();
        lane.history.shrink_to_fit();
        lane.rope = {};
        if (lane.vision) { vision_release(lane); }
        lane.proposer.reset();
        lane.readout.clear();
        lane.constraint.reset();
        lane.prompt.reset();
        lane.constraint_round.clear();
        lane.constraint_trace.clear();
        lane.ablation = {};
        lane.ablation_base.reset();
        try { set_lane_cut(index, false); } catch (...) {}
        lane.phase        = Phase::Free;
        lane.state_tokens = 0;
        lane.prefill_end  = 0;
        lane.replay       = false;
        lane.extent       = 0;
        ++revision_;
        kv_busy();
        try { shrink_kv(); } catch (...) {}
        // A cache a failure may have left wrong state in (prefix_withdraw could not tell its entries
        // apart) is emptied once no lane maps it.
        if (clear_prefix_on_release_ && prefix_ && !in_transaction() &&
            std::all_of(lanes_.begin(), lanes_.begin() + static_cast<std::ptrdiff_t>(options_.max_concurrency),
                        [](const Lane& other) { return other.phase == Phase::Free; })) {
            try { device_.synchronize(); } catch (...) {}
            prefix_->clear();
            prefix_withdrawal_       = {};
            clear_prefix_on_release_ = false;
        }
    }

    // Whether the elastic pool could grow to make `need` pages available (the quote's check).
    bool kv_growable(std::uint32_t need) const noexcept {
        return static_cast<std::uint64_t>(pool_->available_pages()) + kv_grow_pages() >= need;
    }

    // The pages one growth could add at most: grow_kv takes up to every frame, and none while frames
    // are lent, unless only leases hybrid_reclaim can return hold them (an estimate; grow_kv
    // decides).
    std::uint32_t kv_grow_pages() const noexcept {
        if (!kv_vmm_ || !residency_ || !residency_->elastic() || residency_->frames() == 0 ||
            (residency_->stats().lent_frames != 0 && !leases_returnable())) {
            return 0;
        }
        const std::uint32_t room = pool_->capacity_pages() - pool_->backed_pages();
        const std::uint64_t page_bytes =
            std::max<std::uint64_t>(1, kv_span_.bytes / std::max<std::uint32_t>(1, pool_->capacity_pages()));
        const std::uint64_t frame_room = static_cast<std::uint64_t>(residency_->frames()) * residency_->frame_bytes();
        const std::uint64_t slack      = residency_->pools() * ExpertResidency::kChunkBytes + 2 * kKvChunkBytes * plan_.pool.planes.size();
        const std::uint64_t usable     = frame_room > slack ? frame_room - slack : 0;
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(room, usable / page_bytes));
    }

    // Zeroes a slot's recurrent state, PLE convolution history, QSA tails (and exact-window tags) and
    // penalty counts.
    void reset_slot(std::uint32_t slot) {
        const cudaStream_t s = device_.stream;
        for (std::uint32_t l = 0; l < c_.gdn_layers; ++l) {
            Tensor conv      = gdn_->conv_slot(l, static_cast<std::int32_t>(slot));
            Tensor recurrent = gdn_->recurrent_slot(l, static_cast<std::int32_t>(slot));
            CUDA_CHECK(cudaMemsetAsync(conv.data, 0, conv.bytes(), s));
            CUDA_CHECK(cudaMemsetAsync(recurrent.data, 0, recurrent.bytes(), s));
        }
        const std::size_t ple_bytes = static_cast<std::size_t>(width_) * span_ * 2;
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(ple_backing_.p) + slot * ple_bytes, 0, ple_bytes, s));
        const auto lanes            = static_cast<std::size_t>(options_.max_concurrency);
        const std::size_t tail_bytes = static_cast<std::size_t>(di_) * (r_ - 1) * 2;
        for (std::uint32_t l = 0; l < c_.attention_layers + (mtp_ ? 1U : 0U); ++l) {
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(tails_backing_.p) + (l * lanes + slot) * tail_bytes, 0,
                                       tail_bytes, s));
            if (window_geometry_.present()) { // the window's tags: no earlier history's row is read
                const std::size_t tags = window_geometry_.lane_bytes(4);
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(window_backing_.p) +
                                               window_geometry_.plane_offset(l, 4) + slot * tags,
                                           0, tags, s));
            }
        }
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::int32_t*>(token_counts_.p) + slot * static_cast<std::size_t>(token_domain_),
                                   0, 4ULL * token_domain_, s));
    }

    std::byte* host_io() const { return static_cast<std::byte*>(io_host_.data()); }

    // `count` I32 words of the pinned io at byte offset `offset`.
    std::span<std::int32_t> io_words(std::size_t offset, std::size_t count) const {
        return {reinterpret_cast<std::int32_t*>(host_io() + offset), count};
    }

    // RoPE positions of `count` consecutive tokens of `lane` from `first`, as columns column ..
    // column + count - 1 of a call of `columns` columns over `batch` sequences, and the pooled-block
    // start of the lane's sequence b.
    void stage_call_rope(const Lane& lane, std::uint32_t first, std::int32_t count, std::int32_t columns,
                         std::int32_t column, std::int32_t batch, std::int32_t b) const {
        stage_rope(lane.rope, first, count, io_words(io_layout_.rope, 3ULL * columns), columns, column);
        stage_rope_value(block_start_rope(lane.rope, first, static_cast<std::uint32_t>(r_)),
                         io_words(io_layout_.block_rope, 3ULL * batch), batch, b);
    }

    // The n-gram rows of `count` positions starting at `begin`, from the tokens before them; the
    // traffic counts toward `lane`'s request.
    void stage_ngram(Lane& lane, const std::vector<std::int32_t>& history, std::int32_t begin, std::int32_t count,
                     std::size_t column) {
        ngram_window(history, begin, count);
        read_ngram(lane, count, column);
    }

    // window_ = the tokens of positions [begin - (n - 1), begin + count), EOS before the sequence.
    void ngram_window(const std::vector<std::int32_t>& history, std::int32_t begin, std::int32_t count) {
        const std::int32_t context = static_cast<std::int32_t>(c_.ple.ngram.ngram_size) - 1;
        window_.clear();
        for (std::int32_t p = begin - context; p < begin + count; ++p) {
            window_.push_back(p < 0 ? static_cast<std::int32_t>(c_.eos_token_id) : history[static_cast<std::size_t>(p)]);
        }
    }

    // Verification row b's token at position q: its history up to the anchor (position p), then its
    // drafts, padded past their extent with the last draft (the anchor without drafts).
    std::int32_t verify_token(const Lane& lane, std::size_t b, std::int32_t p, std::int32_t q) const {
        if (q < 0) { return static_cast<std::int32_t>(c_.eos_token_id); }
        if (q <= p) { return lane.history[static_cast<std::size_t>(q)]; }
        const auto& d = drafts_[b];
        const auto j  = static_cast<std::size_t>(q - p - 1);
        return j < d.size() ? d[j] : (d.empty() ? lane.history.back() : d.back());
    }

    // The n-gram rows of verification row b's columns [from, to) (W columns from position p).
    void stage_verify_ngram(Lane& lane, std::size_t b, std::int32_t p, std::int32_t W, std::int32_t from, std::int32_t to) {
        if (from >= to) { return; }
        const std::int32_t context = static_cast<std::int32_t>(c_.ple.ngram.ngram_size) - 1;
        window_.clear();
        for (std::int32_t q = p + from - context; q < p + to; ++q) { window_.push_back(verify_token(lane, b, p, q)); }
        read_ngram(lane, to - from, b * static_cast<std::size_t>(W) + static_cast<std::size_t>(from));
    }

    // Reads the rows of the `count` positions whose tokens (with their context) are in window_ into
    // io columns from `column`.
    void read_ngram(Lane& lane, std::int32_t count, std::size_t column) {
        read_ngram_to(lane, count, host_io() + io_layout_.ngram + column * hash_.heads() * ngram_table().row_bytes);
    }

    // As read_ngram, into `out` (count * heads rows).
    void read_ngram_to(Lane& lane, std::int32_t count, std::byte* out) {
        const nvtx::ScopedRange rows_range(nvtx::Name::PleRows, nvtx::Category::Control, static_cast<std::uint64_t>(count));
        const std::size_t heads = hash_.heads();
        row_ids_.resize(static_cast<std::size_t>(count) * heads);
        hash_.row_ids(window_, static_cast<std::size_t>(count), row_ids_.data());
        const std::size_t row_bytes = ngram_table().row_bytes;
        const NgramVolume::Counters before = volume_.counters();
        volume_.read_rows(row_ids_, std::span<std::byte>(out, static_cast<std::size_t>(count) * heads * row_bytes));
        const NgramVolume::Counters& after = volume_.counters();
        lane.ngram.rows += after.rows - before.rows;
        lane.ngram.hits += after.hits - before.hits;
        lane.ngram.reads += after.reads - before.reads;
        lane.ngram.read_ns += after.read_ns - before.read_ns;
    }

    // `rows`: also read the n-gram rows (a walk chunk whose rows were prefetched skips them).
    void stage_sequence(std::uint32_t lane, std::int32_t begin, std::int32_t width,
                        const std::vector<std::int32_t>& history, bool rows = true) {
        auto* ids       = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.ids);
        auto* positions = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
        auto* columns   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.columns);
        for (std::int32_t i = 0; i < width; ++i) {
            ids[i]       = history[static_cast<std::size_t>(begin + i)];
            positions[i] = begin + i;
        }
        columns[0] = width - 1;
        stage_call_rope(lanes_[lane], static_cast<std::uint32_t>(begin), width, width, 0, 1, 0);
        reinterpret_cast<std::int32_t*>(host_io() + io_layout_.slots)[0] = static_cast<std::int32_t>(lane);
        reinterpret_cast<std::int32_t*>(host_io() + io_layout_.rows)[0]  = static_cast<std::int32_t>(lane);
        if (rows) { stage_ngram(lanes_[lane], history, begin, width, 0); }
        host_lanes_[0] = static_cast<std::int32_t>(lane);
    }

    void stage_decode(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions) {
        auto* ids     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.ids);
        auto* pos     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
        auto* columns = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.columns);
        auto* slots   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.slots);
        auto* rows    = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.rows);
        for (std::size_t b = 0; b < lanes.size(); ++b) {
            Lane& lane       = lanes_[lanes[b]];
            ids[b]           = lane.history[static_cast<std::size_t>(positions[b])];
            pos[b]           = positions[b];
            columns[b]       = static_cast<std::int32_t>(b);
            slots[b]         = static_cast<std::int32_t>(lanes[b]);
            rows[b]          = static_cast<std::int32_t>(lanes[b]);
            host_lanes_[b]   = static_cast<std::int32_t>(lanes[b]);
            stage_call_rope(lane, static_cast<std::uint32_t>(positions[b]), 1, static_cast<std::int32_t>(lanes.size()),
                            static_cast<std::int32_t>(b), static_cast<std::int32_t>(lanes.size()), static_cast<std::int32_t>(b));
        }
    }

    // The n-gram rows of a plain decode round (column b: lane b's input token).
    void stage_decode_rows(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions) {
        for (std::size_t b = 0; b < lanes.size(); ++b) {
            Lane& lane = lanes_[lanes[b]];
            stage_ngram(lane, lane.history, positions[b], 1, b);
        }
    }

    // Whether every n-gram row of a plain decode round is in the host row cache.
    bool decode_rows_cached(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions) {
        const std::int32_t context = static_cast<std::int32_t>(c_.ple.ngram.ngram_size) - 1;
        for (std::size_t b = 0; b < lanes.size(); ++b) {
            const Lane& lane = lanes_[lanes[b]];
            window_.clear();
            for (std::int32_t p = positions[b] - context; p <= positions[b]; ++p) {
                window_.push_back(p < 0 ? static_cast<std::int32_t>(c_.eos_token_id) : lane.history[static_cast<std::size_t>(p)]);
            }
            row_ids_.resize(hash_.heads());
            hash_.row_ids(window_, 1, row_ids_.data());
            if (!volume_.cached(row_ids_)) { return false; }
        }
        return true;
    }

    std::uint32_t next_gate_word() {
        if (++gate_sequence_ == 0) { ++gate_sequence_; }
        const std::uint32_t word = gate_sequence_;
        *reinterpret_cast<std::uint32_t*>(host_io() + io_layout_.gate) = word;
        return word;
    }

    // ---- the commit gate (verification rounds) ----
    // A verification round's commit runs once the Engine has chosen each row's committed prefix. Launched by
    // commit() after the host had read the round's results, it restarted a drained stream: the count upload's and
    // the commit graph's launches (a first launch on an idle stream costs ~50 us of host time on WDDM) left the
    // GPU idle ~90-120 us a round. A graphed commit therefore reads its counts behind this gate, as its graph's first
    // node (upload_pinned_when, commit_body): the verification stages the round's word on the device with its
    // inputs. A DFlash2 round without MTP whose commit graph is instantiated launches that graph right after its
    // results, and the host waits for them on results_ready_ instead of the stream; commit() writes the counts and
    // publishes the word. Any other graphed commit publishes it before launching its graph. Until the word is
    // published the stream waits on this thread, so nothing may wait for the device meanwhile (read_behind_gate's
    // rule): every other entry point, discard and the failure paths first release it with no committed column,
    // which every commit kernel treats as a strict no-op for the row (a later commit() then commits as before).
    // Same bits. (The gate is in the graph rather than a kernel launched before it: under CUPTI graph tracing a
    // graph launch waits for the stream's earlier work, which a held kernel would never finish.)
    std::uint32_t* commit_gate_ready() const { return static_cast<std::uint32_t*>(commit_gate_host_.data()); }

    // MTP rounds keep the commit's launch after the results: launched ahead (the same bits, the same text) they
    // measured level, FP4-Local --spec mtp on the struct fixture 351.78 -> 351.90 tok/s, three rotated reps inside
    // their spread (candidates IN-04, 2026-11-04).
    bool commit_ahead(std::int32_t batch, std::int32_t W) {
        return !c_.lossless && dflash2_ && !mtp_ && !graph_set_.capturing && commit_graph(batch, W).executable.ready();
    }

    // A graphed verification's word, staged in spec_layout_.gate with its inputs.
    void stage_commit_gate(std::int32_t batch, std::int32_t W) {
        if (++commit_gate_sequence_ == 0) { ++commit_gate_sequence_; }
        commit_gate_ = {.staged = true, .pending = false, .word = commit_gate_sequence_, .batch = batch, .width = W};
        spec_host(spec_layout_.gate)[0] = static_cast<std::int32_t>(commit_gate_.word);
    }

    // Once the counts at spec_layout_.commit are written.
    void release_commit_gate() noexcept {
        publish_pinned_word(commit_gate_ready(), commit_gate_.word);
        commit_gate_.staged  = false;
        commit_gate_.pending = false;
    }

    void abandon_commit_gate() noexcept {
        if (!commit_gate_.pending) { return; }
        std::memset(spec_host(spec_layout_.commit), 0, 4ULL * static_cast<std::size_t>(commit_gate_.batch));
        release_commit_gate();
    }

    // Right after a gated launch: submits it, reads the rows (`read`, into the io's first `bytes` of
    // n-gram rows), releases the gate and counts the reads toward `lane` (the round's first row).
    // Until the word is published the GPU waits on this thread, so nothing may be queued before it:
    // a call that waits for the device deadlocks the round. A kernel's first launch is one, as the
    // driver loads its code then and, with the process past its OS budget, waits for the device
    // to do so (the sampler and acceptance kernels queued here before 2026-10-30: the gate trapped
    // after kPinnedGateTimeoutNs in 5 of 7 --vram-past-budget starts; since 2026-10-31 a gate past
    // its bound fails the round with kErrorRowGateTimeout and the context survives).
    void read_behind_gate(Lane& lane, std::uint32_t word, std::size_t bytes, const std::function<void()>& read) {
        GateRelease release_gate{this, word, bytes};
        device_.flush();
        const NgramVolume::Counters before = volume_.counters();
        read();
        const NgramVolume::Counters& after = volume_.counters();
        release_gate.owner = nullptr;
        publish_pinned_word(gate_ready(), word);
        ++lane.gate.rounds;
        lane.gate.reads += after.reads - before.reads;
        lane.gate.read_ns += after.read_ns - before.read_ns;
        if (after.read_ns - before.read_ns > kSlowGatedReadNs) {
            diagnostic("n-gram rows behind the gate took " + std::to_string((after.read_ns - before.read_ns) / 1000000) +
                           " ms (the GPU waited at layer 1)",
                       DiagnosticLevel::Warning);
        }
    }

    // Runs one eager Forward call over the staged inputs (prefill chunks, forced tokens); logits of
    // `logit_columns` columns land in logits32_. With `gate` the n-gram rows are not staged yet: the call
    // uploads the rest of the layout, and ple.layer's upload takes the rows once the gate's word is published.
    void run(std::int32_t batch, std::int32_t width, std::int32_t logit_columns,
             const execution::MtpChunk* chunk = nullptr, const execution::VisionInput* vision = nullptr,
             bool streamed = false, const execution::NgramRowGate* gate = nullptr) {
        const cudaStream_t s = device_.stream;
        // Read by the SMs, so it never queues on the copy engine behind expert promotions (W7).
        if (gate != nullptr) {
            upload_pinned(io_device_.p, io_host_.data(), io_layout_.ngram, s);
            upload_pinned(static_cast<std::byte*>(io_device_.p) + io_layout_.mtp_ids, host_io() + io_layout_.mtp_ids,
                          io_layout_.bytes - io_layout_.mtp_ids, s);
        } else {
            upload_pinned(io_device_.p, io_host_.data(), io_layout_.bytes, s);
        }
        if (cpu_service_) { cpu_service_->wake(); } // its first request comes within this call
        settle_round(); // a deferred update precedes the next forward
        residency_->before_round(s);
        // Declared first, so it outlives the stream's end and the route download; built after the stream begins.
        std::optional<WideWork> wide;
        // A call the CPU can share (design §19.3.12) gates the stream on each layer's routing.
        StreamSpan span(*this, streamed, streamed && split_policy_ && batch * width <= split_columns());
        // Its fallback allocation can fail the call (RecoverableExecutionError). The plan reads the split flag.
        wide.emplace(*this, batch * width, testing::WideSite::Call,
                     batch * width > plan_.static_columns ? planned_call(batch * width, chunk) : 0);
        forward_call(batch, width, logit_columns, nullptr, chunk, vision, gate, streamed);
        if (dflash2_) { dflash2_call_context(batch, width); }
        span.end();
        residency_->enqueue_route_download(s, batch * width);
    }

    // A prompt call enqueued while the call before it runs (prefill's overlap_next) gathers its token embeddings at
    // once on overlap_.embed_stream, beside that call. The table is in pinned host memory, so the gather is PCIe reads
    // (~1.3 ms for 4,096 columns, nsys 2026-12-06) that otherwise opened the call on its stream. It runs on
    // kEmbedBesideCtas CTAs at the least priority (ops::embedding_beside: the same bits), so the running call
    // keeps its SMs. An id outside the table leaves the call to embed in its stream, which reports it. Returns
    // whether the call takes the rows (forward_call, through embed_gathered_).
    bool gather_beside(const std::vector<std::int32_t>& history, std::int32_t begin, std::int32_t width) {
        const Weight& table = parameters_.token_embedding;
        if (embed_rows_.bytes == 0 || walk_.active || prompt_call_done_.ready() || table.qtype != QType::BF16_P12 ||
            table.layout != QuantLayout::P12Rows || width <= 0 ||
            4ULL * static_cast<std::size_t>(width) > embed_ids_host_.size() ||
            2ULL * c_.hidden_size * static_cast<std::size_t>(width) > embed_rows_.bytes) {
            return false;
        }
        const std::int32_t* ids = history.data() + begin;
        for (std::int32_t i = 0; i < width; ++i) {
            if (ids[i] < 0 || static_cast<std::int64_t>(ids[i]) >= static_cast<std::int64_t>(table.n)) { return false; }
        }
        embed_ready_.synchronize(); // the previous gather has read its ids (long done: it ran beside a call)
        std::memcpy(embed_ids_host_.data(), ids, 4ULL * static_cast<std::size_t>(width));
        embed_free_.wait(overlap_.embed_stream); // the call that took the previous rows has read them
        const Tensor ids_view(embed_ids_host_.data(), DType::I32, {width});
        Tensor rows(embed_rows_.p, DType::BF16, {dim(c_.hidden_size), width});
        ops::embedding_beside(ids_view, table, rows, overlap_.embed_stream, kEmbedBesideCtas);
        embed_ready_.record(overlap_.embed_stream);
        return true;
    }

    // run() for a streamed prefill call staged without its n-gram rows: a helper thread reads them into the io
    // layout and publishes the gate's word while this thread enqueues the call, so the GPU embeds and runs the
    // layers before ple.layer (its experts streaming) during the read, where it otherwise waited for the whole
    // read before the call's first kernel (FP4-Local pp16413 from a volume: 74 ms). The helper owns the row
    // scratch (window_, row_ids_), the n-gram volume and the lane's n-gram counters until it is joined; this
    // thread touches none of them meanwhile, and its own host waits (a split call's routing, the stream's
    // bounce) cannot block the helper's publish. A failed read publishes zero rows (the call's results are
    // discarded with its error). The same rows and the same arithmetic: no bit changes.
    // `rows`: the pinned image the rows are read into and the gated copy reads (the io image's rows, or
    // gate_rows_host_ for a call without the stream); `done`, when set, is recorded after the call is enqueued.
    void run_rows_behind(Lane& lane, std::int32_t begin, std::int32_t width, const execution::MtpChunk* chunk,
                         const execution::VisionInput* vision, bool streamed, std::byte* rows,
                         CudaCompletionEvent* done = nullptr) {
        const std::uint32_t word = next_gate_word();
        const execution::NgramRowGate gate{
            .pinned_rows = rows,
            .ready       = gate_ready(),
            .expected    = reinterpret_cast<const std::uint32_t*>(static_cast<std::byte*>(io_device_.p) + io_layout_.gate)};
        std::exception_ptr failed;
        std::thread reader([&, word] {
            try {
                const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                                   static_cast<std::uint64_t>(width));
                ngram_window(lane.history, begin, width);
                read_ngram_to(lane, width, rows);
            } catch (...) {
                failed = std::current_exception();
                std::memset(rows, 0, io_prefix(width) - io_layout_.ngram);
            }
            publish_pinned_word(gate_ready(), word);
        });
        try {
            run(1, width, 1, chunk, vision, streamed, &gate);
        } catch (...) {
            reader.join();
            if (done != nullptr) { done->record(device_.stream); }
            throw;
        }
        reader.join();
        if (done != nullptr) { done->record(device_.stream); }
        if (failed) { std::rethrow_exception(failed); }
    }

    // ---- prefill expert streaming (design §19.3.8 F2, F3) ----
    // Chunks of at least kStreamMinColumns route nearly every expert of a layer, so all of a layer's
    // non-resident experts are copied ahead; narrower chunks keep the MoE's staging. The ring holds
    // two halves of as many records as the layer with the most non-resident experts has when it is
    // lent (+ one frame for the slot tables), so no streamed layer leaves misses to staging; it is
    // lent by the expert cache for the prompt and returned when no lane is prefilling. Halves of
    // 384 records (a cold cache misses all 512 of a layer) were 9 % slower at pp4096 (design
    // §19.3.8, F2 ring size).
    static constexpr std::int32_t kStreamMinColumns = 256;
    static constexpr std::uint32_t kStreamHalfMin   = 16;

    // The call planner's costs: the fitted call costs, and the walk's spans as walk_span_end forms them.
    [[nodiscard]] prefix::CallCost call_cost() const {
        return prefix::CallCost{.model            = options_.prefix_cost,
                                .span_seconds     = options_.prefix_span_seconds,
                                .walk_min_columns = static_cast<std::uint32_t>(kStreamMinColumns),
                                .walk_max_tokens  = kWalkMaxTokens};
    }

    // Whether this chunk streams; lends the ring first when none is held. With `walk_bytes`, the
    // lease also holds a layer walk's area after the ring (stream_walk_bytes_; zero when the
    // lendable frames do not cover it): the experts its frames evict widen each half by their
    // per-layer share. A walk's first call (walk_span_end, which checks the span's width) may be
    // narrower than stream_min_columns. `walk_wide`: the walk's wide arena (its plan, with its MoE groups), when
    // it exceeds the prompts' pending one.
    bool stream_chunk(std::int32_t width, std::size_t walk_bytes = 0, std::size_t walk_wide = 0) {
        // A loop adapter streams nothing: the stream plans each stored layer once a chunk, and a loop visits the core's
        // layers once a pass (the walk does not run with a loop either).
        if (!expert_stream_ || (walk_bytes == 0 && width < stream_min_columns()) || residency_->frames() == 0 || c_.loops()) {
            return false;
        }
        if (!stream_lease_.valid()) {
            const std::int32_t* table = residency_->host_table();
            const std::uint32_t E     = c_.moe.experts;
            std::uint32_t most        = 0;
            for (std::uint32_t l = 0; l < c_.stored_layers(); ++l) {
                std::uint32_t absent = 0;
                for (std::uint32_t e = 0; e < E; ++e) { absent += table[static_cast<std::size_t>(l) * E + e] < 0 ? 1U : 0U; }
                most = std::max(most, absent);
            }
            // Three leases, each one contiguous run of one pool's frames (the pool with the most room
            // when it is taken): the wide arena whenever the plan has one (a prompt with a streamed
            // call runs wide calls), a walk's area when it fits, then the ring, whose slots hold the
            // largest record (plan_.record_stride) with one more slot's room for the slot tables.
            // The frames a lease takes evict experts of its pool's layers only: each layer's half
            // widens by the most any lease takes per layer of its pool.
            const std::uint64_t slot     = plan_.record_stride;
            const cudaStream_t writers[] = {expert_stream_->stream()};
            const auto per_layer         = [&](const ExpertResidency::FrameLease& lease) {
                const std::uint32_t layers = std::max(1U, residency_->lease_layers(lease));
                return (lease.count + layers - 1) / layers;
            };
            // The leases taken here go back on every way out but the last: one left loaned would keep the KV pool
            // from growing into the cache (leases_returnable) and the cache from resizing.
            ExpertResidency::LeaseHold wide, walk;
            if (const std::size_t wide_bytes = std::max(pending_wide_bytes(width), walk_wide); wide_bytes > 0) {
                if (wide_bytes + residency_->lend_pitch() > residency_->lendable_bytes()) { return false; }
                wide = ExpertResidency::LeaseHold(*residency_, residency_->lend(wide_bytes, device_.stream, writers),
                                                  device_.stream);
            }
            if (walk_bytes > 0 && walk_bytes + 2 * (kStreamHalfMin + 1) * slot <= residency_->lendable_bytes()) {
                walk = ExpertResidency::LeaseHold(*residency_, residency_->lend(walk_bytes, device_.stream, writers),
                                                  device_.stream);
            }
            const std::uint32_t widened = std::min(E, most + std::max(per_layer(wide.get()), per_layer(walk.get())));
            // The ring as wide as the room left allows (at most 2 * half + 1 slots).
            const auto room_slots    = static_cast<std::uint32_t>(residency_->lendable_bytes() / slot);
            std::uint32_t half = std::min(widened, room_slots > 1 ? (room_slots - 1) / 2 : 0U);
            // With every expert in RAM (no SSD tier), a gated call of at most 4,096 columns copies far fewer experts a
            // layer than the blind stream's half, which the lease's frames take from the expert cache: it takes a quarter
            // of that half below 2,048 columns and half of it up to 4,096, so the cache keeps those frames' experts.
            // RTX 5090, INT8 KV, a resumed turn, ABBA with four samples a width, prefill against the full half
            // (2026-11-24): Dense8 600-2,000 tokens 0.917-0.975x, 2,200-4,000 0.969-0.983x; FP4-Local 0.923-0.978x and
            // 0.958-0.978x; IQ3_S 600 1.023x (sample range 0.91-1.15), 1,000-4,000 0.950-0.981x; 5,000 level everywhere.
            // A quarter at 2,500 lost 8 % on FP4-Local and a half past 4,096 lost 4 % there (the run that chose the
            // widths), so wider calls keep the whole half. Dense8 with 32 GiB of expert RAM showed no gain (1.005x
            // summed, 0.977-1.018x a width within a wide spread), so an SSD tier keeps the whole half too.
            if (!tier_ && walk_bytes == 0 && split_policy_ && options_.prefill_cpu_split &&
                width <= std::min(split_columns(), ops::offloaded_moe::kMaxCpuCallColumns) && half >= kStreamHalfMin) {
                half = std::max<std::uint32_t>(kStreamHalfMin, width < 2048 ? half / 4 : half / 2);
            }
            if (half < kStreamHalfMin) {
                walk.give_back();
                wide.give_back();
                return false;
            }
            stream_lease_      = residency_->lend((2ULL * half + 1) * slot, device_.stream, writers);
            stream_wide_lease_ = wide.release();
            stream_walk_lease_ = walk.release();
            stream_ring_bytes_ = stream_lease_.memory.bytes;
            stream_wide_bytes_ = stream_wide_lease_.memory.bytes;
            stream_walk_bytes_ = stream_walk_lease_.memory.bytes;
            stream_at_lease_   = expert_stream_->stats();
            split_at_lease_    = forward_->split_stats();
            prefetched_at_lease_ = walk_prefetched_chunks_;
        }
        return true;
    }

    // The wide arena a scope gets beyond its plan: the lease's base need not be aligned as the plan's offsets are
    // (the builder aligns offsets, the arena addresses), which moves the arena's peak by less than its alignment.
    static constexpr std::size_t kWideSlack = 1ULL << 20;
    // The wide arena a call of `width` columns may need (candidates QG-01): the most of the forward's plans of the
    // scopes such a call runs in (a chunk-major call with its MTP cells, logits and the copy-ahead's guess wherever
    // the call is narrow enough to be gated; a layer walk's mixer steps, finish and a group of that one chunk; the
    // DFlash2 drafter's context call), with kWideSlack. The chunk fits, the prompts' pending lease and the
    // fallback allocation take it; a scope lends its own plan (WideWork). The lossless route keeps the formula.
    [[nodiscard]] std::size_t wide_need(std::int32_t width) const {
        if (!planner_) { return workspace_bytes(c_, options_, plan_, plan_.lanes, width); }
        const std::int32_t cells = mtp_ ? width + 1 : 0;
        const bool gate          = width <= std::max(ops::offloaded_moe::kMaxCpuCallColumns, split_columns());
        return std::max({planner_->plan_run({.columns = width, .mtp_cells = cells, .logits = true, .may_gate = gate}),
                         planner_->plan_walk_mixer(width), planner_->plan_walk_finish(width, cells, true),
                         planner_->plan_walk_moe(width), drafter_bytes()}) +
               kWideSlack;
    }
    // The wide arena the prefilling lanes' calls need from this call (`width` columns) on: the most of it and every
    // prefilling lane's remaining calls (the last two as one pair call where its tail is short enough to pair), so a
    // short prompt no longer evicts the experts of a whole chunk's arena (candidates BX-01: the arena holds
    // intermediates only, so no bit changes; against a whole chunk's arena, Dense8, MTP 3, warm cache, 2026-10-24, a
    // 1,024-token prompt then 128 tokens prefilled 1.038x and decoded 1.040x as fast, 6 of 6 pairs). A layer walk
    // adds its MoE groups' plan when it takes its lease (walk_span_end).
    [[nodiscard]] std::size_t pending_wide_bytes(std::int32_t width) const {
        if (wide_work_ == 0) { return wide_work_; }
        const auto need = [&](std::uint32_t columns) -> std::size_t {
            if (columns <= static_cast<std::uint32_t>(plan_.static_columns)) { return 0; }
            const std::size_t bytes = wide_need(static_cast<std::int32_t>(columns));
            return planner_ ? bytes : std::min(wide_work_, bytes);
        };
        std::size_t most = need(static_cast<std::uint32_t>(std::max(width, 0)));
        for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
            const Lane& lane = lanes_[i];
            if (lane.phase != Phase::Prefill) { continue; }
            // A call in flight has advanced next_call; its end is where the next call starts.
            std::uint32_t from = lane.next_call > 0 ? lane.calls[lane.next_call - 1] : lane.state_tokens;
            for (std::size_t k = lane.next_call; k < lane.calls.size(); ++k) {
                most = std::max(most, need(lane.calls[k] - from));
                // The pair call's chunks as pair_ready takes them (free cache resume only): a head and a tail of two or
                // more tokens each.
                const std::uint32_t tail = k + 2 == lane.calls.size() ? lane.calls[k + 1] - lane.calls[k] : 0;
                if (planner_ && options_.free_cache_resume && tail >= 2 && tail <= static_cast<std::uint32_t>(kPairTailColumns) &&
                    lane.calls[k] - from >= 2 &&
                    lane.calls[k + 1] - from > static_cast<std::uint32_t>(plan_.static_columns)) {
                    most = std::max(most, planned_pair(static_cast<std::int32_t>(lane.calls[k] - from),
                                                       static_cast<std::int32_t>(lane.calls[k + 1] - lane.calls[k])) +
                                              kWideSlack);
                }
                from = lane.calls[k];
            }
        }
        return most;
    }

    // The ring (the stream lease) and the walk's area (its own lease).
    DeviceSpan ring_span() const noexcept { return DeviceSpan{stream_lease_.memory.data, stream_ring_bytes_}; }
    std::byte* walk_area() const noexcept { return static_cast<std::byte*>(stream_walk_lease_.memory.data); }

    // ---- the wide workspace (design §19.3.7, VRAM item 1) ----
    // A call wider than the static arena's columns runs in the wide arena: the stream lease's part
    // when it has one, else frames lent for it alone, else (no lendable frames: the VRAM monitor
    // shrank the cache, or there are no frames) a temporary device allocation, with a warning. The
    // Forward keeps its arena reference; the arenas' contents are swapped for the call.
    class WideWork {
    public:
        // `site`: where the scope is entered, for the wide scopes a test records (testing::record_wide_scopes);
        // `planned`: the forward's plan of the scope (planned_call, planned_walk, planned_pair; 0 on the lossless
        // route, whose arena keeps the formula). The arena holds the plan and kWideSlack.
        WideWork(ProgramImpl& program, std::int32_t columns, testing::WideSite site, std::size_t planned)
            : program_(program) {
            if (columns > program.plan_.static_columns && program.wide_work_ > 0) {
                program.enter_wide(columns, site, planned);
                active_ = true;
            }
        }
        ~WideWork() {
            if (active_) { program_.leave_wide(); }
        }
        WideWork(const WideWork&)            = delete;
        WideWork& operator=(const WideWork&) = delete;

    private:
        ProgramImpl& program_;
        bool active_ = false;
    };

    // A call's expert stream (and its split flag), begun for a streamed call and ended on every way out of it: left
    // active after a failed call (an unreadable record, the wide workspace's allocation), the next streamed chunk
    // could never begin and the release would refuse. The call's success path ends it with end(), where the call's
    // order puts it: before the route download, while the wide workspace still lives.
    class StreamSpan {
    public:
        StreamSpan(ProgramImpl& program, bool streamed, bool split) : program_(program) {
            program.split_call_ = split;
            try {
                if (streamed) {
                    program.expert_stream_->begin(program.ring_span(), program.residency_->host_table(),
                                                  program.device_.stream, split);
                    active_                      = true;
                    program.tier_losses_at_span_ = program.tier_losses();
                }
            } catch (...) {
                end();
                throw;
            }
        }
        ~StreamSpan() { end(); }
        StreamSpan(const StreamSpan&)            = delete;
        StreamSpan& operator=(const StreamSpan&) = delete;
        void end() noexcept {
            if (active_) {
                active_ = false;
                program_.expert_stream_->end(program_.device_.stream);
            }
            program_.split_call_ = false;
        }

    private:
        ProgramImpl& program_;
        bool active_ = false;
    };

    // The expert cache's VRAM demand: what the fixed allocations, the graph executables' reserve and
    // the display headroom leave becomes frames of `frame_bytes`.
    VramDemand expert_frame_demand(std::uint64_t frame_bytes) const {
        VramDemand demand;
        demand.headroom    = options_.vram_headroom;
        demand.elastic     = residency_->elastic() && options_.vram_monitor;
        demand.graphs      = plan_.bytes.graph_bound;
        demand.frame_bytes = frame_bytes;
        demand.max_frames  = residency_->frame_limit();
        return demand;
    }

    // The widest prefill chunk of at most `limit` columns whose wide workspace `fits`: `limit` itself,
    // else the widest multiple of kChunkFitGrid below it, else the static arena's width. The workspace
    // grows with the chunk, so the widest fitting width is the fastest one the cache can lend: on IQ3_S at
    // one lane of 40,960 tokens, where 16,384 did not fit, the old halving's 8,192 prefilled a 32K prompt
    // at 7,692 tok/s against 7,792 at the fitted 13,440 (2026-10-31).
    template <typename Fits>
    [[nodiscard]] std::int32_t widest_fitting_chunk(std::int32_t limit, const Fits& fits) const {
        if (limit <= plan_.static_columns || fits(limit)) { return std::max(limit, plan_.static_columns); }
        for (std::int32_t chunk = (limit - 1) / kChunkFitGrid * kChunkFitGrid; chunk > plan_.static_columns;
             chunk -= kChunkFitGrid) {
            if (fits(chunk)) { return chunk; }
        }
        return plan_.static_columns;
    }

    // The expert frames the KV pool takes at most, grown from its base pages to its capacity (grow_kv:
    // the bytes it maps, and a chunk per pool over so the pools unmap that much); none when either
    // cannot resize.
    [[nodiscard]] std::uint32_t kv_growth_frames() const {
        if (!kv_vmm_ || !residency_->elastic()) { return 0; }
        const std::uint64_t added  = kv_mapped_bytes(plan_, pool_->capacity_pages()) - kv_mapped_bytes(plan_, plan_.kv_base_pages);
        const std::uint64_t stride = residency_->frame_bytes();
        return static_cast<std::uint32_t>((added + residency_->pools() * ExpertResidency::kChunkBytes + stride - 1) / stride);
    }

    // The widest chunk of at most `limit` columns whose wide workspace a cache lending `lends` holds
    // with a frame to spare.
    [[nodiscard]] std::int32_t chunk_lent_by(std::int32_t limit, const ExpertResidency::LendCapacity& lends) const {
        return widest_fitting_chunk(limit, [&](std::int32_t chunk) {
            return lends.pitch != 0 && (wide_need(chunk) + lends.pitch - 1) / lends.pitch < lends.frames;
        });
    }

    // A prefill chunk whose wide workspace the expert cache could not lend would allocate it for long
    // prompts, which fails on a full card after admission (a 65,536-token chunk on the SSD tier wanted
    // 27 GiB). Prefill then runs at the widest chunk the cache of `frames` frames lends; the buffers
    // planned for the wider chunk stay as they are. The cache shrinks as the KV pool grows
    // (kv_growth_frames), smallest at the pool's capacity. Without free cache resume (the reproducible
    // route; an Engine without prefix reuse, as infernix_bench's) the chunk never moves and is fitted
    // there; with it, to the cache now, cut at a prompt's calls as the pool grows (fit_calls_to_cache):
    // the chunk the full pool leaves cost a 32K prompt 3.0 % at 4 lanes of 262K on IQ3_S (5,120
    // against 8,192 tokens, 2026-10-31). Several prefill routes round with the call's width
    // (model-quality.md 6.7), so the reproducible route's chunk is fitted to the `nominal` frames
    // (nominal_snapshot) too, and the narrower chunk taken. A cache of several frame pools (a GGUF
    // import's record sizes) lends from one (ExpertResidency::lend_capacity). Returns the bytes the
    // cache lends for the chunk.
    std::uint64_t fit_wide_work_to_cache(std::uint32_t frames, std::uint32_t nominal) {
        if (wide_work_ == 0 || frames == 0) { return 0; }
        const std::uint32_t growth = kv_growth_frames();
        const auto now             = residency_->lend_capacity(frames);
        const auto smallest        = residency_->lend_capacity(frames - std::min(frames, growth));
        const auto nominal_lends   = residency_->lend_capacity(nominal - std::min(nominal, growth));
        smallest_chunk_            = chunk_lent_by(std::min(smallest_chunk_, chunk_), smallest);
        if (options_.reproducible) {
            nominal_chunk_  = chunk_lent_by(nominal_chunk_, nominal_lends);
            smallest_chunk_ = std::min(smallest_chunk_, nominal_chunk_);
        }
        chunk_     = options_.free_cache_resume ? chunk_lent_by(chunk_, now) : smallest_chunk_;
        wide_work_ = chunk_ > plan_.static_columns ? wide_need(chunk_) : 0;
        const bool nominal_binds = options_.reproducible && chunk_ == nominal_chunk_;
        const auto& lent         = options_.free_cache_resume ? now : nominal_binds ? nominal_lends : smallest;
        // Without free cache resume the chunk never moves, nor do a walk's MoE groups: their budget is what this
        // cache lends at its smallest (or nominal) beside a full span's walk area, the ring's least and a frame.
        if (!options_.free_cache_resume) { walk_budget_ = walk_room(lent.frames * lent.pitch); }
        return lent.frames * lent.pitch;
    }
    // What a walk's MoE groups may plan out of `lendable` bytes: a kWalkMoeColumns group's plan at most, beside a full
    // span's walk area, the ring's least and a frame to spare.
    [[nodiscard]] std::size_t walk_room(std::uint64_t lendable) const {
        if (!planner_ || residency_->frames() == 0) { return 0; }
        const std::uint64_t reserve = walk_bytes(kWalkMaxTokens, static_cast<std::size_t>(kWalkMaxTokens) /
                                                                     static_cast<std::size_t>(std::max(chunk_, 1)) + 2) +
                                      (2ULL * (kStreamHalfMin + 1) + 1) * plan_.record_stride +
                                      residency_->lend_pitch() + kWideSlack;
        return std::min<std::size_t>(planner_->plan_walk_moe(kWalkMoeColumns), lendable > reserve ? lendable - reserve : 0);
    }

    // The reproducible route's nominal launch (expert_offload::nominal_snapshot); without the launch's
    // figure (a Program built outside an Engine) the snapshot stands.
    [[nodiscard]] VramSnapshot nominal_snapshot(const VramSnapshot& s) const noexcept {
        return runtime::expert_offload::nominal_snapshot(s, options_.vram_in_use_before_load);
    }

    // A prompt's calls planned at a chunk the cache no longer lends: the KV pool grew since its binding
    // (its own pages; another lane's; a queued request's, for which hybrid_reclaim took the leases back
    // between calls, issue #24). Before a call lends its workspace, every prefilling lane's remaining
    // calls are planned again at the widest chunk the cache lends now (prefix::segment_ends, cut at
    // their exact taps), as is the chunk of later bindings (refit_chunk_for_binding raises it again).
    // Default route only, where calls may end anywhere.
    void fit_calls_to_cache() {
        if (!options_.free_cache_resume || !options_.expert_cache || wide_work_ == 0 || residency_->frames() == 0) { return; }
        if (stream_lease_.valid() || work_lease_.valid() || wide_fallback_.p != nullptr || wide_active_) { return; }
        const std::uint64_t pitch    = residency_->lend_pitch();
        const std::uint64_t lendable = residency_->lendable_bytes();
        const std::size_t need       = pending_wide_bytes(0);
        if (need == 0 || need + pitch <= lendable) { return; }
        const std::int32_t chunk = widest_fitting_chunk(chunk_, [&](std::int32_t width) {
            return wide_need(width) + pitch <= lendable;
        });
        diagnostic("prefill chunk " + std::to_string(chunk_) + " -> " + std::to_string(chunk) +
                       " for the prompts in progress: the expert cache can lend " + std::to_string(lendable >> 20) +
                       " MiB now",
                   DiagnosticLevel::Debug);
        chunk_     = chunk;
        wide_work_ = chunk_ > plan_.static_columns ? wide_need(chunk_) : 0;
        std::vector<std::uint32_t> cuts;
        for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
            Lane& lane = lanes_[i];
            if (lane.phase != Phase::Prefill || lane.next_call >= lane.calls.size()) { continue; }
            // A call in flight has advanced next_call; its end is where the next call starts.
            const std::uint32_t from = lane.next_call > 0 ? lane.calls[lane.next_call - 1] : lane.state_tokens;
            const std::uint32_t end  = lane.calls.back();
            cuts.clear();
            for (const runtime::prefix_cache::PlannedTap& tap : lane.prefix.taps) {
                if (tap.placement == runtime::prefix_cache::TapPlacement::Exact && tap.position > from && tap.position < end) {
                    cuts.push_back(tap.position);
                }
            }
            const auto ends = prefix::segment_ends(from, end, static_cast<std::uint32_t>(chunk_), cuts);
            lane.calls.resize(lane.next_call);
            lane.calls.insert(lane.calls.end(), ends.begin(), ends.end());
        }
    }

    // The expert cache can shrink after load (elastic KV growth, the VRAM monitor, a vision loan) until
    // it no longer lends a whole chunk's wide workspace, and then every later long prompt fails; or grow
    // back, so the loaded chunk fits again (review TK-02). A binding made while no lane prefills and
    // nothing is lent for prompts re-fits the chunk to what the cache can lend now, less `reserved`
    // bytes the binding itself will lend (its vision window), within the chunk fitted at load; with
    // nothing lendable prompts run at the static arena's width. Only where the call grid may move: the
    // reproducible route's taps, coalescing and resumes sit on the chunk grid (resume_grid), so its
    // chunk stays the loaded one.
    void refit_chunk_for_binding(std::uint64_t reserved) {
        if (loaded_chunk_ == 0) { loaded_chunk_ = chunk_; }
        if (!options_.free_cache_resume || !options_.expert_cache || loaded_chunk_ <= plan_.static_columns) { return; }
        if (stream_lease_.valid() || work_lease_.valid() || wide_fallback_.p != nullptr || wide_active_) { return; }
        for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
            if (lanes_[i].phase == Phase::Prefill) { return; }
        }
        const std::uint64_t pitch    = residency_->lend_pitch();
        const std::uint64_t lendable = residency_->lendable_bytes();
        const std::int32_t chunk     = widest_fitting_chunk(loaded_chunk_, [&](std::int32_t width) {
            return wide_need(width) + pitch + reserved <= lendable;
        });
        if (chunk == chunk_) { return; }
        diagnostic("prefill chunk " + std::to_string(chunk_) + " -> " + std::to_string(chunk) + ": the expert cache can lend " +
                       std::to_string(lendable >> 20) + " MiB now",
                   DiagnosticLevel::Debug);
        chunk_     = chunk;
        wide_work_ = chunk_ > plan_.static_columns ? wide_need(chunk_) : 0;
    }

    void enter_wide(std::int32_t columns, testing::WideSite site, std::size_t planned) {
        DeviceSpan span{};
        // This scope's need (its plan with kWideSlack; on the lossless route the formula's for its columns), and a
        // lease for the prefilling lanes' remaining calls (one too small for this scope is lent again).
        const std::size_t need =
            planner_ ? planned + kWideSlack
                     : (columns >= chunk_ ? wide_work_
                                          : std::min(wide_work_, workspace_bytes(c_, options_, plan_, plan_.lanes, columns)));
        if (stream_lease_.valid() && stream_wide_bytes_ >= need) {
            span = {stream_wide_lease_.memory.data, need};
        } else {
            if (work_lease_.valid() && work_lease_.memory.bytes < need) {
                residency_->give_back(work_lease_, device_.stream);
                work_lease_ = {};
            }
            if (wide_fallback_.p != nullptr && wide_fallback_.bytes < need) {
                device_.synchronize(); // the earlier calls' kernels may still read it
                wide_fallback_ = DeviceBuffer{};
            }
            if (!work_lease_.valid() && wide_fallback_.p == nullptr) {
                const std::size_t lend = std::max(need, pending_wide_bytes(columns));
                if (residency_->frames() > 0 && lend + residency_->lend_pitch() <= residency_->lendable_bytes()) {
                    const cudaStream_t writers[] = {device_.stream};
                    work_lease_ = residency_->lend(lend, device_.stream, writers);
                } else {
                    diagnostic("the prefill workspace could not be lent from the expert cache; " +
                                   std::to_string(lend >> 20) + " MiB are allocated for the prompt",
                               DiagnosticLevel::Warning);
                    // The cache shrank under VRAM pressure: a failed allocation fails this prompt's
                    // requests, not the Engine.
                    try {
                        wide_fallback_ = DeviceBuffer(lend);
                    } catch (const std::exception& error) {
                        throw runtime::RecoverableExecutionError(
                            "the prefill workspace (" + std::to_string(lend >> 20) +
                            " MiB) could neither be lent from the expert cache nor allocated (" + error.what() +
                            "); a smaller --prefill-chunk needs less");
                    }
                }
            }
            span = work_lease_.valid() ? DeviceSpan{work_lease_.memory.data, need} : DeviceSpan{wide_fallback_.p, need};
        }
        wide_arena_ = std::make_unique<WorkspaceArena>(span);
        std::swap(*work_, *wide_arena_);
        wide_active_ = true;
        wide_scope_  = testing::WideScope{.site = site, .columns = columns, .inner = columns, .planned = planned};
    }

    // ---- the wide workspace's plan (candidates QG-01) ----
    // What the forward's own allocation code needs of the wide arena in a scope (Forward::plan_run and its siblings),
    // with the DFlash2 drafter's context call where it runs inside the scope (DFlash2::workspace_bytes; its
    // materialize resets the arena); 0 on the lossless route. Recorded beside each scope's peak
    // (testing::WideScope::planned) while the loans keep their sizes.
    [[nodiscard]] std::size_t drafter_bytes() const {
        return dflash2_ ? execution::DFlash2::workspace_bytes(c_, *plan_.dflash2_config, plan_.lanes, plan_.dflash_k + 1,
                                                              dim(plan_.dflash2_config->window), options_.max_context,
                                                              plan_.neural_tree_paths != 0)
                        : 0;
    }
    // A chunk-major call (run()): its MTP chunk's cells, the logits of its last column, and the copy-ahead's guess
    // where the call is gated (split_call_).
    [[nodiscard]] std::size_t planned_call(std::int32_t columns, const execution::MtpChunk* chunk) const {
        if (!planner_) { return 0; }
        const std::int32_t cells = chunk != nullptr ? (chunk->prepend ? 1 : 0) + chunk->columns : 0;
        return std::max(planner_->plan_run({.columns = columns, .mtp_cells = cells, .logits = true, .may_gate = split_call_}),
                        drafter_bytes());
    }
    // The pair call (pair_step): run_split's head and tail, and the drafter's context calls inside its scope.
    [[nodiscard]] std::size_t planned_pair(std::int32_t head, std::int32_t tail) const {
        if (!planner_) { return 0; }
        return std::max(planner_->plan_split(head, tail), drafter_bytes());
    }
    // The layer walk's span (prefill_walk.cpp): its widest chunk's mixer steps and finish, and its widest MoE group.
    [[nodiscard]] std::size_t planned_walk() const;
    // The same plan for a span of chunks of these widths grouped as walk_groups groups them (`cells`: the MTP cells
    // its finish may write).
    [[nodiscard]] std::size_t planned_walk(std::span<const std::int32_t> widths,
                                           std::span<const std::pair<std::size_t, std::size_t>> groups,
                                           std::int32_t cells) const;
    // A layer walk's MoE groups (design §19.3.29): consecutive chunks of at least kStreamMinColumns while their
    // columns fit kWalkMoeColumns and the group's plan fits `budget`; a chunk too narrow to stream (the prompt's last,
    // walk_span_end) is a group of its own, so its router takes the chunk-major call's form (router-mma acts on calls
    // of kRouterMmaMinColumns or more). Groups of one chunk whatever their plan: the walk needs that much anyway.
    [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> walk_groups(std::span<const std::int32_t> widths,
                                                                               std::size_t budget) const;
    // The bytes a walk's MoE groups may plan: on the reproducible route a figure fixed when the chunk is fitted (the
    // nominal cache's, walk_budget_), so a request's groups depend on nothing but its calls; elsewhere the plan of a
    // kWalkMoeColumns group, as far as the expert cache can lend beside a frame to spare now.
    [[nodiscard]] std::size_t walk_budget() const;
    std::size_t walk_budget_ = 0; // the reproducible route's (fit_wide_work_to_cache)

    void leave_wide() noexcept {
        std::swap(*work_, *wide_arena_);
        wide_active_ = false;
        wide_scope_.given = wide_arena_->capacity();
        wide_scope_.peak  = wide_arena_->peak_used();
        try {
            testing::note_wide_scope(wide_scope_);
        } catch (...) {} // a test's record only
    }
    testing::WideScope wide_scope_; // the open wide scope (enter_wide .. leave_wide), for testing::note_wide_scope
    bool wide_active_ = false; // *work_ is the wide arena (enter_wide .. leave_wide)

    // After a prompt's last wide call is enqueued: the wide arena's own lease or allocation goes back
    // (the stream lease's part goes back with it).
    void return_wide_work() {
        if (work_lease_.valid()) { residency_->give_back(work_lease_, device_.stream); }
        work_lease_ = {};
        if (wide_fallback_.p != nullptr) {
            device_.synchronize();
            wide_fallback_ = DeviceBuffer{};
        }
    }

    // Returns the ring (after the last streamed chunk is enqueued: compute waited for every copy).
    void return_stream_lease() {
        if (!stream_lease_.valid() || walk_.active) { return; }
        const auto stream_ring_frames = stream_lease_.count;
        const auto stream_wide_frames = stream_wide_lease_.count;
        const auto stream_walk_frames = stream_walk_lease_.count;
        const auto frames             = stream_ring_frames + stream_wide_frames + stream_walk_frames;
        residency_->give_back(stream_lease_, device_.stream);
        residency_->give_back(stream_wide_lease_, device_.stream);
        residency_->give_back(stream_walk_lease_, device_.stream);
        stream_lease_         = {};
        stream_ring_bytes_    = 0;
        stream_wide_bytes_    = 0;
        stream_walk_bytes_    = 0;
        const auto& now       = expert_stream_->stats();
        const auto streamed   = now.streamed - stream_at_lease_.streamed;
        const auto copies     = now.copies - stream_at_lease_.copies;
        const auto split      = forward_->split_stats();
        char line[480];
        std::snprintf(line, sizeof(line),
                      "prefill expert stream: %llu experts (%.2f GiB, %llu read from the SSD) in %llu copies through "
                      "%u lent frames (wide arena %u, ring %u, walk %u); CPU split: %llu experts on the CPU, %llu "
                      "gated copies; n-gram rows of %llu walk chunks read during the previous span",
                      static_cast<unsigned long long>(streamed),
                      static_cast<double>(now.bytes - stream_at_lease_.bytes) / (1ULL << 30),
                      static_cast<unsigned long long>(now.ssd - stream_at_lease_.ssd),
                      static_cast<unsigned long long>(copies), frames, stream_wide_frames, stream_ring_frames,
                      stream_walk_frames,
                      static_cast<unsigned long long>(split.cpu_experts - split_at_lease_.cpu_experts),
                      static_cast<unsigned long long>(split.streamed_experts - split_at_lease_.streamed_experts),
                      static_cast<unsigned long long>(walk_prefetched_chunks_ - prefetched_at_lease_));
        diagnostic(line, DiagnosticLevel::Debug);
        // The copy-ahead (ExpertStream::plan_ahead): how well the guess served the gated layers.
        if (const auto ahead = now.ahead - stream_at_lease_.ahead; ahead > 0) {
            const auto heavy = now.heavy - stream_at_lease_.heavy;
            const auto used  = now.ahead_used - stream_at_lease_.ahead_used;
            const auto late  = now.late - stream_at_lease_.late;
            std::snprintf(line, sizeof(line),
                          "prefill copy-ahead: %llu experts ahead, %llu of them routed (precision %.3f); %llu of %llu heavy "
                          "experts ahead (recall %.3f); %llu copied after their layer's routing",
                          static_cast<unsigned long long>(ahead), static_cast<unsigned long long>(used),
                          static_cast<double>(used) / static_cast<double>(ahead),
                          static_cast<unsigned long long>(now.heavy_ahead - stream_at_lease_.heavy_ahead),
                          static_cast<unsigned long long>(heavy),
                          heavy > 0 ? static_cast<double>(now.heavy_ahead - stream_at_lease_.heavy_ahead) / static_cast<double>(heavy) : 0.0,
                          static_cast<unsigned long long>(late));
            diagnostic(line, DiagnosticLevel::Debug);
        }
    }

    // Whether a lane other than `index` is prefilling.
    [[nodiscard]] bool prefilling_besides(std::uint32_t index) const noexcept {
        for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
            if (i != index && lanes_[i].phase == Phase::Prefill) { return true; }
        }
        return false;
    }

    // One decode round of `batch` sequences: its inputs are staged at fixed device addresses and
    // every row is chosen on the device, so one CUDA graph per batch size serves every round. The
    // first round of a size captures it (replay; startup normally did, capture_graph_set) and
    // later rounds replay it.
    // `position`: the first sequence's (a one-column round's context, for the plain divisor). `graph`: the
    // round kind's graph for this batch (graphs_, or screened_graphs_ for a screened round).
    void update_mult_plan_skew() {
        if (mult_plans_ == nullptr || cpu_service_ == nullptr) { return; }
        // Zero-overhead closed-loop balance from CpuMissService::speed_ratio() (no-op under --reproducible).
        mult_plans_->update_from_cpu_speed(cpu_service_->speed_ratio());
    }

    struct DecodeGraph; // below, with the graphs
    void run_decode(std::int32_t batch, std::int32_t position, DecodeGraph& graph, bool screened) {
        const cudaStream_t s = device_.stream;
        if (one_column_divisor() != 0) { *reinterpret_cast<std::int32_t*>(host_io() + io_layout_.divisor) = plain_divisor(position); }
        upload_pinned(io_device_.p, io_host_.data(), io_layout_.ngram, s);
        if (cpu_service_) { cpu_service_->wake(); } // its first request comes within this round
        settle_round(); // a deferred update precedes the next forward
        update_mult_plan_skew();
        residency_->before_round(s, /*landing=*/true, /*walking=*/walk_.active);
        // The lossless route runs eagerly (its experts' pass reads job counts on the host).
        if (c_.lossless) {
            decode_graph_body(batch, screened);
        } else {
            replay(graph, [&] { decode_graph_body(batch, screened); });
        }
    }

    // screened-lm-head: whether a round of these rows and `columns` logit columns takes the screened head.
    // Every row must be greedy (only the argmax of its logits is read), without presence or frequency
    // penalties (they move rows that the screen ranked below its margin), a grammar or a token
    // constraint (masked or observed logits); and the round at most ops::kScreenedHeadMaxColumns wide.
    [[nodiscard]] bool screened_round(std::span<const std::uint32_t> lanes, std::int32_t columns) const {
        if (!screened_head_ || c_.lossless || columns > ops::kScreenedHeadMaxColumns) { return false; }
        for (std::size_t b = 0; b < lanes.size(); ++b) {
            const Lane& lane              = lanes_[lanes[b]];
            const ops::SamplingConfig& sc = lane.sampling;
            if (sc.temperature > 0.0F || sc.presence_penalty != 0.0F || sc.frequency_penalty != 0.0F ||
                lane.constraint != nullptr || (grammar_ != nullptr && grammar_->constrained(b))) {
                return false;
            }
        }
        return true;
    }

    struct DecodeGraph {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
    };

    // ---- the graphed rounds by shape: each round and the startup capture (capture_graph_set) take a
    // shape's graph slot and record its body through these, so both capture the same kernels ----
    DecodeGraph& decode_graph(std::int32_t batch, bool screened) {
        return (screened ? screened_graphs_ : graphs_)[static_cast<std::size_t>(batch - 1)];
    }
    // A decode round of `batch` rows (also the lossless route's eager round).
    void decode_graph_body(std::int32_t batch, bool screened) {
        const execution::NgramRowGate gate = row_gate();
        forward_call(batch, 1, batch, nullptr, nullptr, nullptr, &gate, false, /*decode_round=*/true, screened);
    }
    DecodeGraph& verify_graph(std::int32_t batch, std::int32_t W, bool screened) {
        return (screened ? screened_verify_graphs_ : verify_graphs_)[static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1)];
    }
    // A verification round's forward over batch x W columns.
    void verify_graph_body(std::int32_t batch, std::int32_t W, bool screened) {
        const execution::NgramRowGate gate  = row_gate();
        const execution::ForwardVerify view = verify_view(batch, W);
        forward_call(batch, W, batch * W, &view, nullptr, nullptr, &gate, false, /*decode_round=*/true, screened);
    }
    DecodeGraph& tree_graph(std::int32_t paths, std::int32_t W, bool screened) {
        return (screened ? screened_tree_graphs_ : tree_graphs_)[static_cast<std::size_t>(paths - 1) * max_width_ + (W - 1)];
    }
    // A tree round's forward (verify_paths): its paths as rows of W columns over the lane's slot. The records view
    // holds the R rows of W columns a layer within the one-row round's storage (promote_path_row re-lays the
    // accepted one).
    void tree_graph_body(std::int32_t paths, std::int32_t W, bool screened) {
        const execution::NgramRowGate gate = row_gate();
        execution::ForwardVerify view;
        view.gdn        = records_.narrowed(W, paths);
        view.ple_inputs = Tensor(ple_records_.p, DType::BF16, {width_, W, paths});
        view.qsa_keys   = Tensor(qsa_records_.p, DType::BF16, {di_, W, paths, dim(c_.attention_layers)});
        forward_call(paths, W, paths * W, &view, nullptr, nullptr, &gate, false, /*decode_round=*/true, screened);
    }
    // The tree shapes a round may take (verify_paths): paths 2..tree_paths, each W columns with paths x W within
    // the widest one-row round.
    [[nodiscard]] static std::uint32_t tree_shapes(std::int32_t tree_paths, std::int32_t max_width, bool screened) {
        std::uint32_t n = 0;
        for (std::int32_t R = 2; R <= tree_paths; ++R) {
            for (std::int32_t W = 2; R * W <= max_width; ++W) {
                n += screened && R * W <= ops::kScreenedHeadMaxColumns ? 2U : 1U;
            }
        }
        return n;
    }
    DecodeGraph& commit_graph(std::int32_t batch, std::int32_t W) {
        return commit_graphs_[static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1)];
    }
    // A verification round's commit (commit_verified): the GDN fold, the QSA tails and the PLE convolution
    // commit of each row's committed columns (and on DFlash2 without MTP the drafter's context), every row's
    // count and slot read on the device; `rows` (an eager commit) gives the fold its rows on the host instead.
    void commit_body(std::int32_t batch, std::int32_t W, std::span<const ops::GdnReplayFoldRow> rows = {}) {
        const cudaStream_t s = device_.stream;
        auto* io             = static_cast<std::byte*>(io_device_.p);
        // A graphed commit takes the counts behind the commit gate (CommitGate); an eager one has them uploaded.
        if (rows.empty()) {
            upload_pinned_when(spec_device(spec_layout_.commit), spec_host(spec_layout_.commit), (4ULL * batch + 15) / 16 * 16,
                               commit_gate_ready(), reinterpret_cast<const std::uint32_t*>(spec_device(spec_layout_.gate)),
                               nullptr, nullptr,
                               DeviceFault{.word  = static_cast<std::uint32_t*>(device_error_.data()),
                                           .value = execution::kErrorCommitGateTimeout},
                               s);
        }
        const Tensor commit_columns(spec_device(spec_layout_.commit), DType::I32, {batch});
        const Tensor slots(io + io_layout_.slots, DType::I32, {batch});
        const Tensor positions(io + io_layout_.positions, DType::I32, {W, batch});
        const auto layers = dim(c_.attention_layers);
        Tensor tails(tails_backing_.p, DType::BF16, {di_, r_ - 1, dim(options_.max_concurrency), layers});
        Tensor ple_states(ple_backing_.p, DType::BF16, {width_, span_, dim(options_.max_concurrency)});
        if (rows.empty()) {
            fold(W).execute_device(slots, commit_columns, batch, s);
        } else {
            fold(W).execute(rows, s);
        }
        ops::qsa_commit_tails(Tensor(qsa_records_.p, DType::BF16, {di_, W, batch, layers}), positions, commit_columns,
                              tails, slots, execution::qsa_geometry(c_), s);
        ops::ple_conv_commit(Tensor(ple_records_.p, DType::BF16, {width_, W, batch}), commit_columns, ple_states, slots, s);
        if (rows.empty() && dflash2_ && !mtp_) { drafter_->materialize(dflash2_context_call(batch, W)); }
    }
    DecodeGraph& mtp_catch_graph(std::int32_t batch, std::int32_t W) {
        return mtp_catch_graphs_[static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1)];
    }
    // The MTP drafter's catch-up over a round of batch x W columns (mtp_catch_up): its cells from the
    // round's residuals and the staged ids, and its index-key tails by each row's committed count.
    void mtp_catch_body(std::int32_t batch, std::int32_t W) {
        const cudaStream_t s = device_.stream;
        auto* io             = static_cast<std::byte*>(io_device_.p);
        const Tensor positions(io + io_layout_.positions, DType::I32, {W * batch});
        const Tensor slots(io + io_layout_.slots, DType::I32, {batch});
        forward_->run_mtp({.residuals        = Tensor(mtp_residuals_.p, DType::BF16, {width_, W * batch}),
                           .ids              = Tensor(mtp_device(mtp_io_.up_ids), DType::I32, {W * batch}),
                           .positions        = positions,
                           .rope_positions   = Tensor(io + io_layout_.rope, DType::I32, {W * batch, 3}),
                           .block_start_rope = Tensor(io + io_layout_.block_rope, DType::I32, {batch, 3}),
                           .slots            = slots,
                           .table_rows       = Tensor(io + io_layout_.rows, DType::I32, {batch}),
                           .batch            = batch,
                           .width            = W,
                           .kv_only          = true,
                           .key_records      = Tensor(mtp_records_.p, DType::BF16, {di_, W, batch})});
        Tensor tails(static_cast<std::byte*>(tails_backing_.p) +
                         static_cast<std::size_t>(c_.attention_layers) * di_ * (r_ - 1) * options_.max_concurrency * 2,
                     DType::BF16, {di_, r_ - 1, dim(options_.max_concurrency), 1});
        ops::qsa_commit_tails(Tensor(mtp_records_.p, DType::BF16, {di_, W, batch, 1}), positions.view({W, batch}),
                              Tensor(spec_device(spec_layout_.commit), DType::I32, {batch}), tails, slots,
                              execution::qsa_geometry(c_), s);
    }

    // Runs a fixed-address round: captured on its first use (the Ops' first-use setup is capture-safe:
    // function attributes, the TMA descriptors' relaxed-mode staging; design §19.3.34), then by replay.
    void replay(DecodeGraph& graph, const std::function<void()>& body) {
        const cudaStream_t s = device_.stream;
        if (graph.executable.ready()) {
            if (!graph_set_.capturing) { graph.executable.launch(s); }
            return;
        }
        prepare_graph(graph, [&] { graph.definition.capture(s, body); });
    }

    // replay for a chain of `steps` bodies whose body j > 0 runs only while the gate after body
    // j - 1 passes (DecodeGraphDefinition::capture_gated_chain).
    void replay_gated(DecodeGraph& graph, std::int32_t steps, const std::function<void(std::int32_t)>& body,
                      const std::function<void(std::int32_t, cudaGraphConditionalHandle)>& gate) {
        const cudaStream_t s = device_.stream;
        if (graph.executable.ready()) {
            if (!graph_set_.capturing) { graph.executable.launch(s); }
            return;
        }
        prepare_graph(graph, [&] { graph.definition.capture_gated_chain(s, steps, body, gate); });
    }

    // A graph's capture (`capture` records its body on the device stream) and instantiation, then its first
    // launch; while capture_graph_set captures the startup set, its upload instead (nothing runs: a graph
    // reads its inputs by address when it is launched).
    void prepare_graph(DecodeGraph& graph, const std::function<void()>& capture) {
        const cudaStream_t s = device_.stream;
        // A captured body bakes in whatever it reads by address: the arena *work_ points at and
        // the per-layer waits forward_call consumes. Neither may be a call's temporary.
        if (wide_active_ || !next_waits_[0].empty() || !next_waits_[1].empty()) {
            throw std::logic_error("Qwen4: a graph capture inside a wide call or with pending layer waits");
        }
        const std::size_t free_before = trace_ ? trace_free() : 0;
        capture();
        graph.executable.instantiate(graph.definition);
        if (graph_set_.capturing) {
            graph.executable.upload(s);
            ++graph_set_.captured;
        } else {
            graph.executable.launch(s);
            round_captured_ = true; // the cycle that holds it is not a round's (observe_round)
            if (graph_set_.at_startup) {
                diagnostic("CUDA graph " + graph_label(graph) +
                               " captured at its first use: the startup capture did not "
                               "include its shape",
                           DiagnosticLevel::Warning);
            }
        }
        if (trace_) { trace_graph(graph, free_before); }
    }

    // Candidates §23 NU-04 (program/graph_set.cpp): at the end of startup, every graph a round may replay (the
    // shapes decode() and commit() can reach) is captured, instantiated and uploaded without running, so no
    // request pays a capture. Same kernels as a first-use capture. The lossless route and scoring skip it.
    void capture_graph_set();
    // A graph slot's family and shape ("verify 1x5"), for the startup capture's lines.
    [[nodiscard]] std::string graph_label(const DecodeGraph& graph) const;

    // Device free bytes, and the route trace's record of a graph executable just instantiated
    // (its family and shape follow from the slot it occupies).
    static std::size_t trace_free() {
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        return free_bytes;
    }
    void trace_graph(const DecodeGraph& graph, std::size_t free_before) {
        RouteTraceGraph family = RouteTraceGraph::Decode;
        std::ptrdiff_t at      = route_trace_index(graphs_, &graph);
        std::ptrdiff_t stride  = 1;
        if (at < 0) { at = route_trace_index(screened_graphs_, &graph); }
        if (at < 0 && ((at = route_trace_index(verify_graphs_, &graph)) >= 0 ||
                       (at = route_trace_index(screened_verify_graphs_, &graph)) >= 0 ||
                       (at = route_trace_index(tree_graphs_, &graph)) >= 0 ||
                       (at = route_trace_index(screened_tree_graphs_, &graph)) >= 0)) {
            family = RouteTraceGraph::Verify;
            stride = max_width_;
        } else if (at < 0 && ((at = route_trace_index(mtp_draft_graphs_, &graph)) >= 0 ||
                              (at = route_trace_index(mtp_sampled_graphs_, &graph)) >= 0 ||
                              (at = route_trace_index(mtp_gated_graphs_, &graph)) >= 0)) {
            family = RouteTraceGraph::MtpDraft;
            stride = mtp_k_;
        } else if (at < 0 && (at = route_trace_index(mtp_catch_graphs_, &graph)) >= 0) {
            family = RouteTraceGraph::MtpCatchUp;
            stride = max_width_;
        } else if (at < 0 && (at = route_trace_index(dflash_propose_graphs_, &graph)) >= 0) {
            family = RouteTraceGraph::DFlashPropose;
        } else if (at < 0 && (at = route_trace_index(dflash_context_graphs_, &graph)) >= 0) {
            family = RouteTraceGraph::DFlashCatchUp;
            stride = max_width_;
        }
        if (at < 0) { return; }
        trace_->graph(family, static_cast<std::uint32_t>(at / stride + 1), static_cast<std::uint32_t>(at % stride + 1),
                      free_before, trace_free());
    }

    // A call whose MoE layers may publish fetch requests runs inside an open tier round: the read
    // agent answers them only then, and a closed round would read as a silent host after a second
    // per layer. The startup capture (capture_graph_set) enqueues nothing, so it needs no round.
    void require_tier_round() const {
        if (fetch_channel_ && !graph_set_.capturing && !tier_->round_open()) {
            throw std::logic_error("Qwen4: a call reading SSD-only experts was enqueued outside the tier's round");
        }
    }

    void forward_call(std::int32_t batch, std::int32_t width, std::int32_t logit_columns,
                      const execution::ForwardVerify* verify = nullptr, const execution::MtpChunk* chunk = nullptr,
                      const execution::VisionInput* vision = nullptr, const execution::NgramRowGate* gate = nullptr,
                      bool streamed = false, bool decode_round = false, bool screened_head = false) {
        require_tier_round();
        execution::ForwardBatch fb = io_batch(static_cast<std::byte*>(io_device_.p), batch, width, logit_columns);
        if (embed_gathered_) {
            // A prompt call's embeddings gathered beside the call before it (gather_beside, the same columns).
            embed_gathered_ = false;
            if (batch != 1 || decode_round || verify != nullptr) {
                throw std::logic_error("Qwen4: gathered embeddings reached a call that is not their prompt call");
            }
            embed_ready_.wait(device_.stream);
            fb.embedded          = Tensor(embed_rows_.p, DType::BF16, {dim(c_.hidden_size), width});
            fb.embedded_consumed = &embed_free_;
        }
        fb.decode_round  = decode_round;
        fb.screened_head = screened_head;
        fb.ngram_gate    = gate;
        fb.verify        = verify;
        fb.mtp_chunk     = chunk;
        fb.layer_waits   = next_waits_;
        next_waits_      = {};
        fb.vision        = vision;
        fb.stream        = streamed;
        fb.stream_whole  = streamed && tier_losses() == tier_losses_at_span_;
        fb.split         = streamed && split_call_;
        if (batch == 1 && !decode_round && verify == nullptr) { ablation_arm(fb); } // --dynamic-ablation's probe
        // Decode and verification rounds export their final residuals for the MTP catch-up.
        const std::int32_t cols = batch * width;
        if (mtp_ && chunk == nullptr) { fb.residual_out = Tensor(mtp_residuals_.p, DType::BF16, {width_, cols}); }
        // DFlash2's target features: every column of a decode or verification round, a prefill call's
        // or forced tokens' last window (the ring keeps no earlier position).
        if (dflash2_) {
            const auto [column, n] = decode_round ? std::pair<std::int32_t, std::int32_t>{0, cols} : dflash_call_region(cols);
            fb.draft_features      = dflash_feature_columns(column, n);
        }
        // A scored prompt's calls keep their final residuals for the LM head (causal_score).
        if (scoring_) {
            fb.residual_out = score_residuals(score_column_, cols);
            set_hidden_capture(fb, score_column_, cols);
        }
        // YC-01: a prefill chunk's or forced tokens' final residuals are read only at the logit column (the last) when
        // no MTP cells or residual export take them, so the last layer's MoE runs over its trailing columns alone.
        fb.trim_last_layer = trims_last_layer() && verify == nullptr && !decode_round && batch == 1 &&
                             logit_columns == 1 && chunk == nullptr && fb.residual_out.data == nullptr;
        // Lossless generation runs the cache form, bounded by the call's largest position (the staged io).
        if (c_.lossless && !options_.causal_scoring) {
            const auto* positions = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions);
            fb.lossless_keys      = *std::max_element(positions, positions + cols) + 1;
        }
        // An eager call (prefill chunk, forced tokens) bounds its columns' contexts by the staged positions, which
        // sizes the QSA selection's score rows. Decode and verification rounds are graph calls whose replays stage new
        // positions, so they keep the max_context bound.
        if (!decode_round && verify == nullptr) {
            const auto* positions = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions);
            fb.context_bound      = *std::max_element(positions, positions + cols) + 1;
        }
        Tensor logits = head_logits(logit_columns);
        forward_->run(fb, logits);
        round_logits(logit_columns, device_.stream);
    }

    // YC-01's trim of the last layer (ForwardBatch::trim_last_layer) where a call's final residuals are read only for
    // its logits: not with MTP (its cells read every column) or a scored prompt (it exports them).
    [[nodiscard]] bool trims_last_layer() const noexcept { return !mtp_ && !scoring_; }

    // The head's logits of `columns` columns as the Forward writes them: FP32 (logits32_), or with BF16 logits on
    // the lossless route BF16 (logits16_, each exact sum correctly rounded).
    Tensor head_logits(std::int32_t columns) {
        require_logit_columns(columns);
        if (options_.bf16_logits && c_.lossless) { return Tensor(logits16_.p, DType::BF16, {vocab_, columns}); }
        return Tensor(logits32_.p, DType::FP32, {vocab_, columns});
    }
    // The logits the sampler, verification, constraints and the prompt readout read, `columns` columns: FP32, or
    // BF16 (ProgramOptions::bf16_logits).
    Tensor read_logits(std::int32_t columns) {
        require_logit_columns(columns);
        if (options_.bf16_logits) { return Tensor(logits16_.p, DType::BF16, {vocab_, columns}); }
        return Tensor(logits32_.p, DType::FP32, {vocab_, columns});
    }
    // The logits hold the widest round's columns (plan_device): a round past it is a policy error.
    void require_logit_columns(std::int32_t columns) const {
        if (columns < 1 || columns > plan_.round_columns) {
            throw std::logic_error("Qwen4: " + std::to_string(columns) + " logit columns exceed the plan's " +
                                   std::to_string(plan_.round_columns));
        }
    }
    // BF16 logits off the lossless route: the head's FP32 sums of `columns` columns rounded once to BF16.
    void round_logits(std::int32_t columns, cudaStream_t s) {
        if (!options_.bf16_logits || c_.lossless || columns == 0) { return; }
        const Tensor wide(logits32_.p, DType::FP32, {vocab_, columns});
        Tensor narrow(logits16_.p, DType::BF16, {vocab_, columns});
        ops::cast_fp32_to_bf16(wide, narrow, s);
    }

    // A call's inputs as the Forward reads them from a staged io image at `base` (the io, or one
    // chunk's copy in a layer walk's area).
    execution::ForwardBatch io_batch(std::byte* base, std::int32_t batch, std::int32_t width,
                                     std::int32_t logit_columns) const {
        const std::int32_t cols = batch * width;
        execution::ForwardBatch fb;
        fb.ids           = Tensor(base + io_layout_.ids, DType::I32, {cols});
        fb.positions     = Tensor(base + io_layout_.positions, DType::I32, {cols});
        fb.rope_positions   = Tensor(base + io_layout_.rope, DType::I32, {cols, 3});
        fb.block_start_rope = Tensor(base + io_layout_.block_rope, DType::I32, {batch, 3});
        fb.slots         = Tensor(base + io_layout_.slots, DType::I32, {batch});
        fb.table_rows    = Tensor(base + io_layout_.rows, DType::I32, {batch});
        fb.logit_columns = Tensor(base + io_layout_.columns, DType::I32, {logit_columns});
        fb.ngram_rows    = Tensor(base + io_layout_.ngram, DType::U8,
                                  {dim(ngram_table().row_bytes), dim(hash_.heads()), cols});
        fb.ngram_format  = ngram_table().format;
        if (ngram_scale_.p != nullptr) {
            fb.ngram_scale = Tensor(ngram_scale_.p, ngram_table().nvfp4_scale ? DType::FP32 : DType::BF16, {1});
        }
        fb.host_slots      = std::span<const std::int32_t>(host_lanes_.data(), static_cast<std::size_t>(batch));
        fb.host_table_rows = fb.host_slots;
        fb.batch           = batch;
        fb.width           = width;
        return fb;
    }

    // ---------------------------------------------------------------- speculative verification
    void allocate_verification(std::int32_t lanes, std::uint64_t& allocated) {
        allocate(records_backing_, plan_.records_bytes, allocated);
        records_ = GdnReplayRecords(DeviceSpan{records_backing_.p, records_backing_.bytes}, plan_.records);
        allocate(ple_records_, plan_.ple_records, allocated);
        allocate(qsa_records_, plan_.qsa_records, allocated);
        folds_.resize(static_cast<std::size_t>(max_width_) + 1);
        verify_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
        commit_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
        if (screened_head_) { screened_verify_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_); }
        if (plan_.tree_paths >= 2 && options_.resident_experts) {
            tree_graphs_.resize(static_cast<std::size_t>(plan_.tree_paths) * max_width_);
            if (screened_head_) { screened_tree_graphs_.resize(tree_graphs_.size()); }
        }
        const std::size_t cells = static_cast<std::size_t>(lanes) * max_width_;
        spec_layout_ = plan_.spec;
        allocate(spec_device_, 4ULL * spec_layout_.words, allocated);
        spec_host_ = PinnedHostBuffer(4ULL * spec_layout_.words);
        pending_tokens_.assign(cells, 0);
        live_.assign(cells, 0);
        proposer_tokens_ = std::bit_ceil(std::max<std::size_t>(64, options_.max_context + 64ULL));
    }

    std::int32_t* spec_host(std::size_t offset) const { return static_cast<std::int32_t*>(spec_host_.data()) + offset; }
    std::int32_t* spec_device(std::size_t offset) const { return static_cast<std::int32_t*>(spec_device_.p) + offset; }

    // The records hold the widest verification's rows and columns (plan_device).
    execution::ForwardVerify verify_view(std::int32_t batch, std::int32_t width) const {
        if (batch < 1 || batch > plan_.verify_rows || width > max_width_ ||
            static_cast<std::int64_t>(batch) * width > plan_.verify_columns) {
            throw std::logic_error("Qwen4: a verification of " + std::to_string(batch) + " x " +
                                   std::to_string(width) + " columns exceeds the plan's records");
        }
        execution::ForwardVerify v;
        v.gdn        = records_.narrowed(width, records_.spec.record_capacity);
        v.ple_inputs = Tensor(ple_records_.p, DType::BF16, {width_, width, batch});
        v.qsa_keys   = Tensor(qsa_records_.p, DType::BF16, {di_, width, batch, dim(c_.attention_layers)});
        return v;
    }

    const ops::GdnReplayFoldPlan& fold(std::int32_t width) {
        auto& plan = folds_.at(static_cast<std::size_t>(width));
        if (!plan) { plan.emplace(records_.narrowed(width, records_.spec.record_capacity), gdn_->all_layers_view()); }
        return *plan;
    }

    // One verification round: every row's anchor and drafts (rows with fewer drafts are padded with
    // filler drafts past their extent), one forward over batch x width columns that leaves all
    // recurrent state in place, then on-device acceptance. The pending batch licenses each row's
    // accepted drafts and its correction or bonus token; commit folds the accepted prefix in.
    //
    // The n-gram rows not yet staged (`staged[b]` columns of row b are) are read on the host after
    // the launch, while the GPU embeds and runs layer 0, and released to the round's gate before
    // ple_embed (design §12.3, n-gram S2). A round that captures or warms its graph reads them
    // first and releases the gate before the launch. Every call that writes the landing area
    // ends in a stream sync before the next round stages, so a gate never reads it across calls.
    PendingBatch verify(std::span<const SequenceHandle> sequences, std::span<const std::uint32_t> lanes,
                        std::span<const std::int32_t> positions, std::int32_t width,
                        std::span<const std::int32_t> staged, Clock::time_point start) {
        const cudaStream_t s = device_.stream;
        const auto batch     = static_cast<std::int32_t>(lanes.size());
        const std::int32_t W = width, K = width - 1;
        auto* ids     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.ids);
        auto* pos     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
        auto* columns = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.columns);
        auto* slots   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.slots);
        auto* rows    = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.rows);
        for (std::int32_t b = 0; b < batch; ++b) {
            Lane& lane = lanes_[lanes[b]];
            const auto n = static_cast<std::int32_t>(drafts_[b].size());
            const std::int32_t p = positions[b];
            for (std::int32_t j = 0; j < W; ++j) {
                ids[b * W + j]     = verify_token(lane, static_cast<std::size_t>(b), p, p + j);
                pos[b * W + j]     = p + j;
                columns[b * W + j] = b * W + j;
            }
            for (std::int32_t j = 0; j < K; ++j) { spec_host(spec_layout_.drafts)[b * K + j] = ids[b * W + j + 1]; }
            slots[b]       = static_cast<std::int32_t>(lanes[b]);
            rows[b]        = static_cast<std::int32_t>(lanes[b]);
            host_lanes_[b] = static_cast<std::int32_t>(lanes[b]);
            stage_call_rope(lane, static_cast<std::uint32_t>(p), W, batch * W, b * W, batch, b);
            spec_host(spec_layout_.extents)[b] = n;
            spec_host(spec_layout_.lengths)[b] = p;
            spec_host(spec_layout_.anchors)[b] = lane.history.back();
        }
        const auto read_rows = [&] {
            for (std::int32_t b = 0; b < batch; ++b) {
                stage_verify_ngram(lanes_[lanes[b]], static_cast<std::size_t>(b), positions[b], W, staged[b], W);
            }
        };
        const std::uint32_t word = next_gate_word();
        const bool screened = screened_round(lanes, batch * W);
        DecodeGraph& graph  = verify_graph(batch, W, screened);
        const bool gated    = graph.executable.ready();
        if (!gated) {
            read_rows();
            publish_pinned_word(gate_ready(), word);
        }
        // A graphed commit's gate word goes up with the round's inputs (CommitGate).
        const bool commit_early = commit_ahead(batch, W);
        if (!c_.lossless) { stage_commit_gate(batch, W); }
        upload_pinned(io_device_.p, io_host_.data(), io_layout_.ngram, s);
        upload_pinned(spec_device_.p, spec_host_.data(), 4ULL * spec_layout_.licensed, s);
        if (cpu_service_) { cpu_service_->wake(); } // its first request comes within this round
        settle_round(); // a deferred update precedes the next forward
        update_mult_plan_skew();
        residency_->before_round(s, /*landing=*/true, /*walking=*/walk_.active);
        replay(graph, [&] { verify_graph_body(batch, W, screened); });
        if (gated) { read_behind_gate(lanes_[lanes[0]], word, io_prefix(batch * W) - io_layout_.ngram, read_rows); }
        residency_->enqueue_route_download(s, batch * W);

        // Acceptance on the device, from the logits plain decode samples (FP32, or BF16: design 16.5); the
        // constraints mask them in place.
        Tensor logits = read_logits(batch * W);
        Tensor target(spec_device(spec_layout_.target), DType::I32, {batch * W});
        ops::argmax(logits, target, token_domain_, s);
        const bool constrained = stage_constraints(lanes, W);
        if (constrained) { constrain(logits, &target); }
        auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
        for (std::int32_t b = 0; b < batch; ++b) {
            configs[b]      = lanes_[lanes[b]].sampling;
            configs[b].mask = grammar_mask(static_cast<std::size_t>(b), drafts_[b]);
            reasoning_ban(static_cast<std::size_t>(b), configs[b]);
        }
        upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
        Tensor drafts(spec_device(spec_layout_.drafts), DType::I32, {K, batch});
        Tensor extents(spec_device(spec_layout_.extents), DType::I32, {batch});
        Tensor lengths(spec_device(spec_layout_.lengths), DType::I32, {batch});
        Tensor anchors(spec_device(spec_layout_.anchors), DType::I32, {batch});
        Tensor licensed(spec_device(spec_layout_.licensed), DType::I32, {W, batch});
        Tensor counts(spec_device(spec_layout_.counts), DType::I32, {batch});
        Tensor accepted(spec_device(spec_layout_.accepted), DType::I32, {batch});
        // A sampled row's DFlash2 drafts were drawn from the selector's laws: such a round verifies
        // by sparse rejection sampling with them (greedy rows' laws are one-hot, n-gram rows' copies
        // one-hot too). A round of greedy rows drafted deterministically and takes the greedy Op.
        bool dflash_sampled = false;
        const bool drafted  = dflash_round_; // the round's commit may leave its cache update to the next proposal
        if (std::exchange(dflash_round_, false)) {
            for (std::int32_t b = 0; b < batch; ++b) {
                dflash_sampled = dflash_sampled || lanes_[lanes[b]].sampling.temperature > 0.0F;
            }
        }
        const bool sampled = std::exchange(mtp_sampled_round_, false);
        const bool sparse  = sampled || dflash_sampled;
        if (dflash_sampled) {
            constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
            const auto [at_candidates, at_q] = dflash2_verify_planes(batch, K);
            Tensor candidates(dflash_device(at_candidates), DType::I32, {C, K, batch});
            Tensor q(dflash_device(at_q), DType::FP32, {C, K, batch});
            auto scope = work_->scope();
            ops::speculative_accept_sparse_drafts(target.view({W, batch}), logits.view({vocab_, W, batch}), drafts,
                                                  candidates, q, extents, lengths, anchors, licensed, counts, accepted,
                                                  token_domain_, static_cast<const ops::SamplingConfig*>(configs_.p),
                                                  ops::SpeculativeAcceptExecutionEnvelope{.block_verification = options_.block_verification},
                                                  *work_, s);
        } else if (sampled) {
            // Sampled drafts: each row's 16 candidates and q per verified position, [16, K, batch]: an
            // MTP row's from its draft steps, an n-gram row's one-hot at its copied token.
            constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
            std::int32_t* host_candidates = mtp_host(mtp_io_.verify_candidates);
            auto* host_q                  = reinterpret_cast<float*>(mtp_host(mtp_io_.verify_q));
            for (std::int32_t b = 0; b < batch; ++b) {
                const auto n = static_cast<std::int32_t>(drafts_[b].size());
                if (n == 0) { continue; }
                const std::size_t row = static_cast<std::size_t>(b) * K * C;
                if (from_ngram_[b]) {
                    for (std::int32_t j = 0; j < n; ++j) {
                        const std::int32_t token = drafts_[b][static_cast<std::size_t>(j)];
                        for (std::int32_t c = 0; c < C; ++c) {
                            host_candidates[row + j * C + c] = (token + c) % token_domain_;
                            host_q[row + j * C + c]          = c == 0 ? 1.0F : 0.0F;
                        }
                    }
                    upload_pinned(mtp_device(mtp_io_.verify_candidates + row), host_candidates + row, 4ULL * C * n, s);
                    upload_pinned(mtp_device(mtp_io_.verify_q + row), host_q + row, 4ULL * C * n, s);
                    continue;
                }
                // Draft step j's plane of row b is at (j * batch + b) * C.
                for (const auto [from, to] : {std::pair{mtp_io_.draft_candidates, mtp_io_.verify_candidates},
                                              std::pair{mtp_io_.draft_q, mtp_io_.verify_q}}) {
                    CUDA_CHECK(cudaMemcpy2DAsync(mtp_device(to + row), 4ULL * C,
                                                 mtp_device(from + static_cast<std::size_t>(C) * b), 4ULL * C * batch,
                                                 4ULL * C, static_cast<std::size_t>(n), cudaMemcpyDeviceToDevice, s));
                }
            }
            Tensor candidates(mtp_device(mtp_io_.verify_candidates), DType::I32, {C, K, batch});
            Tensor q(mtp_device(mtp_io_.verify_q), DType::FP32, {C, K, batch});
            auto scope = work_->scope();
            ops::speculative_accept_sparse_drafts(target.view({W, batch}), logits.view({vocab_, W, batch}), drafts,
                                                  candidates, q, extents, lengths, anchors, licensed, counts, accepted,
                                                  token_domain_, static_cast<const ops::SamplingConfig*>(configs_.p),
                                                  ops::SpeculativeAcceptExecutionEnvelope{.block_verification = options_.block_verification},
                                                  *work_, s);
        } else {
            auto scope = work_->scope();
            ops::speculative_accept_greedy_drafts(target.view({W, batch}), logits.view({vocab_, W, batch}), drafts,
                                                  extents, lengths, anchors, licensed, counts, accepted,
                                                  token_domain_, static_cast<const ops::SamplingConfig*>(configs_.p),
                                                  *work_, s);
        }
        if (sparse) {
            // The sparse acceptance leaves token counts to the caller (the greedy-draft Op counts each licensed token
            // itself): each row's licensed tokens count before the next round's penalties.
            ops::increment_licensed_token_counts(licensed, counts,
                                                 static_cast<const ops::SamplingConfig*>(configs_.p), s);
        }
        CUDA_CHECK(cudaMemcpyAsync(spec_host(spec_layout_.licensed), licensed.data,
                                   4ULL * (spec_layout_.commit - spec_layout_.licensed), cudaMemcpyDeviceToHost, s));
        if (commit_early) {
            // The commit waits behind its gate (CommitGate); the host waits for the results only.
            results_ready_.record(s);
            commit_graph(batch, W).executable.launch(s);
            commit_gate_.pending = true;
            device_.flush(); // submitted while the verification still runs
            results_ready_.synchronize();
        } else {
            device_.synchronize();
        }
        check_device_error();

        const std::int32_t* licensed_host = spec_host(spec_layout_.licensed);
        for (std::int32_t b = 0; b < batch; ++b) {
            Lane& lane     = lanes_[lanes[b]];
            const auto n   = static_cast<std::uint64_t>(drafts_[b].size());
            const auto L   = spec_host(spec_layout_.counts)[b];
            const auto A   = spec_host(spec_layout_.accepted)[b];
            if (L < 1 || L > W || A != L - 1) { throw std::logic_error("Qwen4: acceptance returned an invalid extent"); }
            for (std::int32_t j = 0; j < W; ++j) {
                pending_tokens_[static_cast<std::size_t>(b * W + j)] = j < L ? licensed_host[b * W + j] : 0;
                live_[static_cast<std::size_t>(b * W + j)]           = j <= A ? 1 : 0;
            }
            pending_counts_[b] = L;
            if (constrained) {
                take_constraint_draws(lane, static_cast<std::size_t>(b * W),
                                      std::span<const std::int32_t>(&pending_tokens_[static_cast<std::size_t>(b * W)],
                                                                    static_cast<std::size_t>(L)));
            }
            auto& stats        = lane.speculative;
            if (n == 0) {
                ++stats.fallback_steps;
                continue;
            }
            ++stats.rounds;
            stats.drafted_tokens += n;
            stats.accepted_tokens += static_cast<std::uint64_t>(A);
            if (!from_ngram_[b]) {
                // A one-row drafter round's tokens and columns, which a copy proposal is chosen against
                // (copy_choice).
                if (batch == 1) { observe_drafter_round(lane, static_cast<double>(A + 1), W, copy_available_[b]); }
                // Positions 1..A were accepted; position A + 1 (when drafted) was the first rejected.
                for (std::uint64_t j = 0; j < n && j <= static_cast<std::uint64_t>(A); ++j) {
                    const double hit = j < static_cast<std::uint64_t>(A) ? 1.0 : 0.0;
                    double& a        = lane.mtp_accept[static_cast<std::size_t>(j)];
                    a                = (1.0 - kAcceptanceWeight) * a + kAcceptanceWeight * hit;
                }
                // The chain's verified drafts against the cumulative cut's bin table (rows whose drafts
                // read_mtp_drafts kept: argmax drafts).
                if (mtp_ && !dflash2_ && !(sparse && lane.sampling.temperature > 0.0F)) {
                    lane.mtp_cumulative.observe(mtp_draft_logprobs_[static_cast<std::size_t>(b)].data(),
                                                static_cast<std::int32_t>(std::min<std::uint64_t>(n, 8)),
                                                static_cast<std::int32_t>(std::min<std::uint64_t>(A, n)));
                }
                if (dflash2_) {
                    const std::span<const float> confidences(dflash_confidence_[b].data(), n);
                    const auto verified = static_cast<std::uint32_t>(n);
                    const auto taken    = static_cast<std::uint32_t>(std::min<std::uint64_t>(A, n));
                    lane.dflash_calibration.observe(confidences, verified, taken, kAcceptanceWeight);
                    dflash_process_calibration_.observe(confidences, verified, taken, kAcceptanceWeight);
                }
            }
            if (from_ngram_[b]) {
                ++stats.ngram_rounds;
                stats.ngram_drafted_tokens += n;
                stats.ngram_accepted_tokens += static_cast<std::uint64_t>(A);
                // The bucket's acceptance per position.
                if (ngram_bucket_[b] >= 0) {
                    double& a = lane.ngram_accept[static_cast<std::size_t>(ngram_bucket_[b])];
                    for (std::uint64_t j = 0; j < n && j <= static_cast<std::uint64_t>(A); ++j) {
                        const double hit = j < static_cast<std::uint64_t>(A) ? 1.0 : 0.0;
                        a = (1.0 - kAcceptanceWeight) * a + kAcceptanceWeight * hit;
                    }
                }
            }
            for (std::int32_t j = 0; j < A; ++j) { ++stats.accepted_per_position[static_cast<std::size_t>(j)]; }
            stats.round_steps.push_back({.drafted  = static_cast<std::uint16_t>(n),
                                         .accepted = static_cast<std::uint16_t>(A),
                                         .ngram    = from_ngram_[b]});
        }
        std::uint32_t advanced = 1;
        for (std::int32_t b = 0; b < batch; ++b) {
            advanced = std::max<std::uint32_t>(advanced, static_cast<std::uint32_t>(pending_counts_[b]));
        }
        defer_round(batch * W, advanced, true, W, std::span<const std::uint32_t>(lanes.data(), static_cast<std::size_t>(batch)),
                    drafted && !mtp_);
        round_width_ = W;
        runtime::ExecutionTiming timing;
        timing.submit_host_ns = elapsed_ns(start);
        for (std::int32_t b = 0; b < batch; ++b) {
            lanes_[lanes[b]].decode_ns += timing.submit_host_ns;
            lanes_[lanes[b]].decode_share_ns += timing.submit_host_ns / static_cast<std::uint64_t>(batch);
        }
        pending_transaction_ = ++next_transaction_;
        auto pending = ContractAccess::make_pending(this, pending_transaction_, sequences,
                                                    {pending_tokens_.data(), static_cast<std::size_t>(batch * W)},
                                                    timing, {pending_counts_.data(), static_cast<std::size_t>(batch)},
                                                    static_cast<std::uint32_t>(W));
        mark_row_failures(pending, {pending_counts_.data(), static_cast<std::size_t>(batch)});
        return pending;
    }

    // Commits a verification round: each row keeps its first accepted_tokens licensed tokens, so
    // the model state advances by that many columns (the anchor and the accepted drafts before the
    // last kept token). The GDN fold, the QSA tails and the PLE history replay those columns' records.
    CommitResult commit_verified(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                                 Clock::time_point start) {
        const cudaStream_t s = device_.stream;
        const auto rows      = ContractAccess::rows(pending);
        const auto batch     = static_cast<std::int32_t>(rows.size());
        const std::int32_t W = round_width_;
        CommitResult out;
        out.row_count = rows.size();
        std::array<ops::GdnReplayFoldRow, kMaximumConcurrency> fold_rows{};
        std::int32_t* commit = spec_host(spec_layout_.commit);
        // The counts first: a commit behind the gate (CommitGate) starts on the device once they are published, while
        // this thread records the rows.
        for (std::int32_t row = 0; row < batch; ++row) {
            const auto& d = decisions[static_cast<std::size_t>(row)];
            const auto k  = d.cancelled || d.failed ? 0 : static_cast<std::int32_t>(d.accepted_tokens);
            if (!(d.cancelled || d.failed) && (k < 1 || k > pending_counts_[row])) {
                throw std::logic_error("Qwen4: commit exceeds the licensed tokens");
            }
            commit[row] = k;
        }
        const bool graphed = !c_.lossless;
        if (graphed && (!commit_gate_.staged || commit_gate_.batch != batch || commit_gate_.width != W)) {
            throw std::logic_error("Qwen4: the commit gate is not this round's");
        }
        const bool launched = commit_gate_.pending;
        if (launched) { release_commit_gate(); }
        for (std::int32_t row = 0; row < batch; ++row) {
            const auto index = ContractAccess::lane(rows[row]);
            Lane& lane       = lanes_.at(index);
            const auto& d    = decisions[static_cast<std::size_t>(row)];
            fold_rows[row]   = {static_cast<std::int32_t>(index), static_cast<std::int32_t>(index), 0};
            out.rows[row].speculative_counters = speculative_counters(lane.speculative);
            if (d.cancelled || d.failed) {
                const auto failure   = pending.row_failure(static_cast<std::size_t>(row));
                lane.prefix.withdraw = failure == runtime::PendingRowFailure::NonFiniteLogits ||
                                       failure == runtime::PendingRowFailure::UnpackableKv;
                lane.constraint_round.clear();
                out.rows[row].speculative = lane.speculative;
                out.rows[row].disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                                     : runtime::CommitDisposition::CancelledReleased;
                continue;
            }
            const std::int32_t k = commit[row];
            commit_constraint_draws(lane, static_cast<std::size_t>(k));
            for (std::int32_t j = 0; j < k; ++j) {
                const std::int32_t token = pending_tokens_[static_cast<std::size_t>(row * W + j)];
                lane.history.push_back(token);
                if (lane.proposer) { lane.proposer->append(token); }
            }
            fold_rows[row].commit_columns = k;
            lane.state_tokens += static_cast<std::uint32_t>(k);
            if (d.terminal) {
                lane.phase                = Phase::Finishable;
                out.rows[row].disposition = runtime::CommitDisposition::Finishable;
            } else {
                out.rows[row].disposition = runtime::CommitDisposition::Active;
            }
        }
        // The fold, QSA tails and PLE commit (and on DFlash2 without MTP the drafter's context too) as one graph per
        // batch size and width, which reads every row's count and slot from the device, instead of three launches
        // (four with the context's graph) on the host's turnaround each round (design §19.3.34). Same bits. The graph
        // takes the counts behind the commit gate: published before its launch here, unless the verification launched
        // it already (CommitGate).
        const bool context_in_graph = graphed && dflash2_ && !mtp_;
        if (!graphed) {
            upload_pinned(spec_device(spec_layout_.commit), commit, 4ULL * batch, s);
            commit_body(batch, W, std::span<const ops::GdnReplayFoldRow>(fold_rows.data(), static_cast<std::size_t>(batch)));
        } else if (!launched) {
            release_commit_gate();
            replay(commit_graph(batch, W), [&] { commit_body(batch, W); });
        }
        // The drafter's catch-up on a stream of greater priority beside these commit kernels, with the next
        // round's drafts pre-drafted there (candidates §13 SR-01), measured within chance (removed 2026-10-28).
        if (mtp_) { mtp_catch_up(rows, W, commit); }
        if (context_in_graph) {
            dflash2_settle_frontiers(rows, commit);
        } else if (dflash2_) {
            dflash2_catch_up(rows, W, commit);
        }
        for (const auto& row : rows) { require_mtp_settled(lanes_[ContractAccess::lane(row)]); }
        for (std::int32_t row = 0; row < batch; ++row) {
            const auto& d = decisions[static_cast<std::size_t>(row)];
            if (!d.cancelled && !d.failed) {
                Lane& lane = lanes_[ContractAccess::lane(rows[row])];
                prefix_publish(lane, prefix_frontier(lane, false));
            }
        }
        // A drafted DFlash2 round's next is most likely one too, whose proposal settles this round's cache update while
        // it drafts (DeferredRound); a cancelled or failed row's release settles it first.
        bool releases = false;
        for (std::int32_t row = 0; row < batch; ++row) {
            const auto& d = decisions[static_cast<std::size_t>(row)];
            releases      = releases || d.cancelled || d.failed;
        }
        if (!deferred_.to_proposal || releases) { settle_round(); }
        if (replay_clock_) { replay_clock_->end(device_.stream); }
        charge_commit(rows, start, true);
        for (std::int32_t row = 0; row < batch; ++row) {
            const auto& d = decisions[static_cast<std::size_t>(row)];
            if (d.cancelled || d.failed) {
                out.rows[row].timings = timings(lanes_[ContractAccess::lane(rows[row])]);
                release(ContractAccess::lane(rows[row]));
            }
        }
        ContractAccess::consume(pending);
        pending_transaction_ = 0;
        round_width_         = 1;
        return out;
    }

    // ---------------------------------------------------------------- MTP drafter (design 11.2)
    void allocate_mtp(std::int32_t lanes, std::uint64_t& allocated) {
        const std::size_t column = plan_.mtp_column_bytes;
        mtp_columns_ = plan_.mtp_columns;
        allocate(mtp_residuals_, column * lanes * max_width_, allocated);
        allocate(mtp_saved_, column * lanes, allocated);
        allocate(mtp_chain_, column * lanes, allocated);
        allocate(mtp_records_, 2ULL * di_ * max_width_ * lanes, allocated);
        mtp_saved_.fill(0);
        std::vector<float> ones(static_cast<std::size_t>(c_.hc.streams) * mtp_columns_, 1.0F);
        allocate(mtp_ones_, plan_.mtp_ones, allocated);
        mtp_ones_.copy_from_host(ones.data(), ones.size() * sizeof(float));
        mtp_io_ = plan_.mtp_io;
        allocate(mtp_device_, 4ULL * mtp_io_.words, allocated);
        mtp_host_ = PinnedHostBuffer(4ULL * mtp_io_.words);
        for (auto& d : mtp_drafts_) { d.assign(static_cast<std::size_t>(mtp_k_), 0); }
        mtp_catch_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
        mtp_draft_graphs_.resize(static_cast<std::size_t>(lanes) * mtp_k_);
        mtp_gated_graphs_.resize(static_cast<std::size_t>(mtp_k_));
        if (sampled_drafts_) { mtp_sampled_graphs_.resize(static_cast<std::size_t>(lanes) * mtp_k_); }
    }

    // The drafter pool (candidates §22 VM-01 variant B): the drafter's routed experts behind a
    // pool of device slots (their banks were bound pinned, Config::mtp_expert_slots); the draft steps route among
    // the pooled experts and settle_round moves the pool to their demand.
    void create_drafter_pool(execution::ForwardExperts& experts, std::uint64_t& allocated) {
        const auto& m        = *parameters_.mtp;
        const Config& config = parameters_.model.config();
        const std::int32_t E = dim(c_.moe.experts), I = dim(c_.moe.intermediate), H = dim(c_.hidden_size);
        const auto slots     = dim(config.mtp_expert_slots);
        if (runtime::expert_offload::DrafterExpertPool::expert_bytes(m.experts_gate_up, m.experts_down, I, H) != config.mtp_expert_bytes) {
            throw std::logic_error("Qwen4: the drafter's bound experts differ from the drafter pool's plan");
        }
        allocate(drafter_pool_memory_, plan_.drafter_pool, allocated);
        drafter_pool_ = std::make_unique<runtime::expert_offload::DrafterExpertPool>(m.experts_gate_up, m.experts_down, E, I, H, slots,
                                                            drafter_pool_memory_.p, plan_.drafter_pool, device_.stream);
        experts.drafter_slots   = slots;
        experts.drafter_gate_up = drafter_pool_->gate_up();
        experts.drafter_down    = drafter_pool_->down();
        experts.drafter_slot_of = drafter_pool_->slot_of();
        experts.drafter_demand  = drafter_pool_->demand();
        drafter_reported_       = Clock::now();
        diagnostic("MTP drafter pool: " + std::to_string(slots) + " of its " + std::to_string(E) +
                       " routed experts in a VRAM pool (" + std::to_string(plan_.drafter_pool >> 20) +
                       " MiB), the rest pinned in RAM; draft steps route among the pooled experts",
                   DiagnosticLevel::Debug);
    }
    // The pool's share of draft picks it held and its swaps since startup, at most every 10 seconds.
    void report_drafter_pool() {
        const auto now = Clock::now();
        if (now - drafter_reported_ < std::chrono::seconds(10)) { return; }
        drafter_reported_                    = now;
        const runtime::expert_offload::DrafterExpertPool::Stats& s = drafter_pool_->stats();
        if (s.picks == 0) { return; }
        char line[192];
        std::snprintf(line, sizeof(line), "MTP drafter pool: %.1f %% of %llu draft picks pooled, %llu swaps",
                      100.0 * static_cast<double>(s.picks - s.misses) / static_cast<double>(s.picks),
                      static_cast<unsigned long long>(s.picks), static_cast<unsigned long long>(s.swaps));
        diagnostic(line, DiagnosticLevel::Debug);
    }

    std::int32_t* mtp_host(std::size_t offset) const { return static_cast<std::int32_t*>(mtp_host_.data()) + offset; }
    std::int32_t* mtp_device(std::size_t offset) const { return static_cast<std::int32_t*>(mtp_device_.p) + offset; }
    Tensor saved_column(std::uint32_t lane) const {
        return Tensor(static_cast<std::byte*>(mtp_saved_.p) + 2ULL * width_ * lane, DType::BF16, {width_});
    }

    // MR1's settled invariant (see Lane): the pending cell is the last processed position's.
    bool mtp_settled(const Lane& lane) const noexcept {
        return !mtp_ || !lane.mtp_live || lane.mtp_cells == lane.state_tokens ||
               lane.mtp_cells + 1U == lane.state_tokens;
    }
    // A drafter whose cells fall out of step with the model state would only propose worse drafts,
    // which verification rejects: output is unaffected. The request keeps decoding without drafts
    // and the defect is reported, rather than failing the request.
    void require_mtp_settled(Lane& lane) const noexcept {
        if (mtp_settled(lane)) { return; }
        lane.mtp_live = false;
        diagnostic("Qwen4: the MTP drafter's cells are out of step with the model state; drafting is "
                 "off for the rest of this request", DiagnosticLevel::Warning);
    }

    // The MTP cells of a chunk (prefill or forced tokens) of one lane. The pending cell (the
    // position before the chunk) is prepended unless written; the chunk's last cell is included
    // only when the token after it is known (forced tokens). Stages ids and cells into the io.
    std::optional<execution::MtpChunk> stage_mtp_chunk(Lane& lane, std::uint32_t index, std::int32_t begin,
                                                       std::int32_t width) {
        if (!mtp_) { return std::nullopt; }
        const bool prepend = begin > 0 && lane.mtp_cells < static_cast<std::uint32_t>(begin);
        const bool known   = static_cast<std::int32_t>(lane.history.size()) > begin + width;
        const std::int32_t columns = known ? width : width - 1;
        const std::int32_t first   = prepend ? begin - 1 : begin;
        const std::int32_t cells   = (prepend ? 1 : 0) + columns;
        auto* ids   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.mtp_ids);
        auto* cells_host = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.mtp_cells);
        for (std::int32_t i = 0; i < cells; ++i) {
            cells_host[i] = first + i;
            ids[i]        = lane.history[static_cast<std::size_t>(first + i + 1)];
        }
        // Cell c takes the target's RoPE position of c (design §19.3.2), per sub-chunk.
        const std::int32_t subchunks = (cells + execution::kMtpChunkColumns - 1) / execution::kMtpChunkColumns;
        stage_mtp_chunk_rope(lane.rope, static_cast<std::uint32_t>(first), cells, execution::kMtpChunkColumns,
                             static_cast<std::uint32_t>(r_), io_words(io_layout_.mtp_rope, 3ULL * cells),
                             io_words(io_layout_.mtp_block_rope, 3ULL * subchunks));
        lane.mtp_cells = static_cast<std::uint32_t>(begin + columns);
        lane.mtp_live  = true;
        auto* base = static_cast<std::byte*>(io_device_.p);
        execution::MtpChunk chunk;
        chunk.saved     = saved_column(index);
        chunk.prepend   = prepend;
        chunk.columns   = columns;
        // A one-token prompt has no cell yet (its only position is the pending cell).
        if (cells > 0) {
            chunk.ids              = Tensor(base + io_layout_.mtp_ids, DType::I32, {cells});
            chunk.positions        = Tensor(base + io_layout_.mtp_cells, DType::I32, {cells});
            chunk.rope_positions   = reinterpret_cast<std::int32_t*>(base + io_layout_.mtp_rope);
            chunk.block_start_rope = reinterpret_cast<std::int32_t*>(base + io_layout_.mtp_block_rope);
            chunk.vision           = stage_mtp_vision(lane, static_cast<std::uint32_t>(first), cells, subchunks);
        }
        return chunk;
    }

    // MTP drafts for every live lane of a decode round: the pending cell's K/V when unwritten,
    // then mtp_k_ chained full steps from the saved residual and the anchor token.
    // Draft-length policy (design 11.3): the K in [0, mtp_k_] that maximizes expected tokens per
    // round time. Expected tokens are 1 + the sum of the products of the lane's conditional
    // position acceptances (learned online); a round of K drafts costs 1 + kWidthCost * K plain
    // rounds, the slope measured on the 5090 (design 19.2), so the plain round time cancels. Every
    // kProbeInterval rounds a row drafts one token more than its choice, so the estimate of the
    // next position stays current (K = 0 then probes one draft). A fixed draft length (no
    // auto_draft_length) drafts mtp_k_ every round.
    std::int32_t choose_draft_length(Lane& lane) const {
        const std::int32_t k = draft_length_at(lane, lane.mtp_policy_rounds + 1);
        if (options_.auto_draft_length && !dflash2_) { ++lane.mtp_policy_rounds; }
        return k;
    }

    // choose_draft_length's choice as the lane's policy round `round` (1-based), without counting it.
    std::int32_t draft_length_at(const Lane& lane, std::uint64_t round) const {
        const std::int32_t most = neural_k();
        // DFlash2 proposes its whole block; its length is chosen after the proposal (dflash2_auto_length).
        if (!options_.auto_draft_length || dflash2_) { return most; }
        std::int32_t best = 0;
        double best_score = 1.0;
        double reach = 1.0, tokens = 1.0;
        const double cost = width_cost();
        for (std::int32_t k = 1; k <= most; ++k) {
            reach *= lane.mtp_accept[static_cast<std::size_t>(k - 1)];
            tokens += reach;
            const double score = tokens / (1.0 + cost * k);
            if (score > best_score) {
                best_score = score;
                best       = k;
            }
        }
        if (round % kProbeInterval == 0) { best = std::min(best + 1, most); }
        return best;
    }

    // The cost of one draft in K = 0 rounds (design 11.3), learned online: consecutive one-row MTP
    // rounds' start-to-start times (drafting, verification, commit and host work) against their
    // drafter steps K, fit as t = a + b K by exponentially weighted least squares; a draft then costs
    // b / a rounds. The probes (one draft more every kProbeInterval rounds) keep K varied. Until
    // the fit has kCostMinRounds rounds of spread K (or when it is not positive), the measured prior
    // kWidthCost stands. A cycle past kCostGapRatio predicted rounds held an idle gap and is skipped.
    struct RoundCostFit {
        double n = 0.0, k = 0.0, kk = 0.0, t = 0.0, kt = 0.0;
    };
    RoundCostFit round_cost_;
    Clock::time_point last_round_start_{};
    std::int32_t last_round_steps_ = -1; // -1: the previous round was not a one-row MTP round

    // The fit's a and b (seconds, seconds per draft); false while it is not determined or positive.
    [[nodiscard]] bool round_cost_fit(double& a, double& b) const noexcept {
        const RoundCostFit& f = round_cost_;
        const double spread   = f.n * f.kk - f.k * f.k;
        if (f.n < kCostMinRounds || spread < kCostMinSpread * f.n * f.n) { return false; }
        b = (f.n * f.kt - f.k * f.t) / spread;
        a = (f.t - b * f.k) / f.n;
        return a > 0.0 && b > 0.0;
    }

    [[nodiscard]] double width_cost() const noexcept {
        // The replay bench (INFERNIX_TMP_REPLAY_BENCH) keeps the prior: draft lengths then follow
        // acceptance only, so A/B arms replaying one greedy request run the same rounds.
        if (replay_clock_) { return kWidthCost; }
        double a = 0.0, b = 0.0;
        return round_cost_fit(a, b) ? std::min(b / a, kCostMax) : kWidthCost;
    }

    // At a decode round's start: the previous round's cycle when both are one-row MTP rounds (an
    // n-gram round's width does not follow its drafter steps: not sampled).
    void observe_round(Clock::time_point start, std::int32_t batch) {
        // A cycle that captured a CUDA graph (prepare_graph: a shape's first use, such as an n-gram copy's width past
        // the drafter's, capture_graph_set) holds its capture and instantiation, so it samples none of the estimates
        // below. A mean seeded by it stayed high: on Qwen4-35B-A3B Dense8 (2026-12-09, copy-heavy prompts) 16-column
        // copy rounds measured 9.8 ms after a first cycle of about 18.5 ms, but their EWMA read 13.9 ms after 8 cycles,
        // so the policy kept 7-draft copies and lost rounds to the drafter.
        const bool captured = std::exchange(round_captured_, false);
        // The previous one-row round's cycle by its kind and columns (copy_choice).
        if (!captured && last_kind_ != CycleKind::None && batch == 1) {
            record_cycle(last_kind_, last_columns_, std::chrono::duration<double>(start - last_round_start_).count());
        }
        // The previous rows round's cycle (rows_cost) when this round has as many rows: a drafted width, or a plain
        // round that proposed nothing.
        if (!captured && rows_last_ >= 2 && batch == rows_last_ && (rows_last_width_ > 1 || !rows_last_drafted_)) {
            record_rows_cycle(rows_last_, rows_last_width_, std::chrono::duration<double>(start - last_round_start_).count());
        }
        rows_last_ = 0;
        last_kind_    = CycleKind::None;
        last_columns_ = 0;
        if (!captured && last_round_steps_ >= 0 && batch == 1) {
            const double seconds = std::chrono::duration<double>(start - last_round_start_).count();
            RoundCostFit& f      = round_cost_;
            const double k       = last_round_steps_;
            double a = 0.0, b = 0.0;
            // Before the fit, a cycle past kCostGapRatio mean cycles is a gap.
            const double predict = round_cost_fit(a, b) ? a + b * k : (f.n > 0.0 ? f.t / f.n : seconds);
            if (seconds < kCostGapRatio * predict) {
                f.n  = kCostDecay * f.n + 1.0;
                f.k  = kCostDecay * f.k + k;
                f.kk = kCostDecay * f.kk + k * k;
                f.t  = kCostDecay * f.t + seconds;
                f.kt = kCostDecay * f.kt + k * seconds;
            }
        }
        last_round_start_ = start;
        last_round_steps_ = -1; // set by the round once its drafts are known
    }

    // Copy and tree rounds by measured round time (design 11.3): one-row rounds' start-to-start cycles by
    // kind and verified columns, EWMAs of kTimeWeight. The width model's flat cost a column (kWidthCost) does
    // not hold past the narrow expert kernels: on FP4-Local (2026-11-07) an 8-column DFlash2 round took about
    // 30 ms and a 16-column copy round about 81 ms, where the model charged 51 ms, so 15-draft copies were
    // taken that lost to DFlash2's rounds (+25 % decode time on copy-heavy prompts).
    enum class CycleKind : std::uint8_t { Plain = 0, Drafter = 1, Copy = 2, Tree = 3, NeuralTree = 4, None = 5 };
    static constexpr std::size_t kCycleColumns       = 33;
    static constexpr double kTimeWeight              = 0.1;
    static constexpr std::uint32_t kTimeSamples      = 3;
    static constexpr double kFirstCycleSeconds       = 0.5; // before any measurement, a longer cycle is a gap
    static constexpr double kTreeRoundSurcharge      = 0.2; // a tree round's verify, page copies and gather
    static constexpr double kTreeGainPrior           = 1.1; // a tree's tokens over its main chain's, before rounds
    // While the estimates decline DFlash2 trees, a probe verifies one anyway, so the gain and the tree rounds'
    // cycles stay current: the first after kNeuralTreeProbeInterval offers (one-row rounds that could form a tree,
    // counted over every request), each later one twice as many offers after the last, up to kNeuralTreeProbeLimit;
    // a tree the estimates take starts them over. Measured (2026-12-08, Qwen4-35B Dense8, copy-heavy prompts, greedy):
    // a probe every 32nd offer verified 24 trees in 948 rounds, each about 11 ms over a chain round's 5.9 ms with
    // 3 side wins in all, decode +3.2 %.
    static constexpr std::uint64_t kNeuralTreeProbeInterval = 32;
    static constexpr std::uint64_t kNeuralTreeProbeLimit    = 1024;
    std::uint64_t neural_tree_offers_ = 0, neural_tree_next_probe_ = kNeuralTreeProbeInterval,
                  neural_tree_probe_gap_ = kNeuralTreeProbeInterval;
    struct CycleTimes {
        std::array<double, kCycleColumns> seconds{};
        std::array<std::uint32_t, kCycleColumns> samples{};
    };
    std::array<CycleTimes, 6> cycle_times_{};
    CycleKind last_kind_       = CycleKind::None; // the round's kind and columns, when it is a one-row round
    std::int32_t last_columns_ = 0;
    bool round_captured_       = false; // a graph was captured since the last round's start (observe_round)
    std::uint64_t copy_policy_rounds_ = 0;
    // Every lane's drafter rounds, and those with a copy available (a new request's starting point, copy_choice).
    double process_drafter_tokens_ = 0.0, process_drafter_columns_ = 0.0;
    std::uint64_t process_drafter_rounds_ = 0;
    double process_copyable_tokens_ = 0.0, process_copyable_columns_ = 0.0;
    std::uint64_t process_copyable_rounds_ = 0;
    // A copy must beat the drafter's round by this share of its expected tokens per cycle (the estimates' noise).
    static constexpr double kCopyMargin = 0.05;

    [[nodiscard]] static double width_model(std::int32_t columns) noexcept {
        return 1.0 + kWidthCost * static_cast<double>(columns - 1);
    }
    [[nodiscard]] bool cycle_measured(CycleKind kind, std::int32_t columns) const noexcept {
        return columns > 0 && static_cast<std::size_t>(columns) < kCycleColumns &&
               cycle_times_[static_cast<std::size_t>(kind)].samples[static_cast<std::size_t>(columns)] >= kTimeSamples;
    }
    [[nodiscard]] double cycle_at(CycleKind kind, std::int32_t columns) const noexcept {
        return cycle_times_[static_cast<std::size_t>(kind)].seconds[static_cast<std::size_t>(columns)];
    }
    // The kinds whose measurements stand in for `kind`'s, nearest first.
    [[nodiscard]] static std::array<CycleKind, 4> cycle_stand_ins(CycleKind kind) noexcept {
        switch (kind) {
        case CycleKind::Tree: return {CycleKind::Copy, CycleKind::Drafter, CycleKind::Plain, CycleKind::None};
        case CycleKind::NeuralTree: return {CycleKind::Drafter, CycleKind::Tree, CycleKind::Copy, CycleKind::Plain};
        case CycleKind::Copy: return {CycleKind::Drafter, CycleKind::Tree, CycleKind::Plain, CycleKind::None};
        case CycleKind::Drafter: return {CycleKind::Copy, CycleKind::Plain, CycleKind::Tree, CycleKind::None};
        default: return {CycleKind::Drafter, CycleKind::Copy, CycleKind::Tree, CycleKind::None};
        }
    }
    // The estimated cycle (seconds) of a one-row round of `kind` and `columns`: its measurement; else between its
    // kind's nearest measured columns (linear); else a stand-in kind's measurement at these columns; else its
    // kind's, then a stand-in's, nearest measurement scaled by the width model; else the width model alone, in
    // its units (then nothing is measured, so every estimate is in them). A tree from another kind's adds
    // kTreeRoundSurcharge.
    [[nodiscard]] double cycle_seconds(CycleKind kind, std::int32_t columns) const noexcept {
        columns = std::clamp<std::int32_t>(columns, 1, static_cast<std::int32_t>(kCycleColumns) - 1);
        const double surcharge = kind == CycleKind::Tree || kind == CycleKind::NeuralTree ? 1.0 + kTreeRoundSurcharge : 1.0;
        if (cycle_measured(kind, columns)) { return cycle_at(kind, columns); }
        const auto nearest = [&](CycleKind k, std::int32_t& below, std::int32_t& above) {
            below = above = 0;
            for (std::int32_t c = 1; c < static_cast<std::int32_t>(kCycleColumns); ++c) {
                if (!cycle_measured(k, c)) { continue; }
                if (c <= columns) { below = c; }
                if (c >= columns && above == 0) { above = c; }
            }
        };
        std::int32_t below = 0, above = 0;
        nearest(kind, below, above);
        if (below > 0 && above > 0) {
            const double t = static_cast<double>(columns - below) / static_cast<double>(above - below);
            return (1.0 - t) * cycle_at(kind, below) + t * cycle_at(kind, above);
        }
        const auto stand_ins = cycle_stand_ins(kind);
        for (const CycleKind k : stand_ins) {
            if (k != CycleKind::None && cycle_measured(k, columns)) { return cycle_at(k, columns) * surcharge; }
        }
        // Past a kind's widest measurement, its cycle grows by the steeper of its two widest measurements' slope and
        // the width model's (wider rounds leave the narrow expert kernels); below its narrowest, by the model.
        const auto scaled = [&](CycleKind k, std::int32_t at) {
            const double model = cycle_at(k, at) * width_model(columns) / width_model(at);
            if (columns <= at) { return model; }
            std::int32_t lower = 0;
            for (std::int32_t c = at - 1; c >= 1 && lower == 0; --c) {
                if (cycle_measured(k, c)) { lower = c; }
            }
            if (lower == 0) { return model; }
            const double slope = (cycle_at(k, at) - cycle_at(k, lower)) / static_cast<double>(at - lower);
            return std::max(model, cycle_at(k, at) + slope * static_cast<double>(columns - at));
        };
        if (below > 0 || above > 0) { return scaled(kind, below > 0 ? below : above); }
        for (const CycleKind k : stand_ins) {
            if (k == CycleKind::None) { continue; }
            nearest(k, below, above);
            if (below > 0 || above > 0) { return scaled(k, below > 0 ? below : above) * surcharge; }
        }
        return width_model(columns) * surcharge;
    }
    [[nodiscard]] bool any_cycle_measured() const noexcept {
        for (const CycleTimes& t : cycle_times_) {
            for (const std::uint32_t n : t.samples) {
                if (n >= kTimeSamples) { return true; }
            }
        }
        return false;
    }
    void record_cycle(CycleKind kind, std::int32_t columns, double seconds) {
        if (kind == CycleKind::None || columns < 1 || static_cast<std::size_t>(columns) >= kCycleColumns) { return; }
        // A cycle that held an idle gap or another call (a prefill chunk, an admission) is not a round's.
        if (any_cycle_measured() ? seconds > kCostGapRatio * cycle_seconds(kind, columns) : seconds > kFirstCycleSeconds) {
            return;
        }
        CycleTimes& t = cycle_times_[static_cast<std::size_t>(kind)];
        auto& mean    = t.seconds[static_cast<std::size_t>(columns)];
        auto& n       = t.samples[static_cast<std::size_t>(columns)];
        mean          = n == 0 ? seconds : (1.0 - kTimeWeight) * mean + kTimeWeight * seconds;
        n             = std::min<std::uint32_t>(n + 1U, 1U << 30);
    }
    // A one-row drafter round's tokens and columns; `copyable` when a copy was available (the drafter ran by the
    // policy's choice or its probe).
    void observe_drafter_round(Lane& lane, double tokens, std::int32_t columns, bool copyable) {
        const auto ewma = [](double& mean, double x, std::uint64_t n) { mean = n == 0 ? x : (1.0 - kAcceptanceWeight) * mean + kAcceptanceWeight * x; };
        const auto width = static_cast<double>(columns);
        ewma(lane.drafter_tokens, tokens, lane.drafter_rounds);
        ewma(lane.drafter_columns, width, lane.drafter_rounds);
        ++lane.drafter_rounds;
        ewma(process_drafter_tokens_, tokens, process_drafter_rounds_);
        ewma(process_drafter_columns_, width, process_drafter_rounds_);
        ++process_drafter_rounds_;
        if (copyable) {
            ewma(lane.copyable_tokens, tokens, lane.copyable_rounds);
            ewma(lane.copyable_columns, width, lane.copyable_rounds);
            ++lane.copyable_rounds;
            ewma(process_copyable_tokens_, tokens, process_copyable_rounds_);
            ewma(process_copyable_columns_, width, process_copyable_rounds_);
            ++process_copyable_rounds_;
        }
    }
    // A copy of `drafts` drafts at acceptance p per position: its expected tokens (the bonus included).
    [[nodiscard]] static double copy_tokens(double p, std::int32_t drafts) noexcept {
        double reach = 1.0, tokens = 1.0;
        for (std::int32_t k = 0; k < drafts; ++k) {
            reach *= p;
            tokens += reach;
        }
        return tokens;
    }
    // A one-row round's copy against its alternative, by expected tokens per estimated cycle: the copy's first e
    // drafts (e in 1..available) at its match bucket's acceptance per position, against the drafter's round (its
    // tokens and columns as its rounds measured them; before any, its per-position acceptance over
    // `drafter_extent` drafts) or, without a drafter, a plain round. Every kProbeInterval-th copy verifies one draft
    // more than its choice, so the next width's cycle is measured. Returns the drafts to copy, 0 for none.
    std::int32_t copy_choice(const Lane& lane, int bucket, std::size_t available, std::int32_t drafter_extent) {
        if (available == 0 || bucket < 0) { return 0; }
        // The tree real test's coverage (ngram_tree_testing.h): every copy longer than the drafter's drafts, to a
        // two-path tree's depth, so a divergence falls inside some round's tree.
        if (testing::ngram_policy_override()) {
            const auto depth = static_cast<std::size_t>(std::max(1, chain_width_ / 2 - 1));
            return available > static_cast<std::size_t>(drafter_extent)
                       ? static_cast<std::int32_t>(std::min(available, depth))
                       : 0;
        }
        double alternative = 1.0 / cycle_seconds(CycleKind::Plain, 1);
        if (drafter_extent > 0) {
            double tokens = 0.0;
            std::int32_t columns = 1;
            // The drafter where a copy is available (its rounds there), else everywhere, else its acceptance model.
            if (lane.copyable_rounds > 0 || lane.drafter_rounds > 0) {
                const bool copyable = lane.copyable_rounds > 0;
                tokens  = copyable ? lane.copyable_tokens : lane.drafter_tokens;
                columns = std::clamp<std::int32_t>(
                    static_cast<std::int32_t>(std::lround(copyable ? lane.copyable_columns : lane.drafter_columns)), 1,
                    chain_width_);
            } else {
                double reach = 1.0;
                tokens       = 1.0;
                for (std::int32_t k = 0; k < drafter_extent; ++k) {
                    reach *= lane.mtp_accept[static_cast<std::size_t>(k)];
                    tokens += reach;
                }
                columns = 1 + drafter_extent;
            }
            alternative = tokens / cycle_seconds(CycleKind::Drafter, columns);
        }
        const double p = lane.ngram_accept[static_cast<std::size_t>(bucket)];
        double best      = 0.0;
        std::int32_t pick = 0;
        const auto most  = static_cast<std::int32_t>(std::min<std::size_t>(available, static_cast<std::size_t>(chain_width_ - 1)));
        for (std::int32_t e = 1; e <= most; ++e) {
            const double score = copy_tokens(p, e) / cycle_seconds(CycleKind::Copy, 1 + e);
            if (score > best) {
                best = score;
                pick = e;
            }
        }
        if (pick == 0 || best <= alternative * (1.0 + kCopyMargin)) { return 0; }
        // Probes, kProbeInterval rounds apart each: the drafter's round where a copy is available (its estimate
        // there stays current), and one draft more than the choice (the next width's cycle is measured).
        const std::uint64_t round = ++copy_policy_rounds_;
        if (drafter_extent > 0 && round % kProbeInterval == 0) { return 0; }
        if (round % kProbeInterval == kProbeInterval / 2) { pick = std::min(pick + 1, most); }
        return pick;
    }
    // An n-gram tree round's expected tokens per estimated cycle: its main chain's copy tokens times the lane's
    // learned tree gain, over a tree round of its rows' columns (rows x its longest path).
    [[nodiscard]] double tree_score(const Lane& lane, const qwen3_5::detail::NgramTree& tree, int bucket) const {
        std::int32_t W = 0;
        for (std::int32_t r = 0; r < tree.row.paths; ++r) { W = std::max<std::int32_t>(W, tree.row.path_length[r]); }
        const double p = bucket >= 0 ? lane.ngram_accept[static_cast<std::size_t>(bucket)] : 0.0;
        return lane.tree_gain * copy_tokens(p, tree.row.main_depth) / cycle_seconds(CycleKind::Tree, tree.row.paths * W);
    }

    // A one-row DFlash2 round's tree over the `extent` drafts its chain would verify: its paths (at most the plan's,
    // and paths x (extent + 1) columns within a DFlash2 tree round's, DeviceLayout::neural_tree_columns: on offloaded
    // experts only chains of at most 3 drafts leave room for a second path) and columns (at most the plan's, and what
    // that many leaves hold: the main chain and a full-depth branch each). Taken when the lane's learned gain (a tree's tokens
    // over its main chain's) times the chain's estimated cycle beats the tree's estimated cycle by kCopyMargin, both
    // measured as one-row rounds of their kind and columns; and on a probe (kNeuralTreeProbeInterval). The chain's
    // own drafts and confidences are the only inputs, so the tree's shape never depends on a side column's draw.
    // {0, 0}: the chain.
    struct NeuralTreeShape {
        std::int32_t paths = 0, nodes = 0;
    };
    NeuralTreeShape neural_tree_choice(Lane& lane, std::int32_t extent) {
        if (extent < 1) { return {}; }
        const std::int32_t W     = extent + 1;
        const std::int32_t paths = std::min(plan_.neural_tree_paths, plan_.neural_tree_columns / W);
        if (paths < 2) { return {}; }
        const std::int32_t nodes = std::min(plan_.neural_tree_nodes, 1 + paths * extent);
        if (nodes < extent + 2) { return {}; }
        const NeuralTreeShape shape{paths, nodes};
        if (const testing::NeuralTreePolicy policy = testing::neural_tree_policy(); policy != testing::NeuralTreePolicy::Cost) {
            return policy == testing::NeuralTreePolicy::Always ? shape : NeuralTreeShape{};
        }
        const std::uint64_t offer = ++neural_tree_offers_;
        const double chain        = 1.0 / cycle_seconds(CycleKind::Drafter, W);
        const double tree         = lane.neural_tree_gain / cycle_seconds(CycleKind::NeuralTree, paths * W);
        if (tree > chain * (1.0 + kCopyMargin)) {
            neural_tree_probe_gap_  = kNeuralTreeProbeInterval;
            neural_tree_next_probe_ = offer + kNeuralTreeProbeInterval;
            return shape;
        }
        if (offer < neural_tree_next_probe_) { return {}; }
        neural_tree_probe_gap_  = std::min(2 * neural_tree_probe_gap_, kNeuralTreeProbeLimit);
        neural_tree_next_probe_ = offer + neural_tree_probe_gap_;
        return shape;
    }
    // The process's learned DFlash2 tree gain: each request's first estimate.
    double process_neural_tree_gain_ = kTreeGainPrior;

    // Two-row rounds (design 19.3.5): the K in [0, kPairMaxDrafts] that maximizes both rows' expected
    // tokens per round time, where a round of K drafts per row costs 1 + kPairWidthCost * K plain
    // two-row rounds. Every kProbeInterval pair rounds it drafts one token more than its choice, so
    // the rows' estimates of the next position stay current. A fixed draft length drafts the most a
    // pair round allows. DFlash2 proposes its whole block for both rows; the width is chosen after
    // the proposal (dflash2_pair_width).
    std::int32_t choose_pair_draft_length(const Lane& a, const Lane& b) {
        const std::int32_t k = pair_draft_length_at(a, b, pair_policy_rounds_ + 1);
        if (drafter_live(a) && drafter_live(b) && options_.auto_draft_length && !dflash2_) { ++pair_policy_rounds_; }
        return k;
    }

    // choose_pair_draft_length's choice as pair policy round `round` (1-based), without counting it.
    std::int32_t pair_draft_length_at(const Lane& a, const Lane& b, std::uint64_t round) const {
        if (!drafter_live(a) || !drafter_live(b)) { return 0; }
        const std::int32_t most = std::min(kPairMaxDrafts, neural_k());
        if (!options_.auto_draft_length || dflash2_) { return most; }
        std::int32_t best = 0;
        double best_score = 2.0;
        double reach_a = 1.0, reach_b = 1.0, tokens = 2.0;
        for (std::int32_t k = 1; k <= most; ++k) {
            reach_a *= a.mtp_accept[static_cast<std::size_t>(k - 1)];
            reach_b *= b.mtp_accept[static_cast<std::size_t>(k - 1)];
            tokens += reach_a + reach_b;
            const double score = tokens / (1.0 + kPairWidthCost * k);
            if (score > best_score) {
                best_score = score;
                best       = k;
            }
        }
        if (round % kProbeInterval == 0) { best = std::min(best + 1, most); }
        return best;
    }

    // `while_drafting` runs on the host after the draft steps are submitted, before their wait
    // (only when draft steps run).
    void mtp_draft(std::span<const std::uint32_t> lanes, std::int32_t steps,
                   const std::function<void()>& while_drafting = {}) {
        const cudaStream_t s = device_.stream;
        const auto batch     = static_cast<std::int32_t>(lanes.size());
        const std::size_t column = 2ULL * width_;
        mtp_sampled_round_       = false;
        bool any = false, unwritten = false;
        for (std::int32_t b = 0; b < batch; ++b) {
            any |= lanes_[lanes[b]].mtp_live;
            unwritten |= lanes_[lanes[b]].mtp_live && lanes_[lanes[b]].mtp_cells < lanes_[lanes[b]].state_tokens;
        }
        // Without drafts (a gated or zero-length round) only unwritten pending cells need the drafter.
        if (!any || (steps == 0 && !unwritten)) { return; }
        const bool sampled = mtp_sampled(lanes);
        stage_mtp_draft(lanes, s);
        for (std::int32_t b = 0; b < batch; ++b) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(mtp_chain_.p) + column * b, saved_column(lanes[b]).data,
                                       column, cudaMemcpyDeviceToDevice, s));
        }
        if (unwritten) {
            // The pending cells' K/V (rewriting a written cell is idempotent).
            forward_->run_mtp({.residuals        = Tensor(mtp_chain_.p, DType::BF16, {width_, batch}),
                               .ids              = Tensor(mtp_device(mtp_io_.ids), DType::I32, {batch}),
                               .positions        = Tensor(mtp_device(mtp_io_.cells), DType::I32, {batch}),
                               .rope_positions   = Tensor(mtp_device(mtp_io_.rope_cells), DType::I32, {batch, 3}),
                               .block_start_rope = Tensor(mtp_device(mtp_io_.block_rope_cells), DType::I32, {batch, 3}),
                               .slots            = Tensor(mtp_device(mtp_io_.slots), DType::I32, {batch}),
                               .table_rows       = Tensor(mtp_device(mtp_io_.rows), DType::I32, {batch}),
                               .batch            = batch,
                               .width            = 1,
                               .kv_only          = true});
        }
        if (steps == 0) {
            // No synchronize here: the uploads above read mtp_host_, which is next written after the
            // round's synchronize.
            for (std::int32_t b = 0; b < batch; ++b) {
                Lane& lane = lanes_[lanes[b]];
                if (lane.mtp_live) { lane.mtp_cells = lane.state_tokens; }
            }
            return;
        }
        mtp_sampled_round_ = sampled;
        if (sampled) { stage_mtp_samplers(lanes, s); }
        run_mtp_draft_steps(batch, steps, sampled);
        CUDA_CHECK(cudaMemcpyAsync(mtp_host(mtp_io_.drafts), mtp_device(mtp_io_.drafts), 4ULL * steps * batch,
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(mtp_host(mtp_io_.logprobs), mtp_device(mtp_io_.logprobs), 4ULL * steps * batch,
                                   cudaMemcpyDeviceToHost, s));
        if (while_drafting) {
            device_.flush();
            while_drafting();
        }
        device_.synchronize();
        read_mtp_drafts(lanes, steps, unwritten, sampled);
    }

    // Sampled drafts when a row samples (greedy rows draft the argmax either way).
    [[nodiscard]] bool mtp_sampled(std::span<const std::uint32_t> lanes) const {
        return sampled_drafts_ && std::any_of(lanes.begin(), lanes.end(), [&](std::uint32_t lane) {
                   return lanes_[lane].sampling.temperature > 0.0F;
               });
    }

    // A draft round's io (everything before mtp_io_.drafts), staged and uploaded on `stream`: each
    // row's anchor (its last committed token), the cells and RoPE positions of its mtp_k_ steps from
    // its pending cell (clamped to its last mapped position), its state slot and table row.
    void stage_mtp_draft(std::span<const std::uint32_t> lanes, cudaStream_t stream) {
        const auto batch = static_cast<std::int32_t>(lanes.size());
        for (std::int32_t b = 0; b < batch; ++b) {
            const Lane& lane = lanes_[lanes[b]];
            const std::int32_t cell  = static_cast<std::int32_t>(lane.state_tokens) - 1;
            const std::int32_t limit = mtp_last_cell(lane);
            mtp_host(mtp_io_.ids)[b] = lane.history.back();
            for (std::int32_t j = 0; j < mtp_k_; ++j) {
                const std::int32_t at = std::min(cell + j, limit);
                mtp_host(mtp_io_.cells)[j * batch + b] = at;
                const std::size_t step = 3ULL * static_cast<std::size_t>(batch) * j;
                stage_rope_value(rope_of(lane.rope, static_cast<std::uint32_t>(at)),
                                 std::span<std::int32_t>(mtp_host(mtp_io_.rope_cells + step), 3ULL * batch), batch, b);
                stage_rope_value(block_start_rope(lane.rope, static_cast<std::uint32_t>(at), static_cast<std::uint32_t>(r_)),
                                 std::span<std::int32_t>(mtp_host(mtp_io_.block_rope_cells + step), 3ULL * batch), batch, b);
            }
            mtp_host(mtp_io_.slots)[b] = static_cast<std::int32_t>(lanes[b]);
            mtp_host(mtp_io_.rows)[b]  = static_cast<std::int32_t>(lanes[b]);
            mtp_cumulative_threshold_[static_cast<std::size_t>(b)] = lane.mtp_cumulative.threshold;
        }
        // The threshold the gated one-row graph compares with (read_mtp_drafts cuts with the same).
        std::memcpy(mtp_host(mtp_io_.cumulative), &mtp_cumulative_threshold_[0], sizeof(float));
        upload_pinned(mtp_device_.p, mtp_host_.data(), 4ULL * mtp_io_.drafts, stream);
    }

    // The lane's last mapped position: its shared prefix pages, then its private ones.
    [[nodiscard]] static std::int32_t mtp_last_cell(const Lane& lane) {
        return static_cast<std::int32_t>(lane.prefix.page_base + lane.pages.size()) * kPagedKVPageSize - 1;
    }

    // The rows' samplers for the draws inside the draft graph, uploaded on `stream` (verify uploads
    // its own, with grammar masks).
    void stage_mtp_samplers(std::span<const std::uint32_t> lanes, cudaStream_t stream) {
        auto* configs = reinterpret_cast<ops::SamplingConfig*>(mtp_host(mtp_io_.configs));
        for (std::size_t b = 0; b < lanes.size(); ++b) {
            configs[b]           = lanes_[lanes[b]].sampling;
            configs[b].mask      = {};
            configs[b].nonfinite = nullptr; // a draft's selection never fails the request
        }
        upload_pinned(mtp_device(mtp_io_.configs), configs, sizeof(ops::SamplingConfig) * lanes.size(), stream);
    }

    // A one-row argmax round verifies its drafts only up to its cut (with --draft-tokens auto the cumulative
    // cut, MtpCumulative; with a fixed length the first draft below --spec-min-p), so a draft step runs only
    // while every earlier draft cleared it: the device applies the host's cut (the same comparisons) and
    // skips the steps whose drafts it would discard. A skipped step leaves its draft and confidence words
    // stale, beyond the cut that reads them. (Design §19.3.27: at --spec-min-p, 34 % of the steps of
    // mixed-topic MTP 4 rounds, decode +2.2 %.)
    [[nodiscard]] bool mtp_draft_gated(std::int32_t batch, std::int32_t steps, bool sampled) const noexcept {
        return !sampled && batch == 1 && steps > 1 && (options_.auto_draft_length || std::isfinite(draft_min_logprob_));
    }

    DecodeGraph& mtp_draft_graph(std::int32_t batch, std::int32_t steps, bool sampled) {
        if (mtp_draft_gated(batch, steps, sampled)) { return mtp_gated_graphs_[static_cast<std::size_t>(steps - 1)]; }
        auto& graphs = sampled ? mtp_sampled_graphs_ : mtp_draft_graphs_;
        return graphs[static_cast<std::size_t>(batch - 1) * mtp_k_ + (steps - 1)];
    }

    // The draft round's `steps` chained steps over its staged io and chain columns.
    void run_mtp_draft_steps(std::int32_t batch, std::int32_t steps, bool sampled) {
        const cudaStream_t s = device_.stream;
        const Tensor slot_tensor(mtp_device(mtp_io_.slots), DType::I32, {batch});
        const Tensor row_tensor(mtp_device(mtp_io_.rows), DType::I32, {batch});
        Tensor chain(mtp_chain_.p, DType::BF16, {width_, batch});
        Tensor anchors(mtp_device(mtp_io_.ids), DType::I32, {batch});
        const auto* samplers = reinterpret_cast<const ops::SamplingConfig*>(mtp_device(mtp_io_.configs));
        const auto draft_step = [&](std::int32_t j) {
            Tensor drafts(mtp_device(mtp_io_.drafts + static_cast<std::size_t>(j) * batch), DType::I32, {batch});
            const std::size_t step = 3ULL * static_cast<std::size_t>(batch) * j;
            // Sampled drafts: step j's top-rank scratch and proposal planes.
            const auto plane = [&](std::size_t offset, std::int32_t rows, DType type) {
                return sampled
                           ? Tensor(mtp_device(offset + static_cast<std::size_t>(rows) * batch * j), type, {rows, batch})
                           : Tensor{};
            };
            constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
            forward_->run_mtp({.residuals    = chain,
                               .ids          = j == 0 ? anchors
                                                      : Tensor(mtp_device(mtp_io_.drafts + static_cast<std::size_t>(j - 1) * batch),
                                                               DType::I32, {batch}),
                               .positions    = Tensor(mtp_device(mtp_io_.cells + static_cast<std::size_t>(j) * batch),
                                                      DType::I32, {batch}),
                               .rope_positions   = Tensor(mtp_device(mtp_io_.rope_cells + step), DType::I32, {batch, 3}),
                               .block_start_rope = Tensor(mtp_device(mtp_io_.block_rope_cells + step), DType::I32, {batch, 3}),
                               .slots        = slot_tensor,
                               .table_rows   = row_tensor,
                               .batch        = batch,
                               .width        = 1,
                               .kv_only      = false,
                               .residual_out = chain,
                               .drafts       = drafts,
                               .draft_logprobs =
                                   Tensor(mtp_device(mtp_io_.logprobs + static_cast<std::size_t>(j) * batch), DType::FP32,
                                          {1, batch}),
                               .sample_configs   = sampled ? samplers : nullptr,
                               .draft_step       = static_cast<std::uint32_t>(j),
                               .sample_rows      = plane(mtp_io_.sample_rows, kSampledDraftRanks, DType::I32),
                               .sample_logprobs  = plane(mtp_io_.sample_logprobs, kSampledDraftRanks, DType::FP32),
                               .draft_candidates = plane(mtp_io_.draft_candidates, C, DType::I32),
                               .draft_q          = plane(mtp_io_.draft_q, C, DType::FP32)});
        };
        DecodeGraph& graph = mtp_draft_graph(batch, steps, sampled);
        if (mtp_draft_gated(batch, steps, sampled)) {
            replay_gated(graph, steps, draft_step,
                         [&](std::int32_t j, cudaGraphConditionalHandle next) {
                             if (options_.auto_draft_length) {
                                 // Steps 0..j's product against the round's threshold word (one row).
                                 launch_graph_gate_product(reinterpret_cast<const float*>(mtp_device(mtp_io_.logprobs)),
                                                           1, j, kMtpCumulativeBins,
                                                           reinterpret_cast<const float*>(mtp_device(mtp_io_.cumulative)),
                                                           next, s);
                                 return;
                             }
                             const auto* confidence =
                                 reinterpret_cast<const float*>(mtp_device(mtp_io_.logprobs + static_cast<std::size_t>(j)));
                             launch_graph_gate(confidence, draft_min_logprob_, next, s);
                         });
        } else {
            replay(graph, [&] {
                for (std::int32_t j = 0; j < steps; ++j) { draft_step(j); }
            });
        }
    }

    // A draft round's readout once its copies have landed: each row's first `steps` drafts and its
    // confident count, and with `unwritten` its pending cell written.
    void read_mtp_drafts(std::span<const std::uint32_t> lanes, std::int32_t steps, bool unwritten, bool sampled) {
        const auto batch = static_cast<std::int32_t>(lanes.size());
        for (std::int32_t b = 0; b < batch; ++b) {
            Lane& lane = lanes_[lanes[b]];
            if (unwritten && lane.mtp_live) { lane.mtp_cells = lane.state_tokens; }
            for (std::int32_t j = 0; j < steps; ++j) {
                mtp_drafts_[b][static_cast<std::size_t>(j)] = mtp_host(mtp_io_.drafts)[j * batch + b];
            }
            // The row's confident drafts: those before the first chain product below the staged
            // threshold with --draft-tokens auto, else before the first below draft_min_logprob_ (the
            // device gate's comparison for a gated one-row round); every sampled draft
            // with sampled-mtp-drafts (a sampled proposal's acceptance does not follow the head's top
            // probability, and its rounds were measured faster without a cut).
            mtp_confident_[b] = steps;
            if (sampled && lane.sampling.temperature > 0.0F) { continue; }
            const auto* logprobs = reinterpret_cast<const float*>(mtp_host(mtp_io_.logprobs));
            auto& kept           = mtp_draft_logprobs_[static_cast<std::size_t>(b)];
            for (std::int32_t j = 0; j < steps; ++j) { kept[static_cast<std::size_t>(j)] = logprobs[j * batch + b]; }
            for (std::int32_t j = 0; j < steps; ++j) {
                const bool cut = options_.auto_draft_length
                                     ? graph_gate_product(logprobs + b, batch, j, kMtpCumulativeBins) <
                                           mtp_cumulative_threshold_[static_cast<std::size_t>(b)]
                                     : logprobs[j * batch + b] < draft_min_logprob_;
                if (cut) {
                    mtp_confident_[b] = j;
                    break;
                }
            }
        }
    }

    // TEMPORARY (INFERNIX_TMP_CONTINUING_PROMPT, CF-01): the not-live column flags of a continuing turn's
    // prefill call, and how many such calls skipped the cache's scoring (reported at each release).
    std::vector<std::uint8_t> prompt_silent_;
    std::uint64_t continuing_calls_ = 0;

    // After a verification round's commit: the drafter's cells of the verified window from its
    // residuals and committed tokens (index-key tails advance by the committed count), and each
    // row's last committed residual becomes its pending cell, already written.
    void mtp_catch_up(std::span<const SequenceHandle> rows, std::int32_t W, const std::int32_t* commit) {
        const cudaStream_t s     = device_.stream;
        const auto batch         = static_cast<std::int32_t>(rows.size());
        const std::size_t column = 2ULL * width_;
        for (std::int32_t b = 0; b < batch; ++b) {
            const std::int32_t k = commit[b];
            for (std::int32_t j = 0; j < W; ++j) {
                mtp_host(mtp_io_.up_ids)[b * W + j] =
                    j < k ? pending_tokens_[static_cast<std::size_t>(b * W + j)] : pending_tokens_[static_cast<std::size_t>(b * W)];
            }
        }
        upload_pinned(mtp_device(mtp_io_.up_ids), mtp_host(mtp_io_.up_ids), 4ULL * batch * W, s);
        replay(mtp_catch_graph(batch, W), [&] { mtp_catch_body(batch, W); });
        for (std::int32_t b = 0; b < batch; ++b) {
            const std::int32_t k = commit[b];
            const auto lane      = ContractAccess::lane(rows[static_cast<std::size_t>(b)]);
            if (k < 1) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(saved_column(lane).data,
                                       static_cast<const std::byte*>(mtp_residuals_.p) + column * (b * W + k - 1),
                                       column, cudaMemcpyDeviceToDevice, s));
            lanes_[lane].mtp_cells = lanes_[lane].state_tokens;
        }
    }

    // Samples the next token of each row from read_logits (row b = column b) into pending_tokens_.
    void sample(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions) {
        const cudaStream_t s = device_.stream;
        const auto batch     = static_cast<std::int32_t>(lanes.size());
        // The sampler reads the FP32 logits, or BF16 (design §16.5); a constraint masks them in place (the prompt
        // readout has read them first).
        Tensor logits = read_logits(batch);
        auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
        auto* sample_positions = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
        for (std::int32_t b = 0; b < batch; ++b) {
            configs[b]          = lanes_[lanes[b]].sampling;
            configs[b].mask     = grammar_mask(static_cast<std::size_t>(b), {});
            reasoning_ban(static_cast<std::size_t>(b), configs[b]);
            sample_positions[b] = positions[b];
        }
        upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
        upload_pinned(sample_pos_.p, sample_positions, 4ULL * batch, s);
        const bool constrained = stage_constraints(lanes, 1);
        if (constrained) { constrain(logits, nullptr); }
        Tensor out(sampled_.p, DType::I32, {batch});
        Tensor logical(sample_pos_.p, DType::I32, {batch});
        {
            auto scope = work_->scope();
            ops::sample(logits, out, token_domain_, static_cast<const ops::SamplingConfig*>(configs_.p), logical,
                        ops::kSamplePurposeDecode, *work_, s);
        }
        CUDA_CHECK(cudaMemcpyAsync(host_sampled_.data(), sampled_.p, 4ULL * batch, cudaMemcpyDeviceToHost, s));
        device_.synchronize();
        check_device_error();
        const auto* tokens = static_cast<const std::int32_t*>(host_sampled_.data());
        for (std::int32_t b = 0; b < batch; ++b) { pending_tokens_[b] = tokens[b]; }
        if (constrained) {
            for (std::int32_t b = 0; b < batch; ++b) {
                take_constraint_draws(lanes_[lanes[b]], static_cast<std::size_t>(b),
                                      std::span<const std::int32_t>(&pending_tokens_[b], 1));
            }
        }
    }

    const execution::Parameters& parameters_;
    // Each stored layer's parameters, in layer order. With a loop adapter parameters_.layers holds one entry a visit
    // (a core layer once a pass, every copy reading that layer's banks), while the expert residency, tiers, stream and
    // CPU service index stored layers: they take the visit that leaves each stored layer's output.
    [[nodiscard]] std::vector<const execution::BlockParameters*> stored_layer_parameters() const {
        std::vector<const execution::BlockParameters*> out;
        out.reserve(c_.stored_layers());
        for (std::uint32_t l = 0; l < c_.stored_layers(); ++l) { out.push_back(&parameters_.layers.at(c_.visit_of(l))); }
        return out;
    }
    DeviceContext& device_;
    const TextConfig& c_;
    ProgramOptions options_;
    NgramVolume volume_;
    NgramHash hash_;
    DeviceLayout plan_;
    // The one device block every allocate() call carves from (ProgramDevicePlan::block), and how much of it is carved;
    // declared before the buffers and pools that view it, so it is freed after them.
    DeviceBuffer block_;
    std::uint64_t block_carved_ = 0;
    std::unique_ptr<VramBudgetSource> vram_;
    VramSizing sizing_;
    std::mutex vram_mutex_; // the control law, the waker and the cache size the monitor reads
    std::optional<VramControl> control_;
    std::function<void()> waker_;
    std::uint32_t frames_now_ = 0, startup_frames_ = 0;
    std::uint64_t bank_host_bytes_ = 0; // every routed expert's record in host memory (memory())
    std::uint64_t pool_now_   = 0;
    bool low_frames_warned_   = false;
    bool pressure_warned_     = false;
    Clock::time_point vram_epoch_{};

    std::int32_t vocab_ = 0, token_domain_ = 0, chunk_ = 0, columns_ = 0;
    std::int32_t loaded_chunk_ = 0; // the chunk fitted at load, the most a runtime re-fit may restore
    // The chunk the cache lends with the KV pool at its capacity (fit_wide_work_to_cache): the
    // reproducible route's, and the narrowest the pool's growth cuts the default route's to; and the
    // one the nominal cache lends there (nominal_snapshot), which the reproducible route's matches
    // unless the launch's cache is smaller.
    std::int32_t smallest_chunk_ = 0;
    std::int32_t nominal_chunk_  = 0;
    std::int32_t width_ = 0, span_ = 0, di_ = 0, r_ = 0;
    std::uint32_t kv_pages_ = 0;

    // ---------------------------------------------------------------- prefix cache (prefix_program.cpp)
    void create_prefix_cache();
    // A lane index meaning "no lane yet" (a quote before the Engine picks the destination).
    static constexpr std::uint32_t kNoLane = 0xFFFFFFFFU;
    // The root start of a request with a prefix cache: every page reserved, the cold call grid.
    PrefixSelection prefix_root(const qwen3_5::PreparedPromptData& prompt, const BasePlanImpl& base) {
        PrefixSelection root;
        root.need = binding_pages(base, static_cast<std::uint32_t>(prompt.token_ids.size()));
        root.plan = plan_prefill(prompt, 0, {}, base.reuse);
        return root;
    }
    // `resume`: a paused request's binding or quote (its deepest state, and its first binding's PrefixFollow).
    std::optional<PrefixSelection> prefix_select(const qwen3_5::PreparedPromptData& prompt, const BasePlanImpl& base,
                                                 std::uint32_t lane, const ResumeStateImpl* resume = nullptr);
    void pc_make_room(std::uint32_t pages);
    // Whether a binding on lane `index` needing `pages` (its selection pinned) can get them from the cache: every
    // evictable cached page, those only in-flight transfers hold once they land, and the pool's growth. Always
    // while no other lane holds KV, as every cached page can then go. Otherwise the binding makes no room and
    // reports its shortage with reclaim_cache false: the Engine pauses a resident for a resume or defers a fresh
    // request, instead of evicting the request's own cached history for nothing (source_policy.h).
    [[nodiscard]] bool binding_room_possible(std::uint32_t index, std::uint32_t pages) const noexcept {
        if (!prefix_) { return true; }
        bool resident = false;
        for (std::uint32_t other = 0; other < lanes_.size(); ++other) {
            resident = resident || (other != index && lanes_[other].phase != Phase::Free);
        }
        const runtime::prefix_cache::PrefixCacheIndex& cache = prefix_->index();
        return !resident || static_cast<std::uint64_t>(pages) <=
                                static_cast<std::uint64_t>(pool_->available_pages()) + cache.device_evictable_blocks() +
                                    cache.device_transfer_held_blocks() + kv_grow_pages();
    }
    // Whether a fresh prompt reusing `reuse` tokens should wait for a prefilling sibling's snapshot
    // inside their shared prefix; plans that snapshot as a boundary tap of the sibling when so.
    bool prefix_await_sibling(const qwen3_5::PreparedPromptData& prompt, std::uint32_t reuse);
    // A restore batch prefetching a waiting request's blocks (none once it has landed).
    std::optional<prefix::RestoreTicket> prefetch_ticket_;
    [[nodiscard]] bool prefetch_landing() const noexcept {
        return prefetch_ticket_ && !prefix_->restore_events(*prefetch_ticket_).empty();
    }

public:
    std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan& base, bool spare_only);
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept;
    void hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                           std::span<const ResumeState* const> resumes);
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept;
    // Without free cache resume a request resumes only from prefill state on the prefill-chunk grid.
    [[nodiscard]] std::uint32_t hybrid_resume_grid() const noexcept { return resume_grid(); }
    // The SSD tier (hybrid-prefix-cache-spec §5.7).
    bool hybrid_poll_storage() { return prefix_ && prefix_->poll_ssd(); }
    [[nodiscard]] bool hybrid_source_pending() const noexcept { return prefix_ssd_wait_; }
    [[nodiscard]] bool hybrid_storage_due() const noexcept { return prefix_ && prefix_->ssd_due(); }
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> hybrid_storage_retry_at() const noexcept {
        return prefix_ ? prefix_->ssd_retry_at() : std::nullopt;
    }

private:
    void prefix_pin(const PrefixSelection& selection);
    void prefix_unpin(const PrefixSelection& selection) noexcept;
    // `resumed`: a paused request's binding, whose hit adds no GDSF frequency (PrefixCacheIndex::note_hit).
    void prefix_activate(Lane& lane, std::uint32_t index, const PrefixSelection& selection,
                         DeviceKVPageReservation& reservation, std::uint32_t pages, bool resumed);
    [[nodiscard]] std::uint32_t prefix_frontier(const Lane& lane, bool finishing) const noexcept;
    void prefix_publish(Lane& lane, std::uint32_t frontier);
    // `resume_point`: a paused lane's frontier, admitted over any unpinned retained snapshot.
    // False when the Host tier had no room for the capture now.
    bool prefix_capture(Lane& lane, std::uint32_t index, runtime::prefix_cache::SnapshotKind kind, bool hand_over_tail,
                        bool resume_point = false);
    // Starts the Host writes of the lane's blocks below a tap taken at F (continuous write-through).
    void prefix_write_through(Lane& lane, std::uint32_t F);
    // Makes a tap refused for room at boundary B due again at the next call boundary.
    void prefix_retry_tap(Lane& lane, std::uint32_t B, bool forward);
    // Whether a capture was published to the index since the last call (PrefillProgress::snapshot_published): the
    // captures are Host-born and land after the unit that took them, so each prefill unit's end polls for them. A
    // few event queries a unit; nothing waits.
    [[nodiscard]] bool prefix_publications_observed() {
        if (!prefix_) { return false; }
        prefix_->poll();
        const prefix::PrefixCacheCounters& count = prefix_->counters();
        const std::uint64_t now                  = count.taps_created + count.endpoints_created;
        return std::exchange(prefix_publications_seen_, now) != now;
    }
    std::uint64_t prefix_publications_seen_ = 0;
    // The capture of the lane's state at frontier F (the lane's published path reaches F's anchor);
    // `mtp_written`: the MTP cell F - 1 is final.
    [[nodiscard]] prefix::PrefixCache::Capture prefix_capture_at(Lane& lane, std::uint32_t F,
                                                                 runtime::prefix_cache::SnapshotKind kind,
                                                                 bool hand_over_tail, bool mtp_written);
    // Records a capture the cache accepted as the lane's latest.
    void prefix_captured(Lane& lane, std::uint64_t id, std::uint32_t F);
    // Removes the lane's taps realized at the call boundary B before calls[next_call]; returns whether
    // any was, and sets `boundary` when one is a boundary tap and `forward` when one is a forward tap.
    bool prefix_take_taps(Lane& lane, std::uint32_t B, std::size_t next_call, bool& boundary, bool& forward);
    // Whether a tap realized at B is captured past the lineage's deepest snapshot at `deepest`: a block
    // past it, or a forward tap (PlannedTap::forward) anywhere past it.
    [[nodiscard]] static bool prefix_tap_far_enough(std::uint32_t deepest, std::uint32_t B, bool forward) noexcept {
        return B >= deepest + runtime::prefix_cache::kBlockTokens || (forward && B > deepest);
    }
    void prefix_after_prefill_call(Lane& lane, std::uint32_t index, bool last);
    // `pausing`: the lane is paused (start_pause), so its frontier is its resume point.
    void prefix_finish(Lane& lane, std::uint32_t index, bool pausing = false);
    // Releases the lane's pins; a lane marked `withdraw` withdraws what it published (prefix_withdraw).
    void prefix_release(Lane& lane) noexcept;
    void prefix_withdraw(Lane& lane) noexcept;
    // Entries withdrawn after a non-finite failure that another lane or a transfer still pinned
    // (hybrid-prefix-cache-spec §7.8): every later lane release retries them.
    runtime::prefix_cache::Withdrawal prefix_withdrawal_;
    // The cumulative Vision key of every item of the prompt: the key of each block after it.
    [[nodiscard]] static std::uint64_t prefix_trailing_extra(const qwen3_5::PreparedPromptData& prompt);
    // Every Vision item's token span: no tap and no resume lies strictly inside one.
    [[nodiscard]] static std::vector<runtime::prefix_cache::TapExclusion>
    prefix_exclusions(const qwen3_5::PreparedPromptData& prompt);
    [[nodiscard]] std::optional<runtime::prefix_cache::SnapshotRef> prefix_resident(const Lane& lane) const;
    [[nodiscard]] std::array<std::span<const cudaEvent_t>, 2> prefix_waits(const Lane& lane) const noexcept;
    void mtp_flush_cell(Lane& lane, std::uint32_t index);

public:
    // Persistence of the Host tier (--prefix-cache-file).
    runtime::prefix_cache::PersistResult attach_prefix_cache_file(const std::filesystem::path& path, std::string fingerprint,
                                                    const StartupObserver& observer);
    void save_prefix_cache_for_shutdown() noexcept;
    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> prefix_shutdown_save() const { return prefix_shutdown_save_; }
    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> save_prefix_cache_now(const CancellationView& abandoned);

private:
    std::filesystem::path prefix_file_;
    std::string prefix_fingerprint_;
    std::optional<runtime::prefix_cache::PersistResult> prefix_shutdown_save_;
    std::uint64_t prefix_saved_writes_ = 0; // host_write_bytes at the last save or load
    std::uint64_t prefix_saves_        = 0; // periodic saves of the attached file that succeeded

public:
    [[nodiscard]] HybridPrefixCacheStats prefix_stats() const noexcept;

private:
    // The prompt's prefill calls from `frontier`, and with `taps` the prefix taps they realize. A
    // nonzero `branch` (past the frontier) adds an exact boundary tap there: where the prompt leaves
    // a cached path (prefix_select).
    [[nodiscard]] prefix::CallPlan plan_prefill(const qwen3_5::PreparedPromptData& prompt, std::uint32_t frontier,
                                                std::span<const std::uint32_t> existing, bool taps,
                                                std::uint32_t branch = 0,
                                                PrefixFollow follow = PrefixFollow::Unknown) const;
    // A branch tap (prefix_select) needs the prompt to share at least this many cached tokens past
    // its resume frontier: what a later prompt diverging further along re-prefills without it.
    static constexpr std::uint32_t kBranchTapMinTokens = 1024;
    DeviceBuffer state_backing_, ple_backing_, tails_backing_, kv_backing_, staging_;
    DeviceBuffer vision_window_;   // the resident mode Vision encode window (vision_lend), else empty
    bool vision_window_held_ = false; // a lane holds it (its handoff, or handoff and pass)
    // The vq2/k4v2 exact window (design §19.3.15), every KV layer and lane.
    DeviceBuffer window_backing_;
    prefix::KvWindowGeometry window_geometry_;

    // ---- the host-to-device link (design §19.3.12: bandwidth-dependent choices follow the machine) ----
    // The rate at which the prefill and prefix cost constants were fitted (RTX 5090 at PCIe 5.0 x8).
    static constexpr double kReferenceLinkBytesPerSecond = 27.5e9;
    double link_bytes_per_second_ = kReferenceLinkBytesPerSecond;
    // Measures the link once, by copying expert records from the pinned banks (the SSD tier's pinned
    // slots when the banks stay in the artifact) into the staging slots before any call uses them
    // (or takes ProgramOptions::link_bytes_per_second), and
    // rescales the link-bound costs: the prefix cost's restore rate and the walk-span cost (one pass
    // of the experts over the link).
    void measure_link() {
        {
            std::vector<const ExpertBank*> banks;
            for (const execution::BlockParameters* stored : stored_layer_parameters()) { banks.push_back(stored->moe.bank); }
            if (const std::string csf = runtime::expert_offload::csf_summary(banks); !csf.empty()) {
                diagnostic(csf, DiagnosticLevel::Debug);
            }
        }
        double rate = options_.link_bytes_per_second;
        const void* source = parameters_.layers.front().moe.bank->planes.records;
        if (source == nullptr && tier_) { source = tier_->slot_bytes(0); }
        if (rate <= 0.0 && source != nullptr && staging_.p != nullptr && plan_.staging > 0) {
            rate = measure_h2d_bytes_per_second(source, staging_.p, plan_.staging, 3);
        }
        if (rate <= 0.0) { return; } // no frames to probe with: keep the reference rate
        link_bytes_per_second_ = rate;
        options_.prefix_cost.h2d_bytes_per_second = rate;
        options_.prefix_span_seconds *= kReferenceLinkBytesPerSecond / rate;
        if (prefix_) { prefix_->index().set_cost(options_.prefix_cost); }
        char text[256];
        std::snprintf(text, sizeof(text),
                      "PCIe link to the GPU: %.1f GB/s%s; decode promotes every %llu tokens; prefill CPU split up to "
                      "%d columns",
                      rate / 1e9, options_.link_bytes_per_second > 0.0 ? " (fixed)" : " measured",
                      static_cast<unsigned long long>(promotion_interval()),
                      options_.prefill_cpu_split ? split_columns() : 0);
        diagnostic(text, DiagnosticLevel::Debug);
    }

    // ---- the CPU expert team's rates (design §19.3.12) ----
    // For cpu_expert_workers workers, measured at startup while the link copies records (the staging's
    // DRAM reads compete with the CPU's): experts per second on one-column jobs (memory-bound, as
    // decode's misses are) and expert columns per second on 8-column jobs (the narrow route's widest).
    // The decode miss divisor and the prefill CPU split both use them. They are measured once the
    // experts' warm start is done, on the pinned banks or the SSD tier's filled RAM copies; until then
    // (and without any host record) the reference rates stand (ProgramOptions::cpu_split_*_rate, the
    // i9-13900K at 6 workers on NVFP4 records).
    double cpu_expert_rate_ = 0.0; // 0 until measured
    double cpu_column_rate_ = 0.0;
    // Decode and verification misses' own rates where their arithmetic differs from prompt calls'
    // (split_cpu_rate_classes); 0 until measured, then cpu_decode_*_rate() reads them.
    double cpu_decode_expert_rate_ = 0.0;
    double cpu_decode_column_rate_ = 0.0;
    // What an EngineHost's pool files this artifact's records and measurements under: "qwen4_exp:" and the artifact
    // id in hex. The prefix keeps the family's name before the rename to `qwen4`: it is part of the key saved in the
    // `.cpu-rates` file beside the expert state, which a changed prefix would no longer match.
    [[nodiscard]] std::string pool_identity() const {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string identity = "qwen4_exp:";
        for (const std::byte b : parameters_.model.info().artifact_id) {
            identity += kHex[std::to_integer<unsigned>(b) >> 4U];
            identity += kHex[std::to_integer<unsigned>(b) & 15U];
        }
        return identity;
    }
    // One reading (nullopt without expert records in RAM), and the readings until they settle
    // (runtime/expert_offload/placement.h settle_cpu_rates) with their report.
    // `decode_class`: decode and verification calls' arithmetic where it differs from prompt calls' (else theirs).
    [[nodiscard]] std::optional<runtime::expert_offload::CpuRateReading> measure_cpu_rate(std::uint64_t record_stride,
                                                                                        bool decode_class);
    [[nodiscard]] runtime::expert_offload::SettledCpuRates settle_cpu_rates_for(std::uint64_t record_stride,
                                                                                bool decode_class);
    void measure_cpu_rate_settled(std::uint64_t record_stride);
    // Whether decode and verification calls' CPU-served misses take another arithmetic than prompt calls': a W4A4
    // bank's W4A16 decode (MoeConfig::a16_decode), or 8-bit expert routes in prompt calls alone
    // (ForwardFastPaths::a8_experts_prompts_only). Each class then has its own rates.
    [[nodiscard]] bool split_cpu_rate_classes() const noexcept {
        return c_.moe.a16_decode || options_.fast_paths.a8_experts_prompts_only;
    }
    // Prompt calls' rates (the prefill CPU split), and the decode miss split's.
    [[nodiscard]] double cpu_expert_rate() const noexcept {
        return cpu_expert_rate_ > 0.0 ? cpu_expert_rate_ : options_.cpu_split_expert_rate;
    }
    [[nodiscard]] double cpu_column_rate() const noexcept {
        return cpu_column_rate_ > 0.0 ? cpu_column_rate_ : options_.cpu_split_column_rate;
    }
    [[nodiscard]] double cpu_decode_expert_rate() const noexcept {
        return split_cpu_rate_classes() && cpu_decode_expert_rate_ > 0.0 ? cpu_decode_expert_rate_ : cpu_expert_rate();
    }
    [[nodiscard]] double cpu_decode_column_rate() const noexcept {
        return split_cpu_rate_classes() && cpu_decode_column_rate_ > 0.0 ? cpu_decode_column_rate_ : cpu_column_rate();
    }

    // The share of a decode call's misses the PCIe stage keeps, misses / d, from C t (C experts per
    // second on the CPU, t seconds per record on the link): d = floor(1.65 + C t). The balance point
    // of the two parts is d = 1 + C t; the measured fastest divisors (2026-10-09, x8) put the
    // switches between them: C t = 1.5-1.7 at 6 workers (d = 3; d = 2 loses 9 % MTP), 1.0 at 3 and
    // 0.7-0.8 at 2 (d = 2; d = 3 loses 4-12 %), so d steps from 2 to 3 at C t = 1.35, midway, and
    // the startup measurement's noise (± 7 %) stays clear of it; x16 gives 2. A whole divisor, as a
    // fractional share flips calls' splits at floor(M share) between startups (3 workers: 100.8
    // against 107.5 tok/s). A positive cpu_pcie_divisor fixes d (one_column_divisor below
    // overrides d in a GGUF import's one-column calls).
    // The CPU expert team's workers: a GGUF import's banks take their own count (ProgramOptions), and
    // their CPUs (both from INFERNIX_TMP_CPU_PLACEMENT when set; the engine thread stays unpinned).
    runtime::expert_offload::CpuPlacement placement_;
    [[nodiscard]] std::uint32_t cpu_workers() const noexcept { return placement_.workers; }

    // INFERNIX_TMP_LINK_SHARE (Strata's L / (L + 1.85 R), R = C x the record's bytes): the link's share
    // of a call's misses in 256ths instead of misses / d (0: the divisor rule; a fixed d wins).
    // Without the switch, NVFP4 W4A16 banks take the share form of the 122B's split (placement.h
    // decode_link_share_256): FP4-Local's 67/256 against the divisor rule's 1/3, with the tensor-core narrow experts,
    // decoded the community struct fixture +6.3 %, short context +5.4 % and after a 16K prompt +0.1 % (DFlash2 auto,
    // three interleaved pairs each, every struct and short-context pair ahead, 2026-10-30; with the dp4a experts the
    // rule had been level or ahead). INFERNIX_TMP_LINK_SHARE=divisor keeps them on the divisor rule. GGUF banks keep
    // the rule (unmeasured), W4A4 banks the rule below eight columns (wide_link_share).
    [[nodiscard]] int pcie_share() const noexcept {
        if (options_.cpu_pcie_divisor > 0) { return 0; }
        const auto& switches = temporary_switches::offload();
        const auto& bank     = *parameters_.layers.front().moe.bank;
        const auto record    = static_cast<double>(bank.planes.record_stride);
        const bool a16_decode = bank.activation == ops::offloaded_moe::ExpertActivation::kA16 || c_.moe.a16_decode;
        if (switches.link_share == temporary_switches::OffloadSwitches::LinkShare::kDivisor && a16_decode &&
            bank.planes.gate_up_format == QType::NVFP4_MUL) {
            return runtime::expert_offload::decode_link_share_256(link_bytes_per_second_, cpu_decode_expert_rate(), record);
        }
        return runtime::expert_offload::link_share_256(switches, link_bytes_per_second_, cpu_decode_expert_rate(), record);
    }

    // The link's share in 256ths of the host-memory misses of decode calls of at least `from` columns, and `from`
    // (MoeCpuChannel::wide_share, wide_share_from); {0, 0}: every width takes pcie_share / pcie_divisor. NVFP4 banks
    // keep 51/256 of a call's misses on the link from eight columns instead of their one-column rule (W4A4 the divisor
    // rule's 1/3, W4A16 the share form's 67/256 on FP4-Local): a CPU expert's cost past its first column is its
    // compute, which the one-column rate the rules take hides (team bench, 2026-11-02, one worker: W4A4 a column 128 us
    // past the first, against 205 us for a one-column expert), so wide verification rounds give the CPU more.
    // FP4-Local, DFlash2 auto, three interleaved pairs each (2026-11-02). --expert-a4-activations against the divisor
    // rule: 61/256 struct +3.6 % (every pair), after a 16K prompt +0.7 %, conv +0.3 %; from six columns after 16K
    // -0.4 %; 41/256 struct +1.3 %; 73/256 at every width struct +4.1 % but after 16K -0.6 % (every pair); with the
    // vector CPU kernels 51/256 level with 61/256 and 72/256 struct -1.3 %. W4A16 against the share form: 51/256 struct
    // +2.5 %, conv +0.7 % (every pair), after 16K level; 61/256 struct +1.6 %. Dense8 against the divisor rule: struct
    // +4.3 % (every pair), after 16K +1.7 %, conv +0.5 %. Block-FP8 banks (the official FP8 import; their CPU team is
    // memory-bound at one column, §19.3.47) take the same 51/256 against their divisor rule's 1/3 (candidates IP-10,
    // 2026-11-04; struct, DFlash2 auto, the same rounds and tokens): 60.42 -> 62.86 tok/s, four ABBA reps, every one
    // ahead; a sweep before it (two reps, the no-share arm first in both) 41 / 51 / 61 / 73 at +5.8 / +5.9 / +5.3 /
    // +4.3 %; their prompt split keeps nothing (split_wide_keep_below). GGUF banks keep their rule (share forms at
    // every width measured slower on IQ3_S, 2026-10-31). A fixed cpu_pcie_divisor or an INFERNIX_TMP_LINK_SHARE share leaves every width alone.
    [[nodiscard]] std::pair<std::int32_t, std::int32_t> wide_link_share() const {
        const auto& bank = *parameters_.layers.front().moe.bank;
        const bool fixed = options_.cpu_pcie_divisor > 0 ||
                           temporary_switches::offload().link_share != temporary_switches::OffloadSwitches::LinkShare::kDivisor;
        if (fixed) { return {0, 0}; }
        if (bank.planes.gate_up_format == QType::NVFP4_MUL || bank.planes.gate_up_format == QType::FP8_E4M3FN_B128) {
            return {kWideLinkShare256, ops::offloaded_moe::kMaxColumns};
        }
        return {0, 0};
    }
    static constexpr std::int32_t kWideLinkShare256 = 51;

    // The link's share in 256ths of an assisted prompt call's host-memory misses (calls past the decode width up to
    // kAssistMaxColumns; MoeCpuChannel::assist_share and its ramp), share 0: the wide share above. An NVFP4 W4A16 bank
    // on the exact CPU arithmetic (three byte products a weight: the team serves ~31K expert columns/s against W4A4's
    // ~59K) keeps kAssistLinkShare256 up to kAssistRampFrom columns, rising to kAssistLinkShareWide256 at 255: a wider
    // call gives each CPU expert more columns while its link cost stays one record. FP4-Local's default route, BF16
    // KV, -p N -n 1 from a warm state (2026-11-03, fixed shares at every width; 2-3 runs a point, rotated): against
    // the wide share's 51/256, 77/256 pp64 +28 %, pp128 +15 %; the best fixed share by width 77 at 32-64 columns (64
    // and 90 slower), 90 at 96-192 (pp96 330.6 -> 342.9 tok/s against 77, pp128 377.7 -> 393.0, pp192 408.9 ->
    // 471.4), 104 at 255 (464.7 -> 532.2; 90 509.2, 118 495.0); the ramp against the fixed 77, three runs, every
    // run ahead: pp96 +3.1 %, pp128 +7.0 %, pp192 +14.5 %, pp255 +15.7 %. In the slow CPU state seen that day (an
    // outside cause: identical work, normal startup probes, 35 % slower assisted calls) 118 led at 96-192 and 104 at
    // 255; the ramp's wider shares serve both. The bank's assisted calls past 255 columns (wide_assist) continue the
    // ramp's slope to their widest (149/256 at 575). An NVFP4 W4A4 bank (the 4-bit route, wide_assist) keeps
    // kA4AssistLinkShare256 at every width: FP4-Local --expert-a4-activations, fixed shares against its wide share's
    // 51/256 at 9-255 columns and against the gated stream past them (2026-11-04, two rotated runs): 38 / 51 / 64 / 77 /
    // 104 pp128 401.3 / 407.6 / 412.2* / 448.1* / 377.7 tok/s (51/256 404.5*; * the one undisturbed run; the 16-bit
    // ramp's 86/256 433.4), pp255 576.3 / 569.7 / 576.3 / 577.8 / 536.8 (574.2), pp384 691.2 / 692.9 / 690.6 / 692.4 /
    // 653.2 (streamed 438.5), pp575 797.7 / 798.3 / 796.9 / 796.8 / 795.5 (573.9); the 16-bit ramp's 122-149/256 at
    // 384-575 lost 17 % and 19 %. The other banks keep the wide share (unmeasured). A fixed cpu_pcie_divisor or an
    // INFERNIX_TMP_LINK_SHARE share leaves every width alone.
    struct AssistShare {
        std::int32_t share = 0, wide = 0, ramp_from = 0;
    };
    [[nodiscard]] AssistShare assist_link_share() const {
        const bool fixed = options_.cpu_pcie_divisor > 0 ||
                           temporary_switches::offload().link_share != temporary_switches::OffloadSwitches::LinkShare::kDivisor;
        if (fixed || !wide_assist()) { return {}; }
        if (parameters_.layers.front().moe.bank->activation == ops::offloaded_moe::ExpertActivation::kA4) {
            return {kA4AssistLinkShare256, kA4AssistLinkShare256, 0};
        }
        const int top  = assist_max_columns();
        const int wide = std::min(256, kAssistLinkShare256 + (kAssistLinkShareWide256 - kAssistLinkShare256) *
                                                                 (top - kAssistRampFrom) / (kAssistMaxColumns - kAssistRampFrom));
        return {kAssistLinkShare256, wide, kAssistRampFrom};
    }
    static constexpr std::int32_t kAssistLinkShare256     = 77;
    static constexpr std::int32_t kAssistLinkShareWide256 = 104;
    static constexpr std::int32_t kAssistRampFrom         = 64;
    static constexpr std::int32_t kA4AssistLinkShare256   = 77;

    [[nodiscard]] int pcie_divisor() const noexcept {
        if (options_.cpu_pcie_divisor > 0) { return options_.cpu_pcie_divisor; }
        const double record_seconds =
            static_cast<double>(parameters_.layers.front().moe.bank->planes.record_stride) / link_bytes_per_second_;
        return std::max(1, static_cast<int>(std::floor(1.65 + cpu_decode_expert_rate() * record_seconds)));
    }

    // Without speculation, a GGUF import's one-column calls (plain decode) take the round's divisor
    // by context (plain_divisor; 1 until the first round sets it). 0 (pcie_divisor) for other banks,
    // with speculation and when cpu_pcie_divisor fixes d: MTP keeps d everywhere, as d = 1 in its
    // rounds' one-column calls lost 216.2 -> 212.9 tok/s (2026-10-13, IQ3_S, 16 workers, derived d = 2).
    // The rule on every bank lost on Dense8 (plain decode 0.731x / 0.933x, removed 2026-10-28).
    [[nodiscard]] int one_column_divisor() const noexcept {
        const bool speculative = mtp_k_ > 0 || options_.ngram_draft_tokens > 0;
        return c_.ggml_weights && !speculative && options_.cpu_pcie_divisor == 0 ? plain_divisor(0) : 0;
    }

    // Plain decode's one-column divisor (runtime/expert_offload/placement.h plain_divisor): every
    // host-memory miss on the link (d = 1) below
    // kPlainDivisorContext context tokens, half of them on the CPU (d = 2) from there; each round
    // writes it into the device io word its graph reads. Measured 2026-10-16 (Q2 IQ3_S artifact, RTX
    // 5090 on PCIe 5.0 x8, plain decode, tok/s at d = 1 / d = 2; prompt + output tokens): 512 + 256
    // 151.5 / 139-141, 1K + 256 152.4 / 143.8, 2K + 256 124.9 / 129.9, 4K + 512 99.5 / 114.4, 32K +
    // 256 119.5 / 126.3. This rule: 151.4 at 512 + 256, 115.2 at 4K + 512, and 114.4 at 1K + 1,024
    // (d = 1 105.5, d = 2 121.0: a long output from a short prompt would gain from d = 2 before the
    // switch). A divisor following the hit rate over eight-token windows trailed the better fixed
    // divisor at every length (its windows swing around any threshold: 47 switches in a 4K run).
    [[nodiscard]] static std::int32_t plain_divisor(std::int32_t position) noexcept {
        return runtime::expert_offload::plain_divisor(position);
    }

    // The widest call the prefill CPU split takes (ProgramOptions::cpu_split_columns on the reference
    // link, inversely to the measured one): runtime::expert_offload::split_width. wide_split() raises it to
    // kWideSplitColumns.
    [[nodiscard]] std::int32_t split_columns() const noexcept {
        return wide_split()
                   ? runtime::expert_offload::split_width(kWideSplitColumns, kReferenceLinkBytesPerSecond, link_bytes_per_second_,
                                                          static_cast<std::int32_t>(kWideSplitColumns))
                   : runtime::expert_offload::split_width(options_.cpu_split_columns, kReferenceLinkBytesPerSecond,
                                                          link_bytes_per_second_, ops::offloaded_moe::kMaxCpuCallColumns);
    }
    // An NVFP4 bank on FP4-Local's arithmetic (wide_assist: the 4-bit route, as Dense8 runs, or the exact 16-bit one, as
    // FP4-Local runs) with every expert in RAM (no SSD tier: full placement, whose RAM no resize takes back), on
    // free-cache-resume, splits calls up to kWideSplitColumns on
    // the reference link, at most that on a slower one (design §19.3.42): a resumed turn of 4,097-8,192 new tokens, one call
    // and the opener's narrow last call (or one call for an echoing client), keeps the gated stream and the CPU split where
    // it walked, and a cold prompt of that width takes them instead of the blind stream. RTX 5090 on PCIe 5.0 x8, prefill
    // against the 4,096 limit (2026-11-24, ABBA, four samples a width, ratio of medians):
    //   Dense8, a resumed turn: 4,200 tokens 0.729x (1.93 -> 1.41 s), 5,000 0.779x, 6,000 0.830x, 7,000 0.862x,
    //   8,000 0.943x; an echoing client 0.720-0.954x (measured with a 16,384 limit, the same path to 8,192); cold
    //   prompts 0.713-0.915x. FP4-Local: 0.741-0.918x. 10,000+ tokens walk as before. A 16,384 limit lost past the
    //   crossover (Dense8 10,000 1.045x, 12,000 1.144x, 16,000 1.233x). Kept at 4,096, where 8,192 measured slower:
    //   IQ3_S (1.09-1.36x), the block-FP8 bank on the SSD tier (1.05-1.13x), Dense8 with 32 GiB of expert RAM (0.97x at
    //   4,200, 1.03-1.06x at 5,000-8,000; its gated calls read SSD-only experts on demand), and the reproducible route
    //   (one sample, 8,434 tokens on its 8,192-token call grid, 1.13x; the cause was not traced). Not measured, so kept:
    //   the exclusive RAM layout (an SSD tier whose RAM holds only what VRAM does not).
    static constexpr double kWideSplitColumns = 8192.0;
    [[nodiscard]] bool wide_split() const noexcept {
        return options_.free_cache_resume && !tier_ && wide_assist();
    }

public:
    [[nodiscard]] double link_bytes_per_second() const noexcept { return link_bytes_per_second_; }

private:
    // ---- elastic KV (design §19.3.11; growth and shrink in elastic_kv.cpp) ----
    static constexpr std::size_t kKvChunkBytes   = 2ULL << 20;
    // Backed at startup: 4,096 tokens (one growth unit; candidates §22 VM-08, 2026-10-27), not 32,768. The 28K
    // tokens less backed are ~400 MiB of frames on Dense8 while contexts stay short (the VRAM defaults measured
    // Dense8 MTP decode +8.0 / +3.4 / +2.4 % together); longer prompts grow the pool by kKvGrowPages at a time.
    static constexpr std::uint32_t kKvBaseTokens = 4096;
    static constexpr std::uint32_t kKvGrowPages  = 64;    // growth unit (4,096 tokens)
    static constexpr std::chrono::seconds kKvIdleShrink{60};
    // The last admission, release or idle shrink (steady-clock ticks), and whether the pool backs more
    // than its base: the monitor thread reads both to wake an idle engine for the shrink.
    std::atomic<std::int64_t> kv_busy_at_{0};
    std::atomic<bool> kv_grown_{false};
    const bool kv_shrink_busy_ = temporary_switches::flag("INFERNIX_TMP_KV_SHRINK_BUSY");
    // Recorded after each non-last prompt call that does not synchronize (resident experts): the next such call waits
    // for it, so at most two prompt calls are in flight (prefill's overlap_next).
    CudaCompletionEvent prompt_call_done_{device_};
    // A prompt call's token embeddings gathered beside the call before it (gather_beside, DeviceLayout::embed_rows):
    // the rows, the call's ids for the gather (pinned: io_device_ belongs to the call in flight), the gather's end
    // (overlap_.embed_stream), the read of the rows by the call that took them, and whether the next forward_call
    // takes them.
    DeviceBuffer embed_rows_;
    PinnedHostBuffer embed_ids_host_{1};
    CudaCompletionEvent embed_ready_{device_};
    CudaCompletionEvent embed_free_{device_};
    bool embed_gathered_ = false;
    // The gather's CTAs (Qwen4-35B-A3B Dense8 --expert-a4-activations, 8K prompts, 12 ABBA reps, RTX 5090,
    // 2026-12-07: arm means +1.4 %, median +2.5 %, 8 of 12 faster; generated text identical; a --causal-scoring
    // Program has no embed_rows, so it never gathers beside).
    static constexpr std::int32_t kEmbedBesideCtas = 64;
    void kv_busy() noexcept { kv_busy_at_.store(std::chrono::steady_clock::now().time_since_epoch().count()); }
    bool kv_idle_due() const noexcept {
        return kv_grown_.load() && std::chrono::steady_clock::now().time_since_epoch().count() - kv_busy_at_.load() >=
                                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(kKvIdleShrink).count();
    }
    std::unique_ptr<VmmRange> kv_vmm_;
    // A topped-up pool's range (DeviceLayout::kv_floor_pages; null otherwise): never grows or shrinks after
    // top_up_kv, so the elastic pool's paths, which test kv_vmm_, never see it.
    std::unique_ptr<VmmRange> kv_top_up_vmm_;
    bool kv_topped_up_ = false;
    DeviceSpan kv_span_{};
    // What top_up_kv keeps free beside the headroom besides the uncaptured graphs' allowance: the fixed part of a
    // fixed pool's graph reserve (internal_reserve), for the driver's and lazily loaded modules' memory.
    static constexpr std::uint64_t kTopUpKeptBytes = 128ULL << 20;

    // Maps (and zeroes) the chunks of `range` pages [0, pages) need; false when the device has no memory.
    bool map_kv(VmmRange& range, std::uint32_t pages);
    // The most pages [0, n) whose chunks `range` has all mapped (from `from`, up to the pool's planned pages).
    [[nodiscard]] std::uint32_t kv_mapped_pages(const VmmRange& range, std::uint32_t from) const;

public:
    std::optional<KvTopUp> top_up_kv();

private:

    // Raises the pool's backed pages so `need` pages are available, taking the memory from the expert
    // frames, as many as the growth needs: a fixed pool at the capacity would take them all at startup,
    // and growing in steps reaches the same pool. False when it cannot: a lease holds the frames, the
    // frames do not cover it, or the pool is at its capacity.
    bool grow_kv(std::uint32_t need);

    // Lowers the pool's backed pages to the free top (not below the base), and returns the memory to the
    // expert frames. Between rounds: nothing reads free pages. `evict` (every lane free for
    // kKvIdleShrink): the cache's idle device blocks that have host copies are released first, in
    // the index's order (nothing is lost: a later match restores them from the Host tier), so a long
    // conversation that has ended gives its memory back to the frames. The delay keeps a follow-up
    // turn from paying a restore and an expert reload for memory the idle gap never used.
    void shrink_kv(bool evict = false);
    DeviceBuffer io_device_, logits32_, logits16_, sampled_, sample_pos_, configs_, token_counts_;

    // The n-gram table the volume holds: the artifact's, or another volume's (ProgramOptions::ngram_table).
    [[nodiscard]] const NgramTableConfig& ngram_table() const noexcept {
        return options_.ngram_table ? *options_.ngram_table : c_.ple.table;
    }

    // ---- causal scoring (score.cpp) ----
    // While a scored prompt prefills, each call's final residuals land in score_residuals_ at its
    // first position (score_column_: forward_call's; a layer walk's chunks carry their own).
    DeviceBuffer score_residuals_, score_logits_, score_logits16_, score_io_, score_hidden_;
    PinnedHostBuffer score_host_{1};
    bool scoring_                = false;
    std::int32_t score_column_   = 0;
    // ScoreOptions::prompt_hidden_states: the scored prompt's last position (-1: none) and how often each layer's row
    // of score_hidden_ was written (once each).
    std::int64_t score_hidden_position_ = -1;
    std::vector<std::uint8_t> score_hidden_rows_;
    // Columns [begin, begin + columns) of score_residuals_.
    [[nodiscard]] Tensor score_residuals(std::int32_t begin, std::int32_t columns) const {
        return Tensor(static_cast<std::byte*>(score_residuals_.p) + 2ULL * width_ * static_cast<std::size_t>(begin),
                      DType::BF16, {width_, columns});
    }
    // A scored prompt's call over positions [begin, begin + columns): the one holding score_hidden_position_ captures
    // its hidden states (ForwardBatch::hidden_out).
    void set_hidden_capture(execution::ForwardBatch& fb, std::int32_t begin, std::int32_t columns) {
        if (score_hidden_position_ < begin || score_hidden_position_ >= static_cast<std::int64_t>(begin) + columns) {
            return;
        }
        fb.hidden_out    = Tensor(score_hidden_.p, DType::BF16,
                                  {static_cast<std::int32_t>(c_.hidden_size), static_cast<std::int32_t>(c_.stored_layers())});
        score_hidden_column_ = static_cast<std::int32_t>(score_hidden_position_ - begin);
        fb.hidden_columns    = {&score_hidden_column_, 1};
        fb.hidden_rows       = &score_hidden_rows_;
    }
    std::int32_t score_hidden_column_ = 0; // set_hidden_capture's call column

    // ---- --dynamic-ablation (dynamic_ablation.cpp; docs/ablate.md#dynamic-ablation) ----
    // The gate (null without the option), the decision table, the lanes' cut bytes (device, and the host copy the
    // Forward reads for eager calls) and the probe's hidden states (device rows, their pinned copy and row counts).
    const artifact::AblateSidecar::Gate* gate_ = nullptr;
    ablate::GateTable gate_table_;
    DeviceBuffer gate_lanes_, gate_probe_;
    std::vector<std::uint8_t> gate_lanes_host_;
    PinnedHostBuffer gate_probe_host_{1};
    std::vector<std::uint8_t> gate_probe_rows_;
    std::vector<std::int32_t> gate_probe_columns_; // the armed call's probe columns (ablation_probe)
    std::uint64_t gate_split_calls_ = 0; // prompt calls ablation_fit_call ended early
    void init_ablation(std::uint64_t& allocated);
    // The ends of the prompt's user messages with their table keys (none for a prompt without one).
    [[nodiscard]] std::vector<GateTurn> gate_turns(const qwen3_5::PreparedPromptData& prompt) const;
    // At planning: the request's gate from the table (`options`: its form, and whether the gate reads it at all).
    void ablation_plan(BasePlanImpl& base, const qwen3_5::PreparedPromptData& prompt,
                       const runtime::ResolvedExecutionOptions& options);
    // The prompt keyed for the cut: its block extras tagged (ablate::cut_extras), its block hashes over them.
    [[nodiscard]] std::shared_ptr<const qwen3_5::PreparedPromptData> cut_prompt(const qwen3_5::PreparedPromptData& prompt) const;
    // The prompt a binding of `base` (with `resume`, a paused request's decision) selects and publishes under: the cut
    // one for a cut request, else the stock one.
    [[nodiscard]] const qwen3_5::PreparedPromptData& keyed_prompt(const BasePlanImpl& base, ResumeStateImpl* resume);
    // The key generated blocks after `prompt` carry (prefix_trailing_extra), tagged for a cut request.
    [[nodiscard]] static std::uint64_t ablation_trailing_extra(const qwen3_5::PreparedPromptData& prompt, bool cut);
    // At binding: the lane takes the request's gate (a paused request's own) and its cut byte.
    void ablation_bind(Lane& lane, std::uint32_t index, const BasePlanImpl& base, const ResumeStateImpl* resume);
    void set_lane_cut(std::uint32_t index, bool cut);
    // Whether a source at `frontier` may serve a request with gate `g` (an undecided one's next user message's end
    // must be computed; a cut one takes no snapshot inside its prompt's first block, whose key is its tokens alone).
    [[nodiscard]] static bool ablation_source_allowed(const AblationGate& g, std::uint32_t frontier) noexcept;
    // Whether the lane's pending user messages' ends lie in positions [begin, end).
    [[nodiscard]] static bool ablation_pending_in(const Lane& lane, std::uint32_t begin, std::uint32_t end) noexcept;
    // How many of the lane's pending user messages' ends lie in positions [begin, end).
    [[nodiscard]] static std::size_t ablation_pending_count(const Lane& lane, std::uint32_t begin, std::uint32_t end) noexcept;
    // Arms the probe of the lane's pending user messages' ends in the call over positions [begin, begin + width)
    // (gate_probe_columns_); returns how many. ablation_arm then sets them on the call's batch.
    std::size_t ablation_probe(const Lane& lane, std::int32_t begin, std::int32_t width);
    // Before a prompt unit: a planned call holding more than kGateProbeColumns unread user messages' ends ends after
    // the kGateProbeColumns-th (only then does the option change a prompt's call plan).
    void ablation_fit_call(Lane& lane);
    void ablation_arm(execution::ForwardBatch& batch);
    // After the armed call: synchronizes the stream, reads each probed turn's score into the table and decides the
    // lane (Cut once a score reaches the threshold, Stock once its last turn is read). Returns whether it was cut.
    bool ablation_decide(Lane& lane, std::uint32_t index);
    // ablation_decide's reading: the scores of the next `n` unread user messages' ends, whose rows stand in gate_probe_
    // (the stream is not yet synchronized). Returns whether the lane was cut.
    bool ablation_read(Lane& lane, std::size_t n);
    // A request its probe cut, in place: its stock pass's pins and pages go (its blocks and snapshots stay the cache's:
    // the stock model's state), its keys become the cut's, its state the deepest cut state the prefix cache holds for
    // the prompt (or a root start) with its lane's byte on, and it prefills its prompt again from there. Returns the
    // prompt positions the Engine was told of that the cut pass starts below (PrefillProgress::rewound_prompt_tokens).
    std::uint32_t ablation_restart(Lane& lane, std::uint32_t index);
    // The progress of the prompt unit whose probe cut the request: no position the Engine counts, those it was told of
    // that the cut pass starts below taken back (ablation_restart), and the time the unit took.
    PrefillProgress ablation_restarted(Lane& lane, std::uint32_t index, Clock::time_point start) {
        PrefillProgress out;
        out.summary               = prefill_summary(lane);
        out.rewound_prompt_tokens = ablation_restart(lane, index);
        out.capacity_released     = leases_returnable();
        out.snapshot_published    = prefix_publications_observed();
        out.timing.submit_host_ns = elapsed_ns(start);
        lane.prefill_ns += out.timing.submit_host_ns;
        return out;
    }
    // A prompt unit over [begin, begin + width) of a cut pass: its positions below the prompt frontier the request was
    // admitted at (PrefillProgress::recut_prompt_tokens), counting its positions into cut_tokens.
    std::uint32_t ablation_recut(Lane& lane, std::int32_t begin, std::int32_t width);
    [[nodiscard]] std::optional<AblationGateDecision> ablation_decision(const Lane& lane) const;
    // The table as the prefix cache file keeps it (empty without the option), and back.
    [[nodiscard]] std::vector<std::byte> ablation_scores() const;
    void take_ablation_scores(std::span<const std::byte> bytes) noexcept;
    // The last user message's end of a templated prompt (ScoreOptions::hidden_states_at_last_user_end), or none.
    [[nodiscard]] std::optional<std::uint32_t> last_user_end(const qwen3_5::PreparedPromptData& prompt) const;

public:
    ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options);

private:
    // ---- /v1/decide (constraint.cpp) ----
    // The constraint controls: each lane's kMaximumConstraintSets sets of up to
    // ops::kTokenConstraintChoices tokens and their counts, then one descriptor, one probability
    // record, one observe list and one observation record per round column (lanes x max width).
    static std::size_t constraint_bytes(std::int32_t lanes, std::int32_t width) noexcept {
        const auto sets    = static_cast<std::size_t>(lanes) * kMaximumConstraintSets;
        const auto columns = static_cast<std::size_t>(lanes) * static_cast<std::size_t>(width);
        return 4ULL * (sets * ops::kTokenConstraintChoices + sets +
                       columns * (1 + ops::kTokenConstraintRecord + ops::kTokenObserveTokens +
                                  ops::kTokenObserveRecord));
    }
    [[nodiscard]] std::shared_ptr<const ConstraintPlan> compile_constraint(const TokenConstraint& constraint);
    // Writes the round's descriptors (`width` columns per row, rows in `lanes` order) and the
    // constrained lanes' sets; false (and nothing written) when no row is constrained.
    bool stage_constraints(std::span<const std::uint32_t> lanes, std::int32_t width);
    // The word offset of the observe lists in constraint_ (the observation records follow them).
    [[nodiscard]] std::size_t observe_offset() const noexcept;
    // Masks the staged round's columns of `logits` [vocab, columns] and rewrites `argmax` for them.
    void constrain(Tensor& logits, Tensor* argmax);
    // After the round synchronized: the draws of `tokens`, chosen by consecutive columns from
    // `first_column` for the lane's next output steps (none for an unconstrained lane).
    void take_constraint_draws(Lane& lane, std::size_t first_column, std::span<const std::int32_t> tokens);
    // A capturing column's logits row (TokenConstraint::capture_logits), widened to binary32.
    [[nodiscard]] std::vector<float> captured_row(std::size_t column) const;
    // Moves the first `accepted` draws of the pending round into the lane's trace.
    static void commit_constraint_draws(Lane& lane, std::size_t accepted);
    // The readout of the lane's prompt from its last prefill call's logits (`column`: a prefill group's row).
    [[nodiscard]] PromptReadout read_prompt_frontier(const Lane& lane, std::int32_t column = 0);
    // ---- Constrained decoding (GBNF, JSON, JSON Schema, choice, regex, tool calls) ----
    // The Engine's grammar matchers fill packed vocabulary masks for a row's positions 0..drafts
    // (TokenMaskProvider); the sampler and draft acceptance read them through the row's sampling
    // config. Sampling and acceptance run on the host-launched path after each forward, where every
    // row's drafts are known, so no graph split is needed.
    static std::size_t grammar_mask_bytes(std::int32_t token_domain, std::int32_t lanes, std::int32_t width) noexcept {
        return 4ULL * ((static_cast<std::size_t>(token_domain) + 31) / 32) * static_cast<std::size_t>(width) *
               static_cast<std::size_t>(lanes);
    }
    // Row `row`'s masks for positions 0..drafts.size(), uploaded; an empty mask when the row is
    // unconstrained. Records which positions are dead ends (no legal token).
    ops::SamplingMask grammar_mask(std::size_t row, std::span<const TokenId> drafts) {
        grammar_dead_[row] = 0;
        if (grammar_ == nullptr || !grammar_->constrained(row)) { return {}; }
        if (drafts.size() + 1 > static_cast<std::size_t>(max_width_)) {
            throw std::logic_error("Qwen4: a constrained row verifies more positions than its mask holds");
        }
        const std::size_t words     = (static_cast<std::size_t>(token_domain_) + 31) / 32;
        const std::size_t offset    = row * static_cast<std::size_t>(max_width_) * words;
        const std::size_t positions = drafts.size() + 1;
        std::span<std::uint32_t> host(static_cast<std::uint32_t*>(grammar_host_.data()) + offset, positions * words);
        // The slots keep a fixed mask (free text, the reasoning) across rounds: only the positions whose mask changed
        // are written and uploaded.
        const std::span<const std::uint32_t*> held(grammar_held_.data() + row * static_cast<std::size_t>(max_width_),
                                                   positions);
        const runtime::MaskFill fill = grammar_->fill(row, drafts, host, held);
        grammar_dead_[row]           = fill.dead;
        auto* device_words           = static_cast<std::uint32_t*>(grammar_masks_.p) + offset;
        std::size_t uploaded         = 0;
        for (std::size_t first = 0; first < positions;) {
            if (((fill.written >> first) & 1U) == 0) {
                ++first;
                continue;
            }
            std::size_t end = first + 1;
            while (end < positions && ((fill.written >> end) & 1U) != 0) { ++end; }
            // Read through the host mapping: a copy-engine copy would wait behind expert promotions.
            const std::size_t bytes = (end - first) * words * sizeof(std::uint32_t);
            upload_pinned(device_words + first * words, host.data() + first * words, bytes, device_.stream);
            uploaded += bytes;
            first = end;
        }
        grammar_->uploaded(row, uploaded);
        return {device_words, static_cast<std::int32_t>(words)};
    }
    // Row `row`'s end-of-turn exclusion while its thinking is open (runtime::ReasoningBan; none without the round's
    // provider), for its sampler and verification; the drafters propose without it, and a drafted end-of-turn is
    // rejected.
    void reasoning_ban(std::size_t row, ops::SamplingConfig& config) const noexcept {
        const runtime::ReasoningBan ban = grammar_ != nullptr ? grammar_->reasoning_ban(row) : runtime::ReasoningBan{};
        config.reasoning_close   = ban.close;
        config.reasoning_ends[0] = ban.ends[0];
        config.reasoning_ends[1] = ban.ends[1];
        config.reasoning_withheld = ban.withheld;
    }
    // After the round's synchronize. A row fails when its sampler found no finite logit (the lane's
    // flag, cleared here for its next round; its tokens are placeholders), or when the tokens it
    // emits reach a dead-end position (one mask position per token).
    void mark_row_failures(PendingBatch& pending, std::span<const std::int32_t> counts) noexcept {
        const auto rows = ContractAccess::rows(pending);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const auto count = counts.empty() ? 1 : counts[row];
            const std::uint64_t reached = count >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << count) - 1U;
            std::int32_t* const nonfinite = nonfinite_flag(ContractAccess::lane(rows[row]));
            const bool nonfinite_row      = std::exchange(*nonfinite, 0) != 0;
            // Likewise the packed BF16 KV's flag: a row with no packed form left the KV unlike the bf16 storage's. A
            // tree round (one lane) also wrote its side rows' KV through their own table rows, after the lanes'.
            bool unpackable_row = std::exchange(*unpackable_flag(ContractAccess::lane(rows[row])), 0) != 0;
            if (rows.size() == 1) {
                for (std::int32_t side = plan_.lanes; side < plan_.lanes + std::max(0, plan_.tree_paths - 1); ++side) {
                    unpackable_row = std::exchange(*unpackable_flag(static_cast<std::uint32_t>(side)), 0) != 0 ||
                                     unpackable_row;
                }
            }
            ContractAccess::set_row_failure(pending, row,
                                            unpackable_row ? runtime::PendingRowFailure::UnpackableKv
                                            : nonfinite_row || runtime::testing::take_nonfinite_fault()
                                                ? runtime::PendingRowFailure::NonFiniteLogits
                                            : (grammar_dead_[row] & reached) != 0
                                                ? runtime::PendingRowFailure::ConstraintDeadEnd
                                                : runtime::PendingRowFailure::None);
        }
    }
    // Per lane: the sampler's non-finite flag (ops::SamplingConfig::nonfinite), written by the
    // round's kernels through the host mapping.
    PinnedHostBuffer nonfinite_flags_{sizeof(std::int32_t) * kMaximumConcurrency};
    [[nodiscard]] std::int32_t* nonfinite_flag(std::uint32_t lane) const noexcept {
        return static_cast<std::int32_t*>(nonfinite_flags_.data()) + lane;
    }
    // Per KV table row (a lane's row is its index, tables_->acquire(index)): set by the packed BF16 KV's
    // append when a K or V row has no packed form (ops::kv_cache_append, ops::qsa_prepare), read and cleared by
    // the round's commit, which fails that request (PendingRowFailure::UnpackableKv).
    // Indexed by table row (the kernels write a[table_rows[sequence]]): the lanes', then an n-gram tree round's side
    // rows (lanes + r - 1, r < kNgramTreeMaximumPaths).
    static constexpr std::uint32_t kUnpackableFlags = kMaximumConcurrency + kNgramTreeMaximumPaths - 1;
    PinnedHostBuffer unpackable_flags_{sizeof(std::int32_t) * kUnpackableFlags};
    [[nodiscard]] std::int32_t* unpackable_flag(std::uint32_t lane) const noexcept {
        return static_cast<std::int32_t*>(unpackable_flags_.data()) + lane;
    }
    // Set for the duration of one decode or prefill call.
    struct GrammarScope {
        ProgramImpl& impl;
        GrammarScope(ProgramImpl& owner, runtime::TokenMaskProvider* masks) : impl(owner) { impl.grammar_ = masks; }
        ~GrammarScope() { impl.grammar_ = nullptr; }
    };
    DeviceBuffer grammar_masks_;
    PinnedHostBuffer grammar_host_{1};
    // The fixed mask each grammar_masks_ slot (row, position) holds, or null (runtime::TokenMaskProvider::fill).
    std::vector<const std::uint32_t*> grammar_held_;
    runtime::TokenMaskProvider* grammar_ = nullptr;
    std::array<std::uint64_t, kMaximumConcurrency> grammar_dead_{};

    DeviceBuffer constraint_;
    std::vector<std::int32_t> constraint_host_;
    std::int32_t constraint_columns_ = 0; // the staged round's columns
    // TokenConstraint::capture_logits: the staged columns whose rows constrain() copies before the mask (1),
    // and the copied rows (token_domain_ logits per column, in the logits' dtype).
    std::vector<std::uint8_t> capture_columns_;
    std::vector<std::byte> capture_rows_;
    DType capture_dtype_ = DType::FP32;
    std::size_t capture_vocab_ = 0;
    std::array<std::uint64_t, kMaximumConcurrency> constraint_serials_{};
    std::uint64_t next_constraint_serial_ = 1;
    PinnedHostBuffer io_host_{1}, host_sampled_{1}, host_configs_{1};
    // A pair call's tail chunk: its staged io image on the device and its pinned source (pair_step).
    DeviceBuffer pair_io_;
    PinnedHostBuffer pair_host_{1};
    PinnedHostBuffer penalty_host_{1};    // a lane's penalty counts, staged for upload_pinned
    PinnedHostBuffer constraint_pinned_{1}; // constraint_'s image: the staged parts, for upload_pinned
    IoLayout io_layout_;
    std::unique_ptr<LinearAttentionStatePool> gdn_;
    prefix::KvPageGeometry kv_geometry_;
    std::unique_ptr<DeviceKVPagePool> pool_;
    std::unique_ptr<KVExecutionTablePool> tables_;
    // N-gram trees (verify_paths): the side rows' table rows, their copy-on-write pages (two a side row, in row
    // order) and the reservation they came from, and a tree's acceptance io.
    std::vector<KVExecutionRowLease> tree_rows_;
    DeviceKVPageReservation tree_reservation_;
    std::vector<DeviceKVPageLease> tree_pages_;
    DeviceBuffer tree_device_;
    PinnedHostBuffer tree_host_{1};
    std::size_t work_capacity_ = 0;
    std::unique_ptr<WorkspaceArena> work_;
    // SSD tier mode (design §19.3.7): the fetch channel and the tier outlive everything that reads
    // their memory (the residency's promotion copies, the stream, the CPU service), declared later.
    // With an expert stripe the tier reads through this store, the Model's with each record's tail
    // in the stripe file.
    std::optional<ExpertStore> striped_store_;
    std::unique_ptr<ops::offloaded_moe::FetchChannel> fetch_channel_;
    // The startup's own slot pool (HostExpertTier::fill_pool): declared before tier_, so it outlives the tier, which
    // gives its chunks back to it when it ends.
    std::shared_ptr<runtime::expert_offload::HostSlotPool> startup_pool_;
    HostExpertTier::PoolFill startup_fill_;
    std::unique_ptr<HostExpertTier> tier_;
    // The tier's losses (keys that left both tiers) when the current stream span began (ForwardBatch::stream_whole).
    std::uint64_t tier_losses_at_span_ = 0;
    [[nodiscard]] std::uint64_t tier_losses() const {
        if (!tier_) { return 0; }
        const auto& l = tier_->controller().losses();
        return l.unpublished + l.no_slot + l.unworthy + l.residents_evicted;
    }
    PinnedHostBuffer device_error_{1}; // mapped u32: every call's MoE error word and Forward's faults (check_device_error)
    // TEMPORARY (INFERNIX_TMP_REPLAY_BENCH, candidates §8.5 CF-03): decode rounds' device time and the
    // CPU waits' nanoseconds (ops::MoeExpertSource::wait_ns), reported at each lane's release.
    std::unique_ptr<RoundClock> replay_clock_;
    DeviceBuffer replay_wait_;
    bool clear_prefix_on_release_ = false;
    std::unique_ptr<ExpertResidency> residency_;
    std::unique_ptr<ExpertStream> expert_stream_;
    // The fused multiplicity miss planner: whether it runs (mult_miss_plan, resolved once) and its 64-byte pinned cost
    // parameters, which exist only when it runs (init_mult_miss_plan).
    std::optional<bool> mult_miss_plan_;
    std::unique_ptr<MultMissPlanBuffers> mult_plans_;
    // The drafter pool (candidates §22 VM-01): the MTP drafter's pooled experts (their memory is
    // declared first, so the pool, whose copies write it, goes first) and when it last reported.
    DeviceBuffer drafter_pool_memory_;
    std::unique_ptr<runtime::expert_offload::DrafterExpertPool> drafter_pool_;
    Clock::time_point drafter_reported_{};
    // The stream's leases: the ring, the wide arena and a walk's area (each a run of one pool).
    ExpertResidency::FrameLease stream_lease_, stream_wide_lease_, stream_walk_lease_;
    std::size_t stream_ring_bytes_ = 0, stream_wide_bytes_ = 0, stream_walk_bytes_ = 0;
    std::size_t wide_work_ = 0;              // the plan's wide arena bytes (0: none)
    ExpertResidency::FrameLease work_lease_; // the wide arena lent alone (no stream lease)
    DeviceBuffer wide_fallback_;             // the wide arena when nothing could be lent
    std::unique_ptr<WorkspaceArena> wide_arena_; // the arena swapped with *work_ around a wide call
    ExpertStream::Stats stream_at_lease_;
    execution::Forward::SplitStats split_at_lease_;

    // ---------------------------------------------------------------- layer walk (prefill_walk.cpp)
    // Design §19.3.8 F4: a span of consecutive streamed calls of one prompt runs layer-major (every
    // decoder layer over all of the span's chunks, then the next), so each layer's non-resident
    // experts are streamed once per span instead of once per call. The chunk grid, and with it
    // every output bit, is the chunk-major one. The span's residual stream [S*H, tokens] and each
    // chunk's staged io image live in the stream lease after the ring.
    struct LayerWalk {
        bool active = false;
        std::uint32_t lane = 0;
        std::size_t first_call = 0, end_call = 0;
        std::vector<std::int32_t> begins, widths, offsets; // per chunk: position, width, residual column
        std::uint32_t next_layer      = 0;                // the next decoder layer to enqueue
        std::uint32_t layers_per_step = 1;
        std::size_t io_stride = 0, residual_bytes = 0;
        std::int32_t host_slot = 0; // the lane's state slot as the Forward reads it on the host
        std::vector<std::optional<execution::MtpChunk>> mtp;
        std::vector<std::optional<execution::VisionInput>> vision;
        std::vector<std::vector<execution::VisionInput>> mtp_vision;
        std::uint64_t steps = 0;
        // MoE groups: consecutive chunks [first, end) whose MoE runs as one call over their columns
        // (at most kWalkMoeColumns, and what the workspace holds), its input in the area at moe_offset.
        std::vector<std::pair<std::size_t, std::size_t>> groups;
        std::size_t moe_offset = 0;
        // Prefix taps realized at a chunk end inside the span (walk_plan_taps): each chunk's staged
        // capture (0: none), copied group by group as the walk enqueues that layer of the chunk and
        // committed after the span; the next chunk's layers wait on its events.
        struct Tap {
            std::uint32_t frontier = 0;
            runtime::prefix_cache::SnapshotKind kind = runtime::prefix_cache::SnapshotKind::Tap;
            std::uint64_t staged = 0;
        };
        std::vector<Tap> taps; // per chunk
        // The lane's DFlash2 frontier its taps capture (the ring the span copies holds its positions before it).
        std::uint32_t dflash_frontier = 0;
        // --dynamic-ablation's probe (walk_probe_plan): per chunk, the columns of the lane's unread user messages' ends
        // it holds, where its rows start in gate_probe_ (as columns), and the layers' capture counts.
        std::vector<std::vector<std::int32_t>> probe_columns;
        std::vector<std::size_t> probe_first;
        std::vector<std::vector<std::uint8_t>> probe_rows;
        std::size_t probes = 0; // the span's probe columns
    } walk_;
    // walk_begin: the span's chunks' probe columns (LayerWalk::probe_columns); walk_step reads them once the span ends.
    void walk_probe_plan(const Lane& lane);
    PinnedHostBuffer walk_host_{1}; // every chunk's io image, uploaded once per span
    // The next span's n-gram rows, read into walk_host_'s chunk slots while the current span's steps
    // run on the device (prefill_walk.cpp): chunk k is call first_call + k, its rows stand at slot k's
    // n-gram columns, and key is a hash of the tokens its rows hash.
    struct WalkPrefetch {
        bool valid = false;
        std::uint32_t lane = 0;
        std::size_t first_call = 0;
        std::vector<std::int32_t> begins, widths;
        std::vector<std::uint64_t> keys;
        bool done = false; // no further chunk can join the next span
    } walk_prefetch_;
    void walk_prefetch_rows(Lane& lane, std::uint32_t index, std::size_t chunks);
    [[nodiscard]] bool walk_prefetched(std::uint32_t index, std::size_t first_call, std::size_t c, std::int32_t begin,
                                       std::int32_t width);
    [[nodiscard]] std::uint64_t window_key() const noexcept;
    std::uint64_t walk_spans_ = 0, walk_calls_ = 0;
    std::uint64_t walk_prefetched_chunks_ = 0, prefetched_at_lease_ = 0; // chunks whose rows were prefetched
    // While another lane decodes, a walk step enqueues about this many tokens of one-call work (layers *
    // span tokens / L, at least one layer) instead of one call's, so decode rounds run between the steps
    // of a long span (candidates TX-12, by the owner's rule of 2026-11-12: the fastest overall first, then
    // the fairest). FP4-Local served, three lanes, two requests decoding 1,500 tokens beside a fresh
    // 21K-token prompt, ABBA with three repeats a pass: the whole set's time -1.6..-2.1 % against one call's
    // work a step (-0.1..+1.3 % against the later baseline pass alone), the prompt's TTFT level (2.90 vs
    // 2.92 s), the decoding lanes' longest pause 1.63 -> 0.74 s. Step boundaries change only when work is
    // enqueued, never a bit.
    static constexpr std::uint32_t kWalkStepTokensBesideDecode = 4096;
    [[nodiscard]] std::uint32_t walk_step_layers(std::uint32_t index) const noexcept;
    static constexpr std::uint32_t kWalkMaxTokens = 65536;
    // A walk's MoE calls take up to this many columns (several chunks'): at 16,384 tokens the
    // experts run 33-50 % more effective TOPS than at 4,096, and at 32,768 a further 7-14 %
    // (infernix_offloaded_moe_ggml_test --bench; IQ3_S prefill +1.4 % at 32K tokens and +2.5 % at
    // 64K end to end, design §19.3.29).
    static constexpr std::int32_t kWalkMoeColumns = 32768;

    [[nodiscard]] std::size_t walk_bytes(std::uint32_t tokens, std::size_t chunks) const noexcept;
    std::size_t walk_span_end(const Lane& lane, std::uint32_t index);
    // The budget walk_span_end grouped the span's MoE by (walk_groups), which walk_begin groups it by again.
    std::size_t walk_span_budget_ = 0;
    void walk_begin(Lane& lane, std::uint32_t index, std::size_t end);
    PrefillProgress walk_step(Lane& lane, std::uint32_t index, Clock::time_point start);
    // The pair call (design §19.3.1, the zero-split tap): the prompt's last two calls, a call too narrow
    // to stream and the CPU-served tail an exact tap cut off it (the generation opener's), as one
    // Forward::run_split. The tap is captured in place as a walk's inner tap is; the tail's experts ride
    // the head's MoE instead of a second pass. pair_ready: whether the lane's next two calls are such a pair.
    [[nodiscard]] bool pair_ready(const Lane& lane) const;
    PrefillProgress pair_step(Lane& lane, std::uint32_t index, Clock::time_point start);
    std::uint64_t pair_calls_ = 0;

public:
    // ---- prefill groups (prefill_group.cpp; engine-architecture "Prefill groups", candidates KJ-02) ----
    // Program::prefill_joins and Program::advance_prefill_group.
    [[nodiscard]] bool prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const;
    PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle> sequences,
                                               runtime::TokenMaskProvider* masks);

private:
    // A lane's next prefill unit as a prefill group runs it: what advance_prefill would run alone, its prompt's last
    // call (`tail` 0) or its pair call (pair_ready: `head` then `tail` columns).
    struct GroupUnit {
        std::int32_t head = 0, tail = 0;
    };
    // The lane's unit when it can join a prefill group (group_unit), else nothing.
    [[nodiscard]] std::optional<GroupUnit> group_unit(const Lane& lane) const;
    // Whether this Program runs prefill groups at all (prefill_joins's fixed conditions).
    [[nodiscard]] bool prefill_groups() const;
    // Whether a joint call of `columns` columns may form: no routed expert job takes its kernel by the call's width,
    // or the prefill-groups fast path couples the grouped prompts.
    [[nodiscard]] bool group_width_allowed(std::int32_t columns) const;
    // The widest joint call: within the static arena (no wide workspace) and below a streamed call's width.
    [[nodiscard]] std::int32_t group_max_columns() const;
    // The lane of a sequence handle of this Program, or nothing (prefill_joins does not throw on a stale one).
    [[nodiscard]] std::optional<std::uint32_t> group_lane(const SequenceHandle& sequence) const noexcept;
    // At startup (Debug): up to how many columns prefill groups keep each prompt's bits, and whether wider ones form
    // ("prefill groups: exact up to N columns" or "coupled up to M columns ... past N").
    void report_prefill_groups();
    [[nodiscard]] execution::ForwardBatch walk_batch(std::size_t chunk);
    [[nodiscard]] Tensor walk_residual(std::size_t first, std::size_t end);
    void walk_mixer(std::size_t chunk, std::uint32_t layer);
    // Whether group `group`'s chunks run layer `layer` K/V-only (Forward::layer_kv_only; ZC-01).
    [[nodiscard]] bool walk_kv_only(std::size_t group, std::uint32_t layer) const;
    void walk_moe(std::size_t group, std::uint32_t layer);
    // The columns of the span's widest MoE group (walk_.groups).
    [[nodiscard]] std::int32_t walk_widest_group() const noexcept;
    // A span's taps (`walk`: the layer walk's, a pair call's, or a prefill group's pair lane's): realizes the lane's
    // taps due at its inner chunk ends (as prefix_after_prefill_call would after chunk-major calls) by opening a
    // staged capture each; committed by walk_commit_taps.
    void walk_plan_taps(LayerWalk& walk, Lane& lane);
    void walk_capture(const LayerWalk& walk, std::size_t chunk, std::uint32_t layer);
    // Commits the span's staged taps; a failure part-way abandons the rest (walk_abandon_taps).
    void walk_commit_taps(LayerWalk& walk, Lane& lane);
    void walk_enqueue(std::uint32_t to_layer);
    void walk_abandon() noexcept;
    // The span's taps still staged go back (their Host-tier slabs and events), whether or not the walk is active:
    // a walk that failed before it began, or after it ended in walk_commit_taps, holds them too.
    void walk_abandon_taps(LayerWalk& walk) noexcept;
    std::unique_ptr<RouteTrace> trace_;
    std::unique_ptr<ops::offloaded_moe::CpuMissService> cpu_service_;

    // ---- prefill CPU split (design §19.3.12) ----
    // Gives the CPU the thinnest non-resident experts of a layer while the link carries the rest:
    // narrow ones (n <= 8) in order of n, then expert id, as many as minimise the later of the
    // CPU's predicted time and the link's time for the experts left to it.
    // The model charges the link a record's copy per kept expert, but the stream copies most of a
    // layer's experts ahead, so the GPU side finishes far sooner than modelled and full rates overload
    // the CPU (traced 2026-10-10: the GPU waited ~the whole CPU time). Planning at kSplitRateShare of
    // the measured rates was fastest on a 13900K at 6 and at 3 workers (Dense8, pp256-1024; 6 workers
    // -4 to -6 % against the fitted rates, 3 workers -11 to -19 % against the measured ones). A line
    // fitted to measured layer times starved the CPU instead (the kept experts' cost is not linear).
    // FP4-Local's (wide_assist) gated calls below split_keep_columns plan at kSplitKeepRateShare; its 16-bit route's
    // calls of 2,048-3,071 columns at kSplitRateShareA16Mid (pp2048 1,240.5 against 1,233.3 tok/s at 0.3; pp3072
    // 1,752.5 against 1,769.1), every wider call at kSplitRateShare (§19.3.50).
    static constexpr double kSplitRateShare              = 0.3;
    static constexpr double kSplitRateShareA16Mid        = 0.5;
    static constexpr std::int32_t kSplitRateShareA16MidTo = 3072;
    [[nodiscard]] double split_rate_share(std::int32_t tokens) const {
        if (!wide_assist()) { return kSplitRateShare; }
        if (tokens < split_keep_columns()) { return kSplitKeepRateShare; }
        return !a4_bank() && tokens < kSplitRateShareA16MidTo ? kSplitRateShareA16Mid : kSplitRateShare;
    }
    class SplitPolicy final : public CpuSplitPolicy {
    public:
        explicit SplitPolicy(const ProgramImpl& program) : program_(program) {}
        std::uint32_t choose(std::uint32_t layer, std::int32_t tokens, std::span<const std::int32_t> columns,
                             std::span<std::uint8_t> cpu) const override {
            const auto& p              = program_;
            const std::uint32_t E      = p.c_.moe.experts;
            const std::int32_t* frames = p.residency_->host_table() + static_cast<std::size_t>(layer) * E;
            const double link          = static_cast<double>(p.residency_->frame_pitch(layer)) / p.link_bytes_per_second_;
            // The team's measured rates (cpu_rates.cpp: one-column jobs fix the per-expert cost, 8-column
            // jobs the per-column cost) at split_rate_share, the share of them a gated layer realises.
            const double share         = p.split_rate_share(tokens);
            const double per_expert    = 1.0 / (p.cpu_expert_rate() * share);
            const double per_column    = 1.0 / (p.cpu_column_rate() * share);
            constexpr int kNarrow      = ops::offloaded_moe::kMaxCpuColumns;
            std::array<std::uint32_t, kNarrow + 1> width_count{};
            std::uint32_t absent = 0;
            for (std::uint32_t e = 0; e < E; ++e) {
                if (columns[e] <= 0 || frames[e] >= 0) { continue; }
                ++absent;
                if (columns[e] <= kNarrow) { ++width_count[static_cast<std::size_t>(columns[e])]; }
            }
            // The best count: the CPU's time grows and the link's shrinks with each expert moved.
            double best_time = absent * link, cpu_time = 0.0;
            std::uint32_t best = 0, k = 0;
            for (int n = 1; n <= kNarrow; ++n) {
                for (std::uint32_t i = 0; i < width_count[static_cast<std::size_t>(n)]; ++i) {
                    if (k == static_cast<std::uint32_t>(ops::offloaded_moe::kMaxCpuJobs)) { break; }
                    cpu_time += std::max(per_expert, n * per_column);
                    ++k;
                    const double time = std::max(cpu_time, (absent - k) * link);
                    if (time < best_time) {
                        best_time = time;
                        best      = k;
                    }
                }
            }
            // Mark the first `best` in that order.
            std::uint32_t marked = 0;
            for (int n = 1; n <= kNarrow && marked < best; ++n) {
                for (std::uint32_t e = 0; e < E && marked < best; ++e) {
                    if (columns[e] == n && frames[e] < 0) {
                        cpu[e] = 1;
                        ++marked;
                    }
                }
            }
            return marked;
        }

    private:
        const ProgramImpl& program_;
    };
    std::unique_ptr<SplitPolicy> split_policy_;
    bool split_call_ = false;
    // Prefill staging overlap and the shared expert's stream (see ForwardExperts); destroyed after every
    // call has completed.
    struct OverlapResources {
        ~OverlapResources() {
            for (auto event : events) {
                if (event != nullptr) { cudaEventDestroy(event); }
            }
            for (auto event : shared_events) {
                if (event != nullptr) { cudaEventDestroy(event); }
            }
            for (auto event : split_events) {
                if (event != nullptr) { cudaEventDestroy(event); }
            }
            if (stream != nullptr) { cudaStreamDestroy(stream); }
            if (shared_stream != nullptr) { cudaStreamDestroy(shared_stream); }
            if (split_stream != nullptr) { cudaStreamDestroy(split_stream); }
            if (embed_stream != nullptr) { cudaStreamDestroy(embed_stream); }
        }
        cudaStream_t embed_stream = nullptr; // prompt calls' embeddings gathered beside the call before (gather_beside)
        cudaStream_t stream = nullptr;
        std::array<cudaEvent_t, 5> events{};
        cudaStream_t shared_stream = nullptr;
        std::array<cudaEvent_t, 6> shared_events{};
        cudaStream_t split_stream = nullptr;         // forked calls' staged misses
        std::array<cudaEvent_t, 2> split_events{};
    };
    OverlapResources overlap_;
    std::unique_ptr<execution::Forward> forward_;
    // The wide arena's planner (Forward::planner; candidates QG-01): null on the lossless route.
    std::unique_ptr<execution::Forward> planner_;
    std::array<DecodeGraph, kMaximumConcurrency> graphs_;
    std::vector<DecodeGraph> mtp_draft_graphs_; // (batch - 1) * mtp_k_ + steps - 1
    // With sampled drafts, the same for rounds with a sampled row (greedy rounds keep the argmax).
    std::vector<DecodeGraph> mtp_sampled_graphs_;
    std::vector<DecodeGraph> mtp_gated_graphs_; // one-row argmax rounds: steps - 1
    // Whether this round's MTP drafts were sampled (their proposals wait in the drafter's io).
    bool mtp_sampled_round_ = false;
    std::vector<DecodeGraph> mtp_catch_graphs_; // (batch - 1) * max_width_ + width - 1
    std::vector<DecodeGraph> verify_graphs_; // (batch - 1) * max_width_ + width - 1
    // A verification round's commit (commit_verified), indexed as verify_graphs_.
    std::vector<DecodeGraph> commit_graphs_;
    // screened-lm-head (screened_round): the screened rounds' decode and verification graphs, indexed as
    // graphs_ and verify_graphs_.
    bool screened_head_ = false;
    std::array<DecodeGraph, kMaximumConcurrency> screened_graphs_;
    std::vector<DecodeGraph> screened_verify_graphs_;
    // A tree round's forward by paths and width ((paths - 1) * max_width_ + width - 1; paths 1 unused), and the
    // screened ones: on resident experts with a tree option only (empty otherwise: tree rounds run eagerly).
    std::vector<DecodeGraph> tree_graphs_, screened_tree_graphs_;
    // The startup capture (capture_graph_set, candidates §23 NU-04):
    // whether it is capturing now (graphs upload instead of launching), whether it ran (a later capture is
    // reported), how many graphs it captured and the device memory they took.
    struct GraphSet {
        bool capturing         = false;
        bool at_startup        = false;
        std::uint32_t captured = 0;
        std::int64_t bytes     = 0;
        // The graphs a round may still capture at its first use (capture_graph_set; meaningful once at_startup).
        std::uint32_t first_use = 0;
    };
    GraphSet graph_set_;

    std::array<Lane, kMaximumConcurrency> lanes_{};
    std::array<std::int32_t, kMaximumConcurrency> host_lanes_{};
    std::vector<TokenId> pending_tokens_ = std::vector<TokenId>(kMaximumConcurrency, 0);
    std::array<std::int32_t, kMaximumConcurrency> pending_counts_{};

    // MTP drafter.
    bool mtp_            = false;
    std::int32_t mtp_k_  = 0;
    std::int32_t mtp_columns_ = 0;
    DeviceBuffer mtp_residuals_, mtp_saved_, mtp_chain_, mtp_records_, mtp_ones_, mtp_device_;
    PinnedHostBuffer mtp_host_{1};
    MtpIo mtp_io_;
    std::array<std::vector<std::int32_t>, kMaximumConcurrency> mtp_drafts_;
    std::array<std::int32_t, kMaximumConcurrency> mtp_confident_{}; // per row: drafts kept by the cumulative cut
    std::array<bool, kMaximumConcurrency> from_ngram_{};
    std::array<bool, kMaximumConcurrency> copy_available_{}; // per row: the round's proposer found a copy
    // Copy proposals are chosen against the MTP drafts by expected tokens per round time, their
    // acceptance learned per match-length bucket (4-7, 8-11, 12-15, 16+ tokens; Strata's priors).
    // IQ3_S import, 4K + 512 tokens, MTP 4 and 7 n-gram drafts: 190.2 -> 194.2 tok/s (2026-10-15).
    static int ngram_bucket(std::uint32_t matched) { return matched < 8 ? 0 : matched < 12 ? 1 : matched < 16 ? 2 : 3; }
    static constexpr std::array<double, 4> kNgramAcceptancePriors{0.75, 0.88, 0.93, 0.96};
    std::array<int, kMaximumConcurrency> ngram_bucket_{};
    // DFlash2's acceptance per probability decile learned across the process's requests with the
    // requests' own EWMA (candidates VS-2 / D11's draft half): a new request starts from it rather than
    // from the deciles' face values, which a short request otherwise spends its rounds unlearning.
    // Draft-only. Dense8 DFlash2 auto, ABBA x5: struct 1.0168x (4/5), conv 1.0089x (4/5); MTP's
    // per-position acceptance learned the same way was flat (0.9985x / 0.9961x) and starts from its prior.
    runtime::speculative::DraftCalibration dflash_process_calibration_;
    // Draft-length policy: acceptance prior and EWMA weight, and the cost of each draft column in
    // plain rounds (warm tg512 on the 5090: W = 3, 4, 5 rounds took 1.84, 2.13 and 2.54 plain
    // rounds, design 19.2; re-measured 2026-10-10 at 1.61-1.79, 1.89-2.11 and 2.42-2.53 between 8 %
    // and 20 % expert misses, where a miss-rate cost gained no more than it lost; W = 5 and 6 then
    // became 9-17 % cheaper with the one-column expert kernels up to 8 columns, not re-fitted here).
    static constexpr double kAcceptancePrior      = 0.75;
    static constexpr double kAcceptanceWeight     = 0.1;
    static constexpr double kWidthCost            = 0.38;
    static constexpr std::uint64_t kProbeInterval = 8;
    // DFlash2's calibrated length (--draft-tokens auto): a verified draft's column and a proposal in
    // plain one-row rounds. Measured on the 5090 with the NVFP4 Dense8 import, greedy code, INT8 KV
    // (2026-10-20): fixed lengths 2-7 took 14.2-27.7 ms rounds against 8.4 ms plain ones, about 2.6 ms
    // a draft and 0.6-1 ms of proposal. The online fit (width_cost) chose shorter lengths and was
    // 6 % slower, so the priors stand. Re-checked on the GSQ-RCO IQ3_S import with the tensor-core expert
    // kernels (2026-10-29, full layout, 2 runs each): 16K steady state 252.3 / 260.4 / 249.5 tok/s at costs
    // 0.15 / 0.31 / 0.5 (2.61 drafts, 2.01 accepted a round at 0.31), the struct fixture flat within its noise.
    // Re-checked on NVIDIA FP4-Local with the tensor-core narrow experts (2026-10-30, two runs each): 0.15 / 0.20 /
    // 0.25 / 0.40 / 0.50 against 0.31 after a 16K prompt 0.981 / 0.984 / 0.991 / 0.974 / 0.954x, at short context
    // 0.973 / 0.989 / 1.002 / 0.990 / 0.963x, on the struct fixture 0.982 / 0.988 / 0.993 / 1.016 / 1.019x.
    static constexpr double kDFlashDraftCost    = 0.31;
    static constexpr double kDFlashProposalCost = 0.1;
    // Resident experts (Qwen4-35B-A3B) make a verified draft far cheaper: no expert misses. Fixed lengths 1 / 3 / 5 / 7
    // with the proposal head took 1.21-1.23 / 1.41-1.44 / 1.60-1.61 / 1.74-1.79 plain rounds on three prompts (NVFP4
    // Dense8, greedy, 512 tokens, INT8 KV, RTX 5090, 2026-12-04): 0.09 a draft and 0.13 of proposal. With Flash-Next's
    // priors the calibrated length left 0-4 % to fixed 7 drafts on those prompts; with these it decoded 3.5-8.9 % faster
    // than with Flash-Next's and 0.2-7.8 % faster than fixed 7 drafts (A B B A, fixed 7 repeating its earlier runs).
    static constexpr double kResidentDFlashDraftCost    = 0.09;
    static constexpr double kResidentDFlashProposalCost = 0.13;
    [[nodiscard]] double dflash_draft_cost() const noexcept {
        return options_.resident_experts ? kResidentDFlashDraftCost : kDFlashDraftCost;
    }
    [[nodiscard]] double dflash_proposal_cost() const noexcept {
        return options_.resident_experts ? kResidentDFlashProposalCost : kDFlashProposalCost;
    }
    // The online draft cost (width_cost): sample decay (about 50 rounds), the rounds and the share of
    // K's variance (of the mean square) it needs, its ceiling, and the cycle that counts as a gap.
    static constexpr double kCostDecay     = 0.98;
    static constexpr double kCostMinRounds = 16.0;
    static constexpr double kCostMinSpread = 0.02;
    static constexpr double kCostMax       = 2.0;
    static constexpr double kCostGapRatio  = 3.0;
    // Two-row rounds: at most 2 drafts per row, each costing kPairWidthCost plain two-row rounds
    // (C = 2 decode on the 5090, AIME prompts sampled: K = 1 and 2 rounds took 1.44 and 1.95 plain
    // two-row rounds; K = 3, 8 columns, took 3.1 and lost to plain decode; design 19.3.5).
    static constexpr std::int32_t kPairMaxDrafts = 2;
    static constexpr double kPairWidthCost       = 0.47;
    // The GDN prefill's sub-chunk: every prefill call starts on a multiple of it.
    static constexpr std::uint32_t kGdnGrid = 16;
    // Without free cache resume (the reproducible route) taps, coalescing and resumes sit on the prefill-chunk
    // grid, as Qwen3.5's do: a resumed prefill then runs the cold prefill's calls. Several prefill routes change
    // their arithmetic with the call's width (GDN: decode update at 1 column, recurrent kernel to 15, chunked from
    // 16; Q8 dense SIMT to 8 columns, MMA tiles beyond; BF16 dense by width; QSA attention split or unsplit; the
    // hyper-connection mix fused at decode widths), so a resume on the 16-token grid gave a position other bits
    // than the cold prefill: on Dense8 every resume of 1-17 tokens at 1040 against the cold [1024, L) call differed
    // (|dlogprob| up to 0.078; infernix_qwen4_resume_width_real_test, 2026-10-27).
    [[nodiscard]] std::uint32_t resume_grid() const noexcept {
        if (options_.free_cache_resume) { return 1U; }
        return static_cast<std::uint32_t>(std::max(chunk_, static_cast<std::int32_t>(kGdnGrid)));
    }
    // dflash2-pairs' width with --draft-tokens auto (dflash2_pair_width): a draft per row and the
    // two-row proposal in plain two-row rounds, fixed priors as for one row (an online fit chose
    // shorter lengths there and was slower). A pair round verifies MTP pair rounds' widths with the
    // same kernels, so a draft takes their kPairWidthCost (which also paid MTP's draft steps: an upper
    // bound here); the block proposal for two rows is taken as one row's share (kDFlashProposalCost) of
    // the longer two-row round. Neither is measured on DFlash2 pair rounds yet.
    static constexpr double kDFlashPairDraftCost    = kPairWidthCost;
    static constexpr double kDFlashPairProposalCost = 0.1;
    // The cumulative cut (MtpCumulative): each staged row's threshold (the device gate's for row 0 of
    // a one-row round, the host cut's for every row), and each row's draft log-probabilities, kept for
    // the verified chain's observe.
    std::array<float, kMaximumConcurrency> mtp_cumulative_threshold_{};
    // A fixed draft length's cut: log(--spec-min-p), -inf without one (every draft verified).
    double draft_min_logprob_ = 0.0;
    std::array<std::array<float, 8>, kMaximumConcurrency> mtp_draft_logprobs_{};
    // Prompt seeding (seed_prompt_experts): the LFRU count an expert gains when every token of the
    // prompt routed to it. Mixed-topic Dense8 decode, credit only: 64 -0.9 %, 256 -1.8 % time, and
    // replayed decode hits +0.34 / +0.59 / +0.54 points at 64 / 256 / 1,024 (design §19.3.27).
    static constexpr double kPromptSeedCredit = 256.0;
    // sampled-mtp-drafts (ProgramOptions::sampled_mtp_drafts) on a token domain the sparse
    // acceptance serves: sampled rows draw their drafts and skip the confidence cut.
    bool sampled_drafts_ = false;
    std::uint64_t pair_policy_rounds_            = 0;
    bool plain_round_ = false;

    // The neural drafter's most drafts per round (MTP's or DFlash2's), and whether a lane drafts.
    [[nodiscard]] std::int32_t neural_k() const noexcept { return mtp_ ? mtp_k_ : dflash_k_; }
    [[nodiscard]] bool drafter_live(const Lane& lane) const noexcept { return mtp_ ? lane.mtp_live : dflash2_; }

    // ---------------------------------------------------------------- DFlash2 drafter (dflash2_program.cpp)
    void allocate_dflash2(std::int32_t lanes, std::uint64_t& allocated);
    void create_dflash2_drafter();
    [[nodiscard]] std::int32_t dflash_feature_rows() const noexcept {
        return dim(plan_.dflash2_config->feature_width(c_.hidden_size));
    }
    // Feature columns [column, column + n) (BF16 [taps * H, n]).
    [[nodiscard]] Tensor dflash_feature_columns(std::int32_t column, std::int32_t n) const {
        return Tensor(static_cast<std::byte*>(dflash_features_.p) +
                          2ULL * static_cast<std::size_t>(dflash_feature_rows()) * static_cast<std::size_t>(column),
                      DType::BF16, {dflash_feature_rows(), n});
    }
    // Where a prefill call or forced tokens of `cols` columns leave their features: the call region's
    // last window. During another lane's layer walk, whose span holds the call region, forced tokens
    // use the round region (no round is pending between rounds) and keep its columns.
    [[nodiscard]] std::pair<std::int32_t, std::int32_t> dflash_call_region(std::int32_t cols) const noexcept {
        if (walk_.active) { return {0, std::min(cols, plan_.dflash_round_columns)}; }
        return {plan_.dflash_round_columns, std::min(cols, dim(plan_.dflash2_config->window))};
    }
    std::int32_t* dflash_host(std::size_t offset) const { return static_cast<std::int32_t*>(dflash_host_.data()) + offset; }
    std::int32_t* dflash_device(std::size_t offset) const { return static_cast<std::int32_t*>(dflash_device_.p) + offset; }
    // One proposal of proposal_drafts(batch) drafts for every row of a decode round (the rows' drafts land in
    // dflash_drafts_, their candidates and laws in the io at that stride); `while_drafting` runs on the host after
    // it is submitted, before its wait.
    // N-gram trees (ngram_tree_program.cpp). The tree of a one-row copy round's sources (drafts_[0] the copy) within
    // the row's budget, a chain (tree() false) when no other source continues differently.
    [[nodiscard]] qwen3_5::detail::NgramTree ngram_tree_for(std::uint32_t index, const runtime::RoundBudget& budget) const;
    // A tree round of lane `index` at `position`: each root-to-leaf path a verification row over the lane's state
    // (side rows writing copy-on-write pages), tree acceptance over the gathered columns, then the accepted path's
    // row as row 0 of a one-row round of the round's width (promote_path_row), committed by commit_verified.
    // A one-row DFlash2 round's tree (ops::candidate_selector_tree over the proposal's kept lattice, its first
    // `extent` positions) into the tree io, with its row and drafts on the host (dflash2_program.cpp).
    [[nodiscard]] qwen3_5::detail::NgramTree dflash2_tree(std::uint32_t index, std::int32_t extent, NeuralTreeShape shape);
    PendingBatch verify_paths(std::span<const SequenceHandle> sequences, std::uint32_t index, std::int32_t position,
                              const qwen3_5::detail::NgramTree& tree, Clock::time_point start, bool neural);
    // A tree round's pending batch: the accepted path's one-row round of width W (R rows verified), L tokens.
    PendingBatch finish_paths(std::span<const SequenceHandle> sequences, Lane& lane, std::int32_t R, std::int32_t W,
                              std::int32_t L, std::span<const std::uint32_t> path_lanes, Clock::time_point start);
    // Row `row` of a `rows`-row verification of width W as row 0 of a one-row round: its GDN, PLE and QSA records
    // and the drafter's inputs (QSA records re-laid for one row even when row is 0).
    void promote_path_row(std::int32_t row, std::int32_t rows, std::int32_t W);
    void dflash2_propose(std::span<const std::uint32_t> lanes, const std::function<void()>& while_drafting);
    // dflash2_propose's call over `batch` rows of the staged io (the proposal graph's body and the startup capture's).
    [[nodiscard]] execution::DFlash2ProposalCall dflash2_proposal_call(std::int32_t batch);
    // The drafts a round of `batch` rows proposes: a dflash2-rows round's rows_ceiling with a drafter causal within its
    // block (Qwen4-35B-A3B's), whose first drafts are then the full block's (row i of the block sees rows 0..i, the
    // dynamic convolution its predecessor, and the selector walks left to right), so the columns past what the round
    // can verify are not computed; every other round the drafter's block (dflash_k_). Fixed per batch size, so one
    // proposal graph per batch size holds. Against the full block (Dense8, INT8 KV, 2026-12-04; at two rows the same
    // rounds and accepted drafts): rounds of four rows 5.63 -> 5.41 s sampled and 5.52 -> 5.32 greedy, three 6.50 ->
    // 6.18, two 7.16-7.19 -> 7.08.
    [[nodiscard]] std::int32_t proposal_drafts(std::int32_t batch) const noexcept;
    // After a round's commit: each row's committed columns' features into its ring (`commit`: the
    // committed columns per row, already on the device at spec_layout_.commit).
    void dflash2_catch_up(std::span<const SequenceHandle> rows, std::int32_t W, const std::int32_t* commit);
    // dflash2_catch_up's two halves, for a commit graph that holds the materialization (commit_verified): the call
    // over a round of `batch` rows of width W, whose counts the device reads
    // at spec_layout_.commit, and each committing row's new frontier.
    [[nodiscard]] execution::DFlash2ContextCall dflash2_context_call(std::int32_t batch, std::int32_t W);
    void dflash2_settle_frontiers(std::span<const SequenceHandle> rows, const std::int32_t* commit);
    // After a prefill call or forced tokens (one row): its last window's features into the ring.
    void dflash2_call_context(std::int32_t batch, std::int32_t width);
    // A layer walk: a tapped layer's completed residual for the span's last window, and after the
    // span the window into the ring.
    void dflash2_walk_features(std::size_t first, std::size_t end, std::uint32_t layer, const Tensor& residual);
    // A drafter tapping mixer inputs (DFlash2Tap::MixerInput): where walked chunk c's columns of the span's feature
    // window land (none without it).
    std::optional<execution::MixerCapture> dflash2_walk_capture(std::size_t c);
    void dflash2_walk_context(Lane& lane, std::uint32_t index);
    // n consecutive positions from `first` of lane `slot`, whose features stand at `column`, into the ring.
    void dflash2_context(std::int32_t column, std::int32_t n, std::int32_t first, std::int32_t slot);
    // The stream waits for the prefix cache's copies of the lane's ring in flight (a restore, a copy-out).
    void dflash2_wait_copies(const Lane& lane);
    // A DFlash2 round's verification candidates and laws [16, K, batch] (their io offsets): a DFlash2
    // row's first drafts' from the proposal, an n-gram row's one-hot at its copied tokens. The
    // proposal's own planes when every drafting row is DFlash2's and K is the proposal's.
    std::pair<std::size_t, std::size_t> dflash2_verify_planes(std::int32_t batch, std::int32_t K);
    bool dflash2_          = false;
    bool dflash_round_     = false; // this verification's neural drafts are DFlash2's
    std::int32_t dflash_k_ = 0;
    DeviceBuffer dflash_ring_backing_, dflash_features_, dflash_device_;
    PinnedHostBuffer dflash_host_{1};
    DFlash2Io dflash_io_;
    std::unique_ptr<CyclicKVCache> dflash_ring_;
    std::unique_ptr<execution::DFlash2> drafter_;
    std::array<std::vector<std::int32_t>, kMaximumConcurrency> dflash_drafts_;
    std::array<std::int32_t, kMaximumConcurrency> dflash_confident_{}; // per row: drafts above draft_min_p
    std::array<std::array<float, 8>, kMaximumConcurrency> dflash_confidence_{}; // per row: each draft's
    // --draft-tokens auto: the calibrated length of row 0's proposal (draft_length.h), one draft more
    // every kProbeInterval rounds, so the deciles of longer drafts keep being measured.
    std::int32_t dflash2_auto_length(Lane& lane, std::int32_t most) {
        std::int32_t best = runtime::speculative::calibrated_draft_length(
            lane.dflash_calibration, std::span<const float>(dflash_confidence_[0].data(), static_cast<std::size_t>(most)),
            most, dflash_draft_cost(), dflash_proposal_cost());
        if (++lane.mtp_policy_rounds % kProbeInterval == 0) { best = std::min(best + 1, most); }
        return best;
    }
    // dflash2-pairs with --draft-tokens auto: the drafts per row a two-row round verifies after its
    // proposal (draft_length.h's pair_draft_width), from each row's expected tokens: a drafter row's
    // from its drafts' calibrated probabilities, a copy row's from its bucket's acceptance (its whole
    // copy is verified, so it bounds the width from below). `extents`: each row's drafts so far (at
    // most kPairMaxDrafts). One draft more every kProbeInterval pair rounds, as for one row.
    std::int32_t dflash2_pair_width(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> extents) {
        std::array<std::array<double, kPairMaxDrafts + 1>, 2> tokens{};
        std::int32_t least = 0, most = 0;
        for (std::size_t b = 0; b < 2; ++b) {
            const Lane& lane = lanes_[lanes[b]];
            const std::int32_t n = extents[b];
            most                 = std::max(most, n);
            const double p       = from_ngram_[b] && ngram_bucket_[b] >= 0
                                       ? lane.ngram_accept[static_cast<std::size_t>(ngram_bucket_[b])]
                                       : 0.0;
            if (from_ngram_[b]) { least = std::max(least, n); }
            double reach = 1.0;
            tokens[b][0] = 1.0;
            for (std::int32_t k = 1; k <= kPairMaxDrafts; ++k) {
                const auto at = static_cast<std::size_t>(k);
                if (k > n) {
                    tokens[b][at] = tokens[b][at - 1];
                } else if (from_ngram_[b]) {
                    reach *= p;
                    tokens[b][at] = tokens[b][at - 1] + reach;
                } else {
                    tokens[b][at] = runtime::speculative::expected_draft_tokens(
                        lane.dflash_calibration,
                        std::span<const float>(dflash_confidence_[b].data(), static_cast<std::size_t>(n)), k);
                }
            }
        }
        std::int32_t best = runtime::speculative::pair_draft_width(tokens[0], tokens[1], least, most,
                                                                   kDFlashPairDraftCost, kDFlashPairProposalCost);
        if (++pair_policy_rounds_ % kProbeInterval == 0) { best = std::min(best + 1, most); }
        return best;
    }
    // dflash2-rows (row_speculation_; DFlash2): rounds of two to rows_max_rows() rows, one proposal for every row and
    // one verify call of at most rows_columns() columns. Qwen4-35B-A3B's rounds of n rows at W columns a row cost (resident
    // Dense8, INT8 KV, sampled, ms a round from the rounds per wall second, 2026-12-04): 2 x 1 4.7, 2 x 2 6.4, 2 x 3 7.3,
    // 3 x 1 6.0, 3 x 2 8.1, 4 x 1 6.2, 4 x 2 9.0, 8 x 1 8.9, but 3 x 3 11.7, 2 x 5 11.5, 4 x 3 13.6 and 8 x 2 17.4: past
    // 8 columns a call leaves the narrow decode routes, so a round of resident experts never takes more.
    static constexpr std::int32_t kRowsMaxColumns = 8;
    // Offloaded experts (the FP8 artifact, own FP8 n-gram volume, INT8 KV, 16 segments of 512 + 256 tokens, sampled at
    // temperature 1, wall seconds, A B B A, RTX 5090, 2026-12-05): against pair rounds and plain rounds of three or more
    // rows, rounds of up to 8 columns took two lanes 4.3 %, three 17.5 % and four 15.8 % less time (greedy four lanes
    // 19 %). One cap of 16 columns for every row count took six lanes 7.5 % less, but four lanes 1.3 % more than 8
    // columns and eight 0.6 % more than plain rounds of eight rows. So up to four rows keep 8 columns and more rows take
    // one draft a row: against rounds of up to four rows, five lanes 10.76-10.83 -> 10.14-10.15 s, six 10.19-10.21 ->
    // 10.03-10.04; seven rows drafting against plain 10.14-10.16 -> 10.03-10.11; rounds of eight rows decode plain
    // (eight lanes with rounds of up to six rows 9.79-9.80 s against 9.77-9.79 without dflash2-rows). Where a round's
    // one verify call of 16 columns keeps the fork route (DeviceLayout::fork_columns: the bank's narrow kernels take it
    // and the staging covers its jobs), rounds of eight rows draft too: the FP8 artifact's exclusive layout, 129
    // staging slots set by a switch (the rule gives 128), eight lanes 9.59-9.62 -> 8.92-8.97 s against plain rounds of eight rows on the fork route
    // (2026-12-06, the same workload).
    static constexpr std::int32_t kRowsOffloadedMaxRows = 7;
    // The rows state's bounds: rounds of up to 16 columns, so up to 8 rows of one draft each.
    static constexpr std::int32_t kRowsColumnLimit = 16;
    static constexpr std::int32_t kRowsRowLimit    = kRowsColumnLimit / 2;
    // A rows round's column cap: kRowsMaxColumns. TEMPORARY (INFERNIX_TMP_ROWS_MAX_COLUMNS=N, 2..16): N instead, to
    // measure and profile rounds past the narrow routes' 8 columns.
    static std::int32_t rows_max_columns() noexcept {
        static const std::int32_t columns = [] {
            try {
                return static_cast<std::int32_t>(temporary_switches::integer("INFERNIX_TMP_ROWS_MAX_COLUMNS",
                                                                             kRowsMaxColumns, 2, kRowsColumnLimit));
            } catch (...) {
                return kRowsMaxColumns;
            }
        }();
        return columns;
    }
    // Resident experts (Qwen4-35B-A3B Dense8 and the bit-exact artifact) with --draft-tokens auto: rounds of up to six
    // rows, one draft a row past rows_max_columns() / 2 (the offloaded experts' form), each row count's drafting gated
    // by its measured cycles (rows_propose: a row count with no prior measures its plain cycle first). Rounds of seven
    // and eight rows decode plain: drafting them lost on Dense8 even with the gate (2026-12-08, against rounds of at
    // most four rows, sampled: 0.977 of the speed at seven lanes, 0.938 at eight; six rows 0.999 and 0.998 there,
    // 1.029 at five lanes). A fixed --draft-tokens, and mtp-rows (its rounds past four rows not measured there), keep
    // rows_max_columns() / 2.
    static constexpr std::int32_t kRowsResidentMaxRows = 6;
    // The most rows a rows round takes: resident experts kRowsResidentMaxRows with DFlash2 and --draft-tokens auto,
    // else rows_max_columns() / 2; offloaded experts kRowsOffloadedMaxRows, or kRowsRowLimit where a round of that many
    // rows keeps the fork route.
    static std::int32_t rows_max_rows(const ProgramOptions& o, const DeviceLayout& d) noexcept {
        if (o.resident_experts) {
            // The rows rounds are mtp-rows' wherever MTP is bound (ProgramImpl::mtp_ before dflash2_).
            return o.auto_draft_length && d.dflash2 && !d.mtp ? std::max(rows_max_columns() / 2, kRowsResidentMaxRows)
                                                              : rows_max_columns() / 2;
        }
        return std::max(rows_max_columns() / 2,
                        d.fork_columns >= rows_columns(kRowsRowLimit) ? kRowsRowLimit : kRowsOffloadedMaxRows);
    }
    // A round of `rows` rows' column cap: rows_max_columns(), and past rows_max_columns() / 2 rows one draft a row.
    static std::int32_t rows_columns(std::int32_t rows) noexcept { return std::max(rows_max_columns(), 2 * rows); }
    // A row count whose rounds expect drafting not to pay (their long-run expected speed-up below kRowsGainFloor) drafts
    // every kRowsProbe-th round to re-measure. The speed-up's average is slow: a weight of 0.1 let a short run of
    // low-confidence rounds gate rounds of four rows, and with only a probe in 16 updating it, half of them stayed plain
    // (sampled, four lanes, 5.79 s against 5.47 s at one draft a row every round, 2026-12-04).
    static constexpr std::uint64_t kRowsProbe  = 8;
    static constexpr double kRowsGainWeight    = 0.02;
    static constexpr double kRowsGainFloor     = 0.95;
    // No row count is gated before this many drafted rounds: the calibration starts cold, and a gated row count updates
    // its average only on its probes (rounds of four rows stayed plain through most of a short run, 2026-12-04).
    static constexpr std::uint64_t kRowsGateRounds = 64;
    static constexpr std::uint64_t kRowsReport = 256; // drafted rounds of a row count between its Debug reports
    // A round of n rows at W columns a row in plain rounds of n rows, before each width has kTimeSamples cycles: the
    // measurements above (the proposal included), 2 x 4 extrapolated from 8 x 1's 8.9 ms.
    static constexpr std::array<std::array<double, kRowsColumnLimit + 1>, kRowsRowLimit + 1> kRowsCostPrior{{
        {},
        {},
        {0.0, 1.0, 1.37, 1.55, 1.89, 0.0, 0.0, 0.0, 0.0},
        {0.0, 1.0, 1.36, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 1.0, 1.44, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    }};
    struct RowsCycles {
        std::array<double, kRowsColumnLimit + 1> seconds{};        // [W]: a round's cycle, W = 1 a plain round's
        std::array<std::uint32_t, kRowsColumnLimit + 1> samples{};
        double gain        = 0.0;                                   // the best drafting width's expected speed-up
        std::uint64_t rounds = 0, gated = 0, plain = 0;            // drafted rounds; gated ones; plain rounds by the gate
        std::uint64_t gain_rounds = 0;                             // drafted rounds in `gain` (restarts: rows_cost)
        std::uint64_t measures = 0;                                // proposing rounds while the plain cycle is unmeasured
        std::array<std::uint64_t, kRowsColumnLimit + 1> widths{};  // the widths chosen since the last report
    };
    std::array<RowsCycles, kRowsRowLimit + 1> rows_cycles_{};
    bool row_speculation_ = false;
    // The round just formed, whose cycle the next round of as many rows measures (observe_round).
    std::int32_t rows_last_ = 0, rows_last_width_ = 0;
    bool rows_last_drafted_ = false;

    // The most drafts a row of a round of `rows` rows verifies: rows_columns(rows) / rows columns a row.
    [[nodiscard]] std::int32_t rows_ceiling(std::int32_t rows) const noexcept {
        return std::max(0, std::min(neural_k(), rows_columns(rows) / rows - 1));
    }
    // A round of `rows` rows at `width` columns a row, in plain rounds of as many rows: its measured cycles once both
    // widths have kTimeSamples, else the prior (and past the prior's widths a column a row of 0.45).
    [[nodiscard]] double rows_cost(std::int32_t rows, std::int32_t width) const noexcept {
        if (width <= 1) { return 1.0; }
        const RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
        const auto w        = static_cast<std::size_t>(width);
        if (c.samples[1] >= kTimeSamples && c.samples[w] >= kTimeSamples && c.seconds[1] > 0.0) {
            return c.seconds[w] / c.seconds[1];
        }
        const double prior = kRowsCostPrior[static_cast<std::size_t>(rows)][w];
        return prior > 0.0 ? prior : 1.0 + 0.45 * static_cast<double>(width - 1);
    }
    void record_rows_cycle(std::int32_t rows, std::int32_t width, double seconds) {
        RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
        auto& mean    = c.seconds[static_cast<std::size_t>(width)];
        auto& n       = c.samples[static_cast<std::size_t>(width)];
        // A cycle that held an idle gap or another call (a prefill chunk, an admission) is not a round's.
        if (n >= kTimeSamples ? seconds > kCostGapRatio * mean : seconds > kFirstCycleSeconds) { return; }
        mean = n == 0 ? seconds : n < kTimeSamples ? mean + (seconds - mean) / static_cast<double>(n + 1)
                                                   : (1.0 - kTimeWeight) * mean + kTimeWeight * seconds;
        n    = std::min<std::uint32_t>(n + 1U, 1U << 30);
        // A resident row count without a prior priced its rounds on the column guess until its plain cycle was
        // measured: its speed-up average restarts there, so the gate reads measured costs only. Offloaded experts keep
        // the gate they were measured with (2026-12-05/06).
        if (options_.resident_experts && width == 1 && n == kTimeSamples && !rows_prior(rows)) { c.gain_rounds = 0; }
    }
    // Whether kRowsCostPrior has a round of `rows` rows (two to four rows, the measured table).
    static bool rows_prior(std::int32_t rows) noexcept { return kRowsCostPrior[static_cast<std::size_t>(rows)][2] > 0.0; }
    // Whether a round of `rows` rows proposes: always with a fixed --draft-tokens; with auto unless the row count's
    // drafted rounds expected, in the long run, less than kRowsGainFloor of a plain round's tokens per time, then every
    // kRowsProbe-th round. With resident experts a row count with no prior (five and six rows) leaves every
    // kRowsProbe-th round plain until its plain cycle has kTimeSamples: a plain cycle is measured only on a round that
    // proposed nothing, so without these the gate never saw one and priced rounds of eight rows on the column guess
    // (1.45 for two columns a row where Dense8 measured ~1.7: drafted rounds of seven and eight rows ran at 0.95 of
    // plain, 2026-12-08). Offloaded experts keep the gate they were measured with (2026-12-05/06).
    bool rows_propose(std::int32_t rows) {
        RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
        if (options_.auto_draft_length && options_.resident_experts && !rows_prior(rows) &&
            c.samples[1] < kTimeSamples && c.rounds > 0 && ++c.measures % kRowsProbe == 0) {
            ++c.plain;
            return false;
        }
        if (!options_.auto_draft_length || c.rounds < kRowsGateRounds || c.gain >= kRowsGainFloor) { return true; }
        if (++c.gated % kRowsProbe == 0) { return true; }
        ++c.plain;
        return false;
    }
    // A rows round's drafts per row with --draft-tokens auto, after its proposal: the K in [least, most] that maximizes
    // the rows' expected tokens (a drafter row's from its drafts' calibrated probabilities, a copy row's from its
    // bucket's acceptance) over rows_cost(rows, 1 + K). K = 0 (a plain round) stays a choice, its spent proposal counted.
    // The best K >= 1's expected speed-up over a plain round of these rows feeds rows_propose. One draft more every
    // kProbeInterval rounds keeps the next width measured.
    std::int32_t rows_width(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> extents) {
        const auto rows        = static_cast<std::int32_t>(lanes.size());
        const std::int32_t cap = rows_ceiling(rows);
        std::array<std::array<double, kRowsColumnLimit>, kRowsRowLimit> tokens{};
        std::int32_t least = 0, most = 0;
        for (std::int32_t b = 0; b < rows; ++b) {
            const Lane& lane     = lanes_[lanes[static_cast<std::size_t>(b)]];
            const std::int32_t n = std::min(extents[static_cast<std::size_t>(b)], cap);
            most                 = std::max(most, n);
            const double p       = from_ngram_[static_cast<std::size_t>(b)] && ngram_bucket_[static_cast<std::size_t>(b)] >= 0
                                       ? lane.ngram_accept[static_cast<std::size_t>(ngram_bucket_[static_cast<std::size_t>(b)])]
                                       : 0.0;
            if (from_ngram_[static_cast<std::size_t>(b)]) { least = std::max(least, n); }
            auto& row  = tokens[static_cast<std::size_t>(b)];
            double reach = 1.0;
            row[0]       = 1.0;
            for (std::int32_t k = 1; k <= cap; ++k) {
                const auto at = static_cast<std::size_t>(k);
                if (k > n) {
                    row[at] = row[at - 1];
                } else if (from_ngram_[static_cast<std::size_t>(b)]) {
                    reach *= p;
                    row[at] = row[at - 1] + reach;
                } else {
                    row[at] = runtime::speculative::expected_draft_tokens(
                        lane.dflash_calibration,
                        std::span<const float>(dflash_confidence_[static_cast<std::size_t>(b)].data(), static_cast<std::size_t>(n)), k);
                }
            }
        }
        least = std::min(least, most);
        std::int32_t best = least;
        double best_score = -1.0, best_drafting = 0.0;
        for (std::int32_t k = least; k <= most; ++k) {
            double sum = 0.0;
            for (std::int32_t b = 0; b < rows; ++b) { sum += tokens[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)]; }
            // The proposal is spent: K = 0 still pays it on top of a plain round (dflash_proposal_cost() of one), as
            // every drafted width's measured cycle does. Priced as a plain round alone, K = 0 took a quarter of the
            // rounds of four rows that one draft a row would have sped up (sampled, 5.78 s against 5.47, 2026-12-04).
            const double score = sum / (k == 0 ? 1.0 + dflash_proposal_cost() : rows_cost(rows, 1 + k));
            if (k >= 1) { best_drafting = std::max(best_drafting, sum / rows_cost(rows, 1 + k)); }
            if (score > best_score) {
                best_score = score;
                best       = k;
            }
        }
        RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
        if (most >= 1) {
            const double gain = best_drafting / static_cast<double>(rows);
            // The mean of the first 1 / kRowsGainWeight drafted rounds, then the slow average.
            const double weight = std::max(kRowsGainWeight, 1.0 / static_cast<double>(c.gain_rounds + 1));
            c.gain              = c.gain_rounds == 0 ? gain : (1.0 - weight) * c.gain + weight * gain;
        }
        ++c.gain_rounds;
        if (++c.rounds % kProbeInterval == 0) { best = std::min(best + 1, most); }
        ++c.widths[static_cast<std::size_t>(1 + best)];
        if (c.rounds % kRowsReport == 0) { report_rows(rows); }
        return best;
    }
    // An mtp-rows round's chain length, before drafting (MTP's draft steps cost by their count, so unlike a DFlash2
    // proposal they are not spent before the choice): rows_ceiling with a fixed --draft-tokens; with auto the K in
    // [0, rows_ceiling] that maximizes the rows' expected tokens (a live drafter row's 1 + the products of its
    // per-position acceptance, mtp_accept; any other row's 1) over rows_cost(rows, 1 + K), K = 0 a plain round. One
    // draft more every kProbeInterval rounds keeps the next width measured.
    std::int32_t mtp_rows_length(std::span<const std::uint32_t> lanes) {
        const auto rows        = static_cast<std::int32_t>(lanes.size());
        const std::int32_t cap = rows_ceiling(rows);
        bool live              = false;
        for (const std::uint32_t lane : lanes) { live = live || drafter_live(lanes_[lane]); }
        if (!live || cap <= 0) { return 0; }
        if (!options_.auto_draft_length) { return cap; }
        // Until this row count has kTimeSamples plain cycles, every kRowsProbe-th round stays plain to measure one:
        // a plain cycle is recorded only on a round that drafted nothing, and the prior (DFlash2's, with its
        // proposal, or the 0.45-a-column guess where it has none) would otherwise price drafting for good.
        RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
        if (c.samples[1] < kTimeSamples && ++c.gated % kRowsProbe == 0) {
            ++c.plain;
            ++c.widths[1];
            return 0;
        }
        std::array<double, kRowsColumnLimit> reach{};
        reach.fill(1.0);
        double tokens = static_cast<double>(rows), best_score = tokens, best_drafting = 0.0;
        std::int32_t best = 0;
        for (std::int32_t k = 1; k <= cap; ++k) {
            for (std::int32_t b = 0; b < rows; ++b) {
                const Lane& lane = lanes_[lanes[static_cast<std::size_t>(b)]];
                if (!drafter_live(lane)) { continue; }
                auto& r = reach[static_cast<std::size_t>(b)];
                r *= lane.mtp_accept[static_cast<std::size_t>(k - 1)];
                tokens += r;
            }
            const double score = tokens / rows_cost(rows, 1 + k);
            best_drafting      = std::max(best_drafting, score);
            if (score > best_score) {
                best_score = score;
                best       = k;
            }
        }
        const double gain   = best_drafting / static_cast<double>(rows);
        const double weight = std::max(kRowsGainWeight, 1.0 / static_cast<double>(c.rounds + 1));
        c.gain              = c.rounds == 0 ? gain : (1.0 - weight) * c.gain + weight * gain;
        if (++c.rounds % kProbeInterval == 0) { best = std::min(best + 1, cap); }
        if (best == 0) { ++c.plain; }
        ++c.widths[static_cast<std::size_t>(1 + best)];
        if (c.rounds % kRowsReport == 0) { report_rows(rows); }
        return best;
    }
    // A row count's Debug report every kRowsReport drafted rounds: the widths chosen, the rounds the gate left plain,
    // the measured cycles and the expected speed-up.
    void report_rows(std::int32_t rows) {
        RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
        std::string widths, cycles;
        for (std::int32_t w = 1; w <= rows_columns(rows) / rows; ++w) {
            const auto at = static_cast<std::size_t>(w);
            if (c.widths[at] != 0) { widths += " W" + std::to_string(w) + ":" + std::to_string(c.widths[at]); }
            if (c.samples[at] != 0) {
                char cell[48];
                std::snprintf(cell, sizeof(cell), " W%d %.2f ms", w, 1e3 * c.seconds[at]);
                cycles += cell;
            }
        }
        char text[512];
        std::snprintf(text, sizeof(text),
                      "%s, rounds of %d rows: widths%s; %llu rounds plain by the gate; cycles%s; expected "
                      "speed-up of drafting %.2f",
                      mtp_ ? "mtp-rows" : "dflash2-rows", rows, widths.c_str(), static_cast<unsigned long long>(c.plain),
                      cycles.c_str(), c.gain);
        diagnostic(text, DiagnosticLevel::Debug);
        c.widths = {};
        c.plain  = 0;
    }
    std::vector<DecodeGraph> dflash_propose_graphs_; // batch - 1
    std::vector<DecodeGraph> dflash_context_graphs_; // (batch - 1) * max_width_ + width - 1

    // Speculative verification (max_width_ > 1).
    std::int32_t max_width_   = 1;
    std::int32_t chain_width_ = 1; // DeviceLayout::chain_width: every chain's and copy's widest round
    std::int32_t round_width_ = 1;
    std::size_t proposer_tokens_ = 0;
    DeviceBuffer records_backing_, ple_records_, qsa_records_, spec_device_;
    PinnedHostBuffer spec_host_{1};
    SpecLayout spec_layout_;
    GdnReplayRecords records_;
    std::vector<std::optional<ops::GdnReplayFoldPlan>> folds_;
    std::array<std::vector<std::int32_t>, kMaximumConcurrency> drafts_;
    // The n-gram gate of verification rounds (design §12.3): the pinned ready word, its last
    // published value (strictly increasing, never 0) and per-lane device wait statistics.
    PinnedHostBuffer gate_host_{64};
    std::uint32_t gate_sequence_ = 0;
    DeviceBuffer gate_stats_;
    // A prompt call's rows read behind the gate without the expert stream (run_rows_behind), and the event recorded
    // after that call: the next such call takes the image only once its copy has run.
    PinnedHostBuffer gate_rows_host_{1};
    CudaCompletionEvent gate_rows_done_{device_};
    // The commit gate (CommitGate): its pinned ready word and last published value (strictly increasing, never 0),
    // the verification results' event the host waits on instead of the stream, and the commit it holds.
    PinnedHostBuffer commit_gate_host_{64};
    std::uint32_t commit_gate_sequence_ = 0;
    CudaCompletionEvent results_ready_{device_};
    struct CommitGate {
        bool staged        = false; // the verification staged `word`
        bool pending       = false; // and launched its commit graph behind it
        std::uint32_t word = 0;
        std::int32_t batch = 0, width = 0;
    } commit_gate_;
    // BF16 [1]: NgramTableConfig::fp8_scale, or FP32 [1]: NgramTableConfig::nvfp4_scale, when another
    // volume records it
    DeviceBuffer ngram_scale_;
    std::vector<std::uint8_t> live_;
    std::vector<std::int32_t> window_;
    std::vector<std::uint32_t> row_ids_;
    std::optional<std::uint32_t> transaction_lane_;
    std::optional<ResumeState> pause_; // the open Pause transaction's result
    bool replaying_ = false;           // the open binding replays toward a paused frontier
    std::uint64_t next_epoch_          = 0;
    std::uint64_t next_transaction_    = 0;
    std::uint64_t pending_transaction_ = 0;
    std::uint64_t revision_            = 1;
    // ---------------------------------------------------------------- vision (vision_program.cpp)
    // The encode window of the items ending past the reused prefix [0, reused).
    [[nodiscard]] std::shared_ptr<const VisionAdmission> plan_vision(const qwen3_5::PreparedPromptData& prompt,
                                                                     std::uint32_t reused = 0) const;
    void vision_reserve(Lane& lane, std::shared_ptr<const VisionAdmission> admission,
                        const qwen3_5::PreparedPromptData& prompt);
    // The window's frames are part of its binding's reservation: vision_lend lends them right after
    // the binding reserved its KV (the KV may grow into the frames first, never after a lease), or
    // returns the unreserved outcome when it cannot. Another lane holding the frames defers the
    // admission (no pages short); with every other lane idle the request is refused
    // (media_budget_exceeded). Failing a binding step instead would fail the Engine.
    [[nodiscard]] std::optional<BindingReservation> vision_lend(Lane& lane, std::uint32_t index);
    // Before such a binding reserves its KV, on an otherwise idle Program whose frames cannot hold
    // the window: the elastic KV pool's idle top (Host-backed cached blocks first) returns to them.
    void vision_make_room(const VisionAdmission* vision);
    // What the window may take now, and with no lease out (testing::vision_lend_limit caps both).
    [[nodiscard]] std::uint64_t vision_lendable() const noexcept;
    [[nodiscard]] std::uint64_t vision_lend_capacity() const noexcept;
    [[nodiscard]] static bool vision_encoded(const Lane& lane) noexcept { return !lane.vision || lane.vision->encoded; }
    void vision_step(Lane& lane);
    void vision_release(Lane& lane) noexcept;
    // The image columns of a prefill call [begin, begin + width), staged into the io; null without any.
    const execution::VisionInput* stage_vision(Lane& lane, std::uint32_t begin, std::int32_t width);
    // Per MTP sub-chunk: the cells whose next token is an image token; null without media.
    const execution::VisionInput* stage_mtp_vision(Lane& lane, std::uint32_t first, std::int32_t cells,
                                                   std::int32_t subchunks);
    // The call inputs that point into the io.
    execution::VisionInput vision_input_;
    std::vector<execution::VisionInput> mtp_vision_inputs_;

    // The prefix cache, declared last so it is destroyed first: it returns its page leases to pool_
    // and its lane image reads gdn_ and the lane buffers.
    prefix::StateImageLayout image_layout_;
    std::unique_ptr<prefix::LaneStateImage> lane_image_;
    std::unique_ptr<prefix::PrefixCache> prefix_;
    // The last quote (prefix_select without a lane) chose a source being read from the SSD tier.
    bool prefix_ssd_wait_ = false;
    // After the prefix cache and the SSD tier, so its threads (the monitor and the worker running the tiers' memory
    // jobs) stop first (start_ram_resize).
    std::unique_ptr<runtime::expert_offload::RamMonitor> ram_;
    // The resize under way (maintain_ram): a release or a growth, the reading that asked for it, and what each tier
    // gave back or took back so far.
    struct RamResize {
        bool release           = false;
        bool trim              = false; // the start's trim (trim_host_tier)
        std::uint64_t asked_at = 0;
        std::uint64_t prefix = 0, experts = 0;
    };
    std::optional<RamResize> ram_resize_;
    std::uint64_t ram_reserve_ = 0;
    bool ram_trim_             = false; // an automatic Host tier trims once after the start
    // While requests run, the earliest time the next retired expert chunk may be page-locked again (maintain_ram).
    static constexpr std::chrono::seconds kChunkGrowthSpacing{2};
    Clock::time_point ram_next_chunk_growth_{};
    // The growth so far of the pieces the monitor asks for one after another (maintain_ram logs it once they stop).
    std::uint64_t ram_grown_prefix_ = 0, ram_grown_experts_ = 0;
    std::uint64_t next_capture_ = 0;
    std::array<std::span<const cudaEvent_t>, 2> next_waits_{};
    PinnedHostBuffer flush_host_{1};
    DeviceBuffer flush_device_;
    cudaEvent_t flush_uploaded_ = nullptr;

    // Last: its thread reads the source, the control law and the residency, so it stops first.
    std::unique_ptr<VramMonitor> monitor_;
};

} // namespace detail
} // namespace infernix::models::qwen4
