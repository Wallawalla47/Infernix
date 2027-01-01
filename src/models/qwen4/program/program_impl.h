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
#include "core/range_batch.h"
#include "core/tensor.h"
#include "core/vram_budget.h"
#include "core/weight_view.h"
#include "core/plan_exceeded.h"
#include "models/ablate/gate.h"
#include "models/ablate/request_gate.h"
#include "models/score_beginning.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "runtime/speculative/block_copies.h"
#include "runtime/speculative/copy_cooldown.h"
#include "runtime/speculative/copy_offer.h"
#include "runtime/speculative/ngram_proposer.h"
#include "runtime/speculative/ngram_tree.h"
#include "models/qwen4/execution/dflash2.h"
#include "models/qwen4/execution/dspine2.h"
#include "models/qwen4/execution/forward.h"
#include "models/qwen4/program/ngram_tree_testing.h"
#include "models/qwen4/program/miss_costs.h"
#include "models/qwen4/program/graph_first_use.h"
#include "models/qwen4/program/prefix/test_taps.h"
#include "runtime/speculative/draft_length.h"
#include "models/qwen4/execution/parameters.h"
#include "models/qwen4/frontend/ngram_hash.h"
#include "models/qwen4/expert_offload.h"
#include "runtime/expert_offload/decode_promotions.h"
#include "runtime/expert_offload/placement.h"
#include "models/qwen4/program/calibrated_order.h"
#include "models/qwen4/program/round_timing.h"
#include "runtime/expert_offload/drafter_pool.h"
#include "runtime/expert_offload/elastic_frames.h"
#include "runtime/expert_offload/elastic_kv.h"
#include "runtime/expert_offload/prefix_pressure.h"
#include "runtime/prefix_cache/paused_captures.h"
#include "runtime/prefix_cache/queue_holds.h"
#include "models/qwen4/program/ngram_volume.h"
#include "models/qwen4/program/packed_round.h"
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
#include "infernix/ops/certified_head.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/gdn_replay.h"
#include "infernix/ops/ple.h"
#include "infernix/ops/qsa.h"
#include "infernix/ops/sampling.h"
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
// opener), or neither (a first turn, a shared boundary, the root). Echo is the endpoint of the prompt's latest reply,
// which the client therefore sent back token for token, in a history that shows it returns all a reply can hold
// (PreparedPromptData::returns_reasoning): so will the next reply come back. Endpoint is any other.
enum class PrefixFollow : std::uint8_t { Unknown, Endpoint, Echo, Opener };

[[nodiscard]] constexpr bool from_endpoint(PrefixFollow follow) noexcept {
    return follow == PrefixFollow::Endpoint || follow == PrefixFollow::Echo;
}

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

// What a request published that a non-finite failure withdraws (prefix_withdraw; hybrid-prefix-cache-spec §7.8), from its
// first binding on: a pause hands it to the resume, so a failure after the resume withdraws what was published before the
// pause too.
struct PrefixPublished {
    std::vector<runtime::prefix_cache::NodeRef> owned; // the blocks whose Device copy is its page
    std::vector<std::uint64_t> captures;               // its captures before a lane's latest (LanePrefix::capture)
    // The snapshots the first capture of a binding superseded: the withdrawal restores them (superseded snapshots are
    // evicted first), so a resend resumes from them.
    std::vector<runtime::prefix_cache::SnapshotRef> superseded;
    std::uint64_t saves = 0; // the cache file's saves at its admission
    // For the count of prompt tokens it made reusable (FinishResult::cache_created_prompt_tokens), once it was paused: what
    // its first binding reused, and its deepest snapshot up to the pause.
    std::optional<std::uint32_t> first_reuse;
    std::uint32_t deepest_paused = 0;
};

// One lane's prefix-cache state.
struct LanePrefix : PrefixPublished {
    bool reuse = false;
    // ResolvedExecutionOptions::publish_endpoint: a /v1/decide request's finish leaves no endpoint (its blocks and taps
    // still publish); a pause's own resume point is captured regardless (RX-1280).
    bool publish_endpoint = true;
    bool background       = false; // ResolvedExecutionOptions::background: the idle pass does not move the conversation on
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
    // The position of its planned tap that stands for the generation opener (PlannedTap::opener); 0: none.
    std::uint32_t opener = 0;
    std::vector<runtime::prefix_cache::TapExclusion> exclusions; // Vision spans: no snapshot inside
    // Block lookup hashes: the prompt's, extended by publication over the generated blocks; the
    // prompt's cumulative Vision keys, and the key every block after the prompt carries.
    std::vector<std::uint64_t> hashes, extras;
    std::uint64_t trailing_extra = 0;
    // The admission's diagnostics: the prompt prefix held as cached blocks, and the bytes its
    // restore copied back from the Host tier.
    std::uint32_t cached_tokens  = 0;
    std::uint64_t restored_bytes = 0;
    // Its logits went non-finite (set by the commit that releases its row): the release withdraws what it published.
    bool withdraw       = false;
    // `capture` belongs to a request that paused on this lane (PrefixPublished::captures) or to a tool-call hold: the
    // lane never forgets it.
    bool capture_lent   = false;
    // The request was cancelled or failed before its end: its endpoint is no state its conversation continues.
    bool abandoned      = false;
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
    std::optional<VisionEncodeTimes> timer; // one interval per encode step (RX-341)
    // The pass under way or next (VisionWindowPlan::passes), its first item and that item's first column of the handoff.
    std::size_t pass_index = 0, pass_item = 0, pass_column = 0;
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
// with the prefix and its rows go through the gate instead. `costs` is the multiplicity planner's MissCostParams.
struct IoLayout {
    std::size_t ids = 0, positions = 0, rope = 0, block_rope = 0, slots = 0, rows = 0, columns = 0, gate = 0, divisor = 0,
                head_ranks = 0, head_slack = 0, mask_slots = 0, costs = 0, ngram = 0,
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
// commit gate's expected word (CommitGate), uploaded with everything before `licensed`, `keep_laws` whether a row's draft
// laws are its proposal's (0: a copy's, one-hot). A packed round's (packed_round.h):
// `first` and `row`, its ops::PackedRows, `slots`, each request's state slot, and at commit + kPackedRows, behind the
// requests' counts, whether each column commits (0 or 1).
struct SpecLayout {
    std::size_t target = 0, drafts = 0, extents = 0, lengths = 0, anchors = 0, gate = 0, keep_laws = 0, first = 0, row = 0,
                slots = 0, licensed = 0, counts = 0, accepted = 0, commit = 0, words = 0;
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
    std::size_t anchors = 0, frontiers = 0, valid = 0, slots = 0, gate = 0, ids = 0, positions = 0, drafts = 0,
                confidence = 0, candidates = 0, q = 0, verify_candidates = 0, verify_q = 0, context_positions = 0,
                context_count = 0, context_slot = 0,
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
    // The widest call the expert cache's route log takes: a pair call joins a whole chunk and its tail (pair_ready).
    std::int32_t route_columns = 0;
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
    // The exact window of every KV layer and lane (prefix::KvWindowGeometry; zero for a storage without one), and
    // the block a tree round's paths keep their own exact rows in, an attention layer's bytes (core/kv_window_rows.h;
    // zero without trees or a window).
    std::size_t window = 0, held_rows = 0;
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
    // dspine2: the rounds' drafter is DSpine2's (docs/maintainer/dspine2.md), in its round geometry.
    bool dflash2 = false, dspine2 = false;
    std::uint32_t dspine2_candidates = 0; // its pass-1 candidates (DSpine2Config::candidates)
    std::int32_t dflash_k = 0, dflash_round_columns = 0, dflash_columns = 0;
    std::size_t dflash_features = 0, dflash_ring = 0;
    CyclicKVCacheLayout dflash_ring_layout;
    DFlash2Io dflash_io;
    std::optional<DFlash2Config> dflash2_config;
    // Causal scoring: the window's final residuals (BF16 [S*H, max_context]), one tile's FP32 logits
    // and its targets, log-probabilities and distributions, and the last prompt token's hidden states
    // (BF16 [H, layers], ScoreOptions::prompt_hidden_states) (ProgramImpl::causal_score).
    std::size_t score_residuals = 0, score_logits = 0, score_logits16 = 0, score_io = 0, score_hidden = 0;
    // block-copies: a lane's state and a block's final residuals.
    std::size_t block_state = 0, block_residuals = 0;
    // Resident experts and several lanes: the area of a prompt call that is divided by layers (walk_bytes of one chunk).
    std::size_t resident_walk = 0;
    // --dynamic-ablation: the gate probe's hidden states (BF16 [H, layers, kGateProbeColumns]) and the lanes' cut bytes.
    std::size_t gate_probe = 0, gate_lanes = 0;
    ProgramDevicePlan bytes;
};

// The narrowest prompt call that is divided by layers beside replies (ProgramImpl::walks_resident), and about one unit's work in columns
// over all layers.
inline constexpr std::uint32_t kResidentWalkColumns = 1024;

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

// The match-length buckets a copy's acceptance is learned in (ProgramImpl::ngram_bucket).
inline constexpr std::size_t kNgramBuckets = 5;

// A paused request (design §19.3.13): what its lane held besides model state. The pause published
// the state at `target` to the prefix cache (a request the cache publishes); a resume binds the
// ledger from the deepest cached state up to `target` and replays the rest without sampling.
struct ResumeStateImpl {
    std::uint32_t target = 0;   // the paused frontier: the positions the lane's state held
    bool generated       = false; // paused after its first token (the ledger runs past the prompt)
    std::uint32_t counted = 0;  // a prompt pause: the prompt frontier the Engine had counted as prefilled
    std::vector<std::int32_t> history; // prompt, then committed output
    std::vector<std::uint32_t> forced; // history positions of the forced tokens, ascending (Lane::forced)
    std::vector<std::uint32_t> splits; // ledger positions of the generated execution splits (Lane::splits)
    std::uint32_t prompt_tokens = 0;
    // Prefix-cache lookup keys over the ledger (the prompt's, extended over published output
    // blocks), and the capture the pause published.
    std::vector<std::uint64_t> hashes;
    std::uint64_t capture = 0;
    PrefixPublished published;
    runtime::prefix_cache::PausedCaptures::Token captures_token; // keeps the results of published.captures known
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
    std::array<double, kNgramBuckets> ngram_accept{}; // the n-gram copies' acceptance per match-length bucket
    runtime::speculative::CopyCooldown copy_cooldown;
    double drafter_tokens = 0.0, drafter_columns = 0.0, tree_gain = 0.0; // copy_choice / tree_score inputs
    double neural_tree_gain = 0.0; // neural_tree_choice
    std::uint64_t drafter_rounds = 0;
    double copyable_tokens = 0.0, copyable_columns = 0.0;
    std::uint64_t copyable_rounds = 0;
    std::vector<ConstrainedDraw> constraint_trace;
    ExpertResidency::Stats cache_at_admission;
    std::uint64_t cpu_served_at_admission = 0;
    HostExpertTier::Stats tier_at_admission{}; // SSD tier mode: the request's baselines travel with it (RX-436)
    expert_cache::HostTier::Losses losses_at_admission{};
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
        // History positions of the forced tokens (append_forced), ascending: the penalties count only the tokens the
        // sampler chose, live and in a resume's rebuilt counts alike, as on every family (CU-03, owner 2026-12-13).
        std::vector<std::uint32_t> forced;
        // Ledger positions where a generated span was run as its own pass (a canonical reasoning close, committed
        // or forced), ascending: a replay ends a call at each (replay_calls.h). Valid for `splits_epoch`'s binding.
        std::vector<std::uint32_t> splits;
        std::uint64_t splits_epoch = 0;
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
        // (vision_seconds_of) without waiting, and waited for when the request ends or pauses
        // (settled_vision_seconds).
        std::optional<VisionEncodeTimes> vision_timer;
        // The tower runs from the request's admission on, and its first prompt unit waits for what is left of it then.
        struct TowerWait {
            std::optional<Clock::time_point> started; // until that unit begins
            std::optional<double> ahead;              // the seconds the tower had by then
        };
        TowerWait tower_wait;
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
        std::unique_ptr<runtime::speculative::NgramProposer> proposer; // copy proposals over history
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
        // DSpine2: the positions up to dflash_frontier the ring holds without a gap (context_advanced, at most the
        // ring's). Rounds of more rows than any verifies write no context (keeps_context), so a lane drafts again only
        // once the ring holds what a proposal reads (drafter_live).
        std::uint32_t dflash_run = 0;
        // Draft-length policy (design 11.3): conditional acceptance of each draft position.
        std::array<double, 8> mtp_accept{};
        std::uint64_t mtp_policy_rounds = 0;
        MtpCumulative mtp_cumulative; // the argmax chains' cumulative cut
        // DFlash2 (--draft-tokens auto): a draft's acceptance (given the earlier ones') by its
        // selector probability's decile.
        runtime::speculative::DraftCalibration dflash_calibration;
        // Conditional acceptance of an n-gram copy
        // position by the proposal's match length (kNgramBuckets).
        std::array<double, kNgramBuckets> ngram_accept{};
        runtime::speculative::CopyCooldown copy_cooldown; // rests the copies after consecutive misses (RX-1465)
        runtime::speculative::BlockCopies block;          // block-copies: when a copy goes on in one prompt call
        runtime::speculative::CopyOffer copy_offer; // the last round's copy, unless it was verified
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
    static DeviceLayout plan_device(const ProgramOptions& o, const Config& config, std::int32_t public_tokens);
    // plan_device with `top_up_pages` above the pool's floor reserved for top_up_kv (0: none).
    static DeviceLayout plan_device_pages(const ProgramOptions& o, const Config& config, std::int32_t public_tokens,
                                          std::uint32_t top_up_pages);

    // The SSD tier's ring: a call's CPU jobs hold their ring slots until the call's answer, and a pass's
    // fetched records until the pass has copied them, so it holds both with a pass to spare.
    static std::uint32_t tier_ring_slots(const ProgramOptions& o, std::int32_t staging_slots) {
        return std::max<std::uint32_t>(128, tier_cpu_jobs(o) + 2U * static_cast<std::uint32_t>(staging_slots));
    }
    // The experts of one call the CPU serves at most.
    static std::uint32_t tier_cpu_jobs(const ProgramOptions& o) {
        return o.cpu_expert_workers > 0 && o.cpu_expert_jobs > 0
                   ? std::min<std::uint32_t>(std::max(o.cpu_expert_jobs, o.cpu_assist_jobs),
                                             static_cast<std::uint32_t>(ops::offloaded_moe::kMaxCpuJobs))
                   : 0U;
    }

    // The chunks of the KV backing that pages [0, pages) of every plane and the block tables need.
    static std::vector<std::uint8_t> kv_chunks(const DeviceLayout& d, std::uint32_t pages);
    static std::size_t kv_mapped_bytes(const DeviceLayout& d, std::uint32_t pages) {
        return runtime::expert_offload::kv_chunk_bytes(kv_chunks(d, pages));
    }

    // 16-bit-activation experts' wide route under these options, which sizes the workspace: --a8-activations'
    // (GGUF, NVFP4 W4A16 and block-FP8 banks; the exact layout, with a block-FP8 bank's MXFP8 x plane),
    // expert-fp8-pair's (block-FP8 banks; the same layout), the expert-a4-residual fast paths' (NVFP4 W4A16 banks, two
    // or three terms, or three x terms with two h terms) or ggml-bf16-prefill's (GGUF banks' BF16 stage-decode tiles;
    // the exact layout), in the Forward's order.
    static ops::offloaded_moe::WideA16 wide_a16(const ProgramOptions& o) noexcept;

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
        const std::int32_t rounds = row_rounds(o, d, lanes)    ? (rows_packed(o, d) ? kPackedColumns : rows_columns(verify_rows(o, d, lanes)))
                                    : pair_rounds(o, d, lanes) ? 2 * (1 + std::min(kPairMaxDrafts, drafts))
                                                               : 0;
        return std::max(d.max_width, rounds);
    }
    static std::int32_t round_columns(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes) noexcept {
        return std::max(lanes, verify_columns(o, d, lanes));
    }
    // A verifying round the startup capture takes graphs for (capture_graph_set): its rows, its widest verification
    // and, with MTP, the most draft steps a row. One row up to max_width (its drafter's width, past which n-gram
    // copies' widths wait for their first use); with dflash2-rows or mtp-rows two to verify_rows rows at up to
    // rows_drafts drafts a row, or in packed rounds of `totals` columns; else with pair speculation and a neural drafter two
    // rows at one shared draft length of at most kPairMaxDrafts.
    struct VerifiedShape {
        std::int32_t rows = 1, widest = 1, drafts = 0;
        std::span<const std::int32_t> totals{}; // packed_sizes: no rectangle then
    };
    static std::vector<VerifiedShape> verified_shapes(const ProgramOptions& o, const DeviceLayout& d,
                                                      std::int32_t lanes);
    // The canonical Qwen4-35B thinking close is 23 tokens. Other
    // spellings of that length use exactly the same device inputs.
    static constexpr int kCloseWidth = 23;
    static constexpr int kCloseContext = 2048;
    static bool captures_close(const ProgramOptions& o, const DeviceLayout& d) noexcept {
        return o.resident_experts && d.lanes == 1 && d.dflash2 && !d.dspine2 && !d.mtp &&
               !o.ablation_gate && d.chunk >= kCloseWidth && d.static_columns >= kCloseWidth;
    }
    static constexpr int kFirstPromptWidth = 16;
    static constexpr int kLastPromptWidth = 56;
    static constexpr int kPromptContext = 4096;
    static constexpr int kDenseContext = 1024;
    // Short single-lane verification only. Keep full-context graphs
    // for the remainder of the request and all wider copies.
    static int dense_widths(const ProgramOptions& o, const DeviceLayout& d, int widest) noexcept {
        return captures_close(o, d) && o.max_context > kDenseContext && !o.causal_scoring ?
            std::max(0, std::min(widest, 8) - 1) : 0;
    }
    static int prompt_graph_count(const ProgramOptions& o, const DeviceLayout& d) noexcept {
        const auto last = std::min({kLastPromptWidth, d.chunk, d.static_columns});
        // Capture a single prompt for lane zero even on multi-lane
        // servers. GDN prompt state is fixed at capture (see run).
        return o.resident_experts && d.dflash2 && !d.dspine2 && !d.mtp && !o.ablation_gate &&
               !o.causal_scoring && last >= 48 ? last - kFirstPromptWidth + 1 : 0;
    }
    // The CUDA graph executables a Program of `lanes` lanes can instantiate: the startup capture's, walked over the
    // same shapes, and the one-row copy widths it leaves to their first use (graph_first_use.h). The fixed pool's
    // reserve and the KV top-up price them (candidates RX-186, 2026-12-14: the plan counted every batch size and
    // width, 208 graphs where 31 can run at eight resident DFlash2 lanes, and held 704 MiB more back from the
    // context the start could admit). capture_graph_set checks its captures against it.
    static std::uint32_t reachable_graphs(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes);
    // Those of them that are CutGraphs.
    static std::uint32_t cut_graphs(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes);

    // The workspace arena of a Program with `lanes` lanes and the plan's widths: the forward at its
    // widest call (a prefill chunk or the widest round), sampling, acceptance and the drafter. The
    // plan sizes the arena with the Program's lane count; the per-lane report compares lane counts.
    static std::size_t workspace_bytes(const TextConfig& c, const ProgramOptions& o, const DeviceLayout& d,
                                       std::int32_t lanes, std::int32_t columns);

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

    ProgramImpl(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options);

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
                                 .duplicate_landings = s.duplicate_landings,
                                 .cpu_served = cpu_service_ ? cpu_service_->served_experts() : 0};
    }

    // ---------------------------------------------------------------- admission
    RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options);

    // The positions one round may write past the lane's frontier: a verification's columns and the
    // MTP drafter's cells (design §19.3.13).
    std::uint32_t round_positions() const noexcept {
        const std::int32_t block = options_.block_copies ? runtime::speculative::BlockCopies::kLongest + 1 : 1;
        return static_cast<std::uint32_t>(std::max({max_width_, mtp_ ? mtp_k_ + 1 : 1, block})) + 1U;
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
                                std::optional<PrefixSelection> selection) const;

    // The prefix cache's choice for the request (without a lane: a lane-resident snapshot is credited
    // at start_binding), then a root start.
    // A paused request (`paused`) is quoted as its binding will choose: one paused after its first token over
    // its ledger (bind_replay), whose deepest state is its pause's capture past the prompt. Quoted over the prompt
    // alone, it waited for the SSD tier to promote a prompt snapshot its binding never used.
    std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan& base, const ResumeState* paused);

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
                                     const SourceCandidate& source, ResumeState* resume);

    // ---------------------------------------------------------------- pause and replay (design §19.3.13)

    // The lane's request-level state a pause keeps (everything but the model state and the pages).
    void save_request(const Lane& lane, ResumeStateImpl& r) const;

    void restore_request(Lane& lane, const ResumeStateImpl& r);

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
    // `quote`: the source the Engine chose (hybrid_sources); a root quote binds the root, as agreed (RX-1016).
    BindingReservation bind_replay(const BasePlanImpl& b, std::uint32_t index, ResumeStateImpl& r, const QuoteImpl& quote);

    // The lane's n-gram copy proposer over its whole history: O(context) host work, so it runs once the prompt's (or
    // a replay's) last call and its sampler are enqueued and the device is busy with them, not inside the binding before
    // the first call. Its memory comes from the proposers earlier requests released (lazy storage), their pages touched
    // already: a fresh 18 MiB (a 262,144-token context) cost 2.5 ms a request to allocate and fill. Its first readers are the first decode round's proposal and the commits' appends (forced tokens append
    // only to a proposer that exists), all after that call; nothing before it reads the proposer.
    void build_proposer(Lane& lane) {
        if (max_width_ <= 1 || options_.ngram_draft_tokens == 0 || lane.proposer) { return; }
        // The one of a finished request that holds the most of this history (the conversation's last turn), else any, else a new one.
        std::size_t best = kept_proposers_.size(), most = 0;
        for (std::size_t i = 0; i < kept_proposers_.size(); ++i) {
            if (const std::size_t n = kept_proposers_[i]->shared(lane.history); best == kept_proposers_.size() || n > most) { best = i, most = n; }
        }
        if (best < kept_proposers_.size()) {
            lane.proposer = std::move(kept_proposers_[best]);
            kept_proposers_.erase(kept_proposers_.begin() + static_cast<std::ptrdiff_t>(best));
        } else {
            lane.proposer = std::make_unique<runtime::speculative::NgramProposer>(proposer_tokens_, proposer_tokens_ / 2, /*lazy_storage=*/true);
        }
        const std::size_t held = lane.proposer->begin(lane.history);
        lane.proposer->append(std::span<const std::int32_t>(lane.history).subspan(held));
        // Extra spellings from messages, such as code without line numbers.
        if (lane.prompt) {
            const auto& prompt = qwen3_5::PreparedPromptAccess::view(*lane.prompt);
            lane.proposer->ingest_latest(prompt.ngram_sources, lane.history.size());
            // Then the reply's records; what a replay brings of the reply stands in the index already and is read once more here.
            lane.proposer->follow_records(prompt.records, std::span<const std::int32_t>(lane.history).subspan(std::min(prompt.token_ids.size(), lane.history.size())));
        }
    }

    // Penalty counts over the request's sampled output so far (the sampler counts the tokens it draws; Lane::forced
    // positions are left out), counted on the host: a binding may overlap a round that still uses the workspace. upload_pinned copies the
    // table at the call (its staging ring), so the next lane's binding rewrites penalty_host_ without waiting for
    // the device: no stream synchronization holds the Engine thread behind the queued rounds.
    void rebuild_token_counts(const Lane& lane);
    // The lane's penalty counts, zeroed, for the sampling parameters it holds; none for a request with neither penalty
    // (the samplers count nothing where the table is null).
    void bind_token_counts(Lane& lane, std::uint32_t index);

    // Pauses a resident at its committed boundary (design §19.3.13): the prefix cache receives the
    // lane's blocks and its state at the frontier, exactly as a consistent abort leaves them, the
    // lane is released and a Pause transaction hands the Engine the ResumeState.
    bool start_pause(SequenceHandle sequence);

    // The tokens a pause of `sequence` now would recompute on its resume (Program::pause_replay_tokens):
    // none where prefix_finish captures the lane's endpoint at its frontier, otherwise the frontier past
    // the lineage's deepest snapshot (inside a layer walk's span, without free cache resume, or while
    // the MTP blocks are unfinished).
    std::uint32_t pause_replay_tokens(SequenceHandle sequence) const noexcept;

    // One prefill call of a resumed lane's ledger toward its paused frontier, without sampling.
    ReplayProgress advance_replay(SequenceHandle sequence);

    // Grows each unit's lane to its next round (design §19.3.13): a decode or control unit needs the
    // positions it writes, a verification's columns and the drafter's cells, within the request's
    // extent. A shortage cached blocks and the elastic pool cannot cover is reported, and the Engine
    // reclaims or pauses a resident (Scheduler::preemption_victim).
    runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units,
                                               runtime::ReserveMode mode = runtime::ReserveMode::Reclaim);

    // Advances the binding: a media prompt's encode window one step per call (design §19.3.2; other
    // lanes run between steps), then the lane is published.
    ContextProgress poll_context(runtime::CancellationFlagView cancellation);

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
    bool hybrid_reclaim(runtime::ContextResourceUsage shortage);

    // Whether every lent frame is held by a lease a round boundary can return (the prefill stream
    // ring and the wide arena; not a layer walk's area or a vision window), so growth needs only
    // their return (hybrid_reclaim).
    [[nodiscard]] bool leases_returnable() const noexcept {
        if (!kv_elastic_ || !residency_ || walk_.active || wide_active_) { return false; }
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
    PrefillProgress advance_prefill(SequenceHandle sequence, runtime::TokenMaskProvider* masks);
    // Program::prefill_may_complete (rounds.cpp).
    [[nodiscard]] bool prefill_may_complete(SequenceHandle sequence) const;
    [[nodiscard]] bool prefill_excludes(SequenceHandle sequence) const;

    // A prefill call's routes into the residency: the lane's prompt uses (note_prompt_routes), then the
    // round's policies. TEMPORARY (INFERNIX_TMP_CONTINUING_PROMPT=<fraction>, candidates CF-01): a prompt
    // whose reused prefix covers at least that fraction of it is a continuing conversation turn. Its
    // calls count toward neither the cache's scores nor the prompt seed and start no promotions (every
    // column passes as not live), so the conversation's decode experts keep their ranks against the
    // turn's new tokens (a tool result, a pasted file).
    // A pair call passes its head: the residency runs the two calls' rounds (ExpertResidency::after_parts), each
    // with the promotions its own call starts.
    void apply_prompt_routes(Lane& lane, std::int32_t width, std::size_t promotions, PairHead head = {});

    // Prompt seeding (design §19.3.27): a prefill call's per-token routes, read from the route log
    // its after_round is about to apply, add to the lane's prompt uses. A layer walk's span counts
    // its last chunk, the one its route log holds; a prefill group's lane its columns from `first_column`.
    void note_prompt_routes(Lane& lane, std::int32_t width, std::int32_t first_column = 0);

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
                                     Clock::time_point start, PairHead head = {});

    // The Begin the Engine admitted the request with, fixed at binding (a snapshot evicted since
    // must not change it).
    const runtime::BeginSummary& prefill_summary(const Lane& lane) const noexcept { return lane.begin; }

    PendingBatch decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                        runtime::TokenMaskProvider* masks);
    // decode()'s round of one column a row, the rows' frontier tokens.
    PendingBatch decode_plain(std::span<const SequenceHandle> sequences, std::span<const std::uint32_t> lanes,
                              std::span<const std::int32_t> positions, Clock::time_point start);

    runtime::ExecutionTiming append_forced(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens,
                                           std::uint32_t stride,
                                           std::span<const std::optional<std::uint32_t>> splits,
                                           runtime::ExecutionTiming* failed_timing);

    // Records the execution split of a span that begins at ledger position `base` (the history size before its tokens
    // were appended): the frontier is `split_after` tokens into it. Throws before changing anything when the split is
    // outside the span of `count` tokens or not past the last one.
    void record_generated_split(Lane& lane, std::size_t base, std::size_t count,
                                std::optional<std::uint32_t> split_after);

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

    CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions);

    DiscardResult discard(PendingBatch&& pending) noexcept;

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
    void release_finished(SequenceHandle sequence) noexcept;

    FinishResult finish_lane(SequenceHandle sequence, bool release_lane) noexcept;

    AbortResult abort(SequenceHandle sequence) noexcept;

    // After a RecoverableExecutionError: every lane is released without publishing anything (the
    // failed round's state is unknown), the cache's transfers in flight land, and a cache the
    // failure may have published into is emptied. False when that fails (the device itself failed;
    // the Engine then fails everything).
    bool recover_after_failure(runtime::RecoveryCause cause) noexcept;
    void release_lanes() noexcept;  // every lane that is not free
    void forget_rounds() noexcept;  // an open transaction, pause or round, and what the last one left to the next

    void release_all() noexcept;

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

    MemorySummary memory() const noexcept;
    std::uint64_t kv_mapped_bytes() const noexcept;

    // RuntimeStats::memory (the prefix cache's Host and SSD tiers are the Engine's to fill).
    MemoryUsage memory_usage() const noexcept;

    std::uint64_t revision() const noexcept { return revision_; }

private:
    // The Program's own pinned host buffers (memory_usage's staging).
    std::uint64_t pinned_buffer_bytes() const noexcept {
        std::uint64_t bytes = 0;
        for (const PinnedHostBuffer* buffer :
             {&score_host_, &gate_probe_host_, &nonfinite_flags_, &unpackable_flags_, &grammar_host_, &io_host_, &host_sampled_, &host_configs_,
              &pair_host_, &penalty_host_, &constraint_pinned_, &readout_host_, &tree_host_, &device_error_, &walk_host_, &mtp_host_,
              &dflash_host_, &spec_host_, &gate_host_, &gate_rows_host_, &embed_ids_host_, &commit_gate_host_, &flush_host_}) {
            bytes += buffer->size();
        }
        return bytes;
    }

    // Promotions per layer call (design section 19.2): one per decode round measured fastest; a
    // promotion moves as many PCIe bytes as serving the expert once zero-copy.
    static constexpr std::size_t kDecodePromotionsPerLayer  = runtime::expert_offload::DecodePromotions::kPerLayer;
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
    // The promotions a layer may make behind a round that advanced `tokens` (its longest row's): decode_promotions.h.
    std::size_t decode_budget(std::uint32_t tokens);
    // The interval at the measured link (design §19.3.12): a promotion's bytes cost less wall time
    // on a faster link, whose rounds leave it more idle, so it promotes proportionally more often
    // (x8 4, x16 2; the x16 value is derived, not measured).
    std::uint64_t promotion_interval() const noexcept {
        const double scaled = static_cast<double>(kDecodePromotionInterval) * kReferenceLinkBytesPerSecond / link_bytes_per_second_;
        return static_cast<std::uint64_t>(std::clamp(std::lround(scaled), 1L, 8L));
    }
    runtime::expert_offload::DecodePromotions decode_promotions_;
    // Whether decode promotes faster behind a text that turned to another kind (DecodePromotions::observe): Flash-Next with every expert in
    // RAM. Where decode waits for the link already, as on the 122B, the copies hold its misses up (design §19.3.60).
    [[nodiscard]] bool follows_text() const noexcept { return cpu_service_ && !tier_ && !offloaded_35b(); }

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
        std::int32_t width    = 1;     // the round's columns per row (1 in a packed round, whose columns are the rows)
        std::array<std::int32_t, kPackedColumns> lanes{}; // its rows' lanes
        // A DFlash2 proposal drafted the round (MTP off): its commit leaves the update to the next proposal.
        bool to_proposal      = false;
    };
    DeferredRound deferred_;

    // The round's update, registered after any earlier one has settled.
    void defer_round(std::int32_t columns, std::uint32_t tokens, bool live, std::int32_t width,
                     std::span<const std::uint32_t> lanes, bool to_proposal = false);

    void settle_round();

public:
    // The Program's entry points that can touch the expert cache, launch a forward or report on it settle a deferred
    // update first (program.cpp; DeferredRound), after releasing a gated commit (CommitGate), as settling may wait for
    // the device. Planning and accessors do neither.
    void settle_deferred() {
        abandon_commit_gate();
        settle_round();
    }
    // The same for an entry point that may not throw: an update that fails is dropped, as a failed round's is. A shortage of
    // GPU memory is returned, for the caller to hand to the Engine.
    [[nodiscard]] std::exception_ptr settle_deferred_or_drop() noexcept {
        abandon_commit_gate();
        try {
            settle_round();
        } catch (const DeviceMemoryExhausted&) {
            deferred_.pending = false;
            return std::current_exception();
        } catch (...) {
            deferred_.pending = false;
        }
        return {};
    }

    // A call between two decode rounds that is no part of their cycle: a prefill chunk or group, an admission or its
    // context transaction, a forced append, a pause or replay, a finish or an abort, a score, a cache save, maintenance,
    // recovery (Program forwards each), and a graph capture. The next round measures no cycle, so no estimate takes
    // that call's time or an idle gap before it (RX-69: a first one-row cycle holding a 5 s idle gap kept the draft
    // cost's prior through 160 rounds).
    void interrupt_round() noexcept { round_interrupted_ = true; }

private:
    // ---------------------------------------------------------------- VRAM monitor (design §19.3.7)
    // The expert frames follow the device's free memory (runtime/expert_offload/elastic_frames.h), and the monitor
    // also wakes an idle Engine for the KV pool's idle shrink.
    void start_vram_monitor(const VramDemand& demand) {
        frames_->set_startup_limit({sizing_.headroom, sizing_.reserve});
        if (!options_.vram_monitor) { return; }
        frames_->set_due([this] { return kv_idle_due(); });
        frames_->start(demand, device_.device, options_.vram_grow_delay_seconds);
    }

public:
    void set_maintenance_waker(std::function<void()> waker) {
        if (ram_) { ram_->set_waker(waker); }
        if (frames_) { frames_->set_waker(waker); }
        if (prefix_ && prefix_->ssd() != nullptr) {
            prefix_->ssd()->set_waker(waker);
            prefix_->ssd()->set_report([this](DiagnosticLevel level, const std::string& line) { diagnostic(line, level); });
        }
        waker_ = std::move(waker);
    }
    // The SSD tier's transfers land while the Engine is idle: applied, and its write-back continued.
    void maintain_storage() {
        if (prefix_) { prefix_->service_ssd(); }
    }

    // ---- RAM pressure (Program::start_ram_resize, runtime/expert_offload/prefix_pressure.h) ----
    void start_ram_resize(std::uint64_t reserve_bytes, bool trim_host_tier) {
        if (!(prefix_ && prefix_->host_tier()) && !tier_) { return; }
        namespace paged = runtime::paged_prefix;
        paged::ExpertPressure experts;
        if (tier_) {
            experts.tier        = tier_.get();
            experts.closed      = [this] { return closed_expert_tier() != nullptr; };
            experts.quiet       = [this] { return quiet_expert_tier() != nullptr; };
            experts.synchronize = [this] { device_.synchronize(); };
            experts.resident    = [frames = residency_->host_table()](std::uint32_t key) { return frames[key] >= 0; };
        }
        ram_ = std::make_unique<paged::HostPressure>(
            paged::HostTierOps::of(prefix_ && prefix_->host_tier() ? prefix_.get() : nullptr), device_.device, reserve_bytes,
            trim_host_tier, options_.diagnostics, std::move(experts));
        if (waker_) { ram_->set_waker(waker_); }
    }

    // The SSD tier when it may resize now: no binding open, the deferred round settled (no round open), no prompt
    // stream holding its slots, and the promotions that have landed published, which drops their slots' H2D pins, with
    // none queued (the device's record table is uploaded from the dirty keys before the next round).
    HostExpertTier* quiet_expert_tier() {
        if (!tier_ || !residency_ || in_transaction()) { return nullptr; }
        settle_deferred();
        // A walk whose prompt needed no round after it (a reply of one token) leaves the slots its stream borrowed.
        if (tier_->stream_slots() != 0 && !walk_.active && !tier_->round_open()) { residency_->abandon_round(); }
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
    // the Engine calls it when the monitor or the worker woke it).
    void maintain_ram(bool idle) {
        if (ram_) { ram_->maintain(idle); }
    }

    // Where the warm start's ranking and counts came from.
    enum class SeedSource { None, Saved, Calibrated };

    // The saved state the warm start seeds from (or the calibrated order), and its source. The SSD tier's slot pool
    // (HostExpertTier::fill_pool) reads it before the tier exists, for the same fill order.
    std::pair<expert_cache::ExpertStateLoad, SeedSource> startup_expert_state(bool report);

    // ---- warm start (design §19.3.5 S4b) ----
    // Fills the frames from the saved state, before the first request; without one (a first start, a
    // state of another artifact, or no file given: the bench and the tools), from the calibrated expert
    // order when the model has its shape, unless --expert-state off asked for an empty cache. With the
    // SSD tier, RAM is filled first (the frames load from it), then the seeds' RAM copies are released
    // and their slots refilled with the next keys of the fill order, so the two levels hold different
    // experts. Only a given file is read or saved.
    void warm_start_experts();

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
    // Dense8 and NVFP4-QAD artifacts and recipe A, whose CPU route the planner was measured on) and on Flash-Next's
    // NVFP4 W4A16 ones (FP4-Local, one and two requests, 26 December 2026: 115.2 -> 118.6 tok/s) and IQ3_S (80 drawn replies
    // twice: 242.8 -> 246.0 tok/s, +1.3 % [+0.6, +2.1]), the divisor/share plan elsewhere; INFERNIX_TMP_MULT_MISS_PLAN=off (or 0) keeps the divisor/share plan, =on (or 1) runs the planner
    // on every bank; another value is reported and ignored.
    [[nodiscard]] bool mult_miss_plan();

    void init_mult_miss_plan(execution::ForwardExperts& experts);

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
    [[nodiscard]] std::vector<std::uint32_t> tier_fill_order(const expert_cache::SavedState* state) const;

    // The SSD tier's first RAM pass, before the frames' warm start reads from it.
    TierFill prefill_tier(const expert_cache::SavedState* state, SeedSource source);

    // After the frames' warm start: the seeds are in VRAM, so their RAM copies (shadows) give their
    // slots to the next keys of the fill order, most-used first, and the least-used keep theirs. A
    // seed VRAM later evicts is demoted into RAM when it outranks the coldest resident (T4), as any
    // key without a host copy. Slots still free once every other key has a host copy (the exclusive
    // layout's reserve) hold shadows of the least-used seeds, the first a prefill's loan or decode
    // evicts, so those evictions keep a RAM copy instead of leaving the expert to the SSD.
    void finish_tier_fill(const TierFill& fill, std::uint32_t seeded);

    // The frames' warm start from the saved state or the calibrated order; returns how many experts
    // it loaded.
    std::uint32_t warm_start_frames(const expert_cache::ExpertStateLoad& load, SeedSource source);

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
    void check_device_error();
    // Every word of ops::moe_front's exchange missing again, on the device stream: at the start, and after a failed round, whose
    // blocks may have given up waiting and left a value the next call would take for its own.
    void clear_front_exchange();

public:
    // Writes the saved state (at stop, and from maintain_expert_state). Never throws.
    void save_expert_state() noexcept;
    // Forgets the CPU rate this start took when the run contradicts it (placement.h cpu_rate_doubted), once.
    void doubt_cpu_rate() noexcept;
    runtime::expert_offload::KeptCpuRate kept_cpu_rate_;
    // Between requests: saves when rounds ran since the last save and 10 minutes have passed.
    void maintain_expert_state() noexcept {
        if (options_.expert_state.empty() || !residency_) { return; }
        if (!expert_state_.due(std::chrono::steady_clock::now(), residency_->stats().routed, kExpertStateInterval)) { return; }
        save_expert_state();
    }

    // At the end of a run: reports the expert cache's routed uses and hits per layer (the whole
    // run, not one request) as one Engine diagnostic, beside report_cache's per-request line.
    void report_cache_layers() noexcept;

private:
    // A seeded count is capped, so an expert used heavily in an old session yields to new uses.
    static constexpr std::uint32_t kSeedCountCap = 16;
    // ProgramOptions::expert_seed_share: the share of the frames a warm start fills (the best-ranked
    // experts); the rest stay free for the fill phase's landing (S4), so a workload unlike the saved state
    // still fills quickly.
    static constexpr std::chrono::minutes kExpertStateInterval{10};
    expert_cache::StateSaveSchedule expert_state_;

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
    void apply_vram_target(bool idle);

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
                     std::span<const std::int32_t> lanes = {}, std::int32_t first_column = 0);

    // Reports the expert cache over the finished request (and since start) as an Engine diagnostic,
    // or on stderr without an observer.
    void report_cache(const Lane& lane) noexcept;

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
    void report_lane_cost(std::int32_t lanes, std::uint64_t record_stride) noexcept;

    // Reports the finished request's n-gram row traffic and GPU waits (design 12.4).
    void report_ngram(const Lane& lane) noexcept;

    std::uint32_t* gate_ready() const { return static_cast<std::uint32_t*>(gate_host_.data()); }
    // The ready word of a prompt call's rows (run_rows_behind), apart from the rounds': with resident experts such a call may
    // still wait on the device when the next decode round publishes its own word, and the gate waits for equality.
    std::uint32_t* prompt_gate_ready() const { return gate_ready() + 16; }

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

    // Whether anyone reads a Debug line: a report that asks the device for its figures is not made otherwise.
    [[nodiscard]] bool shows_debug() const noexcept {
        const auto& observer = options_.diagnostics;
        try {
            return observer.callback && (!observer.enabled || observer.enabled(DiagnosticLevel::Debug));
        } catch (...) { return true; }
    }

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
    // ledger put it. The rate decides which prompt calls read their rows behind the gate (rows_fit_gate).
    void probe_ngram_volume() noexcept;

    // Whether a prompt call of `width` tokens may read its n-gram rows behind the gate (run_rows_behind): on new
    // text, at the probed rate, its reads take well under what the GPU waits (row_gate_timeout_ns), and under a quarter of that
    // where the SSD tier's expert reads may share the drive. A call past the wait fails every running request, and
    // a drive that is merely slow would do that on each long prompt; such a call reads its rows before the launch
    // (the same bits). A table in RAM always fits.
    [[nodiscard]] bool rows_fit_gate(std::int32_t width) const noexcept;

    // The io bytes a decode or verification round of `columns` columns reads: everything before
    // the n-gram rows (ids, positions, slots, table rows, logit columns) and its columns' rows.
    // Prefill and forced-token calls also read the MTP and vision words after the rows (io_tail).
    std::size_t io_prefix(std::int32_t columns) const {
        return io_layout_.ngram + static_cast<std::size_t>(columns) * hash_.heads() * ngram_table().row_bytes;
    }

    // The io words after the n-gram rows (MTP ids, cells, rotations, vision columns): [io_tail(), io_layout_.bytes).
    // The rows between a call's own (io_prefix) and these are the widest call's, so a call moves neither them
    // (candidates MR-12: a 6-token call copied and uploaded the whole layout, ~1 ms of host copies and a 0.8 ms
    // upload on the 35B with its BF16-P12 volume).
    std::size_t io_tail() const noexcept { return io_layout_.mtp_ids; }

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

    // The tower's time when a request ends or pauses (ML-03: it read 0): its stop may still have been in flight at the
    // lane's release, or the lane may end or pause before that release, so the stop is waited for here. By then it has
    // long completed, so the wait is a query. A failed device reports the time already known.
    static double settled_vision_seconds(const Lane& lane) noexcept {
        try {
            if (lane.vision_timer) { return lane.vision_timer->settled_elapsed_ms() * 1e-3; }
            if (lane.vision && lane.vision->encoded && lane.vision->timer) {
                return lane.vision->timer->settled_elapsed_ms() * 1e-3;
            }
        } catch (const std::exception&) {
        }
        return lane.vision_seconds;
    }

    // A request's timings as it ends (finish, abort, a cancelled or failed row).
    GenerationTimings final_timings(const Lane& lane) const {
        GenerationTimings out = timings(lane);
        out.vision_seconds    = settled_vision_seconds(lane);
        out.prefill_seconds   = prompt_seconds(lane, out.vision_seconds);
        return out;
    }

    static void begin_prompt_unit(Lane& lane) {
        if (!lane.tower_wait.started) { return; }
        lane.tower_wait.ahead = static_cast<double>(elapsed_ns(*lane.tower_wait.started)) * 1e-9;
        lane.tower_wait.started.reset();
    }
    // The prompt units' time without the part of the tower's `vision_seconds` that the first of them waited for: it counted as image
    // time and as prompt time (IC-D239). Where other requests' rounds waited for the tower, it was in no prompt unit.
    static double prompt_seconds(const Lane& lane, double vision_seconds) {
        const double units  = static_cast<double>(lane.prefill_ns) * 1e-9;
        const double waited = lane.tower_wait.ahead ? std::max(0.0, vision_seconds - *lane.tower_wait.ahead) : 0.0;
        return std::max(0.0, units - waited);
    }

    GenerationTimings timings(const Lane& lane) const {
        GenerationTimings out;
        out.prefill_seconds      = prompt_seconds(lane, vision_seconds_of(lane));
        out.decode_seconds       = static_cast<double>(lane.decode_ns) * 1e-9;
        out.decode_share_seconds = static_cast<double>(lane.decode_share_ns) * 1e-9;
        out.vision_seconds       = vision_seconds_of(lane);
        return out;
    }

    // A round's commit is part of its execution: its host span joins its rows' decode time (the prefill's for the
    // prefill's first token), as decode() and the prefill calls charge theirs.
    void charge_commit(std::span<const SequenceHandle> rows, Clock::time_point start, bool decode_round);

    void release(std::uint32_t index) noexcept;

    // Whether the elastic pool could grow to make `need` pages available (the quote's check).
    bool kv_growable(std::uint32_t need) const noexcept {
        return static_cast<std::uint64_t>(pool_->available_pages()) + kv_grow_pages() >= need;
    }

    // The pages one growth could add at most: grow_kv takes up to every frame, and none while frames
    // are lent, unless only leases hybrid_reclaim can return hold them (an estimate; grow_kv
    // decides).
    std::uint32_t kv_grow_pages() const noexcept;

    // Zeroes a slot's recurrent state, PLE convolution history, QSA tails (and exact-window tags) and
    // penalty counts.
    void reset_slot(std::uint32_t slot);
    // What a lane's state consists of beside its KV pages: of the KV windows the tags alone, or every plane.
    [[nodiscard]] std::vector<DeviceRange> state_ranges(std::uint32_t slot, bool whole_windows) const;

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
    // The same for a packed call of `columns` columns, which holds a block start a column.
    void stage_packed_rope(const Lane& lane, std::uint32_t first, std::int32_t count, std::int32_t columns,
                           std::int32_t column) const {
        stage_rope(lane.rope, first, count, io_words(io_layout_.rope, 3ULL * columns), columns, column);
        const auto start  = block_start_rope(lane.rope, first, static_cast<std::uint32_t>(r_));
        const auto starts = io_words(io_layout_.block_rope, 3ULL * columns);
        for (std::int32_t c = column; c < column + count; ++c) { stage_rope_value(start, starts, columns, c); }
    }

    // The columns a round may give `lane` from its frontier on: those its KV pages hold (reserve_units: one round's,
    // within the request's extent). The block table's entries behind them are an earlier request's.
    [[nodiscard]] std::int32_t column_room(const Lane& lane) const noexcept {
        const auto pages = static_cast<std::int64_t>(lane.prefix.page_base) + static_cast<std::int64_t>(lane.pages.size());
        return static_cast<std::int32_t>(std::max<std::int64_t>(pages * kPagedKVPageSize - lane.state_tokens, 0));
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

    // The n-gram rows of verification row b's columns [from, to); its column 0, at position p, is the call's column `first`.
    void stage_verify_ngram(Lane& lane, std::size_t b, std::int32_t p, std::int32_t first, std::int32_t from, std::int32_t to) {
        if (from >= to) { return; }
        const std::int32_t context = static_cast<std::int32_t>(c_.ple.ngram.ngram_size) - 1;
        window_.clear();
        for (std::int32_t q = p + from - context; q < p + to; ++q) { window_.push_back(verify_token(lane, b, p, q)); }
        read_ngram(lane, to - from, static_cast<std::size_t>(first + from));
    }

    // A round of several rows whose columns change from `before` to `after` keeps the n-gram rows it has staged
    // (`staged[b]` columns of row b, whose tokens do not depend on the round): each row's move to its new place, the first
    // row first when they move down and the last first when they move up, so none is overwritten before it has moved.
    void restage_verify_ngram(std::span<std::int32_t> staged, const RoundColumns& before, const RoundColumns& after) {
        const std::size_t column = hash_.heads() * ngram_table().row_bytes;
        std::byte* const rows    = host_io() + io_layout_.ngram;
        const auto n             = static_cast<std::int32_t>(staged.size());
        const bool down          = after.begin(n - 1) <= before.begin(n - 1);
        for (std::int32_t i = 0; i < n; ++i) {
            const std::int32_t b = down ? i : n - 1 - i;
            std::int32_t& kept   = staged[static_cast<std::size_t>(b)];
            kept                 = std::min(kept, after.count(b));
            if (kept == 0 || after.begin(b) == before.begin(b)) { continue; }
            std::memmove(rows + static_cast<std::size_t>(after.begin(b)) * column,
                         rows + static_cast<std::size_t>(before.begin(b)) * column, static_cast<std::size_t>(kept) * column);
        }
    }

    // Reads the rows of the `count` positions whose tokens (with their context) are in window_ into
    // io columns from `column`.
    void read_ngram(Lane& lane, std::int32_t count, std::size_t column) {
        read_ngram_to(lane, count, host_io() + io_layout_.ngram + column * hash_.heads() * ngram_table().row_bytes);
    }

    // As read_ngram, into `out` (count * heads rows).
    void read_ngram_to(Lane& lane, std::int32_t count, std::byte* out);

    // `rows`: also read the n-gram rows (a walk chunk whose rows were prefetched skips them).
    void stage_sequence(std::uint32_t lane, std::int32_t begin, std::int32_t width,
                        const std::vector<std::int32_t>& history, bool rows = true);

    void stage_decode(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions);

    // The n-gram rows of a plain decode round (column b: lane b's input token).
    void stage_decode_rows(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions) {
        for (std::size_t b = 0; b < lanes.size(); ++b) {
            Lane& lane = lanes_[lanes[b]];
            stage_ngram(lane, lane.history, positions[b], 1, b);
        }
    }

    // Whether every n-gram row of a plain decode round is in the host row cache.
    bool decode_rows_cached(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions);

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
    bool commit_ahead(const RoundColumns& round) {
        return !c_.lossless && dflash2_ && !mtp_ && !graph_set_.capturing && commit_graph(round).executable.ready();
    }

    // A graphed verification's word, staged in spec_layout_.gate with its inputs.
    void stage_commit_gate(const RoundColumns& round) {
        if (++commit_gate_sequence_ == 0) { ++commit_gate_sequence_; }
        commit_gate_ = {.staged = true, .pending = false, .word = commit_gate_sequence_, .round = round};
        spec_host(spec_layout_.gate)[0] = static_cast<std::int32_t>(commit_gate_.word);
    }

    // The bytes of a round's counts at spec_layout_.commit: one a row, and with a packed round's behind them one a column.
    [[nodiscard]] static std::size_t commit_bytes(const RoundColumns& round) noexcept {
        return 4ULL * static_cast<std::size_t>(round.packed() ? kPackedRows + round.columns() : round.rows);
    }

    // Once the counts at spec_layout_.commit are written.
    void release_commit_gate() noexcept {
        publish_pinned_word(commit_gate_ready(), commit_gate_.word);
        commit_gate_.staged  = false;
        commit_gate_.pending = false;
    }

    void abandon_commit_gate() noexcept {
        if (!commit_gate_.pending) { return; }
        std::memset(spec_host(spec_layout_.commit), 0, commit_bytes(commit_gate_.round));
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
    void read_behind_gate(Lane& lane, std::uint32_t word, std::size_t bytes, const std::function<void()>& read);

    // The logit columns of a prompt's chunk-major call: its last's one, from which the first token is drawn. An inner
    // call's logits, and a replay's (its next input is known), are read by nothing, nor are a scored prompt's off the
    // lossless route (candidates RX-304, RX-1346). A DSpine2 drafter's features take the final mixer's output, formed
    // with the head's columns, at the last committed position: a replay's end, or the last forced token but one.
    [[nodiscard]] std::int32_t prompt_logit_columns(const Lane& lane, bool last) const {
        if (scoring_ && !c_.lossless) { return 0; }
        return last && !lane.replay ? 1 : unread_logit_columns();
    }
    // A prompt call's (or forced tokens') whose logits nothing reads.
    [[nodiscard]] std::int32_t unread_logit_columns() const {
        return plan_.dspine2 ? 1 : 0;
    }

    // Runs one eager Forward call over the staged inputs (prefill chunks, forced tokens); logits of
    // `logit_columns` columns land in logits32_ (0: nothing reads them, and no head runs). With `gate` the n-gram rows
    // are not staged yet: the call uploads the rest of the layout, and ple.layer's upload takes the rows once the
    // gate's word is published.
    void run(std::int32_t batch, std::int32_t width, std::int32_t logit_columns,
             const execution::MtpChunk* chunk = nullptr, const execution::VisionInput* vision = nullptr,
             bool streamed = false, const execution::NgramRowGate* gate = nullptr, bool control = false);

    // A prompt call enqueued while the call before it runs (prefill's overlap_next) gathers its token embeddings at
    // once on overlap_.embed_stream, beside that call. The table is in pinned host memory, so the gather is PCIe reads
    // (~1.3 ms for 4,096 columns, nsys 2026-12-06) that otherwise opened the call on its stream. It runs on
    // kEmbedBesideCtas CTAs at the least priority (ops::embedding_beside: the same bits), so the running call
    // keeps its SMs. An id outside the table leaves the call to embed in its stream, which reports it. Returns
    // whether the call takes the rows (forward_call, through embed_gathered_).
    bool gather_beside(const std::vector<std::int32_t>& history, std::int32_t begin, std::int32_t width);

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
    void run_rows_behind(Lane& lane, std::int32_t begin, std::int32_t width, std::int32_t logit_columns,
                         const execution::MtpChunk* chunk, const execution::VisionInput* vision, bool streamed, std::byte* rows,
                         CudaCompletionEvent* done = nullptr);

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
    bool stream_chunk(std::int32_t width, std::size_t walk_bytes = 0, std::size_t walk_wide = 0);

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
        // A chunk-major call of the width, with its last layer whole and, where calls trim it, trimmed.
        const execution::Forward::PrefillPlan call{.columns = width, .mtp_cells = cells, .logits = true, .may_gate = gate};
        execution::Forward::PrefillPlan trimmed = call;
        trimmed.trim_last_layer                 = trims_last_layer() && cells == 0;
        return std::max({planner_->plan_run(call), planner_->plan_run(trimmed), planner_->plan_walk_mixer(width),
                         planner_->plan_walk_finish(width, cells, true), planner_->plan_walk_moe(width),
                         drafter_bytes()}) +
               kWideSlack;
    }
    // The wide arena the prefilling lanes' calls need from this call (`width` columns) on: the most of it and every
    // prefilling lane's remaining calls (the last two as one pair call where its tail is short enough to pair), so a
    // short prompt no longer evicts the experts of a whole chunk's arena (candidates BX-01: the arena holds
    // intermediates only, so no bit changes; against a whole chunk's arena, Dense8, MTP 3, warm cache, 2026-10-24, a
    // 1,024-token prompt then 128 tokens prefilled 1.038x and decoded 1.040x as fast, 6 of 6 pairs). A layer walk
    // adds its MoE groups' plan when it takes its lease (walk_span_end).
    [[nodiscard]] std::size_t pending_wide_bytes(std::int32_t width) const;

    // The ring (the stream lease) and the walk's area (its own lease).
    DeviceSpan ring_span() const noexcept { return DeviceSpan{stream_lease_.memory.data, stream_ring_bytes_}; }
    std::byte* walk_area() const noexcept {
        return static_cast<std::byte*>(walks_resident() ? walk_buffer_.p : stream_walk_lease_.memory.data);
    }
    // Resident experts: a wide prompt call beside a decoding lane runs its layers over several units, its residuals here.
    DeviceBuffer walk_buffer_;
    [[nodiscard]] bool walks_resident() const noexcept { return walk_buffer_.p != nullptr; }
    [[nodiscard]] bool decoding_besides(std::uint32_t index) const noexcept {
        for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
            if (i != index && lanes_[i].phase == Phase::Decode) { return true; }
        }
        return false;
    }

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
        if (!kv_elastic_ || !residency_->elastic()) { return 0; }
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
    std::uint64_t fit_wide_work_to_cache(std::uint32_t frames, std::uint32_t nominal);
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
    void fit_calls_to_cache();

    // The expert cache can shrink after load (elastic KV growth, the VRAM monitor, a vision loan) until
    // it no longer lends a whole chunk's wide workspace, and then every later long prompt fails; or grow
    // back, so the loaded chunk fits again (review TK-02). A binding made while no lane prefills and
    // nothing is lent for prompts re-fits the chunk to what the cache can lend now, less `reserved`
    // bytes the binding itself will lend (its vision window), within the chunk fitted at load; with
    // nothing lendable prompts run at the static arena's width. Only where the call grid may move: the
    // reproducible route's taps, coalescing and resumes sit on the chunk grid (resume_grid), so its
    // chunk stays the loaded one.
    void refit_chunk_for_binding(std::uint64_t reserved);

    void enter_wide(std::int32_t columns, testing::WideSite site, std::size_t planned);

    // ---- the wide workspace's plan (candidates QG-01) ----
    // What the forward's own allocation code needs of the wide arena in a scope (Forward::plan_run and its siblings),
    // with the DFlash2 drafter's context call where it runs inside the scope (DFlash2::workspace_bytes; its
    // materialize resets the arena); 0 on the lossless route. Recorded beside each scope's peak
    // (testing::WideScope::planned) while the loans keep their sizes.
    [[nodiscard]] std::size_t drafter_bytes() const {
        // DSpine2's context call stores the features in its ring without a workspace (its proposal runs between Forward
        // calls, in the static arena).
        if (!dflash2_ || plan_.dspine2) { return 0; }
        return execution::DFlash2::workspace_bytes(c_, *plan_.dflash2_config, plan_.lanes, plan_.dflash_k + 1,
                                                   dim(plan_.dflash2_config->window), options_.max_context,
                                                   plan_.neural_tree_paths != 0);
    }
    // A chunk-major call (run()) of `batch` rows of `width` columns: its MTP chunk's cells, the logits of its last
    // column and the copy-ahead's guess where the call is gated (split_call_). A call that trims its last layer
    // (prompt_call_trims) takes the larger of its trimmed and whole plans: the trimmed layer can need more (it carries
    // none of the call's buffers; GitHub #115) or less (fewer routed columns), and the wide plan real cases check the
    // trimmed plan where it is the larger.
    [[nodiscard]] std::size_t planned_call(std::int32_t batch, std::int32_t width, std::int32_t logit_columns,
                                           const execution::MtpChunk* chunk) const {
        if (!planner_) { return 0; }
        const std::int32_t cells = chunk != nullptr ? (chunk->prepend ? 1 : 0) + chunk->columns : 0;
        const execution::Forward::PrefillPlan whole{
            .columns = batch * width, .mtp_cells = cells, .logits = true, .may_gate = split_call_};
        execution::Forward::PrefillPlan trimmed = whole;
        trimmed.trim_last_layer                 = true;
        return std::max({planner_->plan_run(whole),
                         prompt_call_trims(batch, logit_columns, chunk) ? planner_->plan_run(trimmed) : 0,
                         drafter_bytes()});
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
    void return_stream_lease();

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
    // The multiplicity planner's costs of a decode or verification round, before the round's inputs go up: balanced by
    // CpuMissService::time_ratio() (frozen under --reproducible).
    void stage_miss_costs() {
        if (miss_costs_ == nullptr || cpu_service_ == nullptr) { return; }
        miss_costs_->update_from_cpu_time(cpu_service_->time_ratio());
        std::memcpy(host_io() + io_layout_.costs, &miss_costs_->costs(), sizeof(ops::offloaded_moe::MissCostParams));
    }

    struct DecodeGraph; // below, with the graphs
    void run_decode(std::int32_t batch, std::int32_t position, DecodeGraph& graph, bool screened);

    // Whether a round of these rows and `columns` logit columns takes the certified head (ops::certified_head_logits). Every row must read only the best of its
    // logits: a greedy one its argmax, a drawn one its best SamplingConfig::top_k, neither a token constraint's (observed logits) nor a draw from the whole
    // vocabulary. A presence penalty moves a token by its own size, which stage_head allows for; a frequency penalty grows with a token's count and takes the
    // whole head, as an adapted head does. A row with a grammar takes the certified one, its masks saying which rows exist.
    [[nodiscard]] bool screened_round(std::span<const std::uint32_t> lanes, std::int32_t columns) const;
    // screened_round, and what the head has to know of each row staged for it before the round's inputs go up: how many best rows its draw reads and the slack its
    // penalty needs. A screened round's masks are filled and sent here too (stage_masks), as the head reads them.
    bool stage_head(std::span<const std::uint32_t> lanes, std::int32_t columns);
    // The masks of a screened round's rows with a grammar, before its call: row b's columns are first(b), first(b) + 1, ..., one for each
    // of its drafts and one more. round_mask() hands them to the row's draw.
    template <class First, class Drafts>
    void stage_masks(std::int32_t rows, First first, Drafts drafts) {
        auto* const slots = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.mask_slots);
        for (std::int32_t b = 0; b < rows; ++b) {
            const auto row = static_cast<std::size_t>(b);
            if (grammar_ == nullptr || !grammar_->constrained(row)) { continue; }
            const std::span<const TokenId> own = drafts(b);
            staged_masks_[row]                 = grammar_mask(row, own);
            for (std::int32_t j = 0; j <= static_cast<std::int32_t>(own.size()); ++j) { slots[first(b) + j] = b * max_width_ + j; }
        }
    }
    // grammar_mask, or what stage_masks made of the row before the round's call.
    ops::SamplingMask round_mask(std::size_t row, std::span<const TokenId> drafts) {
        if (staged_masks_[row]) { return *std::exchange(staged_masks_[row], std::nullopt); }
        return grammar_mask(row, drafts);
    }

    struct DecodeGraph {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
    };

    // ---- the graphed rounds by shape: each round and the startup capture (capture_graph_set) take a
    // shape's graph slot and record its body through these, so both capture the same kernels ----
    // --dynamic-ablation and a gated --dynamic-lora: the forwards of rounds in which the gate cut a lane, whose kernels read a switch a
    // lane. Every other round replays the sets above, captured with the plain kernels: a request the gate leaves alone decodes as
    // without the option. These are captured at their first use, since a captured graph costs every round a little.
    struct CutGraphs {
        std::array<DecodeGraph, kMaximumConcurrency> decode, screened_decode;
        std::vector<DecodeGraph> verify, screened_verify, tree, screened_tree, packed, screened_packed;
    };
    // Chooses between them for the round of these lanes, before its graph is asked for.
    void choose_cut_round(std::span<const std::uint32_t> lanes) noexcept {
        cut_round_ = gate_ != nullptr && std::ranges::any_of(lanes, [&](std::uint32_t lane) { return gate_lanes_host_[lane] != 0; });
    }
    DecodeGraph& decode_graph(std::int32_t batch, bool screened) {
        const auto at = static_cast<std::size_t>(batch - 1);
        if (cut_round_) { return (screened ? cut_graphs_.screened_decode : cut_graphs_.decode)[at]; }
        return (screened ? screened_graphs_ : graphs_)[at];
    }
    // A decode round of `batch` rows (also the lossless route's eager round).
    void decode_graph_body(std::int32_t batch, bool screened) {
        const execution::NgramRowGate gate = row_gate();
        forward_call(batch, 1, batch, nullptr, nullptr, nullptr, &gate, false, /*decode_round=*/true, screened);
    }
    DecodeGraph& verify_graph(std::int32_t batch, std::int32_t W, bool screened) {
        const std::size_t at = static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1);
        if (cut_round_) { return (screened ? cut_graphs_.screened_verify : cut_graphs_.verify)[at]; }
        return (screened ? screened_verify_graphs_ : verify_graphs_)[at];
    }
    // A verification round's forward over batch x W columns.
    void verify_graph_body(std::int32_t batch, std::int32_t W, bool screened, bool dense = false) {
        const execution::NgramRowGate gate  = row_gate();
        const execution::ForwardVerify view = verify_view(batch, W);
        forward_call(batch, W, batch * W, &view, nullptr, nullptr, &gate, false, /*decode_round=*/true, screened, dense);
    }
    // A packed round's graphs (packed_round.h), one a number of requests and total: its forward and its commit read how the
    // columns divide from the device (packed_rows).
    [[nodiscard]] static std::size_t packed_slot(std::int32_t rows, std::int32_t columns) noexcept {
        return static_cast<std::size_t>(rows - 1) * kPackedColumns + static_cast<std::size_t>(columns - 1);
    }
    DecodeGraph& packed_verify_graph(std::int32_t rows, std::int32_t columns, bool screened) {
        const std::size_t at = packed_slot(rows, columns);
        if (cut_round_) { return (screened ? cut_graphs_.screened_packed : cut_graphs_.packed).at(at); }
        return (screened ? screened_packed_graphs_ : packed_graphs_).at(at);
    }
    DecodeGraph& packed_commit_graph(std::int32_t rows, std::int32_t columns) {
        return packed_commit_graphs_.at(packed_slot(rows, columns));
    }
    [[nodiscard]] ops::PackedRows packed_rows(std::int32_t rows, std::int32_t columns) const;
    void packed_verify_body(std::int32_t rows, std::int32_t columns, bool screened);
    void packed_commit_body(std::int32_t rows, std::int32_t columns);
    DecodeGraph& verify_graph(const RoundColumns& round, bool screened) {
        return round.packed() ? packed_verify_graph(round.rows, round.columns(), screened)
                              : verify_graph(round.rows, round.width, screened);
    }
    void verify_graph_body(const RoundColumns& round, bool screened) {
        if (round.packed()) { return packed_verify_body(round.rows, round.columns(), screened); }
        verify_graph_body(round.rows, round.width, screened);
    }
    DecodeGraph& commit_graph(const RoundColumns& round) {
        return round.packed() ? packed_commit_graph(round.rows, round.columns()) : commit_graph(round.rows, round.width);
    }
    DecodeGraph& tree_graph(std::int32_t paths, std::int32_t W, bool screened) {
        const std::size_t at = static_cast<std::size_t>(paths - 1) * max_width_ + (W - 1);
        if (cut_round_) { return (screened ? cut_graphs_.screened_tree : cut_graphs_.tree)[at]; }
        return (screened ? screened_tree_graphs_ : tree_graphs_)[at];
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
        if (plan_.held_rows != 0) {
            view.held_rows   = static_cast<std::byte*>(held_backing_.p);
            view.held_stride = plan_.held_rows;
        }
        forward_call(paths, W, paths * W, &view, nullptr, nullptr, &gate, false, /*decode_round=*/true, screened);
    }
    // The tree shapes a round may take (verify_paths): paths 2..tree_paths, each W columns with paths x W within
    // the widest one-row round.
    [[nodiscard]] static std::uint32_t tree_shapes(std::int32_t tree_paths, std::int32_t max_width, bool screened) {
        std::uint32_t n = 0;
        for (std::int32_t R = 2; R <= tree_paths; ++R) {
            for (std::int32_t W = 2; R * W <= max_width; ++W) {
                n += screened && R * W <= ops::kCertifiedHeadMaxColumns ? 2U : 1U;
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
    void commit_body(std::int32_t batch, std::int32_t W, std::span<const ops::GdnReplayFoldRow> rows = {});
    DecodeGraph& mtp_catch_graph(std::int32_t batch, std::int32_t W) {
        return mtp_catch_graphs_[static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1)];
    }
    // The MTP drafter's catch-up over a round of batch x W columns (mtp_catch_up): its cells from the
    // round's residuals and the staged ids, and its index-key tails by each row's committed count.
    void mtp_catch_body(std::int32_t batch, std::int32_t W);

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
    void prepare_graph(DecodeGraph& graph, const std::function<void()>& capture);

    // Candidates §23 NU-04 (program/graph_set.cpp): at the end of startup, every graph a round may replay (the
    // shapes decode() and commit() can reach) is captured, instantiated and uploaded without running, so no
    // request pays a capture. Same kernels as a first-use capture. The lossless route and scoring skip it.
    void capture_graph_set();
    // A graph slot's family and shape ("verify 1x5"), for the startup capture's lines.
    // A captured graph's family and shape: rows x columns, or rows x draft steps. Null for no slot of the Program's.
    struct GraphSlot {
        RouteTraceGraph type;
        const char* family;
        std::int32_t rows, columns;
        bool cut = false; // one of CutGraphs, captured at its first use by design
    };
    [[nodiscard]] std::optional<GraphSlot> graph_slot(const DecodeGraph& graph) const;
    [[nodiscard]] std::string graph_label(const DecodeGraph& graph) const;

    // Device free bytes, and the route trace's record of a graph executable just instantiated
    // (its family and shape follow from the slot it occupies).
    static std::size_t trace_free() {
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        return free_bytes;
    }
    void trace_graph(const DecodeGraph& graph, std::size_t free_before);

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
                      bool streamed = false, bool decode_round = false, bool screened_head = false, bool dense = false);

    // YC-01's trim of the last layer (ForwardBatch::trim_last_layer) where a call's final residuals are read only for
    // its logits: not with MTP (its cells read every column) or a scored prompt (it exports them).
    [[nodiscard]] bool trims_last_layer() const noexcept { return !mtp_ && !scoring_; }
    // Whether a prefill call or forced tokens' call (run(): neither a decode nor a verification round) of `batch` rows
    // trims it: one row whose logits are its last column's alone, or none, with no MTP chunk. forward_call sets the
    // flag by it and planned_call plans the call by it.
    [[nodiscard]] bool prompt_call_trims(std::int32_t batch, std::int32_t logit_columns,
                                         const execution::MtpChunk* chunk) const noexcept {
        return trims_last_layer() && batch == 1 && logit_columns <= 1 && chunk == nullptr;
    }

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
        if (!within_plan(columns >= 1 && columns <= plan_.round_columns)) {
            throw PlanExceeded("Qwen4: " + std::to_string(columns) + " logit columns exceed the plan's " +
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
                                     std::int32_t logit_columns) const;

    // ---------------------------------------------------------------- speculative verification
    void allocate_verification(std::int32_t lanes, std::uint64_t& allocated);

    std::int32_t* spec_host(std::size_t offset) const { return static_cast<std::int32_t*>(spec_host_.data()) + offset; }
    std::int32_t* spec_device(std::size_t offset) const { return static_cast<std::int32_t*>(spec_device_.p) + offset; }

    // The records hold the plan's simultaneous verification columns (plan_device); a verification of `width`
    // columns a row records layer l's row r at l * replay_rows(width) + r, and the fold, a tree's promoted path and the
    // commit read it there.
    execution::ForwardVerify verify_view(std::int32_t batch, std::int32_t width) const;
    std::int32_t replay_rows(std::int32_t width) const noexcept {
        return std::min(plan_.verify_rows, records_.spec.width * records_.spec.record_capacity / width);
    }

    const ops::GdnReplayFoldPlan& fold(std::int32_t width) {
        auto& plan = folds_.at(static_cast<std::size_t>(width));
        if (!plan) { plan.emplace(records_.narrowed(width, replay_rows(width)), gdn_->all_layers_view()); }
        return *plan;
    }
    // A packed round's: the call's columns are each layer's one record row.
    const ops::GdnReplayFoldPlan& packed_fold(std::int32_t columns) {
        auto& plan = packed_folds_.at(static_cast<std::size_t>(columns));
        if (!plan) { plan.emplace(records_.narrowed(columns, 1), gdn_->all_layers_view()); }
        return *plan;
    }

    // One verification round: every row's anchor and drafts (a row with more columns is padded with
    // filler drafts past their extent), one forward over the round's columns that leaves all
    // recurrent state in place, then on-device acceptance. The pending batch licenses each row's
    // accepted drafts and its correction or bonus token; commit folds the accepted prefix in.
    //
    // The n-gram rows not yet staged (`staged[b]` columns of row b are) are read on the host after
    // the launch, while the GPU embeds and runs layer 0, and released to the round's gate before
    // ple_embed (design §12.3, n-gram S2). A round that captures or warms its graph reads them
    // first and releases the gate before the launch. Every call that writes the landing area
    // ends in a stream sync before the next round stages, so a gate never reads it across calls.
    PendingBatch verify(std::span<const SequenceHandle> sequences, std::span<const std::uint32_t> lanes,
                        std::span<const std::int32_t> positions, const RoundColumns& round,
                        std::span<const std::int32_t> staged, Clock::time_point start);

    // ---------------------------------------------------------------- packed rounds (packed_program.cpp, packed_round.h)
    // decode()'s round of two or more rows where rows_packed: proposes, weighs every row's drafts and copy against the
    // round's measured times and verifies the division that promises the most tokens a second; none when a plain round
    // does, or when the gate leaves the row count plain (rows_propose): decode() then runs it.
    std::optional<PendingBatch> packed_round(std::span<const SequenceHandle> sequences, std::span<const std::uint32_t> lanes,
                                             std::span<const std::int32_t> positions, std::span<const runtime::RoundBudget> budgets,
                                             Clock::time_point start);
    // A round of `rows` requests over `columns` columns in plain rounds of as many: its measured cycles, else kPackedCostPrior's.
    [[nodiscard]] double packed_cost(std::int32_t rows, std::int32_t columns) const noexcept {
        const RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
        return rows_round_cost({.seconds = c.seconds, .samples = c.samples, .prior = rows_priors(rows), .enough = kTimeSamples}, 1, columns);
    }
    execution::DFlash2ContextCall dflash2_packed_context_call(std::int32_t columns);

    // Commits a verification round: each row keeps its first accepted_tokens licensed tokens, so
    // the model state advances by that many columns (the anchor and the accepted drafts before the
    // last kept token). The GDN fold, the QSA tails and the PLE history replay those columns' records.
    CommitResult commit_verified(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                                 Clock::time_point start);

    // ---------------------------------------------------------------- MTP drafter (design 11.2)
    void allocate_mtp(std::int32_t lanes, std::uint64_t& allocated);

    // The drafter pool (candidates §22 VM-01 variant B): the drafter's routed experts behind a
    // pool of device slots (their banks were bound pinned, Config::mtp_expert_slots); the draft steps route among
    // the pooled experts and settle_round moves the pool to their demand.
    void create_drafter_pool(execution::ForwardExperts& experts, std::uint64_t& allocated);
    // The pool's share of draft picks it held and its swaps since startup, at most every 10 seconds.
    void report_drafter_pool();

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
                                                       std::int32_t width);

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
    std::int32_t draft_length_at(const Lane& lane, std::uint64_t round) const;

    // The cost of one draft in K = 0 rounds (design 11.3), learned online from consecutive one-row MTP rounds'
    // start-to-start cycles (drafting, verification, commit and host work) against their drafter steps K
    // (RoundCostFit, round_timing.h); until it is determined, the measured prior kWidthCost stands.
    RoundCostFit round_cost_;
    Clock::time_point last_round_start_{};
    std::int32_t last_round_steps_ = -1; // -1: the previous round was not a one-row MTP round
    // The one-row MTP cycles offered to round_cost_: taken, skipped as gaps, and dropped as interrupted (a call
    // between the rounds, interrupt_round), reported every kCycleReport offers.
    std::uint64_t cost_cycles_taken_ = 0, cost_cycles_gaps_ = 0, cost_cycles_interrupted_ = 0;
    static constexpr std::uint64_t kCycleReport = 1024;

    [[nodiscard]] double width_cost() const noexcept {
        // The replay bench (INFERNIX_TMP_REPLAY_BENCH) keeps the prior: draft lengths then follow
        // acceptance only, so A/B arms replaying one greedy request run the same rounds.
        if (replay_clock_) { return kWidthCost; }
        double a = 0.0, b = 0.0;
        return round_cost_.fit(a, b) ? std::min(b / a, kCostMax) : kWidthCost;
    }

    // At a decode round's start: the previous round's cycle when both are one-row MTP rounds (an
    // n-gram round's width does not follow its drafter steps: not sampled), and the cycles of the copy and tree
    // rounds and of the rows rounds. None when a call between the two rounds interrupted the cycle (interrupt_round).
    void observe_round(Clock::time_point start, std::int32_t batch);

    // Copy and tree rounds by measured round time (design 11.3): one-row rounds' start-to-start cycles by
    // kind and verified columns, EWMAs of kTimeWeight. The width model's flat cost a column (kWidthCost) does
    // not hold past the narrow expert kernels: on FP4-Local (2026-11-07) an 8-column DFlash2 round took about
    // 30 ms and a 16-column copy round about 81 ms, where the model charged 51 ms, so 15-draft copies were
    // taken that lost to DFlash2's rounds (+25 % decode time on copy-heavy prompts).
    enum class CycleKind : std::uint8_t { Plain = 0, Drafter = 1, Copy = 2, Tree = 3, NeuralTree = 4, None = 5 };
    static constexpr std::size_t kCycleColumns       = 33;
    static constexpr double kTimeWeight              = 0.1;
    static constexpr std::uint32_t kTimeSamples      = 3;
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
    bool round_interrupted_    = false; // interrupt_round since the last round's start (observe_round)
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
    [[nodiscard]] double cycle_seconds(CycleKind kind, std::int32_t columns) const noexcept;
    [[nodiscard]] bool any_cycle_measured() const noexcept {
        for (const CycleTimes& t : cycle_times_) {
            for (const std::uint32_t n : t.samples) {
                if (n >= kTimeSamples) { return true; }
            }
        }
        return false;
    }
    void record_cycle(CycleKind kind, std::int32_t columns, double seconds);
    // A one-row drafter round's tokens and columns; `copyable` when a copy was available (the drafter ran by the
    // policy's choice or its probe).
    void observe_drafter_round(Lane& lane, double tokens, std::int32_t columns, bool copyable);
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
    std::int32_t copy_choice(const Lane& lane, int bucket, std::size_t available, std::int32_t drafter_extent);
    // An n-gram tree round's expected tokens per estimated cycle: its main chain's copy tokens times the lane's
    // learned tree gain, over a tree round of its rows' columns (rows x its longest path).
    [[nodiscard]] double tree_score(const Lane& lane, const runtime::speculative::NgramTree& tree, int bucket) const {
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
    NeuralTreeShape neural_tree_choice(Lane& lane, std::int32_t extent);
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
    std::int32_t pair_draft_length_at(const Lane& a, const Lane& b, std::uint64_t round) const;

    // `while_drafting` runs on the host after the draft steps are submitted, before their wait
    // (only when draft steps run).
    void mtp_draft(std::span<const std::uint32_t> lanes, std::int32_t steps,
                   const std::function<void()>& while_drafting = {});

    // Sampled drafts when a row samples (greedy rows draft the argmax either way).
    [[nodiscard]] bool mtp_sampled(std::span<const std::uint32_t> lanes) const {
        return sampled_drafts_ && std::any_of(lanes.begin(), lanes.end(), [&](std::uint32_t lane) {
                   return lanes_[lane].sampling.temperature > 0.0F;
               });
    }

    // A draft round's io (everything before mtp_io_.drafts), staged and uploaded on `stream`: each
    // row's anchor (its last committed token), the cells and RoPE positions of its mtp_k_ steps from
    // its pending cell (clamped to its last mapped position), its state slot and table row.
    void stage_mtp_draft(std::span<const std::uint32_t> lanes, cudaStream_t stream);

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
    void run_mtp_draft_steps(std::int32_t batch, std::int32_t steps, bool sampled);

    // A draft round's readout once its copies have landed: each row's first `steps` drafts and its
    // confident count, and with `unwritten` its pending cell written.
    void read_mtp_drafts(std::span<const std::uint32_t> lanes, std::int32_t steps, bool unwritten, bool sampled);

    // TEMPORARY (INFERNIX_TMP_CONTINUING_PROMPT, CF-01): the not-live column flags of a continuing turn's
    // prefill call, and how many such calls skipped the cache's scoring (reported at each release).
    std::vector<std::uint8_t> prompt_silent_;
    std::uint64_t continuing_calls_ = 0;

    // After a verification round's commit: the drafter's cells of the verified window from its
    // residuals and committed tokens (index-key tails advance by the committed count), and each
    // row's last committed residual becomes its pending cell, already written.
    void mtp_catch_up(std::span<const SequenceHandle> rows, std::int32_t W, const std::int32_t* commit);

    // Samples the next token of each row from read_logits (row b = column b) into pending_tokens_.
    // `prompts`: the rows are prompts' last columns, whose lanes' copy proposers are built while the device computes
    // them and draws.
    void sample(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions, bool prompts = false);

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
    double ngram_reads_per_second_ = 0.0; // the start's probe (probe_ngram_volume); 0: none, or the table is in RAM
    NgramHash hash_;
    DeviceLayout plan_;
    // The one device block every allocate() call carves from (ProgramDevicePlan::block), and how much of it is carved;
    // declared before the buffers and pools that view it, so it is freed after them.
    DeviceBuffer block_;
    std::uint64_t block_carved_ = 0;
    std::unique_ptr<VramBudgetSource> vram_;
    VramSizing sizing_;
    std::function<void()> waker_;
    std::uint64_t bank_host_bytes_ = 0; // every routed expert's record in host memory (memory())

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
    // The root start of a request with a prefix cache: every page reserved, the cold call grid. `cached`: the prompt prefix
    // held as cached blocks, whose end gets a snapshot as after any other start (branch_tap).
    PrefixSelection prefix_root(const qwen3_5::PreparedPromptData& prompt, const BasePlanImpl& base, std::uint32_t cached = 0,
                                PrefixFollow follow = PrefixFollow::Unknown) {
        const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());
        PrefixSelection root;
        root.need          = binding_pages(base, n);
        root.follow        = follow;
        root.cached_tokens = cached;
        root.plan = plan_prefill(prompt, 0, {}, base.reuse, branch_tap(0, cached, n), follow, base.summary.publish_endpoint);
        return root;
    }
    // `resume`: a paused request's binding or quote (its deepest state, and its first binding's PrefixFollow). `quoted`: a
    // binding's source, which it takes or none.
    std::optional<PrefixSelection> prefix_select(const qwen3_5::PreparedPromptData& prompt, const BasePlanImpl& base,
                                                 std::uint32_t lane, const ResumeStateImpl* resume = nullptr,
                                                 std::optional<runtime::prefix_cache::SnapshotRef> quoted = std::nullopt);
    void pc_make_room(std::uint32_t pages);
    // Whether a binding on lane `index` needing `pages` (its selection pinned) can get them from the cache: every
    // evictable cached page, those only in-flight transfers hold once they land, and the pool's growth. Always
    // while no other lane holds KV, as every cached page can then go. Otherwise the binding makes no room and
    // reports its shortage with reclaim_cache false: the Engine pauses a resident for a resume or defers a fresh
    // request, instead of evicting the request's own cached history for nothing (source_policy.h).
    [[nodiscard]] bool binding_room_possible(std::uint32_t index, std::uint32_t pages) const noexcept;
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
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline) noexcept {
        if (prefix_) { tool_holds_.place(*this, deadline); }
    }
    [[nodiscard]] bool hybrid_holds_stale() const noexcept { return prefix_ && tool_holds_.stale(*this); }
    // The cache as ToolHolds sees it. A lane whose slot still holds the image of a hold's capture (resident_capture) needs
    // that capture's result: a hold gives it back to the lane.
    [[nodiscard]] std::optional<runtime::prefix_cache::PublishResult> capture_result(std::uint64_t id) const {
        return prefix_->capture_result(id);
    }
    void forget_capture(std::uint64_t id) noexcept;
    [[nodiscard]] const runtime::prefix_cache::PrefixCacheIndex& index() const noexcept { return prefix_->index(); }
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
    // After a request's prefix_finish, at its end: what it leaves its conversation's next turn, for a tool-call hold.
    void prefix_note_finished(Lane& lane);
    // Releases the lane's pins; a lane marked `withdraw` withdraws what it published (prefix_withdraw).
    void prefix_release(Lane& lane) noexcept;
    void prefix_withdraw(Lane& lane) noexcept;
    // Entries withdrawn after a non-finite failure that another lane or a transfer still pinned
    // (hybrid-prefix-cache-spec §7.8): every later lane release retries them.
    runtime::prefix_cache::Withdrawal prefix_withdrawal_;
    runtime::prefix_cache::PausedCaptures paused_captures_;
    runtime::prefix_cache::ToolHolds tool_holds_; // tool-call holds (hybrid-prefix-cache-spec §9.7)
    // Forgets the lane's latest capture, unless a paused request's record names it.
    void prefix_forget_latest(Lane& lane) noexcept;
    // The last step of a resumed request's binding, of its prompt or of its ledger: the lane goes on with the request's record
    // and forgets its captures at its release.
    void prefix_resume_published(Lane& lane, ResumeStateImpl& r) noexcept;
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
    // a cached path (branch_tap). `endpoint`: the request leaves an endpoint at its finish (a decision does not).
    [[nodiscard]] prefix::CallPlan plan_prefill(const qwen3_5::PreparedPromptData& prompt, std::uint32_t frontier,
                                                std::span<const std::uint32_t> existing, bool taps,
                                                std::uint32_t branch = 0,
                                                PrefixFollow follow = PrefixFollow::Unknown,
                                                bool endpoint = true) const;
    // prefix::branch_tap at this Program's calls.
    [[nodiscard]] std::uint32_t branch_tap(std::uint32_t frontier, std::uint32_t cached, std::uint32_t n) const {
        const bool split = expert_stream_ != nullptr && split_policy_ != nullptr && options_.prefill_cpu_split;
        return prefix::branch_tap(frontier, cached, n, split ? static_cast<std::uint32_t>(std::min(chunk_, split_columns())) : 0U, call_cost());
    }
    DeviceBuffer state_backing_, ple_backing_, tails_backing_, kv_backing_, staging_;
    DeviceBuffer vision_window_;   // the resident mode Vision encode window (vision_lend), else empty
    bool vision_window_held_ = false; // a lane holds it (its handoff, or handoff and pass)
    // The k4v2 exact window (design §19.3.15), every KV layer and lane.
    DeviceBuffer window_backing_;
    prefix::KvWindowGeometry window_geometry_;
    DeviceBuffer held_backing_; // DeviceLayout::held_rows of every attention layer

    // ---- the host-to-device link (design §19.3.12: bandwidth-dependent choices follow the machine) ----
    // The rate at which the prefill and prefix cost constants were fitted (RTX 5090 at PCIe 5.0 x8).
    static constexpr double kReferenceLinkBytesPerSecond = 27.5e9;
    double link_bytes_per_second_ = kReferenceLinkBytesPerSecond;
    // Measures the link once, by copying expert records from the pinned banks (the SSD tier's pinned
    // slots when the banks stay in the artifact) into the staging slots before any call uses them
    // (or takes ProgramOptions::link_bytes_per_second), and
    // rescales the link-bound costs: the prefix cost's restore rate and the walk-span cost (one pass
    // of the experts over the link).
    void measure_link();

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
    [[nodiscard]] int pcie_share() const noexcept;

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
    [[nodiscard]] AssistShare assist_link_share() const;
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
    // ---- elastic KV (design §19.3.11; runtime/expert_offload/elastic_kv.h, over this pool in elastic_kv.cpp) ----
    static constexpr std::size_t kKvChunkBytes = runtime::expert_offload::kKvChunkBytes;
    // Backed at startup: 4,096 tokens (one growth unit; candidates §22 VM-08, 2026-10-27), not 32,768. The 28K
    // tokens less backed are ~400 MiB of frames on Dense8 while contexts stay short (the VRAM defaults measured
    // Dense8 MTP decode +8.0 / +3.4 / +2.4 % together); longer prompts grow the pool by ElasticKv::kGrowPages at a time.
    static constexpr std::uint32_t kKvBaseTokens = 4096;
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
    void kv_busy() noexcept { if (kv_elastic_) { kv_elastic_->busy(); } }
    bool kv_idle_due() const noexcept { return kv_elastic_ && kv_elastic_->idle_due(); }
    std::unique_ptr<runtime::expert_offload::ElasticKv> kv_elastic_;
    // A topped-up pool's range (DeviceLayout::kv_floor_pages; null otherwise): never grows or shrinks after
    // top_up_kv, so the elastic pool's paths, which test kv_elastic_, never see it.
    std::unique_ptr<VmmRange> kv_top_up_vmm_;
    bool kv_topped_up_ = false;
    DeviceSpan kv_span_{};
    // What top_up_kv keeps free beside the headroom besides the uncaptured graphs' allowance: the fixed part of a
    // fixed pool's graph reserve (internal_reserve), for the driver's and lazily loaded modules' memory.
    static constexpr std::uint64_t kTopUpKeptBytes = 128ULL << 20;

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

    // Lowers the pool's backed pages to the free top (ElasticKv::shrink), and returns the memory to the
    // expert frames. Between rounds: nothing reads free pages. `evict` (every lane free for
    // ElasticKv::kIdleShrink): the cache's idle device blocks that have host copies are released first
    // (nothing is lost: a later match restores them from the Host tier), so a long
    // conversation that has ended gives its memory back to the frames. The delay keeps a follow-up
    // turn from paying a restore and an expert reload for memory the idle gap never used.
    void shrink_kv(bool evict = false);
    DeviceBuffer io_device_, logits32_, logits16_, sampled_, sample_pos_, configs_, token_counts_;

    // The n-gram table the volume holds: the artifact's, or another volume's (ProgramOptions::ngram_table).
    [[nodiscard]] const NgramTableConfig& ngram_table() const noexcept {
        return options_.ngram_table ? *options_.ngram_table : c_.ple.table;
    }

    // ---- block-copies (block_round.cpp) ----
    // A one-row round that verifies a long copy in one prompt call, or nothing where an ordinary round runs.
    std::optional<PendingBatch> block_round(std::span<const SequenceHandle> sequences, std::uint32_t index,
                                            const runtime::RoundBudget& budget, Clock::time_point start);
    CommitResult commit_block(PendingBatch&& pending, const runtime::CommitDecision& decision, Clock::time_point start);
    // The staged tokens of a reply in one prompt-form call (ForwardBatch::reply_tokens); with `residuals` every column's final residual is kept.
    void run_block(std::int32_t columns, bool residuals);
    // A lane's state (state_ranges) to its copy, or back.
    void copy_block_state(std::uint32_t index, bool save);
    DeviceBuffer block_state_, block_residuals_; // BF16 [S*H, kLongest + 1]
    PinnedHostBuffer block_results_{1};          // each tile's licensed tokens, count and accepted drafts
    std::vector<std::int32_t> block_history_;    // the lane's tokens and the copy behind them
    struct Block {
        bool runs            = false; // a call of run_block, whose residuals `columns` keeps (0: none)
        std::int32_t columns = 0;
        std::int32_t width   = 0; // of the round that waits for its commit (0: none)
        std::uint64_t epoch  = 0; // the binding whose last round was a block, until it is timed
    } block_call_;

    // ---- causal scoring (score.cpp) ----
    // While a scored prompt prefills, each call's final residuals land in score_residuals_ at its
    // first position (score_column_: forward_call's; a layer walk's chunks carry their own).
    DeviceBuffer score_residuals_, score_logits_, score_logits16_, score_io_, score_hidden_;
    PinnedHostBuffer score_host_{1};
    // What a scoring window leaves for the next one: the pages of its keys and values, and a copy of its state on the host.
    // `score_plan_` is expect_score's answer for the next causal_score.
    std::optional<ScoreBeginning> score_beginning_;
    std::optional<ScoreBeginning::Plan> score_plan_;
    std::optional<PinnedHostBuffer> score_state_;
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
    // The device waits of the running unit (advance_prefill, a group's or a decode round's start clears them), for timing_since.
    std::uint64_t wait_ns_ = 0;
    void wait_device() {
        const auto began = Clock::now();
        device_.synchronize();
        wait_ns_ += elapsed_ns(began);
    }
    void wait_event(CudaCompletionEvent& event) {
        const auto began = Clock::now();
        event.synchronize();
        wait_ns_ += elapsed_ns(began);
    }
    // The unit's time since `start`: the waits it made for the device, and the rest as host time. All of it counted as host time until
    // 2026-12-25, so the console said the host was busy while the GPU was (IC-D212).
    [[nodiscard]] runtime::ExecutionTiming timing_since(Clock::time_point start) {
        runtime::ExecutionTiming timing;
        const std::uint64_t total = elapsed_ns(start);
        timing.device_wait_ns     = std::min(std::exchange(wait_ns_, 0), total);
        timing.submit_host_ns     = total - timing.device_wait_ns;
        return timing;
    }

    // The progress of the prompt unit whose probe cut the request: no position the Engine counts, those it was told of
    // that the cut pass starts below taken back (ablation_restart), and the time the unit took.
    PrefillProgress ablation_restarted(Lane& lane, std::uint32_t index, Clock::time_point start) {
        PrefillProgress out;
        out.summary               = prefill_summary(lane);
        out.rewound_prompt_tokens = ablation_restart(lane, index);
        out.capacity_released     = leases_returnable();
        out.snapshot_published    = prefix_publications_observed();
        out.timing = timing_since(start);
        lane.prefill_ns += out.timing.elapsed_ns();
        return out;
    }
    // A prompt unit over [begin, begin + width) of a cut pass: its positions below the prompt frontier the request was
    // admitted at (PrefillProgress::recut_prompt_tokens), counting its positions into cut_tokens.
    std::uint32_t ablation_recut(Lane& lane, std::int32_t begin, std::int32_t width);
    [[nodiscard]] std::optional<AblationGateDecision> ablation_decision(const Lane& lane) const;
    // The table as the prefix cache file keeps it (empty without the option), and back.
    [[nodiscard]] std::vector<std::byte> ablation_scores() const;
    void take_ablation_scores(std::span<const std::byte> bytes) noexcept;

public:
    ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options);
    void expect_score(const PreparedPrompt& window, std::uint32_t first_target, const ScoreOptions& options,
                      const PreparedPrompt* next, std::uint32_t next_first, const ScoreOptions* next_options);
    // How a window's beginning compares with another's; without a value where causal_score refuses it.
    [[nodiscard]] std::optional<ScoreWindow> score_window(const PreparedPrompt& prompt, std::uint32_t first_target,
                                                          const ScoreOptions& options) const;
    // Lane 0's recurrent state, convolution tails and KV windows to the kept copy, or back.
    void copy_score_state(bool save);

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
    // Writes the round's descriptors (`round`'s columns, rows in `lanes` order) and the
    // constrained lanes' sets; false (and nothing written) when no row is constrained.
    bool stage_constraints(std::span<const std::uint32_t> lanes, const RoundColumns& round);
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
    // The readout of the lane's prompt from its last prefill call's logits (`column`: a prefill group's row): enqueued
    // before the sampler, whose constraints mask those logits, and taken once the sample has synchronized.
    void enqueue_prompt_readout(const Lane& lane, std::int32_t column = 0);
    [[nodiscard]] PromptReadout take_prompt_readout(const Lane& lane, std::int32_t column = 0) const;
    struct ReadoutRecord {
        TokenId top_token;
        float top_logprob;
        float logprobs[kMaximumReadoutTokens];
    };
    [[nodiscard]] ReadoutRecord& readout_record(std::int32_t column) const;
    // ---- Constrained decoding (GBNF, JSON, JSON Schema, choice, regex, tool calls) ----
    // The Engine's grammar matchers fill packed vocabulary masks for a row's positions 0..drafts
    // (TokenMaskProvider); the sampler and draft acceptance read them through the row's sampling
    // config. Sampling and acceptance run on the host-launched path after each forward, where every
    // row's drafts are known, so no graph split is needed. A screened round's head reads them too, inside the
    // forward's graph: they are filled before it (stage_masks), otherwise while it runs.
    static std::size_t grammar_mask_bytes(std::int32_t token_domain, std::int32_t lanes, std::int32_t width) noexcept {
        return 4ULL * ((static_cast<std::size_t>(token_domain) + 31) / 32) * static_cast<std::size_t>(width) *
               static_cast<std::size_t>(lanes);
    }
    // Row `row`'s masks for positions 0..drafts.size(), uploaded; an empty mask when the row is
    // unconstrained. Records which positions are dead ends (no legal token).
    ops::SamplingMask grammar_mask(std::size_t row, std::span<const TokenId> drafts);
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
    void mark_row_failures(PendingBatch& pending, std::span<const std::int32_t> counts) noexcept;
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
    // --kv-dtype bf16p, before a lane is released or paused: waits for the calls that may still write the lane's flag (a
    // prompt call of resident experts returns while it runs, and the next request of the lane clears the word), and one no
    // sampled round has read (the request ends or pauses inside its prompt) marks what the request published for withdrawal.
    void withdraw_unpackable(std::uint32_t index);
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
    std::array<std::optional<ops::SamplingMask>, kMaximumConcurrency> staged_masks_{}; // stage_masks', until the row's draw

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
    PinnedHostBuffer constraint_pinned_{1}; // constraint_'s image: the staged parts, for upload_pinned, and the records back
    bool constraint_observes_ = false;      // the staged round observes tokens
    PinnedHostBuffer readout_host_{1};      // a ReadoutRecord a lane
    IoLayout io_layout_;
    std::unique_ptr<LinearAttentionStatePool> gdn_;
    prefix::KvPageGeometry kv_geometry_;
    std::unique_ptr<DeviceKVPagePool> pool_;
    std::vector<DeviceKVPageLease> score_pages_; // of the last scoring window (causal_score): they go back before their pool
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
    std::unique_ptr<MissCosts> miss_costs_;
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
    [[nodiscard]] std::int32_t walk_moe_columns() const noexcept { return walks_resident() ? plan_.chunk : kWalkMoeColumns; }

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
    // Whether this Program runs prefill groups now: prefill_group_blocker() finds nothing in the way.
    [[nodiscard]] bool prefill_groups() const { return prefill_group_blocker() == nullptr; }
    // What keeps prompt calls from forming a group (the condition both admission and the startup report read; the
    // walk the only one that changes while the Program runs), or nullptr when nothing does.
    [[nodiscard]] const char* prefill_group_blocker() const;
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
            for (auto event : ahead_events) {
                if (event != nullptr) { cudaEventDestroy(event); }
            }
            if (ahead_stream != nullptr) { cudaStreamDestroy(ahead_stream); }
            if (front_exchange != nullptr) { cudaFree(front_exchange); }
            for (auto event : commit_events) {
                if (event != nullptr) { cudaEventDestroy(event); }
            }
            for (auto event : dspine2_events) {
                if (event != nullptr) { cudaEventDestroy(event); }
            }
            if (stream != nullptr) { cudaStreamDestroy(stream); }
            if (shared_stream != nullptr) { cudaStreamDestroy(shared_stream); }
            if (split_stream != nullptr) { cudaStreamDestroy(split_stream); }
            if (embed_stream != nullptr) { cudaStreamDestroy(embed_stream); }
            if (commit_stream != nullptr) { cudaStreamDestroy(commit_stream); }
        }
        cudaStream_t embed_stream = nullptr; // prompt calls' embeddings gathered beside the call before (gather_beside)
        cudaStream_t stream = nullptr;
        std::array<cudaEvent_t, 5> events{};
        cudaStream_t shared_stream = nullptr;
        std::array<cudaEvent_t, 6> shared_events{};
        void* front_exchange = nullptr; // ForwardExperts::front_exchange
        cudaStream_t ahead_stream = nullptr; // ForwardExperts::ahead_stream
        std::array<cudaEvent_t, 2> ahead_events{};
        cudaStream_t split_stream = nullptr;         // forked calls' staged misses
        std::array<cudaEvent_t, 2> split_events{};
        cudaStream_t commit_stream = nullptr;        // a graphed DFlash2 commit's fold, tails and PLE commit
        std::array<cudaEvent_t, 2> commit_events{};  // its fork and join
        std::array<cudaEvent_t, 4> dspine2_events{}; // the DSpine2 hops' branches on shared_stream (DSpine2SideStream)
    };
    OverlapResources overlap_;
    std::unique_ptr<execution::Forward> forward_;
    // The wide arena's planner (Forward::planner; candidates QG-01): null on the lossless route.
    std::unique_ptr<execution::Forward> planner_;
    std::array<DecodeGraph, kMaximumConcurrency> graphs_;
    DecodeGraph close_graph_;
    std::vector<DecodeGraph> prompt_graphs_;
    std::vector<DecodeGraph> dense_verify_, dense_screened_;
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
    // The certified head's rounds (screened_round): their decode and verification graphs, indexed as
    // graphs_ and verify_graphs_.
    bool screened_head_ = false;
    std::array<DecodeGraph, kMaximumConcurrency> screened_graphs_;
    std::vector<DecodeGraph> screened_verify_graphs_;
    // A tree round's forward by paths and width ((paths - 1) * max_width_ + width - 1; paths 1 unused), and the
    // screened ones: on resident experts with a tree option only (empty otherwise: tree rounds run eagerly).
    std::vector<DecodeGraph> tree_graphs_, screened_tree_graphs_;
    // A packed round's forward, screened forward and commit (packed_slot); empty without packed rounds.
    std::vector<DecodeGraph> packed_graphs_, screened_packed_graphs_, packed_commit_graphs_;
    CutGraphs cut_graphs_;
    bool cut_round_ = false; // this round's forward is one of cut_graphs_ (choose_cut_round)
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
        FirstUseRounds first_use_rounds; // and the rounds they are of
    };
    GraphSet graph_set_;

    std::array<Lane, kMaximumConcurrency> lanes_{};
    std::array<std::int32_t, kPackedColumns> host_lanes_{}; // a call's rows' lanes (a packed round's: its columns')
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
    // acceptance learned per match-length bucket (4-7, 8-11, 12-15, 16-31, 32+ tokens; Strata's priors, whose last
    // bucket began at 16: a long history holds accidental matches of 16 to 31 tokens, a file's own run is longer).
    // IQ3_S import, 4K + 512 tokens, MTP 4 and 7 n-gram drafts: 190.2 -> 194.2 tok/s (2026-10-15).
    int ngram_bucket(std::uint32_t matched) const {
        return matched < 8 ? 0 : matched < 12 ? 1 : matched < 16 ? 2 : matched < 32 ? 3 : 4;
    }
    static constexpr std::array<double, kNgramBuckets> kNgramAcceptancePriors{0.75, 0.88, 0.93, 0.96, 0.96};
    std::array<std::uint32_t, kMaximumConcurrency> ngram_matched_{}; // per row: the copied match's length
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
    // Its FP8 artifact with every expert in RAM or VRAM (fp8_in_memory; 99 % of their uses hit the cache): 0.12 against 0.31, 80 drawn replies of four kinds of text
    // twice (INT8 KV, one request, RTX 5090, 26 December 2026): 411.3 -> 419.7 tok/s, +2.0 % [+0.9, +3.3], no kind slower; 0.09 lost 1.6 % on
    // seven prompts. Two of three edits of files were 3 to 4 % slower, one 9 % faster. In the exclusive layout, together with the weights asked for
    // ahead: 413.6 -> 449.5 tok/s, two requests at once +6.1 %, every kind of text faster.
    static constexpr double kFp8ExpertsDFlashDraftCost = 0.12;
    [[nodiscard]] bool offloaded_35b() const noexcept { return !options_.resident_experts && c_.hidden_size == 2048; }
    [[nodiscard]] bool fp8_35b() const noexcept { return offloaded_35b() && c_.expert_format == QType::FP8_E4M3FN_B128; }
    // Whether decode computes its misses where they lie (MoeExpertSource::misses_in_place: every expert in RAM, so no fetch channel): none
    // lands in the expert cache.
    [[nodiscard]] bool misses_in_place() const noexcept {
        return options_.fast_paths.expert_fp8_decode && fp8_35b() && !parameters_.model.expert_store().has_value();
    }
    // That decode with no expert on the SSD alone: every one in RAM, or the exclusive layout.
    [[nodiscard]] bool fp8_in_memory() const noexcept {
        return misses_in_place() || (options_.fast_paths.expert_fp8_decode && fp8_35b() && options_.expert_ram_exclusive);
    }
    [[nodiscard]] double dflash_draft_cost() const noexcept {
        if (options_.resident_experts) { return kResidentDFlashDraftCost; }
        return fp8_in_memory() ? kFp8ExpertsDFlashDraftCost : kDFlashDraftCost;
    }
    // The DSpine2 drafter's proposal (five layers over the target's state, four bridge hops and a seven-step tail) is
    // dearer: its graph took 1.28 ms a one-row round on Qwen4-35B-A3B (NVFP4 Dense8, INT8 KV, the NVFP4 drafter,
    // RTX 5090, nsys, 2026-12-18) against DFlash2's 0.45 ms with its context, so 0.37 plain rounds (0.13 + 0.83 ms of a
    // ~3.46 ms plain one-row round). Offloaded experts are not measured: their plain round is longer, and 0.28 scales
    // DFlash2's 0.1 by the same proposal times.
    static constexpr double kResidentDSpine2ProposalCost = 0.37;
    static constexpr double kDSpine2ProposalCost         = 0.28;
    // One step of its tail, in plain one-row rounds: ~50 us of ~3.46 ms.
    static constexpr double kDSpine2TailStepCost = 0.0145;
    [[nodiscard]] double dflash_proposal_cost() const noexcept {
        if (plan_.dspine2) { return options_.resident_experts ? kResidentDSpine2ProposalCost : kDSpine2ProposalCost; }
        return options_.resident_experts ? kResidentDFlashProposalCost : kDFlashProposalCost;
    }
    // The online draft cost's ceiling (width_cost; its fit is RoundCostFit's).
    static constexpr double kCostMax = 2.0;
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
    [[nodiscard]] bool drafter_live(const Lane& lane) const noexcept {
        if (mtp_ || !plan_.dspine2) { return mtp_ ? lane.mtp_live : dflash2_; }
        return lane.dflash_frontier == lane.state_tokens && context_complete(lane);
    }
    // Whether the ring holds every position a DSpine2 proposal at the lane's dflash_frontier reads (the last three).
    [[nodiscard]] static bool context_complete(const Lane& lane) noexcept {
        return lane.dflash_run >= std::min(3U, lane.dflash_frontier);
    }
    // Whether plain rounds of `batch` rows write the drafter's context: DSpine2's do not past the rows any round
    // verifies (verify_rows), where no proposal follows until rows leave.
    [[nodiscard]] static bool keeps_context(const DeviceLayout& d, std::int32_t batch) noexcept {
        return d.dflash2 && (!d.dspine2 || batch <= d.verify_rows);
    }
    // After a call wrote the context of the `written` positions up to the lane's state_tokens.
    void context_advanced(Lane& lane, std::uint32_t written) const noexcept {
        const bool joined    = lane.dflash_frontier + written == lane.state_tokens;
        lane.dflash_run      = std::min(written + (joined ? lane.dflash_run : 0U), 64U);
        lane.dflash_frontier = lane.state_tokens;
    }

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
    [[nodiscard]] runtime::speculative::NgramTree ngram_tree_for(std::uint32_t index, const runtime::RoundBudget& budget) const;
    // A tree round of lane `index` at `position`: each root-to-leaf path a verification row over the lane's state
    // (side rows writing copy-on-write pages), tree acceptance over the gathered columns, then the accepted path's
    // row as row 0 of a one-row round of the round's width (promote_path_row), committed by commit_verified.
    // A one-row DFlash2 round's tree (ops::candidate_selector_tree over the proposal's kept lattice, its first
    // `extent` positions) into the tree io, with its row and drafts on the host (dflash2_program.cpp). No tree where the
    // request's sampling leaves no node a second child.
    [[nodiscard]] runtime::speculative::NgramTree dflash2_tree(std::uint32_t index, std::int32_t extent, NeuralTreeShape shape);
    PendingBatch verify_paths(std::span<const SequenceHandle> sequences, std::uint32_t index, std::int32_t position,
                              const runtime::speculative::NgramTree& tree, Clock::time_point start, bool neural);
    // A tree round's pending batch: the accepted path's one-row round of width W (R rows verified), L tokens.
    PendingBatch finish_paths(std::span<const SequenceHandle> sequences, Lane& lane, std::int32_t R, std::int32_t W,
                              std::int32_t L, std::span<const std::uint32_t> path_lanes, Clock::time_point start);
    // Row `row` of a `rows`-row verification of width W as row 0 of a one-row round: its GDN, PLE and QSA records
    // and the drafter's inputs (QSA records re-laid for one row even when row is 0).
    void promote_path_row(std::int32_t row, std::int32_t rows, std::int32_t W);
    // The same row's own exact rows (DeviceLayout::held_rows) into lane slot `index`'s window, at positions p .. p + W - 1,
    // where a chain round writes them itself. Nothing on a storage without a window.
    void commit_path_window(std::uint32_t index, std::int32_t row, std::int32_t rows, std::int32_t W, std::int32_t p);
    void dflash2_propose(std::span<const std::uint32_t> lanes, const std::function<void()>& while_drafting);
    // The proposal graph of `batch` rows (captured at its first use), run: DSpine2's one-row proposal with
    // --draft-tokens auto as a chain that stops drafting where the calibrated length cannot grow (tail_gates).
    void run_proposal(std::int32_t batch);
    // The tail steps after which a one-row DSpine2 proposal may stop, ascending (empty: it never does), and the
    // acceptance its gate assumes of a draft not made yet. A gate costs ~14 us of device time and a step ~50. Chosen by
    // replaying 3,085 recorded rounds of seven drafts (Qwen4-35B-A3B Dense8, INT8 KV, short and 8K-11K prompts, greedy
    // and sampled, RTX 5090, 2026-12-20; their own accepted counts, the costs of dflash2_auto_length): tokens per time
    // +1.9 % and 4.6 steps a round; the best of every set of one to three gates and six acceptances +2.1 %, one gate
    // +1.8 % at most.
    static constexpr std::array<std::int32_t, 2> kTailGates = {3, 4};
    static constexpr float kTailOnwardAcceptance            = 0.7F;
    [[nodiscard]] std::span<const std::int32_t> tail_gates(std::int32_t batch) const noexcept;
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
    // row's first drafts' from the proposal, an n-gram row's one-hot at its copied tokens (`drafts`, the
    // round's I32 [K, batch] on the device). The proposal's own planes when K is the proposal's.
    std::pair<std::size_t, std::size_t> dflash2_verify_planes(std::int32_t batch, std::int32_t K, const Tensor& drafts);
    bool dflash2_          = false;
    bool dflash_round_     = false; // this verification's neural drafts are DFlash2's
    std::int32_t dflash_k_ = 0;
    DeviceBuffer dflash_ring_backing_, dflash_features_, dflash_device_;
    PinnedHostBuffer dflash_host_{1};
    DFlash2Io dflash_io_;
    std::unique_ptr<CyclicKVCache> dflash_ring_;
    // The rounds' drafter: DFlash2's, or DSpine2's in the same rounds (one of them).
    struct RoundDrafter {
        std::unique_ptr<execution::DFlash2> dflash2;
        std::unique_ptr<execution::DSpine2> dspine2;
        void materialize(const execution::DFlash2ContextCall& call) {
            if (dspine2) {
                dspine2->materialize(call);
            } else {
                dflash2->materialize(call);
            }
        }
        void propose(const execution::DFlash2ProposalCall& call) {
            if (dspine2) {
                dspine2->propose(call);
            } else {
                dflash2->propose(call);
            }
        }
        void build_tree(const execution::DFlash2TreeCall& call) {
            if (dflash2) {
                dflash2->build_tree(call);
            } else {
                dspine2->build_tree(call);
            }
        }
    };
    std::unique_ptr<RoundDrafter> drafter_;
    execution::ForwardKV dspine2_kv_; // DSpine2: the target's K/V views (the Forward's own)
    std::array<std::vector<std::int32_t>, kMaximumConcurrency> dflash_drafts_;
    std::array<std::int32_t, kMaximumConcurrency> dflash_confident_{}; // per row: drafts above draft_min_p
    std::int32_t dflash_made_ = 0; // the drafts row 0's proposal made before its tail stopped (tail_gates)
    std::array<std::array<float, 8>, kMaximumConcurrency> dflash_confidence_{}; // per row: each draft's
    // Whether the row's confidences follow from its own draws and its drafts are verified by the rejection rule (a sampled
    // DSpine2 row): its round's length is then chosen draft by draft (sequential_draft_length).
    [[nodiscard]] bool chained_confidence(const Lane& lane) const noexcept {
        return plan_.dspine2 && lane.sampling.temperature > 0.0F && !lane.sampling.gumbel_max;
    }
    // --draft-tokens auto: the calibrated length of row 0's proposal (draft_length.h), one draft more
    // every kProbeInterval rounds, so the deciles of longer drafts keep being measured.
    std::int32_t dflash2_auto_length(Lane& lane, std::int32_t most) {
        const std::span<const float> confidences(dflash_confidence_[0].data(), static_cast<std::size_t>(most));
        std::int32_t best = 0;
        if (chained_confidence(lane)) {
            // The whole tail's cost: where it stopped follows from the drafts this choice may not read.
            best = runtime::speculative::sequential_draft_length(0, most, [&](std::int32_t k, std::int32_t known) {
                return runtime::speculative::expected_draft_tokens(lane.dflash_calibration, confidences, k, known, kTailOnwardAcceptance) /
                       (1.0 + dflash_proposal_cost() + dflash_draft_cost() * k);
            });
        } else {
            // A tail that stopped early left its steps' cost out of the proposal's.
            const double skipped = plan_.dspine2 ? kDSpine2TailStepCost * (dflash_k_ - dflash_made_) : 0.0;
            best = runtime::speculative::calibrated_draft_length(lane.dflash_calibration, confidences, most, dflash_draft_cost(),
                                                                 dflash_proposal_cost() - skipped);
        }
        if (++lane.mtp_policy_rounds % kProbeInterval == 0) { best = std::min(best + 1, most); }
        return best;
    }
    // dflash2-pairs with --draft-tokens auto: the drafts per row a two-row round verifies after its
    // proposal (draft_length.h's pair_draft_width), from each row's expected tokens: a drafter row's
    // from its drafts' calibrated probabilities, a copy row's from its bucket's acceptance (its whole
    // copy is verified, so it bounds the width from below). `extents`: each row's drafts so far (at
    // most kPairMaxDrafts). One draft more every kProbeInterval pair rounds, as for one row.
    std::int32_t dflash2_pair_width(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> extents);
    // Row `row`'s expected tokens with k drafts verified: `tokens[k]`, or for a sampled DSpine2 row (chained_confidence) what
    // its first `known` confidences alone say. `extent`: its drafts.
    [[nodiscard]] double known_tokens(std::size_t row, const Lane& lane, std::span<const double> tokens, std::int32_t extent,
                                      std::int32_t k, std::int32_t known) const noexcept;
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
    static std::int32_t rows_max_columns() noexcept;
    // Packed rounds (packed_round.h) of up to kPackedColumns columns and kPackedRows rows: resident experts with DFlash2 and
    // --draft-tokens auto. The 13.6 and 17.4 ms above were calls that left their decode form past 8 columns. Since then the GDN
    // control rows keep their narrow kernel there and an expert of more than 8 columns holds several narrow jobs
    // (execution/forward.cpp, 2026-12-21). Every total is priced by its own cycles once it has them (packed_cost).
    static bool rows_packed(const ProgramOptions& o, const DeviceLayout& d) noexcept;
    // Resident experts (Qwen4-35B-A3B Dense8 and the bit-exact artifact) with --draft-tokens auto, where rounds are not
    // packed (rows_packed: a ceiling below seven drafts, a drafter of shorter blocks): rounds of up to six
    // rows, one draft a row past rows_max_columns() / 2 (the offloaded experts' form), each row count's drafting gated
    // by its measured cycles (rows_propose: a row count with no prior measures its plain cycle first). Rounds of seven
    // and eight rows decode plain: drafting them lost on Dense8 even with the gate (2026-12-08, against rounds of at
    // most four rows, sampled: 0.977 of the speed at seven lanes, 0.938 at eight; six rows 0.999 and 0.998 there,
    // 1.029 at five lanes). A fixed --draft-tokens, and mtp-rows (its rounds past four rows not measured there), keep
    // rows_max_columns() / 2.
    static constexpr std::int32_t kRowsResidentMaxRows = 6;
    // DSpine2 there: rounds of two and three rows. Rounds of four decoded faster plain (resident experts, NVFP4 Dense8,
    // INT8 KV, the NVFP4 drafter, RTX 5090, 2 x 256 tokens a worker, 2026-12-18, A B B A: four workers 796.7-824.3
    // tok/s drafting against 816.8-857.9 plain, three 712.2-739.7 against 678.2-722.8), its proposal taking about
    // 1.7-1.9 ms at two and three rows (DFlash2's ~0.5). 2026-12-19, its proposal 5 % shorter, an eight-lane server,
    // greedy: four to six workers 779-1033 drafting against 851-1096 plain, seven and eight level.
    static constexpr std::int32_t kRowsDSpine2MaxRows = 3;
    // The most rows a rows round takes: resident experts kRowsResidentMaxRows with DFlash2 and --draft-tokens auto
    // (kRowsDSpine2MaxRows with DSpine2), else rows_max_columns() / 2; offloaded experts kRowsOffloadedMaxRows, or
    // kRowsRowLimit where a round of that many rows keeps the fork route.
    static std::int32_t rows_max_rows(const ProgramOptions& o, const DeviceLayout& d) noexcept {
        if (o.resident_experts) {
            if (d.dspine2 && o.auto_draft_length && !d.mtp) { return kRowsDSpine2MaxRows; }
            // The rows rounds are mtp-rows' wherever MTP is bound (ProgramImpl::mtp_ before dflash2_).
            if (rows_packed(o, d)) { return kPackedRows; }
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
    // A packed round's cost by its total columns (packed_sizes), until each total's own cycles replace it: the cycles of
    // rectangles of as many columns over plain rounds of 3.45, 3.70, 4.10, 4.50, 4.95, 5.35 and 5.75 ms at two to eight rows
    // (Dense8, INT8 KV, RTX 5090, 2026-12-22), and 7 us for each proposal column more than theirs.
    static constexpr std::array<std::array<double, kRowsColumnLimit + 1>, kRowsRowLimit + 1> kPackedCostPrior{{
        {},
        {},
        {0.0, 1.0, 0.0, 0.0, 1.09, 0.0, 1.18, 0.0, 1.29, 0.0, 0.0, 0.0, 1.61, 0.0, 0.0, 0.0, 1.81},
        {0.0, 1.0, 0.0, 0.0, 0.00, 0.0, 1.18, 0.0, 0.00, 0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0, 1.78},
        {0.0, 1.0, 0.0, 0.0, 0.00, 0.0, 0.00, 0.0, 1.23, 0.0, 0.0, 0.0, 1.48, 0.0, 0.0, 0.0, 1.66},
        {0.0, 1.0, 0.0, 0.0, 0.00, 0.0, 0.00, 0.0, 1.20, 0.0, 0.0, 0.0, 1.40, 0.0, 0.0, 0.0, 1.55},
        {0.0, 1.0, 0.0, 0.0, 0.00, 0.0, 0.00, 0.0, 0.00, 0.0, 0.0, 0.0, 1.34, 0.0, 0.0, 0.0, 1.49},
        {0.0, 1.0, 0.0, 0.0, 0.00, 0.0, 0.00, 0.0, 0.00, 0.0, 0.0, 0.0, 0.00, 0.0, 0.0, 0.0, 1.39},
        {0.0, 1.0, 0.0, 0.0, 0.00, 0.0, 0.00, 0.0, 0.00, 0.0, 0.0, 0.0, 0.00, 0.0, 0.0, 0.0, 1.33},
    }};
    static_assert(kRowsColumnLimit == kPackedColumns && kRowsRowLimit == kPackedRows && kPackedColumns == ops::kQsaPackedColumns);
    struct RowsCycles {
        // [W]: a round's cycle at W columns a row, or a packed round's at W columns in all; W = 1 a plain round's.
        std::array<double, kRowsColumnLimit + 1> seconds{};
        std::array<std::uint32_t, kRowsColumnLimit + 1> samples{};
        double gain        = 0.0;                                   // the best drafting width's expected speed-up
        std::uint64_t rounds = 0, gated = 0, plain = 0;            // drafted rounds; gated ones; plain rounds by the gate
        std::uint64_t gain_rounds = 0;                             // drafted rounds in `gain` (restarts: rows_cost)
        PlainCycleProbe probe;                                     // plain probes while the plain cycle is unmeasured
        std::array<std::uint64_t, kRowsColumnLimit + 1> widths{};  // the widths chosen since the last report
    };
    std::array<RowsCycles, kRowsRowLimit + 1> rows_cycles_{};
    bool row_speculation_ = false;
    bool rows_packed_     = false; // rows_packed
    [[nodiscard]] const std::array<double, kRowsColumnLimit + 1>& rows_priors(std::int32_t rows) const noexcept {
        return (rows_packed_ ? kPackedCostPrior : kRowsCostPrior)[static_cast<std::size_t>(rows)];
    }
    // The round just formed, whose cycle the next round of as many rows measures (observe_round).
    std::int32_t rows_last_ = 0, rows_last_width_ = 0;
    bool rows_last_drafted_ = false;

    // The most drafts a row of a round of `rows` rows verifies: rows_columns(rows) / rows columns a row.
    [[nodiscard]] std::int32_t rows_ceiling(std::int32_t rows) const noexcept { return rows_drafts(neural_k(), rows); }
    static std::int32_t rows_drafts(std::int32_t drafts, std::int32_t rows) noexcept {
        return std::max(0, std::min(drafts, rows_columns(rows) / rows - 1));
    }
    // A round of `rows` rows at `width` columns a row, in plain rounds of as many rows: its measured cycles once both
    // widths have kTimeSamples, else the prior (and past the prior's widths a column a row of 0.45).
    [[nodiscard]] double rows_cost(std::int32_t rows, std::int32_t width) const noexcept {
        if (width <= 1) { return 1.0; }
        const RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
        const auto w        = static_cast<std::size_t>(width);
        if (options_.resident_experts && rows_prior(rows)) {
            return rows_round_cost({.seconds = c.seconds,
                                    .samples = c.samples,
                                    .prior   = rows_priors(rows),
                                    .enough  = kTimeSamples},
                                   rows, width);
        }
        if (c.samples[1] >= kTimeSamples && c.samples[w] >= kTimeSamples && c.seconds[1] > 0.0) {
            return c.seconds[w] / c.seconds[1];
        }
        const double prior = rows_prior(rows) ? rows_priors(rows)[w] : 0.0;
        return (prior > 0.0 ? prior : 1.0 + 0.45 * static_cast<double>(width - 1)) + dspine2_rows_surcharge(rows);
    }
    void record_rows_cycle(std::int32_t rows, std::int32_t width, double seconds);
    // kRowsCostPrior holds DFlash2's rounds, its proposal included. A DSpine2 round prices its rows on the column guess
    // plus its proposal's share until its own cycles are measured: its graph took 1.67 ms at two rows (nsys, the
    // configuration of kResidentDSpine2ProposalCost; 2.31 ms before its hops' and readers' branches and kernel work)
    // against DFlash2's ~0.45-0.5 ms, over a plain round of 3.85 ms (two workers decoding plain, Dense8, INT8 KV,
    // greedy, 2026-12-18): 0.31 of a plain round. Three-row rounds take the same share (their proposal estimated at
    // ~1.9 ms over a 4.16 ms plain round: 0.34); rounds of four or more decode plain (rows_propose).
    [[nodiscard]] double dspine2_rows_surcharge(std::int32_t) const noexcept { return plan_.dspine2 ? 0.31 : 0.0; }
    // Whether kRowsCostPrior has a round of `rows` rows (two to four rows, DFlash2's measured table): with DSpine2, and with
    // packed rounds, none has, so every row count probes its plain cycle and prices its rounds on its own measured cycles.
    bool rows_prior(std::int32_t rows) const noexcept {
        return !plan_.dspine2 && rows_priors(rows)[2] > 0.0;
    }
    // Whether a round of `rows` rows proposes: always with a fixed --draft-tokens; with auto unless the row count's
    // drafted rounds expected, in the long run, less than kRowsGainFloor of a plain round's tokens per time, then every
    // kRowsProbe-th round. With resident experts a row count with no prior (five and six rows) leaves every
    // kRowsProbe-th round plain until its plain cycle has kTimeSamples: a plain cycle is measured only on a round that
    // proposed nothing, so without these the gate never saw one and priced rounds of eight rows on the column guess
    // (1.45 for two columns a row where Dense8 measured ~1.7: drafted rounds of seven and eight rows ran at 0.95 of
    // plain, 2026-12-08). A probe whose cycle a row change lost brings the next one earlier, and past
    // PlainCycleProbe::kAttempts probes the row count keeps its prior (RX-71). Offloaded experts keep the gate they were
    // measured with (2026-12-05/06).
    bool rows_propose(std::int32_t rows);
    // A rows round's drafts per row with --draft-tokens auto, after its proposal: the K in [least, most] that maximizes
    // the rows' expected tokens (a drafter row's from its drafts' calibrated probabilities, a copy row's from its
    // bucket's acceptance) over rows_cost(rows, 1 + K). K = 0 (a plain round) stays a choice, its spent proposal counted.
    // The best K >= 1's expected speed-up over a plain round of these rows feeds rows_propose. One draft more every
    // kProbeInterval rounds keeps the next width measured.
    std::int32_t rows_width(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> extents);
    // An mtp-rows round's chain length, before drafting (MTP's draft steps cost by their count, so unlike a DFlash2
    // proposal they are not spent before the choice): rows_ceiling with a fixed --draft-tokens; with auto the K in
    // [0, rows_ceiling] that maximizes the rows' expected tokens (a live drafter row's 1 + the products of its
    // per-position acceptance, mtp_accept; any other row's 1) over rows_cost(rows, 1 + K), K = 0 a plain round. One
    // draft more every kProbeInterval rounds keeps the next width measured.
    std::int32_t mtp_rows_length(std::span<const std::uint32_t> lanes);
    // A row count's Debug report every kRowsReport drafted rounds: the widths chosen, the rounds the gate left plain,
    // the measured cycles and the expected speed-up.
    void report_rows(std::int32_t rows);
    std::vector<DecodeGraph> dflash_propose_graphs_; // batch - 1
    std::vector<DecodeGraph> dflash_context_graphs_; // (batch - 1) * max_width_ + width - 1

    // Speculative verification (max_width_ > 1).
    std::int32_t max_width_   = 1;
    std::int32_t chain_width_ = 1; // DeviceLayout::chain_width: every chain's and copy's widest round
    // The verification awaiting its commit: the stride of its rows in pending_tokens_ (1: none), and its columns.
    std::int32_t round_width_ = 1;
    RoundColumns round_columns_;
    std::size_t proposer_tokens_ = 0;
    // Copy indexes of finished requests, the last max_concurrency of them, for their conversations' next turns (build_proposer).
    std::vector<std::unique_ptr<runtime::speculative::NgramProposer>> kept_proposers_;
    void keep_proposer(Lane& lane) noexcept;
    DeviceBuffer records_backing_, ple_records_, qsa_records_, spec_device_;
    PinnedHostBuffer spec_host_{1};
    SpecLayout spec_layout_;
    GdnReplayRecords records_;
    std::vector<std::optional<ops::GdnReplayFoldPlan>> folds_, packed_folds_;
    std::array<std::vector<std::int32_t>, kMaximumConcurrency> drafts_;
    // The n-gram gate of verification rounds (design §12.3): the pinned ready word, its last
    // published value (strictly increasing, never 0) and per-lane device wait statistics.
    PinnedHostBuffer gate_host_{128}; // the rounds' word, and in the second cache line a prompt call's (prompt_gate_ready)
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
        RoundColumns round;
    } commit_gate_;
    // BF16 [1]: NgramTableConfig::fp8_scale, or FP32 [1]: NgramTableConfig::nvfp4_scale, when another
    // volume records it
    DeviceBuffer ngram_scale_;
    std::vector<std::uint8_t> live_;
    std::vector<std::int32_t> window_;
    std::vector<std::uint32_t> row_ids_;
    std::optional<std::uint32_t> transaction_lane_;
    std::optional<ResumeState> pause_; // the open Pause transaction's result
    GenerationTimings pause_timings_;  // its request's times and drafting so far
    SpeculativeStats pause_speculative_;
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
    // The lane's window in several passes that fit `limit` bytes, where one does not; false when none do.
    [[nodiscard]] bool vision_divide(LaneVision& vision, std::uint64_t limit) const;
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
    std::unique_ptr<runtime::paged_prefix::HostPressure> ram_;
    std::uint64_t next_capture_ = 0;
    std::array<std::span<const cudaEvent_t>, 2> next_waits_{};
    PinnedHostBuffer flush_host_{1};
    DeviceBuffer flush_device_;
    cudaEvent_t flush_uploaded_ = nullptr;

    // Last: its monitor thread reads the VRAM source, the residency and the KV pool's idle time, so it stops first.
    std::unique_ptr<runtime::expert_offload::ElasticFrames> frames_;
};

} // namespace detail
} // namespace infernix::models::qwen4
