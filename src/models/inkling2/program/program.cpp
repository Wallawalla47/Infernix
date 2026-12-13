#include "models/inkling2/program/program.h"

#include "core/arena.h"
#include "core/content_hash.h"
#include "models/ablate/gate.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/vram_budget.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/inkling2_attention.h"
#include "infernix/ops/inkling2_lane_copy.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_tree.h"
#include "infernix/ops/token_constraint.h"
#include "models/inkling2/execution/dflash2.h"
#include "models/inkling2/execution/dspark.h"
#include "models/inkling2/execution/forward.h"
#include "models/inkling2/execution/lossless.h"
#include "models/inkling2/execution/vision.h"
#include "models/inkling2/program/prefix_cache.h"
#include "models/inkling2/program/test_taps.h"
#include "runtime/speculative/ngram_proposer.h"
#include "runtime/speculative/ngram_tree.h"
#include "runtime/expert_offload/ram_monitor.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/prefix_cache/source_policy.h"
#include "runtime/prefix_cache/tap_planner.h"
#include "runtime/speculative/draft_length.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::models::inkling2 {
namespace detail {

using Clock = std::chrono::steady_clock;

// A request's token constraint (TokenConstraint; /v1/decide's generated primitives), compiled at admission: step i
// permits set steps[i] of `sets`, or forces token -2 - steps[i]; `observe` and `capture_logits` as the request's.
struct ConstraintPlan {
    std::vector<std::int32_t> steps;
    std::vector<std::vector<TokenId>> sets;
    std::vector<std::vector<TokenId>> observe;
    bool capture_logits = false;
    std::uint64_t serial = 0;
};

// --dynamic-ablation: one user message's end in a prompt (the <|end_message|> that closes it), with the decision table's
// key of the prompt through it.
struct GateTurn {
    std::uint32_t position = 0;
    std::uint64_t key      = 0;
};

struct BasePlanImpl {
    std::shared_ptr<const ConstraintPlan> constraint; // null: unconstrained
    std::vector<TokenId> tokens;
    std::shared_ptr<const std::vector<PromptImage>> images; // null: a text prompt
    runtime::RequestPlanSummary summary;
    runtime::ResolvedExecutionOptions options;
    // The prefix cache's keys (frontend PreparedPromptData) and whether the request reuses and publishes.
    bool reuse = false;
    std::vector<std::uint64_t> block_hashes, block_extras;
    std::vector<runtime::prefix_cache::TapHint> tap_hints;
    // --dynamic-ablation: the ends of the prompt's user messages, ascending (the gate reads the stock model there), each
    // with the decision table's key of the prompt through it: none for a prompt the gate never reads (raw tokens, no
    // user message, the Engine's next-turn history pass), which runs stock. A request is cut when the highest of its
    // turns' scores reaches the threshold of its form, so one turn that does keeps the conversation cut. The table
    // holds, per turn, the highest score of the turns through it (a function of the prompt's tokens alone): the deepest
    // turn it knows gives gate_base; the turns from gate_first on are not known. A request they decide (every turn known,
    // or gate_base already at the threshold) probes nothing; a cut one binds on the cut's keys at once.
    std::vector<GateTurn> gate_turns;
    std::size_t gate_first  = 0;                                      // the first turn the table does not know
    double gate_base        = -std::numeric_limits<double>::infinity(); // the highest score of the turns before it
    bool gate_decided       = false; // gate_turns all known, or gate_base at the threshold
    bool gate_cut           = false; // ... and the decision (block_hashes/extras are then the cut's)
    std::optional<std::uint32_t> gate_trigger; // ... the first turn at the threshold (none: an entry before it is gone)
    bool gate_thinking      = true;  // the request's form for the thresholds (PreparedPromptData::gate_thinking)
};

// A snapshot source quoted for an admission (Program::hybrid_sources): its snapshot, frontier and anchor path.
struct QuoteImpl {
    runtime::prefix_cache::SnapshotRef snapshot;
    std::uint32_t frontier = 0;
    std::vector<runtime::prefix_cache::NodeRef> path; // the full blocks below the frontier, root first
};

struct ContractAccess {
    static SequenceHandle handle(const void* owner, std::uint32_t lane, std::uint64_t epoch) {
        SequenceHandle s;
        s.owner_ = owner;
        s.lane_  = lane;
        s.epoch_ = epoch;
        return s;
    }
    static const void* owner(const SequenceHandle& s) noexcept { return s.owner_; }
    static std::uint32_t lane(const SequenceHandle& s) noexcept { return s.lane_; }
    static std::uint64_t epoch(const SequenceHandle& s) noexcept { return s.epoch_; }

    // `counts` empty: one token a row (stride 1); else row r's counts[r] tokens at tokens[r * stride ..].
    static PendingBatch batch(const void* owner, std::uint64_t transaction, std::span<const SequenceHandle> rows,
                              std::span<const TokenId> tokens, runtime::ExecutionTiming timing,
                              std::span<const runtime::PendingRowFailure> failures,
                              std::span<const std::int32_t> counts = {}, std::uint32_t stride = 1) {
        PendingBatch b;
        b.owner_       = owner;
        b.transaction_ = transaction;
        b.row_count_   = rows.size();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            b.rows_[i]         = rows[i];
            b.row_failures_[i] = failures[i];
        }
        b.tokens_     = tokens;
        b.row_counts_ = counts;
        b.row_stride_ = stride;
        b.timing_     = timing;
        return b;
    }
    static const void* owner(const PendingBatch& b) noexcept { return b.owner_; }
    static std::uint64_t transaction(const PendingBatch& b) noexcept { return b.transaction_; }
    static std::span<const SequenceHandle> rows(const PendingBatch& b) noexcept { return {b.rows_.data(), b.row_count_}; }
    static void consume(PendingBatch& b) noexcept {
        b.owner_     = nullptr;
        b.row_count_ = 0;
        b.tokens_    = {};
    }

    static ResumeState resume(std::unique_ptr<ResumeStateImpl> impl, std::uint32_t frontier) noexcept {
        return ResumeState(std::move(impl), frontier);
    }
    static ResumeStateImpl* resume_impl(const ResumeState* r) noexcept { return r != nullptr ? r->impl_.get() : nullptr; }
};

namespace {

std::uint64_t elapsed_ns(Clock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

// The forward's call capacity: the prefill chunk (no wider than the context: a call never holds more prompt
// positions), and at least the decode and verify calls' width. The lossless route runs no call through it.
std::int32_t forward_capacity(const ProgramOptions& o) {
    if (o.lossless) { return kMaxForwardColumns; }
    return std::max(kMaxForwardColumns, static_cast<std::int32_t>(std::min(o.prefill_chunk, o.max_context)));
}

// LosslessForward's calls: a scored window (the context), or a generation call of at most a prefill chunk whose keys
// reach the context (the cache form).
std::int32_t lossless_columns(const ProgramOptions& o) {
    return static_cast<std::int32_t>(o.causal_scoring ? o.max_context : std::min(o.prefill_chunk, o.max_context));
}
std::int32_t lossless_keys(const ProgramOptions& o) {
    return o.causal_scoring ? 0 : static_cast<std::int32_t>(o.max_context);
}

ops::w4a4_moe::ExpertActivation expert_activation(const ProgramOptions& o) {
    return o.a8                           ? ops::w4a4_moe::ExpertActivation::A8
           : o.expert_a16 && o.prompt_a4r3 ? ops::w4a4_moe::ExpertActivation::A4R3
           : o.expert_a16                  ? ops::w4a4_moe::ExpertActivation::A16
                                           : ops::w4a4_moe::ExpertActivation::Checkpoint;
}

// Whether the drafter's full layer keeps its context in INT8 (DSparkInt8Cache): with every target pool format but BF16,
// whose pages it shares (drafts only: no output depends on it; 10 % more tokens in the pool, design §13.6).
bool dspark_int8(ops::inkling2::KvCodec codec) { return codec != ops::inkling2::KvCodec::Bf16; }

// The planes of one full visit's page: K and V (16-bit words, BF16 storage), and a quantized form's side records.
std::size_t kv_planes_per_visit(ops::inkling2::KvCodec codec) { return codec == ops::inkling2::KvCodec::Bf16 ? 2 : 4; }

// The full visits' page geometry (core/paged_kv_cache.h): per full visit its K and V planes, then a quantized form's
// K and V side planes, each page-major [pages][kKvHeads][64][a row] (attention_common.cuh kv_row): a row of 128 BF16
// (K) or FP16 (V; BF16 on the lossless route, `lossless`) words, or a quantized form's codes and side record
// (inkling2_attention.h KvCodec); then, with DSpark, the drafter's full layer's K and V (BF16, inkling2_dspark.h; with
// every other pool format INT8: K and V codes, then K and V side records, ops::inkling2::DSparkInt8Cache), so a page
// carries the drafter's context with the target's.
KVPageGeometry kv_page_geometry(std::int32_t full_visits, ops::inkling2::KvCodec codec, bool dspark, bool lossless) {
    const ops::inkling2::KvRowBytes b = ops::inkling2::kv_row_bytes(codec);
    const auto plane                  = [](DType dtype, std::int32_t row) {
        return KVPlaneGeometry{.dtype = dtype, .leading_extent = row, .head_extent = ops::inkling2::kKvHeads};
    };
    KVPageGeometry g;
    g.device_plane_order = PagedKVPlaneOrder::PageMajor;
    for (std::int32_t s = 0; s < full_visits; ++s) {
        if (codec == ops::inkling2::KvCodec::Bf16) {
            g.planes.push_back(plane(DType::BF16, ops::inkling2::kHeadDim));
            g.planes.push_back(plane(lossless ? DType::BF16 : DType::FP16, ops::inkling2::kHeadDim));
        } else {
            g.planes.push_back(plane(DType::U8, b.key_code));
            g.planes.push_back(plane(DType::U8, b.value_code));
            g.planes.push_back(plane(DType::U8, b.key_side));
            g.planes.push_back(plane(DType::U8, b.value_side));
        }
    }
    if (dspark) {
        static_assert(ops::inkling2::kDSparkKvHeads == ops::inkling2::kKvHeads &&
                      ops::inkling2::kDSparkHeadDim == ops::inkling2::kHeadDim);
        if (dspark_int8(codec)) {
            const ops::inkling2::KvRowBytes i8 = ops::inkling2::kv_row_bytes(ops::inkling2::KvCodec::Int8G64);
            g.planes.push_back(plane(DType::U8, i8.key_code));
            g.planes.push_back(plane(DType::U8, i8.value_code));
            g.planes.push_back(plane(DType::U8, i8.key_side));
            g.planes.push_back(plane(DType::U8, i8.value_side));
        } else {
            g.planes.push_back(plane(DType::BF16, ops::inkling2::kDSparkHeadDim));
            g.planes.push_back(plane(DType::BF16, ops::inkling2::kDSparkHeadDim));
        }
    }
    return g;
}

// Whether the Program runs the drafter (its two planes in every page).
bool dspark_planes(const ProgramOptions& o) { return o.dspark && !o.causal_scoring; }

// The prompt route's time (runtime/prefix_cache/cost.h's model): a linear fit of its measured rates (RTX 5090,
// infernix_bench C = 1, pp2048, 2026-11-21: 9,514 tokens a second in chunks of 512, 16,400 in chunks of 2,048): ~30 ms
// a call and 1 / 21,600 s a token, and attention's 1.0 ns a (query, key) pair (2026-11-26, the owner's configuration,
// INT8 KV, chunks of 4,096, the prompt kernel's far-unit skip in: a cold 122,215-token prompt at 8,905 tokens a second,
// 0.96 ns; 7,544 tokens after 114,688 at 5,475, 1.08 ns). It prices the prefix cache's sources and its coalescing
// waits (await_sibling); a narrow call's own cost is split_seconds'.
runtime::prefix_cache::CacheCostModel prompt_cost(const ProgramOptions& o) {
    runtime::prefix_cache::CacheCostModel cost;
    cost.chunk_tokens           = o.prefill_chunk;
    cost.chunk_seconds          = 30.0e-3;
    cost.token_seconds          = 1.0 / 21600.0;
    cost.attention_pair_seconds = 1.0e-9;
    if (o.lossless) {
        // The lossless route's calls (lossless-route.md §3a; inkling2-mini, RTX 5090, 2026-11-23): about 0.27 s a call
        // (infernix --lossless, one-column decode calls at a 20-token context, 3.6 tok/s), then 3.1 ms a token and
        // 0.89 us a (query, key) pair, fitted to its scoring runs (infernix-perplexity: 11 windows of 2,048 tokens in
        // 93.7 s, 2 of 9,216 in 133.5 s).
        cost.chunk_seconds          = 0.27;
        cost.token_seconds          = 3.1e-3;
        cost.attention_pair_seconds = 0.89e-6;
    }
    return cost;
}

// The full visits' page pool (its scratch page included), shared by the lanes, and their block-table rows in one
// backing allocation. The pool holds at least one lane's whole context, so a request alone always completes.
struct KvLayout {
    DeviceKVPagePoolLayout pool;
    KVExecutionTableLayout tables;
    std::uint64_t bytes      = 0;
    std::uint64_t page_bytes = 0; // one page of every plane
};
// Tree verification's options (ProgramOptions::ngram_tree_nodes, draft_tree_nodes, tree_paths). The shadow lanes copy
// the row's rings, windows and last pages; the packed and vector-quantized storages' per-lane flags and windows are not
// copied, so they take no trees, nor does --dynamic-ablation (a cut lane's gate byte is the lane's).
void check_tree_options(const ProgramOptions& o) {
    if (o.ngram_tree_nodes == 0 && o.draft_tree_nodes == 0) { return; }
    using ops::inkling2::KvCodec;
    if (o.causal_scoring || o.lossless) {
        throw std::invalid_argument("Inkling 2: tree verification is generation's, off the lossless route");
    }
    if (o.tree_paths < 2 || o.tree_paths > kMaxTreePaths) {
        throw std::invalid_argument("Inkling 2: a tree round verifies 2-3 paths");
    }
    for (const std::uint32_t nodes : {o.ngram_tree_nodes, o.draft_tree_nodes}) {
        if (nodes != 0 && (nodes < 4 || nodes > kMaxTreeNodes)) {
            throw std::invalid_argument("Inkling 2: a tree holds 4-32 columns");
        }
    }
    if (o.ngram_tree_nodes != 0 && o.ngram_draft_tokens == 0) {
        throw std::invalid_argument("Inkling 2: n-gram trees branch n-gram copies (--ngram-draft-tokens)");
    }
    if (o.draft_tree_nodes != 0 && !o.dflash2) {
        throw std::invalid_argument("Inkling 2: --draft-tree-nodes builds DFlash2's trees (--spec dflash2)");
    }
    if (o.draft_tree_nodes != 0 && o.draft_tree_nodes < o.draft_tokens + 2U) {
        throw std::invalid_argument("Inkling 2: a DFlash2 tree holds its main chain and a side column: --draft-tree-nodes "
                                    "must be at least --draft-tokens + 2");
    }
    if (o.max_concurrency + o.tree_paths - 1U > kMaximumConcurrency) {
        throw std::invalid_argument("Inkling 2: a tree's paths take shadow lanes: --max-concurrency + paths - 1 must be "
                                    "at most 8");
    }
    if (o.kv_codec == KvCodec::Bf16Packed || o.kv_codec == KvCodec::Vq2 || o.kv_codec == KvCodec::Q4KeyVq2V ||
        o.window_codec == KvCodec::Bf16Packed) {
        throw std::invalid_argument("Inkling 2: trees need a KV storage without packed rows or vector codes (bf16, "
                                    "int8, fp8, nvfp4 or k8v4; windows bf16 or int8)");
    }
    if (o.dynamic_ablation) { throw std::invalid_argument("Inkling 2: --dynamic-ablation takes no trees"); }
}

// Tree verification's shadow lanes (tree_shadow_lanes) add their block-table rows and two pages each: their copies of a
// round's last pages (a round of at most 16 positions spans at most two).
KvLayout kv_layout(const ProgramOptions& o, std::int32_t full_visits) {
    const std::uint32_t row     = pages_per_lane(o.max_context);
    const std::uint32_t shadows = tree_shadow_lanes(o);
    const std::uint64_t pages   = std::max<std::uint64_t>(row, o.kv_pages) + 1 + 2ULL * shadows;
    if (pages > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Inkling 2: the KV pool has more pages than a block table names");
    }
    KvLayout out;
    LayoutBuilder builder;
    out.pool   = plan_device_kv_page_pool(builder, {.page_group_count = static_cast<std::uint32_t>(pages),
                                                    .geometry = kv_page_geometry(full_visits, o.kv_codec, dspark_planes(o),
                                                                                 o.lossless)});
    out.tables = plan_kv_execution_tables(builder, {.logical_page_capacity = row,
                                                    .table_rows = static_cast<std::int32_t>(o.max_concurrency + shadows)});
    out.bytes  = builder.finish(256);
    for (const KVPlaneGeometry& plane : out.pool.spec.geometry.planes) {
        out.page_bytes += dtype_size(plane.dtype) * static_cast<std::uint64_t>(plane.leading_extent) *
                          ops::inkling2::kKeyUnit * static_cast<std::uint64_t>(plane.head_extent);
    }
    return out;
}

std::uint64_t align_256(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }

// The sampled rows of one call at most: a DSpark round of several rows verifies up to a block of columns each.
constexpr std::int32_t kMaxSampleRows = kMaximumConcurrency * ops::inkling2::kDSparkBlock;
// The graphs of DSpark rounds of several rows a Program keeps (the most recently used): one batch size's take 14 (the
// verify forward at 7 widths, the drafts at 7 lengths), so three batch sizes alternate without a recapture.
constexpr std::int32_t kRowsGraphs = 42;

// Constrained rows' token masks (constrained-decoding.md §7.1): one packed vocabulary mask a position. Slot r is a plain
// round's row r, slot i a drafting round's verify column i (a row's columns in a round of several rows), so the slots
// cover both: a block a lane with a drafter (DSpark or DFlash2, both blocks of 8), a row a lane without; with n-gram
// copies at least a copy round's columns (its one row's anchor and drafts).
std::int32_t mask_slots(const ProgramOptions& options) {
    const std::int32_t slots =
        options.dspark || options.dflash2
            ? std::max<std::int32_t>(static_cast<std::int32_t>(options.max_concurrency), 1) * ops::inkling2::kDSparkBlock
            : kMaximumConcurrency;
    return options.ngram_draft_tokens != 0 ? std::max(slots, 1 + static_cast<std::int32_t>(options.ngram_draft_tokens))
                                           : slots;
}
std::uint64_t mask_words(std::uint64_t vocab) { return (vocab + 31) / 32; }
// Device and pinned bytes of the masks (generation only: scoring samples nothing).
std::uint64_t mask_bytes(const ProgramOptions& options, std::uint64_t vocab) {
    return options.causal_scoring ? 0 : align_256(4 * mask_words(vocab) * static_cast<std::uint64_t>(mask_slots(options)));
}

// Token constraints' operands for one sample call of at most kMaximumConcurrency rows (ops::constrain_logits), in 4-byte
// words: every lane's sets [kChoices][lanes x kSets] and their counts, then per row its descriptor, its record, its
// observe list and its observed record (a constrained row samples on the plain route, never in a DSpark verify call).
struct ConstraintWords {
    std::size_t sets = 0, choices = 0, counts = 0, descriptors = 0, records = 0, observe = 0, observed = 0, total = 0;
};
ConstraintWords constraint_words(std::uint32_t lanes) {
    constexpr std::size_t rows = kMaximumConcurrency;
    ConstraintWords w;
    w.sets        = static_cast<std::size_t>(lanes) * kMaximumConstraintSets;
    w.choices     = 0;
    w.counts      = w.choices + w.sets * ops::kTokenConstraintChoices;
    w.descriptors = w.counts + w.sets;
    w.records     = w.descriptors + rows;
    w.observe     = w.records + rows * ops::kTokenConstraintRecord;
    w.observed    = w.observe + rows * ops::kTokenObserveTokens;
    w.total       = w.observed + rows * ops::kTokenObserveRecord;
    return w;
}
std::uint64_t constraint_bytes(const ProgramOptions& options) {
    return options.causal_scoring ? 0 : align_256(4 * constraint_words(options.max_concurrency).total);
}

// DFlash2's one-row costs at a context, in plain one-row rounds there: calibrated_draft_length's verify (a verify
// call's fixed cost beyond a plain round), per_draft and proposal.
struct ContextCost {
    double context = 0, verify = 0, per_draft = 0, proposal = 0;
};
// Anchors in ascending context (2026-11-27, served, one request, --lm-head-draft, INT8 KV; docs/maintainer/dflash.md):
// to 4,096 tokens the fixed costs (a verified draft 0.12, the proposal 0.16), which beat the costs fitted there
// (0.215, 0.1062, 0.107) on short prompts; at ~26K and ~122K the costs fitted to wall round times at fixed lengths
// 1-7 against plain rounds (a verify column attends over the whole context, so a draft costs more there).
constexpr std::array<ContextCost, 3> kDFlash2ContextCosts{{
    {4096, 0.0, 0.12, 0.16},
    {25856, 0.203, 0.1290, 0.098},
    {122486, 0.183, 0.1556, 0.071},
}};
// The costs at a lane's context: linear in log2 of the context between the anchors, the end anchors beyond them.
ContextCost dflash2_cost(std::uint32_t processed) noexcept {
    const auto& a  = kDFlash2ContextCosts;
    const double x = std::log2(std::max(1.0, static_cast<double>(processed)));
    if (x <= std::log2(a.front().context)) { return a.front(); }
    if (x >= std::log2(a.back().context)) { return a.back(); }
    std::size_t i = 1;
    while (std::log2(a[i].context) < x) { ++i; }
    const double x0 = std::log2(a[i - 1].context), x1 = std::log2(a[i].context), f = (x - x0) / (x1 - x0);
    const auto mix  = [&](double ContextCost::*m) { return a[i - 1].*m + f * (a[i].*m - a[i - 1].*m); };
    return {static_cast<double>(processed), mix(&ContextCost::verify), mix(&ContextCost::per_draft),
            mix(&ContextCost::proposal)};
}

// N-gram copies: a copy's acceptance per position by the length of the match it continues (ngram_bucket: under 8, 12,
// 16 tokens and beyond), before a lane's copies measure it (Qwen3.8-Flash-Next's priors).
constexpr std::array<double, 4> kNgramAcceptancePriors{0.75, 0.88, 0.93, 0.96};
// Trees: a tree round's tokens over its main chain's before a lane's tree rounds measure it (Qwen4's prior).
constexpr double kTreeGainPrior = 1.1;
int ngram_bucket(std::uint32_t matched) noexcept { return matched < 8 ? 0 : matched < 12 ? 1 : matched < 16 ? 2 : 3; }

} // namespace

// A lane's request (ProgramImpl::lanes_): its ledger, sampling and speculative state and its prefix-cache references.
// A pause keeps it in its ResumeState with its device references dropped (ResumeStateImpl).
struct Lane {
    bool bound          = false;
    std::uint64_t epoch = 0;
    std::vector<TokenId> tokens;       // the prompt, then the committed output and forced tokens
    std::vector<std::uint32_t> forced; // the positions in `tokens` of forced tokens (the penalties count sampled ones)
    std::shared_ptr<const std::vector<PromptImage>> images; // the prompt's images (null: none)
    std::uint32_t prompt_tokens = 0;
    std::uint32_t processed     = 0; // positions whose state the lane holds
    // A resumed request rebuilding its state toward `replay_target`, its paused frontier (advance_replay).
    bool replay                 = false;
    std::uint32_t replay_target = 0;
    // The admission's terms its first binding reported (a resume keeps them), and the prompt positions the Engine was
    // told were prefilled (a prompt resumed below its paused frontier reports nothing until it passes it again).
    std::uint32_t reused_prompt = 0;
    std::uint32_t counted       = 0;
    // The prompt positions whose calls were timed (prefill_events): a call past them is timed, so a prompt resumed below
    // its paused frontier rebuilds untimed. It moves with `counted`, except that a Cut request's second prefill
    // (restart_cut) starts it again at that pass's start: the cut pass is timed from its first position, below the
    // stock pass's reused prefix too, which `counted` cannot go under.
    std::uint32_t timed = 0;
    runtime::ResolvedExecutionOptions options;
    bool penalties = false;
    // A token constraint: its plan, the round's draw (committed with its token) and the request's draws.
    std::shared_ptr<const ConstraintPlan> constraint;
    std::vector<ConstrainedDraw> constraint_round, constraint_trace;
    std::uint64_t prefill_ns = 0, decode_ns = 0, decode_share_ns = 0;
    // The prompt calls' time on the device (prefill_seconds) and the timing events of those not yet read (settled
    // before a pause copies the lane, so a ResumeState holds none).
    std::uint64_t prefill_device_ns = 0;
    std::vector<std::array<cudaEvent_t, 2>> prefill_events;
    // DSpark: the drafts' acceptance by probability decile (draft_length.h) and the request's counters.
    runtime::speculative::DraftCalibration calibration;
    std::uint64_t policy_rounds = 0;
    std::int32_t step_cap = ops::inkling2::kMarkovSteps; // the calibrated length's Markov steps a round drafts
    std::uint64_t rounds = 0, drafted = 0, accepted = 0, fallback = 0;
    std::uint64_t rates_plain = 0; // its rounds of several rows the measured rates left plain (dspark_rows_round)
    double draft_ms = 0, gap_ms = 0, verify_ms = 0; // device-side sums over the rounds (CUDA events)
    std::array<std::uint64_t, kMaxCopyDrafts> accepted_at{}; // rounds accepting draft i (a drafter's or a copy's)
    // N-gram copies (ProgramOptions::ngram_draft_tokens): the tokens of `tokens` its lane's proposer indexed
    // (index_copies), each match bucket's acceptance per position, the drafter's tokens a round (where a copy was
    // available, and in all its rounds) as the copy policy weighs them, and the request's copy rounds and drafts.
    std::uint32_t ngram_indexed        = 0;
    std::array<double, 4> ngram_accept = kNgramAcceptancePriors;
    double drafter_tokens = 0, copyable_tokens = 0;
    std::uint64_t drafter_rounds = 0, copyable_rounds = 0;
    std::uint64_t ngram_rounds = 0, ngram_drafted = 0, ngram_accepted = 0;
    // Trees (ProgramOptions::ngram_tree_nodes, draft_tree_nodes): each kind's learned gain (a tree round's tokens over
    // what its main chain alone would have given; the policy's input) and the request's tree rounds, those whose
    // accepted path left the main chain, and the drafts those paths accepted past it.
    double ngram_tree_gain = kTreeGainPrior, neural_tree_gain = kTreeGainPrior;
    std::uint64_t tree_rounds = 0, tree_side_rounds = 0, tree_side_accepted = 0;
    std::uint64_t ngram_tree_rounds = 0, ngram_tree_side_rounds = 0, ngram_tree_side_accepted = 0;
    // The drafts the calibration observed and those accepted, by probability decile (report_rounds, Debug).
    std::array<std::uint32_t, runtime::speculative::DraftCalibration::kBins> decile_verified{}, decile_accepted{};
    // The prefix cache: whether the request reuses and publishes, its keys (a block past the prompt's full blocks under
    // `salt`, a decode-route key only resumes ask for: pause_keys), the blocks its row maps from the cache (path, root
    // first: pinned for the lane), the taps still to take, the snapshot frontiers on its path, what it published
    // (withdrawn when its logits go non-finite), the restore its first call waits for and the capture its next call's
    // image writes wait for.
    struct Prefix {
        bool reuse = false;
        std::vector<std::uint64_t> hashes, extras;
        std::uint64_t salt = 0; // 0: no decode-route key yet (pause_keys)
        std::vector<runtime::prefix_cache::NodeRef> path;
        std::vector<runtime::prefix_cache::PlannedTap> taps;
        std::vector<std::uint32_t> frontiers;
        std::uint32_t base = 0; // the frontier the lane was bound at (0: root)
        // The snapshot the binding resumed from, until the lane's first accepted capture supersedes it (capture_tap):
        // it then serves only requests diverging before that capture, so a full Host tier gives it up before the
        // lineage's newer state (hybrid-prefix-cache-spec §9.3). Empty for a root start or once superseded.
        std::optional<runtime::prefix_cache::SnapshotRef> resume;
        std::vector<runtime::prefix_cache::NodeRef> published;
        std::vector<std::uint64_t> captures;
        std::optional<prefix::RestoreTicket> restore;
        std::uint64_t capture = 0;
        bool withdraw = false;
        std::uint64_t saves = 0; // the cache file's saves at the binding (prefix_saves_)
        std::uint32_t deepest_capture = 0; // the deepest frontier the lane's own accepted captures took
    } prefix;
    // --dynamic-ablation (docs/ablate.md): Undecided while a user turn of the prompt is still to be probed, then Stock or
    // Cut, committed request state (a pause keeps it; a resume probes only the turns still pending). Stock without the
    // option or a user message. The stock prefill probes the pending turns in order (`gate_pending` front first): each
    // score raises `gate_max` (the highest score so far, from the table's known turns on) and is recorded; the first that
    // reaches the threshold cuts the request at once (the conversation's earlier turn that would have cut it), and the
    // last below it is stock. `gate_trigger`: the first user turn that reached the threshold, by its index among the
    // prompt's user messages (none for a stock request, and for one the table cut whose earlier entries it no longer
    // holds). A request its turns decided (gate_decided) reports gate_max.
    enum class Gate : std::uint8_t { Stock, Undecided, Cut } gate = Gate::Stock;
    std::vector<GateTurn> gate_pending;
    std::size_t gate_probed_turns = 0; // probed turns so far: the index of the next pending one
    bool gate_decided = false;         // the decision is made (table or probe): the result reports it
    bool gate_thinking = true;         // its form: which of the gate's thresholds applies
    double gate_max    = -std::numeric_limits<double>::infinity();
    std::optional<std::uint32_t> gate_trigger;
    std::vector<runtime::prefix_cache::TapHint> tap_hints;
    // A Cut request's second prefill (restart_cut, which starts `timed` again at its start, so its every call is timed,
    // and tells the Engine of its positions past the reused prefix as any prompt's, and of those below it as
    // PrefillProgress::recut_prompt_tokens): the positions it computed (AblationGateDecision::cut_prefill_tokens), and those its
    // stock pass had computed past the reused prefix when the probe cut it (stock_prefill_tokens; 0 when the table did).
    bool gate_recompute               = false;
    std::uint32_t gate_prefill_tokens = 0;
    std::uint32_t gate_stock_tokens   = 0;
};

// A paused request (Program::start_pause): the lane's request as the pause left it (its pins and pages released), the
// frontier its state held, whether it was past its prompt, and the pause's endpoint capture (0: none), which its
// resume's quote waits for.
struct ResumeStateImpl {
    Lane lane;
    std::uint32_t target  = 0;
    bool generated        = false;
    std::uint64_t capture = 0;
    // Keeps the Program's record of the lane's capture ids (ProgramImpl::paused_captures_) for as long as this state
    // lives; null when the lane captured nothing.
    std::shared_ptr<const void> captures_owner;
};

class ProgramImpl {
public:
    ProgramImpl(const Parameters& parameters, DeviceContext& device, ProgramOptions options)
        : p_(parameters), c_(parameters.model.config().text), device_(device), o_(std::move(options)),
          plan_(Program::plan_device(o_, parameters.model.config())), shadows_(tree_shadow_lanes(o_)),
          physical_lanes_(o_.max_concurrency + shadows_),
          forward_(parameters, static_cast<std::int32_t>(physical_lanes_), forward_capacity(o_), expert_activation(o_),
                   o_.a8, o_.window_codec, o_.bf16_logits),
          vocab_(static_cast<std::int32_t>(c_.vocab_size)), lanes_(o_.max_concurrency),
          sampling_(ops::sampling_workspace_capacity_bytes(vocab_, 1, static_cast<std::int32_t>(kMaximumConcurrency)) +
                    4096),
          host_(align_256(forward_.upload_words() * 4 * kStagingSlots) +
                align_256(sizeof(ops::SamplingConfig) * kMaxSampleRows) + 3 * align_256(4 * kMaxSampleRows) +
                align_256(4)) {
        forward_.set_prompt_paths(o_.prompt_pv16, o_.prompt_int8_scores);
        const StateLayout& layout = forward_.layout();
        const std::uint32_t pages = pages_per_lane(o_.max_context);
        if (o_.lossless) {
            lossless_ = std::make_unique<LosslessForward>(p_, lossless_columns(o_), o_.reference, lossless_keys(o_),
                                                          o_.bf16_logits);
        } else if (o_.causal_scoring) { // ScoreOptions::prompt_hidden_states: BF16 [layers][H]
            score_hidden_ = DeviceBuffer(static_cast<std::size_t>(c_.num_hidden_layers) * c_.hidden_size * 2);
        }
        if (o_.dynamic_ablation) {
            // The gate's one byte a lane (ResidualCut::lane_on), every lane stock until a probe cuts it, and the probe's
            // pinned rows ([lanes][H] BF16) the host scores.
            const auto* ablate = p_.model.ablate();
            if (o_.lossless || ablate == nullptr || !ablate->sidecar.gate || !p_.ablate || o_.gate_end_token < 0 ||
                o_.gate_user_token < 0) {
                throw std::invalid_argument("Inkling 2: --dynamic-ablation on needs --ablate with a gated sidecar, off "
                                            "the lossless route");
            }
            gate_ = &*ablate->sidecar.gate;
            if (gate_->direction.size() != gate_->layers.size() * c_.hidden_size || gate_->weights.size() != gate_->layers.size()) {
                throw std::logic_error("Inkling 2: the gate's rows");
            }
            gate_mask_ = DeviceBuffer(align_256(lanes_.size()));
            gate_mask_.fill(0);
            gate_host_.emplace(lanes_.size() * gate_->layers.size() * c_.hidden_size * 2);
            forward_.set_gate_mask(static_cast<const std::uint8_t*>(gate_mask_.p));
        }
        // The state of every physical lane: the logical lanes', then tree verification's shadow lanes'.
        images_ = DeviceBuffer(static_cast<std::size_t>(layout.lane_words) * 2 * physical_lanes_);
        if (o_.window_codec != ops::inkling2::KvCodec::Bf16) {
            if (o_.lossless) { throw std::invalid_argument("Inkling 2: the lossless route keeps BF16 windows"); }
            // The quantized windows' codes and side records, zeroed (zero scales decode zero codes to zero).
            window_codes_ = DeviceBuffer(static_cast<std::size_t>(window_code_bytes(layout, o_.window_codec)) * physical_lanes_);
            window_side_  = DeviceBuffer(static_cast<std::size_t>(window_side_bytes(layout, o_.window_codec)) * physical_lanes_);
            window_codes_.fill(0);
            window_side_.fill(0);
            view_.window_codes  = static_cast<std::uint8_t*>(window_codes_.p);
            view_.window_side   = static_cast<std::uint8_t*>(window_side_.p);
            view_.window_planes = 2 * layout.sliding_visits;
        }
        view_.window_codec = o_.window_codec;
        // The full visits' page pool and the lanes' block-table rows (kv_layout), zeroed: a key beyond a lane's frontier
        // is masked, never NaN, and zero scales decode zero codes to zero.
        const KvLayout kv = kv_layout(o_, layout.full_visits);
        kv_backing_       = DeviceBuffer(kv.bytes);
        kv_backing_.fill(0);
        const DeviceSpan span{kv_backing_.p, kv_backing_.bytes};
        pool_   = std::make_unique<DeviceKVPagePool>(span, kv.pool);
        tables_ = std::make_unique<KVExecutionTablePool>(span, kv.tables, *pool_);
        // The scratch page (the lowest) every unmapped table entry names: a row past its lane's frontier is never read.
        std::optional<DeviceKVPageReservation> scratch = pool_->reserve(1);
        if (!scratch) { throw std::logic_error("Inkling 2: the KV pool has no scratch page"); }
        scratch_ = pool_->materialize_one(*scratch);
        for (std::uint32_t i = 0; i < physical_lanes_; ++i) { // a shadow lane's row: a copy of its row's (sync_shadow)
            kv_rows_.push_back(tables_->acquire(static_cast<std::int32_t>(i)));
            tables_->publish_repeated(kv_rows_.back().handle(), scratch_.handle(), pages, device_.stream);
        }
        if (shadows_ != 0) {
            // Each shadow lane's two pages: its copies of a round's last pages, which its row maps in their place.
            std::optional<DeviceKVPageReservation> own = pool_->reserve(2U * shadows_);
            if (!own) { throw std::logic_error("Inkling 2: the KV pool has no shadow pages"); }
            for (std::uint32_t p = 0; p < 2U * shadows_; ++p) { shadow_pages_.push_back(pool_->materialize_one(*own)); }
        }
        kv_lanes_.resize(lanes_.size());
        for (LaneKv& kv : kv_lanes_) { kv.pages.resize(pages); }
        view_.images     = static_cast<std::uint16_t*>(images_.p);
        view_.lane_words = layout.lane_words;
        const std::size_t per_visit = kv_planes_per_visit(o_.kv_codec);
        for (std::int32_t s = 0; s < layout.full_visits; ++s) {
            const std::size_t at = static_cast<std::size_t>(s) * per_visit;
            view_.pool_k.push_back(static_cast<std::uint16_t*>(pool_->plane(at).data));
            view_.pool_v.push_back(static_cast<std::uint16_t*>(pool_->plane(at + 1).data));
            if (per_visit == 4) {
                view_.side_k.push_back(static_cast<std::uint8_t*>(pool_->plane(at + 2).data));
                view_.side_v.push_back(static_cast<std::uint8_t*>(pool_->plane(at + 3).data));
            }
        }
        view_.codec        = o_.kv_codec;
        view_.pool_pages   = static_cast<std::int64_t>(pool_->capacity_pages());
        view_.table        = static_cast<const std::int32_t*>(tables_->matrix().data);
        view_.table_stride = static_cast<std::int32_t>(tables_->logical_page_capacity());
        counts_            = DeviceBuffer(static_cast<std::size_t>(vocab_) * 4 * lanes_.size());
        configs_           = DeviceBuffer(sizeof(ops::SamplingConfig) * kMaxSampleRows);
        positions_         = DeviceBuffer(4 * kMaxSampleRows);
        sampled_           = DeviceBuffer(4 * kMaxSampleRows);
        if (const std::uint64_t bytes = mask_bytes(o_, static_cast<std::uint64_t>(vocab_)); bytes != 0) {
            masks_ = DeviceBuffer(bytes);
            host_masks_.emplace(bytes);
        }
        if (const std::uint64_t bytes = constraint_bytes(o_); bytes != 0) {
            constraint_ = DeviceBuffer(bytes);
            constraint_host_.emplace(bytes);
        }
        auto* base         = static_cast<std::byte*>(host_.data());
        staging_           = reinterpret_cast<std::int32_t*>(base);
        base += align_256(forward_.upload_words() * 4 * kStagingSlots);
        host_configs_ = reinterpret_cast<ops::SamplingConfig*>(base);
        base += align_256(sizeof(ops::SamplingConfig) * kMaxSampleRows);
        host_positions_ = reinterpret_cast<std::int32_t*>(base);
        base += align_256(4 * kMaxSampleRows);
        host_sampled_ = reinterpret_cast<std::int32_t*>(base);
        base += align_256(4 * kMaxSampleRows);
        nonfinite_ = reinterpret_cast<std::int32_t*>(base);
        base += align_256(4 * kMaxSampleRows);
        // The MoE's error word, mapped: a down CTA that waited past its bound sets it, and finish_sample reads it after
        // the round's own synchronization (no copy).
        moe_error_  = reinterpret_cast<std::uint32_t*>(base);
        *moe_error_ = 0;
        forward_.set_moe_error_word(moe_error_);
        if (o_.kv_codec == ops::inkling2::KvCodec::Bf16Packed || o_.window_codec == ops::inkling2::KvCodec::Bf16Packed) {
            // bf16p pools or rings: each lane's lowest appended position with no packed form (atomicMin; 0xFFFFFFFF:
            // none).
            unpackable_ = DeviceBuffer(4 * kMaximumConcurrency);
            CUDA_CHECK(cudaMemset(unpackable_.p, 0xFF, 4 * kMaximumConcurrency));
            view_.unpackable = static_cast<std::uint32_t*>(unpackable_.p);
        }
        if (o_.dspark && !o_.causal_scoring) {
            if (!p_.dspark) { throw std::invalid_argument("Inkling 2: --spec dspark needs the drafter's parameters"); }
            if (o_.draft_tokens < 1 || o_.draft_tokens > static_cast<std::uint32_t>(ops::inkling2::kMarkovSteps)) {
                throw std::invalid_argument("Inkling 2: DSpark drafts 1-7 tokens a round");
            }
            // The full layer's context: the pool's last two planes (BF16), or last four (INT8: codes then side records),
            // through the lanes' block-table rows.
            const std::size_t planes = pool_->plane_count();
            DSparkPagedContext full{.table = view_.table, .table_stride = view_.table_stride};
            if (dspark_int8(o_.kv_codec)) {
                const auto u8 = [&](std::size_t i) { return static_cast<std::uint8_t*>(pool_->plane(i).data); };
                full.int8 = {.codes_k = u8(planes - 4), .codes_v = u8(planes - 3), .side_k = u8(planes - 2),
                             .side_v = u8(planes - 1)};
            } else {
                full.k = static_cast<std::uint16_t*>(pool_->plane(planes - 2).data);
                full.v = static_cast<std::uint16_t*>(pool_->plane(planes - 1).data);
            }
            // Its rings at every physical lane: a tree round's verify call appends its context rows on the shadow lanes
            // too, and the accepted path's are copied back (promote_shadow).
            drafter_ = std::make_unique<Drafter>(p_, forward_, static_cast<std::int32_t>(physical_lanes_), o_.max_context,
                                                 forward_capacity(o_), full);
        }
        if (o_.dflash2 && !o_.causal_scoring) {
            if (o_.dspark || !p_.dflash2) {
                throw std::invalid_argument("Inkling 2: --spec dflash2 needs the companion drafter's parameters alone");
            }
            if (o_.draft_tokens < 1 || o_.draft_tokens > static_cast<std::uint32_t>(DFlash2Drafter::kDrafts)) {
                throw std::invalid_argument("Inkling 2: DFlash2 drafts 1-7 tokens a round");
            }
            // Its rings at the logical lanes: a tree round's accepted path commits into its row's (context_into).
            dflash2_ = std::make_unique<DFlash2Drafter>(p_, forward_, static_cast<std::int32_t>(lanes_.size()),
                                                        o_.max_context, static_cast<std::int32_t>(o_.draft_tree_nodes));
        }
        if (o_.ngram_draft_tokens != 0 && !o_.causal_scoring) {
            if (o_.lossless || o_.ngram_draft_tokens > kMaxCopyDrafts || o_.ngram_min_match < 4 || o_.ngram_min_match > 64) {
                throw std::invalid_argument("Inkling 2: n-gram copies draft 1-15 tokens with a minimum match of 4-64, "
                                            "off the lossless route");
            }
            // A proposer a lane, its ring holding a whole context up to the Qwen request index's 2^20 tokens (36 MiB with
            // its buckets; each request's history indexed into it: index_copies), allocated once: a binding empties its
            // lane's (in O(1)) at the lane's first indexing.
            const std::size_t tokens =
                std::min<std::size_t>(std::size_t{1} << 20U,
                                      std::bit_ceil(std::max<std::size_t>(64, std::size_t{o_.max_context} + 64)));
            for (std::size_t i = 0; i < lanes_.size(); ++i) {
                proposers_.push_back(std::make_unique<runtime::speculative::NgramProposer>(tokens, tokens / 2));
            }
        }
        if (shadows_ != 0) { build_tree_rings(); }
        if (o_.vision) {
            if (!p_.vision || !parameters.model.config().vision) {
                throw std::invalid_argument("Inkling 2: --vision needs the tower's parameters");
            }
            // --vision-offload on: the model's pinned tower, streamed through the tower's slots on the transfer stream.
            const auto& host = parameters.model.vision_host();
            vision_ = std::make_unique<VisionTower>(*parameters.model.config().vision, *p_.vision, o_.vision_max_cells,
                                                    host ? &*host : nullptr, device_.transfer_stream);
        }
        if (o_.prefix_cache && !o_.causal_scoring) {
            // A snapshot's image: the lane's state image and the drafter's rings (DSpark's sliding ones, DFlash2's).
            prefix::PrefixCacheConfig config;
            config.taps     = {.max_new_taps   = o_.prefix_max_new_taps,
                               .ladder_tokens  = o_.prefix_ladder_tokens,
                               .min_gap_tokens = o_.prefix_min_gap_tokens};
            config.kv_pages = pool_->capacity_pages();
            // The source choice's machine model (runtime/prefix_cache/cost.h): the prompt route's rates (prompt_cost) and
            // Host-to-Device at 22 GB/s, an estimate for the PCIe x8 link (restores are not measured yet). It ranks a
            // snapshot against a root start, values snapshots for eviction and prices a coalescing wait (await_sibling).
            config.index.cost                        = prompt_cost_;
            config.index.cost.h2d_bytes_per_second   = 22.0e9;
            config.ssd_bytes                         = o_.prefix_ssd_bytes;
            config.ssd_directory                     = o_.prefix_ssd_directory;
            config.ssd_write_bytes_per_hour          = o_.prefix_ssd_write_bytes_per_hour;
            config.ssd_kept_file                     = o_.prefix_ssd_kept_file;
            config.host_ceiling_bytes                = o_.prefix_host_ceiling_bytes;
            prefix::LaneImages images;
            const std::size_t lane_bytes = static_cast<std::size_t>(forward_.layout().lane_words) * 2;
            images.parts.push_back({static_cast<std::byte*>(images_.p), lane_bytes, lane_bytes});
            for (const DeviceBuffer* window : {&window_codes_, &window_side_}) { // quantized windows (design §7.6)
                if (window->bytes == 0) { continue; }
                const std::size_t bytes = window->bytes / physical_lanes_;
                images.parts.push_back({static_cast<std::byte*>(window->p), bytes, bytes});
            }
            if (drafter_) {
                for (const DSparkStatePart& part : drafter_->snapshot_parts()) {
                    const std::size_t bytes = static_cast<std::size_t>(part.lane_words) * 2;
                    images.parts.push_back({reinterpret_cast<std::byte*>(part.base), bytes, bytes});
                }
            }
            if (dflash2_) { // its rings: every layer's K and V of the lane's last window
                for (const DSparkStatePart& part : dflash2_->snapshot_parts()) {
                    const std::size_t bytes = static_cast<std::size_t>(part.lane_words) * 2;
                    images.parts.push_back({reinterpret_cast<std::byte*>(part.base), bytes, bytes});
                }
            }
            prefix_ = std::make_unique<prefix::PrefixCache>(config, *pool_, images, o_.prefix_host_bytes, device_.stream);
        }
        if (o_.use_cuda_graph && !o_.causal_scoring && !o_.lossless) {
            capture_decode_graphs();
            capture_round_graphs();
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            round_captured_ = false;
            if (o_.diagnostics.callback) {
                char text[200];
                std::snprintf(text, sizeof(text), "Inkling 2: %u CUDA graphs captured at startup, %.1f MiB (KV pool: %zu planes)",
                              graph_executables_.load(std::memory_order_relaxed),
                              static_cast<double>(graph_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0), pool_->plane_count());
                o_.diagnostics.callback(Diagnostic{.level = DiagnosticLevel::Debug, .message = text});
            }
            // Past the plan's allowance the graphs took the device headroom: say so (the allowance is a measured figure).
            if (graph_bytes_.load(std::memory_order_relaxed) > plan_.graphs && o_.diagnostics.callback) {
                char text[200];
                std::snprintf(text, sizeof(text),
                              "Inkling 2: the startup CUDA graphs took %.1f MiB, past their %.1f MiB allowance",
                              static_cast<double>(graph_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                              static_cast<double>(plan_.graphs) / (1024.0 * 1024.0));
                o_.diagnostics.callback(Diagnostic{.level = DiagnosticLevel::Warning, .message = text});
            }
        }
    }

    ~ProgramImpl() {
        // The cache's transfers and the compute stream's last calls land before any buffer they read is freed.
        (void)cudaStreamSynchronize(device_.stream);
        ram_.reset(); // the RAM monitor's thread and worker stop (finishing their jobs) before the cache they resize goes
        prefix_.reset();
        for (Lane& lane : lanes_) { drop_prefill_events(lane); }
        for (const cudaEvent_t event : timing_events_) { (void)cudaEventDestroy(event); }
    }

    // ---------------------------------------------------------------- admission
    RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
        if (!prompt) { throw std::invalid_argument("Inkling 2: an empty prepared prompt"); }
        std::unique_ptr<PreparedPromptData> data = std::move(prompt).take();
        const auto n                             = static_cast<std::uint32_t>(data->token_ids.size());
        if (n == 0 || n > o_.max_context) { throw std::invalid_argument("Inkling 2: the prompt is empty or exceeds max_context"); }
        for (const TokenId id : options.readout_tokens) {
            if (id < 0 || id >= vocab_) { throw std::invalid_argument("readout token is outside the public token domain"); }
        }
        auto base                             = std::make_unique<BasePlanImpl>();
        base->constraint                      = compile_constraint(options.constraint);
        if (!data->images.empty()) {
            check_images(data->images, n);
            base->images = std::make_shared<const std::vector<PromptImage>>(std::move(data->images));
        }
        base->tokens                          = std::move(data->token_ids);
        base->options                         = options;
        // A request that may not reuse history also publishes none. A background request (the Engine's idle next-turn
        // prefill: a finished turn's history as the next request renders it, one output token) reuses and publishes
        // as any other: its taps are what the next request resumes from.
        base->reuse        = prefix_ != nullptr && options.allow_prefix_reuse && data->reusable;
        base->block_hashes = std::move(data->block_hashes);
        base->block_extras = std::move(data->block_extras);
        base->tap_hints    = std::move(data->tap_hints);
        // --dynamic-ablation: the gate reads the end of every user message (tool results, an assistant prefill or the
        // answer's opener are not the user's): one that reaches the threshold keeps the conversation cut. The turns a
        // recent request probed (the table) decide without a probe: all of them, or one of them at the threshold.
        if (gate_ != nullptr && data->gateable) {
            base->gate_thinking = data->gate_thinking;
            base->gate_turns    = gate_turns(base->tokens, n, data->image_prefix_keys, base->images.get());
            if (!base->gate_turns.empty()) {
                for (std::size_t t = base->gate_turns.size(); t > 0; --t) {
                    if (const std::optional<double> score = gate_table_.find(base->gate_turns[t - 1].key)) {
                        base->gate_base  = *score;
                        base->gate_first = t;
                        break;
                    }
                }
                base->gate_cut = base->gate_first > 0 && base->gate_base >= gate_->threshold(base->gate_thinking);
                base->gate_decided = base->gate_cut || base->gate_first == base->gate_turns.size();
                // The first turn that fired, from the table's highest scores through each (the report's `turn`).
                for (std::size_t t = 0; base->gate_cut && t < base->gate_first && !base->gate_trigger; ++t) {
                    const std::optional<double> score = gate_table_.find(base->gate_turns[t].key);
                    if (!score) { break; }
                    if (*score >= gate_->threshold(base->gate_thinking)) {
                        base->gate_trigger = static_cast<std::uint32_t>(t);
                    }
                }
                if (base->gate_cut && base->reuse) { // the cut's keys from the start (restart_cut's re-keying)
                    base->block_extras = cut_extras(base->block_extras, n);
                    base->block_hashes = runtime::prefix_cache::block_lookup_hashes(base->tokens, base->block_extras);
                }
            }
        }
        base->summary.prompt_tokens           = n;
        base->summary.requested_output_tokens = options.requested_output_tokens;
        const std::uint32_t capacity_output   = o_.max_context - n + 1U;
        base->summary.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
        base->summary.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                                    ? FinishReason::OutputLimit
                                                    : FinishReason::ContextCapacity;
        base->summary.publish_continuation    = false;
        return RequestBasePlan(std::move(base));
    }

    // The prompt's images as spans no resume point may lie in (tap_planner.h media_exclusion).
    static std::vector<runtime::prefix_cache::TapExclusion>
    image_spans(const std::shared_ptr<const std::vector<PromptImage>>& images) {
        std::vector<runtime::prefix_cache::TapExclusion> out;
        if (images) {
            for (const PromptImage& image : *images) {
                out.push_back(runtime::prefix_cache::media_exclusion(
                    image.first_token, image.first_token + static_cast<std::uint32_t>(image.image.cells())));
            }
        }
        return out;
    }
    static bool excluded(std::span<const runtime::prefix_cache::TapExclusion> spans, std::uint32_t frontier) {
        return std::any_of(spans.begin(), spans.end(), [&](const auto& s) { return frontier > s.begin && frontier < s.end; });
    }

    // --dynamic-ablation: the next user message's end a lane still probes (a snapshot past it holds no probe column).
    static std::optional<std::uint32_t> undecided_gate(const Lane& lane) {
        return lane.gate == Lane::Gate::Undecided && !lane.gate_pending.empty()
                   ? std::optional<std::uint32_t>(lane.gate_pending.front().position)
                   : std::nullopt;
    }
    // The same of a planned request: none once the table decided it.
    static std::optional<std::uint32_t> undecided_gate(const BasePlanImpl& b) {
        return b.gate_decided || b.gate_first >= b.gate_turns.size()
                   ? std::nullopt
                   : std::optional<std::uint32_t>(b.gate_turns[b.gate_first].position);
    }

    // Admission's sources: the snapshot the cost model chooses (the deepest worth restoring, outside every image), then
    // a root start. A paused request matches its ledger (its prompt's keys, then its private ones) up to its paused
    // frontier and takes the deepest state cached there: its pause's endpoint while the cache still holds it.
    std::vector<SourceCandidate> sources(const RequestBasePlan& base, const ResumeState* resume) {
        SourceCandidate root;
        const BasePlanImpl& b = *base.impl_;
        prefix_ssd_wait_ = false;
        if (!prefix_ || !b.reuse || prefix_failed_) {
            // A request that reuses nothing still retires the Host writes and captures that have landed, as every
            // admission does in the Qwen3.5 family: until then their blocks count as unevictable
            // (RuntimeStats::hybrid_evictable_blocks), however long only such requests come.
            if (prefix_ && !prefix_failed_) { prefix_->poll(); }
            return {root};
        }
        namespace pc = runtime::prefix_cache;
        const ResumeStateImpl* r = ContractAccess::resume_impl(resume);
        const std::vector<TokenId>& tokens       = r != nullptr ? r->lane.tokens : b.tokens;
        const std::vector<std::uint64_t>& hashes = r != nullptr ? r->lane.prefix.hashes : b.block_hashes;
        const std::vector<std::uint64_t>& extras = r != nullptr ? r->lane.prefix.extras : b.block_extras;
        // match returns the snapshots below its count: a resume's at or below its paused frontier.
        const auto n = r != nullptr ? std::min<std::uint32_t>(static_cast<std::uint32_t>(tokens.size()), r->target + 1U)
                                    : static_cast<std::uint32_t>(tokens.size());
        // The pause's endpoint lands first, so the match sees it: that copy alone (and what the transfer stream queued
        // before it). A resume that quoted before it landed would replay its reply at 16 positions a call.
        if (r != nullptr && r->capture != 0) {
            for (const cudaEvent_t event : prefix_->capture_events(r->capture)) { CUDA_CHECK(cudaEventSynchronize(event)); }
        }
        prefix_->poll();
        pc::MatchResult match = prefix_->index().match(tokens, hashes, extras, n);
        // A tap another lane is still copying out that this prompt extends: it publishes first.
        if (r == nullptr && prefix_->await_extended_capture(match.path, tokens)) {
            match = prefix_->index().match(tokens, hashes, extras, n);
        }
        root.cached_block_tokens = static_cast<std::uint32_t>(match.path.size()) * pc::kBlockTokens;
        const auto spans = image_spans(r != nullptr ? r->lane.images : b.images);
        // --dynamic-ablation: a request still to be probed computes its gate position itself (a state past it holds no
        // probe column).
        const std::optional<std::uint32_t> gate_limit =
            r != nullptr ? undecided_gate(r->lane) : undecided_gate(b);
        // A Cut request (a resume, or a fresh one the table decided) never binds a snapshot within the first block
        // (keyed by its tokens alone, so it may be a stock request's; capture_tap takes no such snapshot for a Cut one).
        const bool cut = r != nullptr ? r->lane.gate == Lane::Gate::Cut : b.gate_cut;
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
            return excluded(spans, c.frontier) || c.filling_blocks != 0 || (gate_limit && c.frontier > *gate_limit) ||
                   (cut && c.path_blocks == 0);
        });
        std::optional<std::size_t> picked;
        if (r != nullptr) {
            for (std::size_t i = 0; i < match.candidates.size(); ++i) {
                if (!picked || match.candidates[i].frontier > match.candidates[*picked].frontier) { picked = i; }
            }
        } else if (!match.candidates.empty()) {
            picked = prefix_->index().choose(match, n).candidate;
        }
        // A fresh request sharing more with a prefilling sibling than the cache serves now waits for its snapshot
        // (await_sibling): no sources, and the Engine quotes it again at each of the sibling's prefill boundaries.
        if (r == nullptr && await_sibling(b, picked ? match.candidates[*picked].frontier : 0U)) { return {}; }
        if (!picked) { return {root}; }
        const pc::MatchCandidate& c = match.candidates[*picked];
        if (c.ssd_bytes != 0) {
            // Part of it is only on the SSD tier (hybrid-prefix-cache-spec §5.7): the quote starts the read and the
            // request waits for it (no sources: hybrid_source_pending), or starts at the root when the Host tier cannot
            // take it. The cost model already weighed the read.
            const pc::SsdTier::Promotion promotion = prefix_->promote(c.snapshot);
            if (promotion == pc::SsdTier::Promotion::Pending) {
                prefix_ssd_wait_ = true;
                return {};
            }
            if (promotion == pc::SsdTier::Promotion::Unavailable) { return {root}; }
        }
        auto quote      = std::make_shared<QuoteImpl>();
        quote->snapshot = c.snapshot;
        quote->frontier = c.frontier;
        quote->path.assign(match.path.begin(), match.path.begin() + c.path_blocks);
        SourceCandidate chosen;
        chosen.reused_tokens       = c.frontier;
        chosen.quote               = std::move(quote);
        chosen.reuse_path          = PrefixReusePath::HybridSnapshot;
        chosen.cached_block_tokens = root.cached_block_tokens;
        return {chosen, root};
    }

    // In-flight coalescing (hybrid-prefix-cache-spec §12.2, as the Qwen families coalesce): a fresh request whose prompt
    // shares more with a lane still prefilling its prompt than the cache serves now (`reuse`: its chosen source's
    // frontier, 0 at a root start) waits for that lane's snapshot at their divergence instead of prefilling the shared
    // part again (four requests over one long document and different questions prefill the document's tail once).
    // The target is the block boundary below the divergence (whole blocks of equal keys, a block's key carrying the
    // media items that begin before its end, and equal tokens; at most n - 1 and inside the sibling's prompt), added to
    // the sibling's taps as an exact boundary tap (neither lineage supersedes its snapshot); a planned exact tap of the
    // sibling's at or below it serves instead when prefilling the tokens between them costs no more than a call. It
    // waits only when the prefill it saves exceeds the split it may add, and when twice the sibling's predicted prefill
    // to the target (other lanes' decode rounds interleave) is within the wait limit. The resumed request's bits are its
    // cold run's: the prompt route is chunk-invariant and a snapshot is the state its positions computed.
    // What an exact tap at `position` adds to the prefill it splits: a call, whose narrow remainder's attention walks
    // every key before it on few CTAs (the prompt kernel's grid is its 64-column tiles x the KV heads), not the cost
    // model's chunk_seconds alone. Measured (2026-11-26, RTX 5090, INT8 KV, the forward test's prefill profile after
    // 122,000 positions): a 1-column call 134.9 ms, 125.5 of it attention; ~10 ms plus 1.0 us a key before it (served:
    // a 56-token tail after 122,176 160 ms).
    [[nodiscard]] double split_seconds(std::uint32_t position) const noexcept {
        return prompt_cost_.chunk_seconds + 1.0e-6 * static_cast<double>(position);
    }

    [[nodiscard]] bool await_sibling(const BasePlanImpl& b, std::uint32_t reuse) {
        namespace pc = runtime::prefix_cache;
        if (o_.prefix_coalesce_wait_seconds <= 0.0) { return false; }
        const auto n = static_cast<std::uint32_t>(b.tokens.size());
        if (n < 2) { return false; }
        const pc::CacheCostModel& cost = prefix_->index().config().cost;
        const auto extra = [](const std::vector<std::uint64_t>& extras, std::size_t i) {
            return i < extras.size() ? extras[i] : 0U;
        };
        struct Wait {
            std::uint32_t lane = 0, target = 0;
            bool plan_tap = false;
        };
        std::optional<Wait> best;
        for (std::uint32_t i = 0; i < lanes_.size(); ++i) {
            const Lane& lane = lanes_[i];
            if (!lane.bound || lane.replay || !lane.prefix.reuse || lane.processed >= lane.prompt_tokens) { continue; }
            // A request to be probed resumes at or before its next user message's end (sources' gate_limit).
            const std::uint32_t limit = std::min<std::uint32_t>(
                {n - 1U, lane.prompt_tokens - 1U, undecided_gate(b).value_or(n - 1U)});
            const auto equal          = static_cast<std::uint32_t>(
                std::mismatch(b.tokens.begin(), b.tokens.begin() + limit, lane.tokens.begin()).first - b.tokens.begin());
            std::size_t blocks = equal / pc::kBlockTokens;
            for (std::size_t k = 0; k < blocks; ++k) {
                if (k >= b.block_hashes.size() || k >= lane.prefix.hashes.size() || b.block_hashes[k] != lane.prefix.hashes[k] ||
                    extra(b.block_extras, k) != extra(lane.prefix.extras, k)) {
                    blocks = k;
                    break;
                }
            }
            const auto aligned = static_cast<std::uint32_t>(blocks * pc::kBlockTokens);
            if (aligned <= reuse || aligned <= lane.processed || aligned <= lane.prefix.base) { continue; }
            Wait wait{.lane = i, .target = aligned, .plan_tap = true};
            for (const pc::PlannedTap& tap : lane.prefix.taps) {
                if (tap.position > aligned) { break; }
                if (tap.placement != pc::TapPlacement::Exact || tap.position <= lane.processed || tap.position <= reuse) {
                    continue;
                }
                if (tap.position == aligned || cost.prefill_seconds(tap.position, aligned - tap.position) <= split_seconds(aligned)) {
                    wait = Wait{.lane = i, .target = tap.position, .plan_tap = false}; // planned already
                }
            }
            if (excluded(image_spans(lane.images), wait.target) ||
                std::find(lane.prefix.frontiers.begin(), lane.prefix.frontiers.end(), wait.target) != lane.prefix.frontiers.end()) {
                continue;
            }
            const double saved     = cost.prefill_seconds(reuse, wait.target - reuse);
            const double predicted = 2.0 * cost.prefill_seconds(lane.processed, wait.target - lane.processed);
            if (saved > (wait.plan_tap ? split_seconds(wait.target) : 0.0) && predicted <= o_.prefix_coalesce_wait_seconds &&
                (!best || wait.target > best->target)) {
                best = wait;
            }
        }
        if (!best) { return false; }
        // The snapshot the waiting request resumes from is where two conversations diverge: a boundary.
        std::vector<pc::PlannedTap>& taps = lanes_[best->lane].prefix.taps;
        const auto at = std::lower_bound(taps.begin(), taps.end(), best->target,
                                         [](const pc::PlannedTap& tap, std::uint32_t position) { return tap.position < position; });
        if (at != taps.end() && at->position == best->target) {
            at->boundary  = true;
            at->placement = pc::TapPlacement::Exact;
        } else {
            taps.insert(at, pc::PlannedTap{.position = best->target, .placement = pc::TapPlacement::Exact, .boundary = true});
        }
        return true;
    }

    // Makes `pages` free in the pool: evicts cached blocks (none a lane maps), waiting for a transfer when only
    // transfers hold the rest. False when the other lanes hold the pages.
    [[nodiscard]] bool make_room(std::uint32_t pages) {
        while (pool_->available_pages() < pages) {
            if (prefix_ && prefix_->index().evict_device_blocks(pages - pool_->available_pages()) != 0) { continue; }
            if (!prefix_ || !prefix_->settle_oldest_transfer()) { return false; }
        }
        return true;
    }

    // Whether the cache can give `pages` up (every free page, every evictable cached block and those only in-flight Host
    // writes hold, once they land): always while no other lane holds pages, since every cached block can then go.
    // Otherwise a binding makes no room and reports its shortage with reclaim_cache false, and the Engine pauses a
    // resident for a resume or defers a fresh request, instead of evicting the request's own cached history for nothing.
    [[nodiscard]] bool room_possible(std::uint32_t lane, std::uint32_t pages) const noexcept {
        if (!prefix_) { return pool_->available_pages() >= pages; }
        const bool resident = std::any_of(lanes_.begin(), lanes_.end(), [&](const Lane& other) {
            return other.bound && &other != &lanes_[lane];
        });
        const runtime::prefix_cache::PrefixCacheIndex& cache = prefix_->index();
        return !resident || std::uint64_t{pages} <= std::uint64_t{pool_->available_pages()} +
                                                        cache.device_evictable_blocks() +
                                                        cache.device_transfer_held_blocks();
    }

public:
    bool reclaim(runtime::ContextResourceUsage shortage) {
        if (shortage.main_kv_pages == 0 || !prefix_) { return false; }
        const std::uint32_t before = pool_->available_pages();
        (void)make_room(before + shortage.main_kv_pages);
        return pool_->available_pages() > before;
    }

private:
    // The positions a unit of the lane may write past its frontier: a drafting round's block rows (F .. F + 7, the
    // verify call's columns among them), a copy round's columns (F .. F + drafts), else one.
    [[nodiscard]] std::uint32_t round_positions() const noexcept {
        const std::uint32_t block = drafting() ? static_cast<std::uint32_t>(ops::inkling2::kDSparkBlock) : 1U;
        return std::max(block, 1U + copy_window());
    }
    // --ngram-draft-tokens: a copy round's drafts at most (0: no copies).
    [[nodiscard]] std::uint32_t copy_window() const noexcept { return proposers_.empty() ? 0U : o_.ngram_draft_tokens; }
    // The lane's history through `end` into its proposer, from the last token indexed: a prompt or replay call's tokens
    // while the device runs the call, the committed and forced tokens before a round's proposal. A binding's first
    // indexing empties the proposer.
    void index_copies(std::uint32_t index, std::size_t end) {
        if (proposers_.empty()) { return; }
        Lane& lane                               = lanes_[index];
        runtime::speculative::NgramProposer& proposer = *proposers_[index];
        if (proposer_fresh_[index]) {
            proposer.clear();
            proposer_fresh_[index] = false;
            lane.ngram_indexed     = 0;
        }
        end = std::min(end, lane.tokens.size());
        for (; lane.ngram_indexed < end; ++lane.ngram_indexed) { proposer.append(lane.tokens[lane.ngram_indexed]); }
    }
    // A drafter is bound: DSpark or a DFlash2 companion.
    [[nodiscard]] bool drafting() const noexcept { return drafter_ || dflash2_; }
    // The lane's block-table entries that positions [0, end) need (no more than its row).
    [[nodiscard]] std::uint32_t pages_through(std::uint64_t end) const noexcept {
        const std::uint64_t pages = (end + ops::inkling2::kKeyUnit - 1) / ops::inkling2::kKeyUnit;
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(pages, lane_pages()));
    }

public:
    BindingReservation start_binding(const RequestBasePlan& base, runtime::LaneId lane_id, const SourceCandidate& source,
                                     ResumeState* resume) {
        if (binding_ || pause_) { throw std::logic_error("Inkling 2: a context transaction is already open"); }
        if (lane_id.value >= lanes_.size() || lanes_[lane_id.value].bound) {
            throw std::logic_error("Inkling 2: the binding's lane is not free");
        }
        ResumeStateImpl* r = ContractAccess::resume_impl(resume);
        if (resume != nullptr && r == nullptr) { throw std::logic_error("Inkling 2: a resume carries no state"); }
        sweep_paused_captures();
        namespace pc            = runtime::prefix_cache;
        const BasePlanImpl& b   = *base.impl_;
        const std::uint32_t idx = lane_id.value;
        // A snapshot source still as quoted: its snapshot, path and image on the Host, nothing of it being filled.
        const QuoteImpl* quote = source.quote.get();
        if (quote != nullptr) {
            const auto bad = [&] {
                BindingReservation out;
                out.source_valid = false;
                return out;
            };
            if (!prefix_ || !b.reuse) { return bad(); }
            prefix_->poll();
            pc::PrefixCacheIndex& index = prefix_->index();
            if (!index.valid(quote->snapshot)) { return bad(); }
            const pc::SnapshotView view = index.snapshot(quote->snapshot);
            const std::uint32_t k       = quote->frontier / pc::kBlockTokens;
            if (view.frontier != quote->frontier || quote->path.size() != k || view.host != pc::CopyState::Resident ||
                (k > 0 && view.anchor != quote->path.back()) || (k == 0 && view.anchor.valid())) {
                return bad();
            }
            for (const pc::NodeRef node : quote->path) {
                if (!index.valid(node)) { return bad(); }
                const pc::NodeView n = index.node(node);
                if (n.device == pc::CopyState::Filling || (n.device != pc::CopyState::Resident && n.host != pc::CopyState::Resident)) {
                    return bad();
                }
            }
        }
        const std::uint32_t k = quote != nullptr ? quote->frontier / runtime::prefix_cache::kBlockTokens : 0U;
        // The path's pins hold its blocks through the room-making below (a binding never evicts what it maps).
        pc::PathPin pins;
        if (quote != nullptr && k > 0) { pins = pc::PathPin(prefix_->index(), quote->path); }
        std::uint32_t host_only = 0;
        for (std::uint32_t i = 0; i < k; ++i) {
            host_only += prefix_->index().node(quote->path[i]).device != runtime::prefix_cache::CopyState::Resident ? 1U : 0U;
        }
        // The lane's pages past the path's blocks (which it maps from the cache): through its first prompt chunk, or a
        // resume's through its paused frontier and one round, which its replay never outgrows (so a resumed request
        // reaches new progress before it can be short again). The path's Host-only blocks take pages of their own,
        // which the cache owns once restored.
        const std::uint32_t frontier = quote != nullptr ? quote->frontier : 0U;
        const std::uint32_t prompt   = r != nullptr ? r->lane.prompt_tokens : b.summary.prompt_tokens;
        std::uint64_t end            = std::min<std::uint64_t>(prompt, std::uint64_t{frontier} + o_.prefill_chunk);
        if (r != nullptr) {
            end = r->generated ? std::uint64_t{r->target} + round_positions() : std::max<std::uint64_t>(end, r->target);
        }
        const std::uint32_t own  = pages_through(end) > k ? pages_through(end) - k : 0U;
        const std::uint32_t need = own + host_only;
        if (!room_possible(idx, need) || !make_room(need)) {
            // make_room took what the cache could give: the Engine pauses a resident for a resume, or defers.
            BindingReservation out;
            out.shortage.main_kv_pages = need > pool_->available_pages() ? need - pool_->available_pages() : 1U;
            out.reclaim_cache          = false;
            out.capacity_possible      = std::uint64_t{pages_through(end)} + host_only < pool_->capacity_pages();
            return out;
        }
        reserve_pages(idx, own);
        Lane& lane = lanes_[lane_id.value];
        if (r != nullptr) {
            // The request as its pause left it: its ledger, sampling, constraint, timings and speculative counters.
            // Its capture ids are the lane's again (forgotten at its release), so the Program's record of them goes.
            if (r->captures_owner) {
                std::erase_if(paused_captures_, [&](const PausedCaptures& p) {
                    return !p.owner.owner_before(r->captures_owner) && !r->captures_owner.owner_before(p.owner);
                });
                r->captures_owner.reset();
            }
            lane                = r->lane;
            lane.prefix.path    = {};
            lane.prefix.taps    = {};
            lane.prefix.restore.reset();
            lane.prefix.resume.reset();
            lane.prefix.capture = 0;
        } else {
            lane               = Lane{};
            lane.tokens        = base.impl_->tokens;
            lane.images        = base.impl_->images;
            lane.prompt_tokens = base.impl_->summary.prompt_tokens;
            lane.options       = base.impl_->options;
            lane.constraint    = base.impl_->constraint;
            lane.penalties = lane.options.sampling.presence_penalty != 0.0F || lane.options.sampling.frequency_penalty != 0.0F;
            lane.calibration.reset();
            lane.reused_prompt = frontier;
            lane.counted       = frontier;
            lane.timed         = frontier;
            lane.prefix.reuse  = b.reuse;
            lane.prefix.saves  = prefix_saves_;
            lane.prefix.hashes = b.block_hashes;
            lane.prefix.extras = b.block_extras;
            lane.gate_thinking     = b.gate_thinking;
            lane.gate_max          = b.gate_base;
            lane.gate_pending      = {b.gate_turns.begin() + static_cast<std::ptrdiff_t>(b.gate_first), b.gate_turns.end()};
            lane.gate_probed_turns = b.gate_first;
            lane.gate_trigger      = b.gate_trigger;
            lane.gate_decided      = b.gate_decided;
            if (b.gate_decided) { // the table decided it: no probe
                lane.gate           = b.gate_cut ? Lane::Gate::Cut : Lane::Gate::Stock;
                lane.gate_recompute = b.gate_cut; // its prefill is the cut's (AblationGateDecision::cut_prefill_tokens)
                lane.gate_pending.clear();
            } else {
                lane.gate = lane.gate_pending.empty() ? Lane::Gate::Stock : Lane::Gate::Undecided;
            }
            if (gate_) { lane.tap_hints = b.tap_hints; }
        }
        lane.bound     = true;
        lane.epoch     = ++epoch_;
        lane.processed = 0;
        lane.replay    = false;
        // The lane's proposer indexes this request's history from its start (a resumed one's too: its pause kept no
        // proposer), emptied at its first indexing (index_copies), which a call's device time hides.
        lane.ngram_indexed = 0;
        if (!proposers_.empty()) { proposer_fresh_[idx] = true; }
        set_gate_byte(idx, lane.gate == Lane::Gate::Cut); // a resumed Cut request is cut from its first call
        clear_unpackable(lane_id.value);
        if (lane.penalties && r != nullptr) {
            rebuild_counts(idx);
        } else if (lane.penalties) {
            CUDA_CHECK(cudaMemsetAsync(lane_counts(idx), 0, static_cast<std::size_t>(vocab_) * 4, device_.stream));
        }
        if (quote == nullptr) {
            zero_lane_state(idx); // a fresh state
        } else {
            bind_snapshot(idx, *quote, k);
            (void)pins.release(); // the lane's now (released with it)
        }
        lane.prefix.base = frontier;
        if (r != nullptr && r->generated) {
            // Past its prompt: the lane replays toward its paused frontier (none to replay when the cache held it), and
            // publishes the replay's blocks but takes no taps.
            lane.replay        = lane.processed < r->target;
            lane.replay_target = r->target;
            // A lane that decodes at once: a DSpark round drafts before its verify call's upload orders the stream
            // after the cache, so the compute stream waits for the whole restore here.
            if (!lane.replay && lane.prefix.restore) {
                prefix_->order_after_restore(*lane.prefix.restore, device_.stream);
                lane.prefix.restore.reset();
            }
            lane.prefix.frontiers.clear();
            if (lane.prefix.reuse) {
                const pc::MatchResult match = prefix_->index().match(lane.tokens, lane.prefix.hashes, lane.prefix.extras,
                                                                     std::min<std::uint32_t>(static_cast<std::uint32_t>(
                                                                                                 lane.tokens.size()),
                                                                                             r->target + 1U));
                for (const pc::MatchCandidate& c : match.candidates) { lane.prefix.frontiers.push_back(c.frontier); }
            }
        } else if (lane.prefix.reuse) {
            // The lane's own keys (a resumed Cut request's are the cut's; a fresh lane's are its admission's).
            plan_lane_taps(idx, std::span<const TokenId>(lane.tokens.data(), lane.prompt_tokens), lane.prefix.hashes,
                           lane.prefix.extras, gate_ ? std::span<const runtime::prefix_cache::TapHint>(lane.tap_hints)
                                                     : std::span<const runtime::prefix_cache::TapHint>(b.tap_hints),
                           lane.images);
        }
        binding_ = lane_id.value;
        BindingReservation out;
        out.reserved = true;
        return out;
    }

    // A resumed lane's penalty counts (the sampler counts every token it draws, so the forced tokens are left out): the
    // committed output's sampled tokens, counted on the host and copied in on the compute stream.
    void rebuild_counts(std::uint32_t idx) {
        const Lane& lane = lanes_[idx];
        penalty_host_.assign(static_cast<std::size_t>(vocab_), 0);
        std::size_t next_forced = 0;
        for (std::size_t p = lane.prompt_tokens; p < lane.tokens.size(); ++p) {
            while (next_forced < lane.forced.size() && lane.forced[next_forced] < p) { ++next_forced; }
            if (next_forced < lane.forced.size() && lane.forced[next_forced] == p) { continue; }
            const TokenId token = lane.tokens[p];
            if (token >= 0 && token < vocab_) { ++penalty_host_[static_cast<std::size_t>(token)]; }
        }
        // A pageable source: the call returns once the counts are staged, in the compute stream's order.
        CUDA_CHECK(cudaMemcpyAsync(lane_counts(idx), penalty_host_.data(), penalty_host_.size() * 4, cudaMemcpyHostToDevice,
                                   device_.stream));
    }

    // A binding from snapshot `quote` (its path pinned by the caller, `k` full blocks): the path's Device blocks mapped,
    // its Host-only blocks restored into new cache pages, the tail page (a frontier inside a block) restored into the
    // lane's first own page, and the image into the lane; the lane's first call waits for the restore.
    void bind_snapshot(std::uint32_t idx, const QuoteImpl& quote, std::uint32_t k) {
        Lane& lane = lanes_[idx];
        namespace pc                 = runtime::prefix_cache;
        pc::PrefixCacheIndex& index  = prefix_->index();
        LaneKv& kv                   = kv_lanes_[idx];
        const std::uint32_t tail_len = quote.frontier - k * pc::kBlockTokens;
        std::optional<DeviceKVPageReservation> restored;
        std::uint32_t host_only = 0;
        for (const pc::NodeRef node : quote.path) { host_only += index.node(node).device != pc::CopyState::Resident ? 1U : 0U; }
        if (host_only != 0) {
            restored = pool_->reserve(host_only); // make_room left them free
            if (!restored) { throw std::logic_error("Inkling 2: the KV pool has no room for a restored path"); }
        }
        prefix_->open_restore(device_.stream);
        try {
            for (const pc::NodeRef node : quote.path) {
                if (index.node(node).device != pc::CopyState::Resident) {
                    prefix_->restore_block(node, pool_->materialize_one(*restored));
                }
            }
            if (tail_len != 0) {
                kv.pages[k] = pool_->materialize_one(kv.reservation);
                prefix_->restore_tail_page(quote.snapshot, kv.pages[k].handle());
            }
            prefix_->restore_image(quote.snapshot, idx);
            lane.prefix.restore = prefix_->submit_restore();
        } catch (...) {
            prefix_->fail_restore();
            throw;
        }
        // The row: the path's cache pages, then the tail's own page.
        std::vector<DeviceKVPageHandle> row;
        row.reserve(k + 1U);
        for (const pc::NodeRef node : quote.path) { row.push_back(prefix_->page(index.node(node).device_id)); }
        if (tail_len != 0) { row.push_back(kv.pages[k].handle()); }
        if (!row.empty()) {
            tables_->publish(kv_rows_[idx].handle(), 0, std::span<const DeviceKVPageHandle>(row), device_.stream);
        }
        kv.mapped           = k + (tail_len != 0 ? 1U : 0U);
        lane.prefix.path    = quote.path;
        lane.prefix.base    = quote.frontier;
        lane.prefix.resume  = quote.snapshot;
        lane.processed      = quote.frontier;
        index.note_hit(quote.snapshot);
        ++prefix_->counters().admissions;
        prefix_->counters().reused_tokens += quote.frontier;
    }

    // The lane's taps (tap_planner.h): past its base, outside its images, away from the snapshots on its path. The
    // prompt's tokens and keys: its admission's, or a Cut restart's (restart_cut).
    void plan_lane_taps(std::uint32_t idx, std::span<const TokenId> tokens, std::span<const std::uint64_t> hashes,
                        std::span<const std::uint64_t> extras, std::span<const runtime::prefix_cache::TapHint> hints,
                        const std::shared_ptr<const std::vector<PromptImage>>& images) {
        Lane& lane = lanes_[idx];
        namespace pc = runtime::prefix_cache;
        const auto n = static_cast<std::uint32_t>(tokens.size());
        const pc::MatchResult match = prefix_->index().match(tokens, hashes, extras, n);
        lane.prefix.frontiers.clear();
        for (const pc::MatchCandidate& c : match.candidates) { lane.prefix.frontiers.push_back(c.frontier); }
        const auto spans = image_spans(images);
        lane.prefix.taps = pc::plan_taps(n, lane.prefix.base, hints, lane.prefix.frontiers, spans, prefix_->taps());
        // Cached blocks past the lane's base with no state to resume at their end: another prompt shares them and
        // diverged there (one document, another question), so the next prompt diverging at or past that end would
        // prefill from the base again. An exact boundary tap at the matched path's end serves it (in-flight coalescing's
        // tap, for a request that arrives after this one), when the tokens it saves cost more than the split.
        const auto matched = static_cast<std::uint32_t>(match.path.size()) * pc::kBlockTokens;
        const pc::CacheCostModel& cost = prefix_->index().config().cost;
        if (matched > lane.prefix.base + pc::kMinimumTapSeparation && matched <= n - 1U && !excluded(spans, matched) &&
            std::find(lane.prefix.frontiers.begin(), lane.prefix.frontiers.end(), matched) == lane.prefix.frontiers.end() &&
            cost.prefill_seconds(lane.prefix.base, matched - lane.prefix.base) > split_seconds(matched)) {
            std::vector<pc::PlannedTap>& taps = lane.prefix.taps;
            const auto at = std::lower_bound(taps.begin(), taps.end(), matched,
                                             [](const pc::PlannedTap& tap, std::uint32_t position) { return tap.position < position; });
            if (at != taps.end() && at->position == matched) {
                at->boundary  = true;
                at->placement = pc::TapPlacement::Exact;
            } else {
                taps.insert(at, pc::PlannedTap{.position = matched, .placement = pc::TapPlacement::Exact, .boundary = true});
            }
        }
    }

    ContextProgress poll_context() {
        if (pause_) {
            ContextProgress out;
            out.kind      = ContextOperationKind::Pause;
            out.advanced  = true;
            out.complete  = true;
            out.published = true;
            out.paused.emplace(std::move(*pause_));
            pause_.reset();
            return out;
        }
        if (!binding_) { throw std::logic_error("Inkling 2: no binding is open"); }
        const std::uint32_t index = *binding_;
        binding_.reset();
        ContextProgress out;
        out.kind      = ContextOperationKind::Bind;
        out.advanced  = true;
        out.complete  = true;
        out.published = true; // the sequence is live (the Engine cancels a binding that publishes none)
        out.replaying = lanes_[index].replay;
        out.sequence  = handle(index);
        return out;
    }

    [[nodiscard]] bool has_context_transaction() const noexcept { return binding_.has_value() || pause_.has_value(); }

    // ---------------------------------------------------------------- pause and replay
    // Pauses a resident at its committed boundary. Its prompt-computed blocks are the cache's as at any release; past the
    // prompt's full blocks its blocks, and its state at the frontier, go in under the request's private key
    // (pause_keys), so only its resume finds them: decode-computed state is never another request's prefix (a resumed
    // request's output equals a cold one's). The lane is then released and the Engine receives the ResumeState.
    bool start_pause(SequenceHandle sequence) {
        if (binding_ || pause_ || pending_) { return false; }
        sweep_paused_captures();
        const std::uint32_t index = lane_of(sequence);
        Lane& lane                = lanes_[index];
        {
            const auto wait = Clock::now();
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            wait_ns_ += elapsed_ns(wait);
        }
        settle_prefill_events(lane, true); // synchronized above: the copy below holds no events
        auto saved       = std::make_unique<ResumeStateImpl>();
        saved->target    = lane.replay ? lane.replay_target : lane.processed;
        saved->generated = lane.replay || lane.processed >= lane.prompt_tokens;
        // The lane's state at its frontier (a replay short of its target publishes what it has rebuilt).
        saved->capture = pause_publish(index);
        // What the resume binds from: the request, without its device references.
        saved->lane                = lane;
        saved->lane.bound          = false;
        saved->lane.replay         = false;
        saved->lane.processed      = 0;
        saved->lane.prefix.path    = {};
        saved->lane.prefix.taps    = {};
        saved->lane.prefix.restore.reset();
        saved->lane.prefix.capture = 0;
        saved->lane.constraint_round.clear();
        if (prefix_ && !saved->lane.prefix.captures.empty()) {
            saved->captures_owner = std::make_shared<const int>(0);
            paused_captures_.push_back({saved->captures_owner, saved->lane.prefix.captures});
        }
        release(index, true);
        const std::uint32_t frontier = saved->target;
        pause_.emplace(ContractAccess::resume(std::move(saved), frontier));
        return true;
    }

    // The keys of the lane's ledger: its prompt's full blocks as the frontend keyed them (extras zero without images),
    // then every further full block under `salt`, a key of the prompt's length alone. Those blocks hold decode-route
    // state (from the prompt's end on), which a request whose prompt covers them computes on the prompt route: only a
    // resume asks for them (a fresh prompt's keys carry no salt). Their bits are those of any request with the same
    // ledger and prompt length (decode is lane- and width-invariant), so the key need not name the request.
    void pause_keys(Lane& lane) {
        namespace pc    = runtime::prefix_cache;
        Lane::Prefix& p = lane.prefix;
        // Never 0 (no key yet) and never an image key: the high bit set, the prompt's length mixed in below it, and
        // (--dynamic-ablation) whether the request is cut: a cut request's decode-route state is never a stock one's.
        p.salt = (std::uint64_t{1} << 63U) | ((0x6465636f64650000ULL ^ (std::uint64_t{lane.prompt_tokens} * 0x9E3779B97F4A7C15ULL)) >> 1U);
        if (lane.gate == Lane::Gate::Cut) { p.salt = (std::uint64_t{1} << 63U) | (cut_extra(p.salt) >> 1U); }
        p.extras.resize(p.hashes.size(), 0U);
        const std::size_t blocks = lane.tokens.size() / pc::kBlockTokens;
        while (p.hashes.size() < blocks) {
            const std::size_t bi           = p.hashes.size();
            const std::uint64_t parent     = bi == 0 ? pc::kRootLookupHash : p.hashes[bi - 1];
            const std::span<const TokenId> tokens(lane.tokens.data() + bi * pc::kBlockTokens, pc::kBlockTokens);
            p.hashes.push_back(pc::block_lookup_hash(parent, tokens, p.salt));
            p.extras.push_back(p.salt);
        }
    }

    // A pause's publication: the lane's full blocks through its frontier F (pause_keys) and its endpoint at F when the
    // snapshot's key is private or prompt-computed (a frontier past the prompt inside the prompt's last block would be
    // keyed by the shared anchor: no endpoint then, and the resume replays from the deepest snapshot). The capture id,
    // or 0.
    std::uint64_t pause_publish(std::uint32_t idx) {
        Lane& lane = lanes_[idx];
        namespace pc     = runtime::prefix_cache;
        Lane::Prefix& p  = lane.prefix;
        const std::uint32_t F = lane.processed;
        if (!prefix_ || !p.reuse || prefix_failed_ || F == 0) { return 0; }
        pause_keys(lane);
        publish_blocks(idx, F);
        if (!p.reuse) { return 0; } // bf16p: a row with no packed form
        const std::uint32_t k = F / pc::kBlockTokens;
        const bool shared     = F <= lane.prompt_tokens;
        const bool keyed      = shared || k > lane.prompt_tokens / pc::kBlockTokens;
        if (!keyed || p.path.size() < k || std::find(p.frontiers.begin(), p.frontiers.end(), F) != p.frontiers.end()) {
            return 0;
        }
        const std::size_t before = p.captures.size();
        capture_tap(idx, F, pc::SnapshotKind::Endpoint, true);
        return p.captures.size() != before ? p.captures.back() : 0U;
    }

    // The tokens a pause now would recompute on its resume.
    [[nodiscard]] std::uint32_t pause_replay_tokens(SequenceHandle sequence) const noexcept {
        if (!valid(sequence)) { return 0; }
        const Lane& lane           = lanes_[ContractAccess::lane(sequence)];
        const std::uint32_t target = lane.replay ? lane.replay_target : lane.processed;
        if (!prefix_ || !lane.prefix.reuse || prefix_failed_) { return target; }
        namespace pc          = runtime::prefix_cache;
        const std::uint32_t F = lane.processed;
        const bool keyed = F <= lane.prompt_tokens || F / pc::kBlockTokens > lane.prompt_tokens / pc::kBlockTokens;
        std::uint32_t cached = lane.prefix.base;
        for (const std::uint32_t f : lane.prefix.frontiers) {
            if (f <= F) { cached = std::max(cached, f); }
        }
        if (F != 0 && keyed) { cached = F; }
        return target > cached ? target - cached : 0U;
    }

    // One call of the resumed lane's ledger toward its paused frontier, without sampling (see Program::advance_replay).
    ReplayProgress advance_replay(SequenceHandle sequence) {
        const auto start = Clock::now();
        if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
        const std::uint32_t index = lane_of(sequence);
        Lane& lane                = lanes_[index];
        if (!lane.replay || lane.processed >= lane.replay_target) {
            throw std::logic_error("Inkling 2: replay on a lane that is not replaying");
        }
        const bool prompt = lane.processed < lane.prompt_tokens;
        const std::uint32_t end =
            prompt ? std::min({lane.prompt_tokens, lane.processed + o_.prefill_chunk, lane.replay_target})
                   : std::min(lane.replay_target,
                              lane.processed + static_cast<std::uint32_t>(ops::inkling2::kMaxAttentionLaneColumns));
        const std::uint32_t width = end - lane.processed;
        CallPlan call;
        call.first.assign(index + 1, 0);
        call.prompt = prompt;
        for (std::uint32_t p = lane.processed; p < end; ++p) {
            call.tokens.push_back(lane.tokens[p]);
            call.lane.push_back(static_cast<std::int32_t>(index));
            call.position.push_back(static_cast<std::int32_t>(p));
        }
        if (lossless_) {
            run_lossless(index, call, false);
        } else {
            upload(call);
            if (prompt) {
                const std::uint32_t at = lane.processed;
                run_forward(static_cast<std::int32_t>(width) - 1, 0, [&] { overlay_images(lane.images, at, width); });
            } else {
                run_forward(static_cast<std::int32_t>(width) - 1, 0);
            }
            if (drafter_) { drafter_->append(0, static_cast<std::int32_t>(width), device_.stream); } // its context rows
            if (dflash2_) { dflash2_->context(0, static_cast<std::int32_t>(width), device_.stream); }
        }
        index_copies(index, end); // while the device runs the call
        lane.processed = end;
        publish_prefill(index);
        ReplayProgress out;
        out.processed_tokens = width;
        out.complete         = end == lane.replay_target;
        if (out.complete) { lane.replay = false; }
        out.timing = timing_since(start); // the Engine counts a replay's time and tokens apart from the prefill's
        return out;
    }

    // ---------------------------------------------------------------- prefill timing
    // A request's prefill time is its prompt calls' time on the device: each call is bracketed by a pair of timing events
    // on the compute stream, where the lanes' calls run one at a time. Host time misses it: a prompt call returns once
    // enqueued, and the rounds of other lanes that wait on the stream absorb the chunk's work (2026-11-25: 8,251 prompt
    // tokens in chunks of 4,096, 4,096 and 59 beside decoding lanes timed 99 ms, the 59-token call's wait, for 84K tok/s).
    std::array<cudaEvent_t, 2> take_timing_pair() {
        std::array<cudaEvent_t, 2> pair{};
        for (cudaEvent_t& event : pair) {
            if (!timing_events_.empty()) {
                event = timing_events_.back();
                timing_events_.pop_back();
            } else {
                CUDA_CHECK(cudaEventCreate(&event));
            }
        }
        return pair;
    }

    // Adds the durations of the lane's calls whose end has been reached to its device prefill time and returns their
    // events to the pool; `all`: every call (the caller synchronized the stream).
    void settle_prefill_events(Lane& lane, bool all) {
        std::size_t kept = 0;
        for (std::size_t i = 0; i < lane.prefill_events.size(); ++i) {
            const std::array<cudaEvent_t, 2>& pair = lane.prefill_events[i];
            if (!all && cudaEventQuery(pair[1]) == cudaErrorNotReady) {
                lane.prefill_events[kept++] = pair;
                continue;
            }
            float ms = 0.0F;
            if (cudaEventElapsedTime(&ms, pair[0], pair[1]) == cudaSuccess && ms > 0.0F) {
                lane.prefill_device_ns += static_cast<std::uint64_t>(static_cast<double>(ms) * 1.0e6);
            }
            (void)cudaGetLastError(); // an unrecorded pair (a failed call) reports an error that is not sticky
            timing_events_.push_back(pair[0]);
            timing_events_.push_back(pair[1]);
        }
        lane.prefill_events.resize(kept);
    }

    // A released lane's pairs go back unread (re-recording an event is allowed while its last record is pending).
    void drop_prefill_events(Lane& lane) noexcept {
        for (const std::array<cudaEvent_t, 2>& pair : lane.prefill_events) {
            try {
                timing_events_.push_back(pair[0]);
                timing_events_.push_back(pair[1]);
            } catch (...) {}
        }
        lane.prefill_events.clear();
    }

    // ---------------------------------------------------------------- execution
    // A lane's next prefill unit: the prefill chunk, ended at an exact tap the image after the call would not reach
    // (every chunk gives the same bits). At the default chunk, a prompt of more than one call is cut by the prompt attention's
    // waves: a call's attention launches 64-column tiles x 8 KV heads of CTAs, one CTA an SM of 170, so 4,096 columns (512 CTAs)
    // leave a fourth wave of two CTAs where 4,032 (504) take three; a wave costs more with a longer history (wave_ms), and one call more a call's fixed time (2026-12-01, forward test, INT8 KV,
    // a 4,096-column call against a 4,032-column one: 165.1 against 160.8 ms at history 0, 182.2 against 170.3 at 4,096, 193.3 against 178.1 at 8,192, 215.4 against 194.8 at 16,384, 261 against 227.8 at
    // 32,768; a 64-column call 24.8 ms; 64 columns cost 2.3 ms of it).
    static constexpr std::uint32_t kWaveUnit = 4032; // 63 tiles: 504 CTAs, three waves
    static constexpr std::uint32_t attention_waves(std::uint32_t columns) noexcept { return (8U * ((columns + 63U) / 64U) + 169U) / 170U; }
    // Milliseconds one more attention wave of a call at `history` positions costs, and one more call.
    static double wave_ms(std::uint64_t history) noexcept {
        return history == 0 ? 2.0 : 7.0 + 0.73 * static_cast<double>(history) / 1024.0;
    }
    static constexpr double kCallMs = 25.0;
    // The unit of the default chunk for a lane with `remaining` (more than one chunk) tokens to go after `processed`.
    static std::uint32_t wave_unit(std::uint64_t processed, std::uint32_t remaining) {
        constexpr std::uint32_t cap = kDefaultPrefillChunk;
        const std::uint32_t calls   = (remaining + cap - 1U) / cap; // at least 2
        if (calls == 2) { // the call after it is the last: the cut that costs the fewest waves, the largest first call of those
            std::uint32_t best = cap;
            double best_ms     = 0.0;
            bool first         = true;
            for (std::uint32_t c = cap; c + cap >= remaining && c >= 64U; c -= 64U) {
                const double ms = attention_waves(c) * wave_ms(processed) + attention_waves(remaining - c) * wave_ms(processed + c);
                if (first || ms < best_ms) { best = c, best_ms = ms, first = false; }
            }
            return best;
        }
        // Of the calls before the last, how many may be kWaveUnit columns without one more call; the first `forced` may not.
        const std::uint32_t slack  = calls * cap - remaining;
        const std::uint32_t spare  = std::min(slack / (cap - kWaveUnit), calls - 1U);
        const std::uint32_t forced = calls - 1U - spare;
        double saved               = 0.0;
        for (std::uint32_t i = 0; i < forced; ++i) { saved += wave_ms(processed + std::uint64_t{i} * cap); }
        return forced == 0 || saved > kCallMs + wave_ms(processed + remaining) ? kWaveUnit : cap;
    }
    [[nodiscard]] std::uint32_t prefill_unit(const Lane& lane) const {
        const std::uint32_t remaining = lane.prompt_tokens - lane.processed;
        std::uint32_t chunk           = std::min<std::uint32_t>(o_.prefill_chunk, remaining);
        if (o_.prefill_chunk == kDefaultPrefillChunk && remaining > chunk) { chunk = wave_unit(lane.processed, remaining); }
        for (const runtime::prefix_cache::PlannedTap& tap : lane.prefix.taps) {
            if (tap.placement != runtime::prefix_cache::TapPlacement::Exact || tap.position <= lane.processed) { continue; }
            if (tap.position + capture_reach() < lane.processed + chunk) { chunk = tap.position - lane.processed; }
            break;
        }
        // --dynamic-ablation: a unit holds at most one pending user message's end (its probe is the call's), so a unit
        // ends at the first it would pass (the next unit starts at the position after it).
        if (const std::optional<std::uint32_t> p = undecided_gate(lane);
            p && *p >= lane.processed && *p < lane.processed + chunk) {
            chunk = *p - lane.processed + 1U;
        }
        return chunk;
    }

    // The prefilling lane of `sequence` (its prompt not done, not replaying), or null.
    [[nodiscard]] const Lane* prefilling(SequenceHandle sequence) const noexcept {
        if (!valid(sequence)) { return nullptr; }
        const Lane& lane = lanes_[ContractAccess::lane(sequence)];
        return lane.processed < lane.prompt_tokens && !lane.replay ? &lane : nullptr;
    }

    // Program::prefill_joins.
    [[nodiscard]] bool prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
        if (lossless_ || units.empty() || units.size() >= lanes_.size()) { return false; }
        const Lane* joining = prefilling(companion);
        if (joining == nullptr) { return false; }
        const std::uint32_t unit = prefill_unit(*joining);
        if (joining->processed + unit != joining->prompt_tokens) { return false; }
        std::uint64_t columns = unit;
        for (const SequenceHandle& s : units) {
            const Lane* lane = prefilling(s);
            if (lane == nullptr || lane == joining) { return false; }
            columns += prefill_unit(*lane);
        }
        return columns <= static_cast<std::uint64_t>(forward_.capacity());
    }

    // A provider's rows rows[r] as its rows r: a prefill group's sampling lanes (their positions in the group).
    class RowSubset final : public runtime::TokenMaskProvider {
    public:
        RowSubset(runtime::TokenMaskProvider& base, std::span<const std::uint32_t> rows) noexcept : base_(base), rows_(rows) {}
        [[nodiscard]] bool constrained(std::size_t row) const noexcept override { return base_.constrained(rows_[row]); }
        [[nodiscard]] runtime::ReasoningBan reasoning_ban(std::size_t row) const noexcept override {
            return base_.reasoning_ban(rows_[row]);
        }
        runtime::MaskFill fill(std::size_t row, std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                               std::span<const std::uint32_t*> held) override {
            return base_.fill(rows_[row], drafts, words, held);
        }
        void uploaded(std::size_t row, std::size_t bytes) noexcept override { base_.uploaded(rows_[row], bytes); }

    private:
        runtime::TokenMaskProvider& base_;
        std::span<const std::uint32_t> rows_;
    };

    // Program::advance_prefill_group: each lane's unit as advance_prefill runs it, the lanes' columns in the call's
    // order, the head over the completing lanes' last columns at once (Forward::head_rows) and one sample of them.
    PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle> sequences, runtime::TokenMaskProvider* masks) {
        const auto start = Clock::now();
        if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
        if (lossless_ || sequences.empty() || sequences.size() > lanes_.size()) {
            throw std::invalid_argument("Inkling 2: a prefill group is 1-8 prefilling lanes, not on --lossless");
        }
        struct Unit {
            std::uint32_t index = 0, chunk = 0, column = 0;
            bool last = false, timed = false;
            std::array<cudaEvent_t, 2> events{};
        };
        std::vector<Unit> units;
        CallPlan call;
        call.prompt = true;
        std::uint32_t call_lanes = 0;
        for (const SequenceHandle& s : sequences) {
            Unit u;
            u.index = lane_of(s);
            if (prefilling(s) == nullptr) { throw std::logic_error("Inkling 2: a prefill group's lane is not prefilling"); }
            for (const Unit& other : units) {
                if (other.index == u.index) { throw std::logic_error("Inkling 2: a lane twice in a prefill group"); }
            }
            const Lane& lane = lanes_[u.index];
            u.chunk          = prefill_unit(lane);
            u.last           = lane.processed + u.chunk == lane.prompt_tokens;
            u.column         = static_cast<std::uint32_t>(call.tokens.size());
            for (std::uint32_t i = 0; i < u.chunk; ++i) {
                call.tokens.push_back(lane.tokens[lane.processed + i]);
                call.lane.push_back(static_cast<std::int32_t>(u.index));
                call.position.push_back(static_cast<std::int32_t>(lane.processed + i));
            }
            call_lanes = std::max(call_lanes, u.index + 1);
            units.push_back(u);
        }
        if (call.tokens.size() > static_cast<std::size_t>(forward_.capacity())) {
            throw std::logic_error("Inkling 2: a prefill group wider than the prefill chunk");
        }
        // first: each sequence's first position (every lane's sequence starts at 0).
        call.first.assign(call_lanes, 0);
        // Each lane's device prefill time is the whole call's (its unit took that long): a pair of events a timed lane,
        // as advance_prefill's.
        for (Unit& u : units) {
            Lane& lane = lanes_[u.index];
            settle_prefill_events(lane, false);
            u.timed = lane.processed + u.chunk > lane.timed;
            if (lane.gate_recompute) { lane.gate_prefill_tokens += new_positions(lane, u.chunk); }
            if (u.timed) {
                u.events = take_timing_pair();
                lane.prefill_events.push_back(u.events);
            }
        }
        upload(call);
        for (const Unit& u : units) {
            if (u.timed) { CUDA_CHECK(cudaEventRecord(u.events[0], device_.stream)); }
        }
        // --dynamic-ablation: the undecided lanes whose gate position the call holds probe it (gate_row(slot)).
        std::vector<std::uint32_t> probed; // lane indices, in slot order
        std::vector<Forward::GateColumn> gate_columns;
        const GateCaptureGuard gate_guard{forward_};
        for (const Unit& u : units) {
            if (const std::optional<std::uint32_t> column = probe_column(lanes_[u.index], u.chunk)) {
                gate_columns.push_back({static_cast<std::int32_t>(u.column + *column),
                                        gate_row(static_cast<std::uint32_t>(probed.size()))});
                probed.push_back(u.index);
            }
        }
        if (!gate_columns.empty()) { forward_.set_gate_capture(gate_->layers, std::move(gate_columns)); }
        run_forward(0, 0, [&] {
            for (const Unit& u : units) {
                const Lane& lane = lanes_[u.index];
                overlay_images(lane.images, lane.processed, u.chunk, u.column);
            }
        });
        forward_.clear_gate_capture();
        if (drafter_) { drafter_->append(0, static_cast<std::int32_t>(call.tokens.size()), device_.stream); }
        if (dflash2_) {
            for (const Unit& u : units) {
                dflash2_->context(static_cast<std::int32_t>(u.column), static_cast<std::int32_t>(u.chunk), device_.stream);
            }
        }
        for (const Unit& u : units) { index_copies(u.index, lanes_[u.index].processed + u.chunk); } // while the call runs
        // The probes decide before the heads: a Cut lane's prompt is not complete (it prefills again with the cut).
        if (!probed.empty()) { (void)decide_gates(probed); }
        const auto restarting = [&](const Unit& u) {
            return std::find(probed.begin(), probed.end(), u.index) != probed.end() &&
                   lanes_[u.index].gate == Lane::Gate::Cut;
        };
        PrefillGroupProgress out;
        std::vector<std::int32_t> heads;
        for (std::uint32_t i = 0; i < units.size(); ++i) {
            if (!units[i].last || restarting(units[i])) { continue; }
            heads.push_back(static_cast<std::int32_t>(units[i].column + units[i].chunk - 1));
            out.completed.push_back(i);
        }
        if (!heads.empty()) { forward_.head_rows(heads, device_.stream); }
        for (const Unit& u : units) {
            if (u.timed) { CUDA_CHECK(cudaEventRecord(u.events[1], device_.stream)); }
        }
        if (std::any_of(units.begin(), units.end(), restarting)) {
            // restart_cut settles its lane's events, whose ends follow the heads queued above.
            const auto wait = Clock::now();
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            wait_ns_ += elapsed_ns(wait);
        }
        for (const Unit& u : units) {
            Lane& lane = lanes_[u.index];
            lane.processed += u.chunk;
            const std::size_t captured = lane.prefix.captures.size();
            publish_prefill(u.index);
            PrefillProgress p;
            p.snapshot_published = lane.prefix.captures.size() != captured;
            p.summary = {.prompt_tokens        = lane.prompt_tokens,
                         .reused_prompt_tokens = lane.reused_prompt,
                         .prefix_reuse_path = lane.reused_prompt != 0 ? PrefixReusePath::HybridSnapshot : PrefixReusePath::Root};
            p.recut_prompt_tokens     = recut_positions(lane, u.chunk);
            p.processed_prompt_tokens = lane.processed > lane.counted ? lane.processed - lane.counted : 0U;
            lane.counted              = std::max(lane.counted, lane.processed);
            lane.timed                = std::max(lane.timed, lane.processed);
            p.complete                = u.last && !restarting(u);
            if (restarting(u)) {
                p.rewound_prompt_tokens = restart_cut(u.index);
                p.capacity_released     = true;
            }
            out.lanes.push_back(std::move(p));
        }
        if (!out.completed.empty()) {
            const std::uint64_t transaction = ++transaction_;
            std::vector<SequenceHandle> rows;
            std::vector<std::uint32_t> indices;
            std::vector<std::int32_t> logit_rows;
            for (std::size_t r = 0; r < out.completed.size(); ++r) {
                const std::uint32_t index = units[out.completed[r]].index;
                rows.push_back(handle(index));
                indices.push_back(index);
                logit_rows.push_back(static_cast<std::int32_t>(r)); // head_rows' row r
                // A readout reads its logits before a token constraint masks them in place for the sampler.
                const Lane& lane = lanes_[index];
                if (!lane.options.readout_tokens.empty()) {
                    out.lanes[out.completed[r]].readout = readout(lane, static_cast<std::int32_t>(r));
                }
            }
            std::optional<RowSubset> subset;
            if (masks != nullptr) { subset.emplace(*masks, out.completed); }
            sample(rows, indices, logit_rows, ops::kSamplePurposePrefill, subset ? &*subset : nullptr);
            for (const Unit& u : units) { settle_prefill_events(lanes_[u.index], true); } // the sample synchronized
            out.timing = timing_since(start);
            out.pending.emplace(ContractAccess::batch(this, transaction, rows, {sampled_tokens_.data(), rows.size()},
                                                      out.timing, {failures_.data(), rows.size()}));
            pending_      = transaction;
            pending_kind_ = PendingKind::Prefill;
        } else {
            out.timing = timing_since(start);
        }
        for (std::size_t i = 0; i < units.size(); ++i) {
            lanes_[units[i].index].prefill_ns += elapsed_ns(start);
            out.lanes[i].timing = out.timing;
        }
        return out;
    }

    PrefillProgress advance_prefill(SequenceHandle sequence, runtime::TokenMaskProvider* masks) {
        const auto start = Clock::now();
        if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
        const std::uint32_t index = lane_of(sequence);
        Lane& lane                = lanes_[index];
        if (lane.processed >= lane.prompt_tokens) { throw std::logic_error("Inkling 2: the prompt is already prefilled"); }
        const std::uint32_t chunk = prefill_unit(lane);
        const bool last           = lane.processed + chunk == lane.prompt_tokens;
        CallPlan call;
        // first: the sequence's first position (every lane's sequence starts at 0), not the call's first column.
        call.first.assign(index + 1, 0);
        call.prompt = true;
        for (std::uint32_t i = 0; i < chunk; ++i) {
            call.tokens.push_back(lane.tokens[lane.processed + i]);
            call.lane.push_back(static_cast<std::int32_t>(index));
            call.position.push_back(static_cast<std::int32_t>(lane.processed + i));
        }
        // The call is timed on the device (prefill_events) unless it only rebuilds positions already timed (a prompt
        // resumed below its paused frontier), as its tokens are not counted again.
        settle_prefill_events(lane, false);
        const bool timed = lane.processed + chunk > lane.timed;
        if (lane.gate_recompute) { lane.gate_prefill_tokens += new_positions(lane, chunk); }
        // Held by the lane at once, so a call that throws returns them with it (an unrecorded end reads no time).
        std::array<cudaEvent_t, 2> events{};
        if (timed) {
            events = take_timing_pair();
            lane.prefill_events.push_back(events);
        }
        // --dynamic-ablation: the chunk holding an undecided lane's gate position probes it (the stock model's state).
        const std::optional<std::uint32_t> gate_column = probe_column(lane, chunk);
        const GateCaptureGuard gate_guard{forward_};
        if (lossless_) {
            if (timed) { CUDA_CHECK(cudaEventRecord(events[0], device_.stream)); }
            run_lossless(index, call, last);
        } else {
            upload(call);
            if (timed) { CUDA_CHECK(cudaEventRecord(events[0], device_.stream)); }
            if (gate_column) { forward_.set_gate_capture(gate_->layers, {{static_cast<std::int32_t>(*gate_column), gate_row(0)}}); }
            run_forward(static_cast<std::int32_t>(chunk) - 1, last ? 1 : 0,
                        [&] { overlay_images(lane.images, lane.processed, chunk); });
            forward_.clear_gate_capture();
            if (drafter_) { drafter_->append(0, static_cast<std::int32_t>(chunk), device_.stream); } // its context rows
            if (dflash2_) { dflash2_->context(0, static_cast<std::int32_t>(chunk), device_.stream); }
        }
        if (timed) { CUDA_CHECK(cudaEventRecord(events[1], device_.stream)); }
        index_copies(index, lane.processed + chunk); // while the device runs the call
        lane.processed += chunk;
        const std::size_t captured = lane.prefix.captures.size();
        publish_prefill(index);
        PrefillProgress out;
        out.snapshot_published = lane.prefix.captures.size() != captured;
        // The admission's terms: the tokens the first binding restored from a snapshot (none at a root start).
        out.summary = {.prompt_tokens        = lane.prompt_tokens,
                       .reused_prompt_tokens = lane.reused_prompt,
                       .prefix_reuse_path = lane.reused_prompt != 0 ? PrefixReusePath::HybridSnapshot : PrefixReusePath::Root};
        // The prompt positions past those the Engine was told of (the Engine sums them): a prompt resumed below its
        // paused frontier reports nothing until it passes it again.
        out.recut_prompt_tokens     = recut_positions(lane, chunk);
        out.processed_prompt_tokens = lane.processed > lane.counted ? lane.processed - lane.counted : 0U;
        lane.counted                = std::max(lane.counted, lane.processed);
        lane.timed                  = std::max(lane.timed, lane.processed);
        // The probe decides before anything is sampled: a Cut request prefills its prompt again with the cut (its
        // stock pass's blocks and snapshots are the cache's), and the Engine sees a prompt not yet complete.
        if (gate_column && decide_gates({&index, 1}) != 0) {
            out.rewound_prompt_tokens = restart_cut(index);
            out.capacity_released = true;
            out.timing            = timing_since(start);
            lane.prefill_ns += elapsed_ns(start);
            return out;
        }
        out.complete                = last;
        if (last) {
            const std::uint64_t transaction = ++transaction_;
            const SequenceHandle row        = handle(index);
            // The head ran over the chunk's last column only: its logits are row 0. A readout reads them before a
            // token constraint masks them in place for the sampler.
            if (!lane.options.readout_tokens.empty()) { out.readout = readout(lane, 0); }
            sample({&row, 1}, {&index, 1}, 0, ops::kSamplePurposePrefill, masks);
            settle_prefill_events(lane, true); // the sample synchronized the stream
            out.timing = timing_since(start);
            out.pending.emplace(ContractAccess::batch(this, transaction, {&row, 1}, {sampled_tokens_.data(), 1},
                                                      out.timing, {failures_.data(), 1}));
            pending_      = transaction;
            pending_kind_ = PendingKind::Prefill;
        } else {
            out.timing = timing_since(start);
        }
        lane.prefill_ns += elapsed_ns(start);
        return out;
    }

    PendingBatch decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                        runtime::TokenMaskProvider* masks) {
        const auto start = Clock::now();
        if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
        if (sequences.empty() || sequences.size() > lanes_.size()) { throw std::invalid_argument("Inkling 2: a decode of 1-8 rows"); }
        round_captured_ = false; // instantiate_graph and rows_graph's evictions set it
        // A row's round licenses at most its remaining generated tokens: a DSpark round needs two of them.
        const std::uint32_t remaining = budgets.empty() ? 0U : budgets[0].generated_tokens_remaining;
        if (remaining >= 2 && dspark_round(sequences)) {
            // N-gram copies: the round verifies a copy instead when the policy takes one (propose_copy).
            if (copy_window() != 0 && propose_copy(lane_of(sequences[0]), remaining) > 0) {
                // --ngram-tree-nodes: a tree of the copy and the history's other sources where the policy takes one
                // (a grammar's row verifies chains).
                if (ngram_trees() && !(masks != nullptr && masks->constrained(0))) {
                    if (const runtime::speculative::NgramTree tree = ngram_tree_for(lane_of(sequences[0]), remaining); tree.tree()) {
                        return decode_tree(sequences[0], tree.row, tree.drafts,
                                           {.neural = false, .chain = copy_count_, .remaining = remaining}, masks, start);
                    }
                }
                return decode_copy(sequences[0], masks, start);
            }
            if (drafting()) { return decode_dspark(sequences[0], remaining, masks, start); }
        }
        if (lossless_) { return decode_lossless(sequences, masks, start); }
        // Several rows draft together (decode_dspark_rows), unless the round's width verifies no draft: it then
        // decodes plainly below.
        bool drafted = false;
        if (dspark_rows_round(sequences, budgets)) {
            if (std::optional<PendingBatch> batch = decode_dspark_rows(sequences, budgets, masks, start)) {
                return std::move(*batch);
            }
            drafted = true;
        }
        if (drafting() && (sequences.size() == 1 || drafted)) { // a plain round of drafting rows
            for (const SequenceHandle& s : sequences) { ++lanes_[lane_of(s)].fallback; }
        }
        std::vector<std::uint32_t> rows;
        for (const SequenceHandle& s : sequences) { rows.push_back(lane_of(s)); }
        // A lane's columns are consecutive and lanes ascend in the call; rows keep the Engine's order.
        std::vector<std::uint32_t> order = rows;
        std::sort(order.begin(), order.end());
        CallPlan call;
        call.first.assign(order.back() + 1, 0);
        bool uniform = true;
        std::map<std::uint32_t, std::int32_t> last_column;
        for (const std::uint32_t index : order) {
            Lane& lane = lanes_[index];
            if (lane.processed >= lane.tokens.size()) { throw std::logic_error("Inkling 2: a decode row has no input"); }
            const auto inputs = static_cast<std::uint32_t>(lane.tokens.size() - lane.processed);
            if (inputs > static_cast<std::uint32_t>(ops::inkling2::kMaxAttentionLaneColumns)) {
                throw std::logic_error("Inkling 2: more than 16 unprocessed tokens in a lane");
            }
            uniform = uniform && inputs == 1;
            for (std::uint32_t i = 0; i < inputs; ++i) {
                call.tokens.push_back(lane.tokens[lane.processed + i]);
                call.lane.push_back(static_cast<std::int32_t>(index));
                call.position.push_back(static_cast<std::int32_t>(lane.processed + i));
            }
            last_column[index] = static_cast<std::int32_t>(call.tokens.size()) - 1;
        }
        upload(call);
        const auto columns = static_cast<std::int32_t>(call.tokens.size());
        std::vector<std::int32_t> logit_rows;
        for (const std::uint32_t index : rows) { logit_rows.push_back(last_column[index]); }
        // Rows sample in the Engine's order; their logits rows in the call's column order.
        const std::uint64_t transaction = ++transaction_;
        // A plain round of rows that could draft together measures the cost line rounds of drafts are weighed against.
        const bool timed = rows.size() >= 2 && rows_eligible(sequences, budgets);
        float device_ms  = 0.0F;
        if (uniform && o_.use_cuda_graph) {
            decode_graph(static_cast<std::int32_t>(order.back()) + 1, columns, rows, logit_rows, masks,
                         timed ? &device_ms : nullptr);
        } else {
            // A lane's columns are consecutive (its pending input and forced tokens): DFlash2's context a lane at a time.
            run_decode_call(columns, uniform ? DraftContext::Columns : DraftContext::Caller);
            if (dflash2_ && !uniform) {
                for (const std::uint32_t index : order) {
                    const Lane& lane    = lanes_[index];
                    const auto inputs   = static_cast<std::int32_t>(lane.tokens.size() - lane.processed);
                    const std::int32_t last = last_column[index];
                    dflash2_->context(last - inputs + 1, inputs, device_.stream);
                }
            }
            sample(sequences, rows, logit_rows, ops::kSamplePurposeDecode, masks);
        }
        for (const std::uint32_t index : order) {
            Lane& lane     = lanes_[index];
            lane.processed = static_cast<std::uint32_t>(lane.tokens.size());
        }
        const std::uint64_t ns = elapsed_ns(start);
        // N-gram copies without a drafter weigh a copy against a plain one-row round (copy_choice).
        if (copy_window() != 0 && !drafting() && rows.size() == 1 && !round_captured_) {
            OneRowCost& cost = one_row_cost(lanes_[rows[0]].processed);
            rate(cost.plain_ms, static_cast<double>(ns) * 1e-6, ++cost.plain_n);
        }
        if (timed && !round_captured_) {
            RowsCost& cost = rows_cost(sequences);
            if (drafted) {
                // A drafted round whose width verified nothing: its drafts were spent for the rows' plain tokens.
                ++cost.draft_samples;
                rate(cost.draft_wall, static_cast<double>(ns) * 1e-6, cost.draft_samples);
                rate(cost.draft_tokens, static_cast<double>(rows.size()), cost.draft_samples);
            } else if (device_ms > 0.0F) {
                ++cost.plain_samples;
                rate(cost.plain_ms, device_ms, cost.plain_samples);
                rate(cost.plain_wall, static_cast<double>(ns) * 1e-6, cost.plain_samples);
            }
        }
        for (const std::uint32_t index : rows) {
            lanes_[index].decode_ns += ns;
            lanes_[index].decode_share_ns += ns / rows.size();
        }
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, sequences, {sampled_tokens_.data(), sequences.size()},
                                     timing_since(start), {failures_.data(), sequences.size()});
    }

    runtime::ExecutionTiming append_forced(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens,
                                           std::uint32_t stride) {
        const auto start = Clock::now();
        if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
        if (stride == 0 || tokens.size() != sequences.size() * stride) {
            throw std::invalid_argument("Inkling 2: forced tokens are row-major, `stride` a row");
        }
        for (std::size_t row = 0; row < sequences.size(); ++row) {
            Lane& lane = lanes_[lane_of(sequences[row])];
            for (std::uint32_t i = 0; i < stride; ++i) {
                const TokenId id = tokens[row * stride + i];
                if (id < 0 || id >= vocab_) { throw std::invalid_argument("Inkling 2: a forced token is outside the vocabulary"); }
                lane.forced.push_back(static_cast<std::uint32_t>(lane.tokens.size()));
                lane.tokens.push_back(id); // processed by the lane's next decode call, with its pending input
            }
        }
        return timing_since(start);
    }

    CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions) {
        const auto start = Clock::now();
        if (ContractAccess::owner(pending) != this || !pending_ || ContractAccess::transaction(pending) != *pending_) {
            throw std::logic_error("Inkling 2: commit of a foreign or stale pending batch");
        }
        const auto rows = ContractAccess::rows(pending);
        if (decisions.size() != rows.size()) { throw std::logic_error("Inkling 2: commit decisions are not row aligned"); }
        CommitResult out;
        out.row_count = rows.size();
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const std::uint32_t index = ContractAccess::lane(rows[row]);
            Lane& lane                = lanes_[index];
            const auto& d             = decisions[row];
            if ((d.cancelled && d.failed) || (d.failed && (d.accepted_tokens != 0 || !d.terminal)) ||
                (!d.cancelled && d.failed != (failures_[row] != runtime::PendingRowFailure::None))) {
                throw std::logic_error("Inkling 2: a commit decision is invalid");
            }
            if (d.cancelled || d.failed) {
                lane.constraint_round.clear();
                out.rows[row].disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                                     : runtime::CommitDisposition::CancelledReleased;
                continue;
            }
            if (pending_draft_.active) {
                // A DSpark row: its accepted prefix; the lane holds positions F .. F + accepted - 1, its last token
                // pending.
                if (d.accepted_tokens == 0 || d.accepted_tokens > static_cast<std::uint32_t>(row_counts_[row])) {
                    throw std::logic_error("Inkling 2: a DSpark row commits 1 .. its licensed tokens");
                }
                for (std::uint32_t i = 0; i < d.accepted_tokens; ++i) {
                    lane.tokens.push_back(round_tokens_[row * pending_draft_.stride + i]);
                }
                lane.processed = pending_firsts_[row] + d.accepted_tokens;
            } else {
                if (d.accepted_tokens != 1) { throw std::logic_error("Inkling 2: a row commits exactly one token"); }
                lane.tokens.push_back(sampled_tokens_[row]);
                // A token-constrained row's draw is the request's with its token.
                for (ConstrainedDraw& draw : lane.constraint_round) { lane.constraint_trace.push_back(std::move(draw)); }
                lane.constraint_round.clear();
            }
            out.rows[row].disposition =
                d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
            speculative_of(lane, out.rows[row]);
        }
        if (dflash2_ && pending_draft_.copy) {
            // A copy round's one row: its committed columns (up to kCopyStride, past the commit gather's block of 8) as
            // one sequential run of the lane's, before any later call overwrites the forward's features.
            const auto& d = decisions[0];
            if (!d.cancelled && !d.failed && pending_draft_.shadow) { // a tree round's side path: into the row's lane
                dflash2_->context_into(pending_columns_[0], static_cast<std::int32_t>(d.accepted_tokens),
                                       lane_ids(ContractAccess::lane(rows[0])), device_.stream);
            } else if (!d.cancelled && !d.failed) {
                dflash2_->context(pending_columns_[0], static_cast<std::int32_t>(d.accepted_tokens), device_.stream);
            }
        } else if (dflash2_ && pending_draft_.active) {
            // The verify call's committed columns (each row's accepted prefix: positions F .. F + accepted - 1) into the
            // rings, before any later call overwrites the forward's features; a released row's none.
            std::array<std::int32_t, kMaximumConcurrency> counts{}, firsts{}, slots{};
            for (std::size_t row = 0; row < rows.size(); ++row) {
                const auto& d = decisions[row];
                counts[row]   = d.cancelled || d.failed ? 0 : static_cast<std::int32_t>(d.accepted_tokens);
                firsts[row]   = pending_columns_[row];
                slots[row]    = static_cast<std::int32_t>(ContractAccess::lane(rows[row]));
            }
            if (o_.use_cuda_graph) {
                // The words from pinned memory, the gather and the materializer: one launch per row count.
                dflash2_->stage_commit({counts.data(), rows.size()}, {firsts.data(), rows.size()},
                                       {slots.data(), rows.size()});
                commit_graph(static_cast<std::int32_t>(rows.size())).launch(device_.stream);
            } else {
                dflash2_->context_rows({counts.data(), rows.size()}, {firsts.data(), rows.size()},
                                       {slots.data(), rows.size()}, device_.stream);
            }
        }
        pending_draft_ = {};
        const std::uint64_t ns = elapsed_ns(start);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            Lane& lane = lanes_[ContractAccess::lane(rows[row])];
            if (pending_kind_ == PendingKind::Prefill) {
                lane.prefill_ns += ns;
            } else {
                lane.decode_ns += ns;
                lane.decode_share_ns += ns / rows.size();
            }
        }
        for (std::size_t row = 0; row < rows.size(); ++row) {
            if (decisions[row].cancelled || decisions[row].failed) {
                const std::uint32_t index = ContractAccess::lane(rows[row]);
                out.rows[row].timings     = timings(lanes_[index]);
                release(index);
            }
        }
        out.timing = timing_since(start);
        ContractAccess::consume(pending);
        pending_.reset();
        return out;
    }

    DiscardResult discard(PendingBatch&& pending) noexcept {
        DiscardResult out;
        if (ContractAccess::owner(pending) != this || !pending_ || ContractAccess::transaction(pending) != *pending_) {
            return out;
        }
        out.row_count = ContractAccess::rows(pending).size();
        out.status    = runtime::ConsumeStatus::Consumed;
        for (const SequenceHandle& row : ContractAccess::rows(pending)) {
            const std::uint32_t index = ContractAccess::lane(row);
            if (index < lanes_.size()) { lanes_[index].constraint_round.clear(); }
        }
        ContractAccess::consume(pending);
        pending_.reset();
        pending_draft_ = {};
        return out;
    }

    FinishResult finish(SequenceHandle sequence) noexcept {
        FinishResult out;
        if (!valid(sequence)) { return out; }
        const std::uint32_t index = ContractAccess::lane(sequence);
        out.timings               = timings(lanes_[index]);
        out.status                = runtime::ConsumeStatus::Consumed;
        out.constrained_draws     = std::move(lanes_[index].constraint_trace);
        CommitRowResult stats;
        speculative_of(lanes_[index], stats);
        out.speculative   = std::move(stats.speculative);
        out.ablation_gate = gate_decision(lanes_[index]);
        report_rounds(lanes_[index]);
        // The prompt tokens past the reused prefix that this request's accepted captures made reusable for a later
        // request (Anthropic's cache_creation_input_tokens), as the other families report them.
        if (const Lane& lane = lanes_[index]; prefix_ && lane.prefix.reuse) {
            const std::uint32_t deepest =
                std::min<std::uint32_t>(std::max(lane.reused_prompt, lane.prefix.deepest_capture),
                                        static_cast<std::uint32_t>(lane.prompt_tokens));
            out.cache_created_prompt_tokens = deepest > lane.reused_prompt ? deepest - lane.reused_prompt : 0U;
        }
        release(index);
        return out;
    }

    AbortResult abort(SequenceHandle sequence) noexcept {
        AbortResult out;
        if (!valid(sequence)) { return out; }
        const std::uint32_t index = ContractAccess::lane(sequence);
        out.timings               = timings(lanes_[index]);
        out.status                = runtime::ConsumeStatus::Consumed;
        CommitRowResult stats;
        speculative_of(lanes_[index], stats);
        out.speculative   = std::move(stats.speculative);
        out.ablation_gate = gate_decision(lanes_[index]);
        release(index);
        return out;
    }

    // --dynamic-ablation: a decided request's decision (none before it, or without a user message): the highest score of
    // its turns (NaN when no turn's was finite), and the probed turn that cut it (none when the table decided).
    [[nodiscard]] std::optional<AblationGateDecision> gate_decision(const Lane& lane) const noexcept {
        if (gate_ == nullptr || !lane.gate_decided) { return std::nullopt; }
        return AblationGateDecision{.score = std::isfinite(lane.gate_max) ? lane.gate_max
                                                                          : std::numeric_limits<double>::quiet_NaN(),
                                    .threshold = gate_->threshold(lane.gate_thinking),
                                    .cut = lane.gate == Lane::Gate::Cut, .cut_prefill_tokens = lane.gate_prefill_tokens,
                                    .stock_prefill_tokens = lane.gate_stock_tokens, .turn = lane.gate_trigger};
    }

    // A draft as the host stages it into the verify call, whatever drafted it (DSpark's Markov steps, the DFlash2
    // companion's selector, one row or several): an id outside the vocabulary (a non-finite drafter state) would make the
    // verify call's embedding gather read outside its table, and nothing downstream checks it. It becomes token 0 with
    // confidence 0, which the automatic draft length stops at; verification decides what any draft is worth, so the
    // output does not change.
    void stage_draft(TokenId& token, float& probability) const noexcept {
        if (token < 0 || token >= vocab_) {
            token       = 0;
            probability = 0.0F;
        }
    }

    void release_all() noexcept {
        for (std::uint32_t i = 0; i < lanes_.size(); ++i) { release(i); }
        binding_.reset();
        pending_.reset();
        // A drafted round a failure left pending: the next commit would take its drafted branch (the failed round's
        // tokens and frontier, and DFlash2's commit graph over its columns) for a new request's batch.
        pending_draft_ = {};
        // An open pause the failure kept poll_context from collecting: has_context_transaction() would stay true and
        // every later binding throw (Flash-Next resets its own in both recovery paths).
        pause_.reset();
    }

    bool recover() noexcept {
        try {
            release_all();
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            return true;
        } catch (...) {
            return false;
        }
    }

    [[nodiscard]] bool context_blocks(SequenceHandle sequence) const noexcept {
        return binding_.has_value() && valid(sequence) && *binding_ == ContractAccess::lane(sequence);
    }

    // ---------------------------------------------------------------- scoring
    ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options) {
        if (!o_.causal_scoring) { throw std::logic_error("Inkling 2: causal scoring needs a scoring Program"); }
        if (binding_ || pending_ || std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.bound; })) {
            throw std::logic_error("Inkling 2: causal scoring needs an idle Program");
        }
        std::unique_ptr<PreparedPromptData> data = std::move(prompt).take();
        const std::vector<TokenId>& tokens       = data->token_ids;
        const auto n                             = static_cast<std::uint32_t>(tokens.size());
        if (n < 2 || first_target == 0 || first_target >= n || n > o_.max_context) {
            throw std::invalid_argument("Inkling 2: scoring needs 2..max_context tokens and 0 < first_target < count");
        }
        if (options.candidates.size() != static_cast<std::size_t>(options.candidates_per_position) * (n - first_target)) {
            throw std::invalid_argument("Inkling 2: candidates must hold candidates_per_position for each scored position");
        }
        std::shared_ptr<const std::vector<PromptImage>> images;
        if (!data->images.empty()) {
            check_images(data->images, n);
            images = std::make_shared<const std::vector<PromptImage>>(std::move(data->images));
        }
        ScoreResult out;
        std::vector<float> row(static_cast<std::size_t>(vocab_));
        std::size_t next_logits = 0;
        // Position `position`'s logits (a device row of vocab_ FP32), predicting token position + 1.
        const auto consume = [&](std::uint32_t position, const float* device_row) {
            const std::uint32_t scored = position + 1 - first_target;
            CUDA_CHECK(cudaMemcpy(row.data(), device_row, row.size() * 4, cudaMemcpyDeviceToHost));
            double max = -std::numeric_limits<double>::infinity();
            for (const float v : row) { max = std::max(max, static_cast<double>(v)); }
            double sum = 0;
            for (const float v : row) { sum += std::exp(static_cast<double>(v) - max); }
            const double lse = max + std::log(sum);
            out.logprobs.push_back(static_cast<float>(row[static_cast<std::size_t>(tokens[position + 1])] - lse));
            if (options.top_k != 0) {
                std::vector<std::int32_t> ids(row.size());
                for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<std::int32_t>(i); }
                std::partial_sort(ids.begin(), ids.begin() + options.top_k, ids.end(), [&](std::int32_t a, std::int32_t b) {
                    return row[a] > row[b] || (row[a] == row[b] && a < b);
                });
                for (std::uint32_t k = 0; k < options.top_k; ++k) {
                    out.top_ids.push_back(ids[k]);
                    out.top_logprobs.push_back(static_cast<float>(row[ids[k]] - lse));
                }
            }
            for (std::uint32_t k = 0; k < options.candidates_per_position; ++k) {
                const TokenId id = options.candidates[static_cast<std::size_t>(scored) * options.candidates_per_position + k];
                out.candidate_logprobs.push_back(id >= 0 && id < vocab_ ? static_cast<float>(row[id] - lse)
                                                                        : -std::numeric_limits<float>::infinity());
            }
            if (next_logits < options.logits_positions.size() && options.logits_positions[next_logits] == scored) {
                out.logits.insert(out.logits.end(), row.begin(), row.end());
                ++next_logits;
            }
        };
        if (lossless_) {
            // The lossless route: the window's positions 0 .. n - 2 in one pass, the head a slice of rows at a time.
            if (images) { throw std::invalid_argument("Inkling 2: the lossless route scores text windows"); }
            if (options.argmax_only) { throw std::invalid_argument("Inkling 2: argmax_only is not on the lossless route"); }
            lossless_->run(std::span<const std::int32_t>(tokens.data(), n - 1), device_.stream);
            for (std::uint32_t c = first_target - 1; c < n - 1; c += LosslessForward::kHeadRows) {
                const auto count = static_cast<std::int32_t>(std::min<std::uint32_t>(LosslessForward::kHeadRows, n - 1 - c));
                lossless_->head(static_cast<std::int32_t>(c), count, device_.stream);
                CUDA_CHECK(cudaStreamSynchronize(device_.stream));
                for (std::int32_t i = 0; i < count; ++i) {
                    consume(c + static_cast<std::uint32_t>(i), lossless_->logits() + static_cast<std::size_t>(i) * vocab_);
                }
            }
            return out;
        }
        // ScoreOptions::prompt_hidden_states: the call holding the last prompt position captures its column.
        if (options.prompt_hidden_states && score_hidden_.p == nullptr) {
            throw std::invalid_argument("Inkling 2: hidden states need a scoring Program off the lossless route");
        }
        // --dynamic-ablation: a templated prompt's gate reads every user message's end before the scored range, in order;
        // the window starts stock, and the first turn whose score reaches the threshold scores it again from position 0 with
        // lane 0's byte on (no scored position precedes the probe's call, so nothing read is discarded). The table is not
        // used: a scored prompt's turns are probed from the prompt itself. Its highest score, the probed turn that cut it.
        std::vector<GateTurn> gate_turns_at;
        if (gate_ != nullptr && options.prompt_templated) { gate_turns_at = gate_turns(tokens, first_target, {}, nullptr); }
        std::size_t gate_next = 0;
        double gate_max       = -std::numeric_limits<double>::infinity();
        std::optional<std::uint32_t> gate_trigger;
        std::uint32_t gate_stock = 0; // the positions the stock pass computed before the probe cut the window
        bool hidden_captured = false;
        // A failed forward leaves no capture armed for the calls that follow (as Flash-Next's scoring).
        struct Disarm {
            Forward& forward;
            bool& cut;
            ~Disarm() {
                forward.clear_hidden_capture();
                forward.clear_gate_capture();
                cut = false;
            }
        } disarm{forward_, score_cut_};
        score_cut_ = false;
        for (bool window_done = false; !window_done;) {
        window_done     = true;
        out             = ScoreResult{};
        next_logits     = 0;
        hidden_captured = false;
        CUDA_CHECK(cudaMemsetAsync(images_.p, 0, static_cast<std::size_t>(forward_.layout().lane_words) * 2, device_.stream));
        clear_windows(0);
        clear_unpackable(0);
        release_pages(0); // a failed window's pages, or the stock pass of a window the gate cut
        reserve_pages(0, lane_pages()); // lane 0 maps its pages as the window's calls reach them
        set_gate_byte(0, score_cut_);
        for (std::uint32_t at = 0; at < n - 1;) {
            std::uint32_t chunk = std::min<std::uint32_t>(o_.prefill_chunk, n - 1 - at);
            // A call holds at most one pending user turn's end (gate_turns_at), so it ends at the first it would pass.
            const bool turn_pending = !score_cut_ && gate_next < gate_turns_at.size();
            if (turn_pending) {
                const std::uint32_t p = gate_turns_at[gate_next].position;
                if (p >= at && p < at + chunk) { chunk = p - at + 1U; }
            }
            const std::optional<std::uint32_t> probe_at =
                turn_pending && gate_turns_at[gate_next].position >= at && gate_turns_at[gate_next].position < at + chunk
                    ? std::optional<std::uint32_t>(gate_turns_at[gate_next].position)
                    : std::nullopt;
            CallPlan call;
            call.first  = {0};
            call.prompt = true;
            for (std::uint32_t i = 0; i < chunk; ++i) {
                call.tokens.push_back(tokens[at + i]);
                call.lane.push_back(0);
                call.position.push_back(static_cast<std::int32_t>(at + i));
            }
            upload(call);
            // Positions at + i predict token at + i + 1; scored from first_target - 1 on.
            const std::int32_t from = at + chunk <= first_target - 1
                                          ? static_cast<std::int32_t>(chunk)
                                          : static_cast<std::int32_t>(std::max<std::int64_t>(0, std::int64_t{first_target} - 1 - at));
            const bool capture_hidden = options.prompt_hidden_states && first_target - 1 >= at && first_target - 1 < at + chunk;
            if (capture_hidden) {
                forward_.set_hidden_capture(static_cast<std::uint16_t*>(score_hidden_.p),
                                            static_cast<std::int32_t>(first_target - 1 - at));
            }
            if (probe_at) {
                forward_.set_gate_capture(gate_->layers, {{static_cast<std::int32_t>(*probe_at - at), gate_row(0)}});
            }
            // The final mix; the head runs below a slice of logits rows at a time.
            run_forward(from, 0, [&] { overlay_images(images, at, chunk); });
            forward_.clear_gate_capture();
            if (probe_at) {
                if (forward_.gate_captured() != gate_->layers.size()) {
                    throw std::logic_error("Inkling 2: the gate probe's rows were not captured once per layer");
                }
                CUDA_CHECK(cudaStreamSynchronize(device_.stream));
                check_moe_error();
                const double score = gate_score(gate_row(0));
                if (std::isfinite(score)) {
                    gate_max = std::max(gate_max, score);
                } else {
                    warn_gate_score();
                }
                gate_trigger = static_cast<std::uint32_t>(gate_next);
                ++gate_next;
                if (gate_max >= gate_->threshold(options.prompt_thinking)) { // one turn's is enough
                    forward_.clear_hidden_capture();
                    score_cut_  = true;
                    window_done = false;
                    gate_stock  = at + chunk;
                    break;
                }
                gate_trigger = std::nullopt;
            }
            if (capture_hidden) {
                forward_.clear_hidden_capture();
                const auto& counts = forward_.hidden_counts();
                if (std::any_of(counts.begin(), counts.end(), [](std::uint8_t c) { return c != 1; })) {
                    throw std::logic_error("Inkling 2: the scored prompt's hidden states were not captured once per layer");
                }
                hidden_captured = true;
            }
            if (options.argmax_only) {
                // Each slice's argmax on the device; the host reads only the ids (out.top_ids never reallocates).
                if (score_ids_.bytes == 0) { score_ids_ = DeviceBuffer(static_cast<std::size_t>(kMaxForwardColumns) * 4); }
                out.top_ids.resize(n - first_target);
                for (std::int32_t c = from; c < static_cast<std::int32_t>(chunk); c += kMaxForwardColumns) {
                    const std::int32_t count = std::min<std::int32_t>(kMaxForwardColumns, static_cast<std::int32_t>(chunk) - c);
                    forward_.head(c, count, device_.stream);
                    Tensor logits(forward_.buffers().logits, DType::FP32, {static_cast<std::int32_t>(vocab_), count});
                    Tensor ids(score_ids_.p, DType::I32, {count});
                    ops::argmax(logits, ids, static_cast<std::int32_t>(vocab_), device_.stream);
                    CUDA_CHECK(cudaMemcpyAsync(out.top_ids.data() + (at + static_cast<std::uint32_t>(c) + 1 - first_target),
                                               score_ids_.p, static_cast<std::size_t>(count) * 4, cudaMemcpyDeviceToHost,
                                               device_.stream));
                }
                at += chunk;
                continue;
            }
            for (std::int32_t c = from; c < static_cast<std::int32_t>(chunk); ++c) {
                const std::int32_t slice = (c - from) % kMaxForwardColumns;
                if (slice == 0) {
                    forward_.head(c, std::min<std::int32_t>(kMaxForwardColumns, static_cast<std::int32_t>(chunk) - c),
                                  device_.stream);
                    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
                }
                consume(at + static_cast<std::uint32_t>(c), forward_.buffers().logits + static_cast<std::size_t>(slice) * vocab_);
            }
            at += chunk;
        }
        }
        if (gate_ != nullptr && options.prompt_templated && gate_next > 0) { // at least one turn was probed
            out.ablation_gate = AblationGateDecision{
                .score = std::isfinite(gate_max) ? gate_max : std::numeric_limits<double>::quiet_NaN(),
                .threshold = gate_->threshold(options.prompt_thinking), .cut = score_cut_,
                .cut_prefill_tokens = score_cut_ ? n - 1 : 0U, .stock_prefill_tokens = score_cut_ ? gate_stock : 0U,
                .turn = score_cut_ ? gate_trigger : std::nullopt};
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        release_pages(0);
        // A stalled MoE call (under --a16-activations the prompt route runs the waiting kernels) left wrong expert
        // output in the window: the scores fail, as a sampled call does (finish_sample).
        check_moe_error();
        if (options.prompt_hidden_states) {
            if (!hidden_captured) { throw std::logic_error("Inkling 2: the scored prompt's last position was not captured"); }
            // [layers][H], the BF16 values widened exactly.
            const std::size_t values = static_cast<std::size_t>(c_.num_hidden_layers) * c_.hidden_size;
            std::vector<std::uint16_t> raw(values);
            CUDA_CHECK(cudaMemcpy(raw.data(), score_hidden_.p, values * 2, cudaMemcpyDeviceToHost));
            out.hidden_states.resize(values);
            out.hidden_state_layers = c_.num_hidden_layers;
            for (std::size_t i = 0; i < values; ++i) {
                const std::uint32_t bits = std::uint32_t{raw[i]} << 16U;
                std::memcpy(&out.hidden_states[i], &bits, sizeof(bits));
            }
        }
        if (unpackable_.p != nullptr) {
            CUDA_CHECK(cudaMemcpy(unpackable_seen_.data(), unpackable_.p, 4, cudaMemcpyDeviceToHost));
            if (unpackable_seen_[0] != kNoPosition) {
                clear_unpackable(0);
                throw std::runtime_error("Inkling 2: --kv-dtype bf16p: the prompt has a K or V row with no packed form "
                                         "(more than 14 exponents outside its window), so its scores would not be bf16's");
            }
        }
        return out;
    }

    // ---------------------------------------------------------------- diagnostics
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept {
        PhysicalUsageSnapshot out;
        for (const Lane& lane : lanes_) {
            if (lane.bound) { ++out.occupied.state_slots; }
        }
        out.occupied.main_kv_pages = request_pages();
        out.capacity.state_slots   = static_cast<std::uint32_t>(lanes_.size());
        out.capacity.main_kv_pages = plan_.kv_pages - 1; // the scratch page holds nothing
        return out;
    }

    [[nodiscard]] MemoryUsage memory_usage() const noexcept {
        MemoryUsage out;
        out.device.weights   = p_.model.device_weight_bytes();
        // As the Qwen3.5 family's: the pool less the pages only the prefix cache holds (its evictable blocks, `prefix`),
        // and of the rest the pages requests hold (every allocated page but the scratch page and those blocks: a lane's
        // own, and the cached blocks its row maps).
        const std::uint64_t cached = cache_only_pages();
        out.device.prefix    = cached * plan_.page_bytes;
        out.device.kv        = plan_.kv > out.device.prefix ? plan_.kv - out.device.prefix : 0U;
        out.device.kv_used   = std::uint64_t{request_pages()} * plan_.page_bytes;
        out.device.state     = plan_.state + plan_.io;
        out.device.workspace = plan_.workspace;
        out.device.adapter   = p_.adapter_bytes(); // --lora's factors and --ablate's direction (0 without them)
        out.device.cuda_graphs = graph_bytes_.load(std::memory_order_relaxed);
        // The plan's untaken share less what the graphs instantiated since took from it.
        const std::uint64_t since = out.device.cuda_graphs > reserved_graphs_ ? out.device.cuda_graphs - reserved_graphs_ : 0U;
        out.device.reserved       = reserved_bytes_ > since ? reserved_bytes_ - since : 0U;
        out.host.staging   = host_.size();
        return out;
    }

    [[nodiscard]] MemorySummary memory_summary() const noexcept {
        MemorySummary out;
        out.max_context      = o_.max_context;
        out.kv_capacity      = (plan_.kv_pages - 1U) * static_cast<std::uint32_t>(ops::inkling2::kKeyUnit); // the pool
                                                                                                          // the lanes share
        out.kv_cache         = kv_storage(o_.kv_codec);
        out.kv_payload_bytes = plan_.kv;
        out.cuda_graph_allowance_bytes = plan_.graphs;
        out.cuda_graph_measured_bytes  = graph_bytes_.load(std::memory_order_relaxed);
        out.adapter_bytes    = p_.adapter_bytes();
        return out;
    }

    const ProgramDevicePlan& device_plan() const noexcept { return plan_; }

private:
    // A DSpark round awaiting its commit: each row's anchor position (pending_firsts_), tokens (round_tokens_, a row
    // each kRowStride) and the count it licenses (row_counts_).
    // A drafted round's tokens a row each `stride` in round_tokens_: a drafter's block, or (`copy`) a copy round's one
    // row of up to kCopyStride.
    struct PendingDraft {
        bool active          = false;
        bool copy            = false;
        std::uint32_t stride = ops::inkling2::kDSparkBlock;
        // A tree round whose accepted path ran on a shadow lane: DFlash2's context takes its columns into the row's lane.
        bool shadow          = false;
    };
    static constexpr std::uint32_t kRowStride  = ops::inkling2::kDSparkBlock;
    static constexpr std::uint32_t kCopyStride = kMaxCopyDrafts + 1;
    enum class PendingKind : std::uint8_t { Prefill, Decode };

    SequenceHandle handle(std::uint32_t index) const {
        return ContractAccess::handle(this, index, lanes_[index].epoch);
    }
    [[nodiscard]] bool valid(SequenceHandle s) const noexcept {
        const std::uint32_t index = ContractAccess::lane(s);
        return ContractAccess::owner(s) == this && index < lanes_.size() && lanes_[index].bound &&
               lanes_[index].epoch == ContractAccess::epoch(s);
    }
    std::uint32_t lane_of(SequenceHandle s) const {
        if (!valid(s)) { throw std::logic_error("Inkling 2: a stale or foreign sequence"); }
        return ContractAccess::lane(s);
    }
    std::int32_t* lane_counts(std::uint32_t index) {
        return static_cast<std::int32_t*>(counts_.p) + static_cast<std::size_t>(index) * vocab_;
    }
    // `pausing`: the request's captures stay known (its ResumeState keeps their ids for a later withdrawal).
    void release(std::uint32_t index, bool pausing = false) noexcept {
        if (index < lanes_.size()) {
            release_prefix(index, pausing);
            release_pages(index);
            drop_prefill_events(lanes_[index]);
            lanes_[index] = Lane{};
            clear_failed_prefix();
            sweep_paused_captures();
            inkling2::testing::record_known_captures(prefix_ ? prefix_->known_captures() : 0U);
        }
    }
    // The capture ids of paused requests whose ResumeState is gone (the Engine dropped a request cancelled while
    // paused): forgotten (paused_captures_).
    void sweep_paused_captures() noexcept {
        std::erase_if(paused_captures_, [&](const PausedCaptures& p) {
            if (!p.owner.expired()) { return false; }
            if (prefix_) {
                for (const std::uint64_t id : p.ids) { prefix_->forget_capture(id); }
            }
            return true;
        });
    }
    // bf16p: forgets a lane's rows with no packed form (a new request, or rejected draft rows the next calls overwrite).
    // A fresh lane's quantized windows (BF16 windows are zeroed with its image).
    void clear_windows(std::size_t index) {
        for (const DeviceBuffer* window : {&window_codes_, &window_side_}) {
            if (window->bytes == 0) { continue; }
            const std::size_t bytes = window->bytes / physical_lanes_;
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(window->p) + index * bytes, 0, bytes, device_.stream));
        }
    }
    void clear_unpackable(std::uint32_t index) {
        if (unpackable_.p != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::uint32_t*>(unpackable_.p) + index, 0xFF, 4, device_.stream));
            unpackable_seen_[index] = kNoPosition;
        }
    }
    // A root start's lane state: the conv rings' history before position 0 zero, and the window's rows rewritten.
    void zero_lane_state(std::uint32_t index) {
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::uint16_t*>(images_.p) +
                                       static_cast<std::size_t>(index) * forward_.layout().lane_words,
                                   0, static_cast<std::size_t>(forward_.layout().lane_words) * 2, device_.stream));
        clear_windows(static_cast<std::size_t>(index));
    }

    // ---------------------------------------------------------------- --dynamic-ablation (docs/ablate.md)
    // Lane `index`'s cut byte (ResidualCut::lane_on), on the compute stream before its next call.
    void set_gate_byte(std::uint32_t index, bool cut) {
        if (gate_mask_.p == nullptr) { return; }
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::uint8_t*>(gate_mask_.p) + index, cut ? 1 : 0, 1, device_.stream));
    }
    // Clears the forward's gate capture when a prefill call leaves, a throw included (no later call copies a stale column).
    struct GateCaptureGuard {
        Forward& forward;
        ~GateCaptureGuard() { forward.clear_gate_capture(); }
    };
    // The probe's pinned rows of slot `slot` ([gate layers][H] BF16).
    [[nodiscard]] std::uint16_t* gate_row(std::uint32_t slot) const {
        return static_cast<std::uint16_t*>(gate_host_->data()) +
               static_cast<std::size_t>(slot) * gate_->layers.size() * c_.hidden_size;
    }
    // The column of a prefill unit of `chunk` positions that holds an undecided lane's gate position, or none.
    [[nodiscard]] std::optional<std::uint32_t> probe_column(const Lane& lane, std::uint32_t chunk) const {
        if (gate_ == nullptr) { return std::nullopt; }
        const std::optional<std::uint32_t> p = undecided_gate(lane);
        if (!p || *p < lane.processed || *p >= lane.processed + chunk) { return std::nullopt; }
        return *p - lane.processed;
    }
    // A probe's score (models/ablate/gate.h).
    [[nodiscard]] double gate_score(const std::uint16_t* rows) const {
        return ablate::gate_score(*gate_, rows, c_.hidden_size);
    }
    // The decisions of the lanes the call just run probed (lane lanes[s]'s row at gate_row(s)): the stream is
    // synchronized, each lane's gate committed (Cut when its score reaches the threshold). Returns how many were cut.
    std::uint32_t decide_gates(std::span<const std::uint32_t> lanes) {
        if (forward_.gate_captured() != lanes.size() * gate_->layers.size()) {
            throw std::logic_error("Inkling 2: the gate probe's rows were not captured once per lane and layer");
        }
        const auto wait = Clock::now();
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        wait_ns_ += elapsed_ns(wait);
        // A stalled MoE call left wrong expert output (finish_sample's check): no decision is read from it.
        check_moe_error();
        std::uint32_t cut = 0;
        for (std::size_t s = 0; s < lanes.size(); ++s) {
            Lane& lane           = lanes_[lanes[s]];
            const GateTurn turn  = lane.gate_pending.front();
            const double score   = gate_score(gate_row(static_cast<std::uint32_t>(s)));
            lane.gate_pending.erase(lane.gate_pending.begin());
            const std::size_t index = lane.gate_probed_turns++;
            // A turn's score is a function of the prompt's tokens through it, and so is the highest of the turns': the
            // table keeps that (a NaN adds nothing: a non-finite hidden state never reaches a threshold).
            if (std::isfinite(score)) {
                lane.gate_max = std::max(lane.gate_max, score);
                record_gate(turn.key, lane.gate_max);
            } else {
                warn_gate_score();
            }
            if (lane.gate_max >= gate_->threshold(lane.gate_thinking)) {
                lane.gate         = Lane::Gate::Cut; // one turn's is enough: the conversation stays cut
                lane.gate_trigger = static_cast<std::uint32_t>(index);
                lane.gate_decided = true;
            } else if (lane.gate_pending.empty()) {
                lane.gate         = Lane::Gate::Stock;
                lane.gate_decided = true;
            }
            cut += lane.gate == Lane::Gate::Cut ? 1U : 0U;
        }
        return cut;
    }
    // A probe that read a non-finite hidden state (the prompt's own activations): the request runs stock and its
    // decision reports the score as it is (a null in the request log).
    void warn_gate_score() const {
        if (o_.diagnostics.callback) {
            o_.diagnostics.callback(Diagnostic{.level   = DiagnosticLevel::Warning,
                                               .message = "Inkling 2: --dynamic-ablation read a non-finite gate score; "
                                                          "the request runs on the stock model"});
        }
    }
    // A Cut block key's extra and a prompt's cut extras (models/ablate/gate.h).
    static std::uint64_t cut_extra(std::uint64_t extra) noexcept { return ablate::cut_extra(extra); }
    static std::vector<std::uint64_t> cut_extras(std::vector<std::uint64_t> extras, std::uint32_t tokens) {
        return ablate::cut_extras(std::move(extras), tokens);
    }
    // The ends of a prompt of n tokens' user messages, ascending (each opened by <|message_user|> and ended by the first
    // <|end_message|> after it, before the next one), with their keys: FNV-1a over the prompt's ids through the end (the
    // same tokens, the same key; not a function of what else ran), then the position; an image whose first token is at or
    // before it adds the cumulative key of every such image (the frontend's). `image_keys`: one an image, in prompt order,
    // the cumulative key through it; empty without images.
    [[nodiscard]] std::vector<GateTurn> gate_turns(std::span<const TokenId> tokens, std::uint32_t n,
                                                   std::span<const std::uint64_t> image_keys,
                                                   const std::vector<PromptImage>* images) const {
        std::vector<GateTurn> out;
        std::uint64_t h    = 0xcbf29ce484222325ULL;
        std::size_t image  = 0;
        bool open          = false;
        for (std::uint32_t i = 0; i < n; ++i) {
            h ^= static_cast<std::uint32_t>(tokens[i]);
            h *= 0x100000001b3ULL;
            if (tokens[i] == o_.gate_user_token) { open = true; }
            if (!open || tokens[i] != o_.gate_end_token) { continue; }
            open = false;
            std::uint64_t key = h ^ (std::uint64_t{i} * 0x9E3779B97F4A7C15ULL);
            if (images != nullptr) {
                while (image < images->size() && (*images)[image].first_token <= i) { ++image; }
                if (image > 0) {
                    key ^= image_keys[image - 1];
                    key *= 0x100000001b3ULL;
                }
            }
            out.push_back({i, key});
        }
        return out;
    }
    using GateTable = ablate::GateTable; // the decision table (models/ablate/gate.h)
    void record_gate(std::uint64_t key, double score) { gate_table_.put(key, score); }
    // The table as the prefix cache file keeps it (--prefix-cache-file); empty without --dynamic-ablation.
    [[nodiscard]] std::vector<std::byte> gate_scores() const {
        return gate_ == nullptr ? std::vector<std::byte>{} : ablate::save_gate_scores(*gate_, gate_table_);
    }
    // The scores a prefix cache file kept, into the (new) table; another gate's are ignored.
    void take_gate_scores(std::span<const std::byte> bytes) noexcept {
        if (gate_ != nullptr) { (void)ablate::load_gate_scores(*gate_, bytes, gate_table_); }
    }
    // A request its probe cut, in place (the Engine keeps its sequence): its stock pass's pins, captures and pages go
    // (its blocks and landed snapshots stay the cache's: the stock model's state), its keys become the cut's, its state
    // a root start's (or an earlier cut turn's snapshot) with its lane's byte on, and it prefills its prompt again from
    // there. Its admission terms (reused_prompt) stay; the positions the Engine was told of go back to where the cut
    // pass starts (PrefillProgress::rewound_prompt_tokens, the return value), so the Engine sees the same prompt, not yet
    // complete, and the cut pass's progress. The caller synchronized the stream (decide_gates).
    [[nodiscard]] std::uint32_t restart_cut(std::uint32_t index) {
        namespace pc = runtime::prefix_cache;
        Lane& lane   = lanes_[index];
        settle_prefill_events(lane, true);
        const bool reuse                  = lane.prefix.reuse;
        std::vector<std::uint64_t> extras = lane.prefix.extras;
        release_prefix(index);
        release_pages(index);
        const std::span<const TokenId> prompt(lane.tokens.data(), lane.prompt_tokens);
        lane.prefix.resume.reset(); // the stock pass's source: the cut pass resumes from its own (bind_cut_source)
        lane.prefix.reuse  = reuse && prefix_ != nullptr && !prefix_failed_;
        lane.prefix.saves  = prefix_saves_;
        lane.prefix.extras = cut_extras(std::move(extras), lane.prompt_tokens);
        lane.prefix.hashes = pc::block_lookup_hashes(prompt, lane.prefix.extras);
        lane.prefix.base   = 0;
        lane.processed     = 0;
        lane.replay        = false;
        lane.gate_recompute = true;
        set_gate_byte(index, true);
        clear_unpackable(index);
        if (lane.penalties) {
            CUDA_CHECK(cudaMemsetAsync(lane_counts(index), 0, static_cast<std::size_t>(vocab_) * 4, device_.stream));
        }
        // An earlier cut turn's state (a conversation the gate cut before) serves as a resume's would; else a root start.
        if (!(lane.prefix.reuse && bind_cut_source(index))) { zero_lane_state(index); }
        if (lane.prefix.reuse) {
            plan_lane_taps(index, prompt, lane.prefix.hashes, lane.prefix.extras, lane.tap_hints, lane.images);
        }
        const std::uint32_t told = lane.counted;
        lane.gate_stock_tokens   = told - std::min(told, lane.reused_prompt); // the stock pass's positions, replays apart
        lane.counted             = std::max(lane.processed, lane.reused_prompt);
        lane.timed               = lane.processed; // the cut pass is timed from its first position
        return told > lane.counted ? told - lane.counted : 0U;
    }

    // A prompt call's positions (the call just advanced `lane.processed` by `chunk`) that a Cut request's second
    // prefill computed below the frontier the Engine was told of, and had not computed before in this pass
    // (PrefillProgress::recut_prompt_tokens). 0 for every other call, whose `timed` and `counted` are equal.
    // A prompt call's positions (before it advances `lane.processed` by `chunk`) its pass had not computed: those past
    // the timed mark. A resume's rebuild below the mark computes nothing new (AblationGateDecision::cut_prefill_tokens).
    [[nodiscard]] static std::uint32_t new_positions(const Lane& lane, std::uint32_t chunk) noexcept {
        const std::uint32_t end = lane.processed + chunk;
        return end > lane.timed ? end - std::max(lane.processed, lane.timed) : 0U;
    }

    [[nodiscard]] static std::uint32_t recut_positions(const Lane& lane, std::uint32_t chunk) noexcept {
        const std::uint32_t from = std::max(lane.processed - chunk, lane.timed);
        const std::uint32_t to   = std::min(lane.processed, lane.counted);
        return to > from ? to - from : 0U;
    }

    // restart_cut's source: the deepest cut snapshot the cache holds for the lane's prompt, on its cut keys, never
    // root-anchored (a snapshot within the first block is keyed by its tokens alone, so it may be a stock request's),
    // outside the prompt's images, with its image and path in the cache's Device or Host tier (an SSD-only one is not
    // promoted here), bound with the pages the pool gives now (none taken from other lanes). False: nothing bound.
    [[nodiscard]] bool bind_cut_source(std::uint32_t index) {
        namespace pc = runtime::prefix_cache;
        Lane& lane   = lanes_[index];
        if (!prefix_ || prefix_failed_) { return false; }
        prefix_->poll();
        pc::PrefixCacheIndex& cache = prefix_->index();
        const std::span<const TokenId> prompt(lane.tokens.data(), lane.prompt_tokens);
        const pc::MatchResult match = cache.match(prompt, lane.prefix.hashes, lane.prefix.extras, lane.prompt_tokens);
        const auto spans = image_spans(lane.images);
        const pc::MatchCandidate* best = nullptr;
        for (const pc::MatchCandidate& c : match.candidates) {
            if (c.path_blocks == 0 || c.filling_blocks != 0 || c.ssd_bytes != 0 || c.ssd_only_blocks != 0 ||
                excluded(spans, c.frontier) || c.frontier >= lane.prompt_tokens) {
                continue;
            }
            if (best == nullptr || c.frontier > best->frontier) { best = &c; }
        }
        if (best == nullptr || !cache.valid(best->snapshot)) { return false; }
        QuoteImpl quote;
        quote.snapshot = best->snapshot;
        quote.frontier = best->frontier;
        quote.path.assign(match.path.begin(), match.path.begin() + best->path_blocks);
        const std::uint32_t k     = quote.frontier / pc::kBlockTokens;
        const pc::SnapshotView view = cache.snapshot(quote.snapshot);
        if (view.frontier != quote.frontier || quote.path.size() != k || view.host != pc::CopyState::Resident ||
            k == 0 || view.anchor != quote.path.back()) {
            return false;
        }
        std::uint32_t host_only = 0;
        for (const pc::NodeRef node : quote.path) {
            if (!cache.valid(node)) { return false; }
            const pc::NodeView n = cache.node(node);
            if (n.device == pc::CopyState::Filling || (n.device != pc::CopyState::Resident && n.host != pc::CopyState::Resident)) {
                return false;
            }
            host_only += n.device != pc::CopyState::Resident ? 1U : 0U;
        }
        pc::PathPin pins(cache, quote.path); // held through the room-making below
        const std::uint64_t end = std::min<std::uint64_t>(lane.prompt_tokens, std::uint64_t{quote.frontier} + o_.prefill_chunk);
        const std::uint32_t own  = pages_through(end) > k ? pages_through(end) - k : 0U;
        const std::uint32_t need = own + host_only;
        if (pool_->available_pages() < need && (!room_possible(index, need) || !make_room(need))) { return false; }
        reserve_pages(index, own);
        bind_snapshot(index, quote, k);
        (void)pins.release(); // the lane's now (released with it)
        return true;
    }
    static GenerationTimings timings(const Lane& lane) {
        GenerationTimings out;
        // The prompt calls' device time (settle_prefill_events); host time only for a request with none timed (one
        // resumed past its prompt, whose first binding's time the ResumeState kept).
        out.prefill_seconds = static_cast<double>(lane.prefill_device_ns != 0 ? lane.prefill_device_ns : lane.prefill_ns) * 1e-9;
        out.decode_seconds       = static_cast<double>(lane.decode_ns) * 1e-9;
        out.decode_share_seconds = static_cast<double>(lane.decode_share_ns) * 1e-9;
        return out;
    }
    // The unit's time since `start`: the device waits it made (wait_ns_, taken) and the rest as host time.
    runtime::ExecutionTiming timing_since(Clock::time_point start) {
        runtime::ExecutionTiming t;
        const std::uint64_t total = elapsed_ns(start);
        t.device_wait_ns          = std::min(wait_ns_, total);
        t.submit_host_ns          = total - t.device_wait_ns;
        wait_ns_                  = 0;
        return t;
    }

    // The call plan through the next staging slot: a slot is rewritten only once the copies that read it ran (calls
    // queue without a host wait between them). `map` (every call but a graph's capture, whose lanes are free) first maps
    // the pages the call's columns write (map_call_pages).
    void upload(const CallPlan& call, bool map = true) {
        // --dynamic-ablation: whether the call runs the cut instances (run_forward).
        if (gate_ != nullptr) {
            call_cut_ = o_.causal_scoring ? score_cut_
                                          : std::any_of(call.lane.begin(), call.lane.end(), [&](std::int32_t l) {
                                                return lanes_[static_cast<std::size_t>(l)].gate == Lane::Gate::Cut;
                                            });
        }
        if (map) {
            map_call_pages(call);
            if (prefix_) { order_after_cache(call); }
        }
        slot_ = (slot_ + 1) % kStagingSlots;
        if (slot_used_[slot_]) { CUDA_CHECK(cudaEventSynchronize(slot_events_[slot_])); }
        forward_.upload(call, staging_ + slot_ * forward_.upload_words(), device_.stream);
        CUDA_CHECK(cudaEventRecord(slot_events_[slot_], device_.stream));
        slot_used_[slot_] = true;
    }

    // ---------------------------------------------------------------- KV pages
    // The full visits' pages (core/paged_kv_cache.h), one pool the lanes share: a lane reserves the pages of its next unit
    // (a binding its first, reserve_units each one after) and maps its leading pages from that reservation as its calls
    // first write a position in them; its block-table row names the scratch page past them (a row past a lane's frontier
    // is never read). The row's publications are ordered on the compute stream ahead of the call that reads them.
    [[nodiscard]] std::uint32_t lane_pages() const noexcept { return tables_->logical_page_capacity(); }

    // Reserves `pages` beyond the path's blocks for a lane that holds none (a binding, whose make_room left them free;
    // lane 0's whole context for a scoring window).
    void reserve_pages(std::uint32_t lane, std::uint32_t pages) {
        LaneKv& kv = kv_lanes_[lane];
        if (kv.reservation.valid() || kv.mapped != 0) { throw std::logic_error("Inkling 2: the lane holds KV pages"); }
        if (pages == 0) {
            kv.reservation = pool_->make_empty_reservation();
            return;
        }
        if (!make_room(pages)) { throw std::logic_error("Inkling 2: the KV pool cannot hold the lane's pages"); }
        std::optional<DeviceKVPageReservation> reserved = pool_->reserve(pages);
        if (!reserved) { throw std::logic_error("Inkling 2: the KV pool cannot hold the lane's pages"); }
        kv.reservation = std::move(*reserved);
    }

    // Grows a lane's reservation so its mapped and reserved pages cover positions [0, end): from free pages, or from
    // what the cache can give up. False when the other lanes hold the rest (`missing`: the pages short).
    [[nodiscard]] bool grow_lane(std::uint32_t lane, std::uint64_t end, std::uint32_t& missing) {
        LaneKv& kv               = kv_lanes_[lane];
        const std::uint32_t need = pages_through(end);
        const std::uint32_t have = kv.mapped + (kv.reservation.valid() ? kv.reservation.pages() : 0U);
        if (need <= have) { return true; }
        const std::uint32_t more = need - have;
        if (pool_->available_pages() < more) { (void)make_room(more); }
        if (pool_->available_pages() < more) {
            missing = more - pool_->available_pages();
            return false;
        }
        if (!kv.reservation.valid()) {
            std::optional<DeviceKVPageReservation> reserved = pool_->reserve(more);
            if (!reserved) { throw std::logic_error("Inkling 2: the KV pool refused free pages"); }
            kv.reservation = std::move(*reserved);
        } else {
            pool_->resize_reservation(kv.reservation, kv.reservation.pages() + more);
        }
        return true;
    }

public:
    // Each unit's lane takes the pages its next call writes: a prompt chunk, a replay call, a decode round (a DSpark
    // round's block rows) or forced tokens and the round after them.
    runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units) {
        runtime::ResourceReservation out;
        for (const ExecutionUnit& unit : units) {
            const std::uint32_t index = lane_of(unit.sequence);
            const Lane& lane          = lanes_[index];
            const std::uint64_t pending = lane.tokens.size();
            std::uint64_t end           = lane.processed;
            switch (unit.kind) {
            case ExecutionUnitKind::Prefill:
                end = std::min<std::uint64_t>(lane.prompt_tokens, std::uint64_t{lane.processed} + o_.prefill_chunk);
                break;
            case ExecutionUnitKind::Replay:
                end = lane.replay_target;
                break;
            case ExecutionUnitKind::Decode:
                end = std::max<std::uint64_t>(pending, std::uint64_t{lane.processed} + round_positions());
                break;
            case ExecutionUnitKind::Control:
                end = std::max<std::uint64_t>(pending + unit.tokens, std::uint64_t{lane.processed} + round_positions());
                break;
            case ExecutionUnitKind::Normalize: continue;
            }
            std::uint32_t missing = 0;
            if (!grow_lane(index, end, missing)) {
                out.shortage.main_kv_pages = std::max(1U, missing);
                return out;
            }
        }
        out.reserved = true;
        return out;
    }

private:

    // Maps every page the call's columns write (each lane's positions through its last column).
    void map_call_pages(const CallPlan& call) {
        std::array<std::int32_t, kMaximumConcurrency> end{};
        end.fill(0);
        for (std::size_t i = 0; i < call.lane.size(); ++i) {
            const auto lane = static_cast<std::size_t>(call.lane[i]);
            end[lane]       = std::max(end[lane], call.position[i] + 1);
        }
        for (std::uint32_t lane = 0; lane < lanes_.size(); ++lane) { map_lane_pages(lane, end[lane]); }
    }

    // Maps a lane's pages through position `end` (exclusive): a call's writes, or a draft's block rows.
    void map_lane_pages(std::uint32_t lane, std::int32_t end) {
        LaneKv& kv      = kv_lanes_[lane];
        const auto need = static_cast<std::uint32_t>((end + ops::inkling2::kKeyUnit - 1) / ops::inkling2::kKeyUnit);
        if (need <= kv.mapped) { return; }
        // A page past the reservation would leave the row naming the scratch page: the unit reserved too little.
        if (need > lane_pages() || !kv.reservation.valid() || need - kv.mapped > kv.reservation.pages()) {
            throw std::logic_error("Inkling 2: a call writes past its lane's reserved pages");
        }
        std::vector<DeviceKVPageHandle> fresh;
        fresh.reserve(need - kv.mapped);
        for (std::uint32_t p = kv.mapped; p < need; ++p) {
            kv.pages[p] = pool_->materialize_one(kv.reservation);
            fresh.push_back(kv.pages[p].handle());
        }
        tables_->publish(kv_rows_[lane].handle(), kv.mapped, std::span<const DeviceKVPageHandle>(fresh), device_.stream);
        kv.mapped = need;
    }

    // Returns a lane's pages and reservation to the pool, after any capture still reading one of them (a tap's tail).
    // Its row keeps naming the pages until its next binding's calls publish theirs: only a lane's own calls read its row,
    // and the compute stream runs its last call before any writer of a page it held.
    void release_pages(std::uint32_t lane) noexcept {
        if (lane >= kv_lanes_.size()) { return; }
        LaneKv& kv = kv_lanes_[lane];
        if (prefix_) {
            try {
                prefix_->order_page_reuse(std::span<const DeviceKVPageLease>(kv.pages).first(kv.mapped));
            } catch (...) {}
        }
        // The row names the scratch page again before its pages go: no later write through it (a draft's block rows,
        // a stale entry) can reach a page another lane or the cache holds.
        if (kv.mapped != 0) {
            try {
                tables_->publish_repeated(kv_rows_[lane].handle(), scratch_.handle(), kv.mapped, device_.stream);
            } catch (...) {}
        }
        for (std::uint32_t p = 0; p < kv.mapped; ++p) { (void)kv.pages[p].release(); }
        kv.mapped = 0;
        kv.reservation.release();
    }

    // The pool's pages only the prefix cache holds: its blocks no lane maps (a lane pins the blocks its row maps), and
    // those only an in-flight Host write holds (a finished prompt's blocks while their copies land), as room_possible
    // counts them.
    [[nodiscard]] std::uint32_t cache_only_pages() const noexcept {
        if (!prefix_) { return 0; }
        const runtime::prefix_cache::PrefixCacheIndex& cache = prefix_->index();
        return std::min(cache.device_evictable_blocks() + cache.device_transfer_held_blocks(), pool_->allocated_pages());
    }
    // The pool's pages requests hold: every allocated page (a lane's own, a cached block, a snapshot's tail) but the
    // scratch page and the cache's own. A published block stays a request's while its lane maps it.
    [[nodiscard]] std::uint32_t request_pages() const noexcept {
        const std::uint32_t allocated = pool_->allocated_pages();
        const std::uint32_t other     = 1U + cache_only_pages(); // the scratch page
        return allocated > other ? allocated - other : 0U;
    }

public:
    // What the start planned for the Program and the Program did not allocate (MemoryUsage::Device::reserved): set once
    // the Program is built, from the free device memory before and after.
    void set_reserved_bytes(std::uint64_t bytes) noexcept {
        reserved_bytes_  = bytes;
        reserved_graphs_ = graph_bytes_.load(std::memory_order_relaxed); // the startup graphs are in what was taken
    }

    // ---------------------------------------------------------------- prefix cache (prefix_cache.h)
public:
    runtime::prefix_cache::PersistResult attach_prefix_cache_file(const std::filesystem::path& path, std::string fingerprint,
                                                                  const StartupObserver& observer) {
        if (!prefix_) { return {.message = "the prefix cache is not enabled"}; }
        if (path.empty()) { throw std::invalid_argument("prefix cache file path is empty"); }
        // The turn scores of --dynamic-ablation come back with the cache (gate_scores): the conversations it holds need no
        // probe of the turns they were read for.
        runtime::prefix_cache::PersistResult loaded = prefix_->load(
            path, fingerprint, observer, [this](std::span<const std::byte> bytes) { take_gate_scores(bytes); });
        prefix_file_         = path;
        prefix_fingerprint_  = std::move(fingerprint);
        prefix_saved_writes_ = prefix_->counters().host_write_bytes;
        return loaded;
    }

    // The periodic save: only when the Host tier was written since the last one. Copies land first (the save reads
    // the slabs; lanes mapping a path do not matter).
    std::optional<runtime::prefix_cache::PersistResult> save_prefix_cache_now(const CancellationView& abandoned) {
        if (!prefix_ || prefix_file_.empty() || prefix_->counters().host_write_bytes == prefix_saved_writes_) {
            return std::nullopt;
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        prefix_->drain();
        // Withdrawn entries another lane pinned until now never reach the file (hybrid-prefix-cache-spec §7.8).
        if (!prefix_withdrawal_.empty()) { (void)prefix_->index().withdraw(prefix_withdrawal_); }
        const std::uint64_t written                 = prefix_->counters().host_write_bytes;
        runtime::prefix_cache::PersistResult saved =
            prefix_->save(prefix_file_, prefix_fingerprint_, abandoned, gate_scores());
        if (saved.ok) {
            prefix_saved_writes_ = written;
            ++prefix_saves_;
        }
        return saved;
    }

    // After every lane is released (shutdown_cleanup): copies land, then the save reads the slabs.
    void save_prefix_cache_for_shutdown() noexcept {
        if (!prefix_ || prefix_file_.empty()) { return; }
        try {
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            prefix_->drain();
            if (!prefix_withdrawal_.empty()) { (void)prefix_->index().withdraw(prefix_withdrawal_); }
            const PrefixCacheSaveControl& control = o_.prefix_save;
            if (!control.begin()) {
                prefix_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = "abandoned before it began"};
                return;
            }
            struct Ended {
                const PrefixCacheSaveControl& control;
                bool saved = false;
                ~Ended() { control.end(saved); }
            } ended{control};
            prefix_shutdown_save_ =
                prefix_->save(prefix_file_, prefix_fingerprint_, CancellationView([&control] { return control.abandoned(); }),
                              gate_scores());
            ended.saved = prefix_shutdown_save_->ok;
        } catch (const std::exception& error) {
            prefix_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = error.what()};
        } catch (...) { prefix_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = "unknown error"}; }
    }

    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> prefix_shutdown_save() const {
        return prefix_shutdown_save_;
    }

    [[nodiscard]] std::uint64_t prefix_epoch() const noexcept { return prefix_ ? prefix_->index().snapshot_epoch() : 0U; }

    // The snapshot each queued request would resume from now, in queue order (paused requests first): a paused one's
    // deepest state of its ledger up to its frontier, as its resume binds it (its pause's endpoint while cached), a fresh
    // one's as its admission chooses.
    void hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes) {
        if (!prefix_ || prefix_failed_) { return; }
        if (resumes.size() != queue.size()) { throw std::logic_error("Inkling 2: queue holds need one resume entry a request"); }
        namespace pc                = runtime::prefix_cache;
        pc::PrefixCacheIndex& index = prefix_->index();
        std::vector<pc::SnapshotRef> holds;
        for (std::size_t entry = 0; entry < queue.size() && holds.size() < pc::kMaxQueueHolds; ++entry) {
            const RequestBasePlan* base = queue[entry];
            if (base == nullptr || base->impl_ == nullptr || !base->impl_->reuse) { continue; }
            const BasePlanImpl& b    = *base->impl_;
            const ResumeStateImpl* r = ContractAccess::resume_impl(resumes[entry]);
            const std::vector<TokenId>& tokens = r != nullptr ? r->lane.tokens : b.tokens;
            const auto n = r != nullptr ? std::min<std::uint32_t>(static_cast<std::uint32_t>(tokens.size()), r->target + 1U)
                                        : static_cast<std::uint32_t>(tokens.size());
            pc::MatchResult match = index.match(tokens, r != nullptr ? r->lane.prefix.hashes : b.block_hashes,
                                                r != nullptr ? r->lane.prefix.extras : b.block_extras, n);
            const auto spans = image_spans(r != nullptr ? r->lane.images : b.images);
            std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) { return excluded(spans, c.frontier); });
            if (match.candidates.empty()) { continue; }
            if (r != nullptr) {
                const auto deepest = std::max_element(match.candidates.begin(), match.candidates.end(),
                                                      [](const pc::MatchCandidate& a, const pc::MatchCandidate& c) {
                                                          return a.frontier < c.frontier;
                                                      });
                holds.push_back(deepest->snapshot);
            } else if (const pc::AdmissionChoice choice = index.choose(match, n); choice.candidate) {
                holds.push_back(match.candidates[*choice.candidate].snapshot);
            }
        }
        index.set_queue_holds(holds);
    }
    bool prefix_poll_storage() { return prefix_ && prefix_->poll_ssd(); }
    [[nodiscard]] bool prefix_ssd_wait() const noexcept { return prefix_ssd_wait_; }
    [[nodiscard]] bool prefix_storage_due() const noexcept { return prefix_ && prefix_->ssd_due(); }
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> prefix_storage_retry_at() const noexcept {
        return prefix_ ? prefix_->ssd_retry_at() : std::nullopt;
    }

    // ---- RAM pressure (Program::start_ram_resize, runtime::expert_offload::RamMonitor) ----
    // As Qwen3.8-Flash-Next's (qwen4 ram_pressure.cpp maintain_ram), for the one RAM tier this Program has: the
    // prefix cache's Host tier.
    void set_maintenance_waker(std::function<void()> waker) {
        const std::lock_guard<std::mutex> lock(waker_mutex_);
        if (ram_) { ram_->set_waker(waker); }
        waker_ = std::move(waker);
    }

    void start_ram_resize(std::uint64_t reserve_bytes, bool trim_host_tier) {
        if (!prefix_) { return; }
        ram_ = std::make_unique<runtime::expert_offload::RamMonitor>(reserve_bytes, device_.device,
                                                                     inkling2::testing::ram_available());
        ram_->set_room(prefix_->host_tier_shrinkable_bytes(), prefix_->host_tier_growable_bytes());
        ram_reserve_ = reserve_bytes;
        ram_trim_    = trim_host_tier;
        ram_->set_busy(ram_trim_); // the first maintenance trims
        const std::lock_guard<std::mutex> lock(waker_mutex_);
        if (waker_) { ram_->set_waker(waker_); }
    }

    // The Host tier's resize, idle (maintain) and between rounds while requests run (maintain_busy). It advances the
    // resize under way (the tier commits its moves and links or releases its chunks as the monitor's worker finishes
    // them) and, with none under way, starts the one the monitor finds due: a release of whole chunks (the lowest-valued
    // entries go, the rest are copied below the cut), or a growth of one step. A release is logged once complete, the
    // growth steps together once they stop.
    void maintain_ram(bool idle) {
        if (!ram_ || !prefix_) { return; }
        HostMemoryWorker& worker = ram_->worker();
        if (prefix_->host_resizing()) {
            const runtime::prefix_cache::HostSlabStore::Progress step = prefix_->step_host_resize(worker);
            if (ram_resize_) { ram_resize_->prefix += step.released + step.grown; }
            // Landed moves wait only for the restores in flight, which this round finishes: the next step before the
            // next round.
            if (step.waiting && !idle) { ram_->poke(); }
        }
        const bool busy = prefix_->host_resizing();
        ram_->set_busy(busy);
        if (busy) { return; }
        if (ram_resize_) {
            const RamResize done = *std::exchange(ram_resize_, std::nullopt);
            const bool more      = ram_->resized(done.release || done.prefix == 0, prefix_->host_tier_shrinkable_bytes(),
                                                 prefix_->host_tier_growable_bytes());
            if (done.trim) {
                report_trim(done.asked_at, done.prefix);
            } else if (done.release) {
                report_ram(true, done.asked_at, done.prefix);
            } else {
                ram_grown_ += done.prefix;
                if (!more) { report_ram(false, ram_->available(), std::exchange(ram_grown_, 0)); }
            }
            return; // the next step, if due, at the wake resized() asked for
        }
        if (ram_trim_ && trim_host_tier(worker)) { return; }
        if (!idle && !ram_->due()) { return; }
        const runtime::expert_offload::RamDecision decision =
            ram_->decide(prefix_->host_tier_shrinkable_bytes(), prefix_->host_tier_growable_bytes());
        if (decision.grow == 0) { report_ram(false, ram_->available(), std::exchange(ram_grown_, 0)); }
        if (decision.release == 0 && decision.grow == 0) { return; }
        // The monitor hears back (resized) after every decision, one the tier could not start included.
        const RamResize resize{.release = decision.release != 0, .asked_at = ram_->available()};
        if (decision.release != 0) {
            (void)prefix_->begin_host_release(decision.release, worker);
        } else {
            (void)prefix_->begin_host_growth(std::min(decision.grow, runtime::expert_offload::RamControl::kStepBytes),
                                             worker);
        }
        ram_resize_ = resize;
        ram_->set_busy(true);
    }

    // Once, at the first maintenance after the start (the Engine is ready): an automatic Host tier was sized from the
    // start's plan, and the process holds more than the plan counts once it runs (its CUDA context, the driver's copy
    // of its code, runtime buffers), so it gives back what keeps less than --ram-free-mib available, whole chunks, to
    // leave the reserve free as auto promises. Whether a release started.
    bool trim_host_tier(HostMemoryWorker& worker) {
        ram_trim_                     = false;
        const std::uint64_t available = ram_->measure();
        if (available >= ram_reserve_) { return false; }
        if (prefix_->begin_host_release(ram_reserve_ - available, worker) == 0) { return false; }
        ram_resize_ = RamResize{.release = true, .trim = true, .asked_at = available};
        ram_->set_busy(true);
        return true;
    }
    void report_trim(std::uint64_t available, std::uint64_t prefix) const {
        if (prefix == 0) { return; }
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        char text[256];
        std::snprintf(text, sizeof(text),
                      "RAM after the start: %.1f GiB available, under --ram-free-mib %.1f GiB: the automatic prefix "
                      "cache gave back %.2f GiB",
                      static_cast<double>(available) / kGiB, static_cast<double>(ram_reserve_) / kGiB,
                      static_cast<double>(prefix) / kGiB);
        report(DiagnosticLevel::Info, text);
    }
    // A release with the reading that asked for it; a growth with what is available after it.
    void report_ram(bool release, std::uint64_t available, std::uint64_t prefix) const {
        if (prefix == 0) { return; }
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        char text[256];
        if (release) {
            std::snprintf(text, sizeof(text), "RAM pressure: %.1f GiB available; the prefix cache gave back %.1f GiB",
                          static_cast<double>(available) / kGiB, static_cast<double>(prefix) / kGiB);
        } else {
            std::snprintf(text, sizeof(text),
                          "RAM freed: the prefix cache took back %.1f GiB (%.1f GiB in RAM now); %.1f GiB available",
                          static_cast<double>(prefix) / kGiB, static_cast<double>(prefix_->pinned_bytes()) / kGiB,
                          static_cast<double>(available) / kGiB);
        }
        report(DiagnosticLevel::Info, text);
    }
    void report(DiagnosticLevel level, const char* text) const noexcept {
        if (!o_.diagnostics.callback) { return; }
        try {
            o_.diagnostics.callback(Diagnostic{.level = level, .message = text});
        } catch (...) {}
    }

    [[nodiscard]] HybridPrefixCacheStats prefix_stats() const noexcept {
        HybridPrefixCacheStats out;
        if (!prefix_) { return out; }
        const runtime::prefix_cache::PrefixIndexStats s = prefix_->index().stats();
        const prefix::PrefixCacheCounters& c          = prefix_->counters();
        out.nodes                   = s.nodes;
        out.snapshots               = s.snapshots;
        out.device_resident_blocks  = s.device_resident_blocks;
        out.device_evictable_blocks = s.device_evictable_blocks;
        out.host_slabs              = s.host_slab_limit; // in service now (host_free_slabs' bound): a resize moves it
        out.host_free_slabs         = s.host_free_slabs;
        out.host_slab_bytes         = prefix_->host_layout().slab_bytes;
        out.snapshot_hits           = s.snapshot_hits;
        out.reused_tokens           = c.reused_tokens;
        out.blocks_inserted         = c.blocks_inserted;
        out.blocks_reattached       = c.blocks_reattached;
        out.blocks_duplicate        = c.blocks_duplicate;
        out.taps_created            = c.taps_created;
        out.taps_skipped            = c.taps_skipped;
        out.host_image_writes       = c.host_image_writes;
        out.host_block_writes       = c.host_block_writes;
        out.host_image_restores     = c.host_image_restores;
        out.host_block_restores     = c.host_block_restores;
        out.host_write_bytes        = c.host_write_bytes;
        out.host_restore_bytes      = c.host_restore_bytes;
        out.evicted_blocks          = s.device_block_evictions;
        out.host_snapshot_evictions = s.host_snapshot_evictions;
        out.host_dead_reclaims      = s.host_dead_reclaims;
        out.unbacked_node_losses    = s.unbacked_node_losses;
        out.ssd = runtime::prefix_cache::ssd_tier_stats(prefix_->ssd(), s, prefix_->host_layout().slab_bytes,
                                                        prefix_->index().config().ssd_slabs);
        return out;
    }

private:

    // A call of lanes whose image a restore is still writing, or a capture still reading, runs after it (the compute
    // stream waits: the call writes the image's rings).
    void order_after_cache(const CallPlan& call) {
        for (std::uint32_t lane = 0; lane < lanes_.size(); ++lane) {
            if (std::find(call.lane.begin(), call.lane.end(), static_cast<std::int32_t>(lane)) == call.lane.end()) { continue; }
            Lane::Prefix& p = lanes_[lane].prefix;
            if (p.restore) {
                prefix_->order_after_restore(*p.restore, device_.stream);
                p.restore.reset();
            }
            if (p.capture != 0) {
                for (const cudaEvent_t event : prefix_->capture_events(p.capture)) {
                    CUDA_CHECK(cudaStreamWaitEvent(device_.stream, event, 0));
                }
                p.capture = 0;
            }
        }
    }

    // The positions an image captured after a call ending at `end` serves (state_image's rings: the conv rings hold 32
    // positions, of which a frontier reads its 3 before; the drafter's Markov ring 16, of which it reads 1).
    // DFlash2's rings hold exactly the window: a capture past the tap would lose the tap's oldest keys, so none.
    [[nodiscard]] std::uint32_t capture_reach() const noexcept { return drafter_ ? 15U : dflash2_ ? 0U : 29U; }

    // After a prompt (or replay) call: the lane's full blocks the call completed are published, then each tap the call
    // reached is captured. Shared keys hold prompt-computed state only (a resumed request's output equals a cold one's);
    // a replay's decode-route blocks take their private keys (pause_keys).
    void publish_prefill(std::uint32_t idx) {
        Lane& lane = lanes_[idx];
        namespace pc     = runtime::prefix_cache;
        Lane::Prefix& p  = lane.prefix;
        if (!prefix_ || !p.reuse || prefix_failed_) { return; }
        const std::uint32_t end = lane.processed;
        publish_blocks(idx, end);
        if (!p.reuse) { return; }
        // Each tap the call reached: at its own position when the image serves it, else (a flexible tap the call passed)
        // at the call's end; never the prompt's last position (one token is always prefilled).
        const auto n = static_cast<std::uint32_t>(lane.prompt_tokens);
        while (!p.taps.empty() && p.taps.front().position <= end) {
            const pc::PlannedTap tap = p.taps.front();
            p.taps.erase(p.taps.begin());
            std::uint32_t F = tap.position + capture_reach() >= end ? tap.position : end;
            F               = std::min(F, n - 1U);
            if (F <= p.base || std::find(p.frontiers.begin(), p.frontiers.end(), F) != p.frontiers.end()) { continue; }
            if (F != tap.position && excluded(image_spans(lane.images), F)) { continue; } // moved into an image
            capture_tap(idx, F, tap.boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap);
        }
    }

    // The lane's full blocks below `end` not yet on its path, each keyed by its block hash (the cache takes the lane's
    // page unless an identical block is mapped elsewhere). bf16p: a row with no packed form fails the request, and
    // nothing it reached is published (reuse goes off).
    void publish_blocks(std::uint32_t idx, std::uint32_t end) {
        Lane& lane = lanes_[idx];
        namespace pc     = runtime::prefix_cache;
        Lane::Prefix& p  = lane.prefix;
        if (unpackable_.p != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(&unpackable_seen_[idx], static_cast<std::uint32_t*>(unpackable_.p) + idx, 4,
                                       cudaMemcpyDeviceToHost, device_.stream));
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            if (unpackable_seen_[idx] != kNoPosition) {
                p.reuse = false;
                return;
            }
        }
        LaneKv& kv        = kv_lanes_[idx];
        const auto blocks = std::min<std::size_t>(end / pc::kBlockTokens, p.hashes.size());
        while (p.path.size() < blocks) {
            const std::size_t bi     = p.path.size();
            const pc::NodeRef parent = p.path.empty() ? pc::NodeRef{} : p.path.back();
            const std::span<const TokenId> tokens(lane.tokens.data() + bi * pc::kBlockTokens, pc::kBlockTokens);
            const pc::InsertResult r = prefix_->insert_block(parent, p.hashes[bi], tokens,
                                                             p.extras.empty() ? 0U : p.extras[bi], kv.pages[bi]);
            p.path.push_back(r.node); // pinned for the lane (insert_block), its Device copy held
            if (r.device_attached) {
                p.published.push_back(r.node);
            } else if (const pc::NodeView view = prefix_->index().node(r.node); view.device == pc::CopyState::Resident) {
                // An identical block another lane maps (the same key: the same bits): the row names its page and the
                // lane's own goes back to the pool, so one block never holds two pages. The calls before read the lane's
                // page; the row's publication runs after them on the compute stream.
                const DeviceKVPageHandle shared = prefix_->page(view.device_id);
                tables_->publish(kv_rows_[idx].handle(), static_cast<std::uint32_t>(bi),
                                 std::span<const DeviceKVPageHandle>(&shared, 1), device_.stream);
                prefix_->order_page_reuse(std::span<const DeviceKVPageLease>(&kv.pages[bi], 1));
                (void)kv.pages[bi].release();
            }
        }
    }

    // `resume_point`: a pause's endpoint, admitted over any retained snapshot that is not pinned (its claim only admits
    // it; a refused capture makes the resume replay).
    void capture_tap(std::uint32_t idx, std::uint32_t F, runtime::prefix_cache::SnapshotKind kind, bool resume_point = false) {
        Lane& lane = lanes_[idx];
        namespace pc     = runtime::prefix_cache;
        Lane::Prefix& p  = lane.prefix;
        const std::uint32_t k = F / pc::kBlockTokens;
        if (p.path.size() < k) { return; } // its blocks are not all published (cannot happen past publish_prefill)
        // --dynamic-ablation: a snapshot within the first block is keyed by its tokens alone (no block key carries the
        // cut's tag), so a Cut request takes none: a stock request could bind it.
        if (k == 0 && lane.gate == Lane::Gate::Cut) { return; }
        prefix::PrefixCache::Capture c;
        c.id       = ++capture_ids_;
        c.anchor   = k > 0 ? p.path[k - 1] : pc::NodeRef{};
        c.frontier = F;
        c.tail.assign(lane.tokens.begin() + static_cast<std::ptrdiff_t>(k) * pc::kBlockTokens,
                      lane.tokens.begin() + F);
        if (!c.tail.empty()) {
            // The lane's page of block k: its own, or the cache's once the block was published.
            const DeviceKVPageLease& own = kv_lanes_[idx].pages[k];
            c.tail_page = own.valid() ? own.handle()
                                      : prefix_->page(prefix_->index().node(p.path[k]).device_id);
        }
        c.kind = kind;
        // Valued against the nearest snapshot below it on the path (its base, or an earlier tap or cached snapshot).
        std::uint32_t below = p.base;
        for (const std::uint32_t f : p.frontiers) {
            if (f < F) { below = std::max(below, f); }
        }
        c.claim = resume_point ? pc::kResumePointClaim : prefix_->index().estimate_priority(below, F, !c.tail.empty());
        // The lane's first accepted prompt capture supersedes the snapshot it resumed from (as Qwen3.8-Flash-Next's
        // binding does), once it publishes (PrefixCache::poll): the lineage resumes from the newer state, and the source
        // serves only a request diverging before it, so it goes first when the Host tier is full. Without this, the
        // source's hits outranked the new snapshot and a full tier evicted the lineage's newest state at every turn
        // (agentic sessions resumed turns back, 2026-12-02). The lane's later captures stay retained beside it (where
        // edits and side calls over the history diverge); a pause's endpoint, keyed for its own resume, supersedes none.
        const bool supersedes = !resume_point && p.resume.has_value();
        if (supersedes) { c.supersedes = p.resume; }
        const std::uint64_t id = c.id;
        // The path's Device-only blocks go to the Host tier behind the image (the lane's next call waits only for the
        // image).
        if (prefix_->capture(idx, std::move(c), std::span<const pc::NodeRef>(p.path).first(k), device_.stream)) {
            if (supersedes) { p.resume.reset(); }
            p.capture = id;
            p.captures.push_back(id);
            p.frontiers.push_back(F);
            // cache_created_prompt_tokens counts the prompt a later request can resume from: a pause's endpoint past
            // the prompt is keyed for its own resume only (pause_keys), so it makes none of the prompt reusable.
            if (!resume_point || F <= lane.prompt_tokens) { p.deepest_capture = std::max(p.deepest_capture, F); }
        }
    }

    // The lane's cache references at its release: its path's pins, and (a request whose logits went non-finite) what it
    // published withdrawn (hybrid-prefix-cache-spec §7.8). A failure empties the cache.
    void release_prefix(std::uint32_t idx, bool pausing = false) noexcept {
        Lane& lane = lanes_[idx];
        if (!prefix_) { return; }
        Lane::Prefix& p = lane.prefix;
        try {
            // Only the lane's next call waits for its copies (order_after_cache), and a lane released before one (a
            // request cancelled or failed after its binding, or one that ends at its prompt call) may still have a
            // restore landing in its image and tail page or a capture reading its image: the next binding of the lane
            // writes the image on the compute stream (the cold start's zeroing, a restore that follows the compute
            // stream, its first call) and its pages go back to the pool below, so the compute stream waits for both
            // here (free once they have landed), as Qwen3.5's and Flash-Next's lane releases do.
            if (p.restore) { prefix_->order_after_restore(*p.restore, device_.stream); }
            for (const cudaEvent_t event : prefix_->capture_events(p.capture)) {
                CUDA_CHECK(cudaStreamWaitEvent(device_.stream, event, 0));
            }
            if (!p.path.empty()) { prefix_->index().release_path(p.path); }
            // The Host writes and captures that have landed since (an earlier request's, which a request that reuses
            // nothing never polled before its release) publish now, as Qwen4's lane release does.
            prefix_->poll();
            // A lane released (cancelled) after a stalled MoE call and before the next check: what it published may
            // hold the incomplete expert output, so it goes too (the word stays set for check_moe_error, which fails
            // the other lanes the call may have reached).
            if (moe_error_ != nullptr && *static_cast<volatile std::uint32_t*>(moe_error_) != 0) { p.withdraw = true; }
            if (p.withdraw && (!p.published.empty() || !p.captures.empty())) {
                // What another lane still maps stays in prefix_withdrawal_ and goes at a later release or save; the
                // cache file is rewritten at its next save, and deleted now when a save since the binding may hold
                // what the request published (as Flash-Next's and Qwen3.5's withdrawals).
                prefix_->drain();
                prefix_withdrawal_.nodes.insert(prefix_withdrawal_.nodes.end(), p.published.begin(), p.published.end());
                for (const std::uint64_t id : p.captures) {
                    if (const auto r = prefix_->capture_result(id); r && r->created) {
                        prefix_withdrawal_.snapshots.push_back(r->snapshot);
                    }
                }
                if (!prefix_file_.empty()) {
                    prefix_saved_writes_ = ~std::uint64_t{0};
                    if (prefix_saves_ != p.saves) {
                        std::error_code ignored;
                        std::filesystem::remove(prefix_file_, ignored);
                    }
                }
            }
            const bool withdrew = p.withdraw && (!p.published.empty() || !p.captures.empty());
            const std::uint32_t removed =
                prefix_withdrawal_.empty() ? 0U : prefix_->index().withdraw(prefix_withdrawal_);
            if (withdrew && o_.diagnostics.callback) {
                const std::size_t waiting = prefix_withdrawal_.nodes.size() + prefix_withdrawal_.snapshots.size();
                o_.diagnostics.callback(Diagnostic{
                    .level   = DiagnosticLevel::Warning,
                    .message = "Inkling 2: withdrew " + std::to_string(removed) +
                               " prefix-cache entries a failed request published" +
                               (waiting != 0 ? "; " + std::to_string(waiting) + " go once other requests release them"
                                             : std::string())});
            }
            if (!pausing) {
                for (const std::uint64_t id : p.captures) { prefix_->forget_capture(id); }
            }
        } catch (...) {
            // Emptied once no lane maps it (release); until then nothing is reused or published.
            prefix_failed_ = true;
        }
        p = Lane::Prefix{};
    }

    // A cache whose bookkeeping failed is rebuilt empty once the last lane that maps it is released.
    void clear_failed_prefix() noexcept {
        if (!prefix_ || !prefix_failed_ ||
            std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.bound; })) {
            return;
        }
        prefix_->clear();
        prefix_withdrawal_ = {}; // its references would name the rebuilt index's entries
        paused_captures_.clear(); // and so would the capture ids (the cleared cache knows none)
        prefix_failed_     = false;
    }

    // The Forward over the uploaded call, its head over columns [head_first, head_first + head_columns); `after_embed`
    // (a prompt chunk's images) runs between the embedding and the first visit.
    void run_forward(std::int32_t head_first, std::int32_t head_columns, const std::function<void()>& after_embed = {}) {
        if (gate_ != nullptr) {
            // --dynamic-ablation: the cut instances when a lane of the call is cut or a graph captures it (any lanes
            // replay it; each column reads its lane's byte), else the plain ones: a stock call costs nothing.
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(device_.stream, &capture));
            forward_.set_cut_call(call_cut_ || capture != cudaStreamCaptureStatusNone);
        }
        forward_.embed(device_.stream);
        if (after_embed) { after_embed(); }
        for (std::uint32_t v = 0; v < c_.visits(); ++v) { forward_.visit(v, view_, device_.stream); }
        forward_.finish(view_, forward_.final_inputs(), device_.stream, head_first, head_columns);
    }

    // A prompt's images: inside the prompt, in order, apart, each within the tower's budget (the frontend made them so).
    void check_images(const std::vector<PromptImage>& images, std::uint32_t tokens) const {
        if (!vision_) { throw std::invalid_argument("Inkling 2: image input needs --vision"); }
        std::uint64_t next = 0;
        for (const PromptImage& image : images) {
            const std::int32_t cells = image.image.cells();
            if (cells <= 0 || static_cast<std::uint32_t>(cells) > vision_->max_cells() || image.image.patches == nullptr ||
                image.first_token < next || std::uint64_t{image.first_token} + cells > tokens) {
                throw std::invalid_argument("Inkling 2: a prompt image's tokens or size disagree with the prompt");
            }
            next = std::uint64_t{image.first_token} + cells;
        }
    }

    // The image rows of a prompt chunk [first, first + count) over its embedding columns (after the embedding norm,
    // as the reference scatters them; the chunk's first column `column` of the call): each overlapping image encoded,
    // unless the tower still holds its rows (an image across chunks encodes once), and its overlapping rows copied.
    // `encoded_set_` keeps the encoded image's prompt alive, so its address names it until another image is encoded.
    void overlay_images(const std::shared_ptr<const std::vector<PromptImage>>& images, std::uint32_t first,
                        std::uint32_t count, std::uint32_t column = 0) {
        if (!images) { return; }
        const std::size_t width = c_.hidden_size;
        for (std::size_t i = 0; i < images->size(); ++i) {
            const PromptImage& image  = (*images)[i];
            const std::uint32_t begin = image.first_token;
            const std::uint32_t end   = begin + static_cast<std::uint32_t>(image.image.cells());
            if (end <= first || begin >= first + count) { continue; }
            if (encoded_set_ != images || encoded_index_ != i) {
                encoded_rows_ = vision_->encode(
                    {image.image.rows, image.image.cols, std::span<const std::uint16_t>(*image.image.patches)},
                    device_.stream);
                encoded_set_   = images;
                encoded_index_ = i;
            }
            const std::uint32_t lo = std::max(begin, first), hi = std::min(end, first + count);
            CUDA_CHECK(cudaMemcpyAsync(forward_.buffers().e + (column + lo - first) * width, encoded_rows_ + (lo - begin) * width,
                                       (hi - lo) * width * 2, cudaMemcpyDeviceToDevice, device_.stream));
        }
    }

    // The lossless route's call (lossless-route.md §3a): one lane's columns through LosslessForward's cache form, which
    // continues the lane's state (its conv rings, window rings and pages) and leaves the call's in it; with `head`,
    // the last column's logits (row 0 of lossless_->logits()).
    void run_lossless(std::uint32_t index, const CallPlan& call, bool head) {
        map_call_pages(call);
        if (prefix_) { order_after_cache(call); }
        LosslessLaneState state;
        state.image  = static_cast<std::uint16_t*>(images_.p) + static_cast<std::size_t>(index) * forward_.layout().lane_words;
        state.layout = &forward_.layout();
        state.pool_k = view_.pool_k;
        state.pool_v = view_.pool_v;
        state.table  = view_.table + static_cast<std::size_t>(index) * view_.table_stride;
        state.first  = call.position.front();
        lossless_->run(call.tokens, state, device_.stream);
        if (head) { lossless_->head(call.columns() - 1, 1, device_.stream); }
    }

    // A decode round on the lossless route: each row's lane runs its pending inputs (its last token and any forced
    // ones) as one call, a lane at a time (the route's calls are eager), and the rows' logits are gathered in the
    // Engine's order for one sample.
    PendingBatch decode_lossless(std::span<const SequenceHandle> sequences, runtime::TokenMaskProvider* masks,
                                 Clock::time_point start) {
        if (gathered_.bytes == 0) { gathered_ = DeviceBuffer(static_cast<std::size_t>(vocab_) * 4 * kMaximumConcurrency); }
        auto* gathered = static_cast<float*>(gathered_.p);
        std::vector<std::uint32_t> rows;
        std::vector<std::int32_t> identity;
        for (const SequenceHandle& s : sequences) { rows.push_back(lane_of(s)); }
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const std::uint32_t index = rows[r];
            Lane& lane                = lanes_[index];
            if (lane.processed >= lane.tokens.size()) { throw std::logic_error("Inkling 2: a decode row has no input"); }
            CallPlan call;
            call.first.assign(index + 1, 0);
            for (std::uint32_t p = lane.processed; p < lane.tokens.size(); ++p) {
                call.tokens.push_back(lane.tokens[p]);
                call.lane.push_back(static_cast<std::int32_t>(index));
                call.position.push_back(static_cast<std::int32_t>(p));
            }
            run_lossless(index, call, true);
            CUDA_CHECK(cudaMemcpyAsync(gathered + r * static_cast<std::size_t>(vocab_), lossless_->logits(),
                                       static_cast<std::size_t>(vocab_) * 4, cudaMemcpyDeviceToDevice, device_.stream));
            identity.push_back(static_cast<std::int32_t>(r));
        }
        stage_sample(rows, identity, ops::kSamplePurposeDecode, masks);
        fill_staged_masks(masks);
        launch_sample(rows.size(), identity, ops::kSamplePurposeDecode, gathered);
        finish_sample(rows.size());
        for (const std::uint32_t index : rows) { lanes_[index].processed = static_cast<std::uint32_t>(lanes_[index].tokens.size()); }
        const std::uint64_t ns = elapsed_ns(start);
        for (const std::uint32_t index : rows) {
            lanes_[index].decode_ns += ns;
            lanes_[index].decode_share_ns += ns / rows.size();
        }
        const std::uint64_t transaction = ++transaction_;
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, sequences, {sampled_tokens_.data(), sequences.size()},
                                     timing_since(start), {failures_.data(), sequences.size()});
    }

    // Where a decode or verify call's DFlash2 context goes: every column its own row (a uniform plain round), the
    // caller's (a plain round's lanes of several columns), or the round's commit (a verify call: committed columns only).
    enum class DraftContext : std::uint8_t { Columns, Caller, Commit };

    // A decode or verify call: the Forward with the head over every column, then its columns' context rows: DSpark's
    // every column (a rejected verify column's rows are overwritten before anything reads them), DFlash2's as `context`.
    void run_decode_call(std::int32_t columns, DraftContext context) {
        run_forward(0, columns);
        if (drafter_) { drafter_->append(0, columns, device_.stream); }
        if (dflash2_ && context == DraftContext::Columns) { dflash2_->context_columns(columns, device_.stream); }
    }

    // ---------------------------------------------------------------- DSpark (design §13)
    static constexpr double kAcceptanceWeight     = 0.1;  // the calibration's EWMA weight
    static constexpr std::uint64_t kProbeInterval = 8;    // one draft more every 8 rounds keeps longer deciles measured
    // Costs in plain one-row rounds (2026-11-21, the forward test's decode round at 4K: +0.11-0.13 a verify column;
    // the draft's ~1 ms of a ~6 ms round).
    static constexpr double kDraftCost    = 0.12;
    static constexpr double kProposalCost = 0.18;
    // DFlash2's one-row costs depend on the context: kDFlash2ContextCosts.

    // A verified round's drafts into the lane's calibration (`verified` of them verified, the first `accepted`
    // accepted) and its decile counts.
    static void observe_drafts(Lane& lane, std::span<const float> probabilities, std::int32_t verified,
                               std::int32_t accepted) noexcept {
        lane.calibration.observe(probabilities, static_cast<std::uint32_t>(verified), static_cast<std::uint32_t>(accepted),
                                 kAcceptanceWeight);
        for (std::int32_t j = 0; j < verified && j <= accepted && j < static_cast<std::int32_t>(probabilities.size()); ++j) {
            const std::size_t bin = runtime::speculative::DraftCalibration::bin(probabilities[static_cast<std::size_t>(j)]);
            ++lane.decile_verified[bin];
            lane.decile_accepted[bin] += j < accepted ? 1U : 0U;
        }
    }

    // top_k 0 (no limit) with top_p 1 and min_p 0: the whole vocabulary (JM-40), except on the lossless route, which
    // keeps the 20-candidate cap and its bits.
    [[nodiscard]] bool samples_full_vocabulary(const ResolvedSamplingParameters& s) const noexcept {
        return s.top_k == 0 && s.top_p >= 1.0F && s.min_p <= 0.0F && !o_.lossless;
    }

    // The selector draw of a DFlash2 round's row (DFlash2Drafter::stage): a row sampling the whole vocabulary at a
    // positive temperature passes its temperature and seed, its drafts coupled with its verify columns' draws by their
    // Gumbel noise (2026-11-26: 3.14 -> 3.48 tokens a round at 7 drafts on the real test's prompts; served, one request,
    // 323.8 -> 341.3 tok/s); every other row drafts the greedy path. (A top-20 row's drafts coupled by sample()'s
    // inverse-CDF uniform accepted less than its greedy drafts, 3.33 against 3.49 tokens a round, likely because a rank
    // is shared only up to the smaller of the two laws' probabilities.)
    [[nodiscard]] ops::SamplingConfig dflash2_draw(const Lane& lane) const noexcept {
        ops::SamplingConfig draw;
        draw.temperature                    = 0.0F;
        const ResolvedSamplingParameters& s = lane.options.sampling;
        if (s.temperature > 0.0F && samples_full_vocabulary(s)) {
            draw.temperature     = s.temperature;
            draw.seed            = s.seed;
            draw.full_vocabulary = true;
        }
        return draw;
    }

    // A round drafts when one row decodes with its one pending input, the drafter has its context (F >= 1), the
    // position after the anchor fits the context, and no penalty counts the draws: verification samples each column as
    // plain decoding would. A reasoning ban is fine (every column samples under it, and the round ends at the first close
    // it draws), and so is a grammar (each column samples under the mask of its position after the drafts before it,
    // constrained-decoding.md §8.1).
    // N-gram copies take the same rounds (with or without a drafter).
    [[nodiscard]] bool dspark_round(std::span<const SequenceHandle> sequences) const {
        if ((!drafting() && copy_window() == 0) || sequences.size() != 1) { return false; }
        const Lane& lane = lanes_[lane_of(sequences[0])];
        // A token-constrained row decodes plainly: its steps' records come from its one column a round.
        return !lane.penalties && !lane.constraint && lane.processed != 0 && lane.tokens.size() == lane.processed + 1U &&
               lane.processed + 1U < o_.max_context;
    }

    PendingBatch decode_dspark(SequenceHandle sequence, std::uint32_t remaining, runtime::TokenMaskProvider* masks,
                               Clock::time_point start) {
        const std::uint32_t index = lane_of(sequence);
        Lane& lane                = lanes_[index];
        const auto F              = static_cast<std::int32_t>(lane.processed);
        // Drafts whose positions fit the context and whose round (drafts + 1 tokens) fits the row's budget.
        // With the calibrated length the Markov head drafts at most two more steps than the last round verified (each
        // step reads the whole folded vocabulary): room for the policy's probe of one more.
        // DFlash2 drafts its whole block at one cost: every draft up to --draft-tokens.
        const std::int32_t most = o_.draft_tokens_auto && !dflash2_ ? lane.step_cap : static_cast<std::int32_t>(o_.draft_tokens);
        const std::int32_t steps =
            std::min({most, static_cast<std::int32_t>(o_.max_context) - 1 - F,
                      static_cast<std::int32_t>(std::min<std::uint32_t>(remaining - 1U, ops::inkling2::kMarkovSteps))});
        // The drafts: the block, the head over its rows and the Markov steps, read back before the verify call. The
        // block's rows F .. F + 7 go to the full layer's pages first (mapped here: the verify call maps no more).
        map_lane_pages(index, F + ops::inkling2::kDSparkBlock);
        const ops::inkling2::DSparkRound round{F, lane.tokens[static_cast<std::size_t>(F)], static_cast<std::int32_t>(index)};
        if (dflash2_) {
            const ops::SamplingConfig draw = dflash2_draw(lane);
            dflash2_->stage(round, &draw);
        } else {
            drafter_->stage(round);
        }
        CUDA_CHECK(cudaEventRecord(round_events_[0], device_.stream));
        if (o_.use_cuda_graph) {
            draft_graph(steps).launch(device_.stream);
        } else if (dflash2_) {
            dflash2_->draft(device_.stream);
            dflash2_->download(device_.stream);
        } else {
            drafter_->draft(steps, device_.stream);
            drafter_->download(steps, device_.stream);
        }
        CUDA_CHECK(cudaEventRecord(round_events_[1], device_.stream));
        {
            const auto wait = Clock::now();
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            wait_ns_ += elapsed_ns(wait);
        }
        // The copy policy's and the DFlash2 tree policy's draft part.
        const std::uint64_t draft_ns = copy_window() != 0 || neural_trees() ? elapsed_ns(start) : 0U;
        std::array<TokenId, ops::inkling2::kMarkovSteps> drafts{};
        std::array<float, ops::inkling2::kMarkovSteps> probabilities{};
        for (std::int32_t i = 0; i < steps; ++i) {
            drafts[static_cast<std::size_t>(i)]        = dflash2_ ? dflash2_->host_tokens()[i] : drafter_->host_tokens()[i];
            probabilities[static_cast<std::size_t>(i)] =
                dflash2_ ? dflash2_->host_probabilities()[i] : drafter_->host_probabilities()[i];
            stage_draft(drafts[static_cast<std::size_t>(i)], probabilities[static_cast<std::size_t>(i)]);
        }
        std::int32_t k = steps;
        if (o_.draft_tokens_auto) {
            const std::span<const float> drafted(probabilities.data(), static_cast<std::size_t>(steps));
            if (dflash2_) {
                const ContextCost c = dflash2_cost(lane.processed);
                k = runtime::speculative::calibrated_draft_length(lane.calibration, drafted, steps, c.per_draft,
                                                                  c.proposal, c.verify);
            } else {
                k = runtime::speculative::calibrated_draft_length(lane.calibration, drafted, steps, kDraftCost,
                                                                  kProposalCost);
            }
            if (++lane.policy_rounds % kProbeInterval == 0) { k = std::min(k + 1, steps); }
            const auto window = static_cast<std::int32_t>(o_.draft_tokens);
            lane.step_cap     = std::clamp(k + 2, std::min(2, window), window);
        }
        // --draft-tree-nodes: a tree over the k drafts where the policy takes one (a grammar's row verifies its chain).
        // Its main chain is the draft's k drafts (build_tree's coupled draws under the row's staged draw), checked: a
        // tree that does not hold them verifies the chain instead.
        if (neural_trees() && !(masks != nullptr && masks->constrained(0))) {
            if (const NeuralTreeShape shape = neural_tree_choice(lane, k); shape.paths != 0) {
                dflash2_->build_tree(k, shape.nodes, shape.paths, device_.stream);
                {
                    const auto wait = Clock::now();
                    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
                    wait_ns_ += elapsed_ns(wait);
                }
                const ops::SpeculativeTreeRow& row = dflash2_->host_tree_row();
                const std::int32_t* tree_drafts    = dflash2_->host_tree_drafts();
                bool holds = row.tree != 0 && row.paths >= 2 && row.paths <= shape.paths && row.nodes >= k + 2 &&
                             row.nodes <= shape.nodes && row.main_depth == k && row.path_length[0] == k + 1;
                for (std::int32_t i = 1; holds && i <= k; ++i) {
                    const std::int32_t c = row.path_columns[0][i];
                    holds = c >= 1 && c < row.nodes && tree_drafts[c - 1] == drafts[static_cast<std::size_t>(i - 1)];
                }
                if (holds) {
                    return decode_tree(sequence, row, {tree_drafts, static_cast<std::size_t>(row.nodes - 1)},
                                       {.neural      = true,
                                        .chain       = k,
                                        .remaining   = remaining,
                                        .confidences = {probabilities.data(), static_cast<std::size_t>(steps)}},
                                       masks, start);
                }
            }
        }
        // The verify call: the pending input and the k drafts at F .. F + k, every column sampled as decoding would.
        CallPlan call;
        call.first.assign(index + 1, 0);
        const std::int32_t columns = k + 1;
        std::array<std::uint32_t, kMaximumConcurrency> rows{};
        std::array<std::int32_t, kMaximumConcurrency> logit_rows{}, positions{};
        for (std::int32_t i = 0; i < columns; ++i) {
            call.tokens.push_back(i == 0 ? lane.tokens[static_cast<std::size_t>(F)] : drafts[static_cast<std::size_t>(i - 1)]);
            call.lane.push_back(static_cast<std::int32_t>(index));
            call.position.push_back(F + i);
            rows[static_cast<std::size_t>(i)]       = index;
            logit_rows[static_cast<std::size_t>(i)] = i;
            positions[static_cast<std::size_t>(i)]  = F + i;
        }
        upload(call);
        const auto n = static_cast<std::size_t>(columns);
        // Every column samples under the row's reasoning ban (an open reasoning excludes its end tokens).
        const runtime::ReasoningBan ban = masks != nullptr ? masks->reasoning_ban(0) : runtime::ReasoningBan{};
        stage_sample({rows.data(), n}, {logit_rows.data(), n}, ops::kSamplePurposeDecode, masks, {positions.data(), n},
                     true);
        CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream));
        // A constrained row: column i samples under the mask of its position after drafts 0 .. i - 1 (an illegal draft
        // leaves the columns after it a filler: its own column's draw differs from it, so none of them is accepted). The
        // matcher walks the drafts while the verify forward runs; the sample follows the masks' upload.
        std::uint64_t dead = 0;
        const bool constrained = masks != nullptr && masks->constrained(0);
        if (constrained) {
            if (o_.use_cuda_graph) {
                verify_graph(index, columns, false).launch(device_.stream);
            } else {
                run_decode_call(columns, DraftContext::Commit);
            }
            fill_masks(*masks, 0, 0, std::span<const TokenId>(drafts.data(), static_cast<std::size_t>(k)));
            dead = mask_dead_[0];
            launch_sample(n, {logit_rows.data(), n}, ops::kSamplePurposeDecode);
        } else if (o_.use_cuda_graph) {
            verify_graph(index, columns).launch(device_.stream);
        } else {
            run_decode_call(columns, DraftContext::Commit);
            launch_sample(n, {logit_rows.data(), n}, ops::kSamplePurposeDecode);
        }
        CUDA_CHECK(cudaEventRecord(round_events_[3], device_.stream));
        finish_sample(n, true);
        {
            float draft = 0, gap = 0, verify = 0;
            CUDA_CHECK(cudaEventElapsedTime(&draft, round_events_[0], round_events_[1]));
            CUDA_CHECK(cudaEventElapsedTime(&gap, round_events_[1], round_events_[2]));
            CUDA_CHECK(cudaEventElapsedTime(&verify, round_events_[2], round_events_[3]));
            lane.draft_ms += draft, lane.gap_ms += gap, lane.verify_ms += verify;
        }
        // The accepted prefix: draft i stands while it equals the target's own draw at its position.
        std::int32_t a = 0;
        while (a < k && drafts[static_cast<std::size_t>(a)] == sampled_tokens_[static_cast<std::size_t>(a)] &&
               failures_[static_cast<std::size_t>(a)] == runtime::PendingRowFailure::None) {
            ++a;
        }
        observe_drafts(lane, std::span<const float>(probabilities.data(), static_cast<std::size_t>(steps)), k, a);
        if (dflash2_ && a < k && inkling2::testing::tree_probe()) {
            // The tree probe (test_taps.h): the target's token's rank among the head's alternates to the draft at the
            // rejected position, and whether that draft was the round's least confident.
            std::array<std::int32_t, DFlash2Drafter::kCandidates> candidates{};
            dflash2_->download_candidates(0, a, candidates.data(), device_.stream);
            const TokenId drawn = sampled_tokens_[static_cast<std::size_t>(a)];
            std::int32_t rank = -1, alternates = 0;
            for (const std::int32_t c : candidates) {
                if (c == drafts[static_cast<std::size_t>(a)]) { continue; }
                if (c == drawn) {
                    rank = alternates;
                    break;
                }
                ++alternates;
            }
            const auto verified = probabilities.begin() + std::min<std::ptrdiff_t>(k, static_cast<std::ptrdiff_t>(steps));
            const bool least    = std::min_element(probabilities.begin(), verified) - probabilities.begin() == a;
            inkling2::testing::count_neural_probe(a, rank, least);
        }
        // The round ends at the first reasoning close it draws: later columns sampled under the ban the close lifts.
        if (ban.active()) {
            for (std::int32_t i = 0; i < a; ++i) {
                if (sampled_tokens_[static_cast<std::size_t>(i)] == ban.close) {
                    a = i;
                    break;
                }
            }
        }
        // A kept column's failure (0 .. a) fails the request; a cut column's does not count. Under a grammar a column
        // past a drafted close can have no legal token outside the ban it still samples under (the tool-call opener the
        // ban withholds while thinking is open, after a drafted close and a tool's name): its draw is discarded.
        runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
        for (std::int32_t i = 0; i <= a; ++i) {
            if (failures_[static_cast<std::size_t>(i)] != runtime::PendingRowFailure::None) {
                failure = failures_[static_cast<std::size_t>(i)];
                break;
            }
        }
        // A dead position among the kept ones (0 .. a) fails the request as plain decoding would.
        if (failure == runtime::PendingRowFailure::None && (dead & ((std::uint64_t{2} << a) - 1U)) != 0) {
            failure = runtime::PendingRowFailure::ConstraintDeadEnd;
        }
        // bf16p: a row with no packed form at a kept position (the anchor's F .. F + a) fails the request as plain
        // decoding would; one at a rejected draft's position is forgotten (the next calls rewrite that row).
        if (const std::uint32_t at = unpackable_seen_[index]; at != kNoPosition) {
            if (at <= static_cast<std::uint32_t>(F + a)) {
                if (failure == runtime::PendingRowFailure::None) { failure = runtime::PendingRowFailure::UnpackableKv; }
            } else {
                clear_unpackable(index);
            }
        }
        failures_[0] = failure;
        if (failure != runtime::PendingRowFailure::None && failure != runtime::PendingRowFailure::ConstraintDeadEnd) {
            lane.prefix.withdraw = true; // as finish_sample does for a plain row
        }
        ++lane.rounds;
        lane.drafted += static_cast<std::uint64_t>(k);
        lane.accepted += static_cast<std::uint64_t>(a);
        for (std::int32_t i = 0; i < a; ++i) { ++lane.accepted_at[static_cast<std::size_t>(i)]; }
        row_counts_[0] = a + 1;
        std::copy_n(sampled_tokens_.begin(), a + 1, round_tokens_.begin());
        pending_draft_      = {true};
        pending_firsts_[0]  = static_cast<std::uint32_t>(F);
        pending_columns_[0] = 0;
        const std::uint64_t transaction = ++transaction_;
        const std::uint64_t ns          = elapsed_ns(start);
        if (copy_window() != 0 || neural_trees()) { observe_drafter_round(lane, columns, a + 1, draft_ns, ns); }
        lane.decode_ns += ns;
        lane.decode_share_ns += ns;
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, {&sequence, 1}, {round_tokens_.data(), kRowStride},
                                     timing_since(start), {failures_.data(), 1}, {row_counts_.data(), 1}, kRowStride);
    }

    // ---------------------------------------------------------------- n-gram copies, one row (--ngram-draft-tokens)
    // A one-row round may verify a copy from the lane's own history (its proposer: the continuation after the longest
    // earlier match of at least ngram_min_match tokens) instead of the drafter's block, or without a drafter instead of a
    // plain round. The verify call is a drafter round's (each column sampled as decoding would, a draft kept only where
    // it equals the target's own draw), so the output is plain decoding's; a copy round of 16 columns is one attention
    // group of its lane, its rejected columns' ring writes inside every ring's slack (the window rings' 64 positions,
    // the conv rings' 29 columns, DSpark's rings' 128 and its Markov ring's 16 rows; DFlash2 writes only committed
    // columns, at the commit).
    //
    // The choice weighs expected tokens per round time, as Qwen3.8-Flash-Next's copy_choice: a copy's first e drafts at
    // its match bucket's acceptance per position (each lane's, learned from its copies), against the drafter's measured
    // tokens a round (where a copy was available, else in all its rounds) or a plain round's one token. Round times are
    // the rounds' own host times (decode's start to its return), per context bucket as the rows' cost line (they move
    // with the context): copy rounds by verify width, drafter rounds overall and by width with their draft part, plain
    // one-row rounds. A copy width not yet measured is interpolated between measured ones, else a drafter round's at
    // that width less its draft, else extrapolated; with nothing measured every time is in plain rounds (a verified
    // draft kDraftCost, DSpark's proposal kProposalCost, DFlash2's context costs). Every kCopyProbe-th copy the policy
    // takes runs the drafter instead (its estimate where copies exist stays current), and the next half-way one copies a
    // draft more (the next width is measured).
    static constexpr double kCopyMargin            = 0.05;
    static constexpr std::uint64_t kCopyProbe      = 8;
    static constexpr double kDrafterTokensPrior    = 3.0; // a drafter round's tokens before any is measured (~3.1-3.5)
    static constexpr std::size_t kCopyCostColumns  = kMaxCopyDrafts + 2;
    // Tree rounds (decode_tree) by verified columns: paths x their width.
    static constexpr std::size_t kTreeCostColumns = std::size_t{kMaxTreePaths} * (kMaxCopyDrafts + 1) + 1;
    struct OneRowCost {
        std::array<double, kCopyCostColumns> copy_ms{}, drafter_ms{};
        std::array<std::uint64_t, kCopyCostColumns> copy_n{}, drafter_n{};
        double draft_ms = 0, drafter_mean_ms = 0, plain_ms = 0;
        std::uint64_t draft_n = 0, drafter_mean_n = 0, plain_n = 0;
        // N-gram tree rounds and DFlash2 tree rounds (their draft included) by columns.
        std::array<double, kTreeCostColumns> tree_ms{}, neural_tree_ms{};
        std::array<std::uint64_t, kTreeCostColumns> tree_n{}, neural_tree_n{};
    };
    [[nodiscard]] OneRowCost& one_row_cost(std::uint32_t processed) noexcept {
        return one_row_cost_[context_bucket(processed)];
    }
    // A drafter round of this context in plain rounds, before any is measured: its proposal and o_.draft_tokens
    // verified drafts.
    [[nodiscard]] double drafter_prior(std::uint32_t processed) const noexcept {
        const auto k = static_cast<double>(o_.draft_tokens);
        if (dflash2_) {
            const ContextCost c = dflash2_cost(processed);
            return 1.0 + c.proposal + c.verify + c.per_draft * k;
        }
        return 1.0 + kProposalCost + kDraftCost * k;
    }
    // A plain one-row round's time: measured, else implied by the measured rounds and their priors (1: nothing measured,
    // every estimate in plain rounds).
    [[nodiscard]] double plain_unit(const OneRowCost& cost, std::uint32_t processed) const noexcept {
        if (cost.plain_n != 0) { return cost.plain_ms; }
        for (std::size_t w = 2; w < kCopyCostColumns; ++w) {
            if (cost.copy_n[w] != 0) { return cost.copy_ms[w] / (1.0 + kDraftCost * static_cast<double>(w - 1)); }
        }
        if (cost.drafter_mean_n != 0) { return cost.drafter_mean_ms / drafter_prior(processed); }
        return 1.0;
    }
    [[nodiscard]] double drafter_estimate(const OneRowCost& cost, std::uint32_t processed) const noexcept {
        return cost.drafter_mean_n != 0 ? cost.drafter_mean_ms : plain_unit(cost, processed) * drafter_prior(processed);
    }
    [[nodiscard]] double copy_estimate(const OneRowCost& cost, std::uint32_t processed, std::size_t w) const noexcept {
        if (cost.copy_n[w] != 0) { return cost.copy_ms[w]; }
        std::size_t below = 0, above = 0;
        for (std::size_t c = 2; c < kCopyCostColumns; ++c) {
            if (cost.copy_n[c] == 0) { continue; }
            if (c < w) { below = c; }
            if (c > w && above == 0) { above = c; }
        }
        if (below != 0 && above != 0) {
            const double t = static_cast<double>(w - below) / static_cast<double>(above - below);
            return (1.0 - t) * cost.copy_ms[below] + t * cost.copy_ms[above];
        }
        if (w < kCopyCostColumns && cost.drafter_n[w] != 0 && cost.draft_n != 0 && cost.drafter_ms[w] > cost.draft_ms) {
            return cost.drafter_ms[w] - cost.draft_ms;
        }
        const double unit  = plain_unit(cost, processed);
        const double prior = unit * kDraftCost; // a verified column
        const std::size_t at = below != 0 ? below : above;
        if (at == 0) { return unit * (1.0 + kDraftCost * static_cast<double>(w - 1)); }
        // Past the widest measured width (or below the narrowest), by the slope of the two nearest measured ones, at
        // least the prior's.
        double slope = prior;
        for (std::size_t c = at - 1; at == below && c >= 2; --c) {
            if (cost.copy_n[c] != 0) {
                slope = std::max(prior, (cost.copy_ms[at] - cost.copy_ms[c]) / static_cast<double>(at - c));
                break;
            }
        }
        return std::max(unit, cost.copy_ms[at] + slope * (static_cast<double>(w) - static_cast<double>(at)));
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
    // The drafts to copy of a match of `available` tokens in bucket `bucket` (0: the drafter's round, or a plain one).
    std::int32_t copy_choice(const Lane& lane, int bucket, std::size_t available) {
        if (available == 0 || bucket < 0) { return 0; }
        if (inkling2::testing::copy_everything()) {
            return static_cast<std::int32_t>(std::min<std::size_t>(available, copy_window()));
        }
        const OneRowCost& cost = one_row_cost(lane.processed);
        double alternative     = 1.0 / plain_unit(cost, lane.processed);
        if (drafting()) {
            const double tokens = lane.copyable_rounds != 0 ? lane.copyable_tokens
                                  : lane.drafter_rounds != 0 ? lane.drafter_tokens
                                  : drafter_rounds_ != 0     ? drafter_tokens_
                                                             : kDrafterTokensPrior;
            alternative = tokens / drafter_estimate(cost, lane.processed);
        }
        const double p    = lane.ngram_accept[static_cast<std::size_t>(bucket)];
        const auto most   = static_cast<std::int32_t>(std::min<std::size_t>(available, copy_window()));
        double best       = 0.0;
        std::int32_t pick = 0;
        for (std::int32_t e = 1; e <= most; ++e) {
            const double score = copy_tokens(p, e) / copy_estimate(cost, lane.processed, static_cast<std::size_t>(e) + 1);
            if (score > best) {
                best = score;
                pick = e;
            }
        }
        if (pick == 0 || best <= alternative * (1.0 + kCopyMargin)) { return 0; }
        const std::uint64_t round = ++copy_policy_rounds_;
        if (drafting() && round % kCopyProbe == 0) { return 0; }
        if (round % kCopyProbe == kCopyProbe / 2) { pick = std::min(pick + 1, most); }
        return pick;
    }

    // A one-row round's copy: the lane's history indexed, its longest earlier match's continuation (at most the window,
    // the context's room past the anchor and the budget less the bonus) and the drafts the policy takes of it, into
    // copy_drafts_ (0: none; copy_available_ says whether a match was found).
    std::int32_t propose_copy(std::uint32_t index, std::uint32_t remaining) {
        Lane& lane      = lanes_[index];
        copy_available_ = false;
        copy_count_     = 0;
        index_copies(index, lane.tokens.size());
        const std::uint32_t limit = std::min({copy_window(), remaining - 1U, o_.max_context - 1U - lane.processed});
        if (limit == 0) { return 0; }
        runtime::speculative::NgramProposer::Match match =
            proposers_[index]->propose(lane.tokens, limit, o_.ngram_min_match);
        if (match.tokens.empty()) { return 0; }
        copy_available_      = true;
        const int bucket     = ngram_bucket(match.matched);
        const std::int32_t e = copy_choice(lane, bucket, match.tokens.size());
        if (e == 0) { return 0; }
        copy_bucket_ = bucket;
        copy_count_  = e;
        std::copy_n(match.tokens.begin(), e, copy_drafts_.begin());
        if (e >= 8 && inkling2::testing::copy_everything() && inkling2::testing::corrupt_copy()) {
            copy_drafts_[0] = lane.tokens[lane.processed]; // the test's certain wide rejection (test_taps.h)
        }
        return e;
    }

    // A one-row drafter chain round with copies or DFlash2 trees on: its time (overall, at its verify width, and its draft
    // part) and its tokens, the lane's and the process's (where a copy was available too).
    void observe_drafter_round(Lane& lane, std::int32_t columns, std::int32_t tokens, std::uint64_t draft_ns,
                               std::uint64_t ns) {
        const auto ewma = [](double& mean, double x, std::uint64_t n) {
            mean = n == 0 ? x : (1.0 - kAcceptanceWeight) * mean + kAcceptanceWeight * x;
        };
        const auto t = static_cast<double>(tokens);
        ewma(lane.drafter_tokens, t, lane.drafter_rounds++);
        ewma(drafter_tokens_, t, drafter_rounds_++);
        if (copy_available_) { ewma(lane.copyable_tokens, t, lane.copyable_rounds++); }
        if (round_captured_) { return; } // a capture's time is no round's
        OneRowCost& cost = one_row_cost(lane.processed);
        rate(cost.drafter_mean_ms, static_cast<double>(ns) * 1e-6, ++cost.drafter_mean_n);
        rate(cost.draft_ms, static_cast<double>(draft_ns) * 1e-6, ++cost.draft_n);
        const auto w = static_cast<std::size_t>(columns);
        rate(cost.drafter_ms[w], static_cast<double>(ns) * 1e-6, ++cost.drafter_n[w]);
    }

    // A copy round (propose_copy took copy_count_ drafts): one verify call of the pending input and the drafts at
    // F .. F + e, every column sampled as decoding would; no draft step (DSpark's context rows are the call's, DFlash2's
    // the commit's).
    PendingBatch decode_copy(SequenceHandle sequence, runtime::TokenMaskProvider* masks, Clock::time_point start) {
        const std::uint32_t index  = lane_of(sequence);
        Lane& lane                 = lanes_[index];
        const auto F               = static_cast<std::int32_t>(lane.processed);
        const std::int32_t k       = copy_count_;
        const std::int32_t columns = k + 1;
        const auto n               = static_cast<std::size_t>(columns);
        CallPlan call;
        call.first.assign(index + 1, 0);
        std::array<std::uint32_t, kCopyStride> rows{};
        std::array<std::int32_t, kCopyStride> logit_rows{}, positions{};
        for (std::int32_t i = 0; i < columns; ++i) {
            call.tokens.push_back(i == 0 ? lane.tokens[static_cast<std::size_t>(F)] : copy_drafts_[static_cast<std::size_t>(i - 1)]);
            call.lane.push_back(static_cast<std::int32_t>(index));
            call.position.push_back(F + i);
            rows[static_cast<std::size_t>(i)]       = index;
            logit_rows[static_cast<std::size_t>(i)] = i;
            positions[static_cast<std::size_t>(i)]  = F + i;
        }
        upload(call); // maps the pages through F + k
        const runtime::ReasoningBan ban = masks != nullptr ? masks->reasoning_ban(0) : runtime::ReasoningBan{};
        stage_sample({rows.data(), n}, {logit_rows.data(), n}, ops::kSamplePurposeDecode, masks, {positions.data(), n},
                     true);
        CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream));
        // A constrained row: column i samples under the mask of its position after copied tokens 0 .. i - 1 (as a
        // drafter round's).
        std::uint64_t dead     = 0;
        const bool constrained = masks != nullptr && masks->constrained(0);
        if (constrained) {
            if (o_.use_cuda_graph) {
                verify_graph(index, columns, false).launch(device_.stream);
            } else {
                run_decode_call(columns, DraftContext::Commit);
            }
            fill_masks(*masks, 0, 0, std::span<const TokenId>(copy_drafts_.data(), static_cast<std::size_t>(k)));
            dead = mask_dead_[0];
            launch_sample(n, {logit_rows.data(), n}, ops::kSamplePurposeDecode);
        } else if (o_.use_cuda_graph) {
            verify_graph(index, columns).launch(device_.stream);
        } else {
            run_decode_call(columns, DraftContext::Commit);
            launch_sample(n, {logit_rows.data(), n}, ops::kSamplePurposeDecode);
        }
        CUDA_CHECK(cudaEventRecord(round_events_[3], device_.stream));
        finish_sample(n, true);
        {
            float verify = 0;
            CUDA_CHECK(cudaEventElapsedTime(&verify, round_events_[2], round_events_[3]));
            lane.verify_ms += verify;
        }
        // The accepted prefix: copied token i stands while it equals the target's own draw at its position.
        std::int32_t a = 0;
        while (a < k && copy_drafts_[static_cast<std::size_t>(a)] == sampled_tokens_[static_cast<std::size_t>(a)] &&
               failures_[static_cast<std::size_t>(a)] == runtime::PendingRowFailure::None) {
            ++a;
        }
        // The bucket's acceptance per position (the copy's own, before a reasoning close cuts the round).
        double& accept = lane.ngram_accept[static_cast<std::size_t>(copy_bucket_)];
        for (std::int32_t j = 0; j < k && j <= a; ++j) {
            accept = (1.0 - kAcceptanceWeight) * accept + kAcceptanceWeight * (j < a ? 1.0 : 0.0);
        }
        ++lane.ngram_rounds;
        lane.ngram_drafted += static_cast<std::uint64_t>(k);
        lane.ngram_accepted += static_cast<std::uint64_t>(a);
        if (a < k && inkling2::testing::tree_probe()) {
            // The tree probe (test_taps.h): the first other source agreeing through a and holding the target's token.
            const TokenId drawn = sampled_tokens_[static_cast<std::size_t>(a)];
            std::int32_t source = -1, at = 0;
            for (const auto& other :
                 proposers_[index]->propose_candidates(lane.tokens, static_cast<std::uint32_t>(k), o_.ngram_min_match, 16)) {
                if (source < 0 && at > 0 && other.tokens.size() > static_cast<std::size_t>(a) &&
                    std::equal(other.tokens.begin(), other.tokens.begin() + a, copy_drafts_.begin()) &&
                    other.tokens[static_cast<std::size_t>(a)] == drawn) {
                    source = at;
                }
                ++at;
            }
            inkling2::testing::count_copy_probe(a, source);
        }
        // As a drafter round's: the round ends at the first reasoning close it draws, and a kept column's failure, dead
        // position or unpackable row fails the request (a cut column's does not count).
        const std::int32_t matched = a;
        bool closed                = false;
        if (ban.active()) {
            for (std::int32_t i = 0; i < a; ++i) {
                if (sampled_tokens_[static_cast<std::size_t>(i)] == ban.close) {
                    a      = i;
                    closed = true;
                    break;
                }
            }
        }
        inkling2::testing::count_copy_round(k, matched, closed);
        runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
        for (std::int32_t i = 0; i <= a; ++i) {
            if (failures_[static_cast<std::size_t>(i)] != runtime::PendingRowFailure::None) {
                failure = failures_[static_cast<std::size_t>(i)];
                break;
            }
        }
        if (failure == runtime::PendingRowFailure::None && (dead & ((std::uint64_t{2} << a) - 1U)) != 0) {
            failure = runtime::PendingRowFailure::ConstraintDeadEnd;
        }
        if (const std::uint32_t at = unpackable_seen_[index]; at != kNoPosition) {
            if (at <= static_cast<std::uint32_t>(F + a)) {
                if (failure == runtime::PendingRowFailure::None) { failure = runtime::PendingRowFailure::UnpackableKv; }
            } else {
                clear_unpackable(index);
            }
        }
        failures_[0] = failure;
        if (failure != runtime::PendingRowFailure::None && failure != runtime::PendingRowFailure::ConstraintDeadEnd) {
            lane.prefix.withdraw = true;
        }
        ++lane.rounds;
        lane.drafted += static_cast<std::uint64_t>(k);
        lane.accepted += static_cast<std::uint64_t>(a);
        for (std::int32_t i = 0; i < a; ++i) { ++lane.accepted_at[static_cast<std::size_t>(i)]; }
        row_counts_[0] = a + 1;
        std::copy_n(sampled_tokens_.begin(), a + 1, round_tokens_.begin());
        pending_draft_      = {.active = true, .copy = true, .stride = kCopyStride};
        pending_firsts_[0]  = static_cast<std::uint32_t>(F);
        pending_columns_[0] = 0;
        const std::uint64_t transaction = ++transaction_;
        const std::uint64_t ns          = elapsed_ns(start);
        if (!round_captured_) {
            OneRowCost& cost = one_row_cost(lane.processed);
            rate(cost.copy_ms[n], static_cast<double>(ns) * 1e-6, ++cost.copy_n[n]);
        }
        lane.decode_ns += ns;
        lane.decode_share_ns += ns;
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, {&sequence, 1}, {round_tokens_.data(), kCopyStride},
                                     timing_since(start), {failures_.data(), 1}, {row_counts_.data(), 1}, kCopyStride);
    }

    // ---------------------------------------------------------------- trees, one row (tree-verification.md, Inkling 2)
    // A one-row round may verify a tree of drafts instead of a chain: an n-gram tree (ProgramOptions::ngram_tree_nodes:
    // the round's copy and the lane history's other sources, qwen3_5::detail::build_ngram_tree) or a DFlash2 tree
    // (draft_tree_nodes: the draft's lattice, DFlash2Drafter::build_tree). Inkling 2's attention has no tree form (a
    // column's conv taps, window and pages follow its own path), so each root-to-leaf path verifies as a row of its own:
    // path 0 (the main chain) on the row's lane, path r on shadow lane r - 1, whose state sync_shadows makes the row's at
    // the frontier (the rings' rows the lane wrote since the shadow's last sync, and the lane's block-table row with the
    // shadow's own copies of the round's last pages). The rows are one verify call (rows_verify_graph, a round of several
    // rows' graph), every column sampled as plain decoding samples the row at its position (the row's config, the draw
    // keyed by position): the decode route is lane- and width-invariant, so a path's draws are the row's plain decoding's
    // while its drafts match them, and the longest matching path (the main chain on a tie) commits plain decoding's
    // tokens. A side path's state then moves to the row's lane (promote_shadow: the rings' rows of the committed
    // positions, DSpark's too, and the pages); DFlash2's context of its committed columns goes into the row's lane at the
    // commit.
    //
    // The choice weighs expected tokens per round time as copy_choice does: a tree's main chain's expected tokens times the
    // lane's learned gain (a tree round's tokens over what its main chain alone would have given) over the tree round's
    // time by verified columns (paths x their width: tree_estimate), against the copy alone (an n-gram tree) or the
    // DFlash2 chain at kCopyMargin (a DFlash2 tree); a probe takes what the estimates did not choose, so the gain and
    // both round times stay measured (as copy_choice probes the drafter): while the estimates' choice stays the same,
    // the first kTreeProbeInterval offers after it was last made the other way, each later one twice as many offers
    // after the last, up to kTreeProbeLimit, counted over every request (TreeProbes). Measured (2026-12-08, DFlash2
    // companion, copy-heavy prompts, greedy): a probe every 32nd offer verified 28 trees in 1030 rounds, each about
    // 7.6 ms over a chain round's 10.1 ms with 2 side wins in all, decode +2.1 %. A tree round's columns are at most
    // kMaxTreePaths x kCopyStride (a DFlash2 tree's paths at most kRowStride wide: its block).
    static constexpr std::uint64_t kTreeProbeInterval = 32;
    static constexpr std::uint64_t kTreeProbeLimit    = 1024;
    struct TreeProbes {
        std::uint64_t offers = 0, next = kTreeProbeInterval, gap = kTreeProbeInterval;
        bool chose = false; // the estimates' last choice (a tree)
        // An offer's choice: the estimates' (`chosen`), or the other one on a probe.
        bool take(bool chosen) {
            ++offers;
            if (chosen != chose) {
                chose = chosen;
                gap   = kTreeProbeInterval;
                next  = offers + kTreeProbeInterval;
                return chosen;
            }
            if (offers < next) { return chosen; }
            gap  = std::min(2 * gap, kTreeProbeLimit);
            next = offers + gap;
            return !chosen;
        }
    };
    TreeProbes ngram_tree_probes_, neural_tree_probes_;

    // Tree verification's shadow lanes at all (ProgramOptions::tree_paths >= 2 and a tree option).
    [[nodiscard]] bool ngram_trees() const noexcept { return shadows_ != 0 && o_.ngram_tree_nodes != 0 && copy_window() != 0; }
    [[nodiscard]] bool neural_trees() const noexcept { return shadows_ != 0 && o_.draft_tree_nodes != 0 && dflash2_; }

    // The lane state tree rounds copy between a row's lane and its shadow lanes (ops::inkling2::LaneRing): each visit's
    // conv rings (the K and V inputs one ring of two heads, the post-attention and post-MLP inputs another) and BF16
    // window (K then V: 2 x kKvHeads heads of kWindowRingPages pages), or the quantized windows' code and side planes
    // (each 2 x sliding visits x kKvHeads heads); DSpark's rings apart (promote_shadow alone copies them: a verify call
    // writes a lane's, never reads them). And each logical lane's id kCopyStride times (DFlash2's context_into).
    void build_tree_rings() {
        namespace ik                       = ops::inkling2;
        const StateLayout& layout          = forward_.layout();
        const std::int64_t lane_bytes      = layout.lane_words * 2;
        auto* images                       = static_cast<std::uint8_t*>(images_.p);
        constexpr std::int32_t kWindowRing = ik::kWindowRingPages * ik::kKeyUnit;
        std::vector<ik::LaneRing> rings;
        for (const VisitState& v : layout.visits) {
            for (const auto [first, second] : {std::pair{v.key_ring, v.value_ring}, std::pair{v.attention_ring, v.mlp_ring}}) {
                rings.push_back({.base        = images + first * 2,
                                 .lane_stride = lane_bytes,
                                 .head_stride = (second - first) * 2,
                                 .heads       = 2,
                                 .ring_rows   = ik::kRingPositions,
                                 .row_bytes   = static_cast<std::int32_t>((second - first) * 2 / ik::kRingPositions)});
            }
            if (v.window_k >= 0) {
                const std::int64_t head = std::int64_t{kWindowRing} * ik::kHeadDim; // a head's words
                if (v.window_v != v.window_k + head * ik::kKvHeads) {
                    throw std::logic_error("Inkling 2: a window's V does not follow its K");
                }
                rings.push_back({.base        = images + v.window_k * 2,
                                 .lane_stride = lane_bytes,
                                 .head_stride = head * 2,
                                 .heads       = 2 * ik::kKvHeads,
                                 .ring_rows   = kWindowRing,
                                 .row_bytes   = ik::kHeadDim * 2});
            }
        }
        if (window_codes_.p != nullptr) {
            const ik::KvRowBytes bytes = ik::kv_row_bytes(o_.window_codec); // K and V rows alike (window_code_bytes)
            const std::int32_t heads   = 2 * layout.sliding_visits * ik::kKvHeads;
            const auto plane = [&](void* base, std::int64_t lane_stride, std::int32_t row) {
                rings.push_back({.base        = static_cast<std::uint8_t*>(base),
                                 .lane_stride = lane_stride,
                                 .head_stride = std::int64_t{kWindowRing} * row,
                                 .heads       = heads,
                                 .ring_rows   = kWindowRing,
                                 .row_bytes   = row});
            };
            plane(window_codes_.p, window_code_bytes(layout, o_.window_codec), static_cast<std::int32_t>(bytes.key_code));
            plane(window_side_.p, window_side_bytes(layout, o_.window_codec), static_cast<std::int32_t>(bytes.key_side));
        }
        const auto upload_rings = [](const std::vector<ik::LaneRing>& from, DeviceBuffer& to, std::int32_t& count,
                                     std::int32_t& largest) {
            count   = static_cast<std::int32_t>(from.size());
            largest = 0;
            for (const ik::LaneRing& r : from) { largest = std::max(largest, r.ring_rows); }
            if (from.empty()) { return; }
            to = DeviceBuffer(sizeof(ik::LaneRing) * from.size());
            CUDA_CHECK(cudaMemcpy(to.p, from.data(), sizeof(ik::LaneRing) * from.size(), cudaMemcpyHostToDevice));
        };
        upload_rings(rings, tree_rings_, tree_ring_count_, tree_largest_ring_);
        if (drafter_) { upload_rings(drafter_->lane_rings(), dspark_rings_, dspark_ring_count_, dspark_largest_ring_); }
        std::vector<std::int32_t> ids(lanes_.size() * kCopyStride);
        for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<std::int32_t>(i / kCopyStride); }
        lane_ids_ = DeviceBuffer(4 * ids.size());
        CUDA_CHECK(cudaMemcpy(lane_ids_.p, ids.data(), 4 * ids.size(), cudaMemcpyHostToDevice));
    }
    // Logical lane `index`'s id kCopyStride times, in device memory (context_into's lanes for a side path's columns).
    [[nodiscard]] const std::int32_t* lane_ids(std::uint32_t index) const noexcept {
        return static_cast<const std::int32_t*>(lane_ids_.p) + static_cast<std::size_t>(index) * kCopyStride;
    }

    // Readies shadow lanes 0 .. count - 1 for a tree round of lane `index` at frontier F writing positions F .. end - 1.
    // Each shadow's rings take the lane's rows of the positions since its last sync for this lane's binding (all of
    // them for another lane or binding: every ring slot, whichever position it holds); its block-table row takes the
    // lane's through the round's last page, then names its own copies of the round's pages (each the lane's, so rows
    // below F in them are the lane's). A shadow's rows of positions F and past are its last round's or another lane's;
    // the round writes each before any column reads it, and the slots of positions it writes alias only positions
    // older than any column reads (the rings' slack: the conv rings' 29 columns, the windows' 64 positions).
    void sync_shadows(std::uint32_t index, std::int32_t count, std::int32_t F, std::int32_t end) {
        namespace ik       = ops::inkling2;
        const Lane& lane   = lanes_[index];
        LaneKv& kv         = kv_lanes_[index];
        const auto N       = static_cast<std::uint32_t>(lanes_.size());
        const cudaStream_t s = device_.stream;
        map_lane_pages(index, end);
        const auto first_page = static_cast<std::uint32_t>(F / ik::kKeyUnit);
        const auto last_page  = static_cast<std::uint32_t>((end - 1) / ik::kKeyUnit);
        const std::uint32_t pages = last_page - first_page + 1U;
        if (count < 1 || static_cast<std::uint32_t>(count) > shadows_ || pages > 2U || last_page >= kv.mapped) {
            throw std::logic_error("Inkling 2: a tree round outside its shadow lanes or pages");
        }
        std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> cow;
        for (std::uint32_t p = first_page; p <= last_page; ++p) {
            if (!kv.pages[p].valid()) { throw std::logic_error("Inkling 2: a tree round writes a page its lane does not own"); }
        }
        for (std::int32_t k = 0; k < count; ++k) {
            const auto shadow   = static_cast<std::size_t>(k);
            const KVExecutionRowHandle row = kv_rows_[N + shadow].handle();
            const Tensor from   = tables_->row(kv_rows_[index].handle());
            const Tensor to     = tables_->row(row);
            CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, 4ULL * (last_page + 1U), cudaMemcpyDeviceToDevice, s));
            const auto own = std::span<const DeviceKVPageLease>(shadow_pages_).subspan(2U * shadow, pages);
            tables_->publish(row, first_page, own, s);
            for (std::uint32_t p = 0; p < pages; ++p) { cow.emplace_back(kv.pages[first_page + p].handle(), own[p].handle()); }
            Shadow& state  = shadow_state_[shadow];
            const bool full = state.owner != static_cast<std::int32_t>(index) || state.epoch != lane.epoch || state.synced > static_cast<std::uint32_t>(F);
            const ik::LaneCopyArgs args{.rings        = static_cast<const ik::LaneRing*>(tree_rings_.p),
                                        .count        = tree_ring_count_,
                                        .largest_ring = tree_largest_ring_,
                                        .source       = static_cast<std::int32_t>(index),
                                        .target       = static_cast<std::int32_t>(N + shadow),
                                        .first        = full ? 0 : static_cast<std::int32_t>(state.synced),
                                        .end          = full ? std::max(F, tree_largest_ring_) : F};
            ik::copy_lane_positions(args, s);
            inkling2::testing::count_shadow_sync(full);
            state = {.owner = static_cast<std::int32_t>(index), .epoch = lane.epoch, .synced = static_cast<std::uint32_t>(F)};
        }
        (void)pool_->copy_pages(cow, s);
    }

    // A side path's state into its row's lane after a tree round at frontier F that verified `width` columns a path:
    // shadow `shadow`'s rows of the committed positions F .. end - 1 in every ring (DSpark's too), and its pages over the
    // lane's (rows past `end` in them are rejected columns' either way).
    void promote_shadow(std::uint32_t index, std::int32_t shadow, std::int32_t F, std::int32_t end, std::int32_t width) {
        namespace ik         = ops::inkling2;
        const cudaStream_t s = device_.stream;
        const auto from      = static_cast<std::int32_t>(lanes_.size()) + shadow;
        for (const auto& [rings, count, largest] :
             {std::tuple{&tree_rings_, tree_ring_count_, tree_largest_ring_},
              std::tuple{&dspark_rings_, dspark_ring_count_, dspark_largest_ring_}}) {
            if (count == 0) { continue; }
            ik::copy_lane_positions({.rings        = static_cast<const ik::LaneRing*>(rings->p),
                                     .count        = count,
                                     .largest_ring = largest,
                                     .source       = from,
                                     .target       = static_cast<std::int32_t>(index),
                                     .first        = F,
                                     .end          = end},
                                    s);
        }
        LaneKv& kv            = kv_lanes_[index];
        const auto first_page = static_cast<std::uint32_t>(F / ik::kKeyUnit);
        const auto last_page  = static_cast<std::uint32_t>((F + width - 1) / ik::kKeyUnit);
        std::vector<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> back;
        for (std::uint32_t p = first_page; p <= last_page; ++p) {
            back.emplace_back(shadow_pages_[2U * static_cast<std::size_t>(shadow) + (p - first_page)].handle(),
                              kv.pages[p].handle());
        }
        (void)pool_->copy_pages(back, s);
    }

    // A tree round's time (ms) of `columns` verified columns (paths x width; a DFlash2 tree's with its draft): measured,
    // else interpolated between measured column counts, else extrapolated from the nearest measured one, else the
    // chain round of `width` columns (the copy's, or DFlash2's) and the rest at a verified column's slope.
    [[nodiscard]] double tree_estimate(const OneRowCost& cost, std::uint32_t processed, std::size_t columns, bool neural,
                                       std::int32_t width) const noexcept {
        const auto& ms = neural ? cost.neural_tree_ms : cost.tree_ms;
        const auto& n  = neural ? cost.neural_tree_n : cost.tree_n;
        columns        = std::min(columns, kTreeCostColumns - 1);
        if (n[columns] != 0) { return ms[columns]; }
        std::size_t below = 0, above = 0;
        for (std::size_t c = 2; c < kTreeCostColumns; ++c) {
            if (n[c] == 0) { continue; }
            if (c < columns) { below = c; }
            if (c > columns && above == 0) { above = c; }
        }
        if (below != 0 && above != 0) {
            const double t = static_cast<double>(columns - below) / static_cast<double>(above - below);
            return (1.0 - t) * ms[below] + t * ms[above];
        }
        // A verified column's cost: the measured copy widths' slope (narrowest to widest), at least the prior's.
        const double unit = plain_unit(cost, processed);
        double slope      = unit * kDraftCost;
        std::size_t narrow = 0, wide = 0;
        for (std::size_t w = 2; w < kCopyCostColumns; ++w) {
            if (cost.copy_n[w] == 0) { continue; }
            if (narrow == 0) { narrow = w; }
            wide = w;
        }
        if (wide > narrow) {
            slope = std::max(slope, (cost.copy_ms[wide] - cost.copy_ms[narrow]) / static_cast<double>(wide - narrow));
        }
        if (const std::size_t at = below != 0 ? below : above; at != 0) {
            return std::max(unit, ms[at] + slope * (static_cast<double>(columns) - static_cast<double>(at)));
        }
        const auto w     = static_cast<std::size_t>(std::clamp(width, 2, static_cast<std::int32_t>(kCopyStride)));
        const double base = neural ? drafter_round_estimate(cost, processed, w) : copy_estimate(cost, processed, w);
        return base + slope * (static_cast<double>(columns) - static_cast<double>(w));
    }
    // A DFlash2 chain round of `width` verify columns, its draft included: measured, else the drafter rounds' mean.
    [[nodiscard]] double drafter_round_estimate(const OneRowCost& cost, std::uint32_t processed, std::size_t width) const noexcept {
        return width < kCopyCostColumns && cost.drafter_n[width] != 0 ? cost.drafter_ms[width]
                                                                      : drafter_estimate(cost, processed);
    }

    // The round's n-gram tree (empty: none, or the copy alone expects more): the copy (copy_drafts_, the main chain) and
    // the lane history's other sources, best first, at most the copy deep (and a draft fewer than the row's budget, and a
    // path of kCopyStride columns); of the trees of 2 .. 1 + shadows_ paths, the one with the most expected tokens per
    // estimated round time, where it beats the copy alone (or the offer is a probe and it does not).
    [[nodiscard]] runtime::speculative::NgramTree ngram_tree_for(std::uint32_t index, std::uint32_t remaining) {
        using runtime::speculative::NgramTree;
        const inkling2::testing::TreePolicy policy = inkling2::testing::tree_policy();
        Lane& lane = lanes_[index];
        if (policy == inkling2::testing::TreePolicy::Never || copy_count_ < 2 || remaining < 3) { return {}; }
        const auto copy             = static_cast<std::uint32_t>(copy_count_);
        const std::uint32_t paths   = 1U + shadows_;
        // (at most --ngram-tree-nodes - 2 deep, so a side path has a column beside the main chain: a full window's copy,
        // 15 drafts, would otherwise leave a 16-node tree no room and never form one)
        const std::uint32_t depth   = std::min({copy, remaining - 1U, kCopyStride - 1U, o_.ngram_tree_nodes - 2U,
                                                static_cast<std::uint32_t>(ops::kSpeculativeTreeMaxPathLength - 1)});
        if (depth < 2) { return {}; }
        std::vector<runtime::speculative::NgramMatch> candidates{runtime::speculative::NgramMatch{
            .tokens = std::vector<TokenId>(copy_drafts_.begin(), copy_drafts_.begin() + static_cast<std::ptrdiff_t>(copy)),
            .matched = 0}};
        // (the first candidate is usually the copy's own source again: build_ngram_tree drops the repeat)
        for (auto& other : proposers_[index]->propose_candidates(lane.tokens, depth, o_.ngram_min_match, 2U * paths + 1U)) {
            candidates.push_back(std::move(other));
        }
        if (candidates.size() < 2) { return {}; }
        const OneRowCost& cost = one_row_cost(lane.processed);
        const double p         = lane.ngram_accept[static_cast<std::size_t>(copy_bucket_)];
        double best_score      = -1.0;
        runtime::speculative::NgramTree best;
        for (std::uint32_t r = 2; r <= paths; ++r) {
            const std::uint32_t nodes = std::min(o_.ngram_tree_nodes, r * (depth + 1U));
            if (nodes < depth + 2U) { continue; }
            runtime::speculative::NgramTree tree = runtime::speculative::build_ngram_tree(candidates, {.depth = depth, .nodes = nodes, .paths = r}, vocab_);
            if (!tree.tree()) { continue; }
            std::int32_t W = 0;
            for (std::int32_t q = 0; q < tree.row.paths; ++q) { W = std::max<std::int32_t>(W, tree.row.path_length[q]); }
            const double score = lane.ngram_tree_gain * copy_tokens(p, tree.row.main_depth) /
                                 tree_estimate(cost, lane.processed, static_cast<std::size_t>(tree.row.paths * W), false, W);
            if (score > best_score) {
                best_score = score;
                best       = std::move(tree);
            }
        }
        if (!best.tree() || policy == inkling2::testing::TreePolicy::Always) { return best; }
        // A probe takes what the estimates did not choose (both stay measured).
        const double alone = copy_tokens(p, copy_count_) / copy_estimate(cost, lane.processed, copy + 1U);
        return ngram_tree_probes_.take(best_score > alone) ? std::move(best) : runtime::speculative::NgramTree{};
    }

    // A DFlash2 round's tree over the k drafts its chain would verify (k + 1 columns a path): its paths (1 + shadows_)
    // and columns (at most --draft-tree-nodes, and the main chain and a full-depth branch a side path). Taken where the
    // lane's learned gain over the tree's estimated time beats the chain's tokens over its time by kCopyMargin, the other
    // way on a probe (TreeProbes). {0, 0}: the chain.
    struct NeuralTreeShape {
        std::int32_t paths = 0, nodes = 0;
    };
    NeuralTreeShape neural_tree_choice(Lane& lane, std::int32_t k) {
        if (k < 1) { return {}; }
        const std::int32_t W     = k + 1;
        const auto paths         = static_cast<std::int32_t>(1U + shadows_);
        const std::int32_t nodes = std::min(static_cast<std::int32_t>(o_.draft_tree_nodes), 1 + paths * k);
        if (nodes < k + 2) { return {}; }
        const NeuralTreeShape shape{paths, nodes};
        if (const inkling2::testing::TreePolicy policy = inkling2::testing::tree_policy();
            policy != inkling2::testing::TreePolicy::Cost) {
            return policy == inkling2::testing::TreePolicy::Always ? shape : NeuralTreeShape{};
        }
        const OneRowCost& cost = one_row_cost(lane.processed);
        const double chain     = 1.0 / drafter_round_estimate(cost, lane.processed, static_cast<std::size_t>(W));
        const double tree =
            lane.neural_tree_gain / tree_estimate(cost, lane.processed, static_cast<std::size_t>(paths * W), true, W);
        return neural_tree_probes_.take(tree > chain * (1.0 + kCopyMargin)) ? shape : NeuralTreeShape{};
    }

    // What a tree round's main chain stands for: a copy's `chain` drafts (an n-gram tree), or DFlash2's k verified drafts
    // and their confidences (the calibration learns the main chain's outcome as a chain round would have verified it).
    struct TreeRound {
        bool neural          = false;
        std::int32_t chain   = 0;
        std::uint32_t remaining = 0;
        std::span<const float> confidences;
    };

    // A tree round (ngram_tree_for or DFlash2Drafter::build_tree formed `row`, its column c's draft drafts[c - 1]).
    PendingBatch decode_tree(SequenceHandle sequence, const ops::SpeculativeTreeRow& row, std::span<const TokenId> drafts,
                             const TreeRound& round, runtime::TokenMaskProvider* masks, Clock::time_point start) {
        const std::uint32_t index = lane_of(sequence);
        Lane& lane                = lanes_[index];
        const auto F              = static_cast<std::int32_t>(lane.processed);
        const std::int32_t R      = row.paths;
        const std::int32_t N      = row.nodes;
        std::int32_t W            = 2;
        for (std::int32_t r = 0; r < R; ++r) { W = std::max<std::int32_t>(W, row.path_length[r]); }
        if (R < 2 || R > static_cast<std::int32_t>(1U + shadows_) || N < 3 || static_cast<std::size_t>(N - 1) > drafts.size() ||
            W > static_cast<std::int32_t>(round.neural ? kRowStride : kCopyStride) || F + W > static_cast<std::int32_t>(o_.max_context)) {
            throw std::logic_error("Inkling 2: a tree round outside its plan");
        }
        // Each path's columns: the pending input, its drafts, then its last token again to the round's width (written at
        // positions past its drafts as a rejected draft's, never verified).
        std::array<std::array<TokenId, kCopyStride>, kMaxTreePaths> path{};
        for (std::int32_t r = 0; r < R; ++r) {
            auto& tokens = path[static_cast<std::size_t>(r)];
            tokens[0]    = lane.tokens[static_cast<std::size_t>(F)];
            for (std::int32_t i = 1; i < W; ++i) {
                tokens[static_cast<std::size_t>(i)] =
                    i < row.path_length[r] ? drafts[static_cast<std::size_t>(row.path_columns[r][i] - 1)]
                                           : tokens[static_cast<std::size_t>(i - 1)];
            }
        }
        // The verify call: row r's W columns at F .. F + W - 1 on its lane (the row's, then shadow r - 1), every column
        // sampled as the row's plain decoding at its position.
        CallPlan call;
        call.first.assign(physical_lanes_, 0);
        call.group_width = ops::inkling2::kDSparkBlock; // a round of several rows' call: its graph
        std::array<std::uint32_t, kMaxSampleRows> sample_lanes{};
        std::array<std::int32_t, kMaxSampleRows> logit_rows{}, positions{};
        for (std::int32_t r = 0; r < R; ++r) {
            const auto physical = static_cast<std::int32_t>(r == 0 ? index : lanes_.size() + static_cast<std::size_t>(r - 1));
            for (std::int32_t i = 0; i < W; ++i) {
                const auto column = static_cast<std::size_t>(r * W + i);
                call.tokens.push_back(path[static_cast<std::size_t>(r)][static_cast<std::size_t>(i)]);
                call.lane.push_back(physical);
                call.position.push_back(F + i);
                sample_lanes[column] = index;
                logit_rows[column]   = static_cast<std::int32_t>(column);
                positions[column]    = F + i;
            }
        }
        if (prefix_) { order_after_cache(call); } // a restore of the lane lands before the shadows read it
        sync_shadows(index, R - 1, F, F + W);
        upload(call);
        const auto T = static_cast<std::size_t>(R * W);
        const runtime::ReasoningBan ban = masks != nullptr ? masks->reasoning_ban(0) : runtime::ReasoningBan{};
        stage_sample({sample_lanes.data(), T}, {logit_rows.data(), T}, ops::kSamplePurposeDecode, masks,
                     {positions.data(), T}, true);
        DecodeGraphExecutable* verify = o_.use_cuda_graph ? &rows_verify_graph(R, W) : nullptr; // a capture first: untimed
        CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream));
        if (verify != nullptr) {
            verify->launch(device_.stream);
        } else {
            run_decode_call(R * W, DraftContext::Commit);
        }
        launch_sample(T, {logit_rows.data(), T}, ops::kSamplePurposeDecode);
        CUDA_CHECK(cudaEventRecord(round_events_[3], device_.stream));
        finish_sample(T, true);
        {
            float draft = 0, gap = 0, verify_ms = 0;
            if (round.neural) {
                CUDA_CHECK(cudaEventElapsedTime(&draft, round_events_[0], round_events_[1]));
                CUDA_CHECK(cudaEventElapsedTime(&gap, round_events_[1], round_events_[2]));
            }
            CUDA_CHECK(cudaEventElapsedTime(&verify_ms, round_events_[2], round_events_[3]));
            lane.draft_ms += draft, lane.gap_ms += gap, lane.verify_ms += verify_ms;
        }
        // Each path's accepted drafts (a draft stands while it equals the target's draw at the column before it); the
        // longest path wins, the main chain on a tie.
        std::array<std::int32_t, kMaxTreePaths> accepted{};
        std::int32_t best = 0;
        for (std::int32_t r = 0; r < R; ++r) {
            const auto o = static_cast<std::size_t>(r * W);
            std::int32_t a = 0;
            while (a + 1 < row.path_length[r] &&
                   path[static_cast<std::size_t>(r)][static_cast<std::size_t>(a + 1)] == sampled_tokens_[o + static_cast<std::size_t>(a)] &&
                   failures_[o + static_cast<std::size_t>(a)] == runtime::PendingRowFailure::None) {
                ++a;
            }
            accepted[static_cast<std::size_t>(r)] = a;
            if (a > accepted[static_cast<std::size_t>(best)]) { best = r; }
        }
        const auto o = static_cast<std::size_t>(best * W);
        std::int32_t a = accepted[static_cast<std::size_t>(best)];
        // As a chain round's: the round ends at the first reasoning close it draws (and at the budget), and a kept column's
        // failure fails the request (a cut column's does not count).
        bool closed = false;
        if (ban.active()) {
            for (std::int32_t i = 0; i < a; ++i) {
                if (sampled_tokens_[o + static_cast<std::size_t>(i)] == ban.close) {
                    a      = i;
                    closed = true;
                    break;
                }
            }
        }
        const std::int32_t kept = std::min(a, static_cast<std::int32_t>(round.remaining) - 1);
        runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
        for (std::int32_t i = 0; i <= kept; ++i) {
            if (failures_[o + static_cast<std::size_t>(i)] != runtime::PendingRowFailure::None) {
                failure = failures_[o + static_cast<std::size_t>(i)];
                break;
            }
        }
        failures_[0] = failure;
        if (failure != runtime::PendingRowFailure::None && failure != runtime::PendingRowFailure::ConstraintDeadEnd) {
            lane.prefix.withdraw = true;
        }
        // A side path's committed positions' state into the row's lane.
        if (best != 0) { promote_shadow(index, best - 1, F, F + kept + 1, W); }
        // Statistics: a round of the tree's drafts, of which the winning path's; its depth past the main chain (the first
        // column it does not share with path 0) and the drafts it accepted from there.
        std::int32_t branch = 0;
        if (best != 0) {
            branch = 1;
            while (branch < row.path_length[best] && branch < row.path_length[0] &&
                   row.path_columns[best][branch] == row.path_columns[0][branch]) {
                ++branch;
            }
        }
        const std::int32_t side_tokens = best != 0 ? std::max(0, kept - branch + 1) : 0;
        inkling2::testing::count_tree_round(best != 0, side_tokens);
        // The main chain's outcome alone: path 0's accepted drafts, as the round cut them.
        const std::int32_t main_taken = std::min(accepted[0], kept);
        ++lane.rounds;
        lane.drafted += static_cast<std::uint64_t>(N - 1);
        lane.accepted += static_cast<std::uint64_t>(kept);
        for (std::int32_t i = 0; i < kept; ++i) { ++lane.accepted_at[static_cast<std::size_t>(i)]; }
        const auto gain_of = [](double& gain, double sample) {
            gain = (1.0 - kAcceptanceWeight) * gain + kAcceptanceWeight * sample;
        };
        if (round.neural) {
            ++lane.tree_rounds;
            if (best != 0) {
                ++lane.tree_side_rounds;
                lane.tree_side_accepted += static_cast<std::uint64_t>(side_tokens);
            }
            observe_drafts(lane, round.confidences, round.chain, std::min(accepted[0], round.chain));
            gain_of(lane.neural_tree_gain, static_cast<double>(kept + 1) / (1.0 + static_cast<double>(main_taken)));
        } else {
            ++lane.ngram_rounds;
            lane.ngram_drafted += static_cast<std::uint64_t>(N - 1);
            lane.ngram_accepted += static_cast<std::uint64_t>(kept);
            ++lane.ngram_tree_rounds;
            if (best != 0) {
                ++lane.ngram_tree_side_rounds;
                lane.ngram_tree_side_accepted += static_cast<std::uint64_t>(side_tokens);
            }
            // The copy's bucket learns its main chain's acceptance (the drafts path 0 held before it was rejected).
            double& accept = lane.ngram_accept[static_cast<std::size_t>(copy_bucket_)];
            for (std::int32_t j = 0; j < row.main_depth && j <= accepted[0]; ++j) {
                accept = (1.0 - kAcceptanceWeight) * accept + kAcceptanceWeight * (j < accepted[0] ? 1.0 : 0.0);
            }
            // The tree's gain over the copy alone: the main chain's tokens, and where it took the whole main chain the
            // copy's expected rest past it.
            double chain = 1.0 + static_cast<double>(main_taken);
            if (!closed && accepted[0] == row.main_depth && kept == accepted[0] && round.chain > row.main_depth) {
                chain += copy_tokens(accept, round.chain - row.main_depth) - 1.0;
            }
            gain_of(lane.ngram_tree_gain, static_cast<double>(kept + 1) / chain);
        }
        // The pending round: the winning path's tokens, its columns the commit's (DFlash2's context: a side path's into
        // the row's lane).
        const std::uint32_t stride = round.neural ? kRowStride : kCopyStride;
        row_counts_[0]             = kept + 1;
        std::copy_n(sampled_tokens_.begin() + static_cast<std::ptrdiff_t>(o), kept + 1, round_tokens_.begin());
        pending_draft_ = round.neural ? PendingDraft{.active = true}
                                      : PendingDraft{.active = true, .copy = true, .stride = kCopyStride, .shadow = best != 0};
        pending_firsts_[0]  = static_cast<std::uint32_t>(F);
        pending_columns_[0] = best * W;
        const std::uint64_t transaction = ++transaction_;
        const std::uint64_t ns          = elapsed_ns(start);
        if (!round_captured_) {
            OneRowCost& cost       = one_row_cost(lane.processed);
            const auto columns     = static_cast<std::size_t>(R * W);
            auto& ms               = round.neural ? cost.neural_tree_ms : cost.tree_ms;
            auto& n                = round.neural ? cost.neural_tree_n : cost.tree_n;
            rate(ms[columns], static_cast<double>(ns) * 1e-6, ++n[columns]);
        }
        // (A DFlash2 tree round leaves the drafter rounds' statistics alone: drafter_estimate, the chain's cost where its
        // width is unmeasured, would take its time. The two-sided probe keeps the chain measured; copy_choice weighs a
        // copy against the chain round.)
        lane.decode_ns += ns;
        lane.decode_share_ns += ns;
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, {&sequence, 1}, {round_tokens_.data(), stride},
                                     timing_since(start), {failures_.data(), 1}, {row_counts_.data(), 1}, stride);
    }

    // ---------------------------------------------------------------- DSpark, several rows (design §13.7)
    // Rows decoding together draft together: every row's block is drafted (the rows one after another), and one verify
    // call takes 1 + K columns of each row (K the round's one width: a graph per (rows, K) instead of one per mix of
    // widths), each column sampled as decoding would. The decode route is width-invariant (a lane's columns'
    // bits do not depend on the other lanes' columns, the forward test's wide_lanes), so a round of several rows
    // commits the tokens their plain decoding would, as a one-row round does.
    //
    // The width is the one that makes the most of the rows' calibrated drafts per verify time: the rows' expected
    // tokens at K (draft_length.h, each row capped by its budget) over the verify call's device time at K. The rounds
    // measure that cost line themselves (rows_cost_, per row count: the plain round's and each width's device time, as
    // EWMAs), since it moves with the context (attention is per lane, the experts' union per column). A batch size
    // whose drafted rounds commit fewer tokens per host millisecond than its plain rounds decodes plainly, drafting
    // again every kRowsProbe rounds to re-measure; a plain round every kRowsPlainProbe drafted rounds keeps the plain
    // rate measured.
    struct RowsCost {
        double plain_ms = 0;                                         // a plain round's forward and sample (device)
        std::array<double, ops::inkling2::kDSparkBlock> verify_ms{}; // [k]: the verify call of 1 + k columns a row
        double plain_wall = 0, draft_wall = 0, draft_tokens = 0;     // host ms of a round; a drafted round's tokens
        std::uint64_t plain_samples = 0, draft_samples = 0;          // the rates' samples so far (rate)
        std::uint64_t rounds = 0, skipped = 0;                       // drafted rounds; plain ones since the last draft
        // What the policy did since the last report (report_rows): the widths it chose, the rounds it left plain, the
        // dealt rounds' expected tokens over K each's at the same columns, and the rounds that dealt a row every draft
        // it had while it could have drafted more.
        std::array<std::uint64_t, ops::inkling2::kDSparkBlock> widths{};
        std::uint64_t plain_rounds = 0;
        double own_ratio = 0;
        std::uint64_t own_rounds = 0, saturated = 0;
    };
    static constexpr std::uint64_t kRowsReport = 256; // drafted rounds between a batch size's Debug reports
    // The cost line moves with the context (attention reads every key of each lane, the drafter's full layer too; the
    // acceptance moves with the text): rounds are measured per row count and per bucket of the rows' longest context,
    // up to 2K, 4K, ... 128K and beyond (2026-11-26: costs measured at 100K and taken for 2K rounds kept drafting on
    // there at 18 % acceptance, 17 % slower than plain).
    static constexpr std::size_t kContextBuckets = 8;
    [[nodiscard]] static std::size_t context_bucket(std::uint32_t longest) noexcept {
        std::size_t bucket = 0;
        while (bucket + 1 < kContextBuckets && (std::uint64_t{2048} << bucket) < longest) { ++bucket; }
        return bucket;
    }
    [[nodiscard]] std::uint32_t longest_context(std::span<const SequenceHandle> sequences) const noexcept {
        std::uint32_t longest = 0;
        for (const SequenceHandle& s : sequences) { longest = std::max(longest, lanes_[lane_of(s)].processed); }
        return longest;
    }
    [[nodiscard]] RowsCost& rows_cost(std::span<const SequenceHandle> sequences) noexcept {
        return rows_cost_[sequences.size()][context_bucket(longest_context(sequences))];
    }
    static constexpr double kCostWeight            = 0.1;
    static constexpr double kColumnPrior           = 0.1; // a width's cost in plain rounds a draft, before any is measured
    static constexpr std::uint64_t kRowsProbe      = 16;
    static constexpr std::uint64_t kRowsPlainProbe = 64;
    static void ewma(double& value, double sample) noexcept {
        value = value == 0.0 ? sample : (1.0 - kCostWeight) * value + kCostWeight * sample;
    }
    // The plain and drafted rates: the mean of a bucket's first 1 / kCostWeight samples, then the EWMA. An EWMA seeded
    // at full weight by a cold bucket's first round (its captures excluded, its text's first tokens) that started low
    // recovered by a tenth a probe, one probe in kRowsProbe rounds: cold 2K buckets of four rows left 143-375 rounds
    // plain where drafting was faster (2026-11-26). `samples` counts this one.
    static void rate(double& value, double sample, std::uint64_t samples) noexcept {
        const double weight = std::max(kCostWeight, 1.0 / static_cast<double>(samples));
        value               = samples <= 1 ? sample : (1.0 - weight) * value + weight * sample;
    }

    // Whether every row could draft (or copy, with copies on): its one pending input (no forced tokens), its drafter
    // context (F >= 1), a whole block of positions left in the context, no penalty counting its draws and no token
    // constraint. A grammar and a reasoning ban are fine, as in a one-row round.
    [[nodiscard]] bool rows_eligible(std::span<const SequenceHandle> sequences,
                                     std::span<const runtime::RoundBudget> budgets) const {
        if ((!drafting() && copy_window() == 0) || lossless_ || sequences.size() < 2 || budgets.size() != sequences.size()) {
            return false;
        }
        for (std::size_t r = 0; r < sequences.size(); ++r) {
            const Lane& lane = lanes_[lane_of(sequences[r])];
            if (lane.penalties || lane.constraint || lane.processed == 0 || lane.tokens.size() != lane.processed + 1U ||
                std::uint64_t{lane.processed} + ops::inkling2::kDSparkBlock > o_.max_context ||
                budgets[r].generated_tokens_remaining == 0) {
                return false;
            }
        }
        return true;
    }

    struct RowCopy {
        std::int32_t count = 0; // drafts copied, 0: none
        int bucket         = -1;
        std::array<TokenId, ops::inkling2::kMarkovSteps> tokens{};
    };
    // N-gram copies in a round of several rows: each row's copy of its longest earlier match, at most a row's group of
    // kDSparkBlock columns less its input (as many as a drafter's block), its context's room and its budget less the
    // bonus, into row_copies_ (in the Engine's row order; count 0: none). Whether any row has one.
    bool propose_row_copies(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets) {
        bool any = false;
        for (std::size_t r = 0; r < sequences.size(); ++r) {
            RowCopy& copy             = row_copies_[r];
            copy                      = {};
            const std::uint32_t index = lane_of(sequences[r]);
            const Lane& lane          = lanes_[index];
            index_copies(index, lane.tokens.size());
            const std::uint32_t limit =
                std::min({copy_window(), static_cast<std::uint32_t>(ops::inkling2::kMarkovSteps),
                          budgets[r].generated_tokens_remaining - 1U, o_.max_context - 1U - lane.processed});
            if (limit == 0) { continue; }
            const runtime::speculative::NgramProposer::Match match =
                proposers_[index]->propose(lane.tokens, limit, o_.ngram_min_match);
            if (match.tokens.empty()) { continue; }
            copy.count  = static_cast<std::int32_t>(match.tokens.size());
            copy.bucket = ngram_bucket(match.matched);
            std::copy(match.tokens.begin(), match.tokens.end(), copy.tokens.begin());
            any = true;
        }
        return any;
    }

    // A round of several rows drafts (or copies) when they are eligible and their batch size's measured rates favour
    // it. With copies and no drafter, a round in which no row has a copy is plain.
    [[nodiscard]] bool dspark_rows_round(std::span<const SequenceHandle> sequences,
                                         std::span<const runtime::RoundBudget> budgets) {
        if (!rows_eligible(sequences, budgets) || !o_.use_cuda_graph) { return false; }
        if (copy_window() != 0 && !propose_row_copies(sequences, budgets) && !drafting()) { return false; }
        RowsCost& cost = rows_cost(sequences);
        if (!o_.draft_tokens_auto && drafting()) { return true; } // a fixed --draft-tokens drafts every round
        // The plain rate is measured after the first drafted round, and kept measured by a plain round every
        // kRowsPlainProbe drafted rounds.
        if (cost.rounds != 0 && cost.skipped == 0 && (cost.plain_wall == 0.0 || cost.rounds % kRowsPlainProbe == 0)) {
            ++cost.skipped;
            return false;
        }
        if (cost.plain_wall == 0.0 || cost.draft_wall == 0.0) {
            cost.skipped = 0;
            return true;
        }
        const double drafted = cost.draft_tokens / cost.draft_wall;
        const double plain   = static_cast<double>(sequences.size()) / cost.plain_wall;
        if (drafted >= plain || ++cost.skipped >= kRowsProbe) {
            cost.skipped = 0;
            return true;
        }
        ++cost.plain_rounds;
        for (const SequenceHandle& s : sequences) { ++lanes_[lane_of(s)].rates_plain; }
        return false;
    }

    // A batch size's Debug report every kRowsReport drafted rounds: the widths chosen, the rounds the rates left plain,
    // the cost line and both rates, and the graphs captured and evicted so far.
    void report_rows(std::size_t rows, std::size_t bucket, RowsCost& cost) {
        if (!o_.diagnostics.callback || cost.rounds % kRowsReport != 0) { return; }
        std::string widths;
        for (std::size_t k = 0; k < cost.widths.size(); ++k) {
            if (cost.widths[k] != 0) { widths += " K" + std::to_string(k) + ":" + std::to_string(cost.widths[k]); }
        }
        char text[768];
        std::snprintf(text, sizeof(text),
                      "Inkling 2 %s rounds of %zu rows, contexts up to %lluK: widths%s; %llu rounds plain by the "
                      "rates; plain round %.2f "
                      "ms (device), %.2f ms (host), %.3f tok/ms; drafted round %.2f ms (host), %.2f tokens, %.3f tok/ms; "
                      "verify ms by width %.2f %.2f %.2f %.2f %.2f %.2f %.2f; graphs of these rounds %llu captured, "
                      "%llu evicted; the drafts dealt by row expect %+.1f %% more tokens than K each at the same "
                      "columns; %llu rounds dealt a row every draft it had",
                      dflash2_ ? "DFlash2" : "DSpark", rows, static_cast<unsigned long long>(2ULL << bucket), widths.c_str(),
                      static_cast<unsigned long long>(cost.plain_rounds), cost.plain_ms,
                      cost.plain_wall, cost.plain_wall > 0.0 ? static_cast<double>(rows) / cost.plain_wall : 0.0,
                      cost.draft_wall, cost.draft_tokens, cost.draft_wall > 0.0 ? cost.draft_tokens / cost.draft_wall : 0.0,
                      cost.verify_ms[1], cost.verify_ms[2], cost.verify_ms[3], cost.verify_ms[4], cost.verify_ms[5],
                      cost.verify_ms[6], cost.verify_ms[7], static_cast<unsigned long long>(rows_captures_),
                      static_cast<unsigned long long>(rows_evictions_),
                      cost.own_rounds != 0 ? 100.0 * (cost.own_ratio / static_cast<double>(cost.own_rounds) - 1.0) : 0.0,
                      static_cast<unsigned long long>(cost.saturated));
        report(DiagnosticLevel::Debug, text);
        cost.widths       = {};
        cost.plain_rounds = 0;
        cost.own_ratio    = 0.0;
        cost.own_rounds   = 0;
        cost.saturated    = 0;
    }

    // The verify call's device time at width k for rows of `cost`: measured, else interpolated between measured widths
    // (the plain round is width 0), else extrapolated by the last measured slope or the prior. An unmeasured plain
    // round is the narrowest measured width less the prior's cost; with nothing measured the times are in plain rounds.
    [[nodiscard]] static double verify_estimate(const RowsCost& cost, std::int32_t k) noexcept {
        double plain = cost.plain_ms;
        for (std::int32_t w = 1; plain == 0.0 && w < ops::inkling2::kDSparkBlock; ++w) {
            if (const double v = cost.verify_ms[static_cast<std::size_t>(w)]; v > 0.0) { plain = v / (1.0 + kColumnPrior * w); }
        }
        if (plain == 0.0) { plain = 1.0; }
        if (k == 0) { return plain; }
        if (cost.verify_ms[static_cast<std::size_t>(k)] > 0.0) { return cost.verify_ms[static_cast<std::size_t>(k)]; }
        const auto at = [&](std::int32_t w) { return w == 0 ? plain : cost.verify_ms[static_cast<std::size_t>(w)]; };
        std::int32_t lo = k - 1;
        while (lo > 0 && at(lo) == 0.0) { --lo; }
        std::int32_t hi = k + 1;
        while (hi < ops::inkling2::kDSparkBlock && at(hi) == 0.0) { ++hi; }
        if (hi < ops::inkling2::kDSparkBlock) { return at(lo) + (at(hi) - at(lo)) * (k - lo) / (hi - lo); }
        double slope = kColumnPrior * plain;
        if (lo > 0) {
            std::int32_t below = lo - 1;
            while (below > 0 && at(below) == 0.0) { --below; }
            slope = std::max(0.0, (at(lo) - at(below)) / (lo - below));
        }
        return at(lo) + slope * (k - lo);
    }

    // A round of several rows (rows_eligible): their drafts, the round's width and one verify call. Empty when the
    // width verifies no draft (the caller decodes plainly; the drafts are spent).
    std::optional<PendingBatch> decode_dspark_rows(std::span<const SequenceHandle> sequences,
                                                   std::span<const runtime::RoundBudget> budgets,
                                                   runtime::TokenMaskProvider* masks, Clock::time_point start) {
        namespace ik            = ops::inkling2;
        const std::size_t n     = sequences.size();
        RowsCost& cost          = rows_cost(sequences);
        const bool drafter      = drafting();
        const bool copies       = copy_window() != 0; // row_copies_ holds this round's copies (dspark_rows_round)
        const auto window       = drafter ? static_cast<std::int32_t>(o_.draft_tokens) : 0;
        // A fixed --draft-tokens verifies K of every row: there a row copies only a copy of K or more, and the round's
        // width is the drafter's. Otherwise the drafts are dealt (below).
        const bool dealt = o_.draft_tokens_auto || !drafter;
        std::array<std::uint32_t, kMaximumConcurrency> index{}, order{};
        std::int32_t draft_steps = 0, copy_steps = 0, room = 0;
        for (std::size_t r = 0; r < n; ++r) {
            index[r] = lane_of(sequences[r]);
            order[r] = static_cast<std::uint32_t>(r);
            const Lane& lane = lanes_[index[r]];
            if (drafter) { draft_steps = std::max(draft_steps, o_.draft_tokens_auto && !dflash2_ ? lane.step_cap : window); }
            if (copies && dealt) { copy_steps = std::max(copy_steps, row_copies_[r].count); }
            room  = std::max(room, static_cast<std::int32_t>(std::min<std::uint32_t>(budgets[r].generated_tokens_remaining,
                                                                                      ik::kDSparkBlock)) - 1);
        }
        // The rows in the call's order: lanes ascending, each lane's columns consecutive.
        std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n),
                  [&](std::uint32_t a, std::uint32_t b) { return index[a] < index[b]; });
        // Drafts no row's budget can take are not drafted; the drafter drafts its rows' steps (a row's copy does not
        // widen them), and the round deals up to the longer of those and the copies.
        draft_steps = std::min({draft_steps, room, ik::kMarkovSteps});
        const bool drafted = drafter && draft_steps >= 1;
        std::int32_t steps = std::min({std::max(draft_steps, copy_steps), room, ik::kMarkovSteps});
        if (steps < 1) { return std::nullopt; }
        // Each row's block rows F .. F + 7 go to the full layer's pages first; the drafts are rows in the call's order.
        std::array<ik::DSparkRound, kMaximumConcurrency> rounds{};
        for (std::size_t b = 0; b < n; ++b) {
            const std::uint32_t lane = index[order[b]];
            const auto F             = static_cast<std::int32_t>(lanes_[lane].processed);
            map_lane_pages(lane, F + ik::kDSparkBlock);
            rounds[b] = {F, lanes_[lane].tokens[static_cast<std::size_t>(F)], static_cast<std::int32_t>(lane)};
        }
        if (dflash2_ && drafted) {
            std::array<ops::SamplingConfig, kMaximumConcurrency> draws{};
            for (std::size_t b = 0; b < n; ++b) { draws[b] = dflash2_draw(lanes_[index[order[b]]]); }
            dflash2_->stage(std::span<const ik::DSparkRound>(rounds.data(), n),
                            std::span<const ops::SamplingConfig>(draws.data(), n));
        } else if (drafted) {
            drafter_->stage(std::span<const ik::DSparkRound>(rounds.data(), n));
        }
        // The graph first (a first use captures it), so the events time the launch alone; copies alone draft nothing.
        DecodeGraphExecutable* draft = drafted ? &rows_draft_graph(static_cast<std::int32_t>(n), draft_steps) : nullptr;
        CUDA_CHECK(cudaEventRecord(round_events_[0], device_.stream));
        if (draft != nullptr) { draft->launch(device_.stream); }
        CUDA_CHECK(cudaEventRecord(round_events_[1], device_.stream));
        if (drafted) {
            const auto wait = Clock::now();
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            wait_ns_ += elapsed_ns(wait);
        }
        // Each row's drafts and confidences (draft row b is the call's b-th row), and its proposal: a row whose copy
        // expects more tokens than its drafter's block (or any copy without drafts, or every copy under the test's
        // copy_everything) verifies the copy instead. limit[b]: the drafts the row has.
        std::array<std::array<TokenId, ik::kMarkovSteps>, kMaximumConcurrency> drafts{};
        std::array<std::array<float, ik::kMarkovSteps>, kMaximumConcurrency> probabilities{};
        std::array<std::int32_t, kMaximumConcurrency> limit{};
        std::array<double, kMaximumConcurrency> copy_p{};
        std::array<bool, kMaximumConcurrency> copied{};
        for (std::size_t b = 0; b < n; ++b) {
            const auto row = static_cast<std::int32_t>(b);
            for (std::int32_t i = 0; drafted && i < draft_steps; ++i) {
                drafts[b][static_cast<std::size_t>(i)] = dflash2_ ? dflash2_->host_tokens(row)[i] : drafter_->host_tokens(row)[i];
                probabilities[b][static_cast<std::size_t>(i)] =
                    dflash2_ ? dflash2_->host_probabilities(row)[i] : drafter_->host_probabilities(row)[i];
                stage_draft(drafts[b][static_cast<std::size_t>(i)], probabilities[b][static_cast<std::size_t>(i)]);
            }
            limit[b] = drafted ? draft_steps : 0;
            const std::size_t r = order[b];
            const RowCopy& copy = row_copies_[r];
            if (!copies || copy.count == 0 || (!dealt && copy.count < steps)) { continue; }
            const Lane& lane    = lanes_[index[r]];
            const auto licensed = static_cast<std::int32_t>(budgets[r].generated_tokens_remaining);
            const std::int32_t c = std::min(copy.count, steps);
            const double p       = lane.ngram_accept[static_cast<std::size_t>(copy.bucket)];
            const bool take = !drafted || inkling2::testing::copy_everything() ||
                              copy_tokens(p, std::min(c, licensed - 1)) >
                                  runtime::speculative::expected_draft_tokens(
                                      lane.calibration,
                                      std::span<const float>(probabilities[b].data(), static_cast<std::size_t>(draft_steps)),
                                      std::min(draft_steps, licensed - 1));
            if (!take) { continue; }
            copied[b] = true;
            copy_p[b] = p;
            limit[b]  = c;
            std::copy_n(copy.tokens.begin(), c, drafts[b].begin());
        }
        // The round's columns, n (K + 1), and each row's share of its n x K drafts (a fixed --draft-tokens: K = all it
        // drafted, each row).
        //
        // The n x K drafts are dealt one at a time to the row whose expected tokens the next one raises most
        // (draft_length.h, each row at most the drafts it has, capped by its budget), not K each: the same columns, so
        // the same verify cost and graph (CallPlan::group_width), more tokens where the rows' confidences differ
        // (2026-11-26, the owner's configuration: +3.5 to +6.6 % expected tokens at 2K, +7.6 to +12.3 % at 100K). Every
        // row's expected gain falls draft by draft (each draft's reach is the one before it times an acceptance), so a
        // greedy deal is the best at each count, and one pass to n x steps gives them all: K maximizes the dealt tokens
        // at n x K over the verify call's device time at K.
        std::int32_t K = steps;
        std::array<std::int32_t, kMaximumConcurrency> own{};
        for (std::size_t b = 0; b < n; ++b) { own[b] = K; }
        if (dealt) {
            const auto row_tokens = [&](std::size_t b, std::int32_t k) {
                const std::size_t r = order[b];
                const auto licensed = static_cast<std::int32_t>(budgets[r].generated_tokens_remaining);
                if (copied[b]) { return copy_tokens(copy_p[b], std::min({k, limit[b], licensed - 1})); }
                if (!drafted) { return 1.0; } // no drafts (copies alone): a row without a copy verifies its input only
                return runtime::speculative::expected_draft_tokens(
                    lanes_[index[r]].calibration,
                    std::span<const float>(probabilities[b].data(), static_cast<std::size_t>(draft_steps)),
                    std::min(k, licensed - 1));
            };
            // [k]: the expected tokens at n x k drafts and each row's share of them, to the widest k whose n x k drafts
            // the rows hold (`top`: rows past their copy's length or without drafts take none).
            std::array<double, ik::kDSparkBlock> tokens{};
            std::array<std::array<std::int32_t, kMaximumConcurrency>, ik::kDSparkBlock> share{};
            std::array<std::int32_t, kMaximumConcurrency> held{};
            std::int32_t top = steps;
            for (std::size_t b = 0; b < n; ++b) { tokens[0] += row_tokens(b, 0); }
            for (std::int32_t k = 1; k <= steps && top == steps; ++k) {
                tokens[static_cast<std::size_t>(k)] = tokens[static_cast<std::size_t>(k) - 1];
                for (std::size_t d = 0; d < n; ++d) {
                    double gain      = -1.0;
                    std::size_t pick = n;
                    for (std::size_t b = 0; b < n; ++b) {
                        if (held[b] >= limit[b]) { continue; }
                        if (const double g = row_tokens(b, held[b] + 1) - row_tokens(b, held[b]); g > gain) {
                            gain = g;
                            pick = b;
                        }
                    }
                    if (pick == n) { // the rows hold fewer than n x k drafts
                        top = k - 1;
                        break;
                    }
                    ++held[pick];
                    tokens[static_cast<std::size_t>(k)] += gain;
                }
                share[static_cast<std::size_t>(k)] = held;
            }
            double best = -1.0;
            for (std::int32_t k = 0; k <= top; ++k) {
                if (const double score = tokens[static_cast<std::size_t>(k)] / verify_estimate(cost, k); score > best) {
                    best = score;
                    K    = k;
                }
            }
            // One width more every kProbeInterval rounds, K each (at most what each row has), keeps the longer widths'
            // cost and acceptance measured and every row's acceptance (a row dealt no drafts observes none).
            if (++cost.rounds % kProbeInterval == 0) {
                K = std::min(K + 1, steps);
                for (std::size_t b = 0; b < n; ++b) { own[b] = std::min(K, limit[b]); }
            } else {
                own = share[static_cast<std::size_t>(K)];
                double uniform = 0.0;
                for (std::size_t b = 0; b < n; ++b) { uniform += row_tokens(b, K); }
                if (K != 0 && uniform > 0.0) {
                    cost.own_ratio += tokens[static_cast<std::size_t>(K)] / uniform;
                    ++cost.own_rounds;
                }
            }
            if (K != 0 && inkling2::testing::skewed_dealing()) {
                // The test seam: the n x K drafts from a rotating row on, each row all it drafted until none are left.
                std::int32_t left = static_cast<std::int32_t>(n) * K;
                for (std::size_t i = 0; i < n; ++i) {
                    const std::size_t b = (cost.rounds + i) % n;
                    own[b]              = std::min(limit[b], left);
                    left -= own[b];
                }
            }
            // A drafting row's next draft: 2 past what it verified, as a one-row round's (a copying row's drafter keeps
            // its step cap).
            std::int32_t widest = 0;
            for (std::size_t b = 0; b < n && drafted; ++b) {
                if (copied[b]) { continue; }
                Lane& lane    = lanes_[index[order[b]]];
                lane.step_cap = std::clamp(own[b] + 2, std::min(2, window), window);
                ++lane.policy_rounds;
                widest = std::max(widest, own[b]);
            }
            if (K != 0 && widest == draft_steps && draft_steps < window) { ++cost.saturated; }
        } else {
            ++cost.rounds;
        }
        ++cost.widths[static_cast<std::size_t>(K)];
        report_rows(n, context_bucket(longest_context(sequences)), cost);
        if (K == 0) { return std::nullopt; }
        inkling2::testing::count_dealing(std::span<const std::int32_t>(own.data(), n), steps);
        // Each row's columns: its input and its drafts, and, where the rows' drafts fall short of n x K (a probe or the
        // test's deal past a copy's length), padding to the round's n (K + 1) columns, at most a group of kDSparkBlock a
        // row: the row's last token again, at positions past its drafts (written as a rejected draft's, never verified).
        std::array<std::int32_t, kMaximumConcurrency> width{};
        std::int32_t short_by = static_cast<std::int32_t>(n) * (K + 1);
        for (std::size_t b = 0; b < n; ++b) {
            width[b] = own[b] + 1;
            short_by -= width[b];
        }
        for (std::size_t b = 0; b < n && short_by > 0; ++b) {
            const std::int32_t pad = std::min(short_by, ik::kDSparkBlock - width[b]);
            for (std::int32_t i = own[b]; i < own[b] + pad; ++i) {
                drafts[b][static_cast<std::size_t>(i)] =
                    i == 0 ? lanes_[index[order[b]]].tokens[lanes_[index[order[b]]].processed]
                           : drafts[b][static_cast<std::size_t>(i - 1)];
            }
            width[b] += pad;
            short_by -= pad;
        }
        if (short_by != 0) { throw std::logic_error("Inkling 2: a round of several rows has more columns than drafts"); }
        // The verify call: each row's pending input and its drafts at F .. F + own (and padding), in lane order, n (K + 1)
        // columns.
        CallPlan call;
        call.first.assign(lanes_.size(), 0); // every lane's entry: the call's graph is the same whichever lanes it has
        call.group_width = ik::kDSparkBlock; // a row's widest: one graph for every dealing of the round's columns
        std::array<std::uint32_t, kMaxSampleRows> sample_lanes{}, providers{};
        std::array<std::int32_t, kMaxSampleRows> logit_rows{}, positions{};
        std::array<std::int32_t, kMaximumConcurrency> offset{};
        for (std::size_t b = 0; b < n; ++b) {
            const std::size_t r      = order[b];
            const std::uint32_t lane = index[r];
            const auto F             = static_cast<std::int32_t>(lanes_[lane].processed);
            offset[r]                = static_cast<std::int32_t>(call.tokens.size());
            for (std::int32_t i = 0; i < width[b]; ++i) {
                const auto column = static_cast<std::size_t>(offset[r] + i);
                call.tokens.push_back(i == 0 ? lanes_[lane].tokens[static_cast<std::size_t>(F)]
                                             : drafts[b][static_cast<std::size_t>(i - 1)]);
                call.lane.push_back(static_cast<std::int32_t>(lane));
                call.position.push_back(F + i);
                sample_lanes[column] = lane;
                providers[column]    = static_cast<std::uint32_t>(r);
                logit_rows[column]   = static_cast<std::int32_t>(column);
                positions[column]    = F + i;
            }
        }
        upload(call);
        const auto T = static_cast<std::size_t>(call.columns());
        // Every column samples under its row's reasoning ban (read before the masks are filled, as a one-row round
        // reads it) and mask.
        std::array<runtime::ReasoningBan, kMaximumConcurrency> bans{};
        bool constrained = false;
        for (std::size_t r = 0; r < n && masks != nullptr; ++r) {
            bans[r]     = masks->reasoning_ban(r);
            constrained = constrained || masks->constrained(r);
        }
        stage_sample({sample_lanes.data(), T}, {logit_rows.data(), T}, ops::kSamplePurposeDecode, masks,
                     {positions.data(), T}, false, {providers.data(), T});
        DecodeGraphExecutable& verify = rows_verify_graph(static_cast<std::int32_t>(n), K + 1); // n (K + 1) columns
        CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream));
        // The forward's graph, then (a constrained row's masks filled while it runs: column i samples under the mask of
        // its position after its drafts 0 .. i - 1) the sample of every column.
        verify.launch(device_.stream);
        std::array<std::uint64_t, kMaximumConcurrency> dead{};
        for (std::size_t b = 0; b < n && constrained; ++b) {
            const std::size_t r = order[b];
            if (!masks->constrained(r)) { continue; }
            fill_masks(*masks, r, static_cast<std::size_t>(offset[r]),
                       std::span<const TokenId>(drafts[b].data(), static_cast<std::size_t>(width[b] - 1)));
            dead[r] = mask_dead_[r];
        }
        launch_sample(T, {logit_rows.data(), T}, ops::kSamplePurposeDecode);
        CUDA_CHECK(cudaEventRecord(round_events_[3], device_.stream));
        finish_sample(T, true);
        float draft_ms = 0, gap_ms = 0, verify_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&draft_ms, round_events_[0], round_events_[1]));
        CUDA_CHECK(cudaEventElapsedTime(&gap_ms, round_events_[1], round_events_[2]));
        CUDA_CHECK(cudaEventElapsedTime(&verify_ms, round_events_[2], round_events_[3]));
        // A round that captured a graph (or evicted one) is no sample of the cost line.
        if (!round_captured_) { ewma(cost.verify_ms[static_cast<std::size_t>(K)], verify_ms); }
        // Each row: its accepted prefix, as a one-row round decides it.
        std::array<runtime::PendingRowFailure, kMaximumConcurrency> row_failures{};
        std::int32_t committed = 0;
        for (std::size_t b = 0; b < n; ++b) {
            const std::size_t r       = order[b];
            const std::uint32_t idx   = index[r];
            Lane& lane                = lanes_[idx];
            const auto F              = static_cast<std::int32_t>(lane.processed);
            const auto o              = static_cast<std::size_t>(offset[r]);
            const auto licensed       = static_cast<std::int32_t>(budgets[r].generated_tokens_remaining);
            std::int32_t a            = 0;
            while (a < own[b] && drafts[b][static_cast<std::size_t>(a)] == sampled_tokens_[o + static_cast<std::size_t>(a)] &&
                   failures_[o + static_cast<std::size_t>(a)] == runtime::PendingRowFailure::None) {
                ++a;
            }
            if (copied[b]) {
                // A copying row: its match bucket's acceptance per position and the request's copy statistics (as a
                // one-row copy round's, before a reasoning close cuts the round).
                double& accept = lane.ngram_accept[static_cast<std::size_t>(row_copies_[r].bucket)];
                for (std::int32_t j = 0; j < own[b] && j <= a; ++j) {
                    accept = (1.0 - kAcceptanceWeight) * accept + kAcceptanceWeight * (j < a ? 1.0 : 0.0);
                }
                if (own[b] != 0) {
                    ++lane.ngram_rounds;
                    lane.ngram_drafted += static_cast<std::uint64_t>(own[b]);
                    lane.ngram_accepted += static_cast<std::uint64_t>(a);
                }
            } else if (drafted) {
                observe_drafts(lane, std::span<const float>(probabilities[b].data(), static_cast<std::size_t>(draft_steps)),
                               own[b], a);
            }
            // The row's round ends at the first reasoning close it draws, and at its budget.
            const std::int32_t matched = a;
            bool closed                = false;
            if (const runtime::ReasoningBan& ban = bans[r]; ban.active()) {
                for (std::int32_t i = 0; i < a; ++i) {
                    if (sampled_tokens_[o + static_cast<std::size_t>(i)] == ban.close) {
                        a      = i;
                        closed = true;
                        break;
                    }
                }
            }
            if (copied[b] && own[b] != 0) { inkling2::testing::count_copy_round(own[b], matched, closed); }
            const std::int32_t kept = std::min(a, licensed - 1);
            runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
            for (std::int32_t i = 0; i <= kept; ++i) {
                if (failures_[o + static_cast<std::size_t>(i)] != runtime::PendingRowFailure::None) {
                    failure = failures_[o + static_cast<std::size_t>(i)];
                    break;
                }
            }
            if (failure == runtime::PendingRowFailure::None && (dead[r] & ((std::uint64_t{2} << kept) - 1U)) != 0) {
                failure = runtime::PendingRowFailure::ConstraintDeadEnd;
            }
            if (const std::uint32_t at = unpackable_seen_[idx]; at != kNoPosition) {
                if (at <= static_cast<std::uint32_t>(F + kept)) {
                    if (failure == runtime::PendingRowFailure::None) { failure = runtime::PendingRowFailure::UnpackableKv; }
                } else {
                    clear_unpackable(idx);
                }
            }
            if (failure != runtime::PendingRowFailure::None && failure != runtime::PendingRowFailure::ConstraintDeadEnd) {
                lane.prefix.withdraw = true; // as finish_sample does for a plain row
            }
            row_failures[r] = failure;
            ++lane.rounds;
            lane.drafted += static_cast<std::uint64_t>(own[b]);
            lane.accepted += static_cast<std::uint64_t>(kept);
            for (std::int32_t i = 0; i < kept; ++i) { ++lane.accepted_at[static_cast<std::size_t>(i)]; }
            lane.draft_ms += draft_ms, lane.gap_ms += gap_ms, lane.verify_ms += verify_ms;
            row_counts_[r]      = kept + 1;
            pending_firsts_[r]  = static_cast<std::uint32_t>(F);
            pending_columns_[r] = offset[r];
            std::copy_n(sampled_tokens_.begin() + static_cast<std::ptrdiff_t>(o), kept + 1,
                        round_tokens_.begin() + static_cast<std::ptrdiff_t>(r * kRowStride));
            committed += kept + 1;
        }
        std::copy_n(row_failures.begin(), n, failures_.begin());
        inkling2::testing::count_rows_drafted(n);
        pending_draft_ = {true};
        const std::uint64_t transaction = ++transaction_;
        const std::uint64_t ns          = elapsed_ns(start);
        if (!round_captured_) {
            ++cost.draft_samples;
            rate(cost.draft_wall, static_cast<double>(ns) * 1e-6, cost.draft_samples);
            rate(cost.draft_tokens, static_cast<double>(committed), cost.draft_samples);
        }
        for (std::size_t r = 0; r < n; ++r) {
            lanes_[index[r]].decode_ns += ns;
            lanes_[index[r]].decode_share_ns += ns / n;
        }
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, sequences, {round_tokens_.data(), n * kRowStride},
                                     timing_since(start), {failures_.data(), n}, {row_counts_.data(), n}, kRowStride);
    }

    // The captured drafts of `rows` rows and `steps` steps (a round of several rows), the most recently used
    // kRowsGraphs of them kept.
    DecodeGraphExecutable& rows_draft_graph(std::int32_t rows, std::int32_t steps) {
        if (dflash2_) { steps = DFlash2Drafter::kDrafts; } // its whole block, whatever the round verifies
        const std::uint64_t key = (1ULL << 63) | (1ULL << 60) | static_cast<std::uint64_t>(rows) << 8 |
                                  static_cast<std::uint32_t>(steps);
        return rows_graph(key, [&] {
            if (dflash2_) {
                dflash2_->draft(device_.stream, rows);
                dflash2_->download(device_.stream, rows);
            } else {
                drafter_->draft(steps, device_.stream, rows);
                drafter_->download(steps, device_.stream, rows);
            }
        });
    }

    // The captured forward of a verify call of `rows` rows of `width` columns each (its call plan uploaded before the
    // launch; the sample follows it, eagerly, so a constrained row's masks can be filled meanwhile). Its topology
    // depends on those counts only: which lanes the rows are, their tokens and positions are device data (each lane's
    // columns stay one attention group, below the conv ring's and window's wide paths, so no launch names a lane).
    DecodeGraphExecutable& rows_verify_graph(std::int32_t rows, std::int32_t width) {
        const std::uint64_t key = (1ULL << 63) | (1ULL << 61) | kForwardOnlyGraph | static_cast<std::uint64_t>(rows) << 8 |
                                  static_cast<std::uint32_t>(width);
        return rows_graph(key, [&] { run_decode_call(rows * width, DraftContext::Commit); });
    }

    // A graph of rounds of several rows by key, captured on first use; the least recently used is destroyed once
    // kRowsGraphs are held (the graphs' allowance counts kRowsGraphs).
    template <class Body>
    DecodeGraphExecutable& rows_graph(std::uint64_t key, Body&& body) {
        if (const auto used = std::find(rows_graph_order_.begin(), rows_graph_order_.end(), key);
            used != rows_graph_order_.end()) {
            rows_graph_order_.erase(used);
            rows_graph_order_.push_back(key);
            return graphs_.at(key);
        }
        while (rows_graph_order_.size() >= static_cast<std::size_t>(kRowsGraphs)) {
            // What its destruction gave back, read as instantiate_graph reads what an instantiation took, leaves the
            // measured total (cuda_graph_measured_bytes, and the reserve's share) at what the held executables take.
            const std::uint64_t before = device_use();
            graphs_.erase(rows_graph_order_.front());
            const std::uint64_t after = device_use();
            const std::uint64_t freed = before > after ? before - after : 0U;
            const std::uint64_t held  = graph_bytes_.load(std::memory_order_relaxed);
            graph_bytes_.store(held > freed ? held - freed : 0U, std::memory_order_relaxed);
            rows_graph_order_.pop_front();
            graph_executables_.fetch_sub(1, std::memory_order_relaxed);
            round_captured_ = true;
            ++rows_evictions_;
        }
        ++rows_captures_;
        DecodeGraphDefinition definition;
        definition.capture(device_.stream, body);
        DecodeGraphExecutable exec;
        instantiate_graph(exec, definition, key);
        rows_graph_order_.push_back(key);
        return graphs_.emplace(key, std::move(exec)).first->second;
    }

    // The captured draft of `steps` drafts (its round words copied in from pinned memory, the drafts copied out).
    DecodeGraphExecutable& draft_graph(std::int32_t steps) {
        if (dflash2_) { steps = DFlash2Drafter::kDrafts; } // its whole block, whatever the round verifies
        auto found = draft_graphs_.find(steps);
        if (found == draft_graphs_.end()) {
            DecodeGraphDefinition definition;
            definition.capture(device_.stream, [&] {
                if (dflash2_) {
                    dflash2_->draft(device_.stream);
                    dflash2_->download(device_.stream);
                } else {
                    drafter_->draft(steps, device_.stream);
                    drafter_->download(steps, device_.stream);
                }
            });
            DecodeGraphExecutable exec;
            instantiate_graph(exec, definition, 1ULL << 59 | static_cast<std::uint32_t>(steps));
            found = draft_graphs_.emplace(steps, std::move(exec)).first;
        }
        return found->second;
    }

    // DFlash2's captured commit context of `rows` rows (DFlash2Drafter::commit_rows: its words staged in pinned memory
    // before the launch), one per row count.
    DecodeGraphExecutable& commit_graph(std::int32_t rows) {
        auto found = commit_graphs_.find(rows);
        if (found == commit_graphs_.end()) {
            DecodeGraphDefinition definition;
            definition.capture(device_.stream, [&] { dflash2_->commit_rows(rows, device_.stream); });
            DecodeGraphExecutable exec;
            instantiate_graph(exec, definition, 1ULL << 58 | static_cast<std::uint32_t>(rows));
            found = commit_graphs_.emplace(rows, std::move(exec)).first;
        }
        return found->second;
    }

    // The captured verify call of one lane and `columns` columns (its call plan, configs and positions uploaded
    // before the launch): the forward, the context rows and, with `sample`, the sample of every column (a constrained
    // row samples after its masks, filled while this runs).
    DecodeGraphExecutable& verify_graph(std::uint32_t lane, std::int32_t columns, bool sample = true) {
        const std::uint64_t key = (1ULL << 63) | (sample ? 0ULL : kForwardOnlyGraph) |
                                  static_cast<std::uint64_t>(lane) << 32 | static_cast<std::uint32_t>(columns);
        auto found = graphs_.find(key);
        if (found == graphs_.end()) {
            std::vector<std::int32_t> identity(static_cast<std::size_t>(columns));
            for (std::int32_t i = 0; i < columns; ++i) { identity[static_cast<std::size_t>(i)] = i; }
            DecodeGraphDefinition definition;
            definition.capture(device_.stream, [&] {
                run_decode_call(columns, DraftContext::Commit);
                if (sample) { launch_sample(static_cast<std::size_t>(columns), identity, ops::kSamplePurposeDecode); }
            });
            DecodeGraphExecutable exec;
            instantiate_graph(exec, definition, key);
            found = graphs_.emplace(key, std::move(exec)).first;
        }
        return found->second;
    }

    // A request's DSpark rounds at its end (Debug): their counts and the mean device time of a round's parts.
    void report_rounds(const Lane& lane) const noexcept {
        if ((!drafting() && copy_window() == 0) || lane.rounds == 0 || !o_.diagnostics.callback) { return; }
        try {
            const double n = static_cast<double>(lane.rounds);
            char text[320];
            std::snprintf(text, sizeof(text),
                          "Inkling 2 %s: %llu rounds (%llu plain), %llu of %llu drafts accepted; a round's draft "
                          "%.3f ms, host gap %.3f ms, verify call %.3f ms (device means); %llu rounds of several rows "
                          "plain by the rates",
                          dflash2_ ? "DFlash2" : drafter_ ? "DSpark" : "n-gram copies",
                          static_cast<unsigned long long>(lane.rounds), static_cast<unsigned long long>(lane.fallback),
                          static_cast<unsigned long long>(lane.accepted), static_cast<unsigned long long>(lane.drafted),
                          lane.draft_ms / n, lane.gap_ms / n, lane.verify_ms / n,
                          static_cast<unsigned long long>(lane.rates_plain));
            std::string message = text;
            if (copy_window() != 0) {
                message += "; of them n-gram copies: " + std::to_string(lane.ngram_rounds) + " rounds, " +
                           std::to_string(lane.ngram_accepted) + " of " + std::to_string(lane.ngram_drafted) +
                           " drafts accepted";
                // The copy policy's measured one-row round times at the lane's context (host ms, start to batch).
                const OneRowCost& cost = one_row_cost_[context_bucket(lane.processed)];
                char costs[96];
                std::snprintf(costs, sizeof(costs), "; one-row round ms: plain %.3f, drafter %.3f, copy by columns",
                              cost.plain_ms, cost.drafter_mean_ms);
                message += costs;
                for (std::size_t w = 2; w < cost.copy_ms.size(); ++w) {
                    if (cost.copy_n[w] == 0) { continue; }
                    std::snprintf(costs, sizeof(costs), " %zu:%.3f", w, cost.copy_ms[w]);
                    message += costs;
                }
                message += ", drafter by columns";
                for (std::size_t w = 2; w < cost.drafter_ms.size(); ++w) {
                    if (cost.drafter_n[w] == 0) { continue; }
                    std::snprintf(costs, sizeof(costs), " %zu:%.3f", w, cost.drafter_ms[w]);
                    message += costs;
                }
            }
            message += "; accepted/verified by probability decile:";
            for (std::size_t i = 0; i < lane.decile_verified.size(); ++i) {
                message += " " + std::to_string(lane.decile_accepted[i]) + "/" + std::to_string(lane.decile_verified[i]);
            }
            o_.diagnostics.callback(Diagnostic{.level = DiagnosticLevel::Debug, .message = message});
        } catch (...) {}
    }

    // A lane's speculative counters and statistics for the Engine.
    // Copy rounds count among the rounds, drafts and accepted positions, and apart as the n-gram counters.
    void speculative_of(const Lane& lane, CommitRowResult& row) const {
        if (!drafting() && copy_window() == 0) { return; }
        row.speculative_counters = {lane.rounds, lane.drafted, lane.accepted, lane.fallback};
        SpeculativeStats& s      = row.speculative;
        s.backend                = dflash2_ ? SpeculativeBackend::DFlash2
                                   : drafter_ ? SpeculativeBackend::DSpark
                                              : SpeculativeBackend::None;
        s.enabled                = true;
        s.draft_window           = drafting() ? o_.draft_tokens : 0U;
        s.rounds                 = lane.rounds;
        s.drafted_tokens         = lane.drafted;
        s.accepted_tokens        = lane.accepted;
        s.fallback_steps         = lane.fallback;
        s.ngram_rounds           = lane.ngram_rounds;
        s.ngram_drafted_tokens   = lane.ngram_drafted;
        s.ngram_accepted_tokens  = lane.ngram_accepted;
        s.tree_rounds                     = lane.tree_rounds;
        s.tree_side_rounds                = lane.tree_side_rounds;
        s.tree_side_accepted_tokens       = lane.tree_side_accepted;
        s.ngram_tree_rounds               = lane.ngram_tree_rounds;
        s.ngram_tree_side_rounds          = lane.ngram_tree_side_rounds;
        s.ngram_tree_side_accepted_tokens = lane.ngram_tree_side_accepted;
        s.accepted_per_position.assign(lane.accepted_at.begin(),
                                       lane.accepted_at.begin() + std::max(s.draft_window, copy_window()));
    }

    // Samples one token a row from the logits rows `logit_rows` (each row's lane `lanes[row]`), into
    // sampled_tokens_ and failures_ (synchronous).
    void sample(std::span<const SequenceHandle> rows, std::span<const std::uint32_t> lanes, std::span<const std::int32_t> logit_rows,
                std::int32_t purpose, runtime::TokenMaskProvider* masks) {
        enqueue_sample(lanes, logit_rows, purpose, masks);
        finish_sample(rows.size());
    }
    void sample(std::span<const SequenceHandle> rows, std::span<const std::uint32_t> lanes, std::int32_t logit_row,
                std::int32_t purpose, runtime::TokenMaskProvider* masks) {
        const std::int32_t r = logit_row;
        sample(rows, lanes, std::span<const std::int32_t>(&r, 1), purpose, masks);
    }

    // A constrained row's masks: its matcher's legal tokens at its committed position and at each draft's position
    // after it (the provider's row `row`), into mask slots `slot`.. and uploaded; its dead positions into
    // mask_dead_[row].
    void fill_masks(runtime::TokenMaskProvider& masks, std::size_t row, std::size_t slot, std::span<const TokenId> drafts) {
        const auto words = static_cast<std::size_t>(mask_words(static_cast<std::uint64_t>(vocab_)));
        if (slot + drafts.size() + 1 > static_cast<std::size_t>(mask_slots(o_))) {
            throw std::logic_error("Inkling 2: a constrained round needs more mask slots than it has");
        }
        auto* host = static_cast<std::uint32_t*>(host_masks_->data()) + slot * words;
        const std::span<std::uint32_t> span(host, (drafts.size() + 1) * words);
        mask_dead_[row] = masks.fill(row, drafts, span, {}).dead; // every position written (no fixed masks)
        upload_pinned(static_cast<std::uint32_t*>(masks_.p) + slot * words, host, span.size_bytes(), device_.stream);
        masks.uploaded(row, span.size_bytes());
    }

    [[nodiscard]] ops::SamplingMask mask_slot(std::size_t slot) const noexcept {
        const auto words = static_cast<std::size_t>(mask_words(static_cast<std::uint64_t>(vocab_)));
        return {static_cast<const std::uint32_t*>(masks_.p) + slot * words, static_cast<std::int32_t>(words)};
    }

    // ---------------------------------------------------------------- token constraints (TokenConstraint)
    // A request's plan: each step's tokens in the public domain, at most kMaximumConstraintChoices; a one-token step is
    // forced; at most kMaximumConstraintSets distinct multi-token sets (constraint_words' columns).
    std::shared_ptr<const ConstraintPlan> compile_constraint(const TokenConstraint& constraint) {
        if (constraint.empty()) { return nullptr; }
        auto plan = std::make_shared<ConstraintPlan>();
        for (const std::vector<TokenId>& step : constraint.steps) {
            if (step.empty() || step.size() > kMaximumConstraintChoices) {
                throw std::invalid_argument("constraint step has an invalid token count");
            }
            for (const TokenId id : step) {
                if (id < 0 || id >= vocab_) { throw std::invalid_argument("constraint token is outside the public token domain"); }
            }
            if (step.size() == 1) {
                plan->steps.push_back(-2 - step.front());
                continue;
            }
            auto set = std::find(plan->sets.begin(), plan->sets.end(), step);
            if (set == plan->sets.end()) {
                if (plan->sets.size() == kMaximumConstraintSets) {
                    throw std::invalid_argument("constraint uses too many distinct token sets");
                }
                set = plan->sets.insert(plan->sets.end(), step);
            }
            plan->steps.push_back(static_cast<std::int32_t>(set - plan->sets.begin()));
        }
        for (const std::vector<TokenId>& observed : constraint.observe) {
            if (observed.size() > static_cast<std::size_t>(ops::kTokenObserveTokens)) {
                throw std::invalid_argument("constraint step observes too many tokens");
            }
            for (const TokenId id : observed) {
                if (id < 0 || id >= vocab_) { throw std::invalid_argument("observed token is outside the public token domain"); }
            }
        }
        plan->observe        = constraint.observe;
        plan->capture_logits = constraint.capture_logits;
        plan->serial         = next_constraint_serial_++;
        return plan;
    }

    // The staged rows' descriptors, a constrained lane's sets (once a request) and the observe lists, uploaded before
    // the sample (stage_sample's last step). A row samples output step (its generated tokens).
    void stage_constraints(std::span<const std::uint32_t> lanes) {
        staged_constraint_      = false;
        staged_constraint_rows_ = lanes.size();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            staged_descriptors_[row] = -1;
            const Lane& lane         = lanes_[lanes[row]];
            if (!lane.constraint) { continue; }
            const std::size_t step = lane.tokens.size() - lane.prompt_tokens;
            if (step >= lane.constraint->steps.size()) {
                throw std::logic_error("Inkling 2: a constrained row samples past its last step");
            }
            const std::int32_t d     = lane.constraint->steps[step];
            staged_descriptors_[row] = d >= 0 ? static_cast<std::int32_t>(lanes[row] * kMaximumConstraintSets) + d : d;
            staged_steps_[row]       = step;
            staged_constraint_       = true;
        }
        if (!staged_constraint_) { return; }
        const ConstraintWords w = constraint_words(static_cast<std::uint32_t>(lanes_.size()));
        auto* host              = static_cast<std::int32_t*>(constraint_host_->data());
        auto* device            = static_cast<std::int32_t*>(constraint_.p);
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t index = lanes[row];
            const Lane& lane          = lanes_[index];
            if (!lane.constraint || constraint_serials_[index] == lane.constraint->serial) { continue; }
            const std::size_t first = static_cast<std::size_t>(index) * kMaximumConstraintSets;
            std::int32_t* choices   = host + w.choices + first * ops::kTokenConstraintChoices;
            std::int32_t* counts    = host + w.counts + first;
            std::fill(choices, choices + kMaximumConstraintSets * ops::kTokenConstraintChoices, 0);
            std::fill(counts, counts + kMaximumConstraintSets, 0);
            for (std::size_t set = 0; set < lane.constraint->sets.size(); ++set) {
                std::copy(lane.constraint->sets[set].begin(), lane.constraint->sets[set].end(),
                          choices + set * ops::kTokenConstraintChoices);
                counts[set] = static_cast<std::int32_t>(lane.constraint->sets[set].size());
            }
            upload_pinned(device + w.choices + first * ops::kTokenConstraintChoices, choices,
                          4ULL * kMaximumConstraintSets * ops::kTokenConstraintChoices, device_.stream);
            upload_pinned(device + w.counts + first, counts, 4ULL * kMaximumConstraintSets, device_.stream);
            constraint_serials_[index] = lane.constraint->serial;
        }
        std::copy_n(staged_descriptors_.begin(), lanes.size(), host + w.descriptors);
        upload_pinned(device + w.descriptors, host + w.descriptors, 4ULL * lanes.size(), device_.stream);
        std::int32_t* observe = host + w.observe;
        std::fill(observe, observe + lanes.size() * ops::kTokenObserveTokens, -1);
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const Lane& lane = lanes_[lanes[row]];
            if (staged_descriptors_[row] == -1 || staged_steps_[row] >= lane.constraint->observe.size()) { continue; }
            const std::vector<TokenId>& tokens = lane.constraint->observe[staged_steps_[row]];
            std::copy(tokens.begin(), tokens.end(), observe + row * ops::kTokenObserveTokens);
        }
        upload_pinned(device + w.observe, observe, 4ULL * lanes.size() * ops::kTokenObserveTokens, device_.stream);
    }

    // The staged rows' constraint on `logits` (the sample's operand, rows in staged order), before the sampler reads it:
    // a capturing row's logits copied out first, then each constrained column masked to its step's tokens and its
    // records written (ops::constrain_logits). Never inside a captured graph (a constrained round samples eagerly).
    void constrain_staged(float* logits, std::size_t rows) {
        const ConstraintWords w = constraint_words(static_cast<std::uint32_t>(lanes_.size()));
        auto* device            = static_cast<std::int32_t*>(constraint_.p);
        const auto columns      = static_cast<std::int32_t>(rows);
        captured_rows_.clear();
        for (std::size_t row = 0; row < rows; ++row) {
            const Lane& lane = lanes_[sample_lanes_[row]];
            if (staged_descriptors_[row] == -1 || !lane.constraint->capture_logits) { continue; }
            captured_rows_.resize(rows * static_cast<std::size_t>(vocab_));
            CUDA_CHECK(cudaMemcpyAsync(captured_rows_.data() + row * vocab_, logits + row * vocab_,
                                       static_cast<std::size_t>(vocab_) * 4, cudaMemcpyDeviceToHost, device_.stream));
        }
        const auto sets = static_cast<std::int32_t>(w.sets);
        Tensor in(logits, DType::FP32, {vocab_, columns});
        const Tensor choices(device + w.choices, DType::I32, {ops::kTokenConstraintChoices, sets});
        const Tensor counts(device + w.counts, DType::I32, {sets});
        const Tensor descriptors(device + w.descriptors, DType::I32, {columns});
        Tensor records(device + w.records, DType::FP32, {ops::kTokenConstraintRecord, columns});
        const Tensor observe(device + w.observe, DType::I32, {ops::kTokenObserveTokens, columns});
        Tensor observed(device + w.observed, DType::FP32, {ops::kTokenObserveRecord, columns});
        ops::constrain_logits(in, nullptr, descriptors, choices, counts, vocab_, records, &observe, &observed,
                              device_.stream);
    }

    // After the call's synchronize: each constrained row's draw (its step's restricted distribution, mass, observed
    // log-probabilities and captured row) as its lane's round draw, committed with its token.
    void take_constraint_draws(std::size_t rows) {
        const ConstraintWords w = constraint_words(static_cast<std::uint32_t>(lanes_.size()));
        std::vector<float> records(rows * ops::kTokenConstraintRecord), observed(rows * ops::kTokenObserveRecord);
        CUDA_CHECK(cudaMemcpy(records.data(), static_cast<const std::int32_t*>(constraint_.p) + w.records,
                              4ULL * records.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(observed.data(), static_cast<const std::int32_t*>(constraint_.p) + w.observed,
                              4ULL * observed.size(), cudaMemcpyDeviceToHost));
        for (std::size_t row = 0; row < rows; ++row) {
            const std::int32_t d = staged_descriptors_[row];
            if (d == -1) { continue; }
            Lane& lane              = lanes_[sample_lanes_[row]];
            const ConstraintPlan& p = *lane.constraint;
            const std::int32_t set  = d >= 0 ? d - static_cast<std::int32_t>(sample_lanes_[row] * kMaximumConstraintSets) : -1;
            const std::size_t count = set >= 0 ? p.sets[static_cast<std::size_t>(set)].size() : 1U;
            const float* record     = records.data() + row * ops::kTokenConstraintRecord;
            ConstrainedDraw draw{.token         = sampled_tokens_[row],
                                 .probabilities = std::vector<float>(record, record + count),
                                 .mass          = record[ops::kTokenConstraintChoices]};
            if (staged_steps_[row] < p.observe.size()) {
                const float* values = observed.data() + row * ops::kTokenObserveRecord;
                draw.observed_logprobs.assign(values, values + p.observe[staged_steps_[row]].size());
                draw.top_logprob = values[ops::kTokenObserveTokens];
            }
            if (p.capture_logits) {
                draw.logits.assign(captured_rows_.begin() + static_cast<std::ptrdiff_t>(row * vocab_),
                                   captured_rows_.begin() + static_cast<std::ptrdiff_t>((row + 1) * vocab_));
            }
            lane.constraint_round = {std::move(draw)};
        }
    }

    // The staged constrained rows' masks (stage_sample), filled while the call's forward runs: every caller launches
    // the forward first, then this, then the sample.
    void fill_staged_masks(runtime::TokenMaskProvider* masks) {
        for (std::size_t i = 0; i < staged_masks_; ++i) { fill_masks(*masks, staged_rows_[i], staged_rows_[i], {}); }
        staged_masks_ = 0;
    }

    // The rows' configs and positions to pinned memory, and the logits rows gathered: everything a sample needs
    // before its launch (outside a graph). A constrained row's config names its mask slot; fill_staged_masks fills it.
    // `positions`: each row's draw key (a verify call's columns); empty: the lane's. `mask_row_zero`: every row takes the
    // masks' row 0 (a verify call's columns of one row), whose masks decode_dspark fills into the columns' slots.
    // `providers`: each row's row of the masks (a verify call's columns of several rows, whose masks
    // decode_dspark_rows fills); empty: the row itself.
    void stage_sample(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> logit_rows, std::int32_t purpose,
                      runtime::TokenMaskProvider* masks, std::span<const std::int32_t> positions = {},
                      bool mask_row_zero = false, std::span<const std::uint32_t> providers = {}) {
        if (lanes.size() > static_cast<std::size_t>(kMaxSampleRows)) { throw std::logic_error("Inkling 2: too many sample rows"); }
        const bool verify = mask_row_zero || !providers.empty();
        staged_masks_     = 0;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (!verify) { mask_dead_[row] = 0; }
            const Lane& lane                       = lanes_[lanes[row]];
            const ResolvedSamplingParameters& s    = lane.options.sampling;
            ops::SamplingConfig config;
            config.temperature       = s.temperature;
            config.top_k             = s.top_k;
            config.top_p             = s.top_p;
            config.min_p             = s.min_p;
            config.presence_penalty  = s.presence_penalty;
            config.frequency_penalty = s.frequency_penalty;
            config.seed              = s.seed;
            // The lossless route draws by Gumbel-max (lossless-route.md §3a).
            config.gumbel_max        = o_.lossless;
            config.full_vocabulary   = samples_full_vocabulary(s);
            config.token_counts      = lane.penalties ? lane_counts(lanes[row]) : nullptr;
            nonfinite_[row]          = 0;
            config.nonfinite         = &nonfinite_[row];
            sample_lanes_[row]       = lanes[row];
            if (masks != nullptr) {
                const std::size_t provider_row  = mask_row_zero ? 0 : !providers.empty() ? providers[row] : row;
                const runtime::ReasoningBan ban = masks->reasoning_ban(provider_row);
                config.reasoning_close          = ban.close;
                config.reasoning_ends[0]        = ban.ends[0];
                config.reasoning_ends[1]        = ban.ends[1];
                config.reasoning_withheld       = ban.withheld;
                // A constrained row samples among its grammar's legal tokens (constrained-decoding.md §7.3).
                if (masks->constrained(provider_row)) {
                    if (!verify) { staged_rows_[staged_masks_++] = row; }
                    config.mask = mask_slot(row);
                }
            }
            host_configs_[row] = config;
            // Prefill keys the draw by the prompt's next position (the lane has processed the prompt), decode by its
            // last input token's (the lane's last token, processed by this call).
            host_positions_[row] = !positions.empty() ? positions[row]
                                   : static_cast<std::int32_t>(purpose == ops::kSamplePurposePrefill
                                                                   ? lane.processed
                                                                   : static_cast<std::uint32_t>(lane.tokens.size()) - 1U);
        }
        CUDA_CHECK(cudaMemcpyAsync(configs_.p, host_configs_, sizeof(ops::SamplingConfig) * lanes.size(),
                                   cudaMemcpyHostToDevice, device_.stream));
        CUDA_CHECK(cudaMemcpyAsync(positions_.p, host_positions_, 4 * lanes.size(), cudaMemcpyHostToDevice,
                                   device_.stream));
        // A verify call's columns are drafting rows', and a token-constrained row never drafts (dspark_round,
        // dspark_rows_round).
        if (verify) {
            staged_constraint_ = false;
        } else {
            stage_constraints(lanes);
        }
        (void)logit_rows;
    }

    // The last call's logits rows: the Forward's, or LosslessForward's on the lossless route.
    [[nodiscard]] const float* call_logits() const noexcept {
        return lossless_ ? lossless_->logits() : forward_.buffers().logits;
    }

    // The sample of rows whose logits are rows `logit_rows` of `logits` (null: the call's, call_logits()): one per row,
    // gathered when the rows are not the leading rows in order.
    void launch_sample(std::size_t rows, std::span<const std::int32_t> logit_rows, std::int32_t purpose,
                       const float* logits = nullptr) {
        if (logits == nullptr) { logits = call_logits(); }
        bool identity = true;
        for (std::size_t i = 0; i < rows; ++i) { identity = identity && logit_rows[i] == static_cast<std::int32_t>(i); }
        if (!identity) {
            // Plain rounds only (at most a row a lane): a verify call samples its columns in order.
            if (rows > kMaximumConcurrency) { throw std::logic_error("Inkling 2: a gathered sample of more than 8 rows"); }
            if (gathered_.bytes == 0) { gathered_ = DeviceBuffer(static_cast<std::size_t>(vocab_) * 4 * kMaximumConcurrency); }
            for (std::size_t i = 0; i < rows; ++i) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(gathered_.p) + i * vocab_,
                                           logits + static_cast<std::size_t>(logit_rows[i]) * vocab_,
                                           static_cast<std::size_t>(vocab_) * 4, cudaMemcpyDeviceToDevice, device_.stream));
            }
            logits = static_cast<const float*>(gathered_.p);
        }
        // A token-constrained row's logits are masked to its step's tokens (records written) before the sampler reads them.
        if (staged_constraint_) { constrain_staged(const_cast<float*>(logits), rows); }
        // Any lane may sample the whole vocabulary (top_k 0, JM-40) and the call is in captured graphs, so every call
        // but the lossless route's (which never does) declares such rows. A DSpark round of several rows samples its
        // columns 8 at a time: the sampler's own route for the widths plain decoding and a one-row round use, so each
        // column draws as it would there (and the workspace stays sized for 8 rows).
        for (std::size_t first = 0; first < rows; first += kMaximumConcurrency) {
            const auto count = static_cast<std::int32_t>(std::min<std::size_t>(kMaximumConcurrency, rows - first));
            const Tensor in(const_cast<float*>(logits) + first * static_cast<std::size_t>(vocab_), DType::FP32,
                            {vocab_, count});
            Tensor out(static_cast<std::int32_t*>(sampled_.p) + first, DType::I32, {count});
            const Tensor positions(static_cast<std::int32_t*>(positions_.p) + first, DType::I32, {count});
            ops::sample(in, out, vocab_, static_cast<const ops::SamplingConfig*>(configs_.p) + first, positions, purpose,
                        sampling_, device_.stream, !o_.lossless);
        }
        CUDA_CHECK(cudaMemcpyAsync(host_sampled_, sampled_.p, 4 * rows, cudaMemcpyDeviceToHost, device_.stream));
    }

    // After the call's forward was launched: its constrained rows' masks are filled while it runs.
    void enqueue_sample(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> logit_rows,
                        std::int32_t purpose, runtime::TokenMaskProvider* masks) {
        stage_sample(lanes, logit_rows, purpose, masks);
        fill_staged_masks(masks);
        launch_sample(lanes.size(), logit_rows, purpose);
    }

    // A down CTA of the MoE that waited past its bound for its job's h set the error word and wrote nothing, so a call
    // since the last check (this round's, or a prefill chunk that sampled nothing) may have left wrong expert output
    // in any bound lane's state: the requests holding lanes fail with a RecoverableExecutionError (the Engine keeps
    // serving: recover() releases them, queued requests wait) and what every bound lane published is withdrawn. The
    // CTA that gave up never counted itself, so the workspaces' cross-call counters are cleared before any later call
    // (the caller has synchronized the stream: every CTA of the stalled call has returned).
    void check_moe_error() {
        if (inkling2::testing::take_forced_stall()) {
            // A real stall's aftermath: the error word and the counters the stalled call left.
            // moe_single runs in decode calls, on their A16 workspace.
            ops::w4a4_moe::testing::leave_stalled_single_counters(forward_.buffers().moe_decode, device_.stream);
            *forward_.buffers().moe.error |= ops::w4a4_moe::kErrorDownStalled; // through the kernels' own pointer
        }
        const std::uint32_t word = *static_cast<volatile std::uint32_t*>(moe_error_);
        if (word == 0) { return; }
        *moe_error_ = 0;
        forward_.clear_moe_counters(device_.stream);
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        for (Lane& lane : lanes_) {
            if (lane.bound) { lane.prefix.withdraw = true; }
        }
        throw runtime::RecoverableExecutionError(
            "Inkling 2: an expert's down pass waited past its bound for its h (error word " + std::to_string(word) +
            "); the call's expert output is incomplete");
    }

    // `verify`: a DSpark verify call, whose rows with no packed form fail the request only at accepted positions
    // (decode_dspark decides once the accepted prefix is known).
    void finish_sample(std::size_t rows, bool verify = false) {
        const auto wait = Clock::now();
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        wait_ns_ += elapsed_ns(wait);
        check_moe_error();
        if (unpackable_.p != nullptr) {
            CUDA_CHECK(cudaMemcpy(unpackable_seen_.data(), unpackable_.p, 4 * kMaximumConcurrency, cudaMemcpyDeviceToHost));
        }
        for (std::size_t row = 0; row < rows; ++row) {
            sampled_tokens_[row] = host_sampled_[row];
            const bool unpackable = !verify && unpackable_seen_[sample_lanes_[row]] != kNoPosition;
            // A plain row's one position with no legal token (its sampler drew the filler) fails it; a verify call's
            // dead positions count only where they are accepted (decode_dspark).
            const bool dead       = !verify && (mask_dead_[row] & 1U) != 0;
            // runtime::testing's fault injection reports a plain row as non-finite, as the other families do.
            const bool nonfinite  = nonfinite_[row] != 0 || (!verify && runtime::testing::take_nonfinite_fault());
            failures_[row]        = nonfinite            ? runtime::PendingRowFailure::NonFiniteLogits
                                    : unpackable         ? runtime::PendingRowFailure::UnpackableKv
                                    : dead               ? runtime::PendingRowFailure::ConstraintDeadEnd
                                                         : runtime::PendingRowFailure::None;
            // A request whose state may be wrong takes back what it published (release_prefix); a dead end's state is
            // right. A verify call's columns count only where kept (decode_dspark decides).
            if (!verify && failures_[row] != runtime::PendingRowFailure::None &&
                failures_[row] != runtime::PendingRowFailure::ConstraintDeadEnd && sample_lanes_[row] < lanes_.size()) {
                lanes_[sample_lanes_[row]].prefix.withdraw = true;
            }
        }
        if (!verify && staged_constraint_) { take_constraint_draws(rows); }
    }

    // A uniform decode round (every lane one input) as the graph of its (lanes, columns), captured on first use; the
    // call plan, configs and positions are uploaded before the launch.
    // `device_ms`: the round's forward and sample timed on the device (round_events_ 2 and 3), read after its sync.
    void decode_graph(std::int32_t lanes, std::int32_t columns, std::span<const std::uint32_t> rows,
                      std::span<const std::int32_t> logit_rows, runtime::TokenMaskProvider* masks,
                      float* device_ms = nullptr) {
        stage_sample(rows, logit_rows, ops::kSamplePurposeDecode, masks);
        // A round with a constrained row (a grammar's masks, a token constraint) runs the forward's graph alone, fills
        // the masks while it runs, then constrains and samples.
        const bool sample        = staged_masks_ == 0 && !staged_constraint_;
        const std::uint64_t key  = (sample ? 0ULL : kForwardOnlyGraph) | static_cast<std::uint64_t>(lanes) << 32 |
                                  static_cast<std::uint32_t>(columns);
        // A graph samples the call's rows in column order; rows given in another order are gathered eagerly.
        bool identity = true;
        for (std::size_t i = 0; i < rows.size(); ++i) { identity = identity && logit_rows[i] == static_cast<std::int32_t>(i); }
        if (!identity) {
            run_decode_call(columns, DraftContext::Columns);
            fill_staged_masks(masks);
            launch_sample(rows.size(), logit_rows, ops::kSamplePurposeDecode);
            finish_sample(rows.size());
            return;
        }
        auto found = graphs_.find(key);
        if (found == graphs_.end()) { found = capture_decode(lanes, columns, sample); }
        if (device_ms != nullptr) { CUDA_CHECK(cudaEventRecord(round_events_[2], device_.stream)); }
        found->second.launch(device_.stream);
        if (!sample) {
            fill_staged_masks(masks);
            launch_sample(rows.size(), logit_rows, ops::kSamplePurposeDecode);
        }
        if (device_ms != nullptr) { CUDA_CHECK(cudaEventRecord(round_events_[3], device_.stream)); }
        finish_sample(rows.size());
        if (device_ms != nullptr) { CUDA_CHECK(cudaEventElapsedTime(device_ms, round_events_[2], round_events_[3])); }
    }

    // The graph of a uniform decode call over `lanes` lanes with `columns` of them active (its rows the call's columns
    // in order). Its topology depends on those two counts only: tokens, lanes, positions, configs and the state are
    // device data the launch reads.
    // `sample` false: the forward alone (a constrained round samples after its masks, captured at its first use).
    std::map<std::uint64_t, DecodeGraphExecutable>::iterator capture_decode(std::int32_t lanes, std::int32_t columns,
                                                                            bool sample = true) {
        std::vector<std::int32_t> identity(static_cast<std::size_t>(columns));
        for (std::int32_t i = 0; i < columns; ++i) { identity[static_cast<std::size_t>(i)] = i; }
        DecodeGraphDefinition definition;
        definition.capture(device_.stream, [&] {
            run_decode_call(columns, DraftContext::Columns);
            if (sample) { launch_sample(static_cast<std::size_t>(columns), identity, ops::kSamplePurposeDecode); }
        });
        const std::uint64_t key = (sample ? 0ULL : kForwardOnlyGraph) | static_cast<std::uint64_t>(lanes) << 32 |
                                  static_cast<std::uint32_t>(columns);
        DecodeGraphExecutable exec;
        instantiate_graph(exec, definition, key);
        return graphs_.emplace(key, std::move(exec)).first;
    }

    // Instantiates and uploads a graph, adding the device memory the two took (free memory before and after, in the
    // driver's granularity) to the measured total (MemorySummary::cuda_graph_measured_bytes, beside the plan's
    // allowance, ProgramDevicePlan::graphs). The upload is the one its first launch would make.
    void instantiate_graph(DecodeGraphExecutable& exec, const DecodeGraphDefinition& definition, std::uint64_t key) {
        round_captured_ = true; // the round's times are no sample of the cost line (decode_dspark_rows)
        const std::uint64_t before = device_use();
        exec.instantiate(definition);
        exec.upload(device_.stream);
        const std::uint64_t after = device_use();
        const std::uint64_t taken = after > before ? after - before : 0U;
        graph_bytes_.fetch_add(taken, std::memory_order_relaxed);
        const std::uint32_t count = graph_executables_.fetch_add(1, std::memory_order_relaxed) + 1U;
        if (o_.diagnostics.callback) {
            constexpr double kMiB = 1024.0 * 1024.0;
            char text[200];
            std::snprintf(text, sizeof(text),
                          "Inkling 2: CUDA graph %u (key %016llx) took %.1f MiB; %u executables %.1f MiB of the %.0f MiB "
                          "allowance",
                          count, static_cast<unsigned long long>(key), static_cast<double>(taken) / kMiB, count,
                          static_cast<double>(graph_bytes_.load(std::memory_order_relaxed)) / kMiB,
                          static_cast<double>(plan_.graphs) / kMiB);
            o_.diagnostics.callback(Diagnostic{.level = DiagnosticLevel::Debug, .message = text});
        }
    }

    // This process's device memory where the OS reports it (DXGI's local usage), else the drop in free memory: under
    // --vram-past-budget cudaMemGetInfo stops at the OS budget, so an instantiation's cost read as 0 there.
    [[nodiscard]] std::uint64_t device_use() {
        if (!vram_source_) { vram_source_ = open_vram_budget_source(device_.device); }
        const VramSnapshot s = vram_source_->query();
        if (s.has_local_usage) { return s.local_usage; }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return total - free;
    }

    // Every other graph a round may launch, captured at startup as well (2026-12-11), each through the function a round
    // takes it from, on a placeholder call of its round's form: the forward-only decode graphs (a constrained round's),
    // a one-row round's verify graphs (each lane, 1 .. its widest verify columns, sampled and forward-only), the
    // drafter's draft graphs (DSpark's step counts, DFlash2's block) and DFlash2's commit graphs, and the rounds of
    // several rows' verify and draft graphs while kRowsGraphs holds every batch size's. Nothing runs.
    void capture_round_graphs() {
        const auto max = static_cast<std::int32_t>(lanes_.size());
        for (std::int32_t lanes = 1; lanes <= max; ++lanes) {
            for (std::int32_t columns = 1; columns <= lanes; ++columns) {
                CallPlan call;
                call.first.assign(static_cast<std::size_t>(lanes), 0);
                for (std::int32_t c = 0; c < columns; ++c) {
                    call.tokens.push_back(0);
                    call.lane.push_back(lanes - columns + c);
                    call.position.push_back(0);
                }
                upload(call, false);
                (void)capture_decode(lanes, columns, false);
            }
        }
        if (!drafting() && copy_window() == 0) { return; }
        // A one-row round verifies its anchor and k drafts: DSpark's and DFlash2's at most a block's, copies' their window.
        const std::int32_t widest =
            std::max(drafting() ? ops::inkling2::kDSparkBlock : 0, static_cast<std::int32_t>(copy_window()) + 1);
        for (std::int32_t lane = 0; lane < max; ++lane) {
            for (std::int32_t columns = 1; columns <= widest; ++columns) {
                CallPlan call;
                call.first.assign(static_cast<std::size_t>(lane) + 1, 0);
                for (std::int32_t i = 0; i < columns; ++i) {
                    call.tokens.push_back(0);
                    call.lane.push_back(lane);
                    call.position.push_back(i);
                }
                for (const bool sample : {true, false}) {
                    upload(call, false);
                    (void)verify_graph(static_cast<std::uint32_t>(lane), columns, sample);
                }
            }
        }
        if (dflash2_) {
            (void)draft_graph(DFlash2Drafter::kDrafts);
            for (std::int32_t rows = 1; rows <= max; ++rows) { (void)commit_graph(rows); }
        } else if (drafter_) {
            for (std::int32_t steps = 1; steps <= ops::inkling2::kMarkovSteps; ++steps) { (void)draft_graph(steps); }
        }
        // Rounds of several rows: each batch size's verify widths (2 .. a block) and draft step counts.
        const std::int32_t draft_counts = dflash2_ ? 1 : drafter_ ? ops::inkling2::kMarkovSteps : 0;
        const std::int64_t rows_graphs  = static_cast<std::int64_t>(max - 1) * (ops::inkling2::kDSparkBlock - 1 + draft_counts);
        if (max < 2 || rows_graphs > kRowsGraphs) { return; }
        for (std::int32_t rows = 2; rows <= max; ++rows) {
            for (std::int32_t width = 2; width <= ops::inkling2::kDSparkBlock; ++width) {
                CallPlan call;
                call.first.assign(lanes_.size(), 0);
                call.group_width = ops::inkling2::kDSparkBlock;
                for (std::int32_t r = 0; r < rows; ++r) {
                    for (std::int32_t i = 0; i < width; ++i) {
                        call.tokens.push_back(0);
                        call.lane.push_back(r);
                        call.position.push_back(i);
                    }
                }
                upload(call, false);
                (void)rows_verify_graph(rows, width);
            }
            if (dflash2_) {
                (void)rows_draft_graph(rows, DFlash2Drafter::kDrafts);
            } else if (drafter_) {
                for (std::int32_t steps = 1; steps <= ops::inkling2::kMarkovSteps; ++steps) { (void)rows_draft_graph(rows, steps); }
            }
        }
    }

    // Every uniform decode call's graph, at startup (design §8): (lanes, columns) for 1 <= columns <= lanes <= the
    // concurrency. A placeholder call fixes the Forward's widths for each capture; nothing runs.
    void capture_decode_graphs() {
        const auto max = static_cast<std::int32_t>(lanes_.size());
        for (std::int32_t lanes = 1; lanes <= max; ++lanes) {
            for (std::int32_t columns = 1; columns <= lanes; ++columns) {
                CallPlan call;
                call.first.assign(static_cast<std::size_t>(lanes), 0);
                for (std::int32_t c = 0; c < columns; ++c) {
                    call.tokens.push_back(0);
                    call.lane.push_back(lanes - columns + c);
                    call.position.push_back(0);
                }
                upload(call, false); // free lanes: their rows name the scratch page
                (void)capture_decode(lanes, columns);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    }

    // On the compute stream: the call's forward may still be running (the readout precedes the sample, which a token
    // constraint's mask would change).
    PromptReadout readout(const Lane& lane, std::int32_t column) {
        std::vector<float> row(static_cast<std::size_t>(vocab_));
        CUDA_CHECK(cudaMemcpyAsync(row.data(), call_logits() + static_cast<std::size_t>(column) * vocab_, row.size() * 4,
                                   cudaMemcpyDeviceToHost, device_.stream));
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        double max = -std::numeric_limits<double>::infinity();
        std::int32_t top = 0;
        for (std::int32_t v = 0; v < vocab_; ++v) {
            if (row[v] > max) {
                max = row[v];
                top = v;
            }
        }
        double sum = 0;
        for (const float v : row) { sum += std::exp(static_cast<double>(v) - max); }
        const double lse = max + std::log(sum);
        PromptReadout out;
        for (const TokenId id : lane.options.readout_tokens) { out.logprobs.push_back(static_cast<float>(row[id] - lse)); }
        out.top_token   = top;
        out.top_logprob = static_cast<float>(max - lse);
        return out;
    }

    const Parameters& p_;
    const TextConfig& c_;
    DeviceContext& device_;
    ProgramOptions o_;
    const runtime::prefix_cache::CacheCostModel prompt_cost_ = prompt_cost(o_); // after o_
    ProgramDevicePlan plan_;
    // Tree verification (ProgramOptions::ngram_tree_nodes, draft_tree_nodes): its shadow lanes past the logical ones,
    // and the physical lanes (before forward_, which holds them).
    std::uint32_t shadows_        = 0;
    std::uint32_t physical_lanes_ = 0;
    Forward forward_;
    std::unique_ptr<LosslessForward> lossless_; // --lossless (scored windows; generation's cache form)
    std::unique_ptr<Drafter> drafter_; // --spec dspark
    std::unique_ptr<DFlash2Drafter> dflash2_; // --spec dflash2
    std::unique_ptr<VisionTower> vision_; // --vision
    std::shared_ptr<const std::vector<PromptImage>> encoded_set_; // the prompt whose image the tower last encoded
    std::size_t encoded_index_          = 0;
    const std::uint16_t* encoded_rows_  = nullptr;
    std::map<std::int32_t, DecodeGraphExecutable> draft_graphs_;
    std::map<std::int32_t, DecodeGraphExecutable> commit_graphs_; // DFlash2's commit context by row count
    PendingDraft pending_draft_;
    std::array<std::int32_t, kMaximumConcurrency> row_counts_{};
    std::array<std::uint32_t, kMaximumConcurrency> pending_firsts_{};
    // A drafted round's rows' first columns in its verify call (DFlash2's commit writes their committed context).
    std::array<std::int32_t, kMaximumConcurrency> pending_columns_{};
    // By row count and context bucket (decode_dspark_rows, rows_cost).
    std::array<std::array<RowsCost, kContextBuckets>, kMaximumConcurrency + 1> rows_cost_{};
    // N-gram copies (--ngram-draft-tokens; none without): a proposer a lane (index_copies), which a binding marks to be
    // emptied; one-row rounds' times by context bucket and the drafter's tokens a round over every lane (copy_choice);
    // and the round's copy (propose_copy).
    std::vector<std::unique_ptr<runtime::speculative::NgramProposer>> proposers_;
    std::array<bool, kMaximumConcurrency> proposer_fresh_{};
    std::array<OneRowCost, kContextBuckets> one_row_cost_{};
    std::uint64_t copy_policy_rounds_ = 0, drafter_rounds_ = 0;
    double drafter_tokens_            = 0;
    bool copy_available_              = false;
    std::int32_t copy_count_ = 0, copy_bucket_ = 0;
    std::array<TokenId, kMaxCopyDrafts> copy_drafts_{};
    std::array<RowCopy, kMaximumConcurrency> row_copies_{}; // a round of several rows' copies (propose_row_copies)
    std::deque<std::uint64_t> rows_graph_order_;               // rows_graph's keys, least recently used first
    bool round_captured_ = false; // the decode round captured or evicted a graph
    std::uint64_t rows_captures_ = 0, rows_evictions_ = 0; // rows_graph's (report_rows)
    // RAM pressure (start_ram_resize): the monitor, the reserve, the start's trim still to make, the resize under way,
    // the growth not yet reported, and the Engine's waker.
    struct RamResize {
        bool release            = false;
        bool trim               = false;
        std::uint64_t asked_at  = 0;
        std::uint64_t prefix    = 0;
    };
    std::unique_ptr<runtime::expert_offload::RamMonitor> ram_;
    std::uint64_t ram_reserve_ = 0;
    bool ram_trim_             = false;
    std::optional<RamResize> ram_resize_;
    std::uint64_t ram_grown_ = 0;
    std::mutex waker_mutex_;
    std::function<void()> waker_;
    std::int32_t vocab_ = 0;
    std::vector<Lane> lanes_;
    DeviceBuffer images_, counts_, configs_, positions_, sampled_, gathered_;
    DeviceBuffer score_hidden_; // ScoreOptions::prompt_hidden_states: BF16 [layers][H]
    // --dynamic-ablation: the sidecar's gate, the lanes' cut bytes, the probe's pinned rows ([lanes][H] BF16), whether
    // the uploaded call holds a cut lane (upload) and a scoring window's choice.
    const artifact::AblateSidecar::Gate* gate_ = nullptr;
    GateTable gate_table_; // record_gate: the highest score of a prompt's user turns through one, by its key
    DeviceBuffer gate_mask_;
    std::optional<PinnedHostBuffer> gate_host_;
    bool call_cut_  = false;
    bool score_cut_ = false;
    StateView view_;
    WorkspaceArena sampling_;
    PinnedHostBuffer host_;
    std::int32_t* staging_                = nullptr;
    ops::SamplingConfig* host_configs_    = nullptr;
    std::int32_t* host_positions_         = nullptr;
    std::int32_t* host_sampled_           = nullptr;
    std::int32_t* nonfinite_              = nullptr;
    std::uint32_t* moe_error_             = nullptr;
    // The full visits' KV (map_call_pages): the pool and the lanes' block-table rows over kv_backing_, the scratch page,
    // and each lane's reservation and mapped pages. Declared in teardown order: leases before their pool.
    // A lane's pages: block b is mapped for b < mapped, its page pages[b] while the lane owns it (an invalid lease
    // where the row names a cache page: a block the binding mapped from its path, or one it published).
    struct LaneKv {
        DeviceKVPageReservation reservation;
        std::vector<DeviceKVPageLease> pages; // lane_pages() entries
        std::uint32_t mapped = 0;
    };
    DeviceBuffer kv_backing_;
    std::unique_ptr<DeviceKVPagePool> pool_;
    std::unique_ptr<KVExecutionTablePool> tables_;
    std::vector<KVExecutionRowLease> kv_rows_;
    DeviceKVPageLease scratch_;
    std::vector<LaneKv> kv_lanes_;
    // Tree verification's shadow lanes (sync_shadows): each one's state record, two pages a shadow (its copies of a
    // round's last pages; leases before their pool), the lane state's and DSpark's rings (device ops::inkling2::LaneRing
    // arrays, build_tree_rings) and each logical lane's id repeated kCopyStride times (DFlash2's context_into).
    struct Shadow {
        std::int32_t owner   = -1; // the logical lane whose rows it holds (-1: none)
        std::uint64_t epoch  = 0;  // the owner's binding (Lane::epoch) it was synced for
        std::uint32_t synced = 0;  // it holds the owner's rows of every position below this that its rings keep
    };
    std::array<Shadow, kMaxTreePaths - 1> shadow_state_{};
    std::vector<DeviceKVPageLease> shadow_pages_;
    DeviceBuffer tree_rings_, dspark_rings_, lane_ids_;
    std::int32_t tree_ring_count_ = 0, tree_largest_ring_ = 0, dspark_ring_count_ = 0, dspark_largest_ring_ = 0;
    // The prefix cache (ProgramOptions::prefix_cache): destroyed before the pool its blocks' leases return to.
    std::unique_ptr<prefix::PrefixCache> prefix_;
    std::uint64_t capture_ids_ = 0;
    bool prefix_failed_        = false; // clear_failed_prefix
    bool prefix_ssd_wait_      = false; // a quote is reading its source from the SSD tier (hybrid_source_pending)
    // --prefix-cache-file (attach_prefix_cache_file): the file, its fingerprint, the Host bytes written at the last
    // save, and the shutdown save's result.
    std::filesystem::path prefix_file_;
    std::string prefix_fingerprint_;
    std::uint64_t prefix_saved_writes_ = 0;
    std::uint64_t prefix_saves_        = 0; // saves of the cache file that succeeded
    // Entries a withdrawal found pinned by another lane: withdrawn at a later release or before a save.
    runtime::prefix_cache::Withdrawal prefix_withdrawal_;
    // The capture ids a paused request's ResumeState keeps (for a withdrawal after its resume), each with a token the
    // ResumeState holds: the Engine drops a cancelled paused request's state without telling the Program, so an
    // expired token's ids are forgotten at the next pause, binding or release (sweep_paused_captures). A resume's
    // binding takes its ids back (its lane forgets them at its release).
    struct PausedCaptures {
        std::weak_ptr<const void> owner;
        std::vector<std::uint64_t> ids;
    };
    std::vector<PausedCaptures> paused_captures_;
    std::optional<runtime::prefix_cache::PersistResult> prefix_shutdown_save_;
    // bf16p: device [kMaximumConcurrency], each lane's lowest appended position with no packed form, and its last
    // reading.
    static constexpr std::uint32_t kNoPosition = 0xFFFFFFFFU;
    DeviceBuffer unpackable_;
    DeviceBuffer window_codes_, window_side_; // quantized windows: [lanes][planes][kWindowRows][bytes] (StateView)
    DeviceBuffer score_ids_; // ScoreOptions::argmax_only: a head slice's top token ids
    std::array<std::uint32_t, kMaximumConcurrency> unpackable_seen_ = [] {
        std::array<std::uint32_t, kMaximumConcurrency> a{};
        a.fill(kNoPosition);
        return a;
    }();
    std::array<std::uint32_t, kMaxSampleRows> sample_lanes_{}; // the staged sample rows' lanes
    // Constrained rows' masks (mask_bytes, fill_masks): device and pinned [mask_slots][words], and each staged row's
    // dead positions (bit j: its j-th position has no legal token).
    DeviceBuffer masks_;
    std::optional<PinnedHostBuffer> host_masks_;
    std::array<std::uint64_t, kMaxSampleRows> mask_dead_{};
    // The rows stage_sample left for fill_staged_masks.
    std::array<std::size_t, kMaxSampleRows> staged_rows_{};
    std::size_t staged_masks_ = 0;
    // Token constraints (constraint_words): device and pinned operands, the plan whose sets each lane's columns hold,
    // and the staged call's rows: each one's descriptor (-1 unconstrained) and step.
    DeviceBuffer constraint_;
    std::optional<PinnedHostBuffer> constraint_host_;
    std::array<std::uint64_t, kMaximumConcurrency> constraint_serials_{};
    std::uint64_t next_constraint_serial_ = 1;
    bool staged_constraint_               = false;
    std::size_t staged_constraint_rows_   = 0;
    std::array<std::int32_t, kMaximumConcurrency> staged_descriptors_{};
    std::array<std::size_t, kMaximumConcurrency> staged_steps_{};
    std::vector<float> captured_rows_; // TokenConstraint::capture_logits: the staged rows' logits, before the mask
    // A graph key's bit for a capture without the sample (a constrained round samples after its masks).
    static constexpr std::uint64_t kForwardOnlyGraph = 1ULL << 62;
    std::array<TokenId, kMaxSampleRows> sampled_tokens_{};
    std::array<runtime::PendingRowFailure, kMaxSampleRows> failures_{};
    // A DSpark round's rows' tokens, row-major (kDSparkBlock a row): what each row licenses (row_counts_), committed from
    // here.
    std::array<TokenId, kMaxSampleRows> round_tokens_{};
    std::map<std::uint64_t, DecodeGraphExecutable> graphs_;
    static constexpr int kStagingSlots = 4;
    struct Events {
        std::array<cudaEvent_t, kStagingSlots> events{};
        Events() {
            for (auto& e : events) { CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
        }
        ~Events() {
            for (auto e : events) { cudaEventDestroy(e); }
        }
        Events(const Events&)            = delete;
        Events& operator=(const Events&) = delete;
        cudaEvent_t operator[](int i) const { return events[static_cast<std::size_t>(i)]; }
    } slot_events_;
    std::array<bool, kStagingSlots> slot_used_{};
    // A DSpark round's timing: before the draft, after it, before the verify call, after it (timing events).
    struct RoundEvents {
        std::array<cudaEvent_t, 4> events{};
        RoundEvents() {
            for (auto& e : events) { CUDA_CHECK(cudaEventCreate(&e)); }
        }
        ~RoundEvents() {
            for (auto e : events) { cudaEventDestroy(e); }
        }
        RoundEvents(const RoundEvents&)            = delete;
        RoundEvents& operator=(const RoundEvents&) = delete;
        cudaEvent_t operator[](int i) const { return events[static_cast<std::size_t>(i)]; }
    } round_events_;
    int slot_ = 0;
    std::optional<std::uint32_t> binding_;
    std::optional<ResumeState> pause_;   // a pause the Engine has not polled yet (start_pause)
    // The CUDA graphs instantiated so far and the device memory they took (instantiate_graph).
    std::atomic<std::uint64_t> graph_bytes_{0};
    std::atomic<std::uint32_t> graph_executables_{0};
    std::unique_ptr<VramBudgetSource> vram_source_; // device_use
    std::vector<std::int32_t> penalty_host_; // a resumed lane's penalty counts on the host (rebuild_counts)
    std::vector<cudaEvent_t> timing_events_; // the prompt calls' timing events not in use (take_timing_pair)
    std::uint64_t reserved_bytes_ = 0;      // set_reserved_bytes
    std::uint64_t reserved_graphs_ = 0;     // graph_bytes_ when reserved_bytes_ was set
    std::optional<std::uint64_t> pending_;
    PendingKind pending_kind_ = PendingKind::Decode;
    std::uint64_t transaction_ = 0;
    std::uint64_t epoch_       = 0;
    std::uint64_t wait_ns_     = 0; // device waits of the unit in progress
};

} // namespace detail

std::optional<ops::inkling2::KvCodec> kv_codec(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16: return ops::inkling2::KvCodec::Bf16;
    case KvCacheStorage::Int8Group64: return ops::inkling2::KvCodec::Int8G64;
    case KvCacheStorage::Fp8E4M3Row256: return ops::inkling2::KvCodec::Fp8Row;
    case KvCacheStorage::Nvfp4Group16: return ops::inkling2::KvCodec::Nvfp4G16;
    case KvCacheStorage::Fp8KeyNvfp4Value: return ops::inkling2::KvCodec::Fp8KeyNvfp4V;
    case KvCacheStorage::Bf16Packed: return ops::inkling2::KvCodec::Bf16Packed;
    case KvCacheStorage::Vq2: return ops::inkling2::KvCodec::Vq2;
    case KvCacheStorage::Q4KeyVq2Value: return ops::inkling2::KvCodec::Q4KeyVq2V;
    }
    return std::nullopt;
}

std::optional<ops::inkling2::KvCodec> window_codec(ops::inkling2::KvCodec pool, std::optional<KvCacheStorage> window) {
    using ops::inkling2::KvCodec;
    if (window) {
        switch (*window) {
        case KvCacheStorage::BFloat16: return KvCodec::Bf16;
        case KvCacheStorage::Bf16Packed: return KvCodec::Bf16Packed;
        case KvCacheStorage::Int8Group64: return KvCodec::Int8G64;
        default: return std::nullopt;
        }
    }
    switch (pool) {
    case KvCodec::Bf16: return KvCodec::Bf16;
    case KvCodec::Bf16Packed: return KvCodec::Bf16Packed;
    default: return KvCodec::Int8G64;
    }
}

KvCacheStorage kv_storage(ops::inkling2::KvCodec codec) {
    switch (codec) {
    case ops::inkling2::KvCodec::Bf16: return KvCacheStorage::BFloat16;
    case ops::inkling2::KvCodec::Int8G64: return KvCacheStorage::Int8Group64;
    case ops::inkling2::KvCodec::Fp8Row: return KvCacheStorage::Fp8E4M3Row256;
    case ops::inkling2::KvCodec::Nvfp4G16: return KvCacheStorage::Nvfp4Group16;
    case ops::inkling2::KvCodec::Fp8KeyNvfp4V: return KvCacheStorage::Fp8KeyNvfp4Value;
    case ops::inkling2::KvCodec::Bf16Packed: return KvCacheStorage::Bf16Packed;
    case ops::inkling2::KvCodec::Vq2: return KvCacheStorage::Vq2;
    case ops::inkling2::KvCodec::Q4KeyVq2V: return KvCacheStorage::Q4KeyVq2Value;
    }
    return KvCacheStorage::BFloat16;
}

using detail::ContractAccess;

ResumeState::ResumeState(std::unique_ptr<detail::ResumeStateImpl> impl, std::uint32_t frontier) noexcept
    : impl_(std::move(impl)), frontier_(frontier) {}
ResumeState::ResumeState(ResumeState&&) noexcept            = default;
ResumeState& ResumeState::operator=(ResumeState&&) noexcept = default;
ResumeState::~ResumeState()                                 = default;

RequestBasePlan::RequestBasePlan(std::unique_ptr<detail::BasePlanImpl> impl) noexcept : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;
const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept { return impl_->summary; }

std::uint32_t pages_per_lane(std::uint32_t max_context) noexcept {
    return (max_context + ops::inkling2::kKeyUnit - 1) / ops::inkling2::kKeyUnit + 1;
}

std::uint32_t tree_shadow_lanes(const ProgramOptions& o) noexcept {
    const bool trees = o.ngram_tree_nodes != 0 || o.draft_tree_nodes != 0;
    return trees && !o.causal_scoring && !o.lossless && o.tree_paths >= 2 ? o.tree_paths - 1U : 0U;
}

ProgramDevicePlan Program::plan_device(const ProgramOptions& options, const Config& config) {
    if (options.max_context == 0) { throw std::invalid_argument("Inkling 2: max_context must be positive"); }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Inkling 2: max_concurrency must be 1-8");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk > static_cast<std::uint32_t>(kMaxPrefillChunk)) {
        throw std::invalid_argument("Inkling 2: prefill chunks are 1-8191 columns");
    }
    detail::check_tree_options(options);
    const StateLayout layout   = state_layout(config.text, options.window_codec);
    const std::uint64_t lanes  = options.max_concurrency;
    // The lanes the state, the Forward and DSpark's rings hold: the logical ones and tree verification's shadow lanes.
    const std::uint64_t physical = lanes + tree_shadow_lanes(options);
    const detail::KvLayout kv  = detail::kv_layout(options, layout.full_visits);
    ProgramDevicePlan out;
    out.kv_pages   = kv.pool.spec.page_group_count - 2U * tree_shadow_lanes(options); // the shadows' pages hold no context
    out.kv         = kv.bytes;
    out.page_bytes = kv.page_bytes;
    out.state     = (static_cast<std::uint64_t>(layout.lane_words) * 2 +
                     static_cast<std::uint64_t>(window_code_bytes(layout, options.window_codec) +
                                                window_side_bytes(layout, options.window_codec))) *
                    physical;
    out.io        = static_cast<std::uint64_t>(config.text.vocab_size) * 4 * lanes * 2 +
             detail::mask_bytes(options, config.text.vocab_size) + detail::constraint_bytes(options);
    const bool dspark  = options.dspark && !options.causal_scoring;
    const bool dflash2 = options.dflash2 && !options.causal_scoring;
    out.workspace = Forward::device_bytes(config.text, static_cast<std::int32_t>(physical), detail::forward_capacity(options),
                                          dspark || dflash2, detail::expert_activation(options), options.a8,
                                          options.window_codec) +
                    ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(config.text.vocab_size), 1,
                                                           static_cast<std::int32_t>(kMaximumConcurrency));
    if (dspark) {
        out.workspace += Drafter::device_bytes(static_cast<std::int32_t>(physical), options.max_context,
                                               detail::forward_capacity(options), config.text.vocab_size);
    }
    if (dflash2) {
        if (!config.dflash2) { throw std::invalid_argument("Inkling 2: --spec dflash2 needs the companion's config"); }
        out.workspace += DFlash2Drafter::device_bytes(config, static_cast<std::int32_t>(lanes), options.max_context,
                                                      options.shortlist_head,
                                                      static_cast<std::int32_t>(options.draft_tree_nodes));
    }
    if (options.vision) {
        if (!config.vision || options.vision_max_cells == 0) {
            throw std::invalid_argument("Inkling 2: --vision needs the vision config and a positive image budget");
        }
        out.workspace += VisionTower::device_bytes(*config.vision, options.vision_max_cells, options.vision_host);
    }
    if (options.lossless) {
        out.workspace +=
            LosslessForward::device_bytes(config.text, detail::lossless_columns(options), detail::lossless_keys(options),
                                          options.bf16_logits);
        if (options.lora_rank != 0) {
            out.workspace += LosslessForward::lora_workspace_bytes(config.text, static_cast<std::int32_t>(options.lora_rank),
                                                                  detail::lossless_columns(options));
        }
    } else if (options.lora_rank != 0) {
        out.workspace += LoraForward::device_bytes(static_cast<std::int32_t>(options.lora_rank), detail::forward_capacity(options));
    }
    // ScoreOptions::prompt_hidden_states: every layer's output at one column.
    if (options.causal_scoring && !options.lossless) {
        out.workspace += detail::align_256(std::uint64_t{config.text.num_hidden_layers} * config.text.hidden_size * 2);
    }
    // --dynamic-ablation: the lanes' cut bytes (ProgramImpl::gate_mask_).
    if (options.dynamic_ablation) { out.workspace += detail::align_256(lanes); }
    // Trees: the lane state's and DSpark's rings (ProgramImpl::build_tree_rings: at most three a visit and two quantized
    // window planes; DSpark's five) and the logical lanes' ids (kMaxCopyDrafts + 1 each).
    if (tree_shadow_lanes(options) != 0) {
        constexpr std::uint64_t ring = sizeof(ops::inkling2::LaneRing);
        out.workspace += detail::align_256(ring * (3ULL * config.text.visits() + 2)) + detail::align_256(ring * 8) +
                         detail::align_256(4ULL * lanes * (kMaxCopyDrafts + 1));
    }
    out.graph_bound = static_cast<std::uint32_t>(lanes * (lanes + 1) / 2);
    if (options.use_cuda_graph && !options.causal_scoring && !options.lossless) {
        // The startup set (ProgramImpl::capture_decode_graphs, capture_round_graphs): the decode graphs and their
        // forward-only forms; with a drafter or copies a one-row round's verify graph per (lane, 1 .. the widest
        // columns, sampled or forward-only), the drafter's draft graphs (DSpark's 7 step counts; DFlash2's one, its whole
        // block, and its commit context's per row count), and with several lanes the rounds of several rows' graphs
        // (rows_graph keeps kRowsGraphs; copies alone take decode_dspark_rows too).
        std::uint64_t executables = 2ULL * out.graph_bound;
        const std::uint64_t copies = options.ngram_draft_tokens;
        if (dspark || dflash2 || copies != 0) {
            const std::uint64_t widest =
                std::max<std::uint64_t>(dspark || dflash2 ? ops::inkling2::kDSparkBlock : 0U, copies + 1U);
            executables += lanes * widest * 2;
            if (dflash2) {
                executables += 1U + lanes;
            } else if (dspark) {
                executables += static_cast<std::uint64_t>(ops::inkling2::kMarkovSteps);
            }
            if (lanes >= 2) { executables += static_cast<std::uint64_t>(detail::kRowsGraphs); }
        }
        // Trees: a tree round's paths verify through the rounds of several rows' graphs (rows_verify_graph), which the
        // allowance counts already with several lanes and a drafter or copies; else kRowsGraphs more.
        if (tree_shadow_lanes(options) != 0 && lanes < 2) {
            executables += static_cast<std::uint64_t>(detail::kRowsGraphs);
        }
        out.graphs = kGraphDriverBytes + lanes * kGraphLaneBytes + executables * kGraphExecutableBytes;
    }
    return out;
}

Program::Program(const Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : impl_(std::make_unique<detail::ProgramImpl>(parameters, device, std::move(options))) {}
Program::~Program() noexcept = default;

const ProgramDevicePlan& Program::device_plan() const noexcept { return impl_->device_plan(); }

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(std::move(prompt), options);
}

std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    return impl_->sources(base, resume);
}

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane, const SourceCandidate& source,
                                          ResumeState* resume, ExecutionUnitKind, std::uint32_t) {
    return impl_->start_binding(base, lane, source, resume);
}

bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) { return impl_->reclaim(shortage); }
void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes) {
    impl_->hold_queue(queue, resumes);
}
std::uint32_t Program::pause_replay_tokens(SequenceHandle sequence) const noexcept {
    return impl_->pause_replay_tokens(sequence);
}
bool Program::start_pause(SequenceHandle sequence, runtime::ExecutionTiming*) { return impl_->start_pause(sequence); }
ReplayProgress Program::advance_replay(SequenceHandle sequence, runtime::ExecutionTiming*) {
    return impl_->advance_replay(sequence);
}

HybridPrefixCacheStats Program::hybrid_stats() const noexcept { return impl_->prefix_stats(); }
bool Program::hybrid_poll_storage() { return impl_->prefix_poll_storage(); }
void Program::maintain() {
    (void)impl_->prefix_poll_storage();
    impl_->maintain_ram(true);
}
void Program::maintain_busy() { impl_->maintain_ram(false); }
void Program::set_maintenance_waker(std::function<void()> waker) { impl_->set_maintenance_waker(std::move(waker)); }
void Program::start_ram_resize(std::uint64_t reserve_bytes, bool trim_host_tier) {
    impl_->start_ram_resize(reserve_bytes, trim_host_tier);
}
bool Program::hybrid_source_pending() const noexcept { return impl_->prefix_ssd_wait(); }
bool Program::hybrid_storage_due() const noexcept { return impl_->prefix_storage_due(); }
std::optional<std::chrono::steady_clock::time_point> Program::hybrid_storage_retry_at() const noexcept {
    return impl_->prefix_storage_retry_at();
}
std::uint64_t Program::hybrid_cache_epoch() const noexcept { return impl_->prefix_epoch(); }

ContextProgress Program::poll_context(runtime::CancellationFlagView) { return impl_->poll_context(); }
bool Program::has_context_transaction() const noexcept { return impl_->has_context_transaction(); }
bool Program::context_blocks(SequenceHandle sequence) const noexcept { return impl_->context_blocks(sequence); }

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    return impl_->reserve_units(units);
}

PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill(sequence, masks);
}

bool Program::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    return impl_->prefill_joins(units, companion);
}

PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> sequences, runtime::ExecutionTiming*,
                                                    runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill_group(sequences, masks);
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, budgets, masks);
}

runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
                                                       std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                                                       std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming*) {
    return impl_->append_forced(sequences, row_major_tokens, row_stride);
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming*) {
    return impl_->commit(std::move(pending), decisions);
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept { return impl_->discard(std::move(pending)); }
FinishResult Program::finish(SequenceHandle sequence) noexcept { return impl_->finish(sequence); }
AbortResult Program::abort(SequenceHandle sequence) noexcept { return impl_->abort(sequence); }
void Program::fail_all_cleanup() noexcept { impl_->release_all(); }
bool Program::recover_after_failure() noexcept { return impl_->recover(); }
void Program::shutdown_cleanup() noexcept {
    impl_->release_all();
    impl_->save_prefix_cache_for_shutdown();
}

runtime::prefix_cache::PersistResult Program::attach_prefix_cache_file(const std::filesystem::path& path,
                                                                       std::string fingerprint,
                                                                       const StartupObserver& observer) {
    return impl_->attach_prefix_cache_file(path, std::move(fingerprint), observer);
}
std::optional<runtime::prefix_cache::PersistResult> Program::save_prefix_cache_now(const CancellationView& abandoned) {
    return impl_->save_prefix_cache_now(abandoned);
}
std::optional<runtime::prefix_cache::PersistResult> Program::prefix_shutdown_save() const {
    return impl_->prefix_shutdown_save();
}

ScoreResult Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options) {
    return impl_->causal_score(std::move(prompt), first_target, options);
}

PhysicalUsageSnapshot Program::physical_usage() const noexcept { return impl_->physical_usage(); }
MemoryUsage Program::memory_usage() const noexcept { return impl_->memory_usage(); }
void Program::set_reserved_bytes(std::uint64_t bytes) noexcept { impl_->set_reserved_bytes(bytes); }
MemorySummary Program::memory_summary() const noexcept { return impl_->memory_summary(); }

} // namespace infernix::models::inkling2
