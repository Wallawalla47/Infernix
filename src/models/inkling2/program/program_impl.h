#pragma once

// Inkling 2's Program implementation (program.h's detail::ProgramImpl): its state and members, the larger
// members defined by section in the .cpp files beside it (engine-architecture.md §2.4; inkling2_mini-design.md
// lists the files).

#include "models/inkling2/program/program.h"

#include "core/arena.h"
#include "core/content_hash.h"
#include "models/ablate/gate.h"
#include "models/encoded_runs.h"
#include "models/score_beginning.h"
#include "models/score_rows.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/pinned_upload.h"
#include "core/vram_budget.h"
#include "core/plan_exceeded.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/inkling2_attention.h"
#include "infernix/ops/inkling2_lane_copy.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_tree.h"
#include "infernix/ops/readout_logits.h"
#include "infernix/ops/token_penalties.h"
#include "infernix/ops/token_constraint.h"
#include "models/inkling2/execution/dflash2.h"
#include "models/inkling2/execution/draft_buckets.h"
#include "models/inkling2/execution/dspark.h"
#include "models/inkling2/execution/forward.h"
#include "models/inkling2/execution/lossless.h"
#include "models/inkling2/execution/vision.h"
#include "runtime/prefix_cache/lane_cache.h"
#include "runtime/prefix_cache/paged_cache.h"
#include "models/inkling2/program/test_taps.h"
#include "runtime/speculative/copy_offer.h"
#include "runtime/speculative/ngram_proposer.h"
#include "runtime/speculative/ngram_tree.h"
#include "runtime/speculative/round_times.h"
#include "runtime/expert_offload/prefix_pressure.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/prefix_cache/source_policy.h"
#include "runtime/prefix_cache/tap_planner.h"
#include "runtime/speculative/draft_length.h"
#include "runtime/contract/recovery.h"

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
    std::uint64_t image_key = 0;                            // the key of all of them, as the frontend's block extras carry it
    std::shared_ptr<const std::vector<std::vector<TokenId>>> listings; // PreparedPromptData::listings; null: none
    std::shared_ptr<const runtime::speculative::RecordSources> records; // PreparedPromptData::records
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
struct QuoteImpl : runtime::paged_prefix::PrefixQuote {
    std::uint32_t frontier = 0;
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


inline std::uint64_t elapsed_ns(Clock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

// The forward's call capacity: the prefill chunk (no wider than the context: a call never holds more prompt
// positions), and at least the decode and verify calls' width. The lossless route runs no call through it.
inline std::int32_t forward_capacity(const ProgramOptions& o) {
    if (o.lossless) { return kMaxForwardColumns; }
    return std::max(kMaxForwardColumns, static_cast<std::int32_t>(std::min(o.prefill_chunk, o.max_context)));
}

// LosslessForward's calls: a scored window (the context), or a generation call of at most a prefill chunk whose keys
// reach the context (the cache form).
inline std::int32_t lossless_columns(const ProgramOptions& o) {
    return static_cast<std::int32_t>(o.causal_scoring ? o.max_context : std::min(o.prefill_chunk, o.max_context));
}
inline std::int32_t lossless_keys(const ProgramOptions& o) {
    return o.causal_scoring ? 0 : static_cast<std::int32_t>(o.max_context);
}

inline ops::w4a4_moe::ExpertActivation expert_activation(const ProgramOptions& o) {
    return o.a8                           ? ops::w4a4_moe::ExpertActivation::A8
           : o.expert_a16 && o.prompt_a4r3 ? ops::w4a4_moe::ExpertActivation::A4R3
           : o.expert_a16                  ? ops::w4a4_moe::ExpertActivation::A16
                                           : ops::w4a4_moe::ExpertActivation::Checkpoint;
}

// Whether the drafter's full layer keeps its context in INT8 (DSparkInt8Cache): with every target pool format but BF16,
// whose pages it shares (drafts only: no output depends on it; 10 % more tokens in the pool, design §13.6).
inline bool dspark_int8(ops::inkling2::KvCodec codec) { return codec != ops::inkling2::KvCodec::Bf16; }

// The planes of one full visit's page: K and V (16-bit words, BF16 storage), and a quantized form's side records.
inline std::size_t kv_planes_per_visit(ops::inkling2::KvCodec codec) { return codec == ops::inkling2::KvCodec::Bf16 ? 2 : 4; }

// The full visits' page geometry (core/paged_kv_cache.h): per full visit its K and V planes, then a quantized form's
// K and V side planes, each page-major [pages][kKvHeads][64][a row] (attention_common.cuh kv_row): a row of 128 BF16
// (K) or FP16 (V; BF16 on the lossless route, `lossless`) words, or a quantized form's codes and side record
// (inkling2_attention.h KvCodec); then, with DSpark, the drafter's full layer's K and V (BF16, inkling2_dspark.h; with
// every other pool format INT8: K and V codes, then K and V side records, ops::inkling2::DSparkInt8Cache), so a page
// carries the drafter's context with the target's.
inline KVPageGeometry kv_page_geometry(std::int32_t full_visits, ops::inkling2::KvCodec codec, bool dspark, bool lossless) {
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
inline bool dspark_planes(const ProgramOptions& o) { return o.dspark && !o.causal_scoring; }

// The prompt route's time (runtime/prefix_cache/cost.h's model): a linear fit of its measured rates (RTX 5090,
// infernix_bench C = 1, pp2048, 2026-11-21: 9,514 tokens a second in chunks of 512, 16,400 in chunks of 2,048): ~30 ms
// a call and 1 / 21,600 s a token, and attention's 1.0 ns a (query, key) pair (2026-11-26, the owner's configuration,
// INT8 KV, chunks of 4,096, the prompt kernel's far-unit skip in: a cold 122,215-token prompt at 8,905 tokens a second,
// 0.96 ns; 7,544 tokens after 114,688 at 5,475, 1.08 ns). It prices the prefix cache's sources and its coalescing
// waits (await_sibling); a narrow call's own cost is split_seconds'.
inline runtime::prefix_cache::CacheCostModel prompt_cost(const ProgramOptions& o) {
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
inline void check_tree_options(const ProgramOptions& o) {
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
    if (o.kv_codec == KvCodec::Bf16Packed || o.kv_codec == KvCodec::Q4KeyVq2V ||
        o.window_codec == KvCodec::Bf16Packed) {
        throw std::invalid_argument("Inkling 2: trees need a KV storage without packed rows or vector codes (bf16, "
                                    "int8, fp8, nvfp4 or k8v4; windows bf16 or int8)");
    }
    if (o.dynamic_ablation) { throw std::invalid_argument("Inkling 2: --dynamic-ablation takes no trees"); }
}

// Tree verification's shadow lanes (tree_shadow_lanes) add their block-table rows and two pages each: their copies of a
// round's last pages (a round of at most 16 positions spans at most two).
inline KvLayout kv_layout(const ProgramOptions& o, std::int32_t full_visits) {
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

inline std::uint64_t align_256(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }

// The sampled rows of one call at most: a DSpark round of several rows verifies up to a block of columns each.
constexpr std::int32_t kMaxSampleRows = kMaximumConcurrency * ops::inkling2::kDSparkBlock;
// The graphs of DSpark rounds of several rows a Program keeps (the most recently used): one batch size's take 14 (the
// verify forward at 7 widths, the drafts at 7 lengths), so three batch sizes alternate without a recapture.
constexpr std::int32_t kRowsGraphs = 42;

// Constrained rows' token masks (constrained-decoding.md §7.1): one packed vocabulary mask a position. Slot r is a plain
// round's row r, slot i a drafting round's verify column i (a row's columns in a round of several rows), so the slots
// cover both: a block a lane with a drafter (DSpark or DFlash2, both blocks of 8) or with n-gram copies, whose rounds of
// several rows have as many columns (IC-D216), a row a lane without either; with copies at least a copy round's columns too
// (its one row's anchor and drafts).
inline std::int32_t mask_slots(const ProgramOptions& options) {
    const std::int32_t slots =
        options.dspark || options.dflash2 || options.ngram_draft_tokens != 0
            ? std::max<std::int32_t>(static_cast<std::int32_t>(options.max_concurrency), 1) * ops::inkling2::kDSparkBlock
            : kMaximumConcurrency;
    return options.ngram_draft_tokens != 0 ? std::max(slots, 1 + static_cast<std::int32_t>(options.ngram_draft_tokens))
                                           : slots;
}
inline std::uint64_t mask_words(std::uint64_t vocab) { return (vocab + 31) / 32; }
// Device and pinned bytes of the masks (generation only: scoring samples nothing).
inline std::uint64_t mask_bytes(const ProgramOptions& options, std::uint64_t vocab) {
    return options.causal_scoring ? 0 : align_256(4 * mask_words(vocab) * static_cast<std::uint64_t>(mask_slots(options)));
}

// Token constraints' operands for one sample call of at most kMaximumConcurrency rows (ops::constrain_logits), in 4-byte
// words: every lane's sets [kChoices][lanes x kSets] and their counts, then per row its descriptor, its record, its
// observe list and its observed record (a constrained row samples on the plain route, never in a DSpark verify call).
// Then the prompt readouts' operands (ops::readout_logits) of the rows of one prefill call: each row's requested ids and
// count, the tile workspace (8-byte aligned) and the packed records.
struct ConstraintWords {
    std::size_t sets = 0, choices = 0, counts = 0, descriptors = 0, records = 0, observe = 0, observed = 0, readout_ids = 0,
                readout_counts = 0, readout_work = 0, readout_records = 0, total = 0;
};
inline ConstraintWords constraint_words(std::uint32_t lanes) {
    constexpr std::size_t rows = kMaximumConcurrency;
    ConstraintWords w;
    w.sets        = static_cast<std::size_t>(lanes) * kMaximumConstraintSets;
    w.choices     = 0;
    w.counts      = w.choices + w.sets * ops::kTokenConstraintChoices;
    w.descriptors = w.counts + w.sets;
    w.records     = w.descriptors + rows;
    w.observe     = w.records + rows * ops::kTokenConstraintRecord;
    w.observed    = w.observe + rows * ops::kTokenObserveTokens;
    w.readout_ids     = w.observed + rows * ops::kTokenObserveRecord;
    w.readout_counts  = w.readout_ids + rows * ops::kReadoutIds;
    w.readout_work    = (w.readout_counts + rows + 1) & ~std::size_t{1}; // the tile summaries hold doubles
    w.readout_records = w.readout_work + rows * ops::kReadoutMaximumTiles * ops::kReadoutTileWords;
    w.total           = w.readout_records + rows * ops::kReadoutRecord;
    return w;
}
inline std::uint64_t constraint_bytes(const ProgramOptions& options) {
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
inline ContextCost dflash2_cost(std::uint32_t processed) noexcept {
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
inline int ngram_bucket(std::uint32_t matched) noexcept { return matched < 8 ? 0 : matched < 12 ? 1 : matched < 16 ? 2 : 3; }


// A lane's request (ProgramImpl::lanes_): its ledger, sampling and speculative state and its prefix-cache references.
// A pause keeps it in its ResumeState with its device references dropped (ResumeStateImpl).
struct Lane {
    bool bound          = false;
    std::uint64_t epoch = 0;
    std::vector<TokenId> tokens;       // the prompt, then the committed output and forced tokens
    std::vector<std::uint32_t> forced; // the positions in `tokens` of forced tokens (the penalties count sampled ones)
    std::shared_ptr<const std::vector<PromptImage>> images; // the prompt's images (null: none)
    std::uint64_t image_key = 0;                            // the key of all of them (BasePlanImpl)
    std::shared_ptr<const std::vector<std::vector<TokenId>>> listings; // the prompt's numbered tool listings (null: none)
    std::shared_ptr<const runtime::speculative::RecordSources> records; // for the reply's lists (null: none)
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
    // The part of it that encoded images (vision_seconds), kept the same way.
    std::uint64_t vision_device_ns = 0;
    std::vector<std::array<cudaEvent_t, 2>> vision_events;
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
    runtime::speculative::CopyOffer copy_offer; // the last round's copy, unless it was verified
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
    // `salt`: ledger_keys), the blocks its row maps from the cache (path, root
    // first: pinned for the lane), the taps still to take, the snapshot frontiers on its path, what it published
    // (withdrawn when its logits go non-finite), the restore its first call waits for and the capture its next call's
    // image writes wait for.
    struct Prefix : runtime::paged_prefix::Publication {
        bool reuse = false;
        std::vector<std::uint64_t> hashes, extras;
        std::uint64_t salt = 0; // the extra key of the blocks past the prompt's (ledger_keys)
        std::vector<runtime::prefix_cache::NodeRef> path;
        std::vector<runtime::prefix_cache::PlannedTap> taps;
        std::vector<std::uint32_t> frontiers;
        std::uint32_t base = 0; // the frontier the lane was bound at (0: root)
        // The snapshot the binding resumed from, until the lane's first accepted capture supersedes it (capture_tap):
        // it then serves only requests diverging before that capture, so a full Host tier gives it up before the
        // lineage's newer state (hybrid-prefix-cache-spec §9.3). Empty for a root start or once superseded.
        std::optional<runtime::prefix_cache::SnapshotRef> resume;
        std::optional<runtime::prefix_cache::SnapshotRef> source; // the same, for the whole binding
        bool finished = false; // the request came to its end: a tool-call hold may keep what it leaves (release_prefix)
        std::optional<runtime::paged_prefix::RestoreTicket> restore;
        std::uint64_t capture = 0;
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
    runtime::paged_prefix::CacheLedger::Paused published; // what the request has put into the prefix cache
};

class ProgramImpl {
public:
    ProgramImpl(const Parameters& parameters, DeviceContext& device, ProgramOptions options);

    ~ProgramImpl() {
        // The cache's transfers and the compute stream's last calls land before any buffer they read is freed.
        (void)cudaStreamSynchronize(device_.stream);
        ram_.reset(); // the RAM monitor's thread and worker stop (finishing their jobs) before the cache they resize goes
        prefix_.reset();
        for (Lane& lane : lanes_) { drop_prefill_events(lane); }
        for (const cudaEvent_t event : timing_events_) { (void)cudaEventDestroy(event); }
    }

    // ---------------------------------------------------------------- admission
    RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options);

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
    std::vector<SourceCandidate> sources(const RequestBasePlan& base, const ResumeState* resume);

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

    [[nodiscard]] bool await_sibling(const BasePlanImpl& b, std::uint32_t reuse);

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
    void index_copies(std::uint32_t index, std::size_t end);
    // A drafter is bound: DSpark or a DFlash2 companion.
    [[nodiscard]] bool drafting() const noexcept { return drafter_ || dflash2_; }
    // The tokens a record's draft needs to take a round (NgramProposer::follow_records): more than the seven that either drafter drafts.
    [[nodiscard]] std::uint32_t least_record_draft() const noexcept { return drafting() ? static_cast<std::uint32_t>(ops::inkling2::kDSparkBlock) : 0U; }
    // The lane's block-table entries that positions [0, end) need (no more than its row).
    [[nodiscard]] std::uint32_t pages_through(std::uint64_t end) const noexcept {
        const std::uint64_t pages = (end + ops::inkling2::kKeyUnit - 1) / ops::inkling2::kKeyUnit;
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(pages, lane_pages()));
    }

public:
    BindingReservation start_binding(const RequestBasePlan& base, runtime::LaneId lane_id, const SourceCandidate& source,
                                     ResumeState* resume);

    // A resumed lane's penalty counts (the sampler counts every token it draws, so the forced tokens are left out): the
    // committed output's sampled tokens, counted on the host and copied in on the compute stream.
    void rebuild_counts(std::uint32_t idx);

    // A binding from snapshot `quote` (its path pinned by the caller, `k` full blocks): the path's Device blocks mapped,
    // its Host-only blocks restored into new cache pages, the tail page (a frontier inside a block) restored into the
    // lane's first own page, and the image into the lane; the lane's first call waits for the restore.
    // `resumed`: a paused request's binding, whose hit was counted before (PrefixCacheIndex::note_hit).
    void bind_snapshot(std::uint32_t idx, const QuoteImpl& quote, std::uint32_t k, bool resumed);

    // The lane's taps (tap_planner.h): past its base, outside its images, away from the snapshots on its path. The
    // prompt's tokens and keys: its admission's, or a Cut restart's (restart_cut).
    void plan_lane_taps(std::uint32_t idx, std::span<const TokenId> tokens, std::span<const std::uint64_t> hashes,
                        std::span<const std::uint64_t> extras, std::span<const runtime::prefix_cache::TapHint> hints,
                        const std::shared_ptr<const std::vector<PromptImage>>& images);

    ContextProgress poll_context(runtime::CancellationFlagView cancellation);

    [[nodiscard]] bool has_context_transaction() const noexcept { return binding_.has_value() || pause_.has_value(); }

    // ---------------------------------------------------------------- pause and replay
    // Pauses a resident at its committed boundary. Its prompt-computed blocks are the cache's as at any release; past the
    // prompt's full blocks its blocks, and its state at the frontier, go in under the request's private key
    // (ledger_keys), so only its resume finds them: decode-computed state is never another request's prefix (a resumed
    // request's output equals a cold one's) but with free-cache-resume. The lane is then released and the Engine receives
    // the ResumeState.
    bool start_pause(SequenceHandle sequence);

    // The keys of the lane's ledger: its prompt's full blocks as the frontend keyed them (extras zero without images),
    // then every further full block under `salt`, a key of the prompt's length alone. Those blocks hold decode-route
    // state (from the prompt's end on), which a request whose prompt covers them computes on the prompt route: only a
    // resume asks for them (a fresh prompt's keys carry no salt). Their bits are those of any request with the same
    // ledger and prompt length (decode is lane- and width-invariant), so the key need not name the request.
    // With free-cache-resume they take the extra keys a later prompt with the reply has instead, and serve it.
    void ledger_keys(Lane& lane);

    // free-cache-resume: the state after a finished reply, at least a block past the lane's deepest snapshot, for the conversation's next
    // turn. Before the lane's release; a failure costs the snapshot alone. A shortage of GPU memory is returned, for the Engine.
    [[nodiscard]] std::exception_ptr keep_reply(std::uint32_t idx) noexcept;

    // A pause's publication: the lane's full blocks through its frontier F (ledger_keys) and its endpoint at F when the
    // snapshot's key is private or prompt-computed (a frontier past the prompt inside the prompt's last block would be
    // keyed by the shared anchor: no endpoint then but with free-cache-resume, and the resume replays from the deepest
    // snapshot). The capture id, or 0.
    std::uint64_t pause_publish(std::uint32_t idx);

    // The tokens a pause now would recompute on its resume.
    [[nodiscard]] std::uint32_t pause_replay_tokens(SequenceHandle sequence) const noexcept;

    // One call of the resumed lane's ledger toward its paused frontier, without sampling (see Program::advance_replay).
    ReplayProgress advance_replay(SequenceHandle sequence);

    // The lane's tokens from its frontier to `end` as one call without a sample: a prompt's or, past it, at most
    // kMaxAttentionLaneColumns generated ones.
    void continue_lane(std::uint32_t index, std::uint32_t end);

    // ---------------------------------------------------------------- prefill timing
    // A request's prefill time is its prompt calls' time on the device: each call is bracketed by a pair of timing events
    // on the compute stream, where the lanes' calls run one at a time. Host time misses it: a prompt call returns once
    // enqueued, and the rounds of other lanes that wait on the stream absorb the chunk's work (2026-11-25: 8,251 prompt
    // tokens in chunks of 4,096, 4,096 and 59 beside decoding lanes timed 99 ms, the 59-token call's wait, for 84K tok/s).
    std::array<cudaEvent_t, 2> take_timing_pair();

    // Adds the durations of the lane's calls whose end has been reached to its device prefill time, and those of its image
    // encodes to its vision time, and returns their events to the pool; `all`: every one (the caller synchronized the stream).
    void settle_prefill_events(Lane& lane, bool all);

    // A released lane's pairs go back unread (re-recording an event is allowed while its last record is pending).
    void drop_prefill_events(Lane& lane) noexcept {
        for (auto* events : {&lane.prefill_events, &lane.vision_events}) {
            for (const std::array<cudaEvent_t, 2>& pair : *events) {
                try {
                    timing_events_.push_back(pair[0]);
                    timing_events_.push_back(pair[1]);
                } catch (...) {}
            }
            events->clear();
        }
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
    static std::uint32_t wave_unit(std::uint64_t processed, std::uint32_t remaining);
    [[nodiscard]] std::uint32_t prefill_unit(const Lane& lane) const;

    // The prefilling lane of `sequence` (its prompt not done, not replaying), or null.
    [[nodiscard]] const Lane* prefilling(SequenceHandle sequence) const noexcept {
        if (!valid(sequence)) { return nullptr; }
        const Lane& lane = lanes_[ContractAccess::lane(sequence)];
        return lane.processed < lane.prompt_tokens && !lane.replay ? &lane : nullptr;
    }

    // Program::prefill_may_complete.
    [[nodiscard]] bool prefill_may_complete(SequenceHandle sequence) const {
        const Lane* lane = prefilling(sequence);
        return lane != nullptr && lane->processed + prefill_unit(*lane) == lane->prompt_tokens;
    }
    // Program::prefill_joins.
    [[nodiscard]] bool prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const;

    // A provider's rows rows[r] as its rows r: a prefill group's sampling lanes (their positions in the group).
    class RowSubset final : public runtime::TokenMaskProvider {
    public:
        RowSubset(runtime::TokenMaskProvider& base, std::span<const std::uint32_t> rows) noexcept : base_(base), rows_(rows) {}
        [[nodiscard]] bool constrained(std::size_t row) const noexcept override { return base_.constrained(rows_[row]); }
        [[nodiscard]] runtime::ReasoningBan reasoning_ban(std::size_t row) const noexcept override {
            return base_.reasoning_ban(rows_[row]);
        }
        runtime::MaskFill fill(std::size_t row, std::span<const TokenId> drafts, std::span<const std::uint8_t> parents,
                               std::span<std::uint32_t> words, std::span<const std::uint32_t*> held) override {
            return base_.fill(rows_[row], drafts, parents, words, held);
        }
        void uploaded(std::size_t row, std::size_t bytes) noexcept override { base_.uploaded(rows_[row], bytes); }

    private:
        runtime::TokenMaskProvider& base_;
        std::span<const std::uint32_t> rows_;
    };

    // Program::advance_prefill_group: each lane's unit as advance_prefill runs it, the lanes' columns in the call's
    // order, the head over the completing lanes' last columns at once (Forward::head_rows) and one sample of them.
    PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle> sequences, runtime::TokenMaskProvider* masks);

    PrefillProgress advance_prefill(SequenceHandle sequence, runtime::TokenMaskProvider* masks);

    PendingBatch decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                        runtime::TokenMaskProvider* masks);

    runtime::ExecutionTiming append_forced(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens,
                                           std::uint32_t stride);

    CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions);

    DiscardResult discard(PendingBatch&& pending) noexcept;

    FinishResult finish(SequenceHandle sequence) noexcept;

    AbortResult abort(SequenceHandle sequence) noexcept;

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

    bool recover(runtime::RecoveryCause cause) noexcept {
        struct Steps {
            ProgramImpl& p;
            void open_gates() {} // no round of this family waits for the host behind a gate
            bool needs_refill(runtime::RecoveryCause) const { return false; } // every weight stays resident
            void forget_loans() {}
            bool wait() { return cudaStreamSynchronize(p.device_.stream) == cudaSuccess; }
            void release_requests(runtime::RecoveryCause) { p.release_all(); }
            void forget_rounds() {} // release_all's
            bool reset_services() { return true; }
            bool rebuild_stores(runtime::RecoveryCause why, bool) {
                CUDA_CHECK(cudaStreamSynchronize(p.device_.stream)); // what the releases enqueued
                if (why == runtime::RecoveryCause::MemoryShortage && p.prefix_) { p.ledger_.rebuild(*p.prefix_); }
                return true;
            }
        };
        return runtime::recover_program(Steps{*this}, cause);
    }

    [[nodiscard]] bool context_blocks(SequenceHandle sequence) const noexcept {
        return binding_.has_value() && valid(sequence) && *binding_ == ContractAccess::lane(sequence);
    }

    // ---------------------------------------------------------------- scoring
    ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options);
    void expect_score(const PreparedPrompt& window, std::uint32_t first_target, const ScoreOptions& options,
                      const PreparedPrompt* next, std::uint32_t next_first, const ScoreOptions* next_options);
    // How a window's beginning compares with another's; without a value where it takes none.
    [[nodiscard]] std::optional<ScoreWindow> score_window(const PreparedPromptData& prompt, std::uint32_t first_target,
                                                          const ScoreOptions& options) const;
    // Lane 0's convolution rings and windows to the kept copy, or back.
    void copy_score_state(bool save);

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

    [[nodiscard]] MemoryUsage memory_usage() const noexcept;

    [[nodiscard]] MemorySummary memory_summary() const noexcept;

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
            inkling2::testing::record_known_captures(prefix_ ? prefix_->known_captures() - tool_holds_.known(*prefix_) : 0U);
        }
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
    std::uint32_t decide_gates(std::span<const std::uint32_t> lanes);
    // A probe that read a non-finite hidden state (the prompt's own activations): the request runs stock and its
    // decision reports the score as it is (a null in the request log).
    void warn_gate_score() const {
        report(DiagnosticLevel::Warning,
               "Inkling 2: --dynamic-ablation read a non-finite gate score; the request runs on the stock model");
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
                                                   const std::vector<PromptImage>* images) const;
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
    [[nodiscard]] std::uint32_t restart_cut(std::uint32_t index);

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
    [[nodiscard]] bool bind_cut_source(std::uint32_t index);
    static GenerationTimings timings(const Lane& lane) {
        GenerationTimings out;
        // The prompt calls' device time (settle_prefill_events); host time only for a request with none timed (one
        // resumed past its prompt, whose first binding's time the ResumeState kept).
        const std::uint64_t prefill_ns = lane.prefill_device_ns != 0 ? lane.prefill_device_ns : lane.prefill_ns;
        out.vision_seconds       = static_cast<double>(lane.vision_device_ns) * 1e-9;
        out.prefill_seconds      = static_cast<double>(prefill_ns - std::min(prefill_ns, lane.vision_device_ns)) * 1e-9;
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
    void upload(const CallPlan& call, bool map = true);

    // ---------------------------------------------------------------- KV pages
    // The full visits' pages (core/paged_kv_cache.h), one pool the lanes share: a lane reserves the pages of its next unit
    // (a binding its first, reserve_units each one after) and maps its leading pages from that reservation as its calls
    // first write a position in them; its block-table row names the scratch page past them (a row past a lane's frontier
    // is never read). The row's publications are ordered on the compute stream ahead of the call that reads them.
    [[nodiscard]] std::uint32_t lane_pages() const noexcept { return tables_->logical_page_capacity(); }

    // Reserves `pages` beyond the path's blocks for a lane that holds none (a binding, whose make_room left them free;
    // lane 0's whole context for a scoring window).
    void reserve_pages(std::uint32_t lane, std::uint32_t pages);

    // Grows a lane's reservation so its mapped and reserved pages cover positions [0, end): from free pages, or from
    // what the cache can give up. False when the other lanes hold the rest (`missing`: the pages short).
    // `reclaim`: evict cached blocks for the pages first (make_room); false takes only the pages free now.
    [[nodiscard]] bool grow_lane(std::uint32_t lane, std::uint64_t end, std::uint32_t& missing, bool reclaim = true);

public:
    // Each unit's lane takes the pages its next call writes: a prompt chunk, a replay call, a decode round (a DSpark
    // round's block rows) or forced tokens and the round after them.
    runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units,
                                               runtime::ReserveMode mode = runtime::ReserveMode::Reclaim);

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
    void map_lane_pages(std::uint32_t lane, std::int32_t end);

    // Returns a lane's pages and reservation to the pool, after any capture still reading one of them (a tap's tail).
    // Its row keeps naming the pages until its next binding's calls publish theirs: only a lane's own calls read its row,
    // and the compute stream runs its last call before any writer of a page it held.
    void release_pages(std::uint32_t lane) noexcept;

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
                                                                  const StartupObserver& observer);

    // The periodic save: only when the Host tier was written since the last one. Copies land first (the save reads
    // the slabs; lanes mapping a path do not matter).
    std::optional<runtime::prefix_cache::PersistResult> save_prefix_cache_now(const CancellationView& abandoned);

    // After every lane is released (shutdown_cleanup): copies land, then the save reads the slabs.
    void save_prefix_cache_for_shutdown() noexcept;

    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> prefix_shutdown_save() const {
        return ledger_.shutdown_save();
    }

    [[nodiscard]] std::uint64_t prefix_epoch() const noexcept { return prefix_ ? prefix_->index().hold_revision() : 0U; }

    // The snapshot each queued request would resume from now, in queue order (paused requests first): a paused one's
    // deepest state of its ledger up to its frontier, as its resume binds it (its pause's endpoint while cached), a fresh
    // one's as its admission chooses.
    void hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes);
    [[nodiscard]] bool holds_stale() const noexcept { return prefix_ && tool_holds_.stale(*prefix_); }
    void hold_continuation(std::chrono::steady_clock::time_point deadline) noexcept {
        if (prefix_) { tool_holds_.place(*prefix_, deadline); }
    }
    bool prefix_poll_storage() { return prefix_ && prefix_->poll_ssd(); }
    [[nodiscard]] bool prefix_ssd_wait() const noexcept { return prefix_ssd_wait_; }
    [[nodiscard]] bool prefix_storage_due() const noexcept { return prefix_ && prefix_->ssd_due(); }
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> prefix_storage_retry_at() const noexcept {
        return prefix_ ? prefix_->ssd_retry_at() : std::nullopt;
    }

    // The Engine can supply its maintenance waker before or after startup.
    void set_maintenance_waker(std::function<void()> waker) {
        const std::lock_guard<std::mutex> lock(waker_mutex_);
        if (ram_) { ram_->set_waker(waker); }
        if (prefix_ && prefix_->ssd() != nullptr) {
            prefix_->ssd()->set_report([this](DiagnosticLevel level, const std::string& line) { report(level, line.c_str()); });
        }
        waker_ = std::move(waker);
    }

    void start_ram_resize(std::uint64_t reserve_bytes, bool trim_host_tier) {
        if (!prefix_) { return; }
        ram_ = std::make_unique<runtime::paged_prefix::HostPressure>(
            runtime::paged_prefix::HostTierOps::of(prefix_.get()), device_.device, reserve_bytes, trim_host_tier, o_.diagnostics);
        const std::lock_guard<std::mutex> lock(waker_mutex_);
        if (waker_) { ram_->set_waker(waker_); }
    }
    void maintain_ram(bool idle) {
        if (ram_) { ram_->maintain(idle); }
    }

    void report(DiagnosticLevel level, const char* text) const noexcept {
        if (!o_.diagnostics.callback) { return; }
        try {
            o_.diagnostics.callback(Diagnostic{.level = level, .message = text});
        } catch (...) {}
    }

    [[nodiscard]] HybridPrefixCacheStats prefix_stats() const noexcept;

private:

    // A call of lanes whose image a restore is still writing, or a capture still reading, runs after it (the compute
    // stream waits: the call writes the image's rings).
    void order_after_cache(const CallPlan& call);

    // The positions an image captured after a call ending at `end` serves (state_image's rings: the conv rings hold 32
    // positions, of which a frontier reads its 3 before; the drafter's Markov ring 16, of which it reads 1).
    // DFlash2's rings hold exactly the window: a capture past the tap would lose the tap's oldest keys, so none.
    [[nodiscard]] std::uint32_t capture_reach() const noexcept { return drafter_ ? 15U : dflash2_ ? 0U : 29U; }

    // After a prompt (or replay) call: the lane's full blocks the call completed are published, then each tap the call
    // reached is captured. Shared keys hold prompt-computed state only (a resumed request's output equals a cold one's);
    // a replay's decode-route blocks take the ledger's (ledger_keys).
    void publish_prefill(std::uint32_t idx);

    // The lane's full blocks below `end` not yet on its path, each keyed by its block hash (the cache takes the lane's
    // page unless an identical block is mapped elsewhere). bf16p: a row with no packed form fails the request, and
    // nothing it reached is published (reuse goes off).
    void publish_blocks(std::uint32_t idx, std::uint32_t end);

    // `resume_point`: a pause's endpoint, admitted over any retained snapshot that is not pinned (its claim only admits
    // it; a refused capture makes the resume replay).
    void capture_tap(std::uint32_t idx, std::uint32_t F, runtime::prefix_cache::SnapshotKind kind, bool resume_point = false);

    // The lane's cache references at its release: its path's pins, and (a request whose logits went non-finite) what it
    // published withdrawn (hybrid-prefix-cache-spec §7.8). A failure empties the cache.
    void release_prefix(std::uint32_t idx, bool pausing = false) noexcept;

    // A cache whose bookkeeping failed is rebuilt empty once the last lane that maps it is released.
    void clear_failed_prefix() noexcept {
        if (!prefix_ || ledger_.usable() ||
            std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.bound; })) {
            return;
        }
        ledger_.rebuild(*prefix_);
    }

    // The Forward over the uploaded call, its head over columns [head_first, head_first + head_columns); `after_embed`
    // (a prompt chunk's images) runs between the embedding and the first visit.
    void run_forward(std::int32_t head_first, std::int32_t head_columns, const std::function<void()>& after_embed = {});

    // A prompt's images: inside the prompt, in order, apart, each within the tower's budget (the frontend made them so).
    void check_images(const std::vector<PromptImage>& images, std::uint32_t tokens) const;

    // The image rows of a prompt chunk [first, first + count) over its embedding columns (after the embedding norm,
    // as the reference scatters them; the chunk's first column `column` of the call): each overlapping image encoded,
    // unless encoded_images_ still has its rows (an image across chunks encodes once), and its overlapping rows copied.
    // `timed`: the lane whose timed call it is; its vision time takes the encodes.
    void overlay_images(const std::shared_ptr<const std::vector<PromptImage>>& images, std::uint32_t first,
                        std::uint32_t count, std::uint32_t column = 0, Lane* timed = nullptr);
    using ImageRuns = EncodedRuns<PromptImage>;
    struct ImageEncoder; // what encoded_images_ takes of the tower
    [[nodiscard]] static std::vector<ImageRuns::Slice> image_slices(const std::vector<PromptImage>& images, std::uint32_t first,
                                                                    std::uint32_t count);
    // An image's encode takes the stream every lane's rounds run on. While another lane writes, the images of a lane's next
    // prompt call of `count` tokens are therefore encoded ahead of it, a step a unit. True: a step was enqueued, the unit's
    // whole work; false: the call may run.
    [[nodiscard]] bool encode_ahead(std::uint32_t index, std::uint32_t count);
    // The progress of a lane whose unit was such a step.
    [[nodiscard]] static PrefillProgress encoding_progress(const Lane& lane);

    // The lossless route's call (lossless-route.md §3a): one lane's columns through LosslessForward's cache form, which
    // continues the lane's state (its conv rings, window rings and pages) and leaves the call's in it; with `head`,
    // the last column's logits (row 0 of lossless_->logits()).
    void run_lossless(std::uint32_t index, const CallPlan& call, bool head);

    // A decode round on the lossless route: each row's lane runs its pending inputs (its last token and any forced
    // ones) as one call, a lane at a time (the route's calls are eager), and the rows' logits are gathered in the
    // Engine's order for one sample.
    PendingBatch decode_lossless(std::span<const SequenceHandle> sequences, runtime::TokenMaskProvider* masks,
                                 Clock::time_point start);

    // Where a decode or verify call's DFlash2 context goes: every column its own row (a uniform plain round), the
    // caller's (a plain round's lanes of several columns), or the round's commit (a verify call: committed columns only).
    enum class DraftContext : std::uint8_t { Columns, Caller, Commit };

    // A decode or verify call: the Forward with the head over every column, then its columns' context
    // rows: DSpark's every column (a rejected verify column's rows are overwritten before anything reads them), DFlash2's as `context`.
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

    // Every sampled row draws by Gumbel noise, which its drafts share.
    [[nodiscard]] bool draws_by_noise(const ResolvedSamplingParameters& s) const noexcept {
        return o_.lossless || s.temperature > 0.0F;
    }

    // The selector draw of a DFlash2 round's row (DFlash2Drafter::stage): a sampled row's temperature, seed and cuts, its
    // drafts coupled with its verify columns' draws by their Gumbel noise. For a row that samples the whole vocabulary
    // 2026-11-26: 3.14 -> 3.48 tokens a round at 7 drafts on the real test's prompts; served, one request, 323.8 -> 341.3
    // tok/s. A row with top-k, top-p or min-p draws its token as the Gumbel-max of its support, whose noise its drafts
    // share the same way. (Such a row's drafts coupled by the inverse CDF's uniform accepted less than greedy ones, 3.33
    // against 3.49 tokens a round: a rank is shared only up to the smaller of the two laws' probabilities.)
    [[nodiscard]] ops::SamplingConfig dflash2_draw(const Lane& lane) const noexcept {
        ops::SamplingConfig draw;
        draw.temperature                    = 0.0F;
        const ResolvedSamplingParameters& s = lane.options.sampling;
        const bool whole                    = samples_full_vocabulary(s);
        if (s.temperature > 0.0F && (whole || draws_by_noise(s))) {
            draw.temperature     = s.temperature;
            draw.seed            = s.seed;
            draw.full_vocabulary = whole;
            draw.gumbel_max      = !whole;
            draw.top_k           = s.top_k;
            draw.top_p           = s.top_p;
            draw.min_p           = s.min_p;
        }
        return draw;
    }

    // A round drafts when one row decodes with its one pending input, the drafter has its context (F >= 1), the
    // position after the anchor fits the context: verification samples each column as plain decoding would, a penalised row's
    // columns under the counts of the drafts before them (penalize_columns). A reasoning ban is fine (every column samples under it, and the round ends at the first close
    // it draws), and so is a grammar (each column samples under the mask of its position after the drafts before it,
    // constrained-decoding.md §8.1).
    // N-gram copies take the same rounds (with or without a drafter).
    [[nodiscard]] bool dspark_round(std::span<const SequenceHandle> sequences) const {
        if ((!drafting() && copy_window() == 0) || sequences.size() != 1) { return false; }
        const Lane& lane = lanes_[lane_of(sequences[0])];
        // A token-constrained row decodes plainly: its steps' records come from its one column a round.
        return !lane.constraint && lane.processed != 0 && lane.tokens.size() == lane.processed + 1U &&
               lane.processed + 1U < o_.max_context;
    }

    PendingBatch decode_dspark(SequenceHandle sequence, std::uint32_t remaining, runtime::TokenMaskProvider* masks,
                               Clock::time_point start);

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
    // its match bucket's acceptance per position (each lane's, learned from its copies and the offers not taken), against the drafter's measured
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
    [[nodiscard]] double copy_estimate(const OneRowCost& cost, std::uint32_t processed, std::size_t w) const noexcept;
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
    std::int32_t copy_choice(const Lane& lane, int bucket, std::size_t available);

    // A one-row round's copy: the lane's history indexed, its longest earlier match's continuation (at most the window,
    // the context's room past the anchor and the budget less the bonus) and the drafts the policy takes of it, into
    // copy_drafts_ (0: none; copy_available_ says whether a match was found).
    std::int32_t propose_copy(std::uint32_t index, std::uint32_t remaining);

    // A one-row drafter chain round with copies or DFlash2 trees on: its time (overall, at its verify width, and its draft
    // part) and its tokens, the lane's and the process's (where a copy was available too).
    void observe_drafter_round(Lane& lane, std::int32_t columns, std::int32_t tokens, std::uint64_t draft_ns,
                               std::uint64_t ns);

    // A copy round (propose_copy took copy_count_ drafts): one verify call of the pending input and the drafts at
    // F .. F + e, every column sampled as decoding would; no draft step (DSpark's context rows are the call's, DFlash2's
    // the commit's).
    PendingBatch decode_copy(SequenceHandle sequence, runtime::TokenMaskProvider* masks, Clock::time_point start);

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
    void build_tree_rings();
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
    void sync_shadows(std::uint32_t index, std::int32_t count, std::int32_t F, std::int32_t end);

    // A side path's state into its row's lane after a tree round at frontier F that verified `width` columns a path:
    // shadow `shadow`'s rows of the committed positions F .. end - 1 in every ring (DSpark's too), and its pages over the
    // lane's (rows past `end` in them are rejected columns' either way).
    void promote_shadow(std::uint32_t index, std::int32_t shadow, std::int32_t F, std::int32_t end, std::int32_t width);

    // A tree round's time (ms) of `columns` verified columns (paths x width; a DFlash2 tree's with its draft): measured,
    // else interpolated between measured column counts, else extrapolated from the nearest measured one, else the
    // chain round of `width` columns (the copy's, or DFlash2's) and the rest at a verified column's slope.
    [[nodiscard]] double tree_estimate(const OneRowCost& cost, std::uint32_t processed, std::size_t columns, bool neural,
                                       std::int32_t width) const noexcept;
    // A DFlash2 chain round of `width` verify columns, its draft included: measured, else the drafter rounds' mean.
    [[nodiscard]] double drafter_round_estimate(const OneRowCost& cost, std::uint32_t processed, std::size_t width) const noexcept {
        return width < kCopyCostColumns && cost.drafter_n[width] != 0 ? cost.drafter_ms[width]
                                                                      : drafter_estimate(cost, processed);
    }

    // The round's n-gram tree (empty: none, or the copy alone expects more): the copy (copy_drafts_, the main chain) and
    // the lane history's other sources, best first, at most the copy deep (and a draft fewer than the row's budget, and a
    // path of kCopyStride columns); of the trees of 2 .. 1 + shadows_ paths, the one with the most expected tokens per
    // estimated round time, where it beats the copy alone (or the offer is a probe and it does not).
    [[nodiscard]] runtime::speculative::NgramTree ngram_tree_for(std::uint32_t index, std::uint32_t remaining);

    // A DFlash2 round's tree over the k drafts its chain would verify (k + 1 columns a path): its paths (1 + shadows_)
    // and columns (at most --draft-tree-nodes, and the main chain and a full-depth branch a side path). Taken where the
    // lane's learned gain over the tree's estimated time beats the chain's tokens over its time by kCopyMargin, the other
    // way on a probe (TreeProbes). {0, 0}: the chain.
    struct NeuralTreeShape {
        std::int32_t paths = 0, nodes = 0;
    };
    NeuralTreeShape neural_tree_choice(Lane& lane, std::int32_t k);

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
                             const TreeRound& round, runtime::TokenMaskProvider* masks, Clock::time_point start);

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
    // The same of a round's time, of which a stall counts for little (round_times.h). `expected`: an estimate for the first.
    static void rate_ms(double& value, double ms, std::uint64_t samples, double expected = 0.0) noexcept {
        rate(value, runtime::speculative::round_time(ms, samples <= 1 ? expected : value, samples <= 1), samples);
    }

    // A row that rides a round of several drafting rows with no drafts of its own: penalised (its counts take every
    // draw, so it verifies only its pending input, which samples as a plain round's) where the drafts are dealt
    // (draft_tokens_auto, or copies alone); its own drafting stays off (PF-06). Set by rows_eligible.
    [[nodiscard]] bool rider(const Lane& lane) const noexcept {
        return lane.penalties && (o_.draft_tokens_auto || !drafting());
    }
    // Whether every row could draft (or copy, with copies on), or ride (rider) beside one that does: its one pending
    // input (no forced tokens), its drafter context (F >= 1), a whole block of positions left in the context, no token
    // constraint. A grammar and a reasoning ban are fine, as in a one-row round.
    [[nodiscard]] bool rows_eligible(std::span<const SequenceHandle> sequences,
                                     std::span<const runtime::RoundBudget> budgets) const;

    struct RowCopy {
        std::int32_t count = 0; // drafts copied, 0: none
        int bucket         = -1;
        std::array<TokenId, ops::inkling2::kMarkovSteps> tokens{};
    };
    // N-gram copies in a round of several rows: each row's copy of its longest earlier match, at most a row's group of
    // kDSparkBlock columns less its input (as many as a drafter's block), its context's room and its budget less the
    // bonus, into row_copies_ (in the Engine's row order; count 0: none). Whether any row has one.
    bool propose_row_copies(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets);

    // A round of several rows drafts (or copies) when they are eligible and their batch size's measured rates favour
    // it. With copies and no drafter, a round in which no row has a copy is plain.
    [[nodiscard]] bool dspark_rows_round(std::span<const SequenceHandle> sequences,
                                         std::span<const runtime::RoundBudget> budgets);

    // A batch size's Debug report every kRowsReport drafted rounds: the widths chosen, the rounds the rates left plain,
    // the cost line and both rates, and the graphs captured and evicted so far.
    void report_rows(std::size_t rows, std::size_t bucket, RowsCost& cost);

    // The verify call's device time at width k for rows of `cost`: measured, else interpolated between measured widths
    // (the plain round is width 0), else extrapolated by the last measured slope or the prior. An unmeasured plain
    // round is the narrowest measured width less the prior's cost; with nothing measured the times are in plain rounds.
    [[nodiscard]] static double verify_estimate(const RowsCost& cost, std::int32_t k) noexcept;

    // A round of several rows (rows_eligible): their drafts, the round's width and one verify call. Empty when the
    // width verifies no draft (the caller decodes plainly; the drafts are spent).
    std::optional<PendingBatch> decode_dspark_rows(std::span<const SequenceHandle> sequences,
                                                   std::span<const runtime::RoundBudget> budgets,
                                                   runtime::TokenMaskProvider* masks, Clock::time_point start);

    // The captured drafts of `rows` rows and `steps` steps (a round of several rows), the most recently used
    // kRowsGraphs of them kept.
    DecodeGraphExecutable& rows_draft_graph(std::int32_t rows, std::int32_t steps, std::int32_t launch = 0);

    // The captured forward of a verify call of `rows` rows of `width` columns each (its call plan uploaded before the
    // launch; the sample follows it, eagerly, so a constrained row's masks can be filled meanwhile). Its topology
    // depends on those counts only: which lanes the rows are, their tokens and positions are device data (each lane's
    // columns stay one attention group, below the conv ring's and window's wide paths, so no launch names a lane).
    DecodeGraphExecutable& rows_verify_graph(std::int32_t rows, std::int32_t width) {
        const std::uint64_t key = (1ULL << 63) | (1ULL << 61) | kForwardOnlyGraph |
                                  static_cast<std::uint64_t>(rows) << 8 | static_cast<std::uint32_t>(width);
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
    // `launch`: the full-layer launch width (0: the whole launch, the startup graphs); another width another graph.
    DecodeGraphExecutable& draft_graph(std::int32_t steps, std::int32_t launch = 0);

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
    DecodeGraphExecutable& verify_graph(std::uint32_t lane, std::int32_t columns, bool sample = true);

    // A request's DSpark rounds at its end (Debug): their counts and the mean device time of a round's parts.
    void report_rounds(const Lane& lane) const noexcept;

    // A lane's speculative counters and statistics for the Engine.
    // Copy rounds count among the rounds, drafts and accepted positions, and apart as the n-gram counters.
    void speculative_of(const Lane& lane, CommitRowResult& row) const;

    // Samples one token a row from the logits rows `logit_rows` (each row's lane `lanes[row]`), into
    // sampled_tokens_ and failures_ (synchronous).
    void sample(std::span<const SequenceHandle> rows, std::span<const std::uint32_t> lanes, std::span<const std::int32_t> logit_rows,
                std::int32_t purpose, runtime::TokenMaskProvider* masks) {
        enqueue_sample(lanes, logit_rows, purpose, masks);
        if (purpose == ops::kSamplePurposePrefill) { // while the device computes the prompts' last call and draws
            for (const std::uint32_t lane : lanes) { index_copies(lane, lanes_[lane].processed); }
        }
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
        if (!within_plan(slot + drafts.size() + 1 <= static_cast<std::size_t>(mask_slots(o_)))) {
            throw PlanExceeded("Inkling 2: a constrained round needs more mask slots than it has");
        }
        auto* host = static_cast<std::uint32_t*>(host_masks_->data()) + slot * words;
        const std::span<std::uint32_t> span(host, (drafts.size() + 1) * words);
        mask_dead_[row] = masks.fill(row, drafts, {}, span, {}).dead; // every position written (no fixed masks)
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
    std::shared_ptr<const ConstraintPlan> compile_constraint(const TokenConstraint& constraint);

    // The staged rows' descriptors, a constrained lane's sets (once a request) and the observe lists, uploaded before
    // the sample (stage_sample's last step). A row samples output step (its generated tokens).
    void stage_constraints(std::span<const std::uint32_t> lanes);

    // The staged rows' constraint on `logits` (the sample's operand, rows in staged order), before the sampler reads it:
    // a capturing row's logits copied out first, then each constrained column masked to its step's tokens and its
    // records written (ops::constrain_logits). Never inside a captured graph (a constrained round samples eagerly).
    void constrain_staged(float* logits, std::size_t rows);

    // After the call's synchronize: each constrained row's draw (its step's restricted distribution, mass, observed
    // log-probabilities and captured row) as its lane's round draw, committed with its token.
    void take_constraint_draws(std::size_t rows);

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
        if (!within_plan(lanes.size() <= static_cast<std::size_t>(kMaxSampleRows))) { throw PlanExceeded("Inkling 2: too many sample rows"); }
        const bool verify = mask_row_zero || !providers.empty();
        staged_masks_     = 0;
        // A verify call of one penalised row: its columns' logits take the penalties before the draw (penalize_columns).
        staged_penalties_ = mask_row_zero && lanes_[lanes[0]].penalties;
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
            // Gumbel-max draws, whose noise a drafter's drafts share (dflash2_draw; the lossless route: lossless-route.md
            // §3a).
            config.gumbel_max        = draws_by_noise(s);
            config.full_vocabulary   = samples_full_vocabulary(s);
            config.token_counts      = lane.penalties ? lane_counts(lanes[row]) : nullptr;
            if (staged_penalties_) {
                config.presence_penalty = config.frequency_penalty = 0.0F;
                config.token_counts                                = nullptr;
            }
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
        const PinnedUpload draws[] = {{configs_.p, host_configs_, sizeof(ops::SamplingConfig) * lanes.size()},
                                      {positions_.p, host_positions_, 4 * lanes.size()}};
        upload_pinned_group(draws, device_.stream);
        // A verify call's columns are drafting rows', and a token-constrained row never drafts (dspark_round,
        // dspark_rows_round).
        if (verify) {
            staged_constraint_ = false;
        } else {
            stage_constraints(lanes);
        }
        (void)logit_rows;
    }

    // Whether the staged rows' draw is in the round's own graph.
    [[nodiscard]] bool draws_in_graph() const noexcept { return staged_masks_ == 0 && !staged_constraint_ && !staged_penalties_; }

    // The staged verify call's columns under its row's penalties: `inputs` are the row's last token and its drafts, one a column, and a
    // column counts the row's committed tokens and the drafts before it, as plain decoding would there. Between the forward and
    // the sample; does nothing for a row without penalties.
    void penalize_columns(std::uint32_t index, std::span<const TokenId> inputs);
    // The tokens a verify call's row keeps, its first `kept` draws, into its counts (sample() counts a plain round's itself).
    void count_kept(std::uint32_t index, std::int32_t kept);

    // The last call's logits rows: the Forward's, or LosslessForward's on the lossless route.
    [[nodiscard]] const float* call_logits() const noexcept {
        return lossless_ ? lossless_->logits() : forward_.buffers().logits;
    }

    // The sample of rows whose logits are rows `logit_rows` of `logits` (null: the call's, call_logits()): one per row,
    // gathered when the rows are not the leading rows in order.
    void launch_sample(std::size_t rows, std::span<const std::int32_t> logit_rows, std::int32_t purpose,
                       const float* logits = nullptr);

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
    void check_moe_error();

    // `verify`: a DSpark verify call, whose rows with no packed form fail the request only at accepted positions
    // (decode_dspark decides once the accepted prefix is known).
    void finish_sample(std::size_t rows, bool verify = false);
    // Waits for the compute stream; with bf16p K and V unpackable_seen_ then holds the lanes' words.
    void synchronize_seen();

    // A uniform decode round (every lane one input) as the graph of its (lanes, columns), captured on first use; the
    // call plan, configs and positions are uploaded before the launch.
    // `device_ms`: the round's forward and sample timed on the device (round_events_ 2 and 3), read after its sync.
    void decode_graph(std::int32_t lanes, std::int32_t columns, std::span<const std::uint32_t> rows,
                      std::span<const std::int32_t> logit_rows, runtime::TokenMaskProvider* masks,
                      float* device_ms = nullptr);

    // The graph of a uniform decode call over `lanes` lanes with `columns` of them active (its rows the call's columns
    // in order). Its topology depends on those two counts only: tokens, lanes, positions, configs and the state are
    // device data the launch reads.
    // `sample` false: the forward alone (a constrained round samples after its masks, captured at its first use).
    std::map<std::uint64_t, DecodeGraphExecutable>::iterator capture_decode(std::int32_t lanes, std::int32_t columns,
                                                                            bool sample = true);

    // Instantiates and uploads a graph, adding the device memory the two took (free memory before and after, in the
    // driver's granularity) to the measured total (MemorySummary::cuda_graph_measured_bytes, beside the plan's
    // allowance, ProgramDevicePlan::graphs). The upload is the one its first launch would make.
    void instantiate_graph(DecodeGraphExecutable& exec, const DecodeGraphDefinition& definition, std::uint64_t key);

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
    void capture_round_graphs();

    // Every uniform decode call's graph, at startup (design §8): (lanes, columns) for 1 <= columns <= lanes <= the
    // concurrency. A placeholder call fixes the Forward's widths for each capture; nothing runs.
    void capture_decode_graphs();

    // On the compute stream: the call's forward may still be running (the readout precedes the sample, which a token
    // constraint's mask would change).
    PromptReadout readout(const Lane& lane, std::int32_t column);

    // The device readout (candidates RX-61): the prompt readouts of the call's rows are computed on the stream ahead of
    // the sample and their packed records copied at the sample's own wait. The lossless route keeps the host readout
    // (above), and so does every Program while testing::host_prompt_readout() is set (read at each prefill that
    // completes a prompt).
    [[nodiscard]] bool device_readout() const;
    // Enqueues the readouts of the lanes whose requests name tokens, column r of the call's logits for lanes[r]; nothing
    // for a call whose lanes name none.
    void enqueue_readouts(std::span<const std::uint32_t> lanes);
    // The readout of `lane`'s column once the sample has synchronized the stream.
    [[nodiscard]] PromptReadout take_readout(const Lane& lane, std::size_t column) const;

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
    ImageRuns encoded_images_;            // which image the tower holds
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
    std::unique_ptr<runtime::paged_prefix::HostPressure> ram_;
    std::mutex waker_mutex_;
    std::function<void()> waker_;
    std::int32_t vocab_ = 0;
    std::vector<Lane> lanes_;
    DeviceBuffer images_, counts_, configs_, positions_, sampled_, gathered_;
    DeviceBuffer column_penalties_; // penalize_columns: ops::TokenPenalty and I32 inputs a verify column
    bool staged_penalties_ = false;
    DeviceBuffer capture_stage_; // ProgramDevicePlan::capture_stage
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
    std::unique_ptr<runtime::paged_prefix::PrefixCache> prefix_;
    std::uint64_t capture_ids_ = 0;
    bool prefix_ssd_wait_      = false; // a quote is reading its source from the SSD tier (hybrid_source_pending)
    // Withdrawals, a failed cache's rebuild (clear_failed_prefix) and --prefix-cache-file (attach_prefix_cache_file).
    runtime::paged_prefix::CacheLedger ledger_;
    runtime::prefix_cache::ToolHolds tool_holds_;
    // bf16p: device [kMaximumConcurrency], each lane's lowest appended position with no packed form, and its last
    // reading.
    static constexpr std::uint32_t kNoPosition = 0xFFFFFFFFU;
    DeviceBuffer unpackable_;
    DeviceBuffer window_codes_, window_side_; // quantized windows: [lanes][planes][kWindowRows][bytes] (StateView)
    DeviceBuffer score_ids_; // ScoreOptions::argmax_only: a head slice's top token ids
    // Scoring's two tiles of logits rows in pinned memory (51 MB) and the threads that work on them, from the first scored window on.
    std::unique_ptr<PinnedHostBuffer> score_tiles_;
    std::unique_ptr<ScoreRows> score_rows_;
    // What a scoring window leaves for the next one: lane 0's KV pages, and a copy of its state on the host. `score_plan_` is
    // expect_score's answer for the next causal_score.
    std::optional<ScoreBeginning> score_beginning_;
    std::optional<ScoreBeginning::Plan> score_plan_;
    std::optional<PinnedHostBuffer> score_state_;
    std::uint32_t* host_unpackable_ = nullptr; // unpackable_ on its way to unpackable_seen_ (synchronize_seen)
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
    std::optional<std::uint32_t> binding_;
    std::optional<ResumeState> pause_;   // a pause the Engine has not polled yet (start_pause)
    GenerationTimings pause_timings_;    // its request's times and drafting so far
    SpeculativeStats pause_speculative_;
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
} // namespace infernix::models::inkling2
