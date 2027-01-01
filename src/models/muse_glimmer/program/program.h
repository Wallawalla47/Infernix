#pragma once

// Muse Glimmer 1.5's Program: one to eight lanes over a shared page pool and per-lane rings (state.h), one prompt call or
// one compact decode batch at a time, DFlash2 rounds, pause with Replay, and the shared paged prefix cache.
//
// Every decode and verification shape is captured (graphs). A round of a fixed number of drafts is one upload of device words and one
// wait: the drafts go from the drafter to the verification call on the device, and the sampled columns are compared with them on the
// host. A round that chooses waits for the drafter's candidates too, and verifies a tree of them a lane (trees.cpp). The target writes
// its keys in place, so a rejected column needs no rollback: its rows are written again.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/vram_budget.h"
#include "infernix/ops/readout_logits.h"
#include "infernix/ops/rg16_linear.h"
#include "infernix/ops/token_constraint.h"
#include "infernix/types.h"
#include "models/ablate/turns.h"
#include "models/muse_glimmer/execution/text_kernels.h"
#include "models/muse_glimmer/execution/trunk.h"
#include "models/muse_glimmer/frontend/frontend.h"
#include "models/muse_glimmer/program/state.h"
#include "models/muse_glimmer/program/prompt_group.h"
#include "models/muse_glimmer/program/transactions.h"
#include "runtime/contract/program_features.h"
#include "runtime/expert_offload/prefix_pressure.h"
#include "runtime/prefix_cache/paged_cache.h"
#include "runtime/speculative/ngram_proposer.h"

#include <algorithm>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::muse_glimmer {

class DFlash2Drafter;
class VisionTower;

struct ProgramSpec {
    std::uint32_t lanes = 1, context = 0, chunk = 0;
    std::uint32_t shared_chunk = 0; // a prompt call's columns while other lanes are active; 0: chunk
    std::uint32_t drafts = 0; // the most positions of the drafter's block a round verifies; 0: no drafter
    bool snapshots       = false; // the prefix cache takes snapshots of the lanes
    bool replies         = false; // it keeps the state after a reply and at a pause too (Program::capture_reply)
    bool adaptive        = false; // each round chooses what it verifies (draft_policy.h); false: always a chain of `drafts`
    std::uint32_t copies = 0;     // the most tokens copied from a lane's own history a round verifies; 0: none
    std::uint32_t copy_match = 12; // the fewest tokens a copy's source must share with the lane's end
    std::uint32_t pages  = 0; // of the global layers' pool
    std::uint32_t score_rows = 0; // the rows with logits a scoring Program computes at a time; 0: generation only
    std::uint32_t header = 0; // prompt-headers: the most tokens of a reply's header a prompt's last call verifies; 0: none
    bool terms               = false; // attention-a4-residual: TrunkCall::terms
    bool head_terms          = false; // head-a4-residual-3: TrunkCall::head_terms
    bool int8_scores         = false; // prompt-int8-scores, over an INT8 history: TrunkCall::int8_scores
    bool pv8                 = false; // prompt-pv8, the same: TrunkCall::pv8
    WeightPrecision weights  = WeightPrecision::Nvfp4ModelOpt; // the trunk's matrices
    bool a8                  = false; // --a8-activations: TrunkCall::a8 of the prompt calls, with 8-bit weights
    std::uint32_t mlp_terms  = 0;     // TrunkCall::mlp_terms of the prompt calls, with NVFP4 ones: 2 under --a8-activations, 3 under --a16-activations
    std::uint32_t reply_terms = 0;    // of decoding, verification and recomputed replies: 2 with reply-mlp-a4-residual, 2 or 3 with bf16_replies, else mlp_terms
    bool bf16_replies        = false; // reply-mlp-bf16: ReplyTiles::Bf16 of the same calls; reply_terms are the attention projections' then
    [[nodiscard]] ReplyTiles reply_tiles() const noexcept { return bf16_replies ? ReplyTiles::Bf16 : reply_terms == 2 ? ReplyTiles::Terms : ReplyTiles::None; }
    [[nodiscard]] std::uint32_t most_terms() const noexcept { return mlp_terms > reply_terms ? mlp_terms : reply_terms; }
    bool lossless            = false; // --lossless: the trunk's exact route, every call eager
    KvCacheStorage kv        = KvCacheStorage::BFloat16; // the global layers' (--kv-dtype): BF16 or INT8-G64
    std::uint32_t lora       = 0;     // --lora: the adapter's rank, whose terms need more workspace; 0: none
    bool bf16_logits         = false; // --logits-dtype bf16
    bool dynamic_lora        = false;
    bool gated               = false; // --dynamic-ablation: the trunk's cut applies to the lanes the gate chose
    std::uint32_t lane_columns = kMaxLaneColumns; // the most a lane takes of a round that chooses: whole rows of kRowColumns

    // Whether rounds choose what they verify: a tree a lane.
    [[nodiscard]] constexpr bool trees() const noexcept { return (adaptive && drafts != 0) || copies != 0; }
    // A pending anchor, three close tokens and the two-token recipient.
    static constexpr std::uint32_t kAnswerColumns = 6;
    static constexpr std::uint32_t kFirstPrompt = 13, kLastPrompt = 32;
    [[nodiscard]] std::uint32_t prompt_graphs() const noexcept {
        return captures_answer() && header >= 3 && chunk >= kLastPrompt ? kLastPrompt - kFirstPrompt + 1 : 0;
    }
    [[nodiscard]] bool captures_answer() const noexcept {
        return drafts && adaptive && header >= 2 && chunk >= kAnswerColumns &&
               lane_columns >= kAnswerColumns && !gated && !dynamic_lora && !lora;
    }
    // The columns a round may write past a lane's last token.
    [[nodiscard]] constexpr std::uint32_t overhang() const noexcept { return trees() ? lane_columns - 1 : drafts; }
};

// Words of a score's column: an id and a value of its target, of its candidates and of its best tokens.
inline constexpr std::size_t kScoreWords = 2 * (1 + 2 * std::size_t{kMaximumScoreTopTokens});

struct ProgramLayout {
    ProgramSpec spec;
    TargetStateLayout state;
    LayoutRegion workspace, sample, sample_top, configs, taps;
    LayoutRegion winners; // ops::HeadWinner a column of a decode call
    LayoutRegion moves;   // kernels::RowMoves of a tree round
    LayoutRegion capture_stage; // one lane's snapshot image, on its way to the Host
    TensorRegion call_words, prompt_words, sample_positions, sampled, nonfinite, count_ids;
    TensorRegion readout_ids, readout_counts, readout_work, readout_record; // ops::readout_logits of a column a lane
    TensorRegion constraint_words, constraint_record; // ops::constrain_logits of a lane's column: ConstraintWords, then its records
    LayoutRegion penalties; // ops::TokenPenalty a sampled column
    TensorRegion logits, counts, masks, support;
    TensorRegion cut_lanes; // a gated spec's TrunkCall::cut_lanes
    TensorRegion arrivals;  // with reply_tiles(): TrunkCall::arrivals
    LayoutRegion score_columns, score_words; // a scoring Program's: a call's last hidden states; its ids and values a column
    std::size_t bytes = 0;

    // Columns of a lane's widest verification call.
    [[nodiscard]] std::uint32_t width() const noexcept { return spec.overhang() + 1; }
};

// The fewest pages a pool of the spec needs: one lane at the whole context.
[[nodiscard]] std::uint32_t minimum_pages(const ProgramSpec& spec) noexcept;
[[nodiscard]] ProgramLayout plan_program(const ProgramSpec& spec);
// The columns a lane of the spec's plain rounds and of its rounds of a fixed number of drafts, ascending from 1.
[[nodiscard]] std::vector<std::uint32_t> call_widths(const ProgramSpec& spec);
// The rows of kRowColumns columns a tree call may have (DraftPolicy::rows).
[[nodiscard]] std::vector<std::uint32_t> tree_call_rows(const ProgramSpec& spec);
// Graphs start_graphs() captures (the drafter's included).
[[nodiscard]] std::uint32_t graph_count(const ProgramSpec& spec);
// Device memory that start_graphs() may take: the captured graphs, `share` times as much with --gpu-step-trace, and what the first runs of their kernels load.
[[nodiscard]] std::uint64_t graph_bytes(const ProgramSpec& spec, std::uint32_t share);

class Program {
public:
    Program(const TextTrunk& trunk, const ProgramLayout& plan, DeviceContext& device,
            std::unique_ptr<DFlash2Drafter> drafter, std::unique_ptr<VisionTower> vision);
    Program(const TextTrunk& trunk, const ProgramLayout& plan, DeviceContext& device); // text without a drafter
    ~Program();
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    // The chat template's tokens around a user message: where the gate, and a score's hidden states, read.
    void set_turn_tokens(const ablate::TurnTokens& tokens) noexcept { turn_tokens_ = tokens; }
    void set_diagnostics(DiagnosticObserver observer) { diagnostics_ = std::move(observer); }
    // --dynamic-ablation (docs/ablate.md): every request starts on the stock model and is cut once a user message's score
    // reaches the gate's threshold. Before the prefix cache and its file.
    void start_gate(ablate::Gate gate);
    void start_graphs(VramBudgetSource& vram, std::uint64_t allowance);
    void force_trees(std::uint32_t rows) { policy_.value().force(rows); } // tests: every round a tree call of at least so many rows; 0: none
    [[nodiscard]] std::uint64_t tree_rounds() const noexcept { return tree_rounds_; }
    void start_prefix(const ContextCacheOptions& options);
    // The Host tier gives RAM back under pressure; `trim`: once after the start too, an automatic tier's overshoot.
    void start_pressure(std::uint64_t reserve, bool trim, DiagnosticObserver observer);
    runtime::prefix_cache::PersistResult attach_prefix_file(const std::filesystem::path& path, std::string fingerprint,
                                                            const StartupObserver& observer);
    [[nodiscard]] const auto& prefix_shutdown_save() const noexcept { return ledger_.shutdown_save(); }

    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&&, const runtime::ResolvedExecutionOptions&);
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan&, runtime::LaneId, const SourceCandidate&,
                                                   ResumeState*, ExecutionUnitKind, std::uint32_t);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView);
    [[nodiscard]] bool has_context_transaction() const noexcept { return binding_.has_value() || pause_.has_value(); }
    [[nodiscard]] bool context_blocks(SequenceHandle s) const noexcept {
        return (pause_ && *pause_ == s) || (valid(s) && lanes_[s.lane].restart);
    }
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit>,
                                                             runtime::ReserveMode = runtime::ReserveMode::Reclaim);
    void release_units(std::span<const SequenceHandle>) noexcept {}
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept { return false; }
    [[nodiscard]] std::uint32_t pause_replay_tokens(SequenceHandle) const noexcept;
    [[nodiscard]] bool start_pause(SequenceHandle, runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle, runtime::ExecutionTiming* = nullptr,
                                                  runtime::TokenMaskProvider* = nullptr);
    // Whether the lane's next unit may complete its prompt (runtime/contract/program.h).
    [[nodiscard]] bool prefill_may_complete(SequenceHandle s) const noexcept;
    // No prompt keeps another lane's out (runtime/contract/program.h).
    [[nodiscard]] bool prefill_excludes(SequenceHandle) const noexcept { return false; }
    // Short prompts, or the short ends of prompts a cached prefix covers, in one call (prompt_group.h). Every column takes the kernels
    // a decode round does, so its bits are the ones it has alone.
    [[nodiscard]] bool prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const;
    [[nodiscard]] PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle>, runtime::ExecutionTiming* = nullptr,
                                                             runtime::TokenMaskProvider* = nullptr);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle>, std::span<const runtime::RoundBudget>,
                                      runtime::ExecutionTiming* = nullptr, runtime::TokenMaskProvider* = nullptr);
    runtime::ExecutionTiming append_forced_tokens(std::span<const SequenceHandle>, std::span<const TokenId>, std::uint32_t,
                                                  std::span<const std::optional<std::uint32_t>>,
                                                  runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] CommitResult commit(PendingBatch&&, std::span<const runtime::CommitDecision>, runtime::CommitObservation,
                                      runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&&) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle s) noexcept { return end(s, true); }
    [[nodiscard]] FinishResult abort(SequenceHandle s) noexcept { return end(s, false); }
    void fail_all_cleanup() noexcept;
    void shutdown_cleanup() noexcept;
    [[nodiscard]] bool recover_after_failure(runtime::RecoveryCause cause) noexcept;

    [[nodiscard]] ScoreResult causal_score(PreparedPrompt&&, std::uint32_t first_target, const ScoreOptions&);

    [[nodiscard]] MemoryUsage memory_usage() const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    [[nodiscard]] PhysicalUsage physical_usage() const noexcept;
    void reset_memory_peaks() noexcept {}
    void set_weight_bytes(std::size_t target, std::size_t drafter, std::uint64_t host) noexcept {
        host_weight_bytes_ = host;
        weight_bytes_       = target;
        draft_weight_bytes_ = drafter;
    }

    [[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan&, const ResumeState*);
    [[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage);
    [[nodiscard]] bool hybrid_poll_storage();
    [[nodiscard]] bool hybrid_source_pending() const noexcept { return waiting_for_ssd_; }
    // The longest wait for another lane's prompt to reach the point where a request parts from it (0: none).
    void set_coalesce_wait(double seconds) noexcept { coalesce_wait_ = seconds; }
    [[nodiscard]] bool hybrid_storage_due() const noexcept { return prefix_ && prefix_->ssd_due(); }
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> hybrid_storage_retry_at() const {
        return prefix_ ? prefix_->ssd_retry_at() : std::nullopt;
    }
    [[nodiscard]] std::uint32_t hybrid_resume_grid() const noexcept { return 1; }
    [[nodiscard]] std::optional<ExpertCacheTotals> expert_cache_totals() const noexcept { return {}; }
    [[nodiscard]] CacheStats hybrid_stats() const noexcept;
    // A waiting request's blocks that lie only on the Host or the SSD tier go to spare pages while it waits.
    [[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan& base, bool spare_only);
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept { return prefix_ ? prefix_->prefetch_room() : 0; }
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept { return prefix_ ? prefix_->index().hold_revision() : 0; }
    [[nodiscard]] bool hybrid_holds_stale() const noexcept { return prefix_ && tool_holds_.stale(*prefix_); }
    void hybrid_hold_queue(std::span<const RequestBasePlan* const>, std::span<const ResumeState* const>);
    // Keeps what the turn after the request finished last resumes from, behind every waiting request's, until `deadline`.
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline) noexcept {
        if (prefix_) { tool_holds_.place(*prefix_, deadline); }
    }
    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> save_prefix_cache_now(const CancellationView&);
    void maintain() {
        (void)hybrid_poll_storage();
        if (pressure_) { pressure_->maintain(true); }
    }
    void maintain_busy() { // the Engine polls the storage right after it
        if (pressure_) { pressure_->maintain(false); }
    }
    void set_maintenance_waker(std::function<void()> wake) {
        if (pressure_) { pressure_->set_waker(wake); }
        if (prefix_ && prefix_->ssd()) {
            prefix_->ssd()->set_waker(std::move(wake));
            prefix_->ssd()->set_report([this](DiagnosticLevel level, const std::string& line) {
                if (diagnostics_.callback) { diagnostics_.callback(Diagnostic{.level = level, .message = line}); }
            });
        }
    }
    [[nodiscard]] std::uint64_t engine_thread_cpus() const noexcept { return 0; }

private:
    class Unit; // times one unit of work
    // A call in two graphs: launching one takes the host time in proportion to its kernels, and the GPU starts only after it. It
    // runs the first layers while the host launches the others.
    struct CallGraph {
        static constexpr std::uint32_t kFirstLayers = 2;
        struct Part {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable executable;
        };
        std::array<Part, 2> parts;
        std::unique_ptr<CallGraph> stock;
        void launch(cudaStream_t stream, bool plain) {
            (plain && stock ? *stock : *this).launch(stream);
        }
        void launch(cudaStream_t stream) {
            for (Part& part : parts) { part.executable.launch(stream); }
        }
    };

    // Ends a request; `keep`: its reply stays in the prefix cache for the conversation's next turn.
    [[nodiscard]] FinishResult end(SequenceHandle s, bool keep) noexcept;
    [[nodiscard]] bool valid(SequenceHandle) const noexcept;
    [[nodiscard]] Lane& lane(SequenceHandle);
    void require_idle(const char* what) const;
    void sync();
    void clear_counts(std::uint32_t slot);
    void count(std::uint32_t slot, std::span<const TokenId> tokens);
    // A resumed lane's counts, from its ledger.
    void recount(std::uint32_t slot);

    // ---- calls ---------------------------------------------------------------------------------------
    // Maps every page a lane's rows [0, end) touch and uploads the new table entries.
    void map_pages(Lane& l, std::uint32_t slot, std::uint32_t end);
    // Writes row `r` of a call but its tokens: the lane's positions from `base` on. Those outside [begin, end) write no state.
    void write_row(const CallWords& host, std::uint32_t r, std::uint32_t slot, std::uint32_t width, std::uint32_t base, std::uint32_t begin,
                   std::uint32_t end);
    // Writes a call's words; `tokens`: [batch * width] row by row. stage_call also uploads them.
    void write_call(std::span<const SequenceHandle> rows, const CallWords& host, std::uint32_t width, std::span<const TokenId> tokens);
    [[nodiscard]] CallWords stage_call(std::span<const SequenceHandle> rows, std::uint32_t width, int* base, std::span<const TokenId> tokens);
    // The tokens of a lane's last prompt call when a group may take it, else 0.
    [[nodiscard]] std::uint32_t groupable(SequenceHandle s) const noexcept;
    // prompt-headers: the reply's likeliest first tokens, which the prompt's last call takes after the prompt and verifies as a chain
    // of drafts, so the reply's first text comes with that call. Empty where the request takes none, which follows from the request
    // alone: a call of the header's columns computes them on the prompt's kernels, whatever else runs.
    [[nodiscard]] std::span<const TokenId> reply_header(const PreparedPromptData* prompt, const runtime::ResolvedExecutionOptions& options) const noexcept;
    [[nodiscard]] std::span<const TokenId> reply_header(const Lane& l) const noexcept { return reply_header(l.source.get(), l.options); }
    [[nodiscard]] PromptGroup prompt_group(std::span<const SequenceHandle> units) const;
    [[nodiscard]] std::uint32_t logit_rows_limit() const noexcept { return static_cast<std::uint32_t>(plan_.logits.shape[1]); }
    [[nodiscard]] Tensor logits(std::uint32_t rows) const { return plan_.logits.bind(backing_).slice(1, 0, static_cast<int>(rows)); }
    [[nodiscard]] void* taps() const noexcept { return drafter_ ? plan_.taps.bind(backing_).data : nullptr; }
    // One prompt call of a lane's tokens [processed, processed + count), its last `logit_rows` rows' logits.
    // `hidden`, `columns` and `probe`: TrunkCall's. `later`: takes the drafter's fill, for the caller to run before any other call.
    struct ContextFill {
        std::uint32_t lane = 0, first = 0, count = 0;
        const void* features = nullptr;
        std::uint32_t stride = 0; // of a group of one row a lane: the next lane's features lie this many columns on
    };
    void prompt_call(SequenceHandle s, std::uint32_t count, std::uint32_t logit_rows, void* hidden = nullptr,
                     void* columns = nullptr, const TrunkProbe* probe = nullptr, ContextFill* later = nullptr,
                     std::span<const TokenId> header = {});
    void fill_context(const ContextFill& fill);
    // A prompt call's time, which has waited for the device: its images' encodes are vision time, the rest prompt time.
    void count_prompt_time(Lane& l, const runtime::ExecutionTiming& timing);
    // The GPU time of the image encodes since the last call of this; 0 for a text request.
    [[nodiscard]] double take_encode_seconds(const Lane& l);
    void fill_contexts(std::span<const ContextFill> fills);
    bool filling_ = false; // a fill nothing has waited for: the next round's time holds it too
    // The round's rows in the drafter's batch, which holds only those that can verify drafts.
    static constexpr std::uint32_t kNotProposed = ~std::uint32_t{0};
    std::array<std::uint32_t, kMaxLanes> proposal_{};
    // Whether the lane's next `count` columns reach a planned snapshot, which holds the drafter's ring.
    [[nodiscard]] static bool snapshot_due(const Lane& l, std::uint32_t count) noexcept {
        return l.prefix.identity && !l.prefix.taps.empty() && l.prefix.taps.front().position <= l.processed + count;
    }
    // Adds up to `most` of the lane's tokens its copy index does not hold yet.
    static constexpr std::size_t kIndexedPerCall = std::size_t{1} << 15; // a prompt call's share
    void index_tokens(Lane& l, std::uint32_t slot, std::size_t most);
    // Up to `most` tokens that followed the lane's last ones earlier in its own text or, where it matches more of them, in the
    // session's earlier requests.
    [[nodiscard]] runtime::speculative::NgramMatch propose_copy(Lane& l, std::uint32_t slot, std::uint32_t most) const;
    // The route a row's columns are drawn on: the head's own winners, sample()'s greedy choice, ops::sample_top_k, or sample().
    // Rows of one route that lie together are drawn together.
    enum class DrawKind : std::uint8_t { Winner, Greedy, Small, General };
    [[nodiscard]] DrawKind draw_kind(const Lane& l, bool masked) const noexcept;
    // Where a draw finds its rows: a row's columns from first[r] on, the first of its last token, then one a draft.
    struct Drawn {
        std::uint32_t columns = 0, stride = 1; // the call's columns; the batch's tokens a row
        std::array<std::uint32_t, kMaxLanes> first{}, drafts{};
        std::array<DrawKind, kMaxLanes> kinds{};
        std::span<const TokenId> header; // reply or answer header verified in a prompt or control call
        bool trees = false; // the drafts are the nodes of drafts_[r].tree
    };
    // What the head writes of a column: a winner's logits stay unwritten, and the tokens an open reasoning excludes take no part.
    void stage_head(const CallWords& host, std::uint32_t column, bool winner, const runtime::ReasoningBan& ban, bool closed);
    // One decode call of a column a row; or a verification call of the drafter's first width - 1 drafts for each row that has them.
    [[nodiscard]] Drawn plain_call(std::span<const SequenceHandle> rows, runtime::TokenMaskProvider* masks);
    [[nodiscard]] Drawn chain_call(std::span<const SequenceHandle> rows, std::span<const std::uint32_t> drafts, runtime::TokenMaskProvider* masks);
    void launch_call(std::span<const SequenceHandle> rows, std::uint32_t batch, std::uint32_t width);
    // Layers [begin, end) of the call.
    void enqueue_decode(std::uint32_t batch, std::uint32_t width, bool replayed, bool tree = false, std::uint32_t begin = 0,
                        std::uint32_t end = kTargetLayers, bool stock = false, bool answer = false);
    bool stock_batch(std::span<const SequenceHandle> rows);
    [[nodiscard]] CallGraph* graph(std::uint32_t batch, std::uint32_t width) noexcept;
    void stage_startup_call(std::uint32_t batch, std::uint32_t width, bool tree = false);
    void measure_rounds(); // the policy's first costs
    // The first position of `l`'s next `count` prompt columns the drafter's ring can still be read at.
    [[nodiscard]] std::uint32_t first_context_column(const Lane& l, std::uint32_t count) const noexcept;

    // A round of a fixed number of drafts, or of none.
    [[nodiscard]] PendingBatch chain_round(std::span<const SequenceHandle> rows, std::span<const runtime::RoundBudget> budgets, runtime::TokenMaskProvider* masks);

    // ---- tree rounds (trees.cpp) -----------------------------------------------------------------------
    // What a row of the round may verify.
    struct RowDrafts {
        DraftTree tree;
        DraftTree::Source source;
        std::vector<runtime::speculative::NgramMatch> matches; // `copies` are theirs
        std::vector<TreeCopy> copies;
        runtime::speculative::NgramMatch extension;
        std::vector<TokenId> text;
    };
    void find_copies(Lane& l, std::uint32_t slot, RowDrafts& row, std::uint32_t most);
    [[nodiscard]] TreeCopy tree_copy(const Lane& l, const runtime::speculative::NgramMatch& match) const noexcept;
    // A copy that goes on from node `node` of the tree, whose tokens the lane has not drawn yet.
    [[nodiscard]] TreeCopy extend_copy(const Lane& l, std::uint32_t slot, RowDrafts& row, const DraftTree& tree, std::uint32_t node);
    [[nodiscard]] PendingBatch tree_round(std::span<const SequenceHandle> rows, std::span<const runtime::RoundBudget> budgets, bool settled,
                                          runtime::TokenMaskProvider* masks);
    [[nodiscard]] Drawn tree_call(std::span<const SequenceHandle> rows, const DraftPolicy::Choice& choice, runtime::TokenMaskProvider* masks);
    // Moves the accepted paths' rows to their positions.
    void settle_paths(std::span<const SequenceHandle> rows, const PendingBatch& batch);

    // ---- sampling ------------------------------------------------------------------------------------
    // Samples every column of the last call and licenses each row's prefix; `readouts`: of a prompt call, each row's or null;
    // `fills`: run behind the draw, launched while the host still waits for it and not waited for.
    [[nodiscard]] PendingBatch draw(std::span<const SequenceHandle> rows, const Drawn& drawn, bool prefill, runtime::TokenMaskProvider* masks,
                                    std::span<PromptReadout* const> readouts, std::span<const ContextFill> fills = {});
    // A prompt call's: one column a row, whose logits are all there.
    [[nodiscard]] Drawn prompt_draw(std::span<const SequenceHandle> rows, runtime::TokenMaskProvider* masks) const;
    // Walks each row's drafts by the target's draws.
    void license(PendingBatch& batch, std::span<const SequenceHandle> rows, const Drawn& drawn, std::span<const std::uint64_t> dead);
    void draw_columns(const Drawn& drawn, std::span<const SequenceHandle> rows, bool prefill);
    void read_logits(std::uint32_t column);
    // A step constraint on the device: the row's permitted tokens keep their logits, and its record is copied to the host.
    void constrain_column(const Lane& l, std::uint32_t slot, std::uint32_t column);
    [[nodiscard]] ConstrainedDraw constrained_draw(const Lane& l, std::uint32_t slot) const;

    // ---- --dynamic-ablation ---------------------------------------------------------------------------
    // bf16p: marks a lane free of rows with no packed form; and its least position with one since (after a wait), or none.
    void clear_unpackable(std::uint32_t slot);
    [[nodiscard]] std::optional<std::uint32_t> unpackable_at(std::uint32_t slot);
    [[nodiscard]] std::uint32_t* arrivals() const noexcept { return static_cast<std::uint32_t*>(plan_.arrivals.bind(backing_).data); }
    [[nodiscard]] const std::uint8_t* cut_lanes() const noexcept {
        return plan_.spec.gated ? static_cast<const std::uint8_t*>(plan_.cut_lanes.bind(backing_).data) : nullptr;
    }
    [[nodiscard]] std::vector<ablate::GateTurn> user_turns(const PreparedPromptData& prompt) const;
    // Of the lane's next `count` prompt tokens, the columns that end a user message the gate has not read. At most
    // kProbeColumns: with more, `count` ends after the last one taken.
    [[nodiscard]] std::span<const std::uint32_t> probe_columns(const Lane& l, std::uint32_t& count);
    // Scores the probed columns in order; true when one cuts the request.
    [[nodiscard]] bool read_gate(Lane& l, std::size_t columns);
    [[nodiscard]] std::vector<std::byte> gate_scores() const;

    // ---- prefix cache --------------------------------------------------------------------------------
    [[nodiscard]] runtime::prefix_cache::MatchResult usable_prefixes(const RequestBasePlan&, const ResumeState*);
    void plan_prefix(Lane& next, const SourceCandidate& source, std::uint32_t target);
    void restore_prefix(Lane& l, std::uint32_t slot, const SourceCandidate& source, bool resumed);
    // The lane's execution table: a physical page a logical one.
    [[nodiscard]] int* page_table(std::uint32_t slot);
    // The positions before a call's end a snapshot taken after it can still name.
    [[nodiscard]] std::uint32_t capture_reach() const noexcept;
    // The tokens the lane's next prompt call computes: a chunk, cut where a snapshot must be exact.
    [[nodiscard]] std::uint32_t next_chunk(const Lane& l) const noexcept;
    // After a prompt call: its full blocks enter the cache, and the snapshots it reached are taken.
    void publish_prefix(Lane& l, std::uint32_t slot);
    // The lane reads block `block` from the cache's page from now on.
    void map_shared(Lane& l, std::uint32_t slot, std::size_t block, DeviceKVPageHandle page);
    // The state after a reply, or at a pause past the prompt, under the keys of a later prompt that holds the reply: whether it is worth
    // keeping, at least `gain` tokens past the lane's deepest snapshot, and the snapshot. A failure costs the snapshot alone.
    [[nodiscard]] bool captures_reply(const Lane& l, std::uint32_t gain) const noexcept;
    // The shortage that kept it from the cache, for the Engine; any other failure is logged.
    std::exception_ptr capture_reply(Lane& l, std::uint32_t slot, bool pausing = false) noexcept;
    // What a request may start from: its prompt, or a reply paused past it, whose last token is pending.
    [[nodiscard]] bool resumes_reply(const RequestBasePlan& base, const ResumeState* resume) const noexcept {
        return plan_.spec.replies && resume != nullptr && resume->frontier() >= base.limits.prompt_tokens;
    }
    [[nodiscard]] std::span<const TokenId> source_tokens(const RequestBasePlan& base, const ResumeState* resume) const noexcept {
        return resumes_reply(base, resume) ? std::span<const TokenId>(resume->saved.tokens) : std::span<const TokenId>(base.prompt->token_ids);
    }
    // `paused`: the request pauses, and its record of what it published goes there.
    void release_prefix(Lane& l, runtime::paged_prefix::CacheLedger::Paused* paused = nullptr) noexcept;
    // Whether requests may use the cache now. One whose bookkeeping failed is rebuilt empty here once no lane maps its pages.
    [[nodiscard]] bool cache_usable() noexcept;
    [[nodiscard]] bool make_room(std::uint32_t pages);

    const TextTrunk& trunk_;
    ProgramLayout plan_;
    DeviceContext& device_;
    DeviceBuffer arena_;
    DeviceSpan backing_;
    std::unique_ptr<DFlash2Drafter> drafter_;
    std::unique_ptr<VisionTower> vision_; // null: text alone
    std::size_t weight_bytes_ = 0, draft_weight_bytes_ = 0;
    std::uint64_t host_weight_bytes_ = 0;

    // Destroy the lanes' permits and the cache's leases before the pool.
    std::optional<DeviceKVPagePool> pool_;
    std::unique_ptr<runtime::paged_prefix::PrefixCache> prefix_;
    std::unique_ptr<runtime::paged_prefix::HostPressure> pressure_; // resizes prefix_'s Host tier
    std::uint64_t next_capture_ = 0;
    std::uint64_t taps_retried_ = 0;
    bool waiting_for_ssd_       = false;
    runtime::paged_prefix::CacheLedger ledger_; // withdrawals and the cache file
    runtime::prefix_cache::ToolHolds tool_holds_;
    double coalesce_wait_       = 0.0;
    double snapshot_seconds_    = 0.0; // a snapshot's way to the Host and back
    [[nodiscard]] bool await_sibling(const RequestBasePlan& base, std::uint32_t reuse);
    PrefixCacheSaveControl save_control_;
    DiagnosticObserver diagnostics_;

    std::vector<Lane> lanes_;
    // The last window a score computed: its keys and values stay in lane 0's pages and rings, for a window with the same beginning.
    struct ScoredWindow {
        Lane lane;
        // The first position whose sliding-window rows lane 0's rings still hold. Windows that go on from a cut leave it: the rows a
        // longer window before them overwrote are lost to all of them.
        std::uint32_t oldest = 0;
        std::uint32_t saved  = 0; // `rings` holds lane 0's after so many of its tokens; 0: nothing
        std::uint32_t saved_oldest = 0; // and `oldest` then
        std::optional<PinnedHostBuffer> rings;
    } scored_;
    std::uint64_t epoch_ = 0, serial_ = 0, pending_ = 0;
    std::optional<SequenceHandle> binding_, pause_;
    runtime::ExecutionTimingRecorder* clock_ = nullptr; // the running unit's

    static constexpr std::uint32_t kProbeColumns = 64;
    ablate::TurnTokens turn_tokens_;
    std::optional<ablate::Gate> gate_;
    ablate::GateTable gate_table_;
    DeviceBuffer probe_;
    std::vector<std::uint32_t> probe_columns_;
    std::vector<std::uint16_t> probe_host_;

    // Round buffers.
    std::vector<int> words_;
    std::vector<std::uint32_t> masks_;
    std::vector<float> host_logits_;
    std::array<ConstrainedDraw, kMaxLanes> draws_;
    PinnedHostBuffer readout_{std::size_t{kMaxLanes} * ops::kReadoutRecord * sizeof(float)};
    static constexpr int kConstraintRecord = ops::kTokenConstraintRecord + ops::kTokenObserveRecord;
    PinnedHostBuffer constraint_{std::size_t{kMaxLanes} * kConstraintRecord * sizeof(float)};
    // draw's: the tokens and errors of its columns, bf16p's flags of the lanes and of a tree call's columns, the head's winners.
    struct Readback {
        std::array<std::int32_t, kMaxVerifyColumns> tokens, errors;
        std::array<std::uint32_t, kMaxLanes> unpackable;
        std::array<std::uint32_t, kMaxVerifyColumns> unpackable_columns;
        std::array<ops::HeadWinner, kMaxVerifyColumns> winners;
    };
    PinnedHostBuffer readback_{sizeof(Readback)};
    [[nodiscard]] Readback& readback() const noexcept { return *static_cast<Readback*>(readback_.data()); }
    cudaEvent_t drafted_ = nullptr, drawn_ = nullptr;

    std::uint64_t graph_allowance_ = 0, graph_bytes_ = 0;
    std::vector<std::uint32_t> widths_;
    std::vector<std::unique_ptr<CallGraph>> graphs_;      // [width's index][batch - 1]
    std::optional<DraftPolicy> policy_;                   // of a spec with trees
    std::vector<std::unique_ptr<CallGraph>> tree_graphs_; // [policy_->rows()]
    std::vector<RowDrafts> drafts_;                       // [lanes], the same
    std::uint64_t tree_rounds_ = 0;
    std::vector<kernels::RowPlane> page_planes_; // the global layers', whose rows settle_paths moves
    std::vector<std::unique_ptr<runtime::speculative::NgramProposer>> indexes_; // a lane's own tokens, for copies
};

struct RuntimeTypes {
    static constexpr runtime::ProgramFeatures kFeatures{
        .round_groups         = runtime::absent("every lane runs the model's own passes"),
        .held_finish          = runtime::absent("a context transaction ends at its first poll"),
        .binding_cancellation = runtime::absent("not built: a cancelled request is released at the binding's poll"),
        .ablation_rebind      = runtime::kBuilt,
        .score_lookahead      = runtime::absent("not built"),
        .tap_retries          = runtime::kBuilt,
        .device_snapshots     = runtime::absent("snapshots are taken straight to the Host"),
        .queue_prefetch       = runtime::kBuilt,
    };
    using Frontend               = muse_glimmer::Frontend;
    using PreparedPrompt         = muse_glimmer::PreparedPrompt;
    using OutputSession          = muse_glimmer::OutputSession;
    using PublishedOutput        = muse_glimmer::PublishedOutput;
    using NgramArchive           = runtime::speculative::NgramArchive;
    using HybridPrefixCacheStats = muse_glimmer::CacheStats;
    using RequestBasePlan        = muse_glimmer::RequestBasePlan;
    using SequenceHandle         = muse_glimmer::SequenceHandle;
    using SourceCandidate        = muse_glimmer::SourceCandidate;
    using ResumeState            = muse_glimmer::ResumeState;
    using ExecutionUnit          = muse_glimmer::ExecutionUnit;
    using ExecutionUnitKind      = muse_glimmer::ExecutionUnitKind;
    using ContextProgress        = muse_glimmer::ContextProgress;
    using PendingBatch           = muse_glimmer::PendingBatch;
    using PrefillProgress        = muse_glimmer::PrefillProgress;
    using ReplayProgress         = muse_glimmer::ReplayProgress;
    using CommitResult           = muse_glimmer::CommitResult;
    using DiscardResult          = muse_glimmer::DiscardResult;
    using FinishResult           = muse_glimmer::FinishResult;
    using AbortResult            = muse_glimmer::FinishResult;
    using BindingReservation     = muse_glimmer::BindingReservation;
    using Program                = muse_glimmer::Program;
};

} // namespace infernix::models::muse_glimmer
