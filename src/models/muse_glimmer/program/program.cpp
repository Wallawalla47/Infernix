#include "models/muse_glimmer/program/program.h"
#include "core/plan_exceeded.h"
#include "runtime/contract/output_ledger.h"
#include "runtime/prefix_cache/prefix_holds.h"

#include "infernix/ops/sampling.h"
#include "infernix/ops/sample_top_k.h"
#include "infernix/ops/sampling_support.h"
#include "infernix/ops/token_penalties.h"
#include "models/muse_glimmer/execution/dflash2_drafter.h"
#include "models/muse_glimmer/vision/tower.h"
#include "ops/linear/nvfp4/nvfp4_f16.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/contract/recovery.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

namespace pc = runtime::prefix_cache;

constexpr int kVocab = static_cast<int>(kTargetVocabSize);

[[nodiscard]] bool valid_token(TokenId token) noexcept { return token >= 0 && token < kVocab; }

[[nodiscard]] bool penalized(const ResolvedSamplingParameters& s) noexcept {
    return s.presence_penalty != 0 || s.frequency_penalty != 0;
}

} // namespace

std::uint32_t minimum_pages(const ProgramSpec& spec) noexcept { return pages_through(spec.context + spec.overhang()); }

std::vector<std::uint32_t> call_widths(const ProgramSpec& spec) {
    std::vector<std::uint32_t> widths{1};
    if (!spec.trees() && spec.drafts != 0) { widths.push_back(spec.drafts + 1); }
    return widths;
}

std::vector<std::uint32_t> tree_call_rows(const ProgramSpec& spec) {
    std::vector<std::uint32_t> rows;
    if (!spec.trees()) { return rows; }
    const std::uint32_t most = std::min(CallWords::kLaneWords, std::min(spec.lanes * spec.lane_columns, kMaxVerifyColumns) / kRowColumns);
    for (std::uint32_t n = 2; n <= most; n *= 2) {
        rows.push_back(n);
        // On the tiles of replies a call of 48 columns takes 5 % less than one of 64 with two terms and 12 % with BF16 activations, one of 96 13 and 24 % less than
        // one of 128: the same texts, drafted, are 0.8 to 2.4 % faster with these widths (27 December 2026). On the other tiles rounds hardly ever took either.
        if (spec.reply_tiles() != ReplyTiles::None && n >= 8 && n + n / 2 <= most) { rows.push_back(n + n / 2); }
    }
    return rows;
}

std::uint32_t graph_count(const ProgramSpec& spec) {
    const auto widths = static_cast<std::uint32_t>(call_widths(spec).size()), trees = static_cast<std::uint32_t>(tree_call_rows(spec).size());
    const std::uint32_t calls = widths * spec.lanes + trees, stock = spec.dynamic_lora ? calls : 0; // of a call without the adapter's terms
    if (spec.drafts == 0) { return calls + stock; }
    // Each call and the drafter's commit of it; its proposals, and the stores of the trees' paths.
    return 2 * calls + stock + spec.captures_answer() + spec.prompt_graphs() + spec.lanes * (trees != 0 ? static_cast<std::uint32_t>(kDraftDepths.size()) + 1 : 1);
}

// Bounds of what 20 starts took (RTX 5090, 29 December 2026, INT8 KV), MiB used:
//   without a drafter 2 (one graph) and 4 (four); with chains 6 (five); with trees and no reply tiles, 8-bit weights included, 12 to 22 (16 to 34).
//   Reply tiles of two terms: 18 with calls of up to 64 columns (16 graphs), 54 with 96 (18), and with 128 96, 98, 102 and 114 (20, 26, 38 and 62 graphs: 1, 2, 4 and 8 lanes);
//   those of BF16 values 24 with 96 columns (18), and with 128 70 and 76 (20 and 38).
// So the graphs themselves take about half a MiB each, and the tiles' two widest calls a fixed amount, however many graphs there are. An adapter on the MLP takes another
// route than the tiles (22 MiB with 128 columns); the plan does not look at which layers it adapts.
std::uint64_t graph_bytes(const ProgramSpec& spec, std::uint32_t share) {
    constexpr std::uint64_t kMiB = 1ULL << 20, kFirst = 8 * kMiB, kEach = 1 * kMiB;
    const std::vector<std::uint32_t> rows = tree_call_rows(spec);
    const std::uint32_t columns           = rows.empty() ? 0 : rows.back() * kRowColumns;
    std::uint64_t tiles                   = 0;
    if (columns >= 96) {
        switch (spec.reply_tiles()) {
        case ReplyTiles::None: break;
        case ReplyTiles::Terms: tiles = (columns >= 128 ? 84 : 42) * kMiB; break;
        case ReplyTiles::Bf16: tiles = (columns >= 128 ? 56 : 10) * kMiB; break;
        }
    }
    return (kFirst + kEach * graph_count(spec)) * share + tiles;
}

ProgramLayout plan_program(const ProgramSpec& spec) {
    if (spec.lanes == 0 || spec.lanes > kMaxLanes || spec.context == 0 || spec.context > kTargetMaxContext ||
        spec.chunk == 0 || spec.chunk > spec.context || spec.drafts >= kMaxDraftWidth ||
        ((spec.int8_scores || spec.pv8) && spec.kv != KvCacheStorage::Int8Group64) ||
        (spec.weights == WeightPrecision::Q8G128 ? spec.terms || spec.head_terms || spec.most_terms() != 0 || spec.bf16_replies || (spec.a8 && spec.lossless) : spec.a8) || (spec.bf16_replies && spec.lossless) ||
        spec.mlp_terms == 1 || spec.reply_terms == 1 || spec.most_terms() > 3 || (spec.most_terms() != 0 && spec.lossless) ||
        (spec.lossless && (spec.drafts != 0 || spec.copies != 0 || spec.terms || spec.head_terms || spec.gated ||
                           spec.kv != KvCacheStorage::BFloat16)) ||
        spec.copies > kMaxCopies || (spec.copies != 0 && spec.drafts != 0 && !spec.adaptive) || spec.pages < minimum_pages(spec) ||
        spec.header > kMostReplyHeader || (spec.header != 0 && (spec.lossless || spec.chunk <= 2 * spec.header)) ||
        spec.lane_columns < 2 * kRowColumns || spec.lane_columns > kMaxLaneColumns || spec.lane_columns % kRowColumns != 0) {
        throw std::invalid_argument("Muse Glimmer: invalid lanes, context, prompt chunk, draft length or page pool");
    }
    ProgramLayout plan;
    plan.spec             = spec;
    const auto rows       = tree_call_rows(spec);
    std::uint32_t columns = rows.empty() ? 0 : rows.back() * kRowColumns;
    for (const std::uint32_t width : call_widths(spec)) { columns = std::max(columns, spec.lanes * width); }
    if (spec.header != 0) { columns = std::max(columns, spec.header + 1); } // a prompt's last call draws after each token of it
    const int sampled           = static_cast<int>(columns);
    const int mask_words        = ops::sampling_support_words(kVocab);
    LayoutBuilder layout;
    plan.state     = plan_target_state(layout, spec.lanes, spec.context + spec.overhang(), spec.pages, spec.kv, rows.empty() ? 0 : columns);
    plan.workspace = layout.add(spec.lossless ? TextTrunk::lossless_workspace_bytes(std::max(spec.chunk, columns), spec.context, spec.lora,
                                                                                    spec.bf16_logits ? std::max(columns, spec.score_rows) : 0, spec.weights)
                                              : TextTrunk::workspace_bytes(spec.chunk, columns, spec.lora != 0, spec.weights, spec.most_terms(), spec.reply_tiles()),
                                256, "Muse trunk workspace");
    plan.sample    = layout.add(ops::sampling_workspace_capacity_bytes(kVocab, 1, sampled), 256, "Muse sampling workspace");
    plan.sample_top = layout.add(ops::sample_top_k_workspace_bytes(kVocab, sampled), 256, "Muse top-k workspace");
    plan.configs   = layout.add(sizeof(ops::SamplingConfig) * columns, 256, "Muse sampling configs");
    if (spec.drafts != 0) {
        plan.taps = layout.add(DFlash2Drafter::kFeatureRowBytes * std::max(spec.chunk, columns), 256, "Muse drafter features");
    }
    plan.winners = layout.add(sizeof(ops::HeadWinner) * columns, 256, "Muse head winners");
    if (spec.snapshots) {
        plan.capture_stage = layout.add(kRingLaneBytes + (spec.drafts != 0 ? DFlash2Drafter::kLaneRingBytes : 0), 256,
                                        "Muse snapshot on its way to the Host");
    }
    if (!rows.empty()) { plan.moves = layout.add(sizeof(kernels::RowMoves) * kMaxLanes * (kMaxLaneColumns / kernels::kMoveRows), 256, "Muse row moves"); }
    if (spec.reply_tiles() != ReplyTiles::None) { plan.arrivals = layout.add_tensor(DType::I32, {static_cast<int>(ops::detail::kNvfp4F16Arrivals)}, 256, "Muse row blocks' arrivals"); }
    plan.call_words       = layout.add_tensor(DType::I32, {static_cast<int>(CallWords::node_words(columns))}, 256, "Muse decode call words");
    plan.prompt_words     = layout.add_tensor(DType::I32, {static_cast<int>(CallWords::words(spec.chunk))}, 256, "Muse prompt call words");
    plan.sample_positions = layout.add_tensor(DType::I32, {sampled}, 256, "Muse sampling positions");
    plan.sampled          = layout.add_tensor(DType::I32, {sampled}, 256, "Muse sampled tokens");
    plan.nonfinite        = layout.add_tensor(DType::I32, {sampled}, 256, "Muse sampling status");
    // Also a prompt group's ends, a column and a lane for each of its prompts, whatever the chunk (IC-D264).
    plan.count_ids        = layout.add_tensor(DType::I32, {static_cast<int>(std::max(spec.chunk, 2U * spec.lanes))}, 256, "Muse counted tokens");
    const int lanes       = static_cast<int>(spec.lanes);
    plan.readout_ids      = layout.add_tensor(DType::I32, {ops::kReadoutIds, lanes}, 256, "Muse readout tokens");
    plan.readout_counts   = layout.add_tensor(DType::I32, {lanes}, 256, "Muse readout counts");
    plan.readout_work     = layout.add_tensor(DType::FP32, {ops::kReadoutTileWords * ops::readout_tiles(kVocab), lanes}, 256, "Muse readout tiles");
    plan.readout_record   = layout.add_tensor(DType::FP32, {ops::kReadoutRecord, lanes}, 256, "Muse readout records");
    plan.constraint_words = layout.add_tensor(DType::I32, {2 + ops::kTokenConstraintChoices + ops::kTokenObserveTokens, lanes}, 256, "Muse step constraints");
    plan.constraint_record = layout.add_tensor(DType::FP32, {ops::kTokenConstraintRecord + ops::kTokenObserveRecord, lanes}, 256, "Muse step records");
    plan.penalties        = layout.add(sizeof(ops::TokenPenalty) * columns, 256, "Muse token penalties");
    plan.logits  = layout.add_tensor(DType::FP32, {kVocab, std::max(sampled, static_cast<int>(spec.score_rows))}, 256,
                                     "Muse logits");
    plan.counts  = layout.add_tensor(DType::I32, {kVocab, static_cast<int>(spec.lanes)}, 256, "Muse token counts");
    plan.masks   = layout.add_tensor(DType::I32, {mask_words, sampled}, 256, "Muse grammar masks");
    plan.support = layout.add_tensor(DType::I32, {mask_words, sampled}, 256, "Muse sampling support");
    if (spec.gated) {
        plan.cut_lanes = layout.add_tensor(DType::U8, {static_cast<int>(spec.lanes)}, 256, "Muse cut lanes");
    }
    if (spec.score_rows != 0) {
        plan.score_columns = layout.add(static_cast<std::size_t>(spec.chunk) * kTargetHiddenSize * 2, 256, "Muse scored columns");
        plan.score_words   = layout.add(static_cast<std::size_t>(spec.chunk) * kScoreWords * 4, 256, "Muse scored values");
    }
    plan.bytes = layout.finish(256);
    return plan;
}

Program::Program(const TextTrunk& trunk, const ProgramLayout& plan, DeviceContext& device,
                 std::unique_ptr<DFlash2Drafter> drafter, std::unique_ptr<VisionTower> vision)
    : trunk_(trunk), plan_(plan), device_(device), arena_(plan.bytes), backing_{arena_.p, arena_.bytes},
      drafter_(std::move(drafter)), vision_(std::move(vision)), widths_(call_widths(plan.spec)) {
    if (static_cast<bool>(drafter_) != (plan.spec.drafts != 0) || trunk.weights() != plan.spec.weights) {
        throw std::invalid_argument("Muse Glimmer: the plan and the drafter or the weights disagree");
    }
    // A group's padding columns read cache rows that no call wrote (their results go nowhere): zeros, not what the memory held
    // before (IC-D282). About 0.1 s for the whole pool.
    arena_.fill(0);
    if (plan.spec.trees()) {
        policy_.emplace(tree_call_rows(plan.spec), plan.spec.lanes);
        drafts_.resize(plan.spec.lanes);
        for (std::uint32_t layer = 0; layer < kTargetLayers; ++layer) {
            if (!target_global_layer(layer)) { continue; }
            const TargetPlanes planes = plan_.state.planes(backing_, layer);
            const auto bytes          = kv_plane_bytes(plan.spec.kv);
            page_planes_.push_back({planes.key, bytes.key});
            page_planes_.push_back({planes.value, bytes.value});
            if (planes.key_scales != nullptr) {
                page_planes_.push_back({planes.key_scales, bytes.key_side});
                page_planes_.push_back({planes.value_scales, bytes.value_side});
            }
        }
    }
    if (plan.spec.copies != 0) {
        // A lane's whole context; its storage is committed as a history reaches it.
        const std::size_t tokens = std::bit_ceil(std::size_t{plan.spec.context} + 64);
        for (std::uint32_t l = 0; l < plan.spec.lanes; ++l) {
            indexes_.push_back(std::make_unique<runtime::speculative::NgramProposer>(tokens, tokens / 2, true));
        }
    }
    const auto zero = [&](DeviceSpan span) { CUDA_CHECK(cudaMemsetAsync(span.data, 0, span.bytes, device_.stream)); };
    if (plan.spec.gated) { zero(plan_.cut_lanes.region.bind(backing_)); } // the stock model, as a score's
    if (plan.spec.reply_tiles() != ReplyTiles::None) { zero(plan_.arrivals.region.bind(backing_)); }
    // Page 0 and slot 0 everywhere until a lane maps its own; finite rings.
    for (const TensorRegion* region : {&plan_.state.tables, &plan_.call_words, &plan_.counts}) {
        zero(region->region.bind(backing_));
    }
    zero(plan_.state.rings.bind(backing_));
    pool_.emplace(backing_, plan_.state.pool);
    lanes_.resize(plan_.spec.lanes);
    words_.resize(std::max(CallWords::words(plan_.spec.chunk), CallWords::node_words(static_cast<std::uint32_t>(plan_.sampled.shape[0]))));
    masks_.resize(static_cast<std::size_t>(plan_.masks.shape[0]) * static_cast<std::size_t>(plan_.masks.shape[1]));
    try {
        CUDA_CHECK(cudaEventCreateWithFlags(&drafted_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&drawn_, cudaEventDisableTiming));
        device_.synchronize();
    } catch (...) {
        (void)cudaStreamSynchronize(device_.stream);
        if (drafted_) { (void)cudaEventDestroy(drafted_); }
        if (drawn_) { (void)cudaEventDestroy(drawn_); }
        throw;
    }
}

Program::Program(const TextTrunk& trunk, const ProgramLayout& plan, DeviceContext& device)
    : Program(trunk, plan, device, nullptr, nullptr) {}

Program::~Program() {
    (void)cudaStreamSynchronize(device_.stream);
    fail_all_cleanup();
    if (drafted_ != nullptr) { (void)cudaEventDestroy(drafted_); }
    if (drawn_ != nullptr) { (void)cudaEventDestroy(drawn_); }
}

Program::CallGraph* Program::graph(std::uint32_t batch, std::uint32_t width) noexcept {
    const auto found = std::ranges::find(widths_, width);
    if (found == widths_.end()) { return nullptr; }
    const std::size_t at = static_cast<std::size_t>(found - widths_.begin()) * plan_.spec.lanes + batch - 1;
    return at < graphs_.size() ? graphs_[at].get() : nullptr;
}

// Every lane at position zero over page 0: the startup's calls write rows no lane has mapped yet. A tree call's rows go to the lanes in
// turn, each lane's columns a chain.
void Program::stage_startup_call(std::uint32_t batch, std::uint32_t width, bool tree) {
    const std::uint32_t total = batch * width;
    const CallWords words{words_.data(), total};
    std::fill_n(words_.data(), CallWords::node_words(total), 0);
    std::fill_n(words.head(), total, ops::HeadColumn{});
    for (std::uint32_t r = 0; r < batch; ++r) {
        const std::uint32_t slot = r % plan_.spec.lanes, before = r / plan_.spec.lanes * width;
        words.lanes()[r] = words.maps()[r] = static_cast<int>(slot);
        words.lasts()[r] = static_cast<int>((batch - 1 - slot) / plan_.spec.lanes * width + width - 1);
        for (std::uint32_t c = 0; c < width; ++c) {
            const std::uint32_t at = r * width + c, p = before + c;
            words.positions()[at]  = static_cast<int>(p);
            words.page_rows()[at]  = static_cast<int>(p % kPageTokens);
            words.ring_rows()[at]  = static_cast<int>(slot * kRingLaneRows + p);
            for (std::uint32_t d = 0; tree && d <= p; ++d) { words.ancestors()[std::size_t{at} * kTargetNodeDepth + d] = static_cast<std::uint8_t>(d); }
        }
    }
    upload_pinned(plan_.call_words.bind(backing_).data, words_.data(), CallWords::node_words(total) * sizeof(int), device_.stream);
}

void Program::measure_rounds() {
    bool awake      = false;
    const auto time = [&](auto&& launch) {
        double best = 0;
        for (int run = 0; run < (awake ? 1 : 2); ++run) { // the first of all also wakes the clocks
            device_.synchronize();
            const auto began = std::chrono::steady_clock::now();
            launch();
            device_.synchronize();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
            best            = run == 0 ? ms : std::min(best, ms);
        }
        awake = true;
        return best;
    };
    std::array<DFlash2Drafter::Anchor, kMaxLanes> anchors{};
    for (std::uint32_t l = 0; l < plan_.spec.lanes; ++l) { anchors[l].lane = l; }
    for (std::uint32_t batch = 1; batch <= plan_.spec.lanes; ++batch) {
        for (std::size_t d = 0; drafter_ && d < kDraftDepths.size(); ++d) {
            policy_->seed(DraftPolicy::proposal(batch, d), time([&] { drafter_->draft(std::span(anchors).first(batch), device_.stream, kDraftDepths[d]); }));
        }
        policy_->seed(DraftPolicy::plain(batch), time([&] {
            stage_startup_call(batch, 1);
            graph(batch, 1)->launch(device_.stream);
        }));
    }
    for (std::size_t s = 0; s < tree_graphs_.size(); ++s) {
        const auto launch = [&] {
            stage_startup_call(policy_->rows()[s], kRowColumns, true);
            tree_graphs_[s]->launch(device_.stream);
        };
        const double first = time(launch);
        policy_->seed(DraftPolicy::tree(s), plan_.spec.lanes == 1 ? std::min(first, time(launch)) : first);
    }
}

void Program::start_graphs(VramBudgetSource& vram, std::uint64_t allowance) {
    if (!graphs_.empty()) { throw std::logic_error("Muse Glimmer: the call graphs are captured once"); }
    graph_allowance_ = allowance;
    device_.synchronize();
    const auto before = vram.query();
    std::vector<std::unique_ptr<CallGraph>> graphs;
    const auto capture_variant = [&](std::uint32_t batch, std::uint32_t width, bool tree, bool stock, bool answer = false) {
        stage_startup_call(batch, width, tree);
        // One eager call loads every kernel of the shape; the capture then repeats its launches without running them.
        enqueue_decode(batch, width, true, tree, 0, kTargetLayers, stock, answer);
        device_.synchronize();
        auto call = std::make_unique<CallGraph>();
        for (std::size_t part = 0; part < call->parts.size(); ++part) {
            auto& [definition, executable] = call->parts[part];
            const std::uint32_t begin = part == 0 ? 0 : CallGraph::kFirstLayers, end = part == 0 ? CallGraph::kFirstLayers : kTargetLayers;
            definition.capture(device_.stream, [&] { enqueue_decode(batch, width, true, tree, begin, end, stock, answer); });
            executable.instantiate(definition);
            executable.upload(device_.stream);
        }
        return call;
    };
    const auto captured = [&](std::uint32_t batch, std::uint32_t width, bool tree) {
        auto call = capture_variant(batch, width, tree, false);
        if (plan_.spec.dynamic_lora) { call->stock = capture_variant(batch, width, tree, true); }
        return call;
    };
    for (const std::uint32_t width : widths_) {
        for (std::uint32_t batch = 1; batch <= plan_.spec.lanes; ++batch) { graphs.push_back(captured(batch, width, false)); }
    }
    for (std::uint32_t i = 0; i < plan_.spec.prompt_graphs(); ++i) {
        const auto width = ProgramSpec::kFirstPrompt + i;
        auto graph = std::make_unique<CallGraph>();
        TrunkCall call;
        call.width      = width;
        call.words      = {static_cast<int*>(plan_.prompt_words.bind(backing_).data), width};
        call.tables     = static_cast<const int*>(plan_.state.tables.bind(backing_).data);
        call.replayed   = true;
        // Narrow replays can otherwise split across the whole context
        // even when only a few pages are populated.
        call.whole      = width <= 16;
        call.logits     = logits(4);
        call.taps       = taps();
        call.terms      = plan_.spec.terms;
        call.head_terms = plan_.spec.head_terms;
        call.int8_scores = plan_.spec.int8_scores;
        call.pv8        = plan_.spec.pv8;
        call.a8         = plan_.spec.a8;
        call.mlp_terms  = plan_.spec.mlp_terms;
        call.fine_terms = call.mlp_terms == 3;
        call.selection  = TrunkCall::Selection::Stock;
        for (std::size_t part = 0; part < graph->parts.size(); ++part) {
            auto& [definition, executable] = graph->parts[part];
            call.begin = part ? CallGraph::kFirstLayers : 0;
            call.end = part ? kTargetLayers : CallGraph::kFirstLayers;
            definition.capture(device_.stream, [&] {
                trunk_.enqueue(call, plan_.state, backing_, plan_.workspace.bind(backing_), device_.stream);
            });
            executable.instantiate(definition);
            executable.upload(device_.stream);
        }
        graphs.push_back(std::move(graph));
    }
    if (plan_.spec.captures_answer()) {
        graphs.push_back(capture_variant(1, ProgramSpec::kAnswerColumns, false, true, true));
    }
    graphs_ = std::move(graphs);
    std::vector<std::uint32_t> tree_columns;
    for (const std::uint32_t rows : tree_call_rows(plan_.spec)) {
        tree_graphs_.push_back(captured(rows, kRowColumns, true));
        tree_columns.push_back(rows * kRowColumns);
    }
    constexpr std::array<std::uint32_t, 1> kWhole{DFlash2Drafter::kDrafts};
    if (drafter_) {
        drafter_->capture(taps(), widths_, tree_columns, plan_.spec.trees() ? std::span<const std::uint32_t>(kDraftDepths) : std::span<const std::uint32_t>(kWhole),
                          device_.stream);
    }
    device_.synchronize();
    const auto memory = graph_memory(before, vram.query(), true);
    if (memory.spilled) { throw GraphMemoryExhausted("Muse Glimmer: the CUDA graphs spilled to system memory"); }
    graph_bytes_ = memory.bytes;
    if (policy_) { measure_rounds(); }
}

// ---- lanes -------------------------------------------------------------------------------------------

bool Program::valid(SequenceHandle s) const noexcept {
    return s.owner == this && s.lane < lanes_.size() && lanes_[s.lane].active && lanes_[s.lane].epoch == s.epoch;
}

Lane& Program::lane(SequenceHandle s) {
    if (!valid(s)) { throw std::logic_error("Muse Glimmer: a stale sequence"); }
    return lanes_[s.lane];
}

void Program::require_idle(const char* what) const {
    if (pending_ != 0) { throw std::logic_error(std::string("Muse Glimmer: ") + what + " over an uncommitted round"); }
}

void Program::sync() {
    if (clock_ != nullptr) { clock_->begin_wait(); }
    device_.synchronize();
    filling_ = false;
    if (clock_ != nullptr) { clock_->end_wait(); }
}

void Program::clear_counts(std::uint32_t slot) {
    const Tensor counts = plan_.counts.bind(backing_).slice(1, static_cast<int>(slot), 1);
    CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device_.stream));
}

void Program::count(std::uint32_t slot, std::span<const TokenId> tokens) {
    if (!penalized(lanes_[slot].options.sampling)) { return; }
    Tensor counts = plan_.counts.bind(backing_).slice(1, static_cast<int>(slot), 1).view({kVocab});
    for (std::size_t i = 0; i < tokens.size(); i += plan_.spec.chunk) {
        const auto unit = tokens.subspan(i, std::min<std::size_t>(plan_.spec.chunk, tokens.size() - i));
        const auto ids  = plan_.count_ids.bind(backing_).slice(0, 0, static_cast<int>(unit.size()));
        upload_pinned(ids.data, unit.data(), unit.size_bytes(), device_.stream);
        ops::increment_token_counts(ids, counts, device_.stream);
    }
    runtime::testing::penalty_counted().fetch_add(tokens.size(), std::memory_order_relaxed);
}

void Program::recount(std::uint32_t slot) {
    const Lane& l = lanes_[slot];
    if (penalized(l.options.sampling)) { count(slot, runtime::sampled_outputs(l.tokens, l.prompt, l.forced)); }
}

// ---- --dynamic-ablation ------------------------------------------------------------------------------

namespace {

// The prompt with a cut request's cache keys: its state is never a stock request's.
std::shared_ptr<const PreparedPromptData> cut_prompt(const PreparedPromptData& prompt) {
    auto out          = std::make_shared<PreparedPromptData>(prompt);
    out->block_extras = ablate::cut_extras(std::move(out->block_extras), out->token_ids.size());
    out->block_hashes = pc::block_lookup_hashes(out->token_ids, out->block_extras);
    return out;
}

} // namespace

void Program::start_gate(ablate::Gate gate) {
    if (!plan_.spec.gated || gate_ || prefix_ || turn_tokens_.open < 0 || turn_tokens_.user < 0 || turn_tokens_.end < 0 ||
        gate.layers.empty() || gate.weights.size() != gate.layers.size() ||
        gate.direction.size() != gate.layers.size() * std::size_t{kTargetHiddenSize} ||
        std::ranges::any_of(gate.layers, [](std::uint32_t layer) { return layer >= kTargetLayers; })) {
        throw std::logic_error("Muse Glimmer: a gate that does not fit the Program");
    }
    const std::size_t values = kProbeColumns * gate.layers.size() * std::size_t{kTargetHiddenSize};
    probe_                   = DeviceBuffer(values * sizeof(std::uint16_t));
    probe_host_.resize(values);
    probe_columns_.reserve(kProbeColumns);
    gate_ = std::move(gate);
}

std::vector<ablate::GateTurn> Program::user_turns(const PreparedPromptData& prompt) const {
    std::vector<ablate::TurnMedia> media;
    for (std::size_t i = 0; i < prompt.media_keys.size(); ++i) {
        media.push_back({(*prompt.media)[i].positions.front(), prompt.media_keys[i]});
    }
    std::vector<ablate::GateTurn> out;
    for (const ablate::UserTurnEnd& turn : ablate::user_turn_ends(std::span<const TokenId>(prompt.token_ids), turn_tokens_, media,
                                                                  [](std::uint64_t, std::uint64_t through) { return through; })) {
        out.push_back({turn.position, turn.key});
    }
    return out;
}

std::span<const std::uint32_t> Program::probe_columns(const Lane& l, std::uint32_t& count) {
    probe_columns_.clear();
    if (!gate_ || !l.gate.undecided()) { return {}; }
    if (*l.gate.limit() < l.processed) { throw std::logic_error("Muse Glimmer: a prompt call past a user message the gate has not read"); }
    for (std::size_t t = l.gate.first; t < l.gate.turns.size() && l.gate.turns[t].position < l.processed + count; ++t) {
        if (probe_columns_.size() == kProbeColumns) { // a call's width changes no bit
            count = probe_columns_.back() + 1;
            break;
        }
        probe_columns_.push_back(l.gate.turns[t].position - l.processed);
    }
    return probe_columns_;
}

bool Program::read_gate(Lane& l, std::size_t columns) {
    const std::size_t stride = gate_->layers.size() * std::size_t{kTargetHiddenSize};
    CUDA_CHECK(cudaMemcpyAsync(probe_host_.data(), probe_.p, columns * stride * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                               device_.stream));
    sync();
    for (std::size_t c = 0; c < columns && l.gate.undecided(); ++c) {
        // A non-finite score counts as below the threshold; the request's own check of its logits fails it.
        (void)ablate::record_gate_score(l.gate, ablate::gate_score(*gate_, probe_host_.data() + c * stride, kTargetHiddenSize), *gate_,
                                        gate_table_);
    }
    if (!l.gate.cut()) { return false; }
    l.source = cut_prompt(*l.source);
    return true;
}

std::vector<std::byte> Program::gate_scores() const {
    return !gate_ ? std::vector<std::byte>{} : ablate::save_gate_scores(*gate_, gate_table_);
}

// ---- requests ----------------------------------------------------------------------------------------

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    std::shared_ptr<const PreparedPromptData> data = std::move(prompt).take();
    if (!data || data->token_ids.empty() || data->token_ids.size() > plan_.spec.context ||
        !std::ranges::all_of(data->token_ids, valid_token) || !std::ranges::all_of(options.readout_tokens, valid_token)) {
        throw std::invalid_argument("Muse Glimmer needs a prompt of valid tokens within the context");
    }
    if (data->media && !vision_) { throw std::invalid_argument("Muse Glimmer: image and video input needs --vision"); }
    const auto count = static_cast<std::uint32_t>(data->token_ids.size());
    // The last emitted token never enters the model.
    const std::uint32_t capacity = plan_.spec.context - count + 1;
    const runtime::RequestPlanSummary limits{
        .prompt_tokens           = count,
        .requested_output_tokens = options.requested_output_tokens,
        .effective_output_tokens = std::min(capacity, options.requested_output_tokens),
        .effective_limit_reason  = capacity < options.requested_output_tokens ? FinishReason::ContextCapacity
                                                                              : FinishReason::OutputLimit,
        .publish_continuation    = false,
        .publish_endpoint        = false};
    RequestBasePlan plan{std::move(data), options, limits, {}};
    // Raw tokens and the Engine's own background prompts run on the stock model.
    if (gate_ && !options.background && options.templated_thinking) {
        plan.gate = ablate::plan_request_gate(user_turns(*plan.prompt), *options.templated_thinking, *gate_, gate_table_);
        if (plan.gate.cut()) { plan.prompt = cut_prompt(*plan.prompt); }
    }
    return plan;
}

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId id, const SourceCandidate& source,
                                          ResumeState* resume, ExecutionUnitKind, std::uint32_t) {
    if (has_context_transaction() || id.value >= lanes_.size() || lanes_[id.value].active) {
        throw std::logic_error("Muse Glimmer: overlapping binding");
    }
    require_idle("a binding");
    const std::uint32_t prompt = base.limits.prompt_tokens;
    // The positions the request can write: the last emitted token never enters, a verification round overhangs.
    const std::uint32_t extent = prompt + std::max(1U, base.limits.effective_output_tokens) - 1 + plan_.spec.overhang();
    const std::uint32_t target = resume != nullptr ? resume->frontier() : 0;
    // A fresh request binds with its first prompt call and reserve_units() covers each later one. A resumed request holds
    // its whole replay and one round, so it makes new progress before it can be short again.
    const auto header = static_cast<std::uint32_t>(reply_header(base.prompt.get(), base.options).size());
    std::uint32_t end = std::min(prompt + header, source.reused_tokens + plan_.spec.chunk);
    if (resume != nullptr) {
        end = std::max(end, target);
        if (target >= prompt) { end = std::min(extent, target + plan_.width()); }
    }
    const std::uint32_t pages = pages_through(end);
    std::optional<runtime::paged_prefix::QuotePins> pins;
    if (source.quote) {
        // A paused request may find its whole state; a fresh one always computes a token.
        if (!prefix_ || source.reused_tokens == 0 || (resume != nullptr ? source.reused_tokens > target : source.reused_tokens >= prompt)) {
            return {.source_valid = false};
        }
        pins = runtime::paged_prefix::pin_quote(*prefix_, *source.quote, source.reused_tokens);
        if (!pins) { return {.source_valid = false}; }
    }
    const std::uint32_t needed = pages - (pins ? pins->resident : 0);
    if (!make_room(needed)) {
        return {.capacity_possible = pages_through(extent) <= plan_.spec.pages,
                .shortage          = {.main_kv_pages = needed - pool_->available_pages()}};
    }
    auto permit = pool_->reserve(needed);
    if (!permit) { throw std::logic_error("Muse Glimmer: lost the pages of a binding"); }
    Lane next;
    if (resume != nullptr) {
        next            = std::move(resume->saved);
        next.replay_end = target;
        next.processed  = 0;
        next.restart    = false;
    } else {
        next.source  = base.prompt;
        next.gate    = base.gate;
        next.prompt  = prompt;
        next.reused  = source.reused_tokens;
        next.options = base.options;
        if (prefix_ && base.prompt->reusable && base.options.allow_prefix_reuse) { next.cached = 0; }
        next.media = base.prompt->media;
        next.tokens.reserve(static_cast<std::size_t>(prompt) + base.limits.effective_output_tokens);
        next.tokens.assign(base.prompt->token_ids.begin(), base.prompt->token_ids.end());
        next.draws.reserve(next.options.constraint.steps.size());
        if (drafter_ || plan_.spec.copies != 0) {
            auto& stats        = next.speculation;
            stats.enabled      = true;
            stats.backend      = drafter_ ? SpeculativeBackend::DFlash2 : SpeculativeBackend::None;
            stats.draft_window = plan_.spec.drafts;
            stats.accepted_per_position.resize(plan_.spec.overhang());
            stats.rounds_by_draft_length.resize(std::max(plan_.spec.drafts, plan_.spec.copies));
        }
    }
    next.pages.reserve(pages_through(extent));
    next.permit = std::move(*permit);
    if (prefix_) { prefix_->order_lane_reuse(id.value); } // the last request's end may still be copied out of the rings
    if (penalized(next.options.sampling)) { clear_counts(id.value); }
    clear_unpackable(id.value);
    if (gate_) {
        auto* const bytes = static_cast<std::uint8_t*>(plan_.cut_lanes.bind(backing_).data);
        CUDA_CHECK(cudaMemsetAsync(bytes + id.value, next.gate.cut() ? 1 : 0, 1, device_.stream));
    }
    plan_prefix(next, source, target);
    if (source.quote) {
        restore_prefix(next, id.value, source, resume != nullptr);
        pins->path.release(); // the lane's path holds them now
    }
    if (!indexes_.empty()) {
        next.indexed     = 0;
        next.fresh_index = true;
    }
    // From the first binding on: a resume goes on with its request's record. Last, since the restore can throw.
    static_cast<runtime::paged_prefix::Publication&>(next.prefix) =
        resume != nullptr ? ledger_.resume(std::move(resume->published)) : runtime::paged_prefix::Publication{.saves = ledger_.saves()};
    next.epoch       = ++epoch_;
    next.active      = true;
    lanes_[id.value] = std::move(next);
    binding_         = SequenceHandle{this, id.value, epoch_};
    if (Lane& bound = lanes_[id.value]; resume != nullptr && bound.processed == target) { // nothing to replay
        bound.replay_end = 0;
        recount(id.value);
    }
    return {.reserved = true};
}

void Program::clear_unpackable(std::uint32_t slot) {
    if (std::uint32_t* const flags = plan_.state.unpackable_flags(backing_)) {
        CUDA_CHECK(cudaMemsetAsync(flags + slot, 0xFF, sizeof(*flags), device_.stream));
    }
}

std::optional<std::uint32_t> Program::unpackable_at(std::uint32_t slot) {
    const std::uint32_t* const flags = plan_.state.unpackable_flags(backing_);
    if (flags == nullptr) { return std::nullopt; }
    auto* const at = readback().unpackable.data();
    CUDA_CHECK(cudaMemcpyAsync(at, flags + slot, sizeof(*at), cudaMemcpyDeviceToHost, device_.stream));
    sync();
    return *at == ~std::uint32_t{0} ? std::nullopt : std::optional(*at);
}

ContextProgress Program::poll_context(runtime::CancellationFlagView cancel) {
    ContextProgress result{.advanced = true, .complete = true, .published = !cancel.requested()};
    if (binding_) {
        const SequenceHandle s = *std::exchange(binding_, std::nullopt);
        Lane& l                = lane(s);
        if (result.published) {
            result.sequence  = s;
            result.replaying = l.replay_end > l.processed;
        } else {
            release_prefix(l);
            l = {};
        }
    } else if (pause_) {
        result.kind = ContextProgress::Kind::Pause;
        const auto slot = pause_->lane;
        Lane& l         = lane(*std::exchange(pause_, std::nullopt));
        result.request_timings     = l.timings;
        result.request_speculative = l.speculation;
        if (result.published && captures_reply(l, 1)) {
            if (const std::exception_ptr shortage = capture_reply(l, slot, true)) { std::rethrow_exception(shortage); }
        }
        runtime::paged_prefix::CacheLedger::Paused published;
        release_prefix(l, result.published ? &published : nullptr);
        if (result.published) {
            l.pages.clear();
            l.mapped.clear(); // the resumed lane maps its own
            l.permit.release();
            result.paused.emplace(ResumeState{std::move(l), std::move(published)});
        }
        l = {};
    } else {
        return {};
    }
    return result;
}

std::uint32_t Program::pause_replay_tokens(SequenceHandle s) const noexcept {
    if (!valid(s)) { return 0; }
    // What the resume is expected to restore: the deepest snapshot below the frontier that this binding used or captured.
    const Lane& l = lanes_[s.lane];
    if (captures_reply(l, 1)) { return 0; }
    const auto end  = std::max(l.processed, l.replay_end);
    const auto kept = l.prefix.deepest();
    return end - (kept < end ? kept : 0);
}

bool Program::start_pause(SequenceHandle s, runtime::ExecutionTiming*) {
    if (!valid(s) || pending_ != 0 || has_context_transaction()) { return false; }
    pause_ = s;
    return true;
}

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units, runtime::ReserveMode mode) {
    require_idle("a reservation");
    for (const ExecutionUnit& unit : units) {
        Lane& l           = lane(unit.sequence);
        std::uint32_t end = 0;
        switch (unit.kind) {
        case ExecutionUnitKind::Prefill:
            end = std::min(l.prompt + static_cast<std::uint32_t>(reply_header(l).size()), l.processed + plan_.spec.chunk);
            break;
        case ExecutionUnitKind::Replay: end = l.replay_end; break;
        // The pending inputs, then a round at its full width whatever the row's budget.
        case ExecutionUnitKind::Decode: end = static_cast<std::uint32_t>(l.tokens.size()) + plan_.spec.overhang(); break;
        // Control only extends the host's tokens: the decode after it reserves them with its own round.
        case ExecutionUnitKind::Control:
        case ExecutionUnitKind::Normalize: continue;
        }
        const std::uint32_t need = pages_through(end);
        const std::uint32_t have = static_cast<std::uint32_t>(l.pages.size()) + l.permit.pages();
        if (need <= have) { continue; }
        const std::uint32_t more = need - have;
        if (mode == runtime::ReserveMode::Reclaim) { (void)make_room(more); }
        if (const auto free = pool_->available_pages(); free < more) {
            return {.shortage = {.main_kv_pages = more - free}};
        }
        pool_->resize_reservation(l.permit, l.permit.pages() + more);
    }
    return {.reserved = true};
}

runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> rows, std::span<const TokenId> tokens,
                                                       std::uint32_t stride, std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming* failed) {
    runtime::ExecutionTimingRecorder time(runtime::ExecutionTimingPhase::Submit, failed);
    require_idle("control tokens");
    if (stride == 0 || tokens.size() != rows.size() * stride || !std::ranges::all_of(tokens, valid_token)) {
        throw std::logic_error("Muse Glimmer: an invalid control span");
    }
    for (const SequenceHandle s : rows) {
        if (!within_plan(lane(s).tokens.size() + stride <= static_cast<std::size_t>(plan_.spec.context) + 1)) {
            throw PlanExceeded("Muse Glimmer: control tokens beyond the context");
        }
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto span = tokens.subspan(i * stride, stride);
        Lane& l         = lane(rows[i]);
        for (std::uint32_t j = 0; j < stride; ++j) { l.forced.push_back(static_cast<std::uint32_t>(l.tokens.size()) + j); }
        l.tokens.insert(l.tokens.end(), span.begin(), span.end());
    }
    return time.finish();
}

CommitResult Program::commit(PendingBatch&& batch, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming* failed) {
    runtime::ExecutionTimingRecorder time(runtime::ExecutionTimingPhase::Submit, failed);
    if (pending_ == 0 || batch.owner_ != this || batch.serial_ != pending_ || batch.rows_ != decisions.size()) {
        throw std::logic_error("Muse Glimmer: a stale round");
    }
    // Every decision is checked before any row is published.
    for (std::size_t i = 0; i < decisions.size(); ++i) {
        const auto& d         = decisions[i];
        const auto licensed   = static_cast<std::uint32_t>(batch.licensed_[i]);
        const bool row_failed = batch.failures_[i] != runtime::PendingRowFailure::None;
        (void)lane(batch.sequences_[i]);
        const bool released = d.cancelled || d.failed;
        if ((d.cancelled && d.failed) || (!d.cancelled && d.failed != row_failed) ||
            (released ? d.accepted_tokens != 0
                      : d.accepted_tokens == 0 || d.accepted_tokens > licensed ||
                            (!d.terminal && d.accepted_tokens != licensed))) {
            throw std::logic_error("Muse Glimmer: an invalid decision for a round");
        }
    }
    std::array<DFlash2Drafter::Commit, kMaxLanes> columns{};
    std::array<DFlash2Drafter::Path, kMaxLanes> paths{};
    const bool trees = batch.paths_.columns != 0;
    CommitResult result;
    result.row_count   = decisions.size();
    bool enters        = false;
    const bool decoded = !batch.prefill_;
    for (std::size_t i = 0; i < decisions.size(); ++i) {
        const auto& d          = decisions[i];
        const SequenceHandle s = batch.sequences_[i];
        Lane& l                = lane(s);
        CommitRow& row         = result.rows[i];
        auto& stats            = l.speculation;
        const std::uint32_t matched =
            std::min(d.accepted_tokens, static_cast<std::uint32_t>(std::max(batch.licensed_[i] - 1, 0)));
        if (batch.offered_[i] != 0) {
            ++stats.rounds;
            stats.drafted_tokens += batch.offered_[i];
            stats.accepted_tokens += matched;
            const auto& drafted = batch.paths_;
            using Mark          = PendingBatch::Paths::Mark;
            const auto marked   = [&](std::uint8_t mark) { // the accepted drafts that carry it
                return static_cast<std::uint64_t>(std::count_if(drafted.marks[i].begin() + 1, drafted.marks[i].begin() + 1 + matched, [&](std::uint8_t m) { return (m & mark) != 0; }));
            };
            if (trees && drafted.copied[i] != 0) {
                ++stats.ngram_rounds;
                stats.ngram_drafted_tokens += drafted.copied[i];
                stats.ngram_accepted_tokens += marked(Mark::kCopied);
                if (drafted.archived[i]) {
                    ++stats.ngram_archive_rounds;
                    stats.ngram_archive_drafted_tokens += drafted.copied[i];
                    stats.ngram_archive_accepted_tokens += marked(Mark::kArchived);
                }
                if (drafted.copies[i]) {
                    const std::uint64_t second = marked(Mark::kSecond);
                    ++stats.ngram_tree_rounds;
                    stats.ngram_tree_side_rounds += second != 0 ? 1 : 0;
                    stats.ngram_tree_side_accepted_tokens += second;
                }
            } else {
                const std::uint32_t length = trees ? drafted.chain[i] : batch.offered_[i];
                ++stats.rounds_by_draft_length[std::min<std::size_t>(length, stats.rounds_by_draft_length.size()) - 1];
            }
            if (trees && batch.offered_[i] > drafted.chain[i]) {
                const std::uint64_t side = marked(Mark::kSide);
                ++stats.tree_rounds;
                stats.tree_side_rounds += side != 0 ? 1 : 0;
                stats.tree_side_accepted_tokens += side;
            }
            for (std::uint32_t step = 0; step < matched; ++step) { ++stats.accepted_per_position[step]; }
        } else if (stats.enabled && decoded) {
            ++stats.fallback_steps;
        }
        row.timings              = l.timings;
        row.speculative_counters = {stats.rounds, stats.drafted_tokens, stats.accepted_tokens, stats.fallback_steps};
        columns[i]               = {s.lane, l.processed, 0};
        if (d.cancelled || d.failed) {
            row.speculative = std::move(stats);
            row.disposition = d.cancelled ? runtime::CommitDisposition::CancelledReleased
                                          : runtime::CommitDisposition::FailedReleased;
            release_prefix(l);
            l = {};
            continue;
        }
        const auto tokens = batch.tokens().subspan(i * batch.width_, d.accepted_tokens);
        l.tokens.insert(l.tokens.end(), tokens.begin(), tokens.end());
        if (!d.terminal) { count(s.lane, tokens); }
        if (decoded) {
            // The anchor and the accepted drafts before the last token entered the model.
            columns[i].count = d.accepted_tokens;
            l.processed += d.accepted_tokens;
            enters = true;
        } else {
            // The header's tokens before the last one entered with the prompt.
            l.headed = d.accepted_tokens - 1;
            l.processed += l.headed;
        }
        if (!l.options.constraint.empty()) {
            draws_[i].token = tokens.front();
            l.draws.push_back(std::move(draws_[i]));
        }
        if (d.terminal) { row.disposition = runtime::CommitDisposition::Finishable; }
    }
    if (drafter_ && enters && batch.control_) {
        // The pending control inputs precede the anchor. Rejected header
        // columns must not displace any live drafter context.
        const auto& c = columns[0];
        drafter_->append(c.lane, c.first - batch.control_, c.count + batch.control_, taps(), device_.stream);
    } else if (drafter_ && enters && trees) {
        for (std::size_t i = 0; i < decisions.size(); ++i) {
            paths[i] = {columns[i].lane, columns[i].first, batch.paths_.first[i], std::span(batch.paths_.of[i]).first(columns[i].count)};
        }
        drafter_->commit_paths(std::span(paths).first(decisions.size()), taps(), batch.paths_.columns, device_.stream);
    } else if (drafter_ && enters) {
        drafter_->commit(std::span(columns).first(decisions.size()), taps(), batch.width_, device_.stream);
    } else if (drafter_) {
        drafter_->forget_projection(); // every row ended: no later round's columns are the ones projected (IC-D285)
    }
    pending_      = 0;
    batch.owner_  = nullptr;
    batch.rows_   = 0;
    result.timing = time.finish();
    return result;
}

DiscardResult Program::abort_pending(PendingBatch&& batch) noexcept {
    if (pending_ == 0 || batch.owner_ != this || batch.serial_ != pending_) { return {}; }
    pending_     = 0;
    batch.owner_ = nullptr;
    if (drafter_) { drafter_->forget_projection(); }
    return {runtime::ConsumeStatus::Consumed, std::exchange(batch.rows_, 0)};
}

FinishResult Program::end(SequenceHandle s, bool keep) noexcept {
    FinishResult result;
    if (!valid(s)) { return result; }
    Lane& l                  = lanes_[s.lane];
    result.status            = runtime::ConsumeStatus::Consumed;
    result.timings           = l.timings;
    result.speculative       = std::move(l.speculation);
    result.constrained_draws = std::move(l.draws);
    if (gate_) { result.ablation_gate = ablate::gate_decision(l.gate, *gate_); }
    // A block's worth of tokens pays for the snapshot's copy. A decision (publish_endpoint) has no next turn.
    if (keep && l.options.publish_endpoint && captures_reply(l, runtime::prefix_cache::kBlockTokens)) { result.device_error = capture_reply(l, s.lane); }
    l.prefix.finished = keep;
    release_prefix(l);
    result.cache_created_prompt_tokens = l.cached;
    l = {};
    return result;
}

void Program::fail_all_cleanup() noexcept {
    if (drafter_) { drafter_->forget_projection(); }
    pending_ = 0;
    clock_   = nullptr;
    binding_.reset();
    pause_.reset();
    for (Lane& l : lanes_) {
        release_prefix(l);
        l = {};
    }
}

bool Program::recover_after_failure(runtime::RecoveryCause cause) noexcept {
    struct Steps {
        Program& p;
        void open_gates() {} // no round of this family waits for the host behind a gate
        bool needs_refill(runtime::RecoveryCause) const { return false; } // every weight stays resident
        void forget_loans() {}
        bool wait() {
            const auto calls = cudaStreamSynchronize(p.device_.stream), copies = cudaStreamSynchronize(p.device_.transfer_stream);
            return calls == cudaSuccess && copies == cudaSuccess;
        }
        void release_requests(runtime::RecoveryCause) { p.fail_all_cleanup(); }
        void forget_rounds() {} // fail_all_cleanup's
        bool reset_services() { return true; }
        bool rebuild_stores(runtime::RecoveryCause why, bool) {
            if (why == runtime::RecoveryCause::MemoryShortage && p.prefix_) { p.ledger_.rebuild(*p.prefix_); }
            return true;
        }
    };
    return runtime::recover_program(Steps{*this}, cause);
}

// ---- accounting --------------------------------------------------------------------------------------

PhysicalUsage Program::physical_usage() const noexcept {
    PhysicalUsage usage;
    usage.capacity.state_slots   = plan_.spec.lanes;
    usage.capacity.main_kv_pages = plan_.spec.pages;
    usage.occupied.main_kv_pages = pool_->allocated_pages() + pool_->reserved_pages();
    for (const Lane& l : lanes_) { usage.occupied.state_slots += l.active ? 1U : 0U; }
    return usage;
}

MemoryUsage Program::memory_usage() const noexcept {
    MemoryUsage usage;
    usage.host.weights       = host_weight_bytes_;
    usage.device.weights     = weight_bytes_;
    usage.device.adapter     = trunk_.adapter_bytes();
    usage.device.drafter     = draft_weight_bytes_ + (drafter_ ? drafter_->allocated_bytes() : 0);
    usage.device.kv          = plan_.state.pool.payload_bytes() + plan_.state.tables.region.bytes;
    usage.device.kv_used     = static_cast<std::uint64_t>(pool_->allocated_pages()) * page_group_bytes(plan_.spec.kv);
    usage.device.state       = plan_.state.ring_bytes();
    usage.device.workspace   = plan_.bytes - usage.device.kv - usage.device.state;
    if (vision_) {
        usage.device.workspace += vision_->workspace_bytes();
        usage.device.staging = vision_->staging_bytes();
    }
    usage.device.cuda_graphs = graph_bytes_;
    usage.device.reserved    = graph_allowance_ > graph_bytes_ ? graph_allowance_ - graph_bytes_ : 0;
    if (prefix_) {
        const CacheStats stats  = hybrid_stats();
        const auto cached       = stats.device_evictable_blocks * page_group_bytes(plan_.spec.kv);
        usage.host.prefix       = prefix_->pinned_bytes();
        usage.host.prefix_used  = (stats.host_slabs - stats.host_free_slabs) * stats.host_slab_bytes;
        usage.device.prefix     = cached;
        usage.device.kv        -= cached;
        usage.device.kv_used   -= std::min<std::uint64_t>(usage.device.kv_used, cached);
    }
    return usage;
}

MemorySummary Program::memory_summary() const noexcept {
    MemorySummary m;
    const std::size_t sequence  = plan_.state.pool.payload_bytes() + plan_.state.tables.region.bytes + plan_.state.ring_bytes();
    const std::size_t vision = vision_ ? vision_->workspace_bytes() + vision_->staging_bytes() : 0;
    const std::size_t workspace = plan_.bytes - sequence + vision;
    const std::size_t weights   = weight_bytes_ + draft_weight_bytes_;
    m.device                      = device_.device;
    m.max_context                 = plan_.spec.context;
    m.kv_cache                    = plan_.spec.kv;
    m.kv_capacity                 = plan_.spec.pages * kPageTokens;
    m.kv_capacity_page_groups     = plan_.spec.pages;
    m.kv_capacity_max_page_groups = plan_.spec.pages;
    m.weights                     = {weights, weights, weights};
    m.sequence                    = {sequence, sequence, sequence};
    m.workspace                   = {workspace, workspace, workspace};
    m.adapter_bytes               = trunk_.adapter_bytes();
    m.runtime_reservation_bytes   = plan_.bytes + vision + (drafter_ ? drafter_->allocated_bytes() : 0);
    m.kv_capacity_increment_bytes = page_group_bytes(plan_.spec.kv);
    m.kv_payload_bytes            = plan_.state.pool.payload_bytes();
    m.cuda_graph_allowance_bytes  = graph_allowance_;
    m.cuda_graph_measured_bytes   = graph_bytes_;
    return m;
}

} // namespace infernix::models::muse_glimmer
