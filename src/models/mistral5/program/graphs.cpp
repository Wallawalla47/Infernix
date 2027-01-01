#include "models/mistral5/program/program.h"

#include "core/vram_budget.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::mistral5 {

DecodeGraphExecutable& Program::graph(int batch, int width, int bound, bool copied, bool tree, bool stock) {
    auto& family = stock ? stock_graphs_ : graphs_;
    const int variants = plan_.context > 2048 ? 2 : 1;
    if (tree) {
        const int chains = decode_graph_count(plan_.lanes, plan_.chain_drafts(), plan_.ready_drafts(), plan_.context);
        const int widths = std::min(plan_.tree_drafts(), plan_.context - 2);
        return family.at(chains + ((batch - 2) * widths + width - 2) * variants + (bound > 2048));
    }
    if (copied && batch == 2) {
        const int others = decode_graph_count(plan_.lanes, plan_.chain_drafts(), plan_.ready_drafts(), plan_.context,
                                              plan_.paths, plan_.tree_drafts());
        const auto depths = plan_.pair_copies();
        const auto at = std::ranges::find(depths, width - 1) - depths.begin();
        return family.at(others + at * variants + (bound > 2048));
    }
    if (copied) {
        const int chains = decode_graph_count(plan_.lanes, plan_.chain_drafts(), 0, plan_.context);
        return family.at(chains + (width - 2) * variants + (bound > 2048));
    }
    return family.at(((width - 1) * plan_.lanes + batch - 1) * variants + (bound > 2048));
}

void Program::start_graphs(VramBudgetSource& vram, std::uint64_t allowance) {
    if (!plan_.generation || model_.lossless || !graphs_.empty()) { throw std::logic_error("invalid Nano capture"); }
    const auto stream = device_.stream;
    graphs_.resize(decode_graph_count(plan_.lanes, plan_.chain_drafts(), plan_.ready_drafts(), plan_.context,
                                      plan_.paths, plan_.tree_drafts(), 0, false, static_cast<int>(plan_.pair_copies().size())));
    if (model_.dynamic_lora) { stock_graphs_.resize(graphs_.size()); }
    graph_allowance_ = allowance;
    device_.synchronize();
    const auto before = vram.query();
    const auto table = plan_.pages.bind(backing_);
    auto capture_variant = [&](int batch, int width, int bound, bool copied, bool tree, int stage, bool stock) {
        const bool proposal = stage >= 0;
        const auto columns = batch * width;
        const auto slots = plan_.append.bind(backing_).slice(0, 0, columns);
        const SparseMqaCall sparse{
            .batch = {.block_tables = table, .table_rows = plan_.rows.bind(backing_).slice(0, 0, batch),
                      .positions = plan_.locations.bind(backing_).slice(0, 0, columns),
                      .batch = batch, .width = width, .context_bound = bound},
            .index_tables = table, .index_slots = slots, .blocked_slots = slots, .max_context = plan_.context,
            .every_key = plan_.every_key.bind(backing_)};
        const auto free_before = trace_ ? vram.query().device_free : 0;
        DecodeGraphDefinition definition;
        definition.capture(stream, [&] {
            if (proposal) {
                (void)propose(sparse, false, stage ? proposal_end(stage - 1, plan_.drafts) : 0,
                              proposal_end(stage, plan_.drafts));
                return;
            }
            // The decode table is initialized to -1, including the
            // unreserved suffix on every subsequent upload. A graph
            // can read all 16 entries even when the pool is full.
            forward_body(sparse, state_.recurrent, true, true,
                         cache_ ? runtime::expert_offload::ExpertResidency::kLandingSlots : 0, {}, {}, false, false,
                         copied, {}, tree, false, stock);
        });
        auto& exec = proposal ? proposals_.emplace_back() : graph(batch, width, bound, copied, tree, stock);
        exec.instantiate(definition);
        exec.upload(stream);
        if (trace_ && !proposal) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            using Family = runtime::expert_offload::RouteTraceGraph;
            trace_->graph(width == 1 ? Family::Decode : Family::Verify, batch, width, free_before,
                          vram.query().device_free);
        }
    };
    auto capture = [&](int batch, int width, int bound, bool copied = false, bool tree = false, int stage = -1) {
        capture_variant(batch, width, bound, copied, tree, stage, false);
        if (model_.dynamic_lora && stage < 0) { capture_variant(batch, width, bound, copied, tree, stage, true); }
    };
    for (int w = 1; w <= plan_.chain_drafts() + 1 && w < plan_.context; ++w) {
        for (int b = 1; b <= plan_.lanes; ++b) {
            capture(b, w, std::min(2048, plan_.context));
            if (plan_.context > 2048) { capture(b, w, plan_.context); }
        }
    }
    for (int stage = 0; stage < plan_.stages() && plan_.drafts + 1 < plan_.context; ++stage) {
        capture(1, plan_.drafts + 1, std::min(2048, plan_.context), false, false, stage);
        if (plan_.context > 2048) { capture(1, plan_.drafts + 1, plan_.context, false, false, stage); }
    }
    for (int w = 2; w <= plan_.ready_drafts() + 1 && w < plan_.context; ++w) {
        capture(1, w, std::min(2048, plan_.context), true);
        if (plan_.context > 2048) { capture(1, w, plan_.context, true); }
    }
    for (int b = 2; b <= plan_.paths; ++b) {
        for (int w = 2; w <= plan_.tree_drafts() + 1 && w < plan_.context; ++w) {
            capture(b, w, std::min(2048, plan_.context), true, true);
            if (plan_.context > 2048) { capture(b, w, plan_.context, true, true); }
        }
    }
    for (const int k : plan_.pair_copies()) {
        capture(2, k + 1, std::min(2048, plan_.context), true);
        if (plan_.context > 2048) { capture(2, k + 1, plan_.context, true); }
    }
    if (plan_.mtp && plan_.lanes == 1) {
        // The tables and positions of the round just verified still name its columns.
        for (int w = 2; w <= plan_.drafts + 1 && w < plan_.context; ++w) {
            DecodeGraphDefinition definition;
            definition.capture(stream, [&] {
                const auto at = plan_.locations.bind(backing_).slice(0, 0, w - 1);
                const bool identity = identity_drafts();
                const auto slots = identity ? at : plan_.append.bind(backing_).slice(0, 0, w - 1);
                const auto pages = identity ? plan_.positions.bind(backing_).slice(0, 0, plan_.pages_per_lane)
                                                  .view({plan_.pages_per_lane, 1}) : table;
                const SparseMqaCall pairs{
                    .batch = {.block_tables = pages, .table_rows = plan_.rows.bind(backing_).slice(0, 0, 1),
                              .positions = at, .batch = 1, .width = w - 1, .context_bound = plan_.context},
                    .index_tables = pages, .index_slots = slots, .max_context = plan_.context,
                    .every_key = plan_.every_key.bind(backing_)};
                store_pairs(pairs, w, 0);
            });
            auto& exec = histories_.emplace_back();
            exec.instantiate(definition);
            exec.upload(stream);
        }
    }
    if (plan_.mtp && plan_.auto_drafts && plan_.lanes == 2 && plan_.context > 2) {
        // A two-row, one-draft verification already mapped both anchor
        // columns. Capture their accepted successors independently so a
        // rejected or cancelled row never advances its draft history.
        for (int row = 0; row < 2; ++row) {
            DecodeGraphDefinition definition;
            definition.capture(stream, [&] {
                const int offset = row * 2;
                const SparseMqaCall pair{
                    .batch = {.block_tables = table, .table_rows = plan_.rows.bind(backing_).slice(0, row, 1),
                              .positions = plan_.locations.bind(backing_).slice(0, offset, 1),
                              .batch = 1, .width = 1, .context_bound = plan_.context},
                    .index_tables = table, .index_slots = plan_.append.bind(backing_).slice(0, offset, 1),
                    .max_context = plan_.context, .every_key = plan_.every_key.bind(backing_)};
                store_pairs(pair, 2, offset);
            });
            auto& exec = pair_histories_[row];
            exec.instantiate(definition);
            exec.upload(stream);
        }
    }
    const auto capture_prompt = [&](int width, bool prompt, bool tap = false) {
        // page_call supplies fixed-address positions, slots and table rows.
        // Embedding and draft history stay outside, as for eager replay.
        const auto slots = plan_.append.bind(backing_).slice(0, 0, width);
        const SparseMqaCall close{
            .batch = {.block_tables = table, .table_rows = plan_.rows.bind(backing_).slice(0, 0, 1),
                      .positions = plan_.locations.bind(backing_).slice(0, 0, width),
                      .batch = 1, .width = width, .context_bound = std::min(2048, plan_.context)},
            .index_tables = table, .index_slots = slots, .blocked_slots = slots, .max_context = plan_.context,
            .every_key = plan_.every_key.bind(backing_)};
        DecodeGraphDefinition definition;
        definition.capture(stream, [&] {
            std::array<GdpState, 32> sequence;
            const auto recurrent = prompt_state(0, sequence);
            std::array<GdpState, 32> tail;
            std::array<TrunkCall::Segment, 2> pair;
            auto sparse = close;
            if (tap) {
                const int lead = width - 1;
                const auto segment = [&](int at, int columns) {
                    auto part = close;
                    part.batch.width = columns;
                    part.batch.positions = close.batch.positions.slice(0, at, columns);
                    part.index_slots = part.blocked_slots = slots.slice(0, at, columns);
                    return part;
                };
                pair[0] = {.first = 0, .columns = lead, .recurrent = recurrent, .sparse = segment(0, lead)};
                pair[1] = {.first = lead, .columns = 1, .recurrent = tail_views(recurrent, tail),
                           .sparse = segment(lead, 1), .initial = recurrent};
                sparse = pair[0].sparse;
                sparse.batch.width = width;
            }
            forward_body(sparse, recurrent, false, true, 0, prompt_rows(PromptRows::Embeddings, width), {},
                         false, prompt, false, std::span(pair).first(tap ? 2 : 0), false, false, false);
        });
        auto& exec = graphs_.emplace_back();
        exec.instantiate(definition);
        exec.upload(stream);
    };
    if (plan_.captures_close()) {
        if (captures_taps()) {
            for (int width = kFirstTapGraph; width <= kLastTapGraph; ++width) {
                capture_prompt(width, true, true);
            }
        }
        if (prompt_graphs(plan_.context, plan_.chunk)) {
            for (int width = kFirstPromptGraph; width <= kLastPromptGraph; ++width) {
                capture_prompt(width, true);
            }
            capture_prompt(1, true);
        }
        capture_prompt(2, false);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto memory = graph_memory(before, vram.query(), true);
    if (memory.spilled) { throw GraphMemoryExhausted("Mistral 5 CUDA graphs spilled to system memory"); }
    graph_bytes_ = memory.bytes;
}

} // namespace infernix::models::mistral5
