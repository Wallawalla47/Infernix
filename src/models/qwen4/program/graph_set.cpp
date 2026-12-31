// Qwen3.8-Flash-Next's CUDA graph set captured at the end of startup (candidates §23 NU-04, design §19.3.37). At
// its first use (ProgramImpl::replay, §19.3.34) a round's graph would put a 13-14 ms cudaGraphInstantiate on the
// request path of every new batch size, width and draft length. Measured (2026-10-27, ABBA 6 pairs, first request
// in a fresh process): Dense8 MTP one request decode +5.1 % (6 of 6), four requests flat, IQ3_S DFlash2 +1.8 %
// (4 of 6); startup +2.4 s (17-53 graphs), 44-76 MiB of device memory. Here every graph a round may replay is captured
// from the same body functions the rounds call (decode_graph_body, verify_graph_body, commit_body,
// mtp_catch_body, run_mtp_draft_steps, the DFlash2 proposal and context calls), instantiated and uploaded, and
// nothing runs: a graph reads its inputs (the io, the slots and rows, the commit counts, the drafter's io) by
// address when it is launched, so no lane, request or KV state is staged for it, and the first round of a shape
// launches the same executable a first-use capture would have made.

#include "models/qwen4/program/graph_set.h"
#include "models/qwen4/program/graph_first_use.h"
#include "models/qwen4/program/program_impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen4 {

namespace testing {
namespace {
std::atomic<int> startup_capture_override{-1}; // -1: none (startup capture is on)
} // namespace

void set_startup_capture(std::optional<bool> capture) noexcept {
    startup_capture_override.store(capture ? (*capture ? 1 : 0) : -1);
}

std::optional<bool> startup_capture() noexcept {
    const int value = startup_capture_override.load();
    if (value < 0) { return std::nullopt; }
    return value == 1;
}
} // namespace testing

namespace detail {

std::optional<ProgramImpl::GraphSlot> ProgramImpl::graph_slot(const DecodeGraph& graph) const {
    if (&graph == &close_graph_) { return GraphSlot{"thinking close", 1, kCloseWidth}; }
    const auto prompt = runtime::expert_offload::route_trace_index(prompt_graphs_, &graph);
    if (prompt >= 0) { return GraphSlot{"prompt", 1, kFirstPromptWidth + static_cast<int>(prompt)}; }
    for (bool screened : {false, true}) {
        const auto at = runtime::expert_offload::route_trace_index(screened ? dense_screened_ : dense_verify_, &graph);
        if (at >= 0) { return GraphSlot{screened ? "short screened" : "short", 1, static_cast<int>(at) + 2}; }
    }
    // Each family's slots and its second index's stride: batch x width (decode 1), batch x draft steps.
    struct Family {
        const char* name;
        std::span<const DecodeGraph> slots;
        std::int32_t stride;
        bool cut = false; // of cut_graphs_
    };
    const Family families[] = {
        {"decode", graphs_, 1},
        {"screened decode", screened_graphs_, 1},
        {"verify", verify_graphs_, max_width_},
        {"screened verify", screened_verify_graphs_, max_width_},
        {"tree", tree_graphs_, max_width_},
        {"screened tree", screened_tree_graphs_, max_width_},
        {"commit", commit_graphs_, max_width_},
        {"packed verify", packed_graphs_, kPackedColumns}, // requests x columns in all
        {"screened packed verify", screened_packed_graphs_, kPackedColumns},
        {"packed commit", packed_commit_graphs_, kPackedColumns},
        {"MTP draft", mtp_draft_graphs_, mtp_k_},
        {"sampled MTP draft", mtp_sampled_graphs_, mtp_k_},
        {"gated MTP draft", mtp_gated_graphs_, mtp_k_},
        {"MTP catch-up", mtp_catch_graphs_, max_width_},
        {"DFlash2 proposal", dflash_propose_graphs_, 1},
        {"DFlash2 context", dflash_context_graphs_, max_width_},
        {"cut decode", cut_graphs_.decode, 1, true},
        {"cut screened decode", cut_graphs_.screened_decode, 1, true},
        {"cut verify", cut_graphs_.verify, max_width_, true},
        {"cut screened verify", cut_graphs_.screened_verify, max_width_, true},
        {"cut tree", cut_graphs_.tree, max_width_, true},
        {"cut screened tree", cut_graphs_.screened_tree, max_width_, true},
        {"cut packed verify", cut_graphs_.packed, kPackedColumns, true},
        {"cut screened packed verify", cut_graphs_.screened_packed, kPackedColumns, true},
    };
    for (const Family& family : families) {
        const std::ptrdiff_t at = runtime::expert_offload::route_trace_index(family.slots, &graph);
        if (at < 0 || family.stride <= 0) { continue; }
        const auto stride = static_cast<std::ptrdiff_t>(family.stride);
        return GraphSlot{family.name, static_cast<std::int32_t>(at / stride + 1), static_cast<std::int32_t>(at % stride + 1), family.cut};
    }
    return std::nullopt;
}

std::string ProgramImpl::graph_label(const DecodeGraph& graph) const {
    const std::optional<GraphSlot> slot = graph_slot(graph);
    return slot ? std::string(slot->family) + " " + std::to_string(slot->rows) + "x" + std::to_string(slot->columns) : "(unknown slot)";
}

std::vector<ProgramImpl::VerifiedShape> ProgramImpl::verified_shapes(const ProgramOptions& o, const DeviceLayout& d,
                                                                       std::int32_t lanes) {
    std::vector<VerifiedShape> out;
    if (d.max_width <= 1) { return out; }
    // neural_k(): the bound neural drafter's drafts (MTP's before DFlash2's), none with n-gram copies alone.
    const std::int32_t drafts = d.mtp ? d.mtp_k : d.dflash_k;
    // A one-row round's widths past its drafter's are n-gram copies', which copy_choice takes only where they beat the
    // drafter's rounds: those are captured at their first use. Captured graphs cost every round (FP4-Local, DFlash2
    // auto, copies enabled but never taken, the same 352 rounds: 49 graphs against 25, decode +1.2 %, prefill +1.0 %;
    // 2026-11-07).
    const std::int32_t drafter_width = drafts > 0 ? 1 + drafts : 1;
    out.push_back({.rows   = 1,
                   .widest = drafter_width > 1 ? std::min(d.max_width, drafter_width) : d.max_width,
                   .drafts = d.mtp ? d.mtp_k : 0});
    const std::int32_t pair_width = 1 + std::min(kPairMaxDrafts, drafts);
    if (row_rounds(o, d, lanes)) {
        const bool packed = rows_packed(o, d) && drafts > 0;
        for (std::int32_t rows = 2; rows <= d.verify_rows; ++rows) {
            if (packed) {
                out.push_back({.rows = rows, .totals = packed_sizes(rows)});
                continue;
            }
            const std::int32_t ceiling = rows_drafts(drafts, rows);
            if (ceiling > 0) { out.push_back({.rows = rows, .widest = 1 + ceiling, .drafts = ceiling}); }
        }
    } else if (o.pair_speculation && pair_width > 1 && lanes >= 2 && (d.mtp || d.dflash2)) {
        out.push_back({.rows = 2, .widest = pair_width, .drafts = std::min(kPairMaxDrafts, d.mtp_k)});
    }
    return out;
}

std::uint32_t ProgramImpl::reachable_graphs(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes) {
    const bool screened            = o.certified_head;
    const std::int32_t screen_cols = ops::kCertifiedHeadMaxColumns;
    std::uint32_t n                = 0;
    // Plain rounds: a decode graph per batch size (and the screened head's), and a drafter's one-column catch-up.
    for (std::int32_t batch = 1; batch <= lanes; ++batch) {
        n += 1U + (screened && batch <= screen_cols ? 1U : 0U) + (d.mtp || keeps_context(d, batch) ? 1U : 0U);
    }
    const std::vector<VerifiedShape> verified = verified_shapes(o, d, lanes);
    // Verification rounds: the forward (and the screened one where it fits), the commit, MTP's catch-up, DFlash2's
    // context beside MTP.
    for (const VerifiedShape& v : verified) {
        for (std::int32_t W = 2; W <= v.widest; ++W) {
            if (v.rows == 1 && W <= 1 + dense_widths(o, d, v.widest)) {
                n += 1U + (screened && W <= screen_cols ? 1U : 0U);
            }
            n += 2U + (screened && v.rows * W <= screen_cols ? 1U : 0U) + (d.mtp ? 1U : 0U) +
                 (d.mtp && d.dflash2 ? 1U : 0U);
        }
        for (const std::int32_t columns : v.totals) { n += 2U + (screened && columns <= screen_cols ? 1U : 0U); }
    }
    // A tree option's forwards on resident experts.
    if (d.tree_paths >= 2 && o.resident_experts) { n += tree_shapes(d.tree_paths, d.max_width, screened); }
    // The drafters: MTP's draft steps per verifying row count (twice with sampled drafts), or DFlash2's proposal.
    const bool sampled =
        o.sampled_mtp_drafts && d.mtp && d.max_width > 1 && sparse_acceptance(d.token_domain, d.max_width, lanes);
    for (const VerifiedShape& v : verified) {
        if (d.mtp) {
            n += static_cast<std::uint32_t>(v.drafts) * (sampled ? 2U : 1U);
        } else if (d.dflash2) {
            ++n;
        }
    }
    if (!verified.empty() && verified.front().rows == 1) {
        n += first_use_graphs({.drafter_width    = verified.front().widest,
                               .chain_width      = d.chain_width,
                               .max_width        = d.max_width,
                               .screened         = screened,
                               .screened_columns = screen_cols,
                               .mtp              = d.mtp,
                               .dflash2          = d.dflash2});
    }
    return n + prompt_graph_count(o, d) + captures_close(o, d) + (o.ablation_gate != nullptr ? cut_graphs(o, d, lanes) : 0U);
}

// Every forward once more, for the rounds in which a lane is cut (CutGraphs): all of them wait for their first use.
std::uint32_t ProgramImpl::cut_graphs(const ProgramOptions& o, const DeviceLayout& d, std::int32_t lanes) {
    const auto forwards = [&](std::int32_t columns) { return o.certified_head && columns <= ops::kCertifiedHeadMaxColumns ? 2U : 1U; };
    std::uint32_t n     = 0;
    for (std::int32_t batch = 1; batch <= lanes; ++batch) { n += forwards(batch); }
    for (const VerifiedShape& v : verified_shapes(o, d, lanes)) {
        // A one-row round's copies are wider than its drafter's rounds, up to the chains' widest.
        const std::int32_t widest = v.rows == 1 ? std::max(v.widest, std::min(d.chain_width, d.max_width)) : v.widest;
        for (std::int32_t W = 2; W <= widest; ++W) { n += forwards(v.rows * W); }
        for (const std::int32_t columns : v.totals) { n += forwards(columns); }
    }
    if (d.tree_paths >= 2 && o.resident_experts) { n += tree_shapes(d.tree_paths, d.max_width, o.certified_head); }
    return n;
}

void ProgramImpl::capture_graph_set() {
    if (!testing::startup_capture().value_or(true)) { return; }
    // The lossless route runs its rounds eagerly (and takes no speculation); a scoring Program runs no rounds.
    if (c_.lossless || options_.causal_scoring) { return; }
    const auto began = std::chrono::steady_clock::now();
    device_.synchronize();
    // The budget source's readings (past the OS budget, --vram-past-budget, cudaMemGetInfo stops at the budget and
    // read 0 MiB for 116 MiB of executables), judged by core/vram_budget.h graph_memory (CU-01): this process's own
    // device memory, not the device-wide drop in free memory another program's allocation moves.
    const VramSnapshot before = vram_->query();

    const std::int32_t lanes = plan_.lanes;
    // The rounds that verify, by rows, with their widest verification (decode()); every other round decodes plain.
    const std::vector<VerifiedShape> verified = verified_shapes(options_, plan_, lanes);

    const DecodeGraph* current = nullptr;
    const auto take = [&](DecodeGraph& graph, const std::function<void()>& body) {
        current = &graph;
        replay(graph, body);
    };
    graph_set_.capturing = true;
    try {
        if (captures_close(options_, plan_)) {
            take(close_graph_, [&] { forward_call(1, kCloseWidth, 0); });
        }
        // The prefill convolution and recurrence bind host_slots[0].
        host_lanes_[0] = 0;
        prompt_graphs_.resize(prompt_graph_count(options_, plan_));
        for (int i = 0; i < static_cast<int>(prompt_graphs_.size()); ++i) {
            take(prompt_graphs_[i], [&] { forward_call(1, kFirstPromptWidth + i, 1); });
        }
        // Plain rounds: every batch size (a screened round's columns at most the screened head's), and with a
        // drafter their one-column catch-up (commit(): MTP's, else DFlash2's).
        for (std::int32_t batch = 1; batch <= lanes; ++batch) {
            take(decode_graph(batch, false), [&] { decode_graph_body(batch, false); });
            if (screened_head_ && batch <= ops::kCertifiedHeadMaxColumns) {
                take(decode_graph(batch, true), [&] { decode_graph_body(batch, true); });
            }
            if (mtp_) {
                take(mtp_catch_graph(batch, 1), [&] { mtp_catch_body(batch, 1); });
            } else if (keeps_context(plan_, batch)) {
                take(dflash_context_graphs_[static_cast<std::size_t>(batch - 1) * max_width_],
                     [&] { drafter_->materialize(dflash2_context_call(batch, 1)); });
            }
        }
        // Verification rounds and their commits (commit_verified): the forward, the commit graph, the MTP
        // catch-up, and with both drafters bound DFlash2's context outside the commit graph.
        for (const VerifiedShape& shape : verified) {
            const std::int32_t batch = shape.rows, widest = shape.widest;
            for (const std::int32_t columns : shape.totals) {
                take(packed_verify_graph(batch, columns, false), [&] { packed_verify_body(batch, columns, false); });
                if (screened_head_ && columns <= ops::kCertifiedHeadMaxColumns) {
                    take(packed_verify_graph(batch, columns, true), [&] { packed_verify_body(batch, columns, true); });
                }
                take(packed_commit_graph(batch, columns), [&] { packed_commit_body(batch, columns); });
            }
            for (std::int32_t W = 2; W <= widest; ++W) {
                if (batch == 1 && W <= 1 + dense_widths(options_, plan_, widest)) {
                    take(dense_verify_.emplace_back(), [&] { verify_graph_body(1, W, false, true); });
                    if (screened_head_ && W <= ops::kCertifiedHeadMaxColumns) {
                        take(dense_screened_.emplace_back(), [&] { verify_graph_body(1, W, true, true); });
                    }
                }
                take(verify_graph(batch, W, false), [&] { verify_graph_body(batch, W, false); });
                if (screened_head_ && batch * W <= ops::kCertifiedHeadMaxColumns) {
                    take(verify_graph(batch, W, true), [&] { verify_graph_body(batch, W, true); });
                }
                take(commit_graph(batch, W), [&] { commit_body(batch, W); });
                if (mtp_) { take(mtp_catch_graph(batch, W), [&] { mtp_catch_body(batch, W); }); }
                if (mtp_ && dflash2_) {
                    take(dflash_context_graphs_[static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1)],
                         [&] { drafter_->materialize(dflash2_context_call(batch, W)); });
                }
            }
        }
        // A tree option's forwards on resident experts (verify_paths): every paths x width its rounds may take.
        if (!tree_graphs_.empty()) {
            for (std::int32_t paths = 2; paths <= plan_.tree_paths; ++paths) {
                for (std::int32_t W = 2; paths * W <= max_width_; ++W) {
                    take(tree_graph(paths, W, false), [&] { tree_graph_body(paths, W, false); });
                    if (screened_head_ && paths * W <= ops::kCertifiedHeadMaxColumns) {
                        take(tree_graph(paths, W, true), [&] { tree_graph_body(paths, W, true); });
                    }
                }
            }
        }
        // The drafters: MTP's draft steps per verifying row count and length (a one-row argmax round's gated
        // chain, a sampled round's own graph), or DFlash2's proposal per verifying row count.
        for (const VerifiedShape& shape : verified) {
            const std::int32_t batch = shape.rows;
            if (mtp_) {
                for (std::int32_t steps = 1; steps <= shape.drafts; ++steps) {
                    for (const bool sampled : {false, true}) {
                        if (sampled && !sampled_drafts_) { continue; }
                        current = &mtp_draft_graph(batch, steps, sampled);
                        run_mtp_draft_steps(batch, steps, sampled);
                    }
                }
            } else if (dflash2_) {
                current = &dflash_propose_graphs_[static_cast<std::size_t>(batch - 1)];
                run_proposal(batch);
            }
        }
        device_.synchronize(); // the uploads
    } catch (...) {
        graph_set_.capturing = false;
        diagnostic("the startup capture of CUDA graph " + (current != nullptr ? graph_label(*current) : std::string("(none)")) +
                       " failed",
                   DiagnosticLevel::Error);
        throw;
    }
    graph_set_.capturing  = false;
    graph_set_.at_startup = true;
    // The graphs left to their first use: a one-row round's n-gram copy widths past its drafter's (above), up to the
    // chains' widest (graph_first_use.h).
    graph_set_.first_use        = 0;
    graph_set_.first_use_rounds = {};
    if (max_width_ > 1 && !verified.empty() && verified.front().rows == 1) {
        graph_set_.first_use_rounds = {.drafter_width    = verified.front().widest,
                                       .chain_width      = chain_width_,
                                       .max_width        = max_width_,
                                       .screened         = screened_head_,
                                       .screened_columns = ops::kCertifiedHeadMaxColumns,
                                       .mtp              = mtp_,
                                       .dflash2          = dflash2_};
        graph_set_.first_use        = first_use_graphs(graph_set_.first_use_rounds);
    }
    if (gate_ != nullptr) { graph_set_.first_use += cut_graphs(options_, plan_, lanes); }
    // The plan priced exactly these (reachable_graphs): a capture that took another set would leave its executables
    // outside the fixed pool's reserve and the KV top-up's hold-back.
    if (graph_set_.captured + graph_set_.first_use != plan_.bytes.graph_bound) {
        throw std::logic_error("Qwen4: the startup capture took " + std::to_string(graph_set_.captured) +
                               " CUDA graphs and left " + std::to_string(graph_set_.first_use) +
                               " to their first use, where the plan counted " +
                               std::to_string(plan_.bytes.graph_bound));
    }
    const VramSnapshot after          = vram_->query();
    const GraphMemoryReading reading  = graph_memory(before, after, options_.resident_experts);
    graph_set_.bytes                  = static_cast<std::int64_t>(reading.bytes);
    if (reading.spilled != 0) {
        // Every replay of a spilled executable reads it over the link. The start has no smaller retry here: say so.
        char warning[256];
        std::snprintf(warning, sizeof(warning),
                      "CUDA graphs: %.0f MiB of the startup executables were placed in shared system memory by the "
                      "driver's sysmem fallback; free VRAM or start with a smaller KV capacity",
                      static_cast<double>(reading.spilled) / (1 << 20));
        diagnostic(warning, DiagnosticLevel::Warning);
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    char line[320];
    std::snprintf(line, sizeof(line),
                  "CUDA graphs: captured %u at startup in %.2f s, %.0f MiB of device memory (shared system memory +%.0f "
                  "MiB); %u left to their first use",
                  graph_set_.captured, seconds, static_cast<double>(graph_set_.bytes) / (1 << 20),
                  static_cast<double>(reading.shared_rise) / (1 << 20), graph_set_.first_use);
    diagnostic(line, DiagnosticLevel::Debug);
}

void ProgramImpl::commit_body(std::int32_t batch, std::int32_t W, std::span<const ops::GdnReplayFoldRow> rows) {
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
    // A graphed commit with the drafter's context: the fold, QSA tails and PLE commit (no workspace; the recurrent
    // state, tails and PLE history) run on a branch beside the context (the drafter's ring), which touches none of
    // them, and the graph joins both. Same kernels, same inputs: same bits. Qwen4-35B-A3B Dense8, DFlash2 auto, INT8
    // KV, RTX 5090, 2026-12-12: the commit after the gate 80-107 -> 67-85 us at W2-8 (node traces); decode against
    // the serial commit, six server starts an arm in both orders, the same tokens: code / edit / math / prose +0.20 /
    // +0.47 / +0.46 / +0.36 %, every pair's mean +0.37 +- 0.22 % (95 %); four lanes level (4.35 -> 4.35 s for 4,096
    // tokens). Resident experts only: the offloaded expert cache's configurations (Flash-Next, FP4-Local) were not
    // measured and keep the serial commit.
    const bool context    = rows.empty() && dflash2_ && !mtp_;
    const bool fork       = context && overlap_.commit_stream != nullptr;
    const cudaStream_t cs = fork ? overlap_.commit_stream : s;
    if (fork) {
        CUDA_CHECK(cudaEventRecord(overlap_.commit_events[0], s));
        CUDA_CHECK(cudaStreamWaitEvent(cs, overlap_.commit_events[0], 0));
    }
    if (rows.empty()) {
        fold(W).execute_device(slots, commit_columns, batch, cs);
    } else {
        fold(W).execute(rows, cs);
    }
    ops::qsa_commit_tails(Tensor(qsa_records_.p, DType::BF16, {di_, W, batch, layers}), positions, commit_columns,
                          tails, slots, execution::qsa_geometry(c_), cs);
    ops::ple_conv_commit(Tensor(ple_records_.p, DType::BF16, {width_, W, batch}), commit_columns, ple_states, slots, cs);
    if (fork) { CUDA_CHECK(cudaEventRecord(overlap_.commit_events[1], cs)); }
    if (context) { drafter_->materialize(dflash2_context_call(batch, W)); }
    if (fork) { CUDA_CHECK(cudaStreamWaitEvent(s, overlap_.commit_events[1], 0)); }
}

void ProgramImpl::mtp_catch_body(std::int32_t batch, std::int32_t W) {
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

void ProgramImpl::prepare_graph(DecodeGraph& graph, const std::function<void()>& capture) {
    const cudaStream_t s = device_.stream;
    // A captured body bakes in whatever it reads by address: the arena *work_ points at and
    // the per-layer waits forward_call consumes. Neither may be a call's temporary.
    if (wide_active_ || !next_waits_[0].empty() || !next_waits_[1].empty()) {
        throw std::logic_error("Qwen4: a graph capture inside a wide call or with pending layer waits");
    }
    const std::size_t free_before = trace_ ? trace_free() : 0;
    capture();
    graph.executable.instantiate(graph.definition);
    graph.executable.label_trace(graph_label(graph));
    if (graph_set_.capturing) {
        graph.executable.upload(s);
        ++graph_set_.captured;
    } else {
        graph.executable.launch(s);
        interrupt_round(); // the cycle that holds it is not a round's (observe_round)
        if (graph_set_.at_startup) {
            // The copy widths left out on purpose are no news; any other shape is one the startup capture forgot.
            const std::optional<GraphSlot> slot = graph_slot(graph);
            if (slot && (slot->cut || left_to_first_use(graph_set_.first_use_rounds, slot->rows, slot->columns))) {
                diagnostic("CUDA graph " + graph_label(graph) + " captured at its first use", DiagnosticLevel::Debug);
            } else {
                diagnostic("CUDA graph " + graph_label(graph) +
                               " captured at its first use: the startup capture did not "
                               "include its shape",
                           DiagnosticLevel::Warning);
            }
        }
    }
    if (trace_) { trace_graph(graph, free_before); }
}

void ProgramImpl::trace_graph(const DecodeGraph& graph, std::size_t free_before) {
    RouteTraceGraph family = RouteTraceGraph::Decode;
    std::ptrdiff_t at      = route_trace_index(graphs_, &graph);
    std::ptrdiff_t stride  = 1;
    if (at < 0) { at = route_trace_index(screened_graphs_, &graph); }
    if (at < 0) { at = route_trace_index(cut_graphs_.decode, &graph); }
    if (at < 0) { at = route_trace_index(cut_graphs_.screened_decode, &graph); }
    if (at < 0 && ((at = route_trace_index(verify_graphs_, &graph)) >= 0 ||
                   (at = route_trace_index(screened_verify_graphs_, &graph)) >= 0 ||
                   (at = route_trace_index(tree_graphs_, &graph)) >= 0 ||
                   (at = route_trace_index(screened_tree_graphs_, &graph)) >= 0 ||
                   (at = route_trace_index(cut_graphs_.verify, &graph)) >= 0 ||
                   (at = route_trace_index(cut_graphs_.screened_verify, &graph)) >= 0 ||
                   (at = route_trace_index(cut_graphs_.tree, &graph)) >= 0 ||
                   (at = route_trace_index(cut_graphs_.screened_tree, &graph)) >= 0)) {
        family = RouteTraceGraph::Verify;
        stride = max_width_;
    } else if (at < 0 && ((at = route_trace_index(packed_graphs_, &graph)) >= 0 ||
                          (at = route_trace_index(screened_packed_graphs_, &graph)) >= 0 ||
                          (at = route_trace_index(cut_graphs_.packed, &graph)) >= 0 ||
                          (at = route_trace_index(cut_graphs_.screened_packed, &graph)) >= 0)) {
        family = RouteTraceGraph::Verify;
        stride = kPackedColumns;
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

void ProgramImpl::forward_call(std::int32_t batch, std::int32_t width, std::int32_t logit_columns,
                      const execution::ForwardVerify* verify, const execution::MtpChunk* chunk,
                      const execution::VisionInput* vision, const execution::NgramRowGate* gate,
                      bool streamed, bool decode_round, bool screened_head, bool dense) {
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
    // The entire range of legal positions can be dense for a short
    // context. Replayed calls have the same upper bound as eager ones.
    if (dense) {
        fb.context_bound = kDenseContext;
    } else if (decode_round && captures_close(options_, plan_) && options_.max_context <= kDenseContext) {
        fb.context_bound = static_cast<int>(options_.max_context);
    }
    fb.decode_round  = decode_round;
    fb.screened_head = screened_head;
    if (screened_head) {
        fb.head_ranks = Tensor(static_cast<std::byte*>(io_device_.p) + io_layout_.head_ranks, DType::I32, {ops::kCertifiedHeadMaxColumns});
        fb.head_slack = Tensor(static_cast<std::byte*>(io_device_.p) + io_layout_.head_slack, DType::FP32, {ops::kCertifiedHeadMaxColumns});
        fb.head_rows  = {Tensor(grammar_masks_.p, DType::I32, {(token_domain_ + 31) / 32, static_cast<std::int32_t>(options_.max_concurrency) * max_width_}),
                        Tensor(static_cast<std::byte*>(io_device_.p) + io_layout_.mask_slots, DType::I32, {ops::kCertifiedHeadMaxColumns})};
    }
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
    // DFlash2's target features: every column of a decode or verification round (no plain round whose context is not
    // kept), a prefill call's or forced tokens' last window (the ring keeps no earlier position).
    if (dflash2_ && (!decode_round || verify != nullptr || keeps_context(plan_, batch))) {
        const auto [column, n] = decode_round ? std::pair<std::int32_t, std::int32_t>{0, cols} : dflash_call_region(cols);
        fb.draft_features      = dflash_feature_columns(column, n);
    }
    // A scored prompt's calls keep their final residuals for the LM head (causal_score).
    if (scoring_) {
        fb.residual_out = score_residuals(score_column_, cols);
        set_hidden_capture(fb, score_column_, cols);
    }
    fb.reply_tokens = block_call_.runs;
    if (block_call_.columns != 0) { fb.residual_out = Tensor(block_residuals_.p, DType::BF16, {width_, cols}); } // block_round's
    // YC-01: a prefill chunk's or forced tokens' final residuals are read only at the logit column (the last) when
    // no MTP cells or residual export take them, so the last layer's MoE runs over its trailing columns alone.
    fb.trim_last_layer = verify == nullptr && !decode_round && prompt_call_trims(batch, logit_columns, chunk) &&
                         fb.residual_out.data == nullptr;
    // Lossless generation runs the cache form, bounded by the call's largest position (the staged io).
    if (c_.lossless && !options_.causal_scoring) {
        const auto* positions = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions);
        fb.lossless_keys      = *std::max_element(positions, positions + cols) + 1;
    }
    // An eager call (prefill chunk, forced tokens) bounds its columns' contexts by the staged positions, which
    // sizes the QSA selection's score rows. Decode and verification rounds are graph calls whose replays stage new
    // positions. Only the bounded graphs above use a tighter envelope.
    if (!decode_round && verify == nullptr) {
        // Short prompts and control graphs are captured without staged positions.
        if (graph_set_.capturing) {
            fb.context_bound = std::min(logit_columns ? kPromptContext : kCloseContext, static_cast<int>(options_.max_context));
        } else {
            const auto* positions = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions);
            fb.context_bound      = *std::max_element(positions, positions + cols) + 1;
        }
    }
    // RX-304, RX-1346: a prompt call whose logits nothing reads (logit_columns 0: prompt_logit_columns) projects no
    // head: an empty logits tensor is Forward::run's null-logits finish.
    if (logit_columns == 0 && (decode_round || verify != nullptr)) {
        throw std::logic_error("Qwen4: only a prompt's call runs without logits");
    }
    Tensor logits = logit_columns > 0 ? head_logits(logit_columns) : Tensor{};
    forward_->run(fb, logits);
    round_logits(logit_columns, device_.stream);
}

execution::ForwardBatch ProgramImpl::io_batch(std::byte* base, std::int32_t batch, std::int32_t width,
                                     std::int32_t logit_columns) const {
    const std::int32_t cols = batch * width;
    execution::ForwardBatch fb;
    fb.ids           = Tensor(base + io_layout_.ids, DType::I32, {cols});
    fb.positions     = Tensor(base + io_layout_.positions, DType::I32, {cols});
    fb.rope_positions   = Tensor(base + io_layout_.rope, DType::I32, {cols, 3});
    fb.block_start_rope = Tensor(base + io_layout_.block_rope, DType::I32, {batch, 3});
    fb.slots         = Tensor(base + io_layout_.slots, DType::I32, {batch});
    fb.table_rows    = Tensor(base + io_layout_.rows, DType::I32, {batch});
    fb.logit_columns = Tensor(base + io_layout_.columns, DType::I32, {std::max(logit_columns, 1)}); // 0: none is read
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

} // namespace detail
} // namespace infernix::models::qwen4
