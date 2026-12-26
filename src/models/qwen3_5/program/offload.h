#pragma once

// The Program's offloaded routed experts (docs/maintainer/qwen3_5-122b-offload-design.md §9.2, §10,
// §11): one runtime::expert_offload::ExpertOffload over the artifact's offloaded MoE layers, and the
// forward's view of it (execution::OffloadedExperts: every layer's expert source with the shared
// expert as the call's last job, the route log, the landings, the side stream and the prefill
// stream). The Program plans fixed_bytes() among its fixed allocations, constructs this after them
// (the engine's VRAM source checks them) and start()s it once they are allocated; nothing here is
// shared with another Program.

#include "models/qwen3_5/execution/offloaded_moe.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/vision_overlay.h"
#include "runtime/expert_offload/drafter_pool.h"
#include "runtime/expert_offload/expert_offload.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::detail {

// The Program's round geometry as the engine sizes its tables, staging and frames.
struct OffloadGeometry {
    std::int32_t lanes     = 1;
    std::int32_t max_width = 1; // a verification round's columns per row (1: plain decode only)
    std::int32_t columns   = 1; // the most columns one round routes
    std::int32_t chunk     = 1024;
    std::uint32_t walk_max_tokens = 65536;
    bool speculative             = false;
    // The route trace's header (route_trace.h): MTP drafts per round and the n-gram copy window.
    std::uint32_t mtp_draft_tokens   = 0;
    std::uint32_t ngram_draft_tokens = 0;
    std::uint32_t graph_bound    = 0; // graph executables the frame sizing leaves room for
    // A full-width prefill pass's workspace (WorkspacePlan::text_prefill_wide, mtp_prefill_wide): what
    // the cache lends a pass wider than kOffloadedMoeStaticColumns; 0 without lent passes.
    std::uint64_t wide_pass_bytes = 0;
    // WorkspacePlan::prefill_wide_ladder: the pass workspace by width, from which a pass borrows what it needs.
    std::vector<std::pair<std::int32_t, std::size_t>> wide_pass_ladder;
    // What the elastic text KV may still take from the frames (its reserved range less the pages backed at
    // startup; 0 without it): the exclusive RAM layout keeps shadows for it (OffloadSetup::kv_growth_bytes).
    std::uint64_t kv_growth_bytes = 0;
    // The experts' wide route (ExecutionSchedule::expert_wide; OffloadedExperts::wide_a16), which the
    // workspace plan sized.
    ops::offloaded_moe::WideA16 expert_wide = ops::offloaded_moe::WideA16::kExact;
    // The experts' narrow route (--a8-activations: NarrowA16::kA8; OffloadedExperts::narrow_a16), which the
    // CPU service's options carry too.
    ops::offloaded_moe::NarrowA16 expert_narrow = ops::offloaded_moe::NarrowA16::kExact;
    // router-mma (ExecutionSchedule::router_mma; OffloadedExperts::router_mma).
    bool router_mma = false;
    int device = 0;
};

// The round geometry the offload engine sizes its staging and tables by (lanes, max_width, columns, chunk,
// speculative and the drafts' windows), from a sequence plan's concurrency, draft window and prefill widths.
// The plan reserves ProgramOffload::fixed_bytes of it and the Program builds its geometry from it, so the two
// agree; the Program sets the other fields once its own allocations exist.
[[nodiscard]] OffloadGeometry offload_round_geometry(std::uint32_t max_concurrency, std::uint32_t draft_window,
                                                     std::uint32_t prefill_chunk, std::uint32_t idle_prefill_width,
                                                     SpeculativeBackend backend, std::uint32_t neural_draft_window,
                                                     std::uint32_t ngram_draft_window, int device);

// What the Engine instance resolved for a Program with offloaded experts (runtime/engine/
// model_instance.cpp): the engine's options (EngineOptions and the RAM ledger's tier) and where its
// diagnostics go.
struct ProgramOffloadOptions {
    runtime::expert_offload::OffloadOptions engine;
    runtime::expert_offload::ExpertOffload::Diagnostic diagnostic;
};

// The engine's setup for these Parameters (an artifact with offloaded experts): every offloaded
// layer's routed bank and device scales, in text-layer order.
[[nodiscard]] runtime::expert_offload::OffloadSetup offload_setup(const execution::Parameters& parameters,
                                                                  const OffloadGeometry& geometry);

class ProgramOffload {
public:
    using Diagnostic = runtime::expert_offload::ExpertOffload::Diagnostic;

    // The device bytes the constructor allocates (the engine's staging and tables), for the plan.
    [[nodiscard]] static std::uint64_t fixed_bytes(const execution::Parameters& parameters,
                                                   const OffloadGeometry& geometry,
                                                   const runtime::expert_offload::OffloadOptions& options);

    ProgramOffload(const execution::Parameters& parameters, const OffloadGeometry& geometry,
                   runtime::expert_offload::OffloadOptions options, Diagnostic diagnostic);
    ~ProgramOffload();
    ProgramOffload(const ProgramOffload&)            = delete;
    ProgramOffload& operator=(const ProgramOffload&) = delete;

    // After the Program's fixed allocations: the engine's start (link, CPU service, frames, warm
    // start), then the forward's view.
    void start(cudaStream_t compute);

    [[nodiscard]] runtime::expert_offload::ExpertOffload& engine() noexcept { return engine_; }
    [[nodiscard]] const runtime::expert_offload::ExpertOffload& engine() const noexcept { return engine_; }
    // Valid after start(); every pointer in it is stable for the Program's life.
    [[nodiscard]] execution::OffloadedExperts& experts() noexcept { return experts_; }
    // Adds the engine's parts (ExpertOffload::add_memory_usage) and this Program's own: the MTP drafter's expert pool
    // and a wide pass's buffers allocated outside the frames (RuntimeStats::memory). O(1).
    void add_memory_usage(MemoryUsage& out) const noexcept {
        engine_.add_memory_usage(out);
        out.device.drafter += drafter_pool_memory_.bytes;
        out.device.workspace += wide_fallback_.bytes;
    }

    // ---- an eager pass of a lane's tokens through the text layers (Flash-Next design §19.3.8,
    // §19.3.12; Qwen3.5-122B design §10): a prompt's (prefill, replay) or forced tokens' ----
    enum class PassKind { Prompt, Forced };
    // Before a pass of at most `columns` tokens: wakes the CPU service and opens the round, then picks
    // the pass's route. A pass of at least stream_min_columns() streams when the ring can be lent; a
    // streamed pass narrow enough for the measured link and CPU gates its layers on their routing and
    // gives the CPU their thinnest misses. Each layer's ring half is released once its experts are
    // enqueued (only a layer walk, which Qwen3.5 does not run yet, keeps them). A pass wider than
    // execution::kOffloadedMoeStaticColumns gets the MoE layers' buffers (OffloadedCall::workspace)
    // from the expert frames: lent with the stream's ring, else alone, else (the cache cannot lend
    // them now) allocated for the prompt (RecoverableExecutionError when that fails too). The forward
    // enqueues the route download.
    [[nodiscard]] execution::OffloadedCall begin_pass(cudaStream_t compute, std::int32_t columns);
    // After the pass's synchronization: fails the round on an expert error (RecoverableExecutionError
    // naming `model`; the caller drops the prefix entries it published) and applies the cache update.
    // A prompt pass credits `lane`'s prompt routes and promotes at the decode rate only at decode
    // width (a wider one never; its routes still count, Flash-Next §19.3.17), and at the prompt's end
    // (`prompt_end`) the lane's routes seed the cache; a forced pass promotes kDecodePromotionsPerLayer.
    // `position`: the pass's first position. TEMPORARY (INFERNIX_TMP_CONTINUING_PROMPT, candidates CF-01 as on
    // Flash-Next), until its A/B: a `continuing` prompt's pass (continuing_prompt) credits nothing, promotes
    // nothing and passes every column as not live, so a conversation's decode experts keep their ranks
    // against its new turn's tokens.
    void end_pass(cudaStream_t compute, const execution::OffloadedCall& call, PassKind kind, std::uint32_t lane,
                  std::int32_t columns, std::uint32_t position, bool prompt_end, const std::string& model,
                  bool continuing = false);
    // Whether a prompt whose reused prefix holds `reused` of its `prompt` tokens is a continuing turn
    // (INFERNIX_TMP_CONTINUING_PROMPT=<fraction>: at least that share reused; unset: never).
    [[nodiscard]] static bool continuing_prompt(std::uint32_t reused, std::uint32_t prompt);
    // A failed pass: the stream ends without the cache update.
    void abandon_pass(const execution::OffloadedCall& call) noexcept;
    // Once a prompt's passes end: the stream's leases (ExpertOffload::return_stream) and the wide
    // workspace lent or allocated outside them.
    void return_stream(cudaStream_t compute);
    void release_wide(cudaStream_t compute) noexcept;
    // After a GPU memory shortage (ExpertResidency::rebuild): every frame lease held here ends, before the lanes are
    // released; then the cache and the drafter's pool are filled again. False: the device still has no memory for it.
    void forget_loans() noexcept;
    [[nodiscard]] bool refill(cudaStream_t compute) noexcept;

    // ---- a decode or verification round (graphed or eager; Flash-Next design §19.3.5) ----
    // Before its forward: settles an update still pending, wakes the CPU service and opens the round
    // with landings. `position`: a plain decode round's first row's context tokens, which plain
    // decode's one-column divisor follows where it applies (ExpertOffload::set_plain_position); -1:
    // a verification round.
    void begin_round(cudaStream_t compute, std::int32_t position = -1);
    // After the forward is enqueued: the round's route download (`columns` routed columns).
    void enqueue_routes(cudaStream_t compute, std::int32_t columns) { engine_.enqueue_route_download(compute, columns); }
    // After the round's synchronization: the expert error check (RecoverableExecutionError naming
    // `model`), then the cache update, deferred past the commit's enqueue (settle): one row of `width`
    // columns per lane of `lanes`, the longest row advancing `tokens`; with `live` (a verification's
    // accepted columns, row-major) only its flagged columns count as uses.
    void end_round(std::span<const std::uint32_t> lanes, std::int32_t width, std::uint32_t tokens,
                   std::span<const std::uint8_t> live, const std::string& model);
    // Once the round's commit is enqueued (or before the next round): the deferred cache update.
    void settle(cudaStream_t compute) { engine_.settle(compute); }
    // A failed or discarded round: its update is dropped.
    void drop_round() noexcept { engine_.drop_deferred(); }

    // An overlay vision window's memory (design D8): expert frames lent for the window, after the
    // expert stream's leases are returned (the next streamed pass lends its ring again).
    [[nodiscard]] execution::VisionWindowSource& vision_window() noexcept { return vision_window_; }

private:
    class VisionFrames final : public execution::VisionWindowSource {
    public:
        explicit VisionFrames(ProgramOffload& owner) noexcept : owner_(owner), engine_(owner.engine_) {}
        [[nodiscard]] DeviceSpan lend(std::size_t bytes, cudaStream_t compute, cudaStream_t writer) override;
        void give_back(cudaStream_t compute) noexcept override;
        void forget() noexcept { lease_ = {}; }

    private:
        ProgramOffload& owner_;
        runtime::expert_offload::ExpertOffload& engine_;
        runtime::expert_offload::ExpertResidency::FrameLease lease_;
    };

    void build_experts();
    // The drafter pool (candidates §22 VM-01): the MTP drafter's pooled experts (Config::
    // mtp_expert_slots), allocated before the engine sizes its frames from the free memory, and its periodic report.
    void create_drafter_pool(cudaStream_t compute);
    void report_drafter_pool();
    // The workspace a pass of `columns` borrows (0 at or below the static width).
    [[nodiscard]] std::uint64_t wide_bytes(std::int32_t columns) const;
    [[nodiscard]] DeviceSpan wide_workspace(std::uint64_t bytes, cudaStream_t compute);

    const execution::Parameters& parameters_;
    std::uint64_t wide_pass_bytes_ = 0; // OffloadGeometry::wide_pass_bytes
    std::vector<std::pair<std::int32_t, std::size_t>> wide_ladder_; // OffloadGeometry::wide_pass_ladder
    ops::offloaded_moe::WideA16 expert_wide_ = ops::offloaded_moe::WideA16::kExact; // OffloadGeometry::expert_wide
    ops::offloaded_moe::NarrowA16 expert_narrow_ = ops::offloaded_moe::NarrowA16::kExact; // OffloadGeometry::expert_narrow
    bool router_mma_                         = false;                                // OffloadGeometry::router_mma
    std::vector<std::uint8_t> silent_columns_; // a continuing prompt pass's not-live column flags (end_pass)
    Diagnostic diagnostic_; // the engine's (a copy, for the drafter pool's lines)
    runtime::expert_offload::ExpertOffload engine_;
    execution::OffloadedExperts experts_;
    // The drafter pool's memory first, so the pool (whose copies write it) goes first.
    DeviceBuffer drafter_pool_memory_;
    std::unique_ptr<runtime::expert_offload::DrafterExpertPool> drafter_pool_;
    std::chrono::steady_clock::time_point drafter_reported_{};
    VisionFrames vision_window_{*this};
    // A wide pass's buffers outside the stream's lease: a frame lease, or the allocation used when the
    // cache could not lend them.
    runtime::expert_offload::ExpertResidency::FrameLease wide_lease_;
    DeviceBuffer wide_fallback_;
};

} // namespace infernix::models::qwen3_5::detail
