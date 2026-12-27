#pragma once

// One Program's offloaded routed experts (docs/maintainer/qwen3_5-122b-offload-design.md §7, §9.2,
// §10, §11): the VRAM expert cache (frames, LFRU promotions, landings), the staging slots, the SSD
// tier when the banks stay in the artifact, the measured host-to-device link, the CPU miss service
// and its measured rates, the prefill expert stream with its frame leases, the prefill CPU split, the
// VRAM monitor and its control law, the warm start and saved state, the route trace and the error
// word. The mechanisms and constants are Qwen3.8-Flash-Next's, each measured there
// (docs/maintainer/qwen3_8-flash-next-design.md §19.2-19.3); nothing here knows a model. A Program
// owns one and shares no mutable state with another Program.
//
// Order of use. The Program plans fixed_bytes() into its device plan and constructs the engine among
// its fixed allocations (under the engine's VRAM source, vram()). After them, start() builds the SSD
// tier, measures the link, creates the prefill stream and the CPU service, sizes the frames from
// free memory, starts the monitor and warm-starts the frames. source(layer) is a layer's
// MoeExpertSource for its MoE calls; the Program sets the per-call fields (a graphed round's fork
// and landing, an eager call's overlap, a streamed chunk's prefetch ring). Around each round:
// before_round, then the calls, enqueue_route_download, the Program's synchronization,
// check_error, and settle (decode and verification, deferred past the commit) or after_call
// (prefill and forced tokens), each of which appends its round to the route trace; prefill calls
// credit their lane's prompt routes (note_prompt_routes, seed_prompt at the prompt's end);
// apply_vram_target at boundaries.

#include "core/device.h"
#include "core/host_memory.h"
#include "core/vram_budget.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "infernix/types/diagnostics.h"
#include "infernix/types/generation.h"
#include "infernix/types/memory.h"
#include "ops/offloaded_sparse_moe/cpu/fetch_channel.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "runtime/expert_offload/decode_promotions.h"
#include "runtime/expert_offload/elastic_frames.h"
#include "runtime/expert_offload/expert_bank.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/expert_state.h"
#include "runtime/expert_offload/expert_store.h"
#include "runtime/expert_offload/expert_stream.h"
#include "runtime/expert_offload/host_expert_tier.h"
#include "runtime/expert_offload/memory_plan.h"
#include "runtime/expert_offload/placement.h"
#include "runtime/expert_offload/route_trace.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::runtime::expert_offload {

// The prefill CPU split's choice (Flash-Next design §19.3.12): for one layer of a gated streamed
// chunk of `tokens` columns, marks cpu[e] = 1 for the non-resident experts the CPU computes
// (columns[e]: the chunk's columns routed to expert e) and returns how many it marked.
class CpuSplitPolicy {
public:
    virtual ~CpuSplitPolicy() = default;
    virtual std::uint32_t choose(std::uint32_t layer, std::int32_t tokens, std::span<const std::int32_t> columns,
                                 std::span<std::uint8_t> cpu) const = 0;
};

// The widest prefill call the CPU split (the gated stream) takes: `configured` columns on the reference link
// (`reference_bytes_per_second`), inversely to the measured one, at most `widest_call` columns. Probes of one
// link differ by a few percent (27.4-27.7 GB/s on the reference box), so a link within 5 % of the reference counts as
// it: otherwise a call exactly at the width (4,096 columns) takes the gated stream in one process and the blind one in
// the next (candidates BX-09's first A/B mixed both).
[[nodiscard]] std::int32_t split_width(double configured, double reference_bytes_per_second,
                                       double link_bytes_per_second, std::int32_t widest_call) noexcept;

// The model-independent subset of a Program's options the engine follows (the Program's own
// ProgramOptions carry them from the EngineOptions).
struct OffloadOptions {
    bool expert_cache = true;  // VRAM frames (false: every expert is read zero-copy, staged or CPU-served)
    bool vram_monitor = true;  // the elastic frame pool follows free VRAM (VramControl)
    bool vram_past_budget = false;
    std::optional<std::uint64_t> vram_headroom;
    double vram_grow_delay_seconds = 30.0;
    bool prefill_stream    = true; // ring streaming of wide prefill calls (design §10)
    bool prefill_cpu_split = true; // the CPU computes a gated streamed chunk's thinnest misses
    std::uint32_t cpu_expert_workers = 6;
    std::uint32_t cpu_expert_jobs    = 16;  // CPU-served misses per decode or verification call
    std::uint32_t cpu_assist_jobs    = 256; // CPU-served misses per assisted prefill call (0: none)
    int cpu_pcie_divisor             = 0;  // > 0 fixes the decode miss divisor
    // The engine thread alone on a core no CPU expert worker uses (placement.h cpu_placement): the
    // Qwen3.5 offloaded Program sets it (Ornith decode +0.3 %; Flash-Next flat, 2026-10-28).
    bool engine_isolate              = false;
    // A GGUF import's one-column calls take the context's divisor (plain_divisor) without speculation;
    // every bank's lost on Dense8 (plain decode 0.731x / 0.933x, removed 2026-10-28).
    bool plain_divisor_by_context    = false;
    double link_bytes_per_second     = 0.0; // > 0 fixes the link rate (else measured)
    // The CPU team's reference rates (i9-13900K, 6 workers, NVFP4 records) until measured, and the
    // widest call the prefill split takes on the reference link (split_width): 4,096 with the copy-ahead
    // (ExpertStream::plan_ahead; without it the gated stream lost from 2,048 columns).
    double cpu_split_expert_rate = 21000.0;
    double cpu_split_column_rate = 66000.0;
    double cpu_split_columns     = 4096.0;
    // The SSD tier's RAM (the RAM ledger's Tier placement): pinned and unpinned record bytes, and
    // the pinned bytes Infernix's later allocations need.
    std::uint64_t expert_ram_bytes      = 0;
    std::uint64_t expert_unpinned_bytes = 0;
    std::uint64_t later_pinned_bytes    = 0;
    // The exclusive RAM layout (--expert-ram-layout exclusive; the SSD tier's banks): RAM holds the experts the
    // frames do not, and shadows for what VRAM gives back without a promotion (plan_exclusive_tier, sized at
    // start once the frames are known). A RAM budget too small for it keeps the plain SSD tier.
    bool ram_exclusive = false;
    // The SSD tier's RAM slots hold CSF records (--expert-csf; HostExpertTier::Options::csf). The pinned banks of full
    // mode are compressed by the load (LoadOptions::expert_csf).
    bool expert_csf = false;
    std::filesystem::path expert_state; // the saved expert state (warm start); empty: none
    std::string expert_state_identity;
    // Without a usable saved state the warm start seeds from the model's calibrated order
    // (OffloadSetup::calibrated_state); false (--expert-state off): the cache starts empty.
    bool expert_seed = true;
    std::filesystem::path expert_stripe; // an expert stripe on a second drive (SSD tier)
    std::filesystem::path route_trace;   // the internal route trace; empty: none
    std::uint32_t expert_tail_skip = 0;  // approximate tail skip rank (0: off)
    // The CPU service's arithmetic for narrow W4A16 jobs: the calls' MoeExpertSource::narrow_a16
    // (--a8-activations: NarrowA16::kA8).
    ops::offloaded_moe::NarrowA16 narrow_a16 = ops::offloaded_moe::NarrowA16::kExact;
};

// What the engine serves: the offloaded layers' routed banks and the Program's round geometry.
struct OffloadSetup {
    ExpertLayout layout;
    // Per offloaded layer: its routed bank (pinned host planes, or views into the artifact with the
    // SSD tier) and its device ExpertScales (scales holds `experts` entries; with a shared job the
    // Program's array holds one more).
    std::vector<const ExpertBank*> banks;
    std::vector<const ops::offloaded_moe::ExpertScales*> device_scales;
    // The SSD tier's records (the Model's store; null in full mode) and the artifact's id (an
    // expert stripe names it).
    const ExpertStore* store = nullptr;
    artifact::ArtifactId artifact_id{};
    std::int32_t lanes     = 1;
    std::int32_t max_width = 1; // a verification round's columns per row (1: plain decode only)
    std::int32_t columns   = 1; // the most columns one round routes (the route log)
    // Prefill: the chunk, the layer walk's longest span (tokens), and whether rounds speculate (MTP or
    // n-gram drafts: the one-column divisor rule is plain decode's only).
    std::int32_t chunk           = 1024;
    std::uint32_t walk_max_tokens = 65536;
    bool speculative             = false;
    // The route trace's header: the most drafts an MTP or n-gram round verifies.
    std::uint32_t mtp_draft_tokens   = 0;
    std::uint32_t ngram_draft_tokens = 0;
    // Graph executables the VRAM sizing reserves room for when the pool is fixed (memory_plan graph_bound).
    std::uint32_t graph_bound = 0;
    // The exclusive RAM layout's shadows (plan_exclusive_tier): the largest wide workspace a prefill pass borrows
    // beside the stream's ring, and what the elastic KV may still take from the frames.
    std::uint64_t loan_bytes      = 0;
    std::uint64_t kv_growth_bytes = 0;
    // A model's calibrated expert order (the Qwen3.5-122B-A10B's, models/qwen3_5/program/calibrated_order.h):
    // the warm start's seed when no saved state can be used; null: none. It outlives the engine.
    const expert_cache::SavedState* calibrated_state = nullptr;
    int device = 0;
};

class ExpertOffload {
public:
    using Diagnostic = std::function<void(const std::string&, DiagnosticLevel)>;

    // Misses staged per pass of a layer's experts: every decode and verification call's misses in
    // one pass, a prefill chunk's in several; with the SSD tier short of RAM kStagingSlots (Flash-Next:
    // 80 slots +7.2 % MTP on IQ3_S; with the tier the larger staging cost frames and RAM).
    static constexpr std::int32_t kStagingSlots = 64, kMaxStagingSlots = 512;
    // Fewer frames than this make decode slow (runtime/engine's kFewExpertFrames for Flash-Next).
    static constexpr std::uint32_t kFewFrames = 2048;
    // Calls of at most this many columns are CPU-served (design §16.2); prefill calls up to
    // assist_max_columns() are CPU-assisted (P7): kWideAssistMaxColumns on an NVFP4 W4A16 bank on the exact CPU
    // arithmetic, as Flash-Next's FP4-Local (candidates §51, carried in §58), else kAssistMaxColumns.
    static constexpr std::int32_t kServedCallColumns    = 8;
    static constexpr std::int32_t kAssistMaxColumns     = 255;
    static constexpr std::int32_t kWideAssistMaxColumns = 575;
    // Chunks of at least stream_min_columns() stream (F2); narrower ones keep the MoE's staging. The ring halves
    // hold at least kStreamHalfMin records.
    static constexpr std::uint32_t kStreamHalfMin   = 16;
    // RAM slots a layer walk's span lends for its stream's reads of SSD-only experts.
    static constexpr std::uint32_t kStreamReadSlots = 1280;
    // The rate the link-bound constants were fitted at (RTX 5090 on PCIe 5.0 x8).
    static constexpr double kReferenceLinkBytesPerSecond = 27.5e9;
    // Promotions per layer and token at the decode rate (a forced-token call takes one).
    static constexpr std::size_t kDecodePromotionsPerLayer = DecodePromotions::kPerLayer;

    // The priority of the streams beside the routed experts (the staging fork's here, the Program's shared-expert
    // and split streams): the device's greatest, which the decode graphs keep as node priorities
    // (core/decode_graph.cpp), so their short kernels take an SM as the routed experts' CTAs retire, as
    // Qwen3.8-Flash-Next's Program measured. Ornith, full layout, MTP auto, 2 interleaved pairs (2026-10-30):
    // decode after a 1,280-token prompt 101.24 against 101.04 tok/s, after 32,768 101.73 against 100.72.
    [[nodiscard]] static int side_stream_priority();

    // The staging slots and the device bytes the constructor allocates (staging and the residency's
    // tables), for the Program's device plan.
    [[nodiscard]] static std::int32_t staging_slots(const OffloadSetup& setup, const OffloadOptions& options) noexcept;
    [[nodiscard]] static std::uint64_t record_stride(const OffloadSetup& setup);
    [[nodiscard]] static std::uint64_t fixed_bytes(const OffloadSetup& setup, const OffloadOptions& options);

    // Opens the VRAM source, allocates the staging slots and creates the residency (no frames yet).
    ExpertOffload(OffloadSetup setup, OffloadOptions options, Diagnostic diagnostic);
    ~ExpertOffload();
    ExpertOffload(const ExpertOffload&)            = delete;
    ExpertOffload& operator=(const ExpertOffload&) = delete;

    // The VRAM source the Program's SpillGuard checks its own fixed allocations with.
    [[nodiscard]] VramBudgetSource& vram() noexcept { return *vram_; }

    // After the Program's fixed allocations: the SSD tier, the link, the stream, the CPU service and
    // its rates, the frames (sized from free memory for `demand`'s graphs and headroom), the VRAM
    // monitor, the warm start and the route trace. The prefill chunk is fitted to the cache before
    // (the Engine's offloaded_prefill_lent, from the frames Engine::plan estimates).
    void start(cudaStream_t compute);

    // A layer's MoE source: its frames, host records (or tier tables), scales, geometry, staging, CPU
    // channel, fetch channel and error word. The per-call fields stay unset: landing (landing_slots(),
    // landing_table(), landed_log() for a graphed round's forked calls), fork and overlap streams
    // (fork_stream()/overlap_stream()), the stream ring (prefetched) and tail skip (tail_skip_rank()).
    [[nodiscard]] ops::MoeExpertSource source(std::uint32_t layer) const;
    [[nodiscard]] std::int32_t* route_log() noexcept { return residency_->route_log(); }
    [[nodiscard]] std::size_t route_stride() const noexcept { return residency_->route_stride(); }
    [[nodiscard]] const std::int32_t* landing_table() const noexcept { return residency_->landing_table(); }
    [[nodiscard]] std::int32_t* landed_log() noexcept { return residency_->landed_log(); }
    [[nodiscard]] static constexpr std::int32_t landing_slots() noexcept {
        return static_cast<std::int32_t>(ExpertResidency::kLandingSlots);
    }
    // The fork route's stream and events (graphed decode and verification calls) and the overlap
    // route's (eager prefill calls), owned here.
    [[nodiscard]] cudaStream_t fork_stream() const noexcept { return overlap_.stream; }
    [[nodiscard]] std::span<const cudaEvent_t, 2> fork_events() const noexcept {
        return std::span<const cudaEvent_t, 2>(overlap_.events.data(), 2);
    }
    [[nodiscard]] cudaStream_t overlap_stream() const noexcept { return overlap_.stream; }
    [[nodiscard]] std::span<const cudaEvent_t, 5> overlap_events() const noexcept { return overlap_.events; }
    [[nodiscard]] std::int32_t tail_skip_rank() const noexcept { return static_cast<std::int32_t>(options_.expert_tail_skip); }
    [[nodiscard]] std::int32_t staging_slots() const noexcept { return staging_slots_; }
    [[nodiscard]] std::uint64_t record_stride() const noexcept { return record_stride_; }

    [[nodiscard]] ExpertResidency& residency() noexcept { return *residency_; }
    [[nodiscard]] const ExpertResidency& residency() const noexcept { return *residency_; }
    [[nodiscard]] HostExpertTier* tier() noexcept { return tier_.get(); }
    [[nodiscard]] const HostExpertTier* tier() const noexcept { return tier_.get(); }
    [[nodiscard]] ExpertStream* stream() noexcept { return stream_.get(); }
    [[nodiscard]] ops::offloaded_moe::CpuMissService* cpu_service() noexcept { return cpu_service_.get(); }
    // The cache's counters since startup and its size now (RuntimeStats::expert_cache).
    [[nodiscard]] ExpertCacheTotals totals() const noexcept;
    [[nodiscard]] const CpuSplitPolicy* split_policy() const noexcept { return split_.get(); }
    [[nodiscard]] double link_bytes_per_second() const noexcept { return link_bytes_per_second_; }
    [[nodiscard]] std::uint32_t frames() const noexcept { return residency_->frames(); }
    // The memory summary's expert-cache facts (MemorySummary::expert_cache).
    [[nodiscard]] ExpertCacheMemorySummary memory_summary() const noexcept;
    // Adds the expert cache's parts to `out` (RuntimeStats::memory): its frames that hold experts (frames lent to a
    // prompt's wide pass or stream are workspace while lent), its miss staging, the records in RAM and, with the SSD
    // tier, those read from the artifact, and the headroom its sizing kept free. Engine thread; O(1).
    void add_memory_usage(MemoryUsage& out) const noexcept;

    // ---- round hooks ----
    // Before a round's calls: wakes the CPU service and opens the residency's round (landing for
    // decode and verification rounds; `walking` while a layer walk spans rounds).
    void before_round(cudaStream_t compute, bool landing, bool walking = false, std::uint32_t stream_slots = 0);
    void enqueue_route_download(cudaStream_t compute, std::int32_t columns) {
        residency_->enqueue_route_download(compute, columns);
    }
    // After every synchronization of a round with offloaded layers: a call that could not serve an
    // expert left undefined outputs; throws RecoverableExecutionError naming the layer (the round's
    // requests fail, the Engine keeps serving), or runtime_error when the CPU service or the tier's
    // read agent stopped. `model` names the model in the message. Returns normally when clean.
    void check_error(const std::string& model);
    // Whether the last check_error failed a round (the Program drops the prefix entries it published).
    [[nodiscard]] bool take_failed_round() noexcept {
        const bool failed = failed_round_;
        failed_round_     = false;
        return failed;
    }

    // A failed round's recovery, with the device idle: the CPU service forgets what the round left in its channel
    // (CpuMissService::reset). False when it cannot: no further round may use the experts.
    [[nodiscard]] bool reset_cpu_service() noexcept { return cpu_service_ == nullptr || cpu_service_->reset(); }

    // A round as the route trace records it (ignored without a trace): its kind, `rows` rows of
    // `width` columns from `lanes` (one per row), and a prefill call's first position.
    struct TracedRound {
        RouteTraceKind kind   = RouteTraceKind::Decode;
        std::int32_t rows     = 1;
        std::int32_t width    = 1;
        std::uint32_t position = RouteTrace::kUnknownPosition;
        std::span<const std::int32_t> lanes;
    };
    // A decode or verification round's cache update, deferred past its commit's enqueue so the policy
    // overlaps that GPU work (Flash-Next §19.3.5): defer() after the round's synchronization, settle()
    // once the commit is enqueued. `tokens` is the longest row's advance; with `live` only its
    // flagged columns count as uses (a verification's accepted columns).
    void defer(std::int32_t columns, std::uint32_t tokens, const TracedRound& round,
               std::span<const std::uint8_t> live = {});
    void settle(cudaStream_t compute);
    void drop_deferred() noexcept { deferred_.pending = false; }
    // After a GPU memory shortage (ExpertResidency::rebuild): the stream's loans end before the lanes are released, and the
    // cache starts again from the weights once they are.
    void forget_loans() noexcept {
        leases_ = {};
        residency_->forget_loans();
    }
    [[nodiscard]] bool rebuild(cudaStream_t compute) noexcept {
        const bool rebuilt = residency_->rebuild(compute);
        if (elastic_) { elastic_->resync(); }
        return rebuilt;
    }
    [[nodiscard]] bool half_changed() const noexcept { return residency_->half_changed(); }
    // After a failed round, with the device idle (ExpertResidency::abandon_round).
    void abandon_round() noexcept { residency_->abandon_round(); }
    // A prefill or forced call's update (after its synchronization): `promotions` per layer, the call
    // advancing `tokens` positions; `live` (one flag per column, empty: every column) as defer's.
    void after_call(cudaStream_t compute, std::int32_t columns, std::uint32_t tokens, std::size_t promotions,
                    const TracedRound& round, std::span<const std::uint8_t> live = {});
    // Promotions per layer for a round advancing `tokens` tokens (decode_promotions.h).
    [[nodiscard]] std::size_t decode_budget(std::uint32_t tokens);
    [[nodiscard]] std::uint64_t promotion_interval() const noexcept;

    // A prompt's routes credit the cache at its end (design §19.3.27): a prefill call's per-token
    // routes (read from the route log its after_call is about to apply; a layer walk's span counts
    // its last chunk) add to its lane's uses, and at the prompt's end, after its last after_call, an
    // expert every counted token routed to gains kPromptSeedCredit of count, the others in
    // proportion. A lane's uses clear when it binds a new request.
    void note_prompt_routes(std::uint32_t lane, std::int32_t columns);
    void seed_prompt(std::uint32_t lane);
    void clear_prompt_uses(std::uint32_t lane);

    // ---- frames and memory ----
    // At a boundary (nothing in flight): resizes the frames to the control law's target. `idle`: no
    // request is active.
    void apply_vram_target(cudaStream_t compute, bool idle) { elastic_->apply(compute, idle); }
    [[nodiscard]] ElasticFrames& elastic_frames() noexcept { return *elastic_; }
    void set_maintenance_waker(std::function<void()> waker) { elastic_->set_waker(std::move(waker)); }
    // A Program-side condition the monitor thread also wakes the idle engine for (the elastic KV's idle
    // shrink); it must be cheap and thread-safe.
    void set_maintenance_due(std::function<bool()> due) { elastic_->set_due(std::move(due)); }
    // Between requests: the VRAM target, and the saved state every ten minutes of rounds.
    void maintain(cudaStream_t compute);
    void save_state() noexcept;
    void report_layers() noexcept;
    [[nodiscard]] std::string request_report(const ExpertResidency::Stats& at_admission, std::uint64_t cpu_at_admission,
                                             const HostExpertTier::Stats* tier_at_admission) const;
    // A finished request's request_report as a Debug diagnostic.
    void report_request(const ExpertResidency::Stats& at_admission, std::uint64_t cpu_at_admission,
                        const HostExpertTier::Stats* tier_at_admission) const noexcept;
    // Misses the CPU service has served since start (0 without one).
    [[nodiscard]] std::uint64_t cpu_served() const noexcept;

    // ---- prefill stream and frame leases ----
    // Whether a call of `width` columns streams: lends the ring (and `extra` leases' bytes, each one
    // contiguous run: the Program's wide workspace and a layer walk's area) when none is held.
    struct StreamLeases {
        ExpertResidency::FrameLease ring, wide, walk;
    };
    [[nodiscard]] bool lend_stream(std::int32_t width, std::uint64_t wide_bytes, std::uint64_t walk_bytes,
                                   cudaStream_t compute);
    [[nodiscard]] bool stream_lent() const noexcept { return leases_.ring.valid(); }
    [[nodiscard]] const StreamLeases& stream_leases() const noexcept { return leases_; }
    [[nodiscard]] DeviceSpan ring_span() const noexcept { return leases_.ring.memory; }
    // Returns the stream's leases (after the prompt's last streamed call is enqueued).
    void return_stream(cudaStream_t compute);
    // A lease for another use of device memory (a wide workspace without the stream, a vision window).
    [[nodiscard]] ExpertResidency::FrameLease lend(std::uint64_t bytes, cudaStream_t compute,
                                                   std::span<const cudaStream_t> writers);
    void give_back(ExpertResidency::FrameLease& lease, cudaStream_t compute) { residency_->give_back(lease, compute); }

    // ---- CPU ----
    [[nodiscard]] double cpu_expert_rate() const noexcept;
    [[nodiscard]] double cpu_column_rate() const noexcept;
    // A fixed decode miss divisor (OffloadOptions::cpu_pcie_divisor; 0: the share decides).
    [[nodiscard]] int pcie_divisor() const noexcept;
    // The link's share of a decode call's misses in 256ths (0 with a fixed divisor).
    [[nodiscard]] int pcie_share() const noexcept;
    // The widest CPU-assisted prefill call, and the narrowest streamed one (one more).
    [[nodiscard]] std::int32_t assist_max_columns() const noexcept;
    [[nodiscard]] std::int32_t stream_min_columns() const noexcept { return assist_max_columns() + 1; }
    struct AssistShare {
        int share = 0, wide = 0, ramp_from = 0;
    };
    [[nodiscard]] bool wide_assist() const noexcept;
    [[nodiscard]] AssistShare assist_link_share() const noexcept;
    // Plain decode's one-column divisor by context (placement.h plain_divisor; Flash-Next: d = 1
    // below 1,536 tokens, 2 from there): its startup value, 0 when the rule does not apply.
    [[nodiscard]] int one_column_divisor() const noexcept;
    // Before a one-column decode round at `position` context tokens: the divisor word the calls read
    // follows the context (uploaded on `compute` when it changes). A no-op without the rule.
    void set_plain_position(std::int32_t position, cudaStream_t compute);
    // The widest call the prefill CPU split takes at the measured link.
    [[nodiscard]] std::int32_t split_columns() const noexcept;
    // The engine thread's logical CPUs (OffloadOptions::engine_isolate; 0: unpinned).
    [[nodiscard]] std::uint64_t engine_cpus() const noexcept { return placement_.engine; }

    // The route trace (optional; settle and after_call append their rounds).
    [[nodiscard]] RouteTrace* trace() noexcept { return trace_.get(); }

    // The engine's diagnostic sink, for the Program's memory events beside the cache's (elastic KV).
    void report(const std::string& text, DiagnosticLevel level = DiagnosticLevel::Info) const noexcept {
        diagnostic(text, level);
    }

private:
    void measure_link();
    // One reading of the CPU team's rates; nullopt without expert records in RAM (the reference rates stand).
    [[nodiscard]] std::optional<CpuRateReading> measure_cpu_rate();
    // The rates the decode split takes: readings until they settle (settle_cpu_rates), the best standing, and their
    // report.
    void measure_cpu_rate_settled();
    // INFERNIX_TMP_CPU_PROBE_DETAIL=1 (candidates §11.2 OR-08): the team's rates on the same 32 records
    // where they live (the tier's slots or the registered banks), in registered VirtualAlloc copies and
    // in cudaHostAlloc copies, logged once at startup.
    void cpu_probe_detail();
    void create_tier();
    // The exclusive layout's slots and shadow floor in `tier` (exclusive_), or the plain tier's when its budget
    // or the frames are short of them.
    void plan_exclusive(const ExpertStore& store, HostExpertTier::Options& tier);
    void create_stream();
    void create_cpu_service();
    void size_frames(cudaStream_t compute);
    void warm_start(cudaStream_t compute);
    [[nodiscard]] VramDemand frame_demand(std::uint64_t frame_bytes) const;
    void diagnostic(const std::string& text, DiagnosticLevel level = DiagnosticLevel::Info) const noexcept;
    // A record's host address for the CPU and the rate probe: the pinned bank, or the tier's RAM copy; and its CSF
    // table when the bank's record is compressed (null: expanded).
    [[nodiscard]] const std::uint8_t* host_record(std::uint32_t layer, std::uint32_t expert) const;
    [[nodiscard]] const std::uint32_t* host_csf(std::uint32_t layer, std::uint32_t expert) const;
    // Every layer's bank tables (an empty vector when no bank is compressed): set_csf's argument.
    [[nodiscard]] std::vector<ops::offloaded_moe::csf::BankTables> csf_tables() const;

    OffloadSetup setup_;
    OffloadOptions options_;
    Diagnostic diagnostic_;
    std::unique_ptr<VramBudgetSource> vram_;
    std::uint64_t record_stride_ = 0;
    std::vector<std::uint64_t> host_strides_;
    std::int32_t staging_slots_  = 0;
    DeviceBuffer staging_;
    // Plain decode's divisor word (one_column_divisor() != 0): the device I32 the one-column calls read,
    // its pinned source and the value last uploaded.
    DeviceBuffer divisor_word_;
    PinnedHostBuffer divisor_host_{16};
    std::int32_t divisor_now_ = 0;
    // The CPU expert team's worker count and CPUs (INFERNIX_TMP_CPU_PLACEMENT, OffloadOptions::engine_isolate).
    CpuPlacement placement_;
    std::unique_ptr<ExpertResidency> residency_;
    std::optional<ExpertStore> striped_store_;
    std::unique_ptr<ops::offloaded_moe::FetchChannel> fetch_channel_;
    std::unique_ptr<HostExpertTier> tier_;
    ExclusiveTier exclusive_; // the exclusive layout's tier (slots 0: not exclusive)
    PinnedHostBuffer error_{64};
    std::unique_ptr<ExpertStream> stream_;
    std::unique_ptr<ops::offloaded_moe::CpuMissService> cpu_service_;
    std::unique_ptr<CpuSplitPolicy> split_;
    double link_bytes_per_second_ = kReferenceLinkBytesPerSecond;
    double cpu_expert_rate_ = 0.0, cpu_column_rate_ = 0.0; // 0 until measured
    bool failed_round_ = false;

    // The fork / overlap stream and its events (start, staged[2], consumed[2]; the fork uses the first two).
    struct Overlap {
        ~Overlap();
        cudaStream_t stream = nullptr;
        std::array<cudaEvent_t, 5> events{};
    };
    Overlap overlap_;

    void trace_round(const TracedRound& round, std::uint32_t tokens, std::size_t budget,
                     std::span<const std::uint8_t> live);

    struct Deferred {
        std::int32_t columns = 0;
        std::uint32_t tokens = 0;
        std::vector<std::uint8_t> live;
        TracedRound round;
        std::vector<std::int32_t> lanes; // round.lanes' copy
        bool pending = false;
    };
    Deferred deferred_;
    DecodePromotions decode_promotions_;

    // Prompt credit (design §19.3.27), per lane: per key, the prompt tokens routed to it.
    struct PromptUses {
        std::vector<std::uint32_t> uses;
        std::uint32_t counted = 0;
    };
    std::vector<PromptUses> prompt_;

    StreamLeases leases_;
    // The stream's counters when the ring was lent (the copy-ahead's report at its return).
    ExpertStream::Stats stream_at_lease_;

    using Clock = std::chrono::steady_clock;
    VramSizing sizing_;
    // The frames' size at run time (the VRAM monitor, design §19.3.7). After the residency and the source it uses.
    std::unique_ptr<ElasticFrames> elastic_;

    // Saved state.
    expert_cache::StateSaveSchedule state_schedule_;

    std::unique_ptr<RouteTrace> trace_;
};

namespace testing {
// Fault injection for engine-level tests: the `checks`-th later check_error (one per prefill call or
// decode round, process-wide) reports a failed expert read of layer 0, as a real one would. 0 disarms.
void set_expert_fault(std::uint32_t checks) noexcept;
// Consumes one check; true on the armed one.
[[nodiscard]] bool take_expert_fault() noexcept;
} // namespace testing

} // namespace infernix::runtime::expert_offload
