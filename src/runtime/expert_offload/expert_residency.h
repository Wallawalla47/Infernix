#pragma once

// The VRAM expert cache of the Qwen4 Program (docs/maintainer/qwen3_8-flash-next-design.md
// §9): pools of device frames, each frame holding one routed expert's record, the per-layer frame
// tables the MoE kernels read (frame or -1: read the pinned bank zero-copy), the route log of every
// round, and the LFRU policy (expert_cache::CacheController) that decides promotions and evictions
// at round boundaries.
//
// Pools (size classes; docs/maintainer/qwen3_8-flash-next-design.md §19.3.25). The layers whose
// records share a stride share a pool: its frames have that pitch, and its own LFRU decides among
// its layers' experts. An NVFP4 or block-FP8 artifact has one pool; a GGUF import's layers have up
// to seven record sizes. Frames are sized as average frames (frame_bytes(), the mean of the layers'
// strides): resize(n) gives every layer n / layers frames (one pool: n exactly), so the cache holds
// as many experts as its bytes allow (replay: static classes within 0.14 points of a byte-exact
// LFRU). A layer's table holds frame indices in its pool (frame_base(layer), frame_pitch(layer)).
//
// Ordering. Rounds run on the compute stream and the Program synchronizes at the end of each. At
// the boundary the policy's evictions are applied to the device tables on the compute stream
// before the next round, and the promotions' copies run on a copy stream that first waits for that
// table update, so no kernel can read a frame while it is overwritten. A promoted expert becomes
// visible in its table only after its copy has completed. Expert outputs are placement-invariant
// (design §16.2), so the round a promotion lands in does not change any result.
//
// SSD tier (design §19.3.7, attach_tier). The banks are not in RAM: a key's record is in a frame, in
// a RAM slot of the HostExpertTier, or only in the artifact. The residency then keeps a per-layer
// table of host record pointers (null: SSD-only) beside the frame table, uploaded with it before
// each round after the tier's boundary; promotions copy from RAM slots, pinned in the tier while
// queued and while the copy runs; only keys with a host copy are admitted (SSD-only experts reach
// VRAM through landing); each round's routed keys feed the tier's decayed LFU. A VRAM victim with a
// host copy keeps it (a shadow becomes a resident); one without is demoted when it outranks the
// RAM victim and the boundary's allowance lasts (32 per decode boundary): its frame stays held and
// readable while a D2H stream copies it to a RAM slot, and the next before_round after the copy
// publishes the slot and frees the frame. Evictions the gate refuses stop that layer's admissions.
// Lending and resizing finish pending demotions first and drop, not demote, their victims.
//
// Size. Each pool's frames live in a VMM arena whose base never moves (design §19.3.7): resize()
// backs more frames chunk by chunk, or releases the top chunks after evicting the lowest-score
// experts and moving the survivors below the new top, so kernels and captured graphs keep their
// addresses. Without VMM the frames are one allocation per pool of the first size.

#include "core/arena.h"
#include "core/device.h"
#include "core/vmm_arena.h"
#include "core/vram_budget.h"
#include "ops/offloaded_sparse_moe/csf_record.h"
#include "runtime/expert_offload/memory_plan.h"
#include "runtime/expert_offload/expert_cache.h"
#include "runtime/expert_offload/memory_plan.h"
#include "runtime/expert_offload/route_predictor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace infernix::runtime::expert_offload {

class HostExpertTier;

// The routed experts a residency caches: its offloaded layers, each layer's routed experts and the
// experts one column routes.
struct ExpertLayout {
    std::uint32_t layers  = 0;
    std::uint32_t experts = 0;
    std::uint32_t top_k   = 0;
    // Serial passes may use additional free frames on prefill.
    // Zero keeps landing exclusive to decode and verification.
    std::uint32_t prefill_landing_slots = 0;
    // Whether decode's staged misses land in free frames (S4). False where its calls stage none (MoeExpertSource::
    // misses_in_place): no frame is held for them, and its rounds fill the cache's room with what they missed (kFillPerLayer).
    bool decode_lands = true;
};

class ExpertResidency {
public:
    struct Stats {
        std::uint64_t routed     = 0; // routed (layer, expert) uses, summed over rounds' groups
        std::uint64_t hits       = 0; // of those, resident in a frame at the round's start
        std::uint64_t decode_routed = 0; // routed and hits of decode and verification rounds only
        std::uint64_t decode_hits   = 0;
        std::uint64_t promotions = 0; // expert copies issued
        std::uint64_t lent_frames    = 0; // frames lent now (in their pools' frames)
        std::uint64_t lend_evictions   = 0; // lowest-score experts evicted to lend frames, since start
        std::uint64_t lend_relocations = 0; // experts moved out of lent runs by device copies, since start
        // SSD tier: the victims of loans and shrinks that kept a RAM copy, and those that became SSD-only.
        std::uint64_t loan_victims_kept = 0, loan_victims_lost = 0;
        // SSD tier: the tier's shadows (RAM copies of VRAM experts) just before the last loan.
        std::uint64_t shadows_at_loan = 0;
        std::uint64_t seeded         = 0; // experts loaded by the warm start
        std::uint64_t landed         = 0; // staged misses landed in reserved frames and adopted (S4)
        std::uint64_t duplicate_landings = 0; // staged again while a promotion was still pending
        std::uint64_t demotions      = 0; // SSD tier: VRAM victims copied to RAM (T4)
        std::uint64_t refill_fallbacks = 0; // SSD tier: demotions whose refill read failed, copied over the link
        std::uint64_t d2h_demotions    = 0; // SSD tier: demotions copied over the link (no refill id, or past the budget)
        std::uint64_t unpinned_promotions = 0; // SSD tier: promotions of unpinned records (bounced)
        std::uint64_t csf_promotions      = 0; // SSD tier: promotions of compressed slots (expanded in their frames)
    };
    // Landing frames per layer and round (design §19.3.5 S4): free frames are reserved before a
    // decode or verification round, the round's forked MoE calls copy their first staged misses
    // into them instead of staging slots, and the round's settle adopts them as resident.
    static constexpr std::uint32_t kLandingSlots = 16;
    static constexpr std::uint32_t landing_stride(const ExpertLayout& layout) noexcept {
        return layout.prefill_landing_slots > kLandingSlots ? layout.prefill_landing_slots : kLandingSlots;
    }
    // Where decode lands nothing (ExpertLayout::decode_lands), a decode round admits up to this many of a layer's missed experts while the cache
    // has room, even on a smaller budget of its caller's, once the last loads have landed. A budget admits its own beside loads under way. So a
    // few a layer are under way, and the next loan, which waits for them, waits a few ms. A loan's victims all at once were a queue of 140 ms before the next prompt call (Qwen4-35B-A3B FP8 behind a
    // prompt of 96K tokens, 26 December 2026).
    static constexpr std::size_t kFillPerLayer = 2;
    // LFRU counts halve every this many ticks (layer calls, ~170 plain rounds; design §9.3): on
    // greedy decode traces of 14 mixed requests, 9-12 % fewer misses than never halving. A pool
    // ticks once per call of its layers, so its period is this share of its layers.
    static constexpr std::uint32_t kLfruHalvingPeriod = 8192;
    // A demotion refills RAM from the artifact while that read would land within this many seconds behind the
    // refills in flight; otherwise it copies the frame over the link (demote_or_drop).
    static constexpr double kRefillBudget = 0.004;

    using SavedState = expert_cache::SavedState;
    [[nodiscard]] SavedState saved_state() const;
    // Before the first round: seeds the counts (each capped at `count_cap`, so a stale expert
    // yields to new uses) and loads at most `max_keys` of the ranked keys, best first, into free
    // frames (each pool its share), waiting for the copies. Returns the number loaded.
    std::uint32_t warm_start(const SavedState& state, std::uint32_t count_cap, std::uint32_t max_keys,
                             cudaStream_t compute);

    // banks[l]: layer l's pinned host records at the address the device reads them
    // (WeightParent::device; a host address mapped elsewhere is refused), null entries with a tier;
    // host_strides[l]: their record stride, each at most record_stride (empty: every layer's is
    // record_stride). The layers of one stride share a pool of frames of that pitch. max_columns: the
    // most columns one round routes. The cache starts with no frames: resize() backs them.
    // The VRAM cache's promotion policy: the LFRU's budgeted admission, or Basalt's adaptive tier (decayed live route
    // counts, swaps that lead by a margin; adaptive_round).
    enum class VramPolicy : std::uint8_t { Lfru, Adaptive };
    ExpertResidency(const ExpertLayout& layout, std::vector<const std::uint8_t*> banks, std::uint64_t record_stride,
                    std::int32_t max_columns, int device, std::vector<std::uint64_t> host_strides = {},
                    VramPolicy policy = VramPolicy::Lfru);
    // Resident mode (models::qwen4's resident expert banks, LoadOptions::resident_experts): every routed expert is
    // read in place from its device-resident bank, so the residency has no frames (frames() == 0: nothing to lend), no
    // route log and no landing frames; its tables say -1 for every expert and are never uploaded again, and every
    // per-round method (before_round, enqueue_route_download, after_round, after_parts, seed_prompt, tier_step,
    // publish_promotions) does nothing.
    struct Resident {};
    ExpertResidency(Resident, const ExpertLayout& layout);
    [[nodiscard]] bool resident() const noexcept { return resident_; }
    ~ExpertResidency();
    // Banks of CSF records (ops/offloaded_sparse_moe/csf_record.h; full mode, before any promotion): tables[l] is
    // layer l's bank tables, empty for an expanded bank. A promotion of such a record copies its compressed bytes into
    // the frame and expands it there (csf::expand_in_place) on a low-priority stream of its own, so the copy engine
    // never waits for the expansion; the promotion's batch completes once its expansions have. A CSF tier
    // (HostExpertTier::Options::csf, attach_tier) promotes its compressed slots the same way, with their own tables.
    void set_csf(std::vector<ops::offloaded_moe::csf::BankTables> tables, const ops::offloaded_moe::ExpertShape& shape);
    ExpertResidency(const ExpertResidency&)            = delete;
    ExpertResidency& operator=(const ExpertResidency&) = delete;

    // Device bytes besides the frames: the frame tables and the route log.
    [[nodiscard]] static std::uint64_t table_bytes(const ExpertLayout& layout, std::int32_t max_columns) noexcept;
    // Of table_bytes, the route log's: an allocation of its own (the tables beside it are each under 2 MiB).
    [[nodiscard]] static std::uint64_t route_bytes(const ExpertLayout& layout, std::int32_t max_columns) noexcept;
    // Frames the cache uses at most: every routed expert but one.
    [[nodiscard]] static std::uint32_t max_frames(const ExpertLayout& layout) noexcept;
    // The average frame's bytes for these strides (the sizing unit of frames(), resize() and the
    // device plan): the mean record stride, rounded up.
    [[nodiscard]] static std::uint64_t average_frame_bytes(std::span<const std::uint64_t> strides) noexcept;
    // Bytes a pool's frames are mapped in (whole chunks); a grow or shrink moves in these steps.
    static constexpr std::size_t kChunkBytes = 64ULL << 20;

    struct Resize {
        std::uint32_t frames  = 0;     // frames backed afterwards, over every pool
        std::uint64_t spilled = 0;     // bytes of a chunk the driver placed in system memory (given back)
        bool refused          = false; // the device had no memory for the next chunk
        bool short_of_room    = false; // a grow stopped: free memory no longer left the next chunk (growth_room)
        bool lent             = false; // a lease holds frames: nothing changed
        std::string spill_readings;    // with `spilled`: the readings that found it (SpillGuard::readings)
    };
    // Backs `frames` frames over the pools (every layer frames / layers; clamped to frame_limit());
    // unchanged while frames are lent. Call only between rounds, with nothing in flight on the
    // compute stream: promotion copies are waited for, then a shrink evicts each pool's
    // lowest-score experts, moves the survivors above its new top below it on `compute` and
    // releases the top chunks; a grow maps chunks one at a time, one pool after another in turn (grow_pools),
    // stops at the first the driver refuses or places in system memory (`vram` tells), and fills the new
    // frames from the queue.
    // With `limit`, a grow reads free memory before each chunk (one allocation without VMM) and maps it only
    // while growth_room covers it, so free memory that went since sizing stops it short of `frames`
    // (short_of_room) instead of mapping past the budget. Without VMM only the first call allocates.
    Resize resize(std::uint32_t frames, cudaStream_t compute, VramBudgetSource& vram,
                  std::optional<GrowthLimit> limit = std::nullopt);
    // Shrinks the pools until they have unmapped at least `bytes` (pool_bytes() measured, not frames at the average
    // frame), never growing one: each pool goes down to its even share of a smaller total, as resize splits it, and a
    // pool already under that share keeps its frames. After a grow that stopped part way (the first, smallest-stride
    // pools grown, the rest not) the pools are uneven, and resize(frames - bytes / frame_bytes()) frees less than
    // `bytes`, or nothing: its even split grows the pools under their share into the memory the others gave (the KV
    // pool's growth then found no memory, GitHub #92's shape). `freed` reports the bytes unmapped; `frames` is
    // unchanged while frames are lent. Same calling rules as resize.
    struct Shrink {
        std::uint32_t frames = 0; // frames backed afterwards
        std::uint64_t freed  = 0; // bytes the pools unmapped
        bool lent            = false; // a lease holds frames: nothing moved
    };
    Shrink shrink_bytes(std::uint64_t bytes, cudaStream_t compute, VramBudgetSource& vram);
    // Frame lending (design §19.3.2, "Frame lending"): a contiguous run of one pool's frames serves
    // another use of device memory (the prefill stream's ring and areas, the Vision window) and
    // comes back. Lent frames hold no expert and are never resized; decode graphs reach frames
    // through the tables, so lending invalidates none.
    struct FrameLease {
        std::uint32_t pool = 0, first = 0, count = 0;
        DeviceSpan memory; // the run's bytes (whole frames of its pool)
        std::uint32_t generation = 0; // the cache's at the loan: after a rebuild the frames are the cache's again
        [[nodiscard]] bool valid() const noexcept { return count != 0; }
    };
    // Bytes that may be lent now as one run: the largest of the pools' runs (backed, not lent,
    // above the quarter each pool always keeps).
    [[nodiscard]] std::uint64_t lendable_bytes() const noexcept;
    // The pitch of the pool a lease comes from (the one with the most lendable bytes), and its layers.
    [[nodiscard]] std::uint64_t lend_pitch() const noexcept;
    [[nodiscard]] std::uint32_t lend_layers() const noexcept;
    // What serving never gives up aside, the most bytes any one pool lends with no lease out (independent of the leases
    // now out, which change the pool lendable_bytes ranks first).
    [[nodiscard]] std::uint64_t lend_capacity_bytes() const noexcept;
    // The same were the cache `frames` frames, split among the pools as resize splits them (a cache
    // the KV pool's growth has shrunk): the most frames one pool lends with no lease out, and its pitch.
    // (expert_offload::lend_capacity counts a cache not built yet the same way.)
    using LendCapacity = expert_offload::LendCapacity;
    [[nodiscard]] LendCapacity lend_capacity(std::uint32_t frames) const;
    // The layers whose experts a lease's frames held (its pool's).
    [[nodiscard]] std::uint32_t lease_layers(const FrameLease& lease) const noexcept {
        return lease.valid() ? static_cast<std::uint32_t>(pools_[lease.pool].layers.size()) : 0U;
    }
    // Between rounds (no round in flight): evicts the experts of the lending pool's cheapest run of
    // frames covering `bytes` (avoiding frames that in-flight promotions target while it can),
    // uploads the table on `compute`, and makes `compute` and every `writers` stream wait for each
    // in-flight promotion batch that targets the run.
    FrameLease lend(std::uint64_t bytes, cudaStream_t compute, std::span<const cudaStream_t> writers);
    // Splits a lease after its first `head_bytes` (rounded up to whole frames): the lease keeps the
    // head, the tail is returned (invalid when nothing is left).
    [[nodiscard]] FrameLease split(FrameLease& lease, std::uint64_t head_bytes) const;
    // Returns a lease. The caller has ordered `compute` after every access to it; promotions into
    // its frames start after `compute` reaches this point.
    void give_back(FrameLease& lease, cudaStream_t compute);
    // A lease taken in a scope that can still fail before its owner holds it: given back when the hold dies still
    // holding it (a lease left lent stops every later resize), handed over by release(). The give-back issues
    // loads; a failure there while another failure unwinds is dropped (the first one goes on to recovery).
    class LeaseHold {
    public:
        LeaseHold() noexcept = default;
        LeaseHold(ExpertResidency& residency, FrameLease lease, cudaStream_t compute) noexcept
            : residency_(lease.valid() ? &residency : nullptr), lease_(lease), compute_(compute) {}
        LeaseHold(LeaseHold&& other) noexcept
            : residency_(std::exchange(other.residency_, nullptr)), lease_(std::exchange(other.lease_, {})),
              compute_(other.compute_) {}
        LeaseHold& operator=(LeaseHold&& other) noexcept {
            if (this != &other) {
                reset();
                residency_ = std::exchange(other.residency_, nullptr);
                lease_     = std::exchange(other.lease_, {});
                compute_   = other.compute_;
            }
            return *this;
        }
        LeaseHold(const LeaseHold&)            = delete;
        LeaseHold& operator=(const LeaseHold&) = delete;
        ~LeaseHold() { reset(); }

        [[nodiscard]] const FrameLease& get() const noexcept { return lease_; }
        [[nodiscard]] FrameLease release() noexcept {
            residency_ = nullptr;
            return std::exchange(lease_, {});
        }
        // Gives the lease back now, failures included (a path that is not unwinding another failure).
        void give_back() {
            if (ExpertResidency* residency = std::exchange(residency_, nullptr)) { residency->give_back(lease_, compute_); }
            lease_ = {};
        }
        void reset() noexcept {
            if (ExpertResidency* residency = std::exchange(residency_, nullptr)) {
                try {
                    residency->give_back(lease_, compute_);
                } catch (...) {}
            }
            lease_ = {};
        }

    private:
        ExpertResidency* residency_ = nullptr;
        FrameLease lease_;
        cudaStream_t compute_ = nullptr;
    };

    // ---- after a GPU memory shortage
    // An operation that an exception ended half way leaves the policy, the tables, the loads and the loans telling
    // different stories. It is marked, whoever drops the exception, and the next operation reports a shortage instead of
    // computing from the wrong frames. The Program's recovery then rebuilds: forget_loans() before it releases its lanes
    // (the leases out end: giving one back only clears it), rebuild() once none computes in a frame any more.
    [[nodiscard]] bool half_changed() const noexcept { return half_changed_; }
    void forget_loans() noexcept;
    // Every expert absent; no load, demotion, reservation or loan under way; both tables written again; then a warm start
    // from the ranking as it stood (none when memory is still short: the cache fills as after a cold start). The bytes in
    // the frames are not trusted: work enqueued before the shortage may never have run. With an SSD tier its round is
    // closed first (abandon_round). False: the device does not answer.
    [[nodiscard]] bool rebuild(cudaStream_t compute) noexcept;

    // SSD tier mode: records come from `tier` (owned by the caller, outliving this), not the banks.
    // Before the first round and before warm_start. `exclusive`: the exclusive RAM layout's tier (RAM holds what
    // VRAM does not), whose loans keep their returned frames free for landings.
    void attach_tier(HostExpertTier* tier, bool exclusive = false);
    [[nodiscard]] bool tiered() const noexcept { return tier_ != nullptr; }
    // Layer l's host record pointers (device [E]; null entries: SSD-only), or null without a tier.
    [[nodiscard]] const std::uint8_t* const* record_table(std::uint32_t layer) const noexcept;

    // Whether the pools can resize after their first size (VMM).
    [[nodiscard]] bool elastic() const noexcept { return !pools_.empty() && pools_.front().arena != nullptr; }
    [[nodiscard]] std::uint32_t frame_limit() const noexcept;
    // Bytes the frames occupy now (whole chunks with VMM), over every pool.
    [[nodiscard]] std::uint64_t pool_bytes() const noexcept;
    // Bytes the pools occupy holding `frames` frames as resize splits them (every pool's share at its own pitch, whole
    // chunks with VMM): the exact sizing unit, where frames x frame_bytes() is the average's estimate, short or long by
    // the pools' chunk rounding and their limits (GitHub #92, point 3). Non-decreasing in `frames`.
    [[nodiscard]] std::uint64_t bytes_for_frames(std::uint32_t frames) const;
    [[nodiscard]] std::size_t pools() const noexcept { return pools_.size(); }

    // Where layer `layer`'s frames are: frame f at frame_base(layer) + f * frame_pitch(layer).
    [[nodiscard]] const std::uint8_t* frame_base(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::uint64_t frame_pitch(std::uint32_t layer) const noexcept;
    // The average frame's bytes (average_frame_bytes of the layers' strides).
    [[nodiscard]] std::uint64_t frame_bytes() const noexcept { return frame_bytes_; }
    // The host memory this object has page-locked: the tables', route log's, landing tables' and (with a tier) record
    // table's host copies, every pinned allocation it makes. For a caller that guards its device allocations by the
    // process's shared system memory use (SpillGuard::end), which page-locked memory raises too.
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept {
        return table_host_.size() + route_host_.size() + landing_host_.size() + landed_host_.size() +
               records_host_.size();
    }
    [[nodiscard]] const std::int32_t* table(std::uint32_t layer) const noexcept;
    // The promotion policy's score of an expert (LfruPolicy::score), comparable within its layer.
    [[nodiscard]] double score(std::uint32_t layer, std::uint32_t expert) const;
    // The host copy of every layer's table (I32 [layers][experts]), equal to the device tables
    // once before_round has uploaded them.
    [[nodiscard]] const std::int32_t* host_table() const noexcept {
        return static_cast<const std::int32_t*>(table_host_.data());
    }
    // Promotions queued for issue_loads that it has not issued: a RAM shrink of the SSD tier waits for none (an
    // unpinned record a pending promotion reads carries no pin).
    [[nodiscard]] bool loads_pending() const noexcept { return !load_commands_.empty(); }
    // Between rounds, before a RAM shrink of the SSD tier: waits for the promotions on the copy stream and publishes
    // them (as the next before_round would, which still uploads the table), so their slots' H2D pins go. A warm
    // start's promotions otherwise pin slots in most of the tier's chunks until the first round.
    void publish_promotions();
    [[nodiscard]] std::int32_t* route_log() noexcept { return static_cast<std::int32_t*>(route_device_.p); }
    [[nodiscard]] std::size_t route_stride() const noexcept { return route_stride_; }
    // The last downloaded route log (valid once its round has completed), as after_round reads it.
    [[nodiscard]] const std::int32_t* route_host() const noexcept {
        return static_cast<const std::int32_t*>(route_host_.data());
    }
    // Frames backed now, over every pool.
    [[nodiscard]] std::uint32_t frames() const noexcept;

    // Before a round: publishes the loads that completed since the last round, returns the
    // reservations of a round that was never settled, and with `landing` (decode and verification
    // rounds) reserves min(kLandingSlots, free frames / layers) landing frames per layer (each from
    // its pool) while the policies have room, uploading the landing table (frame or -1) and clearing
    // the landed log. With `walking` (another lane's round between a layer walk's steps) the walk
    // keeps its stream pins and the tier boundary allows no demotions, as at the walk's own step
    // boundaries (tier_step).
    // `stream_slots`: a layer walk's span begins, whose stream lends that many RAM slots for its
    // reads of SSD-only experts (HostExpertTier::lend_stream); a boundary outside a span returns them.
    void before_round(cudaStream_t compute, bool landing = false, bool walking = false, std::uint32_t stream_slots = 0);
    // A layer walk's step boundary, with the device idle, before the step's calls: the SSD tier closes
    // its round (or another lane's round already closed it) and opens the next (landings admitted, no
    // demotions while the walk holds lent frames) and the record pointers it changed are uploaded. A
    // walk's span is one residency round, but a tier round's tickets cover about one pass of the
    // experts: a step's layers once per chunk of the span. The tier answers the device's fetch
    // requests only while its round is open.
    void tier_step(cudaStream_t compute);
    // For a round or layer walk that will reach no after_round (a cancelled prompt, a failed round), the device idle and
    // the expert stream ended: closes the tier's round and takes back what the stream pinned and borrowed, so the RAM tier
    // can be resized before the next request.
    void abandon_round() noexcept;
    // The tier's changed record addresses, written to the device on `compute` for the kernels after it.
    void upload_records(cudaStream_t compute);
    // The landing table and landed log, device I32 [layers][landing_stride(layout)].
    // Only the first reserved_per_layer() entries per layer may be used this round.
    [[nodiscard]] std::uint32_t reserved_per_layer() const noexcept { return landing_per_layer_; }
    [[nodiscard]] const std::int32_t* landing_table() const noexcept {
        return static_cast<const std::int32_t*>(landing_device_.p);
    }
    [[nodiscard]] std::int32_t* landed_log() noexcept { return static_cast<std::int32_t*>(landed_device_.p); }
    // After the round's kernels are enqueued: downloads its route log (and landed log) with the round.
    void enqueue_route_download(cudaStream_t compute, std::int32_t columns);
    // After the round completed (the compute stream was synchronized): runs the policies over the
    // round's routes and issues their evictions and promotions. `per_layer_budget` caps the
    // promotions one layer's routes may start. A non-empty `live` (one flag per column) credits
    // only the flagged columns' experts: a verification round's rejected draft columns neither
    // count as uses nor start promotions (design section 11.3). A layer's landed experts are adopted
    // first and use up its budget: max(0, per_layer_budget - landed) promotions remain. `lanes` (one
    // per row of columns / rows; empty: one row) feed the route predictor of INFERNIX_TMP_ROUTE_PROTECT.
    // With `hold` the promotions wait for release_loads, or for the next call that needs them issued: the caller
    // launches its own small work first, which the link would otherwise carry beside them.
    void after_round(cudaStream_t compute, std::int32_t columns, std::size_t per_layer_budget,
                     std::span<const std::uint8_t> live = {}, std::span<const std::int32_t> lanes = {},
                     bool hold = false);
    // Issues the promotions an after_round held. They wait for nothing launched since on its stream.
    void release_loads();
    // One prefill call of a round that ran several as one (after_parts): its columns, the promotions one layer's
    // routes may start in it, and its lane (the route predictor's row).
    struct RoundPart {
        std::int32_t columns = 0;
        std::size_t budget   = 0;
        std::int32_t lane    = 0;
    };
    // after_round for a round that ran several prefill calls as one (Qwen4's pair call and prefill group; no live
    // flags, no landing frames): each part is a round of its own over its columns of the route log, in order, with
    // its own budget, counts, admissions, adaptive round and tier clock, so the cache keeps what it keeps after
    // those calls; the evictions and loads of all of them are issued once.
    void after_parts(cudaStream_t compute, std::span<const RoundPart> parts);
    // At a prompt's end (design §19.3.27): every key with uses[key] > 0 (the prompt's tokens that
    // routed to it, [layers][experts]) gains `scale * uses[key]` of LFRU count, used now. Nothing is
    // copied: the credit ranks the decode's admissions and evictions. Loading the best credited misses at
    // once lost (Dense8 MTP-3 0.993x-0.942x, IQ3_S 0.985x; removed 2026-10-28).
    void seed_prompt(std::span<const std::uint32_t> uses, double scale);

    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] bool frozen() const noexcept { return frozen_; }
    // The layer split of stats().routed and stats().hits: cumulative routed (layer, expert) uses
    // and resident-at-round-start hits per layer, indexed by layer. Exact counters, fixed at
    // construction, so the decode path only adds to them.
    [[nodiscard]] std::span<const std::uint64_t> routed_by_layer() const noexcept { return routed_by_layer_; }
    [[nodiscard]] std::span<const std::uint64_t> hits_by_layer() const noexcept { return hits_by_layer_; }

private:
    using Command = expert_cache::CacheController::Command;
    struct Pool {
        std::uint64_t pitch = 0;           // the layers' record stride
        std::vector<std::uint32_t> layers; // layers whose experts it holds
        std::uint32_t frames = 0, limit = 0;
        std::unique_ptr<VmmArena> arena;
        DeviceBuffer memory; // without VMM
        std::unique_ptr<expert_cache::CacheController> controller;
        std::vector<Command> commands; // scratch: the pool's commands of one operation
        [[nodiscard]] std::uint8_t* base() const noexcept;
    };

    // Marks the cache half changed when an exception leaves its scope.
    class Changing {
    public:
        explicit Changing(ExpertResidency& owner) noexcept : owner_(owner), unwinding_(std::uncaught_exceptions()) {}
        ~Changing() {
            if (std::uncaught_exceptions() > unwinding_) { owner_.half_changed_ = true; }
        }
        Changing(const Changing&)            = delete;
        Changing& operator=(const Changing&) = delete;

    private:
        ExpertResidency& owner_;
        int unwinding_;
    };
    void require_whole() const {
        if (half_changed_) [[unlikely]] { report_half_changed(); }
    }
    [[noreturn]] static void report_half_changed();
    [[nodiscard]] std::unique_ptr<expert_cache::CacheController> make_controller(const Pool& pool) const;
    // rebuild's first half: the state of a start, with the frames that are mapped.
    void reset(cudaStream_t compute);

    [[nodiscard]] Pool& pool_of(std::uint32_t key) noexcept { return pools_[pool_of_layer_[key / experts_]]; }
    [[nodiscard]] const Pool& pool_of(std::uint32_t key) const noexcept { return pools_[pool_of_layer_[key / experts_]]; }
    // Frames per pool for `frames` average frames.
    [[nodiscard]] std::vector<std::uint32_t> split_frames(std::uint32_t frames) const;
    // Resizes one pool to `frames`: a shrink, or a pool's one allocation without VMM (a VMM pool grows in grow_pools).
    void resize_pool(Pool& pool, std::uint32_t frames, cudaStream_t compute, VramBudgetSource& vram,
                     const std::optional<GrowthLimit>& limit, Resize& out);
    // Grows the VMM pools toward `targets` one chunk a pool in turn, so a grow that stops (refused, spilled, short of
    // room) leaves every pool within a chunk of one even split, not the first pools at their targets and the later
    // ones where they were (GitHub #92, point 2; a stopped grow's unevenness later starved the KV pool's growth).
    void grow_pools(const std::vector<std::uint32_t>& targets, cudaStream_t compute, VramBudgetSource& vram,
                    const std::optional<GrowthLimit>& limit, Resize& out);
    // The pool a lease comes from: the most lendable bytes.
    [[nodiscard]] std::size_t lend_pool() const noexcept;
    [[nodiscard]] std::uint32_t pool_lendable(const Pool& pool) const noexcept;
    void upload_table(cudaStream_t compute);
    // Returns every reserved landing frame to its pool.
    void release_reservations();
    // Publishes the promotions whose copies have completed.
    void publish_landed();
    // Whether every load issued so far has landed (published or not).
    [[nodiscard]] bool loads_landed() const;
    // TEMPORARY (INFERNIX_TMP_REPLAY_BENCH): waits for and publishes every issued load, then holds
    // the residency fixed (no admission, eviction, landing or prompt seed; hits and routes still count).
    void freeze(cudaStream_t compute);
    // Issues the pending loads (load_commands_) on the copy stream, after the table update on `compute`.
    void issue_loads(cudaStream_t compute);
    void start_loads();
    // Moves a pool's kCopy commands to load_commands_ (keys are global, so the pool is the key's).
    void take_loads(std::vector<Command>& commands);
    // Tier mode: VRAM evictions among a pool's commands (T3/T5), and Queue pins of the controllers' queues.
    void report_evictions(const std::vector<Command>& commands);
    // Applies the pool's commands' relocations and Absent writes to table_host_ and moves the relocated
    // frames on `compute` in one launch; returns the number moved. The caller uploads the table.
    std::uint32_t apply_moves(Pool& pool, cudaStream_t compute);
    void sync_queue_pins();
    // Tier mode, after_round before on_quiescent: each evicted expert is kept in RAM (T3), demoted
    // (T4: frame held, D2H) or dropped (T5).
    void demote_or_drop(Pool& pool, const std::vector<Command>& commands, std::int32_t* table);
    // Tier mode: completes the demotions whose copies finished (all of them, waiting, with `wait`):
    // publishes their slots (T7), frees their frames and loads queued experts into them.
    void finish_demotions(cudaStream_t compute, bool wait);
    // after_round and after_parts: each part's policy round in column order, then the boundary's evictions and loads.
    void finish_round(cudaStream_t compute, std::span<const RoundPart> parts, std::span<const std::uint8_t> live,
                      std::span<const std::int32_t> lanes);
    // after_round's policy round over `columns` columns of the downloaded route log from `first_column`:
    // counts, landings, the LFRU's step per layer, then the adaptive tier's round and the SSD tier's uses.
    void route_round(std::int32_t first_column, std::int32_t columns, std::size_t per_layer_budget,
                     std::span<const std::uint8_t> live, std::span<const std::int32_t> lanes);
    // VramPolicy::Adaptive: one round of Basalt's adaptive tier over the round's live
    // routes, each weighing `weight` (after the layers' landings; the LFRU then admits nothing).
    // It runs inline at the boundary: Basalt's planning thread (the plan applied a round later) was no faster (IQ3_S
    // 0.998x full layout, 1.004x exclusive; 2026-10-28, x_ab17).
    void adaptive_round(const std::int32_t* routes, std::size_t used, std::span<const std::uint8_t> live, float weight);

    ExpertLayout layout_;
    std::vector<const std::uint8_t*> banks_;
    std::vector<std::uint64_t> host_strides_; // per layer: its bank's record stride
    std::uint64_t stride_      = 0;           // the largest record stride (the tier's slot pitch)
    std::uint64_t frame_bytes_ = 0;
    std::uint32_t experts_ = 0, layers_ = 0, top_k_ = 0;
    std::size_t route_stride_ = 0;

    std::vector<Pool> pools_;
    std::vector<std::uint32_t> pool_of_layer_;
    DeviceBuffer table_device_;
    PinnedHostBuffer table_host_{1};
    DeviceBuffer route_device_;
    PinnedHostBuffer route_host_{1};
    bool table_dirty_ = true;
    bool resident_    = false; // Resident mode: no frames, no route log, per-round methods do nothing
    DeviceBuffer landing_device_;
    PinnedHostBuffer landing_host_{1};
    DeviceBuffer landed_device_;
    PinnedHostBuffer landed_host_{1};
    std::vector<std::uint32_t> reserved_; // [layer][landing_per_layer_] reserved frames (in the layer's pool)
    std::uint32_t landing_per_layer_ = 0;
    bool landing_uploaded_           = false; // the device landing table holds frames
    bool decode_round_               = false; // the round's before_round had `landing`

    std::vector<Command> load_commands_; // kCopy commands of every pool, issued together
    bool hold_loads_ = false;            // this round's promotions wait for release_loads
    bool held_       = false;            // load_commands_ are such promotions, table_ready_ recorded
    std::vector<std::uint32_t> move_to_, move_from_; // a lend's relocations: destination and source frames
    std::vector<std::uint32_t> group_;
    std::vector<double> amounts_; // seed_prompt's per-key credits of one layer
    std::vector<std::uint8_t> seen_;
    std::uint64_t round_ = 0;

    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t table_ready_  = nullptr;
    // CSF banks (set_csf): per layer its tables (empty: expanded), the records' geometry and table words, and the
    // expansion stream with the event that orders it after a batch's copies.
    std::vector<ops::offloaded_moe::csf::BankTables> csf_tables_;
    ops::offloaded_moe::ExpertShape csf_shape_{};
    std::uint32_t csf_words_     = 0;
    cudaStream_t expand_stream_ = nullptr;
    cudaEvent_t copied_         = nullptr;
    // The geometry and the expansion stream (set_csf, or a CSF tier's attach_tier).
    void start_expansions(const ops::offloaded_moe::ExpertShape& shape);
    // Waits until every promotion copy (and its expansion) has finished.
    void sync_copies();
    struct Batch {
        cudaEvent_t done = nullptr;
        bool expands     = false; // CSF records expanded in their frames (done recorded on the expansion stream)
        struct Load {
            std::uint32_t key, frame;
            std::uint64_t serial;
        };
        std::vector<Load> loads;
    };
    std::vector<Batch> in_flight_;
    std::vector<cudaEvent_t> spare_events_;
    // Promotions per completion event (~6 ms of link at x8): a large promotion publishes in steps.
    static constexpr std::size_t kLoadsPerEvent = 64;
    Stats stats_;
    std::vector<std::uint64_t> routed_by_layer_, hits_by_layer_; // per layer, indexed by layer

    HostExpertTier* tier_ = nullptr;
    bool exclusive_       = false; // attach_tier's exclusive
    // TEMPORARY (INFERNIX_TMP_ROUTE_PROTECT=<experts per layer and lane>, candidates §13 PUB-22): the
    // route predictor whose next keys each layer's evictions spare; null without the switch.
    std::unique_ptr<expert_cache::RoutePredictor> predictor_;
    // TEMPORARY (INFERNIX_TMP_REPLAY_BENCH=<rounds>, candidates §8.5 CF-03): the residency freezes at the
    // first round boundary after that many rounds (-1: never), so A/B arms replaying the same greedy
    // request see the same hits and misses.
    std::int64_t freeze_after_ = -1;
    bool frozen_               = false;
    // A frame loan failed in a way the tier and the table cannot be reconciled from (run_lend_steps): no more are made.
    bool lend_broken_ = false;
    bool half_changed_        = false; // an exception left an operation half way (Changing)
    std::uint32_t generation_ = 0;     // of the leases: raised by forget_loans
    // VramPolicy::Adaptive (candidates §7.6 D12, the replay's TierSim._adaptive_step; the GGUF imports' default):
    // Basalt's adaptive tier decides the promotions. Every key's live route count
    // decays by DECAY each round; a non-resident key counted FLOOR or more is a candidate; the pool's free room
    // goes to the best candidates of any layer, then each layer's candidates replace its least-counted residents
    // while they lead by MARGIN, best gain first, at most SWAPS a round (4 x SWAPS after a round that ranked
    // 2 x SWAPS candidates). Landings, loans, resizes and the SSD tier's gates are unchanged.
    // FLOOR is 1 (Basalt's is 2): any key routed in the round is a candidate. A replay of a 16K route trace at 12,528
    // frames gave 96.4 % hits at floor 1 against 91.6 % at 2 (0.5 no better, 1.5 93.9 %), for 6.5 against 3.8
    // promotions a token; IQ3_S decode 16K +1.5 %, struct +5.4 %, community conv / prose +2.7-4.2 % (2026-10-29).
    // MARGIN is 1 (Basalt's 1.5; candidates WB-02, 2026-11-05): IQ3_S, decode_arms from its warm state, three rotated
    // reps, against 1.5: 1.0 struct 403.60 -> 412.57 tok/s (+2.2 %; 96.2 -> 97.6 % hits, 10.2K -> 15.5K promotions)
    // and after a 16K prompt +1.2 % (the 1.5 arm's comparable reps), 0.7 struct +1.6 %, 1.25 +1.1 %; a larger margin
    // lost (2 struct -6.0 %, 3 -17.5 %), as Basalt's -1.35 % at 3 came from a 5080 adapting every window.
    // DECAY 0.85 and SWAPS 96 stay (candidates ZB-02, 2026-11-12; Basalt measured 12 swaps +15 % and decay 0.97 +4 % on
    // a 16 GB card at 116-120K context). IQ3_S on the RTX 5090, every run restoring the same expert state: 12 swaps
    // decoded 768 tokens after a 117K-token prompt 2.1 % faster (a one-off ~0.3 s; +1.4 % over 3,072 tokens) but the
    // conv / struct fixtures about 0.9 / 0.7 % slower (fewer copies, fewer hits, more CPU-served misses). Starting a
    // round's swaps only while fewer than N promotion loads are in flight: N = 48 lost 0.6-1.6 % on the fixtures, N = 192
    // was level there (conv -0.2 %, struct +0.3 %) for +0.8 % after the long prompt; capping prefill rounds' swaps gave
    // +1.1-1.4 % after it. A replay of a short-prompt route trace ranked more swaps higher at every frame count. A/Bs of
    // these settings need a fixed --expert-state per run: each run saves the state its successor restores, which moved
    // decode 2-4 tok/s on its own.
    struct Adaptive {
        float decay = 0.85F, floor = 1.0F, margin = 1.0F;
        std::uint32_t swaps = 96, cap = 96;
        std::vector<float> count;     // per key
        std::vector<std::uint8_t> done; // per key: swapped in this round
        std::vector<std::uint32_t> candidates, residents, ranked, touched;
        struct Pair {
            float gain;
            std::uint32_t in, out;
        };
        std::vector<Pair> pairs;
    };
    std::optional<Adaptive> adaptive_;
    expert_cache::LfruPolicy::Admissible admissible_;
    DeviceBuffer records_device_;       // tier: const uint8_t* [layers][experts]
    PinnedHostBuffer records_host_{1};
    std::vector<std::uint32_t> dirty_;  // keys whose host pointer changed (tier.take_dirty)
    std::vector<std::uint32_t> uses_;   // the round's routed keys (the tier's LFU)
    std::vector<std::uint8_t> queue_pinned_;     // per key: holds the tier's Queue pin
    std::vector<std::uint32_t> queue_pinned_keys_;
    std::vector<std::uint8_t> queue_mark_;
    std::vector<std::uint16_t> copies_in_flight_; // per key: promotion copies holding its H2D pin
    expert_cache::LfruPolicy::Admissible evictable_; // the tier's eviction gate
    cudaStream_t d2h_stream_ = nullptr;
    // A demotion: the tier's read of the record from the artifact (`refill`) or, with no refill id free, the frame's
    // copy into the slot (`done` recorded after it); either way the frame is held, and still read from, until the slot
    // holds the record. A lent frame's victim has no frame (frame = kNoFrame): its refill alone keeps it in RAM.
    static constexpr std::uint32_t kNoFrame = 0xFFFFFFFFU;
    struct Demotion {
        std::uint32_t key, frame, slot;
        cudaEvent_t done;
        std::uint32_t refill = 0xFFFFFFFFU;
    };
    std::vector<Demotion> demotions_;
    std::vector<std::uint8_t> demoting_; // per key
    // Promotions of unpinned records go through the tier's bounce slots, in two halves: the CPU
    // fills one while the link drains the other (bounced_[h]: the half's last copies, recorded).
    cudaEvent_t bounced_[2]  = {nullptr, nullptr};
    bool bounce_pending_[2]  = {false, false};
    std::uint32_t bounce_half_ = 0;
};

} // namespace infernix::runtime::expert_offload
