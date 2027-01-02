#pragma once

// Prefill expert streaming (docs/maintainer/qwen3_8-flash-next-design.md §19.3.8 F2): the records of a
// prefill chunk's non-resident experts reach the device by copy-engine DMA, two layers ahead, into a
// ring of borrowed device memory (F3: frames lent by the expert cache), instead of through the MoE's
// staging kernel, which reads pinned memory with the SMs at about two thirds of the link rate and
// cannot start before the layer's router.
//
// A wide chunk routes nearly every expert of every layer, so a layer's copies do not wait for its
// routing: they take the layer's non-resident experts in ascending id, up to one half of the ring.
// Layer l uses half l % 2. Its copies wait until layer l - 2's experts finished reading that half,
// and layer l's MoE waits for them (one event per layer each way). Experts beyond the half's
// capacity, and any the chunk does not route, stay with the MoE (staged as before, or unused). With
// the SSD tier an expert without a host copy is streamed too when the tier has stream slots
// (SsdReads): its record is read from the artifact into a stream slot kReadAhead layers before its
// copy, up to the slots' share per layer, and the slot is given back once the copy has landed; a
// layer walk's span thus reads each SSD-only expert once instead of once per call. Others without
// a host copy stay with the MoE's fetch channel. Results are unchanged: a streamed record is read
// exactly as a resident or staged one (ops::MoeExpertSource::prefetched).
//
// The ring's first bytes hold the chunk's slot tables (I32 [layers][experts]: slot or -1), so the
// stream owns no device memory of its own.
//
// Gated chunks (design §19.3.12, a short prompt's CPU share) copy nothing ahead: once a layer's
// routing is known, plan_layer copies only the experts the call routes that are neither resident
// nor left to the CPU, and uploads the layer's slot table with them. The copy-ahead (candidates BX-09, as
// Basalt 31aacda): plan_ahead fills the start of the next layer's half from a guess of its routing (this
// layer's MoE input through the next layer's router) while this layer ends, so the link does not idle
// between a layer's routing and its copies; plan_layer keeps those slots and copies the rest. The guess
// was right for 99 % of the experts it copied and caught 79-89 % of the heavy ones (Dense8, 1,024-4,096
// columns, 2026-10-26).
//
// Staging (set_staging; the SSD tier's unpinned records, which the copy engine cannot read without
// the driver holding the host thread): up to per_part of a layer's streamed records may be unpinned.
// When the layer's copies are enqueued, the host copies them into pinned bounce slots (part l % 4,
// whose previous DMA, layer l - 4's, finished long before) and the DMA reads the bounce, still two
// layers ahead. Four parts keep the host from waiting on layer l - 2's DMA, which would hold it to
// the device's pace while it copies.

#include "core/arena.h"
#include "ops/offloaded_sparse_moe/csf_expand.h"
#include "ops/offloaded_sparse_moe/csf_record.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <functional>
#include <utility>
#include <vector>

namespace infernix {
class CopyBatch;
} // namespace infernix

namespace infernix::runtime::expert_offload {

class ExpertStream {
public:
    // A non-resident expert's pinned host record, or null when it has none (SSD-only). Stable for
    // the chunk: begin() is called after the round's boundary.
    using RecordOf = std::function<const std::uint8_t*(std::uint32_t layer, std::uint32_t expert)>;
    // Called for every record a chunk plans to copy, when it is planned: the SSD tier pins it, so the
    // record stays in place until the copies of the chunk (or a layer walk's span) have landed.
    using Hold = std::function<void(std::uint32_t layer, std::uint32_t expert)>;
    // The SSD tier's stream slots (HostExpertTier::stream_read, stream_wait, stream_release).
    struct SsdReads {
        std::function<std::int32_t(std::uint32_t layer, std::uint32_t expert)> read; // a slot, or -1: none free
        std::function<const std::uint8_t*(std::int32_t slot)> wait;                  // the landed record, or null
        std::function<void(std::int32_t slot)> release;
        std::function<bool(std::int32_t slot)> landed; // whether wait() returns at once; none: they are taken in order
        // The reads a layer may hold now (a span's begin plans with it): the lent slots of the layer's
        // record size shared by the kReadAhead + 2 layers that hold reads at once (HostExpertTier::stream_layer_cap).
        std::function<std::uint32_t(std::uint32_t layer)> layer_cap;
    };
    // Layers between a stream read's request and its copy.
    static constexpr std::uint32_t kReadAhead = 2;

    // `one_allocation`: a layer's records are one pinned allocation (the banks), so adjacent
    // records copy as one run; otherwise (the SSD tier's slots, pinned in chunks) one copy each.
    // `record_stride` is the ring's slot pitch (the largest record); `host_strides`, when given, are
    // the banks' own record strides per layer (at most the pitch: a GGUF import's records differ).
    ExpertStream(std::uint32_t layers, std::uint32_t experts, std::uint64_t record_stride, RecordOf record_of,
                 bool one_allocation, Hold hold = {}, std::vector<std::uint64_t> host_strides = {}, SsdReads ssd = {});
    ~ExpertStream();
    ExpertStream(const ExpertStream&)            = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;

    // Host-only records streamed through pinned bounce slots (see the file comment).
    struct Staging {
        RecordOf unpinned;                                // a non-resident expert's unpinned record, or null
        std::function<std::uint8_t*(std::uint32_t)> slot; // bounce slot i of kBounceParts * per_part (pinned)
        // Copies whole records (destination, source) and returns once they have landed.
        std::function<void(std::span<const std::pair<std::uint8_t*, const std::uint8_t*>>)> copy;
        std::uint32_t per_part = 0;
    };
    static constexpr std::uint32_t kBounceParts = 4;
    void set_staging(Staging staging);

    // Banks of CSF records (ops/offloaded_sparse_moe/csf_record.h; full mode, set before the first chunk): tables[l]
    // is layer l's bank tables, empty for an expanded bank. Such a layer's records are copied one by one, each its
    // compressed bytes into its slot, and expanded there (csf::expand_in_place) on a stream of the device's greatest
    // priority, which records the layer's landing: the copy engine never waits for an expansion.
    void set_csf(std::vector<ops::offloaded_moe::csf::BankTables> tables, const ops::offloaded_moe::ExpertShape& shape);
    // The SSD tier's CSF slots (HostExpertTier::Options::csf; set before the first chunk): a record whose `table_of`
    // is non-null (host memory the device reads at the same address, held with the record) is copied and expanded
    // as a CSF bank's is.
    using TableOf = std::function<const std::uint32_t*(std::uint32_t layer, std::uint32_t expert)>;
    void set_tier_csf(TableOf table_of, const ops::offloaded_moe::ExpertShape& shape);

    // The stream that writes the ring (a writer for the lender to order after its promotions).
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    // Records per ring of `bytes`: what is left after the slot tables, an even number.
    [[nodiscard]] std::uint32_t slots_in(std::size_t bytes) const noexcept;

    // Starts a chunk over `ring` with the frame tables `residency` (host I32 [layers][experts]:
    // frame or -1, as the chunk's kernels see them). On `compute`: uploads the slot tables; on the
    // copy stream, behind `compute`'s work so far, the copies of layers 0 and 1.
    // `gated`: no copies now; plan_layer enqueues each layer's. `ssd`: SSD-only experts are streamed
    // too (a layer walk's span, which reads each once for all its calls; a single call reads them
    // through the fetch channel, which overlaps the drive with the calls' work).
    void begin(DeviceSpan ring, const std::int32_t* residency, cudaStream_t compute, bool gated = false,
               bool ssd = false);
    // A gated chunk's layer `layer`, in layer order: copies (and the slot table of) every expert with
    // columns[e] > 0 that is not resident and has cpu[e] == 0, up to the layer's half, behind the
    // release of layer - 2's half. Returns how many it copies.
    std::uint32_t plan_layer(std::uint32_t layer, std::span<const std::int32_t> columns,
                             std::span<const std::uint8_t> cpu);
    // A gated chunk's layer `layer`, before its routing is known (BX-09): copies the non-resident experts
    // with a pinned record that `guess` (columns per expert: the previous layer's MoE input through this
    // layer's router) gives more than `rows` columns, heaviest first and at most `most` (0: the half),
    // into the start of the layer's half, behind the release of layer - 2's half. plan_layer then keeps
    // their slots and copies only the rest. Returns how many it copies.
    std::uint32_t plan_ahead(std::uint32_t layer, std::span<const std::int32_t> guess, std::int32_t rows,
                             std::uint32_t most);
    // Zeroes the columns of the experts copied ahead for `layer`: they are on their way to the device, so
    // the CPU split neither takes nor prices them.
    void mask_ahead(std::uint32_t layer, std::span<std::int32_t> columns) const;
    // plan_ahead's row threshold for a call of `columns` columns: columns / 64, at least 8. Dense8 prefill
    // gains of the copy-ahead (2026-10-26): 2,048 columns 4 / 8 / 16 / 32 / 64 rows +10.5 / +12.7 / +14.4 / +15.0 /
    // +14.4 %; 4,096 columns 8 / 16 / 32 rows +7.7 / +8.8 / +8.9 %; 1,024 columns 8 rows +10.2 %. T / 64 against
    // T / 128 (RTX 5090): FP4-Local prefill (2026-11-09, ABBA x3) pp1024 -4.4..-4.6 %, pp2048 -3.3..-3.5 %, pp4096
    // -0.1..-0.2 % (T / 32 lost 6.4 % at pp4096); Ornith-1.5-122B prefill (2026-11-12, ABBA x2 after a warm run)
    // pp512 level, pp1024 -2.6 %, pp2048 -0.85 %, pp4096 -0.26 % (T / 32 the same as T / 64 in one block).
    [[nodiscard]] static constexpr std::int32_t ahead_rows(std::int32_t columns) noexcept {
        return columns / 64 > 8 ? columns / 64 : 8;
    }
    [[nodiscard]] bool gated() const noexcept { return gated_; }
    // Whether the active (ungated) chunk copies every expert of `layer` that was not resident when it
    // began: its MoE then has nothing to stage.
    [[nodiscard]] bool complete(std::uint32_t layer) const noexcept { return active_ && !gated_ && complete_[layer] != 0; }
    // The experts of `layer` without a ring slot that are not resident now (in the residency table begin() took): a
    // complete layer's experts evicted since the chunk began, which its MoE would stage (MoeExpertSource::one_pass).
    [[nodiscard]] std::uint32_t uncovered(std::uint32_t layer) const noexcept;
    // Records per half of the active ring.
    [[nodiscard]] std::uint32_t half() const noexcept { return half_; }
    [[nodiscard]] bool active() const noexcept { return active_; }
    // Layer l's slot table (device I32 [experts]) and the records' base.
    [[nodiscard]] const std::int32_t* slots(std::uint32_t layer) const noexcept;
    [[nodiscard]] const std::uint8_t* base() const noexcept { return records_; }
    // The slot pitch (MoeExpertSource::prefetch_stride).
    [[nodiscard]] std::uint64_t pitch() const noexcept { return stride_; }
    // Before layer `layer`'s experts: `compute` waits for the layer's copies.
    void before_experts(std::uint32_t layer, cudaStream_t compute);
    // After the layer's experts are enqueued on `compute`: the half is free once they finish; the
    // copies of layer + 2 follow.
    void after_experts(std::uint32_t layer, cudaStream_t compute);
    // After the chunk's last layer, or when its layer walk is abandoned part-way (a cancelled prompt):
    // `compute` waits for everything the stream issued into the ring (copies, bounces, expansions, the
    // copies of layers whose experts were never enqueued), so whatever is ordered after `compute` (the
    // ring's return to the residency, a refill or a new lease of its frames) follows the last write. After
    // a complete chunk compute already waited for each copy and the wait is met. Then gives every stream
    // slot back once its read and copy are done.
    // False retains the chunk, its source slots and the caller's ring lease.
    bool end(cudaStream_t compute) noexcept;
    [[nodiscard]] bool quarantined() const noexcept { return quarantined_; }
    void require_retired() const;

    struct Stats {
        std::uint64_t streamed = 0; // expert records copied
        std::uint64_t bytes    = 0; // bytes copied
        std::uint64_t copies   = 0; // DMA calls (runs of consecutive experts)
        std::uint64_t ssd      = 0; // of the records, those read into stream slots
        std::uint64_t staged   = 0; // of the streamed records, unpinned ones bounced
        // Copy-ahead (plan_ahead), judged once each guessed layer's routing is known (plan_layer); the
        // streamed counts above include these records.
        std::uint64_t ahead       = 0; // records copied ahead
        std::uint64_t ahead_used  = 0; // of them, routed by their layer
        std::uint64_t heavy       = 0; // non-resident experts a guessed layer routes more than `rows` columns
        std::uint64_t heavy_ahead = 0; // of them, copied ahead
        std::uint64_t late        = 0; // records a guessed layer copied once its routing was known
    };
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

private:
    // Waits for the streams and destroys every stream and event created so far (the destructor's, and a constructor's
    // that throws part-way, for which no destructor runs).
    void release() noexcept;
    // Copies the layer's planned records whose slot lies at or past `first` in its half.
    void enqueue(std::uint32_t layer, std::uint32_t first = 0);
    // enqueue's copies, expansions and landing record; enqueue keeps the layer's SSD slots lent when it throws after
    // copies of them may be queued (RX-985).
    void enqueue_copies(std::uint32_t layer, const std::int32_t* row, std::int32_t lowest, CopyBatch& copies);
    // Requests the stream reads of `layer` (once per chunk).
    void request_reads(std::uint32_t layer);
    // Gives back the stream slots of layers whose copies have landed (all of the oldest such layer
    // when `wait`, waiting for its copies); whether any came back.
    bool release_landed(bool wait);
    // Whether expert e of layer l is streamed: not resident, room in the half, and a pinned record
    // (or an unpinned one while the layer's staging has room, counted in `staged`).
    bool takes(std::uint32_t layer, std::uint32_t e, std::uint32_t taken, std::uint32_t& staged) const;

    std::uint32_t experts_ = 0, layers_ = 0;
    std::uint64_t stride_  = 0;
    std::vector<std::uint64_t> host_strides_; // per layer, or empty: stride_
    RecordOf record_of_;
    Hold hold_;
    bool one_allocation_ = true;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_   = nullptr;
    cudaEvent_t uploaded_ = nullptr;
    cudaEvent_t drained_  = nullptr; // end(): the copy stream's last work, which compute waits for
    cudaEvent_t expanded_ = nullptr; // end(): the expansion stream's last work (with expand_stream_)
    std::vector<cudaEvent_t> landed_, consumed_;
    PinnedHostBuffer tables_host_{1};
    std::int32_t* tables_     = nullptr; // device, at the ring's start
    std::uint8_t* records_    = nullptr; // device, after the tables
    std::uint32_t half_       = 0;       // slots per half
    std::vector<std::uint8_t> streams_;  // per layer: whether it has copies
    std::vector<std::uint8_t> complete_; // per layer: every non-resident expert copied (complete())
    // Copy-ahead: per layer whether plan_ahead ran this chunk and how many slots it filled; the chunk's
    // row threshold; the candidates' scratch (guessed columns, expert).
    std::vector<std::uint8_t> guessed_;
    std::vector<std::uint32_t> ahead_;
    std::int32_t ahead_rows_ = 0;
    std::vector<std::pair<std::int32_t, std::uint32_t>> pick_;
    bool active_      = false;
    bool quarantined_ = false;
    bool uploading_ = false;
    bool gated_     = false;
    const std::int32_t* residency_ = nullptr; // host [layers][experts] of the active chunk
    // Stream reads: per layer the SSD-only experts planned (expert, ring slot), their stream slots
    // (-1: not requested yet), whether requested; the layers whose copies hold slots, oldest first.
    SsdReads ssd_;
    std::vector<std::size_t> late_; // of ssd_planned_[layer], the reads an enqueue found on their way
    std::vector<std::vector<std::pair<std::uint32_t, std::int32_t>>> ssd_planned_;
    std::vector<std::vector<std::int32_t>> ssd_slots_;
    std::vector<std::uint8_t> ssd_requested_;
    std::vector<std::uint32_t> ssd_held_;
    Staging staging_;
    cudaEvent_t bounced_[kBounceParts] = {}; // each bounce part's last DMA
    bool bounce_used_[kBounceParts]    = {};
    std::vector<std::pair<std::uint8_t*, const std::uint8_t*>> staged_; // (ring slot, unpinned record)
    std::vector<std::pair<std::uint8_t*, const std::uint8_t*>> fill_;
    // CSF banks (set_csf): per layer its tables (empty: expanded), the geometry and table words, the expansion
    // stream and the event that orders it after a layer's copies.
    std::vector<ops::offloaded_moe::csf::BankTables> csf_tables_;
    TableOf tier_table_; // set_tier_csf
    void start_expansions(const ops::offloaded_moe::ExpertShape& shape);
    ops::offloaded_moe::ExpertShape csf_shape_{};
    std::uint32_t csf_words_     = 0;
    cudaStream_t expand_stream_ = nullptr;
    cudaEvent_t copied_         = nullptr;
    std::vector<ops::offloaded_moe::csf::InPlaceJob> expansions_; // an enqueue's records to expand
    Stats stats_;
};

} // namespace infernix::runtime::expert_offload
