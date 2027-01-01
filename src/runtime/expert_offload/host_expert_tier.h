#pragma once

// The SSD expert tier's host level (docs/maintainer/qwen3_8-flash-next-design.md §19.3.7; plan
// memory-tiers.md §4.3-§4.6): pinned slots holding expert records read in place from the artifact,
// the RAM-tier controller that decides which keys they hold (expert_cache::HostTier), and an agent
// thread that owns the unbuffered read queue. The engine thread drives the controller at round
// boundaries; during a round the agent serves demand reads into the ring the boundary handed it:
// the CPU service's SSD-only experts (through RecordProvider) and the device's fetch requests
// (Options::fetch: the responder of ops::offloaded_moe::FetchChannel). A ring slot is reused within
// a round once its reader is done with it (the CPU job finished, or the device consumed the fetched
// record); a landed record still in its slot is admitted at the next boundary when it outranks the
// RAM victim.
//
// Unpinned records: Windows page-locks memory for the device only up to the adapter's shared system
// memory (often half of RAM), so the RAM past that holds a fixed set of records in pageable memory
// kept resident (ResidentHostBuffer), filled at startup after the slots (fill_unpinned) and never
// replaced (HostTier::held), except that a RAM shrink gives the lowest-ranked back and a growth
// refills them. The device cannot read them: they are absent from its record table, so
// the device treats them as SSD-only. A CPU demand is served in place, without a read; a fetch
// request copies the record into a ring slot (copy threads, memory speed), and the copy is never
// admitted (the key keeps its unpinned record). Promotions read them through host_record().
//
// Threads: the engine thread calls every method except the RecordProvider ones, and only while no
// round is in flight (begin_round, end_round, record_uses, prefill, the controller), except the
// stream slots' (stream_read, stream_wait, stream_release: the prefill stream's reads of SSD-only
// records, at any time); the CPU service thread calls demand / wait / done during a round. The
// agent is internal: it spins while a round is open (begin_round to end_round), so a request waits
// for no timer, and sleeps otherwise.
//
// Size classes (HostTier): when the layers' records differ in size (a GGUF import), the pinned slots
// are pooled by record size, each class's slots exactly its records' size, so the tier's RAM holds
// ~29 % more IQ3_S records than slots of the largest record did. The transit slots (the ring, the
// prefetch list and the bounce slots) take any record and keep the largest size; a landing admitted
// into a smaller class is copied there at the next boundary. Each layer gets the same share of its
// class's resident slots, as each layer gets the same share of the VRAM frames. Records of one size
// (NVFP4, block-FP8) keep one pool of slots with the transit slots carved from it.

#include "core/direct_read_queue.h"
#include "core/host_memory.h"
#include "core/host_memory_worker.h"
#include "core/scoped_threads.h"
#include "runtime/expert_offload/expert_store.h"
#include "runtime/expert_offload/host_slot_pool.h"
#include "runtime/expert_offload/host_tier.h"
#include "ops/offloaded_sparse_moe/cpu/fetch_channel.h"
#include "ops/offloaded_sparse_moe/cpu/record_provider.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace infernix::runtime::expert_offload {

class HostExpertTier final : public ops::offloaded_moe::RecordProvider {
public:
    struct Options {
        // Every pinned slot: residents, ring, prefetch and demotion lists, bounce slots. With records of
        // several sizes a class slot is its record's size (slots_for_bytes converts a RAM budget).
        std::uint32_t slots     = 0;
        std::uint32_t ring      = 128;
        std::uint32_t prefetch  = 16;
        std::uint32_t demotion  = 32;
        double half_life        = 64;
        std::uint32_t slots_per_chunk = 512; // pinned in chunks of this many slots
        // Fewest pinned slots the tier runs with (default: the lists plus one resident slot).
        std::uint32_t min_slots = 0;
        // Unpinned records beyond the slots (at most the keys the resident slots leave).
        std::uint32_t unpinned = 0;
        // When the OS refuses to pin a chunk, the tier keeps the slots it pinned less this many bytes
        // (left for the pinned allocations made after it), and the slots it could not keep become
        // unpinned records.
        std::uint64_t pin_reserve = 0;
        // Threads copying unpinned records into pinned memory (0: a third of the hardware threads,
        // 2 to 8). Copies run at DRAM speed: 20 GB/s on one i9-13900K thread, 36 on four, 41 on
        // eight, against a 5.0 x16 link's ~50 GB/s.
        std::uint32_t copy_threads = 0;
        // Pinned slots set aside, when there are unpinned records, as the bounce buffer of their
        // VRAM promotions (two halves; see bounce_slot): a pageable source makes the driver stage
        // the copy synchronously at ~13 GB/s while it holds the calling thread.
        std::uint32_t bounce = 32;
        // Further pinned slots set aside, with unpinned records, as the prefill expert stream's
        // bounce (two halves of a layer's unpinned records each; ExpertStream::Staging).
        std::uint32_t stream_bounce = 0;
        // Shadows (RAM copies of VRAM experts) kept for a prefill's loan of VRAM frames, shared by the
        // classes by their layers (HostTier::Class::shadow_floor; the exclusive layout). 0: none kept.
        std::uint32_t shadow_floor = 0;
        DirectReadQueue::Options io;
        // Test seam: the read queue's injected faults (DirectReadQueue::set_faults), set before the agent starts.
        DirectReadQueue::Faults io_faults;
        // Pinned memory the device can read (default: cudaHostAlloc portable | mapped), null when the
        // OS refuses, and its release.
        std::function<void*(std::size_t)> allocate;
        std::function<void(void*)> release;
        // Page-locked slots kept between tiers of one process (an EngineHost; HostSlotPool): each chunk is taken
        // from the pool before `allocate` is asked, with the records its slots held when it last served
        // `pool_identity` (the artifact's records) at the same size, and goes back to the pool, with the records its
        // slots hold, when the tier ends. The startup fill (prefill, prefill_shadows) keeps a record already in a
        // free slot of its class instead of reading it; that knowledge ends at the first round (begin_round) or RAM
        // resize. A shrink still releases its chunks (`release`).
        std::shared_ptr<HostSlotPool> pool;
        std::string pool_identity;
        // The device's fetch channel this tier answers (owned by the caller; null: CPU demands only).
        // The ring must exceed the CPU jobs of one call plus the largest pass's fetched records.
        ops::offloaded_moe::FetchChannel* fetch = nullptr;
        // Those two together. A call past the ring waits for slots that only its own end frees, so a smaller ring is refused at the
        // start. 0: not said (a test's tier).
        std::uint32_t busiest_call = 0;
        // The most layer calls one round makes (0: one per layer). A layer call demands each of its
        // experts once, so a round holds this many layers' worth of tickets; a layer walk's step
        // calls its layers once per chunk of the span.
        std::uint32_t layer_calls = 0;
        // Read-ahead: a fetch request of at least `ahead_min` records (a wide prefill call, which
        // routes nearly every expert) also queues, behind its own reads, up to `ahead` of the next
        // layer's records without a host copy; the next request adopts those it names, the others
        // give their ring slots back. 0 disables it.
        std::uint32_t ahead_min = 64;
        std::uint32_t ahead     = 32;
        // The most resident slots lend_stream lends to the prefill expert stream for a layer walk's
        // span: SSD-only records it reads ahead (stream_read) and copies to the device once per span.
        // 0 disables it.
        std::uint32_t stream = 0;
        // CSF records (ops/offloaded_sparse_moe/csf_record.h; NVFP4 records of one size at this registered geometry):
        // every record the startup fill (prefill, prefill_shadows, grow) and the refills read into a controller slot is
        // compressed in place there on the copy threads, with its table in the slot's tail, before it is published;
        // other writes (demand reads into the ring, stream reads, D2H demotions: mark_expanded) leave expanded records.
        // Readers take tagged addresses (record_tagged, the CPU's tickets) or the slot's table (record_csf); a fetch of
        // a resident compressed record gets an expanded copy in a ring slot. A reused pool chunk (Options::pool) keeps
        // its slots' formats (kPoolCsf). Unpinned records stay expanded. Unset: every record as stored.
        std::optional<ops::offloaded_moe::ExpertShape> csf;
    };

    struct Stats {
        std::uint64_t demand_reads = 0, demand_failures = 0, prefill_reads = 0, admitted = 0, discarded = 0;
        std::uint64_t fills_undone = 0; // fills taken back whole because a read of theirs failed (read_records)
        std::uint64_t fill_retries = 0; // a fill's records read again, one by one, after their read timed out
        // Records the startup fill kept in a reused slot (Options::pool) instead of reading them.
        std::uint64_t kept = 0;
        std::uint64_t copied_admissions = 0; // admissions copied into a class of smaller records
        std::uint64_t fetch_requests = 0, fetch_records = 0, fetch_from_ram = 0; // the fetch channel's
        std::uint64_t read_ns = 0; // demand reads, submit to landing, summed
        // Scatter reads of records that follow each other in a file, and the records they read.
        std::uint64_t run_reads = 0, run_records = 0;
        // Records of a demand or stream scatter run read again, one by one, after the run's read failed or timed out
        // (the run's records had landed only together; a record's own read can land where the whole did not).
        std::uint64_t run_splits = 0;
        std::uint64_t stream_reads    = 0; // records read into stream slots
        std::uint64_t stream_failures = 0; // stream records whose read failed (not counted in stream_reads)
        // Unpinned records served: in place to the CPU, and copied into ring slots for fetches.
        std::uint64_t unpinned_served = 0, unpinned_copies = 0;
        // Demand landings no RAM slot admitted, kept in a free unpinned record instead (record fills).
        std::uint64_t record_fills = 0;
        // CSF (Options::csf): records compressed in their slots, records left expanded (no room for the table), and
        // fetches of compressed residents expanded into ring slots.
        std::uint64_t csf_compressed = 0, csf_expanded = 0, csf_fetch_expansions = 0;
    };

    HostExpertTier(const ExpertStore& store, Options options);
    ~HostExpertTier() override;

    // The Options::slots that `bytes` of pinned memory hold for `store`'s records with `options`'s
    // lists: one slot per largest record when the records share a size (at most every key plus the
    // ring, prefetch and demotion lists), else the transit slots of the largest record plus class
    // slots at the layers' mean record size (at most every key plus the classes' demotion lists).
    [[nodiscard]] static std::uint32_t slots_for_bytes(const ExpertStore& store, std::uint64_t bytes, const Options& options);
    // Layers a prefill stream holds reads for at once (ExpertStream::kReadAhead + 2): stream_layer_cap
    // shares each class's lent slots among min(its layers, this), so each layer's reads fit them.
    static constexpr std::uint32_t kStreamWindow = 4;

    // Before a tier of `store` with `options` is built: page-locks the chunks its construction pins (Options::allocate,
    // on a worker thread, in the order pin_slots takes them) and reads the first keys of `order` (the startup fill's)
    // into each chunk's resident slots as the chunk lands, then gives every chunk to `pool` with the records it holds
    // (HostSlotPool::keep under `identity`). A tier built next with that pool takes the chunks and its fill keeps those
    // records unread, so the page-locking (~0.12 s/GiB, serial in the driver) runs beside the reads instead of before
    // them (candidates QK-06; a FP4-Local start with 58 GiB of slots spent 7.8 s pinning, then 13.8 s reading). A chunk
    // the OS refuses ends the pinning: the tier asks for the rest itself and meets the refusal as before. A failed read
    // leaves its slot unheld (the tier reads it). Records of one size and no CSF only; otherwise nothing is done.
    struct PoolFill {
        std::uint32_t chunks  = 0; // given to the pool
        std::uint32_t records = 0; // read, every one equal to the artifact's bytes
        std::uint32_t failed  = 0; // reads that failed (their slots left unheld)
        std::uint64_t bytes   = 0; // of the chunks
        double seconds = 0, pin_seconds = 0; // the whole call; the worker's page-locking
    };
    [[nodiscard]] static PoolFill fill_pool(const ExpertStore& store, Options options, std::span<const std::uint32_t> order,
                                            HostSlotPool& pool, const std::string& identity);
    // What a pool files a read-rate measurement under (HostSlotPool::note_read_rate): the pool identity (the artifact's
    // records), the files that hold them and their size, so another artifact or other files measure afresh.
    [[nodiscard]] static std::string read_rate_key(const std::string& identity, const ExpertStore& store);

    HostExpertTier(const HostExpertTier&)            = delete;
    HostExpertTier& operator=(const HostExpertTier&) = delete;

    [[nodiscard]] std::uint32_t keys() const noexcept { return store_.layers() * store_.experts(); }
    [[nodiscard]] std::uint32_t key(std::uint32_t layer, std::uint32_t expert) const noexcept {
        return layer * store_.experts() + expert;
    }
    // The largest record: the size of a transit slot and of an unpinned record.
    [[nodiscard]] std::size_t record_bytes() const noexcept { return store_.record_bytes(); }

    // The pinned slots (Options::slots, less those the OS refused and those shrink gave back) and the unpinned
    // records at their startup count (shrink gives some back: growable_bytes).
    [[nodiscard]] std::uint32_t pinned_slots() const noexcept { return pinned_.slots; }
    // The pinned slots' bytes (each class's slots at its record size).
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept { return pinned_.bytes; }
    [[nodiscard]] std::uint32_t unpinned_records() const noexcept { return unpinned_count_; }
    // Slots of Options::slots the OS refused to pin (they became unpinned records); 0 normally.
    [[nodiscard]] std::uint32_t refused_slots() const noexcept { return pinned_.refused; }
    // Empty when the unpinned records are locked in RAM, else the OS's reason (they may be paged).
    [[nodiscard]] const std::string& unpinned_lock_failure() const noexcept;

    // ---- engine thread, no round in flight
    // Reads the keys of `ranked` (best first) that have no host copy and that `skip` (when given) rejects
    // into free resident slots of their record size until none is left; returns how many. A key whose
    // size has no free slot is passed over, so later keys can be read before it.
    std::uint32_t prefill(std::span<const std::uint32_t> ranked, const std::function<bool(std::uint32_t)>& skip = {});
    // After the frames' warm start from the first fill, `in_vram` naming the keys VRAM now holds: the RAM copies of
    // those keys (shadows) give up as many slots as the fill order's other keys need (each class's keys prefill would
    // place, less its free slots), most-used first (`ranked` order), and those keys are read (prefill(ranked,
    // in_vram)). The least-used copies stay as the shadows a later prefill_shadows would otherwise read again from the
    // artifact (1,860-2,857 records of a FP4-Local start). A class whose ranked keys still lack a host copy while it
    // keeps a shadow then gives up the rest of its shadows and is filled again: no ranked key stays on the SSD for a
    // shadow. Returns the shadows released and the records read.
    struct SeedRefill {
        std::uint32_t released = 0, refilled = 0;
    };
    SeedRefill refill_over_seeds(std::span<const std::uint32_t> ranked, const std::function<bool(std::uint32_t)>& in_vram);
    // Reads the keys of `ranked` (best first) that have no host copy and that `skip` rejects into
    // unpinned records until none is left; they keep them for good. Returns how many.
    std::uint32_t fill_unpinned(std::span<const std::uint32_t> ranked, const std::function<bool(std::uint32_t)>& skip);
    // The warm start's spare pinned slots (every key outside VRAM already has a host copy): reads the
    // keys of `ranked` that VRAM holds, in its order (the caller passes the least-used first: a prefill
    // loan's and decode's next victims), as their shadows until no slot is left (HostTier::prefill_shadow).
    // Returns how many.
    std::uint32_t prefill_shadows(std::span<const std::uint32_t> ranked);
    // A round boundary: admits the last round's landings (T10), refills the demotion list, then hands
    // the agent a fresh ring and opens the round. `allowance` is the boundary's demotion allowance (HostTier::begin_round).
    void begin_round(std::uint32_t allowance);
    // The table of VRAM frames that the device reads from now on (a key's frame, or -1): the read-ahead leaves out the keys in it, which
    // no request names. A hint only: a key that has left VRAM since is read when a request names it.
    void set_in_vram(std::span<const std::int32_t> frames);
    // The round's kernels have completed (or it was abandoned): the agent stops spinning.
    void end_round() noexcept;
    // Whether a round is open: only then does the agent answer the device's fetch requests.
    [[nodiscard]] bool round_open() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return open_;
    }
    // The decayed-LFU clock and the round's routed keys.
    void record_uses(double dt, std::span<const std::uint32_t> keys, double weight) {
        tier_.record_uses(dt, keys, weight);
    }
    // The device-readable host copy of `key` (resident or shadow slot), or null (SSD-only, or an
    // unpinned record).
    [[nodiscard]] const std::uint8_t* record(std::uint32_t key) const noexcept;
    // key's unpinned record, or null.
    [[nodiscard]] const std::uint8_t* unpinned_record(std::uint32_t key) const noexcept {
        const std::int32_t i = unpinned_of_[key];
        return i >= 0 ? reinterpret_cast<const std::uint8_t*>(unpinned_->data()) + static_cast<std::size_t>(i) * store_.record_bytes()
                      : nullptr;
    }
    // Any host copy of `key` the host may read (its slot, else its unpinned record), or null.
    [[nodiscard]] const std::uint8_t* host_record(std::uint32_t key) const noexcept {
        const std::uint8_t* slot = record(key);
        return slot != nullptr ? slot : unpinned_record(key);
    }
    // ---- CSF (Options::csf)
    [[nodiscard]] const std::optional<ops::offloaded_moe::ExpertShape>& csf() const noexcept { return options_.csf; }
    // The slots' pitch: a tagged address's table is at untag(address) + csf::slot_table_offset(words, pitch).
    [[nodiscard]] std::uint64_t csf_pitch() const noexcept { return csf_pitch_; }
    // record(key) as published to a reader: tagged (csf::tag) when its slot holds a compressed record.
    [[nodiscard]] const std::uint8_t* record_tagged(std::uint32_t key) const noexcept;
    // key's slot's table when the slot holds a compressed record (host memory the device reads at the same address,
    // as it reads the slot), else null.
    [[nodiscard]] const std::uint32_t* record_csf(std::uint32_t key) const noexcept;
    // Controller slot `slot` is about to receive an expanded record from another writer (a D2H demotion).
    void mark_expanded(std::uint32_t slot) noexcept;
    // Controller slots holding a compressed record now.
    [[nodiscard]] std::uint32_t csf_slots() const noexcept;
    // The startup log's line on the slots' CSF records (empty without Options::csf): how many slots hold one and the
    // share of the expanded bytes they keep.
    [[nodiscard]] std::string csf_summary() const;
    // A pool chunk's kept key with this bit holds the key's compressed record (Options::csf; keys < kPoolCsf).
    static constexpr std::int32_t kPoolCsf = 1 << 30;
    // The bounce slots for promotions of unpinned records (0 without unpinned records); pinned,
    // outside the controller's slots.
    [[nodiscard]] std::uint32_t bounce_slots() const noexcept { return bounce_; }
    [[nodiscard]] std::uint8_t* bounce_slot(std::uint32_t i) const noexcept { return bounce_address_[i]; }
    // The prefill stream's bounce slots (0 without unpinned records), after the promotions'.
    [[nodiscard]] std::uint32_t stream_bounce_slots() const noexcept { return stream_bounce_; }
    [[nodiscard]] std::uint8_t* stream_bounce_slot(std::uint32_t i) const noexcept {
        return bounce_address_[bounce_ + i];
    }
    // Engine thread: copies whole records (destination, source) on the copy threads and this
    // thread, and returns once all have landed.
    void copy_records(std::span<const std::pair<std::uint8_t*, const std::uint8_t*>> copies);
    // The prefill expert stream's hold on the records it plans to copy (HostTier::stream_pin) and
    // its release at a boundary after the copies landed.
    void stream_pin(std::uint32_t key) { tier_.stream_pin(key); }
    void release_stream_pins() { tier_.release_stream_pins(); }
    // Keys whose host pointer changed since the last call (the device table's dirty set).
    void take_dirty(std::vector<std::uint32_t>& keys) { tier_.take_dirty(keys); }
    // ---- stream slots (Options::stream)
    // Engine thread, no round in flight: lends up to min(n, Options::stream) resident slots to the
    // stream, each class its share by its layers (free slots first, then the lowest-ranked RAM
    // residents, which leave RAM; HostTier::lend) and returns how many; and takes them back as free
    // resident slots (every stream slot released), which admissions refill.
    std::uint32_t lend_stream(std::uint32_t n);
    void return_stream();
    // The engine thread, during a round or between rounds: queues a read of `key`'s record into a
    // free stream slot of its class and returns the slot, or -1 when none is free (or the agent has
    // stopped); the record is the artifact's whatever the key's RAM state.
    std::int32_t stream_read(std::uint32_t key);
    // The record of stream slot `slot` once its read has landed (waits), or null when it failed.
    const std::uint8_t* stream_wait(std::int32_t slot) noexcept;
    // Whether stream_wait() returns at once.
    [[nodiscard]] bool stream_landed(std::int32_t slot) const noexcept {
        return stream_state_[static_cast<std::size_t>(slot)].load(std::memory_order_acquire) != 0;
    }
    // Gives a stream slot back: its read has landed and nothing reads the slot any more.
    void stream_release(std::int32_t slot);
    // Stream slots lent now.
    [[nodiscard]] std::uint32_t stream_slots() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return static_cast<std::uint32_t>(stream_slot_.size());
    }
    // The stream reads a layer may hold at once: kStreamWindow layers' reads of its class fit the class's
    // lent slots.
    [[nodiscard]] std::uint32_t stream_layer_cap(std::uint32_t layer) const noexcept;
    // ---- refills (a demotion that reads the evicted expert's record from the artifact instead of copying its frame
    // back over the GPU's link)
    // The engine thread, between rounds: queues a read of `key`'s record into `slot` (the demotion slot
    // HostTier::vram_evicted chose) and returns its id, or kNoRefill when kRefills are in flight already.
    // refill_state(id) is 0 while the read is in flight, 1 once it landed, 2 when it failed; refill_release(id) lets
    // the id be reused once the state has been read.
    static constexpr std::uint32_t kRefills  = 1024;
    static constexpr std::uint32_t kNoRefill = 0xFFFFFFFFU;
    std::uint32_t refill(std::uint32_t key, std::uint32_t slot);
    [[nodiscard]] std::uint32_t refill_state(std::uint32_t id) const noexcept {
        return refill_state_[id].load(std::memory_order_acquire);
    }
    void refill_release(std::uint32_t id) {
        refill_slot_[id] = kNoSlot;
        refill_free_.push_back(id);
    }
    [[nodiscard]] bool refill_available() const noexcept { return !refill_free_.empty(); }
    // Whether one more refill, behind those in flight, lands within the given seconds at the rate the startup fill read the
    // artifact (true before the fill measured it).
    [[nodiscard]] bool refill_within(double seconds) const noexcept;
    // ---- RAM resize (--ram-resize; idle or between rounds. The engine thread with no round open; the caller also
    // guarantees that no prefill expert stream is under way, that the VRAM residency's copies have settled with no
    // promotion of an unpinned record pending, which nothing here pins, and, for shrink, that the device has
    // completed every kernel that may read a slot.) The memory work (releasing, page-locking, decommitting and
    // committing) runs on `worker`, off the engine thread.
    // Gives back at least `bytes` if it can (fewer when pins, loans, refills or Options::min_slots stop it): first the
    // unpinned records, unused ones and then the lowest-ranked held keys' (HostTier::unhold; their pages decommitted;
    // a key a VRAM promotion still needs, queued for a frame or being copied, keeps its record whatever the caller
    // checked: HostTier::held_pinned),
    // then whole pinned chunks, those holding the least valuable residents first (decayed LFU): their slots are
    // retired (HostTier::retire) and the chunks released (Options::release). The transit region (records of several
    // sizes) and a chunk holding a bounce slot stay; a chunk with a pinned or lent slot, or a slot an issued refill
    // still reads into, is passed over. Waits for the agent's demands first. Read released_bytes() after releasing() is false.
    // Keys whose host copy changed are dirty (take_dirty),
    // and the caller uploads the device's record table before the next round.
    void shrink(std::uint64_t bytes, HostMemoryWorker& worker);
    [[nodiscard]] std::uint64_t released_bytes() const noexcept { return released_bytes_; }
    // Starts taking back at most `bytes`, up to the startup sizes: retired chunks are allocated again
    // (Options::allocate, until it refuses one), then decommitted unpinned records committed again (until the OS
    // refuses), on `worker`. Returns the bytes asked for (0: none to take, or a growth is under way).
    std::uint64_t begin_growth(std::uint64_t bytes, HostMemoryWorker& worker);
    [[nodiscard]] bool growth_pending() const noexcept { return growth_.valid(); }
    [[nodiscard]] bool growth_landed() const { return ready(growth_); }
    // Whether the memory work of a shrink is still running on the worker (the memory is not given back yet).
    [[nodiscard]] bool releasing();
    // Links a landed growth: the chunks' slots come back as free resident slots and the records as free unpinned
    // records, which rounds fill as they read experts (admissions; record fills, begin_round). Returns the bytes taken
    // back.
    std::uint64_t link_growth();
    // Fills what is still free of the room a growth took back from the artifact with the keys without a host copy
    // that `skip` (when given) rejects, the best first by the decayed LFU (prefill, fill_unpinned): once the Engine
    // is idle, since the reads wait. At most `max_bytes` of records a call (at least one record), so the caller's
    // thread is held for one piece at a time: room_unfilled() stays set while more is left, and the caller calls
    // again. A piece whose read fails goes back whole (the keys keep no host copy), the room stays unfilled and the
    // failure is thrown. Returns how many keys it read; they are dirty.
    std::uint32_t fill_room(const std::function<bool(std::uint32_t)>& skip = {},
                            std::uint64_t max_bytes = ~std::uint64_t{0});
    [[nodiscard]] bool room_unfilled() const noexcept { return room_unfilled_; }
    // What shrink could give back now (every unpinned record and the chunks it would retire) and what a growth could
    // take back (the retired chunks and the decommitted records).
    [[nodiscard]] std::uint64_t shrinkable_bytes() const;
    [[nodiscard]] std::uint64_t growable_bytes() const noexcept;
    // The largest pinned chunk: the least a growth must allow to pin any retired chunk.
    [[nodiscard]] std::uint64_t largest_chunk_bytes() const noexcept;
    // The pinned chunks shrink gave back (a growth allocates them again with Options::allocate, whose page-locking
    // holds the driver: about 0.1 s per GiB with cudaHostAlloc, during which the round thread's launches wait), and
    // whether the growth under way allocates any.
    [[nodiscard]] std::uint64_t retired_chunk_bytes() const noexcept;
    [[nodiscard]] bool growth_pins_chunks() const noexcept { return growth_.valid() && growth_pins_chunks_; }

    [[nodiscard]] expert_cache::HostTier& controller() noexcept { return tier_; }
    [[nodiscard]] const expert_cache::HostTier& controller() const noexcept { return tier_; }
    // Of unpinned_records: those committed now (a RAM shrink decommits some; a growth under way commits them again)
    // and, of these, those holding a key.
    [[nodiscard]] std::uint32_t unpinned_committed() const noexcept {
        return unpinned_count_ - static_cast<std::uint32_t>(unpinned_decommitted_.size() + recommitting_.size());
    }
    [[nodiscard]] std::uint32_t unpinned_held() const noexcept {
        return unpinned_committed() - static_cast<std::uint32_t>(unpinned_free_.size());
    }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    // A controller slot's bytes (null while retired).
    [[nodiscard]] const std::uint8_t* slot_bytes(std::uint32_t slot) const noexcept;

    // ---- RecordProvider: the CPU service thread, during a round
    std::uint32_t demand(int layer, int expert) noexcept override;
    [[nodiscard]] bool landed(std::uint32_t ticket) const noexcept override;
    const std::uint8_t* wait(std::uint32_t ticket, std::uint32_t& status) noexcept override;
    void done(std::uint32_t ticket) noexcept override;

    // A ticket demand() returns when a round has demanded more records than it can track (wait
    // then reports ENOBUFS).
    static constexpr std::uint32_t kNoTicket = 0xFFFFFFFFU;
    // Every key can be demanded once per round (a layer call reads each of its experts once).
    [[nodiscard]] std::uint32_t ticket_capacity() const noexcept { return ticket_capacity_; }
    // Why the agent thread stopped (an error of the read queue itself, not a failed read); empty
    // while it runs. Its pending and later demands then fail at once instead of waiting, and the
    // caller treats the tier as failed.
    [[nodiscard]] std::string failure() const;
    // For kErrorFetchStalled's message (empty without a fetch channel): the channel's words (FetchChannel::describe),
    // and while the current request has stayed open past kFetchStallReport with records not landed, the agent's view
    // of it (refreshed every kFetchStallReport): the first unlanded record's ticket, the waiting queue, the ring and
    // its holders, the round and the reads in flight. The SSD tier's fetch stall (2026-12-04, its cause not
    // established; runs in docs/maintainer/qwen3_8-flash-next-design.md §19.3.58) is to say which part failed.
    [[nodiscard]] std::string fetch_stall_report() const;
    // For the message of a request the round-change backstop failed with ECANCELED (empty without a fetch channel):
    // the channel's words and the agent's view of that request at the round change, as in fetch_stall_report (the
    // copy queue left out; the ring, ticket count and reads in flight are already the new round's). begin_round first
    // drains every ticket already created, and the agent polls only in its round check's critical section, so the
    // backstop sees a finished record that never landed, not a slow or queued read or a new round's request. The last
    // cancelled request's view stays until another request is cancelled.
    [[nodiscard]] std::string fetch_cancel_report() const;
    // Test seam: the agent thread stops as on an error of its read queue, with `why` as failure() (non-empty), the
    // reads it has issued left in flight.
    void stop_agent_for_test(std::string why);
    // Test seam: the agent drops the next fetch record it would land from a ring slot (a landing lost in its
    // bookkeeping), so the request stays open with every ticket finished, for the round-change backstop to fail.
    void lose_next_landing_for_test() noexcept { lose_landing_.store(true, std::memory_order_release); }
    // Test seam: the agent stops after its next round check (taken with a round open, its poll included) until
    // resume_agent_for_test, as a descheduled agent thread would; agent_parked_for_test says it has stopped.
    void park_agent_for_test() noexcept { park_.store(1, std::memory_order_release); }
    [[nodiscard]] bool agent_parked_for_test() const noexcept { return park_.load(std::memory_order_acquire) == 2; }
    void resume_agent_for_test() noexcept { park_.store(0, std::memory_order_release); }

private:
    struct Ticket {
        std::uint32_t key = 0, slot = 0;
        std::uint64_t serial = 0;
        std::uint32_t remaining = 0; // segments still in flight (agent only)
        std::uint64_t submitted_ns = 0;
        bool resident = false;       // the key was already in RAM: nothing read, nothing to admit
        bool recycled = false;       // its slot was reused for a later demand of the round
        std::int32_t fetch = -1;     // its index in the fetch request it belongs to (-1: a CPU demand)
        // A fetch of an unpinned record, or of a compressed resident one (`expand`): copied (expanded) into a ring
        // slot, never admitted.
        const std::uint8_t* copy_from = nullptr;
        bool expand = false;
        const std::uint8_t* bytes     = nullptr; // the record once landed (state 1)
        // Who still reads its ring slot: kDeviceHolder (a fetch or read-ahead ticket until the device has copied it or
        // the guess is dropped) and kCpuHolder (a CPU demand, its own or one sharing the key's round ticket, until
        // done()). Each holder clears only its own bit, so a release repeated by one never frees the slot under the
        // other; take_slot recycles a landed slot with no holder. The CPU side is the one service thread, which
        // finishes a call's records (done) before it demands the next call's.
        std::atomic<std::uint8_t> holders{0};
        std::atomic<std::uint32_t> state{0}; // 0 pending, 1 landed, 2 failed
        std::atomic<std::uint32_t> status{0};
    };
    struct RingSlot {
        std::uint32_t slot = 0;
        std::uint64_t serial = 0;
    };
    // The pinned slots' layout: regions of slots of one size, pinned in chunks of slots_per_chunk
    // slots. Records of one size: one region (the controller's slots, then the bounce slots). Several
    // sizes: region 0 holds the transit slots (ring, prefetch, bounce, stream bounce) at the largest
    // record's size, region 1 + c class c's slots; `classes` sizes the controller's classes.
    struct Region {
        std::uint64_t pitch = 0;
        std::uint32_t slots = 0;
    };
    struct Plan {
        std::vector<Region> regions;
        std::vector<expert_cache::HostTier::Class> classes; // empty: records of one size
        std::vector<std::uint8_t> layer_class;
        std::vector<std::uint32_t> class_layers;
        std::uint32_t transit = 0; // region 0's slots outside the controller (several sizes): the bounce slots
    };
    // A pinned chunk: slots [first, first + slots) of its region, null while shrink has given it back.
    struct Chunk {
        std::byte* memory = nullptr;
        std::uint32_t region = 0, first = 0, slots = 0;
        std::uint64_t bytes = 0;
        // A chunk taken from Options::pool: the record each slot held (HostSlotPool::kNoKey: none), until the
        // constructor turns them into kept_slot_.
        std::vector<std::int32_t> kept;
    };
    // The pinned slots: chunks released on destruction, and each region's slot addresses in order (null in a chunk
    // given back).
    struct Pinned {
        std::vector<Chunk> chunks;
        std::vector<std::vector<std::uint8_t*>> regions;
        std::uint32_t slots   = 0;
        std::uint32_t refused = 0; // slots the OS refused to pin
        std::uint64_t bytes   = 0;
        std::function<void(void*)> release;
        Pinned() = default;
        Pinned(Pinned&& other) noexcept;
        Pinned& operator=(Pinned&&) = delete;
        ~Pinned();
    };
    // A copy into pinned memory (copy threads): a fetch's ring slot from an unpinned record, tagged
    // as a demand read, or a batch (copy_records, the admissions' copies) counting down `left`.
    struct Copy {
        enum class Kind : std::uint8_t {
            kCopy,     // memcpy source -> destination
            kStream,   // the same with streaming stores (copy_streaming): a record fill, nothing waits for it
            kExpand,   // a compressed slot (source, its table in its tail) -> an expanded record at destination
            kCompress, // the record at destination (controller slot `slot`, of `key`) compressed in place (CSF)
        };
        std::uint8_t* destination   = nullptr;
        const std::uint8_t* source  = nullptr;
        std::uint64_t tag           = 0;
        std::uint32_t* left         = nullptr; // a batch: guarded by copy_mutex_
        std::size_t bytes           = 0;       // 0: the largest record
        Kind kind                   = Kind::kCopy;
        std::uint32_t slot          = 0;       // kCompress: completes into compressed_ (tag)
    };
    // Runs `copy` and reports it (copy_mutex_ not held).
    void finish_copy(const Copy& copy);
    // Runs a batch of copies on the copy threads and this thread; returns once all have landed.
    void run_copies(std::vector<Copy>& batch);

    static Options normalized(Options options);
    static Plan plan_slots(const ExpertStore& store, const Options& options);
    static Pinned pin_slots(const Plan& plan, const Options& options);
    expert_cache::HostTier::Config controller_config() const;
    void copier_main() noexcept;

    // The agent thread: agent_loop, and agent_failed when it throws.
    void agent_main() noexcept;
    // Stops and joins the agent and the copy threads (the destructor; also a constructor whose thread failed to
    // start).
    void stop_threads() noexcept;
    void agent_loop();
    // Records the failure and fails every pending ticket and the startup fill (mutex_ not held).
    void agent_failed(std::string what) noexcept;
    // A pending ticket that will never be read (its request failed, or the agent stopped).
    void fail_ticket(std::uint32_t t) noexcept;
    // Agent: submits the reads of `key` into `destination` with tags (kind, index, segment).
    void submit(std::uint32_t key, std::uint8_t* destination, std::uint64_t tag_base,
                DirectReadQueue::Priority priority = DirectReadQueue::Priority::Demand);
    // Whether `key`'s record starts where `before`'s ends, each in one segment of the same file.
    [[nodiscard]] bool follows(std::uint32_t before, std::uint32_t key) const;
    // Agent: one scatter read of a run of (key, destination) whose records follow each other in a file.
    void submit_run(std::span<const std::pair<std::uint32_t, std::uint8_t*>> run, std::uint64_t tag);
    // Reads (key, destination) records with no round open (prefill, fill_unpinned, grow) and returns once all landed.
    void read_records(const std::vector<std::pair<std::uint32_t, std::uint8_t*>>& jobs);
    // prefill's (prefill_shadows' with `shadow`) reads: the keys of `ranked` it places into free resident slots, with
    // their destinations. The keys a reused slot holds (kept_slot_) are placed there first, without a read.
    std::vector<std::pair<std::uint32_t, std::uint8_t*>> slot_jobs(std::span<const std::uint32_t> ranked,
                                                                   const std::function<bool(std::uint32_t)>& skip,
                                                                   bool shadow = false);
    // ---- a reused pool's records (Options::pool)
    // The controller slot of a chunk's slot j, or -1 (a bounce slot).
    [[nodiscard]] std::int64_t controller_slot(const Chunk& chunk, std::uint32_t j) const noexcept;
    // The key whose complete record controller slot `slot` holds now (a resident or shadow slot no admission copy
    // writes), or HostSlotPool::kNoKey.
    [[nodiscard]] std::int32_t record_key(std::uint32_t slot) const noexcept;
    // The startup fill's knowledge of what reused slots hold ends (begin_round, a RAM resize).
    void forget_kept() noexcept;
    // Gives every pinned chunk back to Options::pool with the records its slots hold (the destructor).
    void return_to_pool() noexcept;
    // ---- RAM resize
    // The first controller slot of a chunk shrink may give back, or -1 (the transit region; a chunk holding a bounce slot).
    [[nodiscard]] std::int64_t chunk_base(const Chunk& chunk) const noexcept;
    // The pinned chunks shrink may give back now (allocated, no slot an issued refill reads into), the least valuable
    // first: by the decayed-LFU values of their residents, ties to the later chunk.
    [[nodiscard]] std::vector<std::size_t> shrink_order() const;
    std::uint64_t shrink_unpinned(std::uint64_t bytes, HostMemoryWorker& worker);
    std::uint64_t shrink_pinned(std::uint64_t bytes, HostMemoryWorker& worker);
    // A growth's memory, made on the worker: the chunks allocated (index, memory) and how many of the records being
    // committed again were (recommitting_, in order).
    struct Growth {
        std::vector<std::pair<std::size_t, std::byte*>> chunks;
        std::uint32_t records = 0;
    };
    std::future<Growth> growth_;
    struct Discard {
        std::uint32_t first, end;
        ResidentHostBuffer::Disposition result = ResidentHostBuffer::Disposition::BackedLockUnknown;
    };
    std::vector<Discard> discards_; // worker owns the results until the release jobs land
    std::vector<std::uint32_t> refused_; // still backed, retry before retiring more keys
    std::uint64_t released_bytes_ = 0;
    std::vector<std::future<void>> releases_; // a shrink's decommits and chunk releases on the worker
    std::vector<std::uint32_t> recommitting_;
    bool room_unfilled_      = false;
    bool growth_pins_chunks_ = false;
    // ---- record fills (while rounds run): a free unpinned record takes an expert the round read from the artifact
    // and no RAM slot admitted, copied from its ring slot by the copy threads behind every other copy, so neither
    // the round nor the boundary waits for it; the ring slot sits out the next round meanwhile. The boundary after
    // (settle_fills) holds the key in its record, unless a slot or another record took it first.
    struct RecordFill {
        std::uint32_t key = 0, record = 0;
    };
    // The boundary's fills: the best-ranked of `landings` (decayed LFU) still without a host copy, while free records
    // last, at most a sixteenth of the ring and half the ring slots the round left unused (`used`: its tickets), so
    // the next round, likely as busy, keeps the slots it needs.
    void start_fills(std::span<const expert_cache::Landing> landings, std::uint32_t used);
    // Waits for the fill copies still running (taking those not started) and holds their keys.
    void settle_fills();
    std::vector<RecordFill> fills_pending_;
    std::vector<std::uint32_t> fill_slots_; // their ring slots, left out of the ring until settled
    // Boundaries an unfinished batch has kept its ring slots; at kFillRounds the boundary waits for it.
    static constexpr std::uint32_t kFillRounds = 8;
    std::uint32_t fill_rounds_ = 0;
    // Keys without a host copy, held or in a slot, the best-ranked first (decayed LFU, ties to the lower key).
    [[nodiscard]] std::vector<std::uint32_t> ranked_without_copy() const;
    // A new ticket of this round for `key` (kNoTicket when the round has run out); resident when the
    // key is in RAM, else pending a read.
    std::uint32_t new_ticket(std::uint32_t key, std::int32_t fetch);
    // Agent: a ring slot for ticket t (a free one, else the oldest holder whose reader is done).
    bool take_slot(std::uint32_t t);
    // Waits until every request handed to the agent has completed.
    void drain();

    const ExpertStore& store_;
    Options options_;
    Plan plan_;
    Pinned pinned_;
    std::uint32_t bounce_ = 0, stream_bounce_ = 0; // pinned slots outside the controller
    std::vector<std::uint8_t*> slot_address_;      // the controller's slots
    std::vector<std::uint8_t*> bounce_address_;    // the bounce slots, then the stream bounce slots
    expert_cache::HostTier tier_;
    // By key: the controller slot a reused chunk holds its record in (-1), and by controller slot that key (-1), until
    // forget_kept; empty without a pool. A read into a slot drops its entry (drop_kept): the startup fill makes several
    // passes, and a slot the first pass overwrote and the warm start freed again holds another key's bytes.
    std::vector<std::int32_t> kept_slot_;
    std::vector<std::int32_t> kept_key_;
    void drop_kept(std::uint32_t slot) noexcept;
    // Unpinned records: key -> index (-1 none), the buffer, how many it has, the committed indices holding no record
    // (the lowest last, taken first) and those shrink decommitted.
    std::vector<std::int32_t> unpinned_of_;
    std::unique_ptr<ResidentHostBuffer> unpinned_;
    std::uint32_t unpinned_count_ = 0;
    std::vector<std::uint32_t> unpinned_free_, unpinned_decommitted_;
    // Copy threads and their queue (copier_main); completions are drained by the agent.
    std::mutex copy_mutex_;
    std::condition_variable copy_wake_, copy_done_;
    std::deque<Copy> copies_;
    // The CSF compressions (Copy::Kind::kCompress), taken only when copies_ is empty: a fetch's copy never waits
    // behind a refill's compression.
    std::deque<Copy> compressions_;
    // Record fills' copies, taken only when copies_ and compressions_ are empty, and how many have not finished.
    std::deque<Copy> fills_;
    std::uint32_t fills_left_ = 0;
    std::vector<std::uint64_t> copied_; // tags of finished copies
    std::vector<std::uint64_t> compressed_; // tags of finished compressions
    bool copy_stop_ = false;
    ScopedThreads copiers_{[this] {
        {
            std::lock_guard<std::mutex> lock(copy_mutex_);
            copy_stop_ = true;
        }
        copy_wake_.notify_all();
    }};
    // CSF (Options::csf): per controller slot, 1 while it holds a compressed record (its table in its tail; set by
    // a compression, cleared by every other writer before it writes); the table words and the slots' pitch.
    std::unique_ptr<std::atomic<std::uint8_t>[]> slot_csf_;
    int csf_words_            = 0;
    std::uint64_t csf_pitch_  = 0;
    std::atomic<std::uint64_t> csf_compressed_{0}, csf_expanded_{0}, csf_fetch_expansions_{0};
    [[nodiscard]] bool slot_compressed(std::uint32_t slot) const noexcept {
        return slot_csf_ && slot_csf_[slot].load(std::memory_order_acquire) != 0;
    }
    void clear_csf(std::uint32_t slot) noexcept {
        if (slot_csf_) { slot_csf_[slot].store(0, std::memory_order_relaxed); }
    }
    // A key's compressed record (a resident or shadow slot; another slot's flag may be stale until it is written).
    [[nodiscard]] bool holds_csf(std::uint32_t slot) const noexcept {
        const auto state = tier_.state(slot);
        return slot_address_[slot] != nullptr && slot_compressed(slot) &&
               (state == expert_cache::SlotState::kResident || state == expert_cache::SlotState::kShadow);
    }
    // The controller slot at `address` (a resident, ring or list slot), or -1 (a bounce slot, an unpinned record).
    [[nodiscard]] std::int64_t slot_at(const std::uint8_t* address) const noexcept;

    // Agent state. Guarded by mutex_: the queues of new work and the round's ring.
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    bool stop_ = false;
    std::string agent_failure_; // non-empty once the agent thread has stopped on an error
    std::string agent_abort_;   // stop_agent_for_test: the agent throws it at its next turn
    std::atomic<bool> lose_landing_{false}; // lose_next_landing_for_test
    std::atomic<std::uint32_t> park_{0};    // park_agent_for_test: 1 asked, 2 stopped
    std::string fetch_stall_report_; // fetch_stall_report
    std::string fetch_cancel_report_; // fetch_cancel_report
    std::vector<std::uint32_t> new_demands_; // ticket indices
    std::vector<RingSlot> ring_;             // free ring slots of this round, taken from the back
    std::deque<std::uint32_t> holding_;      // tickets holding a ring slot, oldest first
    std::uint64_t round_ = 0;                // begin_round count
    bool open_           = false;            // a round is open: the agent spins
    std::vector<bool> in_vram_;              // by key (set_in_vram); empty: not said
    std::vector<std::pair<std::uint32_t, std::uint8_t*>> prefill_jobs_; // (key, destination)
    std::uint32_t prefill_pending_ = 0;
    std::condition_variable prefill_done_;
    std::atomic<std::uint32_t> in_flight_{0}; // demands and prefill reads not yet completed
    // Ticket + 1 of a key demanded this round, 0 none. The engine thread (demands) and the read agent
    // (read-ahead adoption) both publish entries, each after filling its ticket (release / acquire).
    std::vector<std::atomic<std::uint32_t>> round_ticket_of_key_;
    // Stream slots: the lent tier slots (stream slot s is slot stream_slot_[s]), queued reads
    // (key, stream slot), the free stream slots (all guarded by mutex_), and each stream slot's
    // state (0 pending, 1 landed, 2 failed).
    std::vector<std::uint32_t> stream_slot_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> stream_jobs_;
    std::vector<std::vector<std::uint32_t>> stream_free_; // by class
    std::vector<std::uint32_t> stream_lent_;              // by class: lent stream slots
    std::vector<std::uint8_t> stream_class_;              // by stream slot: its class
    std::unique_ptr<std::atomic<std::uint32_t>[]> stream_state_;
    std::atomic<std::uint64_t> agent_stream_reads_{0};
    std::atomic<std::uint64_t> agent_stream_failures_{0};
    // Refills: queued reads (key, slot, id) (guarded by mutex_), each id's state (0 in flight, 1 landed, 2 failed),
    // and the free ids (the engine thread's).
    struct RefillJob {
        std::uint32_t key, slot, id;
    };
    std::vector<RefillJob> refill_jobs_;
    std::unique_ptr<std::atomic<std::uint32_t>[]> refill_state_;
    std::vector<std::uint32_t> refill_free_;
    static constexpr std::uint32_t kNoSlot = 0xFFFFFFFFU;
    std::vector<std::uint32_t> refill_slot_; // per id: its slot from refill to refill_release, else kNoSlot
    double read_rate_ = 0; // bytes a second of the startup fill (prefill), 0 before it

    // Tickets of the current round (stable addresses; reset at each boundary).
    std::unique_ptr<Ticket[]> tickets_;
    std::uint32_t ticket_capacity_ = 0;
    std::atomic<std::uint32_t> ticket_count_{0};

    std::unique_ptr<DirectReadQueue> queue_;
    std::vector<std::uint32_t> files_;
    Stats stats_;
    // Written by the agent; read at boundaries.
    std::atomic<std::uint64_t> agent_reads_{0}, agent_failures_{0}, agent_read_ns_{0};
    std::atomic<std::uint64_t> agent_fetch_requests_{0}, agent_fetch_records_{0}, agent_fetch_from_ram_{0};
    std::atomic<std::uint64_t> agent_run_reads_{0}, agent_run_records_{0}, agent_fill_retries_{0}, agent_run_splits_{0};
    std::atomic<std::uint64_t> unpinned_served_{0}, unpinned_copies_{0};
    std::uint32_t prefill_failures_ = 0; // published to prefill() by prefill_done_
    ScopedThreads agent_{[this] {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
    }};
};

} // namespace infernix::runtime::expert_offload
