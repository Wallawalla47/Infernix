// The SSD tier's host level (design §19.3.7, R10 host part): HostExpertTier over a synthetic two-file
// "artifact" with a record straddling the files, plain aligned memory as slots. Checks against a
// closed-form byte oracle: the startup pre-fill, demand reads from another thread (the CPU
// service's role) including a straddling record, a resident key served without a read, duplicate
// demands sharing a ticket, admission of hot landings at the next boundary (the victims lose their
// host copy, the dirty set names both), ring exhaustion reusing finished slots, a failed read,
// fill reads that time out (scatter runs and single records), a failed stream read and refill,
// destruction with reads in flight, unpinned records (a refused pin chunk becoming unpinned
// records, their startup fill, CPU demands served in place and never admitted), a RAM resize
// (pinned chunks and unpinned records given back and taken again, refilled from the file), and an
// EngineHost's slot pool (tiers keeping the records their reused chunks hold). CPU and disk only,
// except with --fetch: the tier as the responder
// of a fetch channel (mapped words, so a CUDA context), this thread playing the device's half of the
// protocol (ops/offloaded_sparse_moe/cpu/fetch_request.h): records landed from RAM and read from disk,
// more records than ring slots (slots reused as the "device" consumes them), the heartbeat, a request
// failing on an unreadable record, and admission of fetched landings at the next boundary. An
// expert stripe moves each record's tail to another file; records still land whole. CSF slots (Options::csf, real
// Flash-Next record geometry): the fill and the refills compress records in their slots (one that cannot hold its
// table stays expanded), published tagged; CPU demands, admissions and copied demotions; an EngineHost's pool keeping
// each slot's format; with --fetch, a fetch of a compressed resident landing an expanded copy. Also with --fetch, a loan
// of VRAM frames after a round's boundary: the device's record table names no slot that the loan's refills took.
#include "test_temp_path.h"
#include "core/host_memory_worker.h"
#include "core/host_memory.h"
#include "core/vram_budget.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/expert_store.h"
#include "runtime/expert_offload/host_expert_tier.h"
#include "runtime/expert_offload/host_slot_pool.h"
#include "ops/offloaded_sparse_moe/cpu/fetch_channel.h"
#include "ops/offloaded_sparse_moe/csf_record.h"

#include "expert_cache_shortage.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#    include <windows.h>
#endif

// Fault injection for the host allocations of a worker thread (test_growth_faults): while armed, the next ordinary
// operator new of that thread throws std::bad_alloc. Over-aligned allocations (the test's page-locked chunks) are
// separate functions and unaffected.
thread_local bool g_fail_next_allocation = false;

void* operator new(std::size_t bytes) {
    if (g_fail_next_allocation) {
        g_fail_next_allocation = false;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(bytes == 0 ? 1 : bytes)) { return p; }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using infernix::runtime::expert_offload::ExpertStore;
using infernix::runtime::expert_offload::HostExpertTier;
namespace expert_cache = infernix::runtime::expert_offload::expert_cache;

constexpr std::uint32_t kLayers = 3, kExperts = 40, kKeys = kLayers * kExperts;
constexpr std::uint64_t kRecord = 8192; // two 4 KiB blocks
constexpr std::uint32_t kStraddle = 60; // the key whose record spans both files

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

// A RAM resize's memory work (releasing, page-locking, decommitting, committing) runs on a worker, as in the Engine;
// these wait for it as the next maintenance would find it done. The worker makes no CUDA device current.
infernix::HostMemoryWorker& ram_worker() {
    static infernix::HostMemoryWorker worker;
    return worker;
}

void settle_worker() {
    while (!ram_worker().idle()) { std::this_thread::yield(); }
}

std::uint64_t shrink(HostExpertTier& tier, std::uint64_t bytes) {
    tier.shrink(bytes, ram_worker());
    settle_worker();
    check(!tier.releasing(), "the completed worker has no pending releases");
    return tier.released_bytes();
}

// A growth as the idle Engine runs it: started, linked once it landed, and the room filled from the artifact.
std::uint64_t grow(HostExpertTier& tier, std::uint64_t bytes) {
    if (tier.begin_growth(bytes, ram_worker()) == 0) { return 0; }
    while (!tier.growth_landed()) { std::this_thread::yield(); }
    const std::uint64_t linked = tier.link_growth();
    (void)tier.fill_room();
    return linked;
}

std::uint8_t oracle(std::uint32_t key, std::uint64_t i) {
    return static_cast<std::uint8_t>((key * 131U + i * 7U + (i >> 9U)) & 0xFFU);
}

bool matches(const std::uint8_t* p, std::uint32_t key) {
    if (p == nullptr) { return false; }
    for (std::uint64_t i = 0; i < kRecord; ++i) {
        if (p[i] != oracle(key, i)) { return false; }
    }
    return true;
}

// Keys [0, kStraddle) and the first half of kStraddle in file A after a 4 KiB header; the second half
// of kStraddle and the rest in file B. Key kKeys - 1 points past file B's end (an unreadable record).
struct Files {
    std::filesystem::path a, b;
    std::vector<std::vector<ExpertStore::Segment>> records;
};

Files make_files() {
    Files f;
    f.a = infernix::test::unique_temp_path("infernix_host_tier_a.bin");
    f.b = infernix::test::unique_temp_path("infernix_host_tier_b.bin");
    std::ofstream a(f.a, std::ios::binary | std::ios::trunc), b(f.b, std::ios::binary | std::ios::trunc);
    std::vector<char> header(4096, 0x11);
    a.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::vector<char> rec(kRecord);
    f.records.resize(kKeys);
    std::uint64_t at_a = 4096, at_b = 0;
    for (std::uint32_t key = 0; key + 1 < kKeys; ++key) {
        for (std::uint64_t i = 0; i < kRecord; ++i) { rec[i] = static_cast<char>(oracle(key, i)); }
        if (key < kStraddle) {
            a.write(rec.data(), static_cast<std::streamsize>(kRecord));
            f.records[key] = {{0, at_a, 0, static_cast<std::uint32_t>(kRecord)}};
            at_a += kRecord;
        } else if (key == kStraddle) {
            a.write(rec.data(), 4096);
            b.write(rec.data() + 4096, 4096);
            f.records[key] = {{0, at_a, 0, 4096}, {1, 0, 4096, 4096}};
            at_a += 4096;
            at_b += 4096;
        } else {
            b.write(rec.data(), static_cast<std::streamsize>(kRecord));
            f.records[key] = {{1, at_b, 0, static_cast<std::uint32_t>(kRecord)}};
            at_b += kRecord;
        }
    }
    f.records[kKeys - 1] = {{1, at_b + 64 * kRecord, 0, static_cast<std::uint32_t>(kRecord)}}; // past the end
    if (!a || !b) { throw std::runtime_error("cannot write the test files"); }
    return f;
}

HostExpertTier::Options options() {
    HostExpertTier::Options o;
    o.slots           = 64; // ring 8 + prefetch 2 + demotion 4 + 50 resident slots
    o.ring            = 8;
    o.prefetch        = 2;
    o.demotion        = 4;
    o.half_life       = 8;
    o.slots_per_chunk = 16;
    o.allocate = [](std::size_t bytes) { return ::operator new(bytes, std::align_val_t{4096}); };
    o.release  = [](void* p) { ::operator delete(p, std::align_val_t{4096}); };
    return o;
}

// Demands `keys` from a separate thread as the CPU service does, one layer call of `per_call` keys
// at a time: every demand of the call first, then each wait and done. A record's bytes are checked
// before done (`valid`), as the service consumes them then; a finished landing's slot may be reused.
std::vector<const std::uint8_t*> serve(HostExpertTier& tier, const std::vector<std::uint32_t>& keys,
                                       std::vector<std::uint32_t>& statuses, std::vector<bool>& valid,
                                       std::size_t per_call = 6) {
    std::vector<const std::uint8_t*> out(keys.size());
    statuses.assign(keys.size(), 0);
    valid.assign(keys.size(), false);
    std::thread service([&] {
        for (std::size_t first = 0; first < keys.size(); first += per_call) {
            const std::size_t last = std::min(keys.size(), first + per_call);
            std::vector<std::uint32_t> tickets;
            for (std::size_t i = first; i < last; ++i) {
                tickets.push_back(tier.demand(static_cast<int>(keys[i] / kExperts), static_cast<int>(keys[i] % kExperts)));
            }
            for (std::size_t i = first; i < last; ++i) {
                out[i]   = tier.wait(tickets[i - first], statuses[i]);
                valid[i] = statuses[i] == 0 && matches(out[i], keys[i]);
                tier.done(tickets[i - first]);
            }
        }
    });
    service.join();
    return out;
}

// The device's half of the fetch protocol, played on the channel's mapped words.
struct DeviceSide {
    infernix::ops::MoeFetchChannel channel;
    std::uint32_t sequence = 0;

    void publish(std::uint32_t layer, const std::vector<std::int32_t>& experts) {
        for (std::size_t i = 0; i < experts.size(); ++i) { channel.request->expert[i] = experts[i]; }
        channel.request->layer = static_cast<std::int32_t>(layer);
        channel.request->count = static_cast<std::int32_t>(experts.size());
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *reinterpret_cast<volatile std::uint32_t*>(&channel.request->sequence) = ++sequence;
    }
    [[nodiscard]] std::uint32_t beat() const { return *reinterpret_cast<const volatile std::uint32_t*>(channel.heartbeat); }
    // Waits (up to 5 s) until record i of the current request has landed: its address, or null once
    // the request failed (`status`) or the wait timed out.
    const std::uint8_t* wait(std::uint32_t i, std::uint32_t& status) const {
        const auto* response = reinterpret_cast<const volatile infernix::ops::offloaded_moe::FetchResponse*>(channel.response);
        const auto until     = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < until) {
            if (response->sequence == sequence) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                status = response->status;
                if (status != 0) { return nullptr; }
                if (response->landed > i) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    return reinterpret_cast<const std::uint8_t*>(response->record[i]);
                }
            }
            std::this_thread::yield();
        }
        status = ETIMEDOUT;
        return nullptr;
    }
    void consume(std::uint32_t records) {
        *reinterpret_cast<volatile std::uint64_t*>(channel.consumed) = static_cast<std::uint64_t>(sequence) << 32U | records;
    }
};

// A round's boundary uploads where each expert's record lies in RAM; the pass then lends VRAM frames (the prompt stream's
// ring). The loan's victims without a RAM copy are read into slots of the demotion list, and past its length into the
// slots of other experts, which lose their copy. The device's table must follow: a pass that reads a stale entry computes
// with the record being written there.
void test_loan_record_table(const ExpertStore& store) {
    namespace offload = infernix::runtime::expert_offload;
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { throw std::runtime_error("loan: stream"); }
    {
        auto o     = options();
        o.allocate = [](std::size_t bytes) -> void* {
            void* p = nullptr;
            return cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess ? p : nullptr;
        };
        o.release = [](void* p) { cudaFreeHost(p); };
        HostExpertTier tier(store, o);
        std::vector<std::uint32_t> ranked(kKeys - 1); // the last key's record cannot be read
        for (std::uint32_t k = 0; k < ranked.size(); ++k) { ranked[k] = k; }
        check(tier.prefill(ranked) == 50, "loan: the pre-fill fills the resident slots");

        const offload::ExpertLayout layout{.layers = kLayers, .experts = kExperts, .top_k = 8};
        offload::ExpertResidency residency(layout, std::vector<const std::uint8_t*>(kLayers, nullptr), kRecord, 1, 0);
        residency.attach_tier(&tier);
        auto vram = infernix::open_vram_budget_source(0);
        (void)residency.resize(40, stream, *vram);
        const expert_cache::SavedState warm{.counts = std::vector<std::uint32_t>(kKeys, 1), .ranked = ranked};
        const std::uint32_t loaded = residency.warm_start(warm, 8, residency.frames(), stream);
        const auto in_vram = [&](std::uint32_t key) { return residency.host_table()[key] >= 0; };
        const auto refill  = tier.refill_over_seeds(ranked, in_vram);
        check(loaded >= 30 && refill.refilled == loaded, "loan: VRAM holds experts without a RAM copy and RAM is full");

        residency.before_round(stream);
        const std::uint64_t kept = residency.stats().loan_victims_kept;
        auto lease               = residency.lend(24 * kRecord, stream, {});
        check(residency.stats().loan_victims_kept - kept > o.demotion, "loan: the refills took more slots than the demotion list holds");
        std::vector<const std::uint8_t*> table(kKeys);
        if (cudaMemcpyAsync(table.data(), residency.record_table(0), kKeys * sizeof(table[0]), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            throw std::runtime_error("loan: cannot read the record table");
        }
        std::uint32_t stale = 0;
        for (std::uint32_t key = 0; key < kKeys; ++key) { stale += table[key] != tier.record_tagged(key) ? 1U : 0U; }
        check(stale == 0, "loan: the device's record table names " + std::to_string(stale) + " slots their experts no longer hold");
        residency.give_back(lease, stream);
        cudaStreamSynchronize(stream);
        tier.end_round();
    }
    cudaStreamDestroy(stream);
}

// The adaptive policy's swaps over a tier. The demotion list holds 4 records, and ten victims have no copy in RAM: the gate refuses
// those past the fourth. The ten behind them have a copy, need no allowance and make room for their candidates in the same round.
void test_refused_victims(const ExpertStore& store) {
    namespace offload = infernix::runtime::expert_offload;
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { throw std::runtime_error("victims: stream"); }
    {
        auto o     = options();
        o.allocate = [](std::size_t bytes) -> void* {
            void* p = nullptr;
            return cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess ? p : nullptr;
        };
        o.release = [](void* p) { cudaFreeHost(p); };
        HostExpertTier tier(store, o);
        std::vector<std::uint32_t> ranked(kKeys - 1);
        for (std::uint32_t k = 0; k < ranked.size(); ++k) { ranked[k] = k; }
        (void)tier.prefill(ranked);

        constexpr std::int32_t kColumns = 3;
        const offload::ExpertLayout layout{.layers = kLayers, .experts = kExperts, .top_k = 8};
        offload::ExpertResidency residency(layout, std::vector<const std::uint8_t*>(kLayers, nullptr), kRecord, kColumns, 0, {},
                                           offload::ExpertResidency::VramPolicy::Adaptive);
        residency.attach_tier(&tier);
        auto vram = infernix::open_vram_budget_source(0);
        (void)residency.resize(20, stream, *vram);
        const expert_cache::SavedState warm{.counts = std::vector<std::uint32_t>(kKeys, 1), .ranked = ranked};
        check(residency.warm_start(warm, 8, residency.frames(), stream) == 20, "victims: twenty experts start in VRAM");
        const auto refill = tier.refill_over_seeds(ranked, [](std::uint32_t key) { return key < 10; });
        // The refill may free the other ten as well and read them again: what counts is who holds a copy afterwards.
        std::uint32_t copies = 0;
        for (std::uint32_t k = 0; k < 20; ++k) { copies += (tier.record(k) != nullptr) == (k >= 10) ? 1U : 0U; }
        check(refill.refilled >= 10 && copies == 20, "victims: the first ten have no copy in RAM, the next ten have one (" + std::to_string(copies) + " of 20)");

        // Every column routes experts of layer 0 that are in RAM only: keys 20 to 39.
        residency.before_round(stream, true);
        std::vector<std::int32_t> routes(residency.route_stride() * kLayers, 0);
        for (std::size_t i = 0; i < 8U * kColumns; ++i) { routes[i] = static_cast<std::int32_t>(20 + i % 20); }
        for (std::uint32_t l = 1; l < kLayers; ++l) {
            for (std::size_t i = 0; i < 8U * kColumns; ++i) { routes[l * residency.route_stride() + i] = -1; }
        }
        if (cudaMemcpyAsync(residency.route_log(), routes.data(), routes.size() * sizeof(routes[0]), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("victims: cannot write the routes");
        }
        residency.enqueue_route_download(stream, kColumns);
        cudaStreamSynchronize(stream);
        residency.after_round(stream, kColumns, 4);
        cudaStreamSynchronize(stream);
        residency.publish_promotions();
        residency.before_round(stream);
        std::uint32_t kept = 0, left = 0;
        for (std::uint32_t k = 0; k < 20; ++k) { (k < 10 ? kept : left) += residency.host_table()[k] >= 0 ? 1U : 0U; }
        std::printf("refused victims: %u without a copy stay, %u with one stay\n", kept, left);
        check(kept >= 6, "victims: the gate refused those past the demotion list");
        check(left == 0, "victims: a refused victim kept those behind it, which need no allowance");
        tier.end_round();
        cudaStreamSynchronize(stream);
    }
    cudaStreamDestroy(stream);
}

// D477: a ring that one call can fill is refused at the start.
void test_ring_size(const ExpertStore& store) {
    auto o         = options(); // ring 8
    o.busiest_call = 8;
    bool refused   = false;
    try {
        HostExpertTier tier(store, o);
    } catch (const std::invalid_argument& error) { refused = std::string(error.what()).find("ring") != std::string::npos; }
    check(refused, "a ring no larger than its busiest call was accepted");
    o.busiest_call = 7;
    HostExpertTier tier(store, o);
    check(tier.pinned_slots() == o.slots, "a ring above its busiest call was refused");
}

// A layer walk's span opens the tier's round, lends its stream RAM slots and pins the records it copies. When the prompt
// is cancelled no round follows that would end it: the residency closes it, and the RAM tier can then be resized.
void test_abandoned_walk(const ExpertStore& store) {
    namespace offload = infernix::runtime::expert_offload;
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { throw std::runtime_error("abandoned: stream"); }
    {
        auto o     = options();
        o.stream   = 4;
        o.allocate = [](std::size_t bytes) -> void* {
            void* p = nullptr;
            return cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess ? p : nullptr;
        };
        o.release = [](void* p) { cudaFreeHost(p); };
        HostExpertTier tier(store, o);
        std::vector<std::uint32_t> ranked(kKeys - 1);
        for (std::uint32_t k = 0; k < ranked.size(); ++k) { ranked[k] = k; }
        const std::uint32_t resident = tier.prefill(ranked);

        const offload::ExpertLayout layout{.layers = kLayers, .experts = kExperts, .top_k = 8};
        offload::ExpertResidency residency(layout, std::vector<const std::uint8_t*>(kLayers, nullptr), kRecord, 1, 0);
        residency.attach_tier(&tier);
        auto vram = infernix::open_vram_budget_source(0);
        (void)residency.resize(20, stream, *vram);

        residency.before_round(stream, false, false, 4);
        const std::int32_t read = tier.stream_read(kKeys - 2);
        check(tier.round_open() && tier.stream_slots() == 4 && read >= 0 && tier.stream_wait(read) != nullptr,
              "abandoned: the span has a round open and four lent slots, and reads into one");
        tier.stream_pin(0);
        tier.stream_release(read); // the stream's end
        cudaStreamSynchronize(stream);
        residency.abandon_round();
        check(!tier.round_open() && tier.stream_slots() == 0, "abandoned: the round is closed and the slots are back");
        tier.controller().check();
        check(tier.prefill(ranked) == 4 && resident == 50, "abandoned: the returned slots hold experts again");
        residency.abandon_round(); // nothing open: nothing changes
        check(!tier.round_open() && tier.stream_slots() == 0, "abandoned: a second call does nothing");

        residency.before_round(stream);
        check(tier.round_open(), "abandoned: the next round opens as usual");
        tier.end_round();
        cudaStreamSynchronize(stream);
    }
    cudaStreamDestroy(stream);
}

// GPU memory shortages inside the residency's operations (expert_cache_shortage.h), its records in RAM slots and on the SSD.
void test_shortages(const ExpertStore& store) {
    namespace offload = infernix::runtime::expert_offload;
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { throw std::runtime_error("shortages: stream"); }
    {
        auto o     = options();
        o.allocate = [](std::size_t bytes) -> void* {
            void* p = nullptr;
            return cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess ? p : nullptr;
        };
        o.release = [](void* p) { cudaFreeHost(p); };
        HostExpertTier tier(store, o);
        std::vector<std::uint32_t> ranked(kKeys - 1); // the last key's record cannot be read
        for (std::uint32_t k = 0; k < ranked.size(); ++k) { ranked[k] = k; }
        (void)tier.prefill(ranked);
        const offload::ExpertLayout layout{.layers = kLayers, .experts = kExperts, .top_k = 4};
        offload::ExpertResidency residency(layout, std::vector<const std::uint8_t*>(kLayers, nullptr), kRecord, 2, 0);
        residency.attach_tier(&tier);
        auto vram = infernix::open_vram_budget_source(0);
        (void)residency.resize(40, stream, *vram);
        const auto calls = infernix::test::expert_shortage::sweep(
            {.cache = residency, .tier = &tier, .stream = stream, .vram = *vram, .layers = kLayers, .experts = kExperts, .top_k = 4,
             .frames = residency.frames(), .fewer = 24, .record = kRecord, .matches = matches});
        check(calls > 40, "shortages: " + std::to_string(calls) + " calls of the residency over an SSD tier, rebuilt after each");
        cudaStreamSynchronize(stream);
    }
    cudaStreamDestroy(stream);
}

void test_fetch(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    auto o  = options();
    o.fetch = &channel;
    HostExpertTier tier(store, o);
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    check(tier.prefill(ranked) == 50, "fetch: pre-fill fills the resident slots");
    const std::uint64_t runs_before = tier.stats().run_reads, run_records_before = tier.stats().run_records;
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);

    // Layer 1, experts 0..19 = keys 40..59: 40..49 are in RAM, 50..59 read from disk through the
    // 8-slot ring, consumed one record at a time.
    std::vector<std::int32_t> experts;
    for (std::int32_t e = 0; e < 20; ++e) { experts.push_back(e); }
    const std::uint32_t beat_before = device.beat();
    device.publish(1, experts);
    bool all = true, from_ram = true;
    for (std::uint32_t i = 0; i < experts.size(); ++i) {
        std::uint32_t status = 0;
        const std::uint8_t* record = device.wait(i, status);
        all = all && status == 0 && matches(record, kExperts + i);
        if (i < 10) { from_ram = from_ram && record == tier.record(kExperts + i); }
        device.consume(i + 1);
    }
    check(all, "fetch: 20 records (10 from RAM, 10 through an 8-slot ring) land in job order with their bytes");
    tier.end_round();
    tier.begin_round(32); // publishes the agent's counters
    check(tier.stats().run_reads > runs_before &&
              tier.stats().run_records - run_records_before > tier.stats().run_reads - runs_before,
          "fetch: neighbouring records of one request are read together");
    check(from_ram, "fetch: a key in RAM lands at its RAM slot without a read");
    check(device.beat() != beat_before, "fetch: the heartbeat advances while a round is open");

    // Layer 2, experts 30..39 = keys 110..119: key 119 cannot be read, so the request fails.
    experts.clear();
    for (std::int32_t e = 30; e < 40; ++e) { experts.push_back(e); }
    device.publish(2, experts);
    std::uint32_t status = 0, wrong = 0;
    for (std::uint32_t i = 0; i < experts.size(); ++i) {
        const std::uint8_t* record = device.wait(i, status);
        if (record == nullptr) { break; }
        wrong += matches(record, 2 * kExperts + 30 + i) ? 0U : 1U;
        device.consume(i + 1);
    }
    check(status == EIO, "fetch: a request with an unreadable record fails with EIO");
    check(wrong == 0, "fetch: every record landed before the failure holds its bytes");
    tier.end_round();

    // The hot fetched keys are admitted at the next boundary (records still in their ring slots).
    std::vector<std::uint32_t> hot;
    for (std::uint32_t k = 2 * kExperts + 30; k < 2 * kExperts + 39; ++k) { hot.push_back(k); }
    tier.record_uses(1, hot, 50.0);
    tier.begin_round(32);
    std::uint32_t admitted = 0;
    for (const auto k : hot) { admitted += matches(tier.record(k), k) ? 1U : 0U; }
    std::cout << "fetch: " << tier.stats().fetch_requests << " requests, " << tier.stats().fetch_records
              << " records (" << tier.stats().fetch_from_ram << " from RAM), " << tier.stats().demand_reads
              << " reads, " << admitted << " of 9 hot landings admitted\n";
    check(tier.stats().fetch_requests == 2 && tier.stats().fetch_from_ram == 10, "fetch: request statistics");
    check(admitted > 0, "fetch: hot fetched landings are admitted into RAM");
    tier.controller().check();
    tier.end_round();
}

// A request that cannot land (more records than the ring, none consumed: the device copies a staging pass's records
// once all have landed) is described once it has been open 5 s: the first unlanded record waits for a ring slot that
// device-held tickets fill. The description goes once the records have landed.
void test_fetch_stall_report(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    auto o  = options();
    o.fetch = &channel;
    HostExpertTier tier(store, o);
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);
    std::vector<std::int32_t> experts; // layer 2, experts 0..19 = keys 80..99: none in RAM, 20 reads for 8 ring slots
    for (std::int32_t e = 0; e < 20; ++e) { experts.push_back(e); }
    device.publish(2, experts);
    std::uint32_t status = 0;
    check(device.wait(7, status) != nullptr && status == 0, "fetch stall report: the ring's 8 records land");
    const std::string early = tier.fetch_stall_report();
    check(early.find("device request 1 (layer 2, 20 records)") != std::string::npos &&
              early.find("the agent's request") == std::string::npos,
          "fetch stall report: the channel's words, no description before 5 s");
    std::this_thread::sleep_for(std::chrono::milliseconds(5500));
    const std::string report = tier.fetch_stall_report();
    std::cout << "fetch stall report: " << report << "\n";
    check(report.find("8 of 20 landed") != std::string::npos && report.find("record 8: ticket") != std::string::npos &&
              report.find("waiting at 0") != std::string::npos && report.find("ring 0 free, 8 held (device 8") != std::string::npos,
          "fetch stall report: the unlanded record waits for a ring slot the device holds");
    bool all = true;
    for (std::uint32_t i = 0; i < experts.size(); ++i) {
        all = all && matches(device.wait(i, status), 2 * kExperts + i);
        device.consume(i + 1);
    }
    check(all, "fetch stall report: consumed, every record lands with its bytes");
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (tier.fetch_stall_report().find("the agent's request") != std::string::npos && std::chrono::steady_clock::now() < until) {
        std::this_thread::yield();
    }
    check(tier.fetch_stall_report().find("the agent's request") == std::string::npos,
          "fetch stall report: the description goes once the records have landed");
    tier.end_round();
}

// One request of `layer`'s `experts`, consumed record by record: whether every record landed with
// its bytes.
bool fetch_all(DeviceSide& device, std::uint32_t layer, const std::vector<std::int32_t>& experts) {
    device.publish(layer, experts);
    bool all = true;
    for (std::uint32_t i = 0; i < experts.size(); ++i) {
        std::uint32_t status = 0;
        const std::uint8_t* record = device.wait(i, status);
        all = all && status == 0 && matches(record, layer * kExperts + static_cast<std::uint32_t>(experts[i]));
        device.consume(i + 1);
    }
    return all;
}

// A request still open at a round change with every ticket finished (a landing lost: lose_next_landing_for_test) fails
// at once with ECANCELED instead of after the device's bound, and fetch_cancel_report keeps the agent's view of it at
// that change. The tier serves the next request.
void test_fetch_cancel_report(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    auto o  = options();
    o.fetch = &channel;
    HostExpertTier tier(store, o);
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);
    tier.lose_next_landing_for_test();
    const std::vector<std::int32_t> experts{0, 1, 2}; // layer 2 = keys 80..82: none in RAM, read through the ring
    device.publish(2, experts);
    // The agent takes the request inside this round (its response carries the request's sequence).
    const auto* response = reinterpret_cast<const volatile infernix::ops::offloaded_moe::FetchResponse*>(device.channel.response);
    const auto until     = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (response->sequence != device.sequence && std::chrono::steady_clock::now() < until) { std::this_thread::yield(); }
    check(response->sequence == device.sequence, "fetch cancel report: the agent takes the request");
    check(tier.fetch_cancel_report().find("cancelled") == std::string::npos, "fetch cancel report: none before a cancel");
    tier.end_round();
    tier.begin_round(32); // waits for the three reads, then the round change
    std::uint32_t status = 0;
    check(device.wait(2, status) == nullptr && status == ECANCELED,
          "fetch cancel report: the request open at the round change fails with ECANCELED, not after the device's bound");
    const std::string report = tier.fetch_cancel_report();
    std::cout << "fetch cancel report: " << report << "\n";
    check(report.find("device request 1 (layer 2, 3 records)") != std::string::npos &&
              report.find("cancelled at the round change") != std::string::npos &&
              report.find("(layer 2) open") != std::string::npos && report.find(" of 3 landed") != std::string::npos,
          "fetch cancel report: the channel's words and the cancelled request's view at the change");
    check(tier.fetch_stall_report().find("cancelled") == std::string::npos,
          "fetch cancel report: not part of the stall report");
    check(fetch_all(device, 1, {0, 1, 2}), "fetch cancel report: the next request lands with its bytes");
    tier.end_round();
}

// A round change and the new round's first request while the agent thread is descheduled after its round check
// (park_agent_for_test). The agent polls inside that check's critical section, so it takes the request only after
// the round change and serves it in the new round. Polled after the unlock (until 2026-12-04), it took the request
// under the last round's state, and its next pass's round change dropped it: before the round-change backstop the
// records never landed (kErrorFetchStalled after the device's bound), with it the request failed with ECANCELED.
void test_fetch_round_change_before_poll(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    auto o  = options();
    o.fetch = &channel;
    HostExpertTier tier(store, o);
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);
    check(fetch_all(device, 1, {0, 1, 2}), "round change before a poll: the first round's request lands");
    tier.park_agent_for_test();
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!tier.agent_parked_for_test() && std::chrono::steady_clock::now() < until) { std::this_thread::yield(); }
    check(tier.agent_parked_for_test(), "round change before a poll: the agent stops after a round check");
    tier.end_round();
    tier.begin_round(32);
    const std::vector<std::int32_t> experts{0, 1, 2}; // layer 2 = keys 80..82: none in RAM, read through the ring
    device.publish(2, experts);
    tier.resume_agent_for_test();
    bool all = true;
    std::uint32_t status = 0;
    for (std::uint32_t i = 0; i < experts.size(); ++i) {
        all = all && matches(device.wait(i, status), 2 * kExperts + static_cast<std::uint32_t>(experts[i]));
        device.consume(i + 1);
    }
    check(all && status == 0,
          "round change before a poll: the new round's first request lands with its bytes (not dropped or cancelled)");
    check(tier.fetch_cancel_report().find("cancelled") == std::string::npos,
          "round change before a poll: the backstop cancels nothing");
    tier.end_round();
}

// A device that gave up on a request larger than the ring (its bound passed) holds the ring's slots until the next round, whose begin
// waits for every read in flight: the records that still wait for a slot are given up with their round.
void test_closed_round_frees_waiting_records(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    auto o  = options();
    o.fetch = &channel;
    auto tier = std::make_shared<HostExpertTier>(store, o);
    DeviceSide device{channel.channel(0)};
    tier->begin_round(32);
    std::vector<std::int32_t> experts; // layer 2: none in RAM, 20 reads for 8 ring slots
    for (std::int32_t e = 0; e < 20; ++e) { experts.push_back(e); }
    device.publish(2, experts);
    std::uint32_t status = 0;
    check(device.wait(7, status) != nullptr && status == 0, "closed round: the ring's 8 records land");
    tier->end_round(); // the device consumed none
    std::atomic<bool> begun{false};
    std::thread next([&] {
        tier->begin_round(32);
        begun = true;
    });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!begun && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
    check(begun, "closed round: the next round begins");
    if (!begun) { // the old fault: the thread spins for ever
        std::cout << "closed round: the next round never begins\n" << std::flush;
        std::_Exit(1);
    }
    next.join();
    device.publish(1, {0, 1, 2});
    bool all = true;
    for (std::uint32_t i = 0; i < 3; ++i) {
        all = all && matches(device.wait(i, status), kExperts + i);
        device.consume(i + 1);
    }
    check(all && status == 0, "closed round: the next round's request lands");
    tier->end_round();
}

// Read-ahead (Options::ahead_min, ahead): a wide request also reads the next layer's first records
// without a host copy, behind its own; the next request adopts them, so each record is read once
// and lands whole. A request naming none of them releases their slots, and the round still ends.
void test_read_ahead(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    auto o      = options();
    o.fetch     = &channel;
    o.ahead_min = 16;
    o.ahead     = 6;
    HostExpertTier tier(store, o);
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    check(tier.prefill(ranked) == 50, "read-ahead: pre-fill fills the resident slots (keys 0-49)");
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);
    const std::uint64_t reads_before = tier.stats().demand_reads;
    std::vector<std::int32_t> experts;
    for (std::int32_t e = 0; e < 20; ++e) { experts.push_back(e); }
    // Layer 1, keys 40..59 (50..59 from disk): wide, so layer 2's keys 80..85 are read ahead.
    check(fetch_all(device, 1, experts), "read-ahead: the wide request's records land with their bytes");
    // Layer 2, keys 80..89: 80..85 adopted from the read-ahead, 86..89 read now.
    experts.resize(10);
    check(fetch_all(device, 2, experts), "read-ahead: adopted records land with their bytes");
    tier.end_round();
    tier.begin_round(32); // publishes the agent's counters
    std::cout << "read-ahead: " << tier.stats().demand_reads - reads_before << " reads for 20 records from disk\n";
    check(tier.stats().demand_reads - reads_before == 20, "read-ahead: an adopted record is read once");
    // A wide request of layer 0 (keys 20..39, in RAM) reads ahead layer 1's records without a host
    // copy; the next request (layer 2, keys 110..118) names none of them.
    experts.clear();
    for (std::int32_t e = 20; e < 40; ++e) { experts.push_back(e); }
    check(fetch_all(device, 0, experts), "read-ahead: a request served from RAM lands");
    experts.clear();
    for (std::int32_t e = 30; e < 39; ++e) { experts.push_back(e); }
    check(fetch_all(device, 2, experts), "read-ahead: a request naming no read-ahead record lands whole");
    tier.end_round();
    tier.begin_round(32); // drains every read, the unadopted read-ahead included
    tier.controller().check();
    tier.end_round();
}

// The read-ahead leaves out the experts that VRAM holds: with keys 80..85 there, a wide request reads 86..91 ahead, which the next
// request adopts, and nothing is read that no request names.
void test_read_ahead_past_vram(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    auto o      = options();
    o.fetch     = &channel;
    o.ahead_min = 16;
    o.ahead     = 6;
    HostExpertTier tier(store, o);
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    check(tier.prefill(ranked) == 50, "read-ahead past VRAM: keys 0-49 are in RAM");
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);
    std::vector<std::int32_t> frames(kKeys, -1);
    for (std::uint32_t k = 80; k < 86; ++k) { frames[k] = static_cast<std::int32_t>(k - 80); }
    tier.set_in_vram(frames);
    const std::uint64_t before = tier.stats().demand_reads;
    std::vector<std::int32_t> experts;
    for (std::int32_t e = 0; e < 20; ++e) { experts.push_back(e); }
    check(fetch_all(device, 1, experts), "read-ahead past VRAM: the wide request's records land"); // 50..59 from the drive
    experts.clear();
    for (std::int32_t e = 6; e < 12; ++e) { experts.push_back(e); } // what the device asks for: 86..91
    check(fetch_all(device, 2, experts), "read-ahead past VRAM: the guessed records land with their bytes");
    tier.end_round();
    tier.begin_round(32);
    check(tier.stats().demand_reads - before == 16, "read-ahead past VRAM: an expert that VRAM holds was read");
    tier.end_round();
}

// The ring full of records read on a guess, more of them waiting, and an expert that the CPU computes now: the first slot that comes
// free is the CPU's.
void test_demand_before_guesses(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    auto o      = options(); // ring 8
    o.fetch     = &channel;
    o.ahead_min = 16;
    o.ahead     = 16;
    HostExpertTier tier(store, o);
    std::vector<std::uint32_t> layer0(kExperts);
    for (std::uint32_t k = 0; k < kExperts; ++k) { layer0[k] = k; }
    check(tier.prefill(layer0) == kExperts, "demand before guesses: layer 0 is in RAM");
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);
    const auto lands = [&](std::uint32_t ticket) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!tier.landed(ticket) && std::chrono::steady_clock::now() < until) { std::this_thread::yield(); }
        return tier.landed(ticket);
    };
    const std::uint32_t held = tier.demand(2, 0); // a slot of the ring that the CPU gives back below
    check(lands(held), "demand before guesses: the first demand lands");
    std::vector<std::int32_t> experts;
    for (std::int32_t e = 0; e < 20; ++e) { experts.push_back(e); }
    check(fetch_all(device, 0, experts), "demand before guesses: the wide request served from RAM lands"); // layer 1's 16 guesses
    std::this_thread::sleep_for(std::chrono::milliseconds(100)); // seven of them fill the ring
    const std::uint32_t now = tier.demand(2, 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check(!tier.landed(now), "demand before guesses: the ring was not full");
    tier.done(held);
    const bool served = lands(now);
    check(served, "demand before guesses: a guess took the CPU's slot");
    if (served) {
        std::uint32_t status = 0;
        check(matches(tier.wait(now, status), 2 * kExperts + 1) && status == 0, "demand before guesses: the record's bytes");
    }
    tier.done(now);
    tier.end_round();
    tier.begin_round(32);
    tier.controller().check();
    tier.end_round();
}

// A read-ahead whose reads failed (a brief I/O fault, RX-976) does not fail the next request naming its records: the
// failed guesses are dropped and the request reads those records itself, after the drive recovered. The faults are
// the read queue's issues right after the startup fill's (the first fault issue the fill survives), each record's
// read and its one retry.
void test_read_ahead_failure(const ExpertStore& store) {
    constexpr std::uint32_t kAhead = 6;
    std::vector<std::uint32_t> layer0(kExperts);
    for (std::uint32_t k = 0; k < kExperts; ++k) { layer0[k] = k; } // layer 1 (keys 40..79) stays on disk
    const auto configured = [&](infernix::ops::offloaded_moe::FetchChannel& channel, std::uint64_t first_fault) {
        auto o                 = options();
        o.fetch                = &channel;
        o.ahead_min            = 16;
        o.ahead                = kAhead;
        o.io_faults.fail_read  = first_fault;
        o.io_faults.fail_count = 2 * kAhead;
        return o;
    };
    std::uint64_t first_fault = 0;
    for (std::uint64_t f = 1; f <= 2 * kExperts + 1 && first_fault == 0; ++f) {
        infernix::ops::offloaded_moe::FetchChannel channel;
        HostExpertTier tier(store, configured(channel, f));
        try {
            if (tier.prefill(layer0) == kExperts) { first_fault = f; }
        } catch (const std::runtime_error&) {}
    }
    check(first_fault != 0, "read-ahead failure: a fault issue the startup fill survives");
    infernix::ops::offloaded_moe::FetchChannel channel;
    HostExpertTier tier(store, configured(channel, first_fault));
    check(tier.prefill(layer0) == kExperts, "read-ahead failure: the startup fill lands");
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);
    std::vector<std::int32_t> experts;
    for (std::int32_t e = 0; e < 20; ++e) { experts.push_back(e); }
    // Layer 0 from RAM, wide: layer 1's first six records (keys 40..45) are read ahead, and every read fails.
    check(fetch_all(device, 0, experts), "read-ahead failure: the wide request served from RAM lands");
    std::this_thread::sleep_for(std::chrono::milliseconds(200)); // the failed reads (and retries) complete at once
    // Layer 1, keys 40..49: the six failed guesses are read again with the four others.
    experts.resize(10);
    check(fetch_all(device, 1, experts), "read-ahead failure: a request naming failed guesses lands with its bytes");
    tier.end_round();
    tier.begin_round(32);
    tier.controller().check();
    tier.end_round();
}

// Stream slots (Options::stream), lent from the resident slots: lending evicts the lowest-ranked
// residents; a read lands with the file's bytes whether or not a round is open and whatever the
// key's RAM state; the slots run out and come back on release; the loan returns them to RAM.
void test_stream_reads(const ExpertStore& store) {
    auto o   = options();
    o.stream = 4;
    HostExpertTier tier(store, o);
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    check(tier.prefill(ranked) == 50, "stream reads: pre-fill fills the resident slots (keys 0-49)");
    check(tier.stream_slots() == 0 && tier.stream_read(60) == -1, "stream reads: none before a loan");
    check(tier.lend_stream(10) == 4 && tier.stream_slots() == 4, "stream reads: the loan is capped by the option");
    std::uint32_t in_ram = 0;
    for (std::uint32_t k = 0; k < 50; ++k) { in_ram += tier.record(k) != nullptr ? 1U : 0U; }
    check(in_ram == 46, "stream reads: the loan evicts four residents");
    tier.controller().check();
    // Between rounds: keys 60..62 (SSD-only) and 3 (in RAM).
    const std::uint32_t keys[] = {60, 61, 62, 3};
    std::int32_t slots[4];
    for (int i = 0; i < 4; ++i) { slots[i] = tier.stream_read(keys[i]); }
    check(slots[0] >= 0 && slots[1] >= 0 && slots[2] >= 0 && slots[3] >= 0, "stream reads: four slots for four reads");
    check(tier.stream_read(63) == -1, "stream reads: none left for a fifth");
    bool all = true;
    for (int i = 0; i < 4; ++i) { all = all && matches(tier.stream_wait(slots[i]), keys[i]); }
    check(all, "stream reads: every record lands with the file's bytes");
    // During an open round, after a release.
    tier.stream_release(slots[1]);
    tier.begin_round(32);
    const std::int32_t again = tier.stream_read(70);
    check(again >= 0 && matches(tier.stream_wait(again), 70), "stream reads: a released slot reads again during a round");
    tier.end_round();
    tier.begin_round(32);
    std::cout << "stream reads: " << tier.stats().stream_reads << " records read into stream slots\n";
    check(tier.stats().stream_reads == 5, "stream reads: the agent counts every stream read");
    tier.end_round();
    bool refused = false;
    try {
        tier.return_stream();
    } catch (const std::logic_error&) { refused = true; }
    check(refused, "stream reads: the loan cannot return while a slot is in use");
    for (const std::int32_t s : {slots[0], slots[2], slots[3], again}) { tier.stream_release(s); }
    tier.return_stream();
    tier.controller().check();
    check(tier.stream_slots() == 0 && tier.prefill(ranked) == 4, "stream reads: the returned slots refill RAM");
    // Destruction with a stream read in flight.
    check(tier.lend_stream(4) == 4, "stream reads: a second loan");
    (void)tier.stream_read(71);
}

// A GGUF import's layers: records of different pitches (layer 0 two blocks, layer 1 one) and no
// scale tail. Slots take the largest pitch; a record shorter than its slot lands whole, alone and in
// a scatter run, and the bytes past it are never read as its own.
void test_mixed_strides() {
    constexpr std::uint32_t kExpertsHere = 20;
    const std::uint64_t pitch[2] = {kRecord, kRecord / 2};
    const auto path = infernix::test::unique_temp_path("infernix_host_tier_mixed.bin");
    std::vector<std::vector<ExpertStore::Segment>> records(2 * kExpertsHere);
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        std::uint64_t at = 0;
        std::vector<char> rec(kRecord);
        for (std::uint32_t key = 0; key < 2 * kExpertsHere; ++key) {
            const std::uint64_t bytes = pitch[key / kExpertsHere];
            for (std::uint64_t i = 0; i < bytes; ++i) { rec[i] = static_cast<char>(oracle(key, i)); }
            f.write(rec.data(), static_cast<std::streamsize>(bytes));
            records[key] = {{0, at, 0, static_cast<std::uint32_t>(bytes)}};
            at += bytes;
        }
        if (!f) { throw std::runtime_error("cannot write the mixed-stride test file"); }
    }
    const auto holds = [&](const std::uint8_t* p, std::uint32_t key) {
        if (p == nullptr) { return false; }
        for (std::uint64_t i = 0; i < pitch[key / kExpertsHere]; ++i) {
            if (p[i] != oracle(key, i)) { return false; }
        }
        return true;
    };
    const ExpertStore store({path}, {pitch[0], pitch[1]}, kExpertsHere, records, {{}, {}});
    check(store.record_bytes() == kRecord && store.record_bytes(1) == kRecord / 2 && store.multipliers(1) == nullptr,
          "mixed strides: the largest pitch, each layer its own, no scale tail");
    HostExpertTier::Options o = options();
    // Transit: ring 8 + prefetch 2 + bounce 32 at the largest pitch; each class (one layer each) 2 demotion + 5
    // resident slots at its own pitch.
    o.slots = 42 + 2 * (2 + 5);
    check(HostExpertTier::slots_for_bytes(store, 42 * kRecord + 7 * kRecord + 7 * (kRecord / 2), o) == o.slots,
          "mixed strides: slots_for_bytes prices class slots at the mean record");
    HostExpertTier tier(store, o);
    check(tier.controller().class_count() == 2 && tier.pinned_slots() == o.slots &&
              tier.pinned_bytes() == 42 * kRecord + 7 * kRecord + 7 * (kRecord / 2),
          "mixed strides: a class per record size, each slot its record's size");
    // Layer 1's keys 20..29 follow each other in the file: one scatter run of half-size records into its 5 slots.
    std::vector<std::uint32_t> ranked;
    for (std::uint32_t k = kExpertsHere; k < kExpertsHere + 10; ++k) { ranked.push_back(k); }
    check(tier.prefill(ranked) == 5, "mixed strides: the pre-fill fills layer 1's class");
    bool all = true;
    for (std::uint32_t k = kExpertsHere; k < kExpertsHere + 5; ++k) { all = all && holds(tier.record(k), k); }
    check(all && tier.stats().run_reads == 1 && tier.stats().run_records == 5,
          "mixed strides: a run of short records lands in its class's slots");
    check(tier.record(kExpertsHere + 1) - tier.record(kExpertsHere) == static_cast<std::ptrdiff_t>(kRecord / 2),
          "mixed strides: half-size records are packed at their own pitch");
    std::vector<std::uint32_t> layer0;
    for (std::uint32_t k = 10; k < kExpertsHere; ++k) { layer0.push_back(k); }
    check(tier.prefill(layer0) == 5, "mixed strides: layer 0's class takes its own 5 keys");
    tier.begin_round(32);
    std::vector<const std::uint8_t*> got(3);
    std::vector<std::uint32_t> status(3);
    const std::uint32_t keys[3] = {3, kExpertsHere + 15, 7};
    std::thread service([&] {
        std::uint32_t tickets[3];
        for (int i = 0; i < 3; ++i) {
            tickets[i] = tier.demand(static_cast<int>(keys[i] / kExpertsHere), static_cast<int>(keys[i] % kExpertsHere));
        }
        for (int i = 0; i < 3; ++i) {
            got[i] = tier.wait(tickets[i], status[i]);
            got[i] = status[i] == 0 && holds(got[i], keys[i]) ? got[i] : nullptr;
            tier.done(tickets[i]);
        }
    });
    service.join();
    check(got[0] != nullptr && got[1] != nullptr && got[2] != nullptr,
          "mixed strides: demanded records of either pitch equal the file bytes");
    tier.end_round();
    tier.controller().check();
    // Hot landings are admitted at the next boundary: layer 1's (half size) by a copy into its class's slots,
    // layer 0's (the transit size) by swapping its ring slot into the class.
    const std::vector<std::uint32_t> hot{3, kExpertsHere + 15};
    tier.record_uses(1, hot, 50.0);
    tier.begin_round(32);
    const std::uint8_t* copied = tier.record(kExpertsHere + 15);
    const std::ptrdiff_t from_packed = copied - tier.record(kExpertsHere + 1);
    check(holds(copied, kExpertsHere + 15) && holds(tier.record(3), 3) && tier.stats().copied_admissions == 1,
          "mixed strides: both landings admitted with their bytes, the short one by a copy");
    check(from_packed % static_cast<std::ptrdiff_t>(kRecord / 2) == 0 && std::abs(from_packed) < 7 * static_cast<std::ptrdiff_t>(kRecord / 2),
          "mixed strides: the copied record sits in its class's packed slots");
    tier.end_round();
    tier.controller().check();
    {
        // The warm start's refill with record-size classes: the first pass fills layer 1's class with keys 20-24 and
        // passes over 25-29, then fills layer 0's with 0-4; the frames take 20 and 21, whose released slots go to the
        // best-ranked keys of their class the first pass passed over (25, 26), not to keys after where it stopped.
        HostExpertTier warm(store, o);
        std::vector<std::uint32_t> order;
        for (std::uint32_t k = kExpertsHere; k < kExpertsHere + 10; ++k) { order.push_back(k); }
        for (std::uint32_t k = 0; k < 10; ++k) { order.push_back(k); }
        check(warm.prefill(order) == 10 && warm.record(kExpertsHere + 5) == nullptr,
              "mixed strides: the first pass passes over a full class's keys");
        auto& host = warm.controller();
        for (const std::uint32_t k : {kExpertsHere, kExpertsHere + 1}) {
            host.queued(k);
            host.promotion_issued(k);
            host.promotion_completed(k, true);
        }
        const auto in_vram = [](std::uint32_t k) { return k == kExpertsHere || k == kExpertsHere + 1; };
        const auto refill  = warm.refill_over_seeds(order, in_vram);
        check(refill.released == 2 && refill.refilled == 2 && holds(warm.record(kExpertsHere + 5), kExpertsHere + 5) &&
                  holds(warm.record(kExpertsHere + 6), kExpertsHere + 6) && warm.record(kExpertsHere + 7) == nullptr &&
                  warm.record(kExpertsHere) == nullptr && warm.record(kExpertsHere + 1) == nullptr,
              "mixed strides: both seeds' copies give their slots to the passed-over keys, the frames' keys skipped");
        host.check();
    }
    {
        // The refill needs one slot of layer 1's class: the more-used seed (20) gives its copy, the less-used (21) keeps
        // its own, as the shadow the top-up would otherwise read again; layer 0's class, without seeds, keeps its keys.
        HostExpertTier warm(store, o);
        std::vector<std::uint32_t> order;
        for (std::uint32_t k = kExpertsHere; k < kExpertsHere + 6; ++k) { order.push_back(k); }
        for (std::uint32_t k = 0; k < 5; ++k) { order.push_back(k); }
        check(warm.prefill(order) == 10 && warm.record(kExpertsHere + 5) == nullptr, "seed refill: 25 passed over");
        auto& host = warm.controller();
        for (const std::uint32_t k : {kExpertsHere, kExpertsHere + 1}) {
            host.queued(k);
            host.promotion_issued(k);
            host.promotion_completed(k, true);
        }
        const auto in_vram     = [](std::uint32_t k) { return k == kExpertsHere || k == kExpertsHere + 1; };
        const auto reads       = warm.stats().prefill_reads;
        const auto refill      = warm.refill_over_seeds(order, in_vram);
        const std::vector<std::uint32_t> least_used{kExpertsHere + 1, kExpertsHere};
        check(refill.released == 1 && refill.refilled == 1 && holds(warm.record(kExpertsHere + 5), kExpertsHere + 5) &&
                  warm.record(kExpertsHere) == nullptr && holds(warm.record(kExpertsHere + 1), kExpertsHere + 1) &&
                  host.shadow_count() == 1 && holds(warm.record(4), 4),
              "seed refill: only the copy the refill needs goes, the more-used first");
        check(warm.prefill_shadows(least_used) == 0 && warm.stats().prefill_reads == reads + 1,
              "seed refill: the top-up finds no slot and reads nothing (releasing both read 21 again)");
        host.check();
        // An order that does not name the seeds: no copy goes by rank, so the class with a key left on the SSD gives
        // up all its shadows and is filled again.
        HostExpertTier unnamed(store, o);
        check(unnamed.prefill(order) == 10, "seed refill, seeds unnamed: the first pass");
        auto& unnamed_host = unnamed.controller();
        for (const std::uint32_t k : {kExpertsHere, kExpertsHere + 1}) {
            unnamed_host.queued(k);
            unnamed_host.promotion_issued(k);
            unnamed_host.promotion_completed(k, true);
        }
        const std::vector<std::uint32_t> rest(order.begin() + 2, order.end());
        const auto net = unnamed.refill_over_seeds(rest, in_vram);
        check(net.released == 2 && net.refilled == 1 && holds(unnamed.record(kExpertsHere + 5), kExpertsHere + 5) &&
                  unnamed_host.shadow_count() == 0,
              "seed refill, seeds unnamed: no ranked key stays on the SSD beside a shadow of its class");
        unnamed_host.check();
    }
    {
        // A RAM resize with record-size classes, in chunks of two slots: the transit region stays, each class keeps
        // more slots than its demotion list (3 of 7) while the tier keeps min_slots (15 of 24), and growth refills both
        // classes. With no uses every chunk costs nothing, so the later chunks go first: class 1's slot 23 and class
        // 0's slot 16, then each class's next two.
        HostExpertTier::Options small = o;
        small.slots_per_chunk         = 2;
        std::vector<void*> freed;
        small.release = [&freed](void* p) {
            freed.push_back(p);
            ::operator delete(p, std::align_val_t{4096});
        };
        HostExpertTier resized(store, small);
        std::vector<std::uint32_t> all(2 * kExpertsHere);
        for (std::uint32_t k = 0; k < all.size(); ++k) { all[k] = k; }
        check(resized.prefill(all) == 10, "mixed resize: each class's 5 resident slots fill");
        std::vector<const std::uint8_t*> transit;
        for (const std::uint32_t s : resized.controller().ring()) { transit.push_back(resized.slot_bytes(s)); }
        for (const std::uint32_t s : resized.controller().prefetch_list()) { transit.push_back(resized.slot_bytes(s)); }
        const std::uint64_t expected = 3 * kRecord + 3 * (kRecord / 2);
        check(resized.shrinkable_bytes() == expected, "mixed resize: three slots of each class can go");
        check(shrink(resized, ~0ULL) == expected && freed.size() == 4 && resized.shrinkable_bytes() == 0,
              "mixed resize: four chunks given back");
        bool transit_kept = true;
        for (const void* p : freed) { transit_kept = transit_kept && std::find(transit.begin(), transit.end(), p) == transit.end(); }
        for (const std::uint32_t s : resized.controller().ring()) { transit_kept = transit_kept && resized.slot_bytes(s) != nullptr; }
        check(transit_kept, "mixed resize: the transit slots stay");
        bool kept = true;
        for (const std::uint32_t k : {0U, 1U, kExpertsHere, kExpertsHere + 1}) { kept = kept && holds(resized.record(k), k); }
        for (const std::uint32_t k : {2U, 3U, 4U, kExpertsHere + 2, kExpertsHere + 3, kExpertsHere + 4}) {
            kept = kept && resized.record(k) == nullptr;
        }
        check(kept, "mixed resize: the given-back slots' keys lost their records, the others keep theirs");
        resized.controller().check();
        check(grow(resized, ~0ULL) == expected && resized.growable_bytes() == 0, "mixed resize: growth takes it all back");
        bool refilled = true;
        for (std::uint32_t k = 0; k < 5; ++k) {
            refilled = refilled && holds(resized.record(k), k) && holds(resized.record(kExpertsHere + k), kExpertsHere + k);
        }
        check(refilled, "mixed resize: growth refills both classes from the artifact");
        resized.controller().check();
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// Writes an expert stripe of the test artifact: each record's tail past `head` bytes, layer by layer,
// after a 4 KiB header (format v1, expert_store.h). `stride` is written as each layer's stride.
void write_stripe(const std::filesystem::path& path, const infernix::artifact::ArtifactId& id, std::uint64_t head,
                  std::uint64_t stride, bool magic = true, std::uint32_t layers_written = kLayers) {
    std::vector<std::uint8_t> header(4096, 0);
    const auto put = [&](std::size_t at, std::uint64_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) { header[at + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(v >> (8 * i)); }
    };
    if (magic) { std::memcpy(header.data(), "INFXSTR1", 8); }
    put(8, 1, 4);
    put(12, kLayers, 4);
    put(16, kExperts, 4);
    put(20, 4096, 4);
    std::memcpy(&header[24], id.data(), id.size());
    const std::uint64_t tail = kRecord - head;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        put(40 + 24 * l, stride, 8);
        put(48 + 24 * l, head, 8);
        put(56 + 24 * l, 4096 + static_cast<std::uint64_t>(l) * kExperts * tail, 8);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    std::vector<char> rec(tail);
    for (std::uint32_t key = 0; key < layers_written * kExperts; ++key) {
        for (std::uint64_t i = 0; i < tail; ++i) { rec[i] = static_cast<char>(oracle(key, head + i)); }
        f.write(rec.data(), static_cast<std::streamsize>(tail));
    }
    if (!f) { throw std::runtime_error("cannot write the stripe test file"); }
}

// An expert stripe (tools/flash_next/expert_stripe.py): each record's tail is read from the stripe
// file, its head from the artifact (the straddling record's head is its file-A part), and the record
// lands whole; a stripe of another artifact, of other strides, cut short or without its magic is refused.
void test_stripe(const ExpertStore& base) {
    using infernix::runtime::expert_offload::read_expert_stripe;
    using infernix::runtime::expert_offload::with_stripe;
    infernix::artifact::ArtifactId id{};
    for (std::size_t i = 0; i < id.size(); ++i) { id[i] = static_cast<std::byte>(i + 1); }
    const auto path = infernix::test::unique_temp_path("infernix_host_tier.stripe");
    write_stripe(path, id, 4096, kRecord);
    const ExpertStore store = with_stripe(base, read_expert_stripe(path), id);
    const auto straddler    = store.segments(kStraddle / kExperts, kStraddle % kExperts);
    const auto plain        = store.segments(1, 3);
    check(straddler.size() == 2 && straddler[0].file == 0 && straddler[0].bytes == 4096 && straddler[1].file == 2 &&
              plain.size() == 2 && plain[1].at == 4096 && plain[1].offset == 4096 + (kExperts + 3) * 4096ULL &&
              store.multipliers(2) != nullptr,
          "stripe: heads from the artifact (the straddler's from file A), tails at their stripe offsets");
    {
        HostExpertTier tier(store, options());
        std::vector<std::uint32_t> ranked(kKeys);
        for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
        check(tier.prefill(ranked) == 50, "stripe: the pre-fill fills the resident slots");
        bool all = true;
        for (std::uint32_t k = 0; k < 50; ++k) { all = all && matches(tier.record(k), k); }
        check(all && tier.stats().run_reads == 0, "stripe: pre-filled records equal the bytes, read segment by segment");
        tier.begin_round(32);
        std::vector<std::uint32_t> statuses;
        std::vector<bool> valid;
        (void)serve(tier, {55, kStraddle, 70, 90}, statuses, valid);
        check(valid[0] && valid[1] && valid[2] && valid[3], "stripe: demanded records (the straddler included) land whole");
        const auto bad = serve(tier, {kKeys - 1}, statuses, valid);
        check(bad[0] == nullptr && statuses[0] == EIO, "stripe: an unreadable head still fails its ticket");
        tier.begin_round(32);
    }
    const auto refused = [&](auto&& make) {
        try {
            (void)make();
        } catch (const infernix::artifact::ArtifactError&) { return true; }
        return false;
    };
    // RX-1320: a stripe replaced after its header was checked (a refresh renamed over it, every check still passing)
    // is refused when the tier opens it, not read as tails of the checked one.
    {
        const ExpertStore checked = with_stripe(base, read_expert_stripe(path), id);
        const auto fresh          = infernix::test::unique_temp_path("infernix_host_tier_fresh.stripe");
        write_stripe(fresh, id, 4096, kRecord);
        std::filesystem::rename(fresh, path);
        bool opened = false;
        try {
            HostExpertTier tier(checked, options());
            opened = true;
        } catch (const std::exception&) {}
        check(!opened, "stripe: a stripe replaced after its check is refused at open");
        const ExpertStore current = with_stripe(base, read_expert_stripe(path), id); // the tier keeps a reference
        HostExpertTier again(current, options());
    }
    infernix::artifact::ArtifactId other = id;
    other[0] = std::byte{0x7F};
    check(refused([&] { return with_stripe(base, read_expert_stripe(path), other); }), "stripe: another artifact's is refused");
    write_stripe(path, id, 4096, 3 * 4096);
    check(refused([&] { return with_stripe(base, read_expert_stripe(path), id); }), "stripe: other strides are refused");
    write_stripe(path, id, 4096, kRecord, true, kLayers - 1);
    check(refused([&] { return read_expert_stripe(path); }), "stripe: a file without every tail is refused");
    write_stripe(path, id, 4096, kRecord, false);
    check(refused([&] { return read_expert_stripe(path); }), "stripe: a file without its magic is refused");
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// Pinning refused after three of four chunks (the Windows page-locking limit): the tier gives back a
// chunk for later pins and keeps the slots it lost as unpinned records, beside those asked for.
HostExpertTier::Options refusing_options(int& chunks) {
    auto o            = options();
    o.min_slots       = 20;
    o.unpinned        = 14;
    o.bounce          = 4;
    o.pin_reserve     = 16 * kRecord;
    o.copy_threads    = 2;
    o.allocate        = [&chunks](std::size_t bytes) -> void* {
        if (chunks++ == 3) { return nullptr; }
        return ::operator new(bytes, std::align_val_t{4096});
    };
    return o;
}

void test_unpinned(const ExpertStore& store) {
    int chunks = 0;
    HostExpertTier tier(store, refusing_options(chunks));
    check(tier.pinned_slots() == 32 && tier.refused_slots() == 32, "a refused chunk: one chunk given back, 32 slots kept");
    check(tier.unpinned_records() == 46 && tier.bounce_slots() == 4, "the refused slots join the unpinned records asked for; 4 bounce slots");
    std::cout << "unpinned: lock " << (tier.unpinned_lock_failure().empty() ? "ok" : tier.unpinned_lock_failure()) << '\n';
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    check(tier.prefill(ranked) == 14, "the 14 resident slots take the first keys");
    // The unpinned records take the next keys the slots do not hold, skipping key 20 (in VRAM),
    // including the record that straddles the files (key 60).
    const std::uint32_t filled = tier.fill_unpinned(ranked, [](std::uint32_t key) { return key == 20; });
    check(filled == 46, "the unpinned records fill up");
    bool exact = true, device_free = true;
    for (std::uint32_t k = 14; k <= kStraddle; ++k) { // 14..19 and 21..60: 46 records
        if (k == 20) { continue; }
        exact       = exact && matches(tier.unpinned_record(k), k) && matches(tier.host_record(k), k);
        device_free = device_free && tier.record(k) == nullptr && tier.controller().held(k);
    }
    check(exact, "unpinned records (straddling one included) equal the file bytes");
    check(device_free, "unpinned records are not in the device table, and their keys are held");
    check(tier.unpinned_record(20) == nullptr && tier.unpinned_record(kStraddle + 1) == nullptr,
          "skipped and later keys are not unpinned");
    check(tier.fill_unpinned(ranked, {}) == 0, "a full set of unpinned records takes nothing more");
    tier.controller().check();
    // Promotions stage unpinned records through the bounce slots (copy threads plus the caller).
    const std::vector<std::pair<std::uint8_t*, const std::uint8_t*>> bounce{
        {tier.bounce_slot(0), tier.unpinned_record(30)}, {tier.bounce_slot(1), tier.unpinned_record(kStraddle)},
        {tier.bounce_slot(2), tier.unpinned_record(15)}, {tier.bounce_slot(3), tier.unpinned_record(44)}};
    tier.copy_records(bounce);
    check(matches(tier.bounce_slot(0), 30) && matches(tier.bounce_slot(1), kStraddle) && matches(tier.bounce_slot(2), 15) &&
              matches(tier.bounce_slot(3), 44),
          "copy_records lands every record in its bounce slot");

    // CPU demands: unpinned records in place, without a read; a slot key from its slot; key 20 from disk.
    tier.begin_round(32);
    std::vector<std::uint32_t> statuses;
    std::vector<bool> valid;
    const std::vector<std::uint32_t> keys{18, kStraddle, 20, 5};
    const auto got = serve(tier, keys, statuses, valid);
    check(valid[0] && valid[1] && valid[2] && valid[3], "CPU demands of unpinned, disk and slot keys hold their bytes");
    check(got[0] == tier.unpinned_record(18) && got[1] == tier.unpinned_record(kStraddle),
          "an unpinned record is served in place");
    const std::vector<std::uint32_t> hot{18, kStraddle, 20};
    tier.record_uses(1, hot, 50.0);
    tier.begin_round(32);
    check(tier.stats().unpinned_served == 2 && tier.stats().demand_reads == 1, "two served in place, one read");
    check(tier.record(18) == nullptr && tier.record(kStraddle) == nullptr && matches(tier.record(20), 20),
          "only the read landing is admitted into a slot");
    tier.controller().check();
    tier.end_round();
}

// The device's fetch of unpinned records: copied into ring slots (the device reads pinned memory
// only) with their bytes, more records than ring slots, and never admitted.
void test_fetch_unpinned(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    int chunks = 0;
    auto o     = refusing_options(chunks);
    o.fetch    = &channel;
    HostExpertTier tier(store, o);
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    (void)tier.prefill(ranked);
    (void)tier.fill_unpinned(ranked, {});
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);
    // Layer 0, experts 10..29: 10..13 in slots, 14..29 unpinned (16 copies through the 8-slot ring).
    std::vector<std::int32_t> experts;
    for (std::int32_t e = 10; e < 30; ++e) { experts.push_back(e); }
    device.publish(0, experts);
    bool all = true, copied = true;
    for (std::uint32_t i = 0; i < experts.size(); ++i) {
        std::uint32_t status = 0;
        const std::uint8_t* record = device.wait(i, status);
        const std::uint32_t key    = 10 + i;
        all = all && status == 0 && matches(record, key);
        if (key >= 14) { copied = copied && record != nullptr && record != tier.unpinned_record(key); }
        device.consume(i + 1);
    }
    check(all, "fetch: slot keys and unpinned copies land with their bytes");
    check(copied, "fetch: an unpinned record lands as a copy in a ring slot");
    tier.end_round();
    const std::vector<std::uint32_t> hot{18, 19, 20};
    tier.record_uses(1, hot, 50.0);
    tier.begin_round(32);
    check(tier.stats().unpinned_copies == 16 && tier.stats().demand_reads == 0, "fetch: 16 copies, no reads");
    check(tier.record(18) == nullptr && tier.controller().held(18) && tier.stats().admitted == 0,
          "fetch: a copied unpinned record is not admitted");
    tier.controller().check();
    tier.end_round();
}

// A key demanded again later in its round (a layer walk's later call of its layer) after the CPU finished its first
// ticket and the ring gave that slot to another record: the demand reads the key again instead of returning the
// slot's new bytes (audit 2026-11-17 EO-01). No pre-fill: every key goes through the 8-slot ring.
void test_round_ticket_recycled(const ExpertStore& store) {
    auto o        = options();
    o.layer_calls = 4;
    HostExpertTier tier(store, o);
    tier.begin_round(32);
    std::vector<std::uint32_t> statuses;
    std::vector<bool> valid;
    (void)serve(tier, {61}, statuses, valid);
    check(valid[0], "round ticket: the first demand lands");
    std::vector<std::uint32_t> others;
    for (std::uint32_t k = 62; k < 78; ++k) { others.push_back(k); } // 16 records through 8 slots
    (void)serve(tier, others, statuses, valid, 4);
    bool all = true;
    for (std::size_t i = 0; i < others.size(); ++i) { all = all && valid[i]; }
    check(all, "round ticket: 16 more demands through the ring land");
    (void)serve(tier, {61}, statuses, valid);
    check(statuses[0] == 0 && valid[0], "round ticket: a key demanded again after its slot was reused has its own bytes");
    tier.end_round();
    tier.begin_round(32);
    tier.controller().check();
    tier.end_round();
}

// A CPU demand of a key the device fetched in the same round (audit 2026-11-17 EO-01): one sharing the device's ticket
// while the device still reads it keeps the slot until its own done, however many records pass through the ring
// after the device has consumed it; one that comes after the device's ticket gave its slot to another record reads
// the key again. No pre-fill: every record goes through the 8-slot ring, consumed one at a time.
void test_fetch_shared_ticket(const ExpertStore& store) {
    infernix::ops::offloaded_moe::FetchChannel channel;
    auto o        = options();
    o.fetch       = &channel;
    o.layer_calls = 4;
    HostExpertTier tier(store, o);
    DeviceSide device{channel.channel(0)};
    tier.begin_round(32);
    const auto pass = [&](std::uint32_t layer, std::int32_t first, std::int32_t count) {
        std::vector<std::int32_t> experts;
        for (std::int32_t e = first; e < first + count; ++e) { experts.push_back(e); }
        device.publish(layer, experts);
        bool ok = true;
        for (std::uint32_t i = 0; i < experts.size(); ++i) {
            std::uint32_t status       = 0;
            const std::uint8_t* record = device.wait(i, status);
            ok                         = ok && status == 0 && matches(record, layer * kExperts + experts[i]);
            device.consume(i + 1);
        }
        return ok;
    };
    // Key 41 (layer 1, expert 1): fetched, then demanded by the CPU before the device consumes it.
    device.publish(1, {1});
    std::uint32_t status = 0;
    check(matches(device.wait(0, status), 41) && status == 0, "shared ticket: the device's record lands");
    const std::uint32_t shared = tier.demand(1, 1);
    device.consume(1);
    check(pass(1, 2, 16), "shared ticket: 16 more fetched records land");
    const std::uint8_t* record = tier.wait(shared, status);
    check(status == 0 && matches(record, 41), "shared ticket: the CPU's shared slot keeps its record after the device is done");
    tier.done(shared);
    // Key 81 (layer 2, expert 1): fetched and consumed, its slot reused, then demanded by the CPU.
    check(pass(2, 1, 1) && pass(2, 2, 16), "shared ticket: layer 2's fetched records land");
    const std::uint32_t later = tier.demand(2, 1);
    record = tier.wait(later, status);
    check(status == 0 && matches(record, 81), "shared ticket: a demand after the device's slot was reused reads again");
    tier.done(later);
    tier.end_round();
    tier.begin_round(32);
    tier.controller().check();
    tier.end_round();
}

// A RAM resize (shrink, grow) of the pinned slots: four chunks of 16 slots; shrink gives back the chunk holding the
// least valuable residents through the release callback (here the lists' chunk: their replacements evict the lowest
// keys), passes over a chunk with a pinned slot or a refill's target, and stops at min_slots (15); growth allocates the
// chunks again and refills them with the best-ranked keys, and stops where the OS refuses.
void test_resize(const ExpertStore& store) {
    struct Calls {
        int allocated = 0, released = 0, refuse_after = -1;
        std::vector<void*> freed;
    } calls;
    {
        auto o     = options();
        o.allocate = [&calls](std::size_t bytes) -> void* {
            if (calls.refuse_after >= 0 && calls.allocated >= calls.refuse_after) { return nullptr; }
            ++calls.allocated;
            return ::operator new(bytes, std::align_val_t{4096});
        };
        o.release = [&calls](void* p) {
            ++calls.released;
            calls.freed.push_back(p);
            ::operator delete(p, std::align_val_t{4096});
        };
        HostExpertTier tier(store, o);
        auto& host = tier.controller();
        std::vector<std::uint32_t> ranked(kKeys);
        for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
        check(calls.allocated == 4 && tier.prefill(ranked) == 50, "resize: four chunks; keys 0-49 in slots 14-63");
        for (std::uint32_t k = 0; k < 50; ++k) {
            const std::vector<std::uint32_t> one{k};
            tier.record_uses(0, one, static_cast<double>(k + 1));
        }
        std::vector<std::uint32_t> dirty;
        tier.take_dirty(dirty);
        check(tier.growable_bytes() == 0 && tier.shrinkable_bytes() == 3 * 16 * kRecord,
              "resize: three chunks can go above min_slots");
        tier.begin_round(32);
        bool threw = false;
        try {
            (void)shrink(tier, 1);
        } catch (const std::logic_error&) { threw = true; }
        check(threw, "resize: no shrink while a round is open");
        tier.end_round();

        // Chunk 0 (slots 0-15: the lists and keys 0 and 1) is the cheapest; its lists' 14 replacements evict keys 2-15.
        const std::uint8_t* chunk0 = tier.slot_bytes(0);
        check(shrink(tier, 1) == 16 * kRecord && calls.released == 1 && calls.freed[0] == chunk0,
              "resize: shrink gives the least valuable chunk back through the release callback");
        bool retired = true, evicted = true, kept = true;
        for (std::uint32_t s = 0; s < 16; ++s) {
            retired = retired && tier.slot_bytes(s) == nullptr && host.list(s) == expert_cache::SlotList::kRetired;
        }
        for (std::uint32_t k = 0; k < 16; ++k) { evicted = evicted && tier.record(k) == nullptr; }
        for (std::uint32_t k = 16; k < 50; ++k) { kept = kept && matches(tier.record(k), k); }
        check(retired && evicted && kept, "resize: the chunk's keys and its lists' replacements lost their records, the rest keep theirs");
        dirty.clear();
        tier.take_dirty(dirty);
        std::sort(dirty.begin(), dirty.end());
        bool exact = dirty.size() == 16;
        for (std::uint32_t k = 0; k < 16 && exact; ++k) { exact = dirty[k] == k; }
        check(exact, "resize: the evicted keys are dirty");
        check(tier.pinned_slots() == 48 && tier.pinned_bytes() == 48 * kRecord && tier.growable_bytes() == 16 * kRecord,
              "resize: the pinned counts follow");
        host.check();
        // The ring's new slots serve the next round.
        tier.begin_round(32);
        std::vector<std::uint32_t> statuses;
        std::vector<bool> valid;
        (void)serve(tier, {3, 60, 70, 20}, statuses, valid);
        check(valid[0] && valid[1] && valid[2] && valid[3], "resize: demands land in the slots left");
        tier.end_round();

        // Key 16 (chunk 1, now the cheapest) is queued for VRAM: chunk 2 goes instead; then chunk 1, and chunk 3 holds
        // the floor.
        host.queued(16);
        const std::uint8_t* chunk2 = tier.slot_bytes(32);
        check(shrink(tier, 1) == 16 * kRecord && calls.freed.back() == chunk2 && tier.slot_bytes(16) != nullptr,
              "resize: a chunk with a pinned slot is passed over");
        host.unqueued(16);
        check(tier.shrinkable_bytes() == 16 * kRecord && shrink(tier, ~0ULL) == 16 * kRecord && tier.pinned_slots() == 16 &&
                  shrink(tier, ~0ULL) == 0 && tier.shrinkable_bytes() == 0,
              "resize: shrink stops at min_slots");
        host.check();

        // Growth: the three chunks come back, and the best-ranked keys without a host copy (0-47) fill them.
        dirty.clear();
        tier.take_dirty(dirty);
        check(grow(tier, 1) == 0, "resize: growth takes no chunk larger than asked");
        check(grow(tier, ~0ULL) == 48 * kRecord && calls.allocated == 7 && tier.growable_bytes() == 0 && tier.pinned_slots() == 64,
              "resize: growth allocates every chunk again");
        bool refilled = true;
        for (std::uint32_t k = 0; k < 50; ++k) { refilled = refilled && matches(tier.record(k), k); }
        dirty.clear();
        tier.take_dirty(dirty);
        check(refilled && tier.record(50) == nullptr && dirty.size() == 48, "resize: growth refills the best-ranked keys, dirty");
        host.check();

        // A refill's target (a demotion slot) keeps its chunk until the demotion completes.
        {
            const std::vector<std::uint32_t> hot{60};
            tier.record_uses(1, hot, 1000.0);
        }
        std::uint32_t target = 0;
        check(host.vram_evicted(60, true, target) == expert_cache::VramEviction::kDemote, "resize: a demotion");
        const std::uint32_t id = tier.refill(60, target);
        const std::uint8_t* target_chunk = tier.slot_bytes(target / 16 * 16);
        check(id != HostExpertTier::kNoRefill && shrink(tier, 1) == 16 * kRecord && calls.freed.back() != target_chunk &&
                  tier.slot_bytes(target) != nullptr,
              "resize: a refill's target keeps its chunk");
        while (tier.refill_state(id) == 0) { std::this_thread::yield(); }
        check(tier.refill_state(id) == 1, "resize: the refill lands");
        tier.refill_release(id);
        host.demotion_completed(60, target, false);
        check(matches(tier.record(60), 60), "resize: the refilled record is in RAM");
        host.check();
        // The OS refuses to pin more.
        calls.refuse_after = calls.allocated;
        check(grow(tier, ~0ULL) == 0 && tier.growable_bytes() == 16 * kRecord, "resize: growth stops when the OS refuses");
        host.check();
    }
    check(calls.released == calls.allocated, "resize: every chunk allocated is released once");
}

// RX-351: a growth whose worker fails after it obtained page-locked chunks gives every one of them back: the
// allocator throwing at its first or a later chunk, the result bookkeeping itself failing to allocate right after a
// chunk was obtained (a replaced operator new that fails one allocation of that thread), and a chunk the OS refuses
// after others were locked (those are linked, none lost). Each growth fails or lands whole, the tier stays consistent
// and a later growth takes the chunks.
void test_growth_faults(const ExpertStore& store) {
    struct Calls {
        int allocated = 0, released = 0, throw_at = -1, fail_bookkeeping_after = -1, refuse_after = -1;
    } calls;
    auto o     = options();
    o.allocate = [&calls](std::size_t bytes) -> void* {
        g_fail_next_allocation = false; // a failure armed for the bookkeeping of the previous chunk ends here
        if (calls.throw_at >= 0 && calls.allocated >= calls.throw_at) { throw std::runtime_error("page-lock refused hard"); }
        if (calls.refuse_after >= 0 && calls.allocated >= calls.refuse_after) { return nullptr; }
        ++calls.allocated;
        void* p = ::operator new(bytes, std::align_val_t{4096});
        if (calls.fail_bookkeeping_after == calls.allocated) { g_fail_next_allocation = true; }
        return p;
    };
    o.release = [&calls](void* p) {
        ++calls.released;
        ::operator delete(p, std::align_val_t{4096});
    };
    {
        HostExpertTier tier(store, o);
        auto& host = tier.controller();
        std::vector<std::uint32_t> ranked(kKeys);
        for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
        check(tier.prefill(ranked) == 50, "growth faults: the tier fills");
        for (std::uint32_t k = 0; k < 50; ++k) {
            const std::vector<std::uint32_t> one{k};
            tier.record_uses(0, one, static_cast<double>(k + 1));
        }
        check(shrink(tier, ~0ULL) == 3 * 16 * kRecord && tier.growable_bytes() == 3 * 16 * kRecord,
              "growth faults: three chunks given back");
        const int base = calls.allocated - calls.released; // the chunk that stays pinned
        // One growth as the engine runs it, up to the link; whether it failed.
        const auto run_growth = [&] {
            bool threw = false;
            if (tier.begin_growth(~0ULL, ram_worker()) != 0) {
                while (!tier.growth_landed()) { std::this_thread::yield(); }
                try {
                    (void)tier.link_growth();
                } catch (const std::exception&) { threw = true; }
            }
            settle_worker();
            return threw;
        };
        const auto failing_growth = [&](const char* what) {
            const bool threw = run_growth();
            check(threw, std::string("growth faults: ") + what + ": the growth fails");
            check(calls.allocated - calls.released == base && tier.pinned_slots() == 16 &&
                      tier.growable_bytes() == 3 * 16 * kRecord,
                  std::string("growth faults: ") + what + ": every chunk obtained is released, none is linked");
            host.check();
        };
        calls.throw_at = calls.allocated; // the first chunk's allocation throws
        failing_growth("the allocator throws at the first chunk");
        calls.throw_at = calls.allocated + 1; // the second
        failing_growth("the allocator throws at a later chunk");
        // The allocation right after the first chunk (the result's bookkeeping) fails: the growth either lands whole or
        // fails with every chunk returned, never with a pinned chunk nothing owns.
        calls.throw_at               = -1;
        calls.fail_bookkeeping_after = calls.allocated + 1;
        (void)run_growth();
        calls.fail_bookkeeping_after = -1;
        g_fail_next_allocation       = false;
        const int linked_chunks = static_cast<int>(tier.pinned_slots() - 16) / 16;
        check(calls.allocated - calls.released == base + linked_chunks,
              "growth faults: a failed bookkeeping allocation leaves no pinned chunk without an owner");
        host.check();
        if (linked_chunks > 0) {
            check(shrink(tier, ~0ULL) == static_cast<std::uint64_t>(linked_chunks) * 16 * kRecord &&
                      calls.allocated - calls.released == base,
                  "growth faults: the linked chunks go back again");
        }

        // The OS refuses the third chunk: two are linked, none lost.
        calls.refuse_after = calls.allocated + 2;
        check(grow(tier, ~0ULL) == 32 * kRecord && tier.pinned_slots() == 48 && tier.growable_bytes() == 16 * kRecord,
              "growth faults: a refusal after two chunks links them");
        calls.refuse_after = -1;
        check(grow(tier, ~0ULL) == 16 * kRecord && tier.pinned_slots() == 64 && tier.growable_bytes() == 0,
              "growth faults: the next growth takes the last chunk");
        host.check();
    }
    check(calls.released == calls.allocated, "growth faults: every chunk allocated is released once");
}

// A RAM resize of the unpinned records: the pinned chunks cannot go (chunk 0 holds min_slots, chunk 1 the bounce
// slots), so shrink gives back the lowest-ranked held keys' records (their pages decommitted), and growth commits them
// again and refills them with the best-ranked keys without a host copy.
void test_resize_unpinned(const ExpertStore& store) {
    {
        int chunks = 0;
        HostExpertTier tier(store, refusing_options(chunks));
        const auto before = tier.unpinned_committed();
        infernix::testing::refuse_next_decommit();
        check(shrink(tier, 2 * kRecord) == 0 && tier.unpinned_committed() == before && tier.growable_bytes() == 0,
              "discard refusal leaves records backed without growth credit");
        infernix::testing::refuse_host_worker_posts(1);
        check(shrink(tier, 2 * kRecord) == 2 * kRecord && tier.unpinned_committed() == before - 2 &&
              tier.growable_bytes() == 2 * kRecord, "retry refused records even when the worker queue refuses a job");
    }
    {
        int chunks = 0;
        HostExpertTier tier(store, refusing_options(chunks));
        std::vector<std::uint32_t> ranked(kKeys);
        for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
        check(tier.prefill(ranked) == 14 && tier.fill_unpinned(ranked, {}) == 46, "fill before partial refusal");
        const std::vector<std::uint32_t> hot{58};
        tier.record_uses(0, hot, 100.0);
        // Retire records 57 and 59 in two ranges. Only the latter succeeds.
        infernix::testing::refuse_next_decommit();
        check(shrink(tier, 2 * kRecord) == kRecord && tier.unpinned_committed() == 45 &&
              tier.growable_bytes() == kRecord && matches(tier.unpinned_record(58), 58),
              "a partial release keeps the backed range and reports the other");
        check(shrink(tier, kRecord) == kRecord && tier.unpinned_committed() == 44 &&
              grow(tier, 2 * kRecord) == 2 * kRecord && tier.unpinned_committed() == 46,
              "retry and regrow the two ranges exactly once");
    }
    int chunks = 0;
    HostExpertTier tier(store, refusing_options(chunks));
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    check(tier.prefill(ranked) == 14 && tier.fill_unpinned(ranked, {}) == 46, "unpinned resize: keys 14-59 are held");
    check(tier.shrinkable_bytes() == 46 * kRecord, "unpinned resize: only the unpinned records can go");
    // Key 59 (the last filled) is the best ranked; the lowest are then 58, 57, 56, 55 and 54.
    {
        const std::vector<std::uint32_t> hot{59};
        tier.record_uses(0, hot, 100.0);
    }
    std::vector<std::uint32_t> dirty;
    tier.take_dirty(dirty);
    dirty.clear();
    const std::uint8_t* gone = tier.unpinned_record(54);
#ifdef _WIN32
    SIZE_T minimum_before = 0, maximum = 0;
    DWORD flags = 0;
    (void)::GetProcessWorkingSetSizeEx(::GetCurrentProcess(), &minimum_before, &maximum, &flags);
#endif
    check(shrink(tier, 5 * kRecord) == 5 * kRecord, "unpinned resize: five records given back");
    bool released = true;
    for (std::uint32_t k = 54; k < 59; ++k) {
        released = released && tier.unpinned_record(k) == nullptr && tier.host_record(k) == nullptr && !tier.controller().held(k);
    }
    check(released && matches(tier.unpinned_record(59), 59) && matches(tier.unpinned_record(53), 53),
          "unpinned resize: the lowest-ranked held keys' records go");
    tier.take_dirty(dirty);
    std::sort(dirty.begin(), dirty.end());
    check(dirty == std::vector<std::uint32_t>{54, 55, 56, 57, 58}, "unpinned resize: their keys are dirty");
    check(tier.growable_bytes() == 5 * kRecord && tier.shrinkable_bytes() == 41 * kRecord, "unpinned resize: the room follows");
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION info{};
    check(::VirtualQuery(gone, &info, sizeof(info)) != 0 && info.State == MEM_RESERVE, "unpinned resize: the pages are decommitted");
    if (tier.unpinned_lock_failure().empty()) {
        SIZE_T minimum_after = 0;
        (void)::GetProcessWorkingSetSizeEx(::GetCurrentProcess(), &minimum_after, &maximum, &flags);
        check(minimum_before - minimum_after == 5 * kRecord, "unpinned resize: the minimum working set is lowered");
    }
#endif
    tier.controller().check();
    // An unheld key is read from the artifact.
    tier.begin_round(32);
    std::vector<std::uint32_t> statuses;
    std::vector<bool> valid;
    (void)serve(tier, {56}, statuses, valid);
    check(valid[0] && tier.unpinned_record(56) == nullptr, "unpinned resize: an unheld key is read from the artifact");
    tier.end_round();
    // Growth: the best-ranked keys without a host copy (100-104) fill the committed records.
    {
        const std::vector<std::uint32_t> wanted{100, 101, 102, 103, 104};
        tier.record_uses(0, wanted, 50.0);
    }
    check(grow(tier, 5 * kRecord) == 5 * kRecord && tier.growable_bytes() == 0, "unpinned resize: the records are committed again");
    bool refilled = true;
    for (std::uint32_t k = 100; k < 105; ++k) {
        refilled = refilled && matches(tier.unpinned_record(k), k) && tier.controller().held(k) && tier.record(k) == nullptr;
    }
    check(refilled, "unpinned resize: growth refills them with the best-ranked keys");
#ifdef _WIN32
    check(::VirtualQuery(gone, &info, sizeof(info)) != 0 && info.State == MEM_COMMIT, "unpinned resize: the pages are committed again");
#endif
    tier.controller().check();
}

// Record fills while rounds run: a growth linked between rounds (not filled from the artifact, as under load) leaves
// free unpinned records; a round's demand landings that no slot admits (every resident slot holds a better-ranked
// key) are copied into them on the copy threads, the best-ranked first and at most a sixteenth of the ring per
// boundary (at least one), and the boundary after holds each key in its record, with the file's bytes.
void test_record_fills(const ExpertStore& store) {
    int chunks = 0;
    HostExpertTier tier(store, refusing_options(chunks));
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    check(tier.prefill(ranked) == 14 && tier.fill_unpinned(ranked, {}) == 46, "record fills: slots hold 0-13, records 14-59");
    {
        std::vector<std::uint32_t> residents;
        for (std::uint32_t k = 0; k < 14; ++k) { residents.push_back(k); }
        tier.record_uses(0, residents, 100.0); // no landing below outranks them
    }
    check(shrink(tier, 3 * kRecord) == 3 * kRecord, "record fills: three records given back");
    check(tier.begin_growth(3 * kRecord, ram_worker()) == 3 * kRecord, "record fills: a growth of the three records");
    while (!tier.growth_landed()) { std::this_thread::yield(); }
    check(tier.link_growth() == 3 * kRecord && tier.room_unfilled(), "record fills: linked, not filled");
    const std::vector<std::uint32_t> wanted{100, 101, 102, 103, 104};
    const auto round = [&](const std::vector<std::uint32_t>& keys) {
        tier.begin_round(32);
        std::vector<std::uint32_t> statuses;
        std::vector<bool> valid;
        (void)serve(tier, keys, statuses, valid);
        bool all = true;
        for (std::size_t i = 0; i < keys.size(); ++i) { all = all && valid[i] && statuses[i] == 0; }
        check(all, "record fills: the round's demands land");
        tier.end_round();
    };
    round(wanted);
    {
        const std::vector<std::uint32_t> warm{103};
        tier.record_uses(0, wanted, 1.0);
        tier.record_uses(0, warm, 5.0); // 103 ranks first among them, below every resident
    }
    // The boundary admits nothing and starts one fill (a ring of 8: a sixteenth rounds up to one), key 103's; the next
    // boundary holds it (and starts the next fill, of a key the round before read).
    round({100, 101});
    check(tier.unpinned_record(103) == nullptr, "record fills: a fill is held only at a later boundary");
    // A boundary never waits for a fill's copy: it is held at the first boundary after the copy finished, at the
    // latest at the eighth (which waits).
    const auto boundaries_until = [&](const auto& done) {
        for (int i = 0; i < 8 && !done(); ++i) {
            tier.begin_round(32);
            tier.end_round();
        }
    };
    boundaries_until([&] { return tier.unpinned_record(103) != nullptr; });
    check(tier.unpinned_record(103) != nullptr && matches(tier.unpinned_record(103), 103) &&
              tier.controller().held(103) && tier.record(103) == nullptr && tier.stats().record_fills == 1,
          "record fills: the best-ranked landing is held in a free record at the next boundary");
    check(tier.unpinned_record(104) == nullptr && tier.unpinned_record(102) == nullptr,
          "record fills: one per boundary with this ring");
    // Later rounds fill the rest of the free records from what they read, and then nothing more.
    for (int i = 0; i < 8 && tier.stats().record_fills < 3; ++i) {
        round(wanted);
        tier.begin_round(32); // an empty round: its boundary settles a finished fill or starts one from what was read
        tier.end_round();
    }
    std::uint32_t held = 0;
    bool exact         = true;
    for (const std::uint32_t k : wanted) {
        if (tier.unpinned_record(k) == nullptr) { continue; }
        ++held;
        exact = exact && matches(tier.unpinned_record(k), k) && tier.controller().held(k);
    }
    check(held == 3 && exact && tier.stats().record_fills == 3, "record fills: the three free records hold demanded keys");
    tier.controller().check();
}

// A fill is all or nothing: one unreadable record (key kKeys - 1) fails it, and every key the call placed goes back
// (no host copy, not held, the free slots and records as before, the keys dirty), so no key is left over bytes that
// were never read; the failure does not stand against the next fill.
void test_failed_fill(const ExpertStore& store) {
    const auto threw = [](const auto& fill) {
        try {
            (void)fill();
        } catch (const std::runtime_error&) { return true; }
        return false;
    };
    {
        HostExpertTier tier(store, options());
        auto& host = tier.controller();
        const std::vector<std::uint32_t> good{10, 11, 12}, bad{0, 1, 2, kKeys - 1, 3};
        check(tier.prefill(good) == 3, "failed fill: a first fill lands");
        std::vector<std::uint32_t> dirty;
        tier.take_dirty(dirty);
        check(threw([&] { return tier.prefill(bad); }), "failed fill: a fill with an unreadable record throws");
        bool gone = true;
        for (const std::uint32_t k : bad) { gone = gone && tier.record(k) == nullptr && !host.host_copy(k) && !host.held(k); }
        check(gone, "failed fill: none of its keys keeps a host copy");
        check(matches(tier.record(10), 10) && matches(tier.record(11), 11) && matches(tier.record(12), 12),
              "failed fill: an earlier fill's keys keep theirs");
        check(host.resident_count() == 3 && host.free_resident(0) == 47 && tier.stats().fills_undone == 1,
              "failed fill: the slots are free again");
        dirty.clear();
        tier.take_dirty(dirty);
        std::sort(dirty.begin(), dirty.end());
        check(dirty == std::vector<std::uint32_t>{0, 1, 2, 3, kKeys - 1}, "failed fill: its keys are dirty");
        host.check();
        const std::vector<std::uint32_t> next{0, 1, 2, 3};
        std::uint32_t filled = 0;
        check(!threw([&] { return filled = tier.prefill(next); }) && filled == 4,
              "failed fill: the next fill of readable records succeeds");
        bool exact = true;
        for (const std::uint32_t k : next) { exact = exact && matches(tier.record(k), k); }
        check(exact && tier.stats().fills_undone == 1, "failed fill: and its records equal the file bytes");
        // The shadows' fill likewise.
        check(threw([&] { return tier.prefill_shadows(std::vector<std::uint32_t>{20, kKeys - 1}); }) &&
                  tier.record(20) == nullptr && host.shadow_count() == 0 && host.resident_count() == 7,
              "failed fill: a failed shadow fill leaves no shadow");
        host.check();
    }
    {
        // Unpinned records: the keys are not held and the records are free again, the lowest first.
        int chunks = 0;
        HostExpertTier tier(store, refusing_options(chunks));
        auto& host = tier.controller();
        std::vector<std::uint32_t> ranked(kKeys);
        for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
        check(tier.prefill(ranked) == 14, "failed fill: the slots fill");
        const std::vector<std::uint32_t> bad{14, 15, kKeys - 1, 16};
        check(threw([&] { return tier.fill_unpinned(bad, {}); }), "failed fill: an unpinned fill with an unreadable record throws");
        bool gone = true;
        for (const std::uint32_t k : bad) { gone = gone && tier.unpinned_record(k) == nullptr && !host.held(k); }
        check(gone && host.held_count() == 0 && tier.unpinned_held() == 0, "failed fill: none of its keys is held");
        host.check();
        std::uint32_t filled = 0;
        check(!threw([&] { return filled = tier.fill_unpinned(ranked, [](std::uint32_t key) { return key == kKeys - 1; }); }) &&
                  filled == 46,
              "failed fill: the next unpinned fill takes every record");
        bool exact = true;
        for (std::uint32_t k = 14; k < 60; ++k) { exact = exact && matches(tier.unpinned_record(k), k); }
        check(exact, "failed fill: and the records equal the file bytes");
        host.check();
    }
}

// A fill's read that times out (a slow or stalled drive: here the queue's first eight issues, the four scatter runs
// and their retries, never complete) is read again record by record instead of failing the start.
void test_fill_timeout(const ExpertStore& store) {
    auto o                   = options();
    o.io.timeout             = std::chrono::milliseconds(250);
    o.io_faults.stall_read   = 1;
    o.io_faults.stall_count  = 8;
    HostExpertTier tier(store, o);
    std::vector<std::uint32_t> ranked(50);
    for (std::uint32_t k = 0; k < 50; ++k) { ranked[k] = k; }
    std::uint32_t filled = 0;
    bool threw           = false;
    try {
        filled = tier.prefill(ranked);
    } catch (const std::runtime_error&) { threw = true; }
    bool exact = !threw;
    for (std::uint32_t k = 0; k < 50 && exact; ++k) { exact = matches(tier.record(k), k); }
    check(!threw && filled == 50 && exact, "fill timeout: a fill whose runs timed out lands record by record");
    check(tier.stats().fill_retries == 50 && tier.stats().fills_undone == 0, "fill timeout: every record of the runs was read again");
    tier.controller().check();
}

// The read agent's single reads at their edges. A fill read of a record of its own (keys 0, 2 and 4 do not follow each
// other, and the straddling record has two segments: five reads) that times out is read again, each segment once: its
// first read and the queue's own retry stalled (ten issues), the fill lands; with the agent's reads stalled too (twenty
// issues), a segment is not read a third time and the fill fails. A stream read and a refill of an unreadable record
// fail on their own (the next ones land).
void test_agent_read_edges(const ExpertStore& store) {
    const std::vector<std::uint32_t> singles{0, 2, 4, kStraddle};
    for (const std::uint32_t stalled : {10U, 20U}) {
        auto o                  = options();
        o.io.timeout            = std::chrono::milliseconds(250);
        o.io_faults.stall_read  = 1;
        o.io_faults.stall_count = stalled;
        HostExpertTier tier(store, o);
        std::uint32_t filled = 0;
        bool threw           = false;
        try {
            filled = tier.prefill(singles);
        } catch (const std::runtime_error&) { threw = true; }
        if (stalled == 10) {
            bool exact = !threw;
            for (const std::uint32_t k : singles) { exact = exact && matches(tier.record(k), k); }
            check(!threw && filled == 4 && exact, "single fill timeout: every record lands, read again");
            check(tier.stats().fill_retries == 5 && tier.stats().fills_undone == 0,
                  "single fill timeout: each segment (the straddler's two) was read again once");
        } else {
            check(threw && tier.stats().fills_undone == 1, "single fill timeout: a segment timing out again fails the fill");
            // The next fill (no read stalls now) lands, and its statistics count the failed fill's five reads again:
            // none was read a third time.
            const std::vector<std::uint32_t> next{10, 11, 12};
            check(tier.prefill(next) == 3 && matches(tier.record(10), 10) && matches(tier.record(12), 12) &&
                      tier.stats().fill_retries == 5,
                  "single fill timeout: no segment is read a third time, and the next fill lands");
        }
        tier.controller().check();
    }
    {
        auto o   = options();
        o.stream = 4;
        HostExpertTier tier(store, o);
        std::vector<std::uint32_t> ranked(kKeys);
        for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
        check(tier.prefill(ranked) == 50 && tier.lend_stream(4) == 4, "stream edges: four stream slots");
        const std::int32_t bad = tier.stream_read(kKeys - 1);
        check(bad >= 0 && tier.stream_wait(bad) == nullptr, "stream edges: an unreadable record's stream read fails");
        tier.stream_release(bad);
        // Neighbours in file B: read as one scatter run when the agent takes them together, which depends on when it
        // wakes; the batch is read again (up to 50 times) until one did, every record checked each time.
        // The statistics are the agent's counts as the last boundary read them.
        const auto boundary = [&] {
            tier.begin_round(32);
            tier.end_round();
        };
        const std::uint32_t keys[] = {61, 62, 63, 64};
        // RX-972: the failed read above is counted as a failure, not as a record read (its bytes never landed).
        std::uint64_t reads = 0, tries = 0;
        bool all = true, ran = false;
        while (!ran && tries < 50) {
            boundary();
            const std::uint64_t runs = tier.stats().run_reads;
            std::int32_t slots[4];
            for (int i = 0; i < 4; ++i) { slots[i] = tier.stream_read(keys[i]); }
            for (int i = 0; i < 4; ++i) { all = all && slots[i] >= 0 && matches(tier.stream_wait(slots[i]), keys[i]); }
            for (const std::int32_t s : slots) { tier.stream_release(s); }
            reads += 4;
            ++tries;
            boundary(); // a run is counted when it is issued, before its records land
            ran = tier.stats().run_reads > runs;
        }
        // A read's state is published before the agent counts it: boundaries until the count catches up (2 s at most).
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while ((tier.stats().stream_reads != reads || tier.stats().stream_failures != 1) &&
               std::chrono::steady_clock::now() < until) {
            boundary();
        }
        check(all && tier.stats().stream_reads == reads, "stream edges: the next stream reads land");
        check(tier.stats().stream_failures == 1, "stream edges: the failed stream read is counted as a failure only");
        std::cout << "stream edges: four neighbouring stream reads " << (ran ? "took a scatter run" : "never took a scatter run")
                  << " after " << tries << " batch(es)\n";
        tier.return_stream();
        tier.controller().check();
    }
    {
        HostExpertTier tier(store, options());
        auto& host = tier.controller();
        {
            const std::vector<std::uint32_t> hot{kKeys - 1, 60};
            tier.record_uses(1, hot, 1000.0);
        }
        std::uint32_t target = 0;
        check(host.vram_evicted(kKeys - 1, true, target) == expert_cache::VramEviction::kDemote, "refill edges: a demotion");
        const std::uint32_t id = tier.refill(kKeys - 1, target);
        check(id != HostExpertTier::kNoRefill, "refill edges: its refill is queued");
        while (tier.refill_state(id) == 0) { std::this_thread::yield(); }
        check(tier.refill_state(id) == 2, "refill edges: an unreadable record's refill fails");
        tier.refill_release(id);
        host.demotion_failed(kKeys - 1, target);
        check(tier.record(kKeys - 1) == nullptr, "refill edges: the failed refill's key keeps no host copy");
        std::uint32_t next = 0;
        check(host.vram_evicted(60, true, next) == expert_cache::VramEviction::kDemote, "refill edges: a second demotion");
        const std::uint32_t again = tier.refill(60, next);
        check(again != HostExpertTier::kNoRefill, "refill edges: the next refill is queued");
        while (tier.refill_state(again) == 0) { std::this_thread::yield(); }
        check(tier.refill_state(again) == 1, "refill edges: the next refill lands");
        tier.refill_release(again);
        host.demotion_completed(60, next, false);
        check(matches(tier.record(60), 60), "refill edges: the refilled record is in RAM");
        host.check();
    }
}

// RX-1227: a stream scatter run whose one read stalls (the queue's first issue and its retry never complete: the run
// times out) is read again record by record instead of failing every record of the run. Whether the first issue is a
// run depends on when the agent wakes (the four reads are queued one by one), so fresh tiers are tried until one took
// its first issue as a run; the records of that run must all land, read again.
void test_stream_run_split(const ExpertStore& store) {
    const std::uint32_t keys[] = {61, 62, 63, 64}; // neighbours in file B
    bool split = false;
    int attempts = 0;
    for (; attempts < 40 && !split; ++attempts) {
        auto o                  = options();
        o.stream                = 4;
        o.io.timeout            = std::chrono::milliseconds(250);
        o.io_faults.stall_read  = 1;
        o.io_faults.stall_count = 2; // the first issue and the queue's own retry of it
        HostExpertTier tier(store, o);
        if (tier.lend_stream(4) != 4) { continue; }
        std::int32_t slots[4];
        for (int i = 0; i < 4; ++i) { slots[i] = tier.stream_read(keys[i]); }
        bool landed = true;
        for (int i = 0; i < 4; ++i) { landed = landed && slots[i] >= 0 && matches(tier.stream_wait(slots[i]), keys[i]); }
        for (const std::int32_t s : slots) { tier.stream_release(s); }
        // The statistics are the agent's counts as the last boundary read them.
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (tier.stats().stream_reads + tier.stats().stream_failures < 4 && std::chrono::steady_clock::now() < until) {
            tier.begin_round(32);
            tier.end_round();
        }
        // Only the one stalled issue can fail on its own: a stalled run's records must not fail together.
        check(tier.stats().stream_failures <= 1, "run split: a timed-out run failed its records together");
        if (tier.stats().run_splits == 0) { continue; } // the stalled issue was a single read: nothing to split
        split = true;
        check(landed, "run split: every record of the timed-out run lands, read again");
        check(tier.stats().run_splits >= 2 && tier.stats().run_splits <= tier.stats().run_records &&
                  tier.stats().stream_failures == 0 && tier.stats().stream_reads == 4,
              "run split: the records of the run were read once more, none failed");
        tier.return_stream();
        tier.controller().check();
    }
    std::cout << "run split: " << (split ? "a stalled scatter run was split" : "no first issue was a scatter run") << " after "
              << attempts << " tier(s)\n";
}

// The idle refill in pieces: a growth's room is filled at most max_bytes a call, best-ranked first, and stays
// unfilled until the last piece.
void test_fill_room_pieces(const ExpertStore& store) {
    int chunks = 0;
    HostExpertTier tier(store, refusing_options(chunks));
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    check(tier.prefill(ranked) == 14 && tier.fill_unpinned(ranked, {}) == 46, "fill pieces: slots hold 0-13, records 14-59");
    check(shrink(tier, 5 * kRecord) == 5 * kRecord, "fill pieces: five records given back");
    {
        const std::vector<std::uint32_t> first{100, 101}, then{102, 103}, last{104};
        tier.record_uses(0, first, 90.0);
        tier.record_uses(0, then, 60.0);
        tier.record_uses(0, last, 30.0);
    }
    check(tier.begin_growth(5 * kRecord, ram_worker()) == 5 * kRecord, "fill pieces: a growth of the five records");
    while (!tier.growth_landed()) { std::this_thread::yield(); }
    check(tier.link_growth() == 5 * kRecord && tier.room_unfilled(), "fill pieces: linked, not filled");
    check(tier.fill_room({}, 2 * kRecord) == 2 && tier.room_unfilled() && matches(tier.unpinned_record(100), 100) &&
              matches(tier.unpinned_record(101), 101) && tier.unpinned_record(102) == nullptr,
          "fill pieces: the first call reads the two best-ranked keys only");
    check(tier.fill_room({}, 2 * kRecord) == 2 && tier.room_unfilled() && matches(tier.unpinned_record(103), 103) &&
              tier.unpinned_record(104) == nullptr,
          "fill pieces: the second the next two");
    check(tier.fill_room({}, 2 * kRecord) == 1 && !tier.room_unfilled() && matches(tier.unpinned_record(104), 104),
          "fill pieces: the last piece ends the fill");
    check(tier.fill_room({}, 2 * kRecord) == 0, "fill pieces: a filled room takes nothing");
    tier.controller().check();
}

// A RAM shrink never takes the unpinned record of a key a VRAM promotion still needs (queued for a frame, or its
// copy not yet published): the promotion reads the record, which no slot pin stands for. The key keeps its record
// and its hold, the shrink takes the next ones, and once the promotion is done the record may go.
void test_resize_queued_record(const ExpertStore& store) {
    int chunks = 0;
    HostExpertTier tier(store, refusing_options(chunks));
    auto& host = tier.controller();
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    check(tier.prefill(ranked) == 14 && tier.fill_unpinned(ranked, {}) == 46, "queued record: keys 14-59 are held");
    {
        const std::vector<std::uint32_t> hot{59};
        tier.record_uses(0, hot, 100.0); // the lowest ranked are then 58, 57, 56, 55, 54 and 53
    }
    host.queued(58); // the VRAM policy admitted it; it waits for a frame
    check(shrink(tier, 5 * kRecord) == 5 * kRecord, "queued record: five records given back");
    check(host.held(58) && matches(tier.unpinned_record(58), 58) && matches(tier.host_record(58), 58),
          "queued record: the queued key keeps its record");
    bool released = true;
    for (std::uint32_t k = 53; k < 58; ++k) { released = released && tier.unpinned_record(k) == nullptr && !host.held(k); }
    check(released && matches(tier.unpinned_record(52), 52), "queued record: the next lowest-ranked go instead");
    // The promotion's copy reads the record (a bounce slot takes it), then completes.
    host.promotion_issued(58);
    check(shrink(tier, kRecord) == kRecord && host.held(58), "queued record: nor while its promotion's copy is in flight");
    const std::vector<std::pair<std::uint8_t*, const std::uint8_t*>> bounce{{tier.bounce_slot(0), tier.unpinned_record(58)}};
    tier.copy_records(bounce);
    check(matches(tier.bounce_slot(0), 58), "queued record: the promotion reads the record's bytes");
    host.promotion_completed(58, true);
    check(shrink(tier, kRecord) == kRecord && !host.held(58) && tier.unpinned_record(58) == nullptr,
          "queued record: once the promotion completed the record may go");
    host.check();
}

// The read agent stops with a refill in flight (its read issued and stalled): the refill fails, so a demotion
// waiting for it ends its wait, and nothing more is refilled or given back.
void test_agent_stop(const ExpertStore& store) {
    auto o                  = options();
    o.io.timeout            = std::chrono::seconds(30);
    o.io_faults.stall_read  = 1; // the refill's read and its retry never complete
    o.io_faults.stall_count = 2;
    HostExpertTier tier(store, o);
    auto& host = tier.controller();
    {
        const std::vector<std::uint32_t> hot{60, 61};
        tier.record_uses(1, hot, 1000.0);
    }
    std::uint32_t target = 0;
    check(host.vram_evicted(60, true, target) == expert_cache::VramEviction::kDemote, "agent stop: a demotion");
    const std::uint32_t id = tier.refill(60, target);
    check(id != HostExpertTier::kNoRefill, "agent stop: its refill is queued");
    std::this_thread::sleep_for(std::chrono::milliseconds(200)); // the agent has taken the refill and issued its read
    check(tier.refill_state(id) == 0, "agent stop: the refill is in flight");
    tier.stop_agent_for_test("stopped by the test");
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (tier.failure().empty() && std::chrono::steady_clock::now() < until) { std::this_thread::yield(); }
    check(tier.failure() == "stopped by the test", "agent stop: the tier reports why its agent stopped");
    check(tier.refill_state(id) == 2, "agent stop: the refill in flight fails, so nothing waits for it");
    tier.refill_release(id);
    host.demotion_failed(60, target);
    std::uint32_t other = 0;
    check(host.vram_evicted(61, true, other) == expert_cache::VramEviction::kDemote &&
              tier.refill(61, other) == HostExpertTier::kNoRefill,
          "agent stop: a stopped agent takes no refill");
    host.demotion_failed(61, other);
    check(shrink(tier, ~0ULL) == 0, "agent stop: nothing is given back with reads unaccounted for");
    bool threw = false;
    try {
        (void)tier.prefill(std::vector<std::uint32_t>{0, 1});
    } catch (const std::runtime_error&) { threw = true; }
    check(threw && tier.record(0) == nullptr && tier.record(1) == nullptr && host.resident_count() == 0,
          "agent stop: a fill throws and leaves no key placed");
    host.check();
}

// The startup's slot pool (HostExpertTier::fill_pool, QK-06): the chunks are page-locked on a worker and the fill
// order's first keys read into their resident slots, so the tier built next takes exactly those chunks and keeps the
// records unread; every record equals the file's bytes, the straddling one (two segments) included. A refusal partway
// leaves the tier to page-lock the rest (and read their keys); a failed read leaves its slot to the tier's fill.
void test_fill_pool(const ExpertStore& store) {
    using infernix::runtime::expert_offload::HostSlotPool;
    struct Calls {
        int allocated = 0, released = 0, refuse_after = -1;
    } calls;
    const auto allocate = [&calls](std::size_t bytes) -> void* {
        if (calls.refuse_after >= 0 && calls.allocated >= calls.refuse_after) { return nullptr; }
        ++calls.allocated;
        return ::operator new(bytes, std::align_val_t{4096});
    };
    const auto release = [&calls](void* p) {
        ++calls.released;
        ::operator delete(p, std::align_val_t{4096});
    };
    const auto pooled = [&](const std::shared_ptr<HostSlotPool>& pool) {
        auto o          = options();
        o.allocate      = allocate;
        o.release       = release;
        o.pool          = pool;
        o.pool_identity = "A";
        return o;
    };
    // The fill order puts the straddling key first.
    std::vector<std::uint32_t> ranked{kStraddle};
    for (std::uint32_t k = 0; k < kKeys; ++k) {
        if (k != kStraddle) { ranked.push_back(k); }
    }
    const auto all_match = [&](const HostExpertTier& tier, std::size_t count) {
        bool ok = true;
        for (std::size_t i = 0; i < count; ++i) { ok = ok && matches(tier.record(ranked[i]), ranked[i]); }
        return ok;
    };
    {
        auto pool       = std::make_shared<HostSlotPool>(release);
        const auto fill = HostExpertTier::fill_pool(store, pooled(nullptr), ranked, *pool, "A");
        check(fill.chunks == 4 && fill.records == 50 && fill.failed == 0 && fill.bytes == 64 * kRecord && calls.allocated == 4 &&
                  pool->idle_chunks() == 4 && pool->read_rate(HostExpertTier::read_rate_key("A", store), 1).has_value(),
              "fill_pool: four chunks page-locked, the 50 resident slots read, the read rate noted");
        {
            HostExpertTier tier(store, pooled(pool));
            check(calls.allocated == 4 && pool->idle_chunks() == 0, "fill_pool: the tier takes the four chunks");
            const std::uint32_t placed = tier.prefill(ranked);
            check(placed == 50 && tier.stats().kept == 50 && tier.stats().prefill_reads == 0 && all_match(tier, 50),
                  "fill_pool: the tier keeps all 50 records unread, each equal to the file's bytes (placed " +
                      std::to_string(placed) + ", kept " + std::to_string(tier.stats().kept) + ", read " +
                      std::to_string(tier.stats().prefill_reads) + ")");
            check(tier.record(ranked[50]) == nullptr, "fill_pool: the 51st key is SSD-only, as without the pool");
            tier.controller().check();
        }
        pool.reset();
        check(calls.released == calls.allocated, "fill_pool: every chunk is released once");
    }
    {
        // The OS refuses the third chunk: two chunks go to the pool; the tier asks for the others itself.
        calls                 = Calls{};
        calls.refuse_after    = 2;
        auto pool             = std::make_shared<HostSlotPool>(release);
        const auto fill       = HostExpertTier::fill_pool(store, pooled(nullptr), ranked, *pool, "A");
        // Slots 0-31: the ring (8), the prefetch list (2) and the demotion list (4), then 18 resident slots.
        check(fill.chunks == 2 && fill.records == 18, "fill_pool refused: two chunks, their 18 resident slots read");
        calls.refuse_after = -1;
        HostExpertTier tier(store, pooled(pool));
        check(calls.allocated == 4 && tier.prefill(ranked) == 50 && tier.stats().kept == 18 && tier.stats().prefill_reads == 32 &&
                  all_match(tier, 50),
              "fill_pool refused: the tier page-locks two chunks, keeps 18 records and reads 32");
        tier.controller().check();
    }
    {
        // The refusal persists (the OS page-locks three chunks at most) and one chunk is kept back for later pins
        // (pin_reserve): the tier built on the pre-filled pool ends as one built without it, with the same refused
        // slots, unpinned records, pinned slots and keys in RAM, every record equal to the file's bytes.
        struct End {
            std::uint32_t refused = 0, unpinned = 0, pinned = 0, filled = 0, unpinned_filled = 0;
            std::vector<std::uint8_t> held;
            bool exact = true;
        };
        const auto build = [&](bool prefill) {
            calls              = Calls{};
            calls.refuse_after = 3;
            auto pool          = std::make_shared<HostSlotPool>(release);
            auto o             = pooled(prefill ? pool : nullptr);
            o.pin_reserve      = kRecord; // at least one chunk goes back
            o.bounce           = 4;       // the refused slots' promotions bounce through these (the tier then needs 19)
            if (prefill) {
                auto fill = o;
                fill.pool = nullptr;
                (void)HostExpertTier::fill_pool(store, fill, ranked, *pool, "A");
            }
            End end;
            {
                HostExpertTier tier(store, o);
                end.refused         = tier.refused_slots();
                end.unpinned        = tier.unpinned_records();
                end.pinned          = tier.pinned_slots();
                end.filled          = tier.prefill(ranked);
                end.unpinned_filled = tier.fill_unpinned(ranked, {});
                for (const std::uint32_t k : ranked) {
                    const std::uint8_t* record = tier.record(k);
                    end.held.push_back(record != nullptr ? 1 : 0);
                    if (record != nullptr) { end.exact = end.exact && matches(record, k); }
                }
                tier.controller().check();
            }
            o.pool.reset(); // the tier gave its chunks back to the pool, which frees them as it ends
            pool.reset();
            if (calls.released != calls.allocated) {
                std::printf("  fill_pool persistent refusal (%s): %d allocated, %d released\n", prefill ? "pool" : "plain",
                            calls.allocated, calls.released);
                end.exact = false;
            }
            return end;
        };
        const End plain = build(false), filled = build(true);
        check(plain.refused == 32 && plain.pinned == 32, "fill_pool persistent refusal: without the pool, 32 slots kept, 32 refused");
        check(filled.refused == plain.refused && filled.unpinned == plain.unpinned && filled.pinned == plain.pinned &&
                  filled.filled == plain.filled && filled.unpinned_filled == plain.unpinned_filled && filled.held == plain.held &&
                  filled.exact && plain.exact,
              "fill_pool persistent refusal: the tier on the pre-filled pool ends as the tier without it (refused " +
                  std::to_string(filled.refused) + "/" + std::to_string(plain.refused) + ", unpinned " +
                  std::to_string(filled.unpinned) + "/" + std::to_string(plain.unpinned) + ", filled " +
                  std::to_string(filled.filled) + "/" + std::to_string(plain.filled) + ", unpinned filled " +
                  std::to_string(filled.unpinned_filled) + "/" + std::to_string(plain.unpinned_filled) + ", held equal " +
                  std::to_string(filled.held == plain.held) + ", exact " + std::to_string(filled.exact) + "/" +
                  std::to_string(plain.exact) + ")");
    }
    {
        // A read fails (the last key's record lies past the end of its file): its slot is left unheld. The tier's fill
        // (of an order without that key) keeps the other 49 records and reads its next key into the free slot.
        calls     = Calls{};
        auto pool = std::make_shared<HostSlotPool>(release);
        std::vector<std::uint32_t> with_bad{ranked[0], kKeys - 1};
        with_bad.insert(with_bad.end(), ranked.begin() + 1, ranked.end() - 1);
        const auto fill = HostExpertTier::fill_pool(store, pooled(nullptr), with_bad, *pool, "A");
        check(fill.failed == 1 && fill.records == 49, "fill_pool: a failed read is counted and its slot left unheld");
        HostExpertTier tier(store, pooled(pool));
        check(tier.prefill(ranked) == 50 && tier.stats().kept == 49 && tier.stats().prefill_reads == 1 && all_match(tier, 50) &&
                  tier.record(kKeys - 1) == nullptr,
              "fill_pool: the tier keeps the 49 and reads its next key into the slot whose read failed");
    }
}

// RX-1388: under a finite page-lock budget, a tier whose chunk size differs from the idle chunks the host's pool holds
// (an earlier warm start's other shape) is admitted: the refusal frees the idle chunks and asks again. The budget is
// exactly one tier's footprint, so only freeing them lets the second tier's chunks in.
void test_pool_refusal_frees_incompatible_chunks(const ExpertStore& store) {
    std::map<void*, std::size_t> live;
    std::size_t live_bytes = 0, cap = ~std::size_t{0};
    const auto allocate = [&](std::size_t bytes) -> void* {
        if (live_bytes + bytes > cap) { return nullptr; }
        void* p = ::operator new(bytes, std::align_val_t{4096});
        live[p] = bytes;
        live_bytes += bytes;
        return p;
    };
    const auto release = [&](void* p) {
        live_bytes -= live.at(p);
        live.erase(p);
        ::operator delete(p, std::align_val_t{4096});
    };
    auto pool = std::make_shared<infernix::runtime::expert_offload::HostSlotPool>(release);
    const auto pooled = [&](std::uint32_t slots_per_chunk) {
        auto o            = options();
        o.slots_per_chunk = slots_per_chunk;
        o.allocate        = allocate;
        o.release         = release;
        o.pool            = pool;
        o.pool_identity   = "A";
        return o;
    };
    { HostExpertTier first(store, pooled(16)); }
    check(pool->idle_chunks() == 4 && live_bytes == 64 * kRecord, "pool refusal: the first tier's four chunks are idle");
    cap = live_bytes; // the process may page-lock no more than one tier's worth
    bool built = false;
    try {
        HostExpertTier second(store, pooled(32));
        built = second.pinned_slots() == 64 && pool->idle_chunks() == 0;
    } catch (const std::exception&) {}
    check(built, "pool refusal: a tier of other chunk sizes is admitted once the idle chunks are freed");
    pool.reset();
    check(live_bytes == 0, "pool refusal: nothing stays allocated");
}

// An EngineHost's reused slots (HostSlotPool): tiers one after another take the chunks the last gave back and keep the
// records their slots still hold, reading only the others; every record equals the file's bytes, and the fill places
// the keys a fill without the pool places. Another artifact's chunks are reused as memory only, a chunk of another
// size is not taken, and what a reused chunk held is known only until the first round.
void test_slot_pool(const ExpertStore& store) {
    struct Calls {
        int allocated = 0, released = 0;
    } calls;
    const auto allocate = [&calls](std::size_t bytes) -> void* {
        ++calls.allocated;
        return ::operator new(bytes, std::align_val_t{4096});
    };
    const auto release = [&calls](void* p) {
        ++calls.released;
        ::operator delete(p, std::align_val_t{4096});
    };
    auto pool = std::make_shared<infernix::runtime::expert_offload::HostSlotPool>(release);
    const auto pooled = [&](std::uint32_t ring, std::string identity) {
        auto o          = options();
        o.ring          = ring;
        o.allocate      = allocate;
        o.release       = release;
        o.pool          = pool;
        o.pool_identity = std::move(identity);
        return o;
    };
    std::vector<std::uint32_t> ranked(kKeys);
    for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
    const auto all_match = [&](const HostExpertTier& tier, std::uint32_t first, std::uint32_t last) {
        bool ok = true;
        for (std::uint32_t k = first; k < last; ++k) { ok = ok && matches(tier.record(k), k); }
        return ok;
    };
    {
        // The first tier reads every record and gives four chunks back; a round admits 55, 70 and 90 over three of
        // keys 0-49, so those three leave RAM.
        HostExpertTier tier(store, pooled(8, "A"));
        check(calls.allocated == 4 && tier.prefill(ranked) == 50 && tier.stats().kept == 0 && tier.stats().prefill_reads == 50,
              "pool: the first tier reads its 50 records");
        tier.begin_round(32);
        std::vector<std::uint32_t> statuses;
        std::vector<bool> valid;
        (void)serve(tier, {55, 70, 90}, statuses, valid);
        const std::vector<std::uint32_t> hot{55, 70, 90};
        tier.record_uses(1, hot, 50.0);
        tier.begin_round(32);
        check(tier.stats().admitted == 3, "pool: three landings admitted");
        tier.end_round();
    }
    check(pool->idle_chunks() == 4 && pool->idle_bytes() == 64 * kRecord && calls.released == 0,
          "pool: the tier's chunks are kept, not released");
    {
        // The same layout: the 47 keys of 0-49 still in RAM are kept, the three it lost are read.
        HostExpertTier tier(store, pooled(8, "A"));
        check(calls.allocated == 4 && pool->idle_chunks() == 0, "pool: the second tier takes the kept chunks");
        check(tier.prefill(ranked) == 50 && tier.stats().kept == 47 && tier.stats().prefill_reads == 3,
              "pool: 47 records kept, 3 read");
        check(all_match(tier, 0, 50) && tier.record(55) == nullptr && tier.record(70) == nullptr,
              "pool: the fill holds keys 0-49, each equal to the file's bytes");
        tier.controller().check();
    }
    {
        // A ring of 4 moves the controller's slots: 54 resident slots, keys 0-49 kept where they are, 50-53 read.
        HostExpertTier tier(store, pooled(4, "A"));
        check(tier.prefill(ranked) == 54 && tier.stats().kept == 50 && tier.stats().prefill_reads == 4 && all_match(tier, 0, 54),
              "pool: another layout keeps the records in its resident slots");
        tier.controller().check();
    }
    {
        // The startup fill's passes (2026-11-08: a reused Dense8 host gave other tokens): the first pass reads keys
        // 60-113 over every slot that held one of keys 0-53, the frames take 60 and 61 (their RAM copies become shadows
        // and are released), and the refill places the keys whose records those two slots held before the first pass.
        // Those slots now hold 60's and 61's bytes: the refill reads the keys, it keeps nothing.
        std::vector<const std::uint8_t*> was(kKeys, nullptr);
        {
            HostExpertTier tier(store, pooled(4, "A"));
            check(tier.prefill(ranked) == 54 && tier.stats().kept == 54, "pool passes: the last tier's 54 records kept");
            for (std::uint32_t k = 0; k < 54; ++k) { was[k] = tier.record(k); }
        }
        HostExpertTier tier(store, pooled(4, "A"));
        std::vector<std::uint32_t> others;
        for (std::uint32_t k = 60; k < 114; ++k) { others.push_back(k); }
        check(tier.prefill(others) == 54 && tier.stats().kept == 0 && all_match(tier, 60, 114),
              "pool passes: the first pass reads 54 other keys into every slot");
        std::vector<std::uint32_t> overwritten;
        for (const std::uint32_t k : {60U, 61U}) {
            for (std::uint32_t old = 0; old < 54; ++old) {
                if (was[old] == tier.record(k)) { overwritten.push_back(old); }
            }
        }
        auto& host = tier.controller();
        for (const std::uint32_t k : {60U, 61U}) {
            host.queued(k);
            host.promotion_issued(k);
            host.promotion_completed(k, true);
        }
        // The fill order names the seeds first (as the real order ranks them), then the two overwritten keys.
        const std::vector<std::uint32_t> refill_order{60, 61, overwritten.empty() ? 0U : overwritten[0],
                                                      overwritten.size() < 2 ? 0U : overwritten[1]};
        const auto seeds   = [](std::uint32_t k) { return k == 60 || k == 61; };
        check(overwritten.size() == 2, "pool passes: the two seeds overwrote two of the last tier's records");
        const auto refill  = tier.refill_over_seeds(refill_order, seeds);
        check(refill.released == 2 && refill.refilled == 2 && tier.stats().kept == 0 && tier.stats().prefill_reads == 56 &&
                  matches(tier.record(overwritten[0]), overwritten[0]) && matches(tier.record(overwritten[1]), overwritten[1]),
              "pool passes: the seeds' slots go to the keys whose records the first pass overwrote, read again");
        host.check();
    }
    {
        // Another artifact's records: the chunks are reused as memory, nothing is kept.
        HostExpertTier tier(store, pooled(8, "B"));
        check(calls.allocated == 4 && tier.prefill(ranked) == 50 && tier.stats().kept == 0 && tier.stats().prefill_reads == 50 &&
                  all_match(tier, 0, 50),
              "pool: another identity reads every record into the reused chunks");
    }
    {
        // Identity A again, after B wrote the chunks: nothing of A's is trusted.
        HostExpertTier tier(store, pooled(8, "A"));
        check(tier.prefill(ranked) == 50 && tier.stats().kept == 0 && all_match(tier, 0, 50),
              "pool: a chunk another identity wrote holds none of A's records");
    }
    {
        // The chunks now hold A's records (the last tier's), but a round begins before the fill: what they held is no
        // longer known.
        HostExpertTier tier(store, pooled(8, "A"));
        tier.begin_round(32);
        tier.end_round();
        check(tier.prefill(ranked) == 50 && tier.stats().kept == 0 && tier.stats().prefill_reads == 50 && all_match(tier, 0, 50),
              "pool: after the first round the fill reads everything");
    }
    {
        // Chunks of another size are not taken: the tier allocates its own, and the kept ones stay idle until released.
        auto o            = pooled(8, "A");
        o.slots_per_chunk = 32;
        HostExpertTier tier(store, o);
        check(calls.allocated == 6 && pool->idle_chunks() == 4, "pool: a tier of other chunk sizes allocates its own");
        pool->release_idle();
        check(calls.released == 4 && pool->idle_bytes() == 0, "pool: release_idle frees the idle chunks");
        check(tier.prefill(ranked) == 50 && tier.stats().kept == 0 && all_match(tier, 0, 50), "pool: its fill reads every record");
    }
    pool.reset();
    check(calls.released == calls.allocated, "pool: every chunk allocated is released once");

    test_fill_pool(store);
    test_pool_refusal_frees_incompatible_chunks(store);

    // The CPU team's settled rates: a configuration's latest stands, another configuration has none, and a reading
    // of no rate is not kept.
    infernix::runtime::expert_offload::HostSlotPool rates([](void*) {});
    check(!rates.cpu_rates("a"), "pool: no CPU rates before a start measures them");
    rates.note_cpu_rates("a", {.experts = 18'000.0, .columns = 58'000.0, .note = "measured"});
    rates.note_cpu_rates("a", {.experts = 19'000.0, .columns = 59'000.0, .note = "again"});
    rates.note_cpu_rates("b", {.experts = 0.0, .columns = 59'000.0, .note = "none"});
    const auto a = rates.cpu_rates("a");
    check(a && a->experts == 19'000.0 && a->columns == 59'000.0 && a->note == "again",
          "pool: a configuration's latest CPU rates stand");
    check(!rates.cpu_rates("b") && !rates.cpu_rates("c"), "pool: another configuration, or a zero rate, has none");

    // RX-349: read rates are kept per source. The same source reuses the largest fill's rate for a smaller fill and
    // keeps it over a later smaller sample; another artifact or other files have none, and measure their own.
    infernix::runtime::expert_offload::HostSlotPool reads([](void*) {});
    const std::string fast = HostExpertTier::read_rate_key("A", store);
    reads.note_read_rate(fast, 10e9, 1000);
    reads.note_read_rate(fast, 1e9, 800);
    check(reads.read_rate(fast, 800) == std::optional<double>(10e9) && !reads.read_rate(fast, 1000),
          "pool: a source's largest fill's rate stands for smaller fills, a later smaller sample does not replace it");
    check(!reads.read_rate(HostExpertTier::read_rate_key("B", store), 100),
          "pool: another artifact does not inherit the rate");
    reads.note_read_rate(HostExpertTier::read_rate_key("B", store), 1e9, 50);
    check(reads.read_rate(fast, 800) == std::optional<double>(10e9) &&
              reads.read_rate(HostExpertTier::read_rate_key("B", store), 10) == std::optional<double>(1e9),
          "pool: each source keeps its own");
}

// ---- CSF slots (HostExpertTier::Options::csf): Flash-Next records whose scales cluster per row as converted experts'
// do, and one record with random scales (it does not compress enough to hold its table: it stays expanded).
namespace csf = infernix::ops::offloaded_moe::csf;
constexpr std::uint32_t kCsfLayers = 2, kCsfExperts = 12, kCsfKeys = kCsfLayers * kCsfExperts;
constexpr std::uint32_t kRandomScales = 3; // the incompressible key

std::vector<std::uint8_t> csf_record(std::uint32_t key) {
    const auto& shape = infernix::ops::offloaded_moe::kFlashNextShape;
    std::vector<std::uint8_t> record(shape.record_bytes());
    std::uint64_t state = 0x9E3779B97F4A7C15ULL * (key + 1);
    const auto next = [&] {
        state ^= state << 13U;
        state ^= state >> 7U;
        state ^= state << 17U;
        return state;
    };
    for (auto& b : record) { b = static_cast<std::uint8_t>(next()); }
    const auto scales = [&](std::uint8_t* units, int rgs, int blocks) {
        for (int rg = 0; rg < rgs; ++rg) {
            int level[16];
            for (int& l : level) { l = 0x28 + static_cast<int>(next() % 32); }
            for (int b = 0; b < blocks; ++b) {
                std::uint8_t* s = units + (static_cast<std::size_t>(rg) * blocks + b) * 144 + 128;
                for (int r = 0; r < 16; ++r) {
                    const std::uint64_t v = next();
                    int code = level[r] + static_cast<int>(v % 9) - 4;
                    if ((v >> 8) % 50 == 0) { code += static_cast<int>((v >> 16) % 41) - 20; } // ~2 % far
                    s[r] = key == kRandomScales ? static_cast<std::uint8_t>(next() & 0x77U)
                                                : static_cast<std::uint8_t>(std::clamp(code, 1, 0x76));
                }
            }
        }
    };
    scales(record.data(), shape.gate_up_row_groups(), shape.gate_up_blocks());
    scales(record.data() + shape.gate_up_bytes(), shape.down_row_groups(), shape.down_blocks());
    return record;
}

// Whether a published address (tagged: a compressed slot; untagged: an expanded record) holds key's record.
bool csf_matches(const std::uint8_t* p, const std::vector<std::uint8_t>& want, std::uint64_t pitch) {
    if (p == nullptr) { return false; }
    const auto& shape = infernix::ops::offloaded_moe::kFlashNextShape;
    if (!csf::tagged(p)) { return std::memcmp(p, want.data(), want.size()) == 0; }
    const int words = csf::Geometry::of(shape).table_words();
    const std::uint32_t* table = csf::slot_table(p, words, pitch);
    if (!csf::valid_table(shape, table, csf::slot_table_offset(words, pitch))) { return false; }
    std::vector<std::uint8_t> out(want.size());
    csf::expand_record(shape, csf::untag(p), table, out.data());
    return out == want;
}

void test_csf(bool fetch) {
    const auto& shape = infernix::ops::offloaded_moe::kFlashNextShape;
    const std::uint64_t bytes = shape.record_bytes(); // 675 x 4 KiB: the slot pitch
    const auto path = infernix::test::unique_temp_path("infernix_host_tier_csf.bin");
    std::vector<std::vector<std::uint8_t>> want(kCsfKeys);
    std::vector<std::vector<ExpertStore::Segment>> segments(kCsfKeys);
    {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        for (std::uint32_t k = 0; k < kCsfKeys; ++k) {
            want[k] = csf_record(k);
            file.write(reinterpret_cast<const char*>(want[k].data()), static_cast<std::streamsize>(bytes));
            segments[k] = {{0, k * bytes, 0, static_cast<std::uint32_t>(bytes)}};
        }
        if (!file) { throw std::runtime_error("cannot write the CSF test file"); }
    }
    std::vector<std::vector<float>> multipliers(kCsfLayers, std::vector<float>(3 * kCsfExperts, 1.0F));
    const ExpertStore store({path}, std::vector<std::uint64_t>(kCsfLayers, bytes), kCsfExperts, segments, multipliers);
    const auto csf_options = [&](bool compressed) {
        HostExpertTier::Options o;
        o.slots           = 16; // ring 4 + prefetch 2 + demotion 2 + 8 resident slots
        o.ring            = 4;
        o.prefetch        = 2;
        o.demotion        = 2;
        o.half_life       = 8;
        o.slots_per_chunk = 4;
        o.copy_threads    = 2;
        o.allocate = [](std::size_t n) { return ::operator new(n, std::align_val_t{4096}); };
        o.release  = [](void* p) { ::operator delete(p, std::align_val_t{4096}); };
        if (compressed) { o.csf = shape; }
        return o;
    };
    std::vector<std::uint32_t> ranked(kCsfKeys);
    for (std::uint32_t k = 0; k < kCsfKeys; ++k) { ranked[k] = k; }
    const auto key_matches = [&](const HostExpertTier& tier, std::uint32_t k) {
        return csf_matches(tier.record_tagged(k), want[k], tier.csf_pitch());
    };
    {
        HostExpertTier tier(store, csf_options(true));
        check(tier.prefill(ranked) == 8, "csf: the fill places 8 records");
        bool all = true, tags = true;
        for (std::uint32_t k = 0; k < 8; ++k) {
            all  = all && key_matches(tier, k);
            tags = tags && csf::tagged(tier.record_tagged(k)) == (k != kRandomScales) &&
                   (tier.record_csf(k) != nullptr) == (k != kRandomScales) && tier.record(k) == csf::untag(tier.record_tagged(k));
        }
        check(all, "csf: every filled slot expands to its file bytes");
        check(tags && tier.csf_slots() == 7 && tier.stats().csf_compressed == 7 && tier.stats().csf_expanded == 1,
              "csf: 7 slots compressed, the random-scale record left expanded");
        check(tier.csf_summary().find("CSF records in 7 RAM slots") != std::string::npos, "csf: the summary names them");
        // CPU demands: a compressed resident (tagged), the expanded one, and an SSD-only key (read expanded).
        tier.begin_round(32);
        std::vector<const std::uint8_t*> got(3);
        std::vector<std::uint32_t> status(3);
        const std::vector<std::uint32_t> keys{1, kRandomScales, 9};
        std::thread service([&] {
            std::vector<std::uint32_t> tickets;
            for (const std::uint32_t k : keys) { tickets.push_back(tier.demand(static_cast<int>(k / kCsfExperts), static_cast<int>(k % kCsfExperts))); }
            for (std::size_t i = 0; i < keys.size(); ++i) {
                got[i] = tier.wait(tickets[i], status[i]);
                tier.done(tickets[i]);
            }
        });
        service.join();
        check(status == std::vector<std::uint32_t>(3, 0) && csf::tagged(got[0]) && !csf::tagged(got[1]) && !csf::tagged(got[2]) &&
                  csf_matches(got[0], want[1], tier.csf_pitch()) && csf_matches(got[1], want[kRandomScales], tier.csf_pitch()) &&
                  csf_matches(got[2], want[9], tier.csf_pitch()),
              "csf: a CPU demand gets a compressed resident tagged, a read record expanded");
        // The landing is admitted expanded.
        const std::vector<std::uint32_t> hot{9};
        tier.record_uses(1, hot, 50.0);
        tier.begin_round(32);
        check(tier.stats().admitted == 1 && !csf::tagged(tier.record_tagged(9)) && tier.record_csf(9) == nullptr && key_matches(tier, 9),
              "csf: an admitted landing is an expanded record");
        tier.end_round();
        // A refill compresses its record before it lands; a D2H demotion (mark_expanded) leaves its record expanded.
        auto& host = tier.controller();
        for (const std::uint32_t k : {12U, 13U}) {
            const std::vector<std::uint32_t> key{k};
            tier.record_uses(1, key, 1000.0);
        }
        std::uint32_t refilled = 0, copied = 0;
        check(host.vram_evicted(12, true, refilled) == expert_cache::VramEviction::kDemote, "csf: a demotion slot for 12");
        const std::uint32_t id = tier.refill(12, refilled);
        while (tier.refill_state(id) == 0) { std::this_thread::yield(); }
        check(tier.refill_state(id) == 1, "csf: the refill lands");
        tier.refill_release(id);
        host.demotion_completed(12, refilled, false);
        check(csf::tagged(tier.record_tagged(12)) && key_matches(tier, 12), "csf: the refilled record is compressed in its slot");
        check(host.vram_evicted(13, true, copied) == expert_cache::VramEviction::kDemote, "csf: a demotion slot for 13");
        tier.mark_expanded(copied);
        std::memcpy(const_cast<std::uint8_t*>(tier.slot_bytes(copied)), want[13].data(), bytes); // the frame's copy
        host.demotion_completed(13, copied, false);
        check(!csf::tagged(tier.record_tagged(13)) && key_matches(tier, 13), "csf: a copied demotion is an expanded record");
        host.check();
    }
    // An EngineHost's slots keep their records' formats: a CSF tier keeps the compressed ones as compressed, a tier
    // without CSF keeps only the expanded ones.
    auto pool = std::make_shared<infernix::runtime::expert_offload::HostSlotPool>([](void* p) {
        ::operator delete(p, std::align_val_t{4096});
    });
    const auto pooled = [&](bool compressed) {
        auto o          = csf_options(compressed);
        o.pool          = pool;
        o.pool_identity = "csf";
        return o;
    };
    {
        HostExpertTier tier(store, pooled(true));
        check(tier.prefill(ranked) == 8 && tier.stats().kept == 0, "csf pool: the first tier reads its records");
    }
    {
        HostExpertTier tier(store, pooled(true));
        bool all = true;
        check(tier.prefill(ranked) == 8 && tier.stats().kept == 8 && tier.stats().prefill_reads == 0,
              "csf pool: a CSF tier keeps all 8 records");
        for (std::uint32_t k = 0; k < 8; ++k) {
            all = all && key_matches(tier, k) && csf::tagged(tier.record_tagged(k)) == (k != kRandomScales);
        }
        check(all && tier.csf_slots() == 7, "csf pool: the kept records keep their formats");
    }
    {
        HostExpertTier tier(store, pooled(false));
        bool all = true;
        check(tier.prefill(ranked) == 8 && tier.stats().kept == 1 && tier.stats().prefill_reads == 7,
              "csf pool: a tier without CSF keeps only the expanded record");
        for (std::uint32_t k = 0; k < 8; ++k) { all = all && std::memcmp(tier.record(k), want[k].data(), bytes) == 0; }
        check(all && tier.record_tagged(0) == tier.record(0), "csf pool: its records are expanded");
    }
    pool.reset();
    if (fetch) {
        // A fetch of a compressed resident lands an expanded copy in a ring slot (the device stages expanded records).
        infernix::ops::offloaded_moe::FetchChannel channel;
        auto o  = csf_options(true);
        o.fetch = &channel;
        HostExpertTier tier(store, o);
        (void)tier.prefill(ranked);
        tier.begin_round(32);
        DeviceSide device{channel.channel(0)};
        device.publish(0, {1, kRandomScales, 10});
        std::uint32_t status = 0;
        const std::uint8_t* a = device.wait(0, status);
        const std::uint8_t* b = device.wait(1, status);
        const std::uint8_t* c = device.wait(2, status);
        check(status == 0 && a != nullptr && a != tier.record(1) && !csf::tagged(a) && csf_matches(a, want[1], tier.csf_pitch()),
              "csf fetch: a compressed resident lands as an expanded copy");
        check(b == tier.record(kRandomScales) && csf_matches(b, want[kRandomScales], tier.csf_pitch()) &&
                  csf_matches(c, want[10], tier.csf_pitch()),
              "csf fetch: an expanded resident lands in place, an SSD-only record read");
        device.consume(3);
        tier.end_round();
        tier.begin_round(32);
        check(tier.stats().csf_fetch_expansions == 1, "csf fetch: one expansion");
        tier.end_round();
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Files files = make_files();
        test_csf(argc > 1 && std::string_view(argv[1]) == "--fetch");
        std::vector<std::vector<float>> multipliers(kLayers, std::vector<float>(3 * kExperts, 1.0F));
        const ExpertStore store({files.a, files.b}, std::vector<std::uint64_t>(kLayers, kRecord), kExperts, files.records,
                                multipliers);
        check(store.straddling() == 1, "one straddling record");
        test_mixed_strides();
        test_stripe(store);
        test_ring_size(store);
        {
            HostExpertTier tier(store, options());
            // Startup pre-fill: keys 0..49 fill the 50 resident slots, best first.
            std::vector<std::uint32_t> ranked(kKeys);
            for (std::uint32_t k = 0; k < kKeys; ++k) { ranked[k] = k; }
            check(tier.prefill(ranked) == 50, "pre-fill fills the resident slots");
            bool all = true;
            for (std::uint32_t k = 0; k < 50; ++k) { all = all && matches(tier.record(k), k); }
            check(all, "pre-filled records equal the file bytes");
            // Keys 0..49 follow each other in file A: scatter reads of at most 16 records each.
            check(tier.stats().run_reads == 4 && tier.stats().run_records == 50,
                  "the pre-fill reads neighbouring records as scatter reads of up to 16");
            check(tier.record(50) == nullptr, "a key beyond the pre-fill is SSD-only");
            std::vector<std::uint32_t> dirty;
            tier.take_dirty(dirty);
            check(dirty.size() == 50, "pre-filled keys are dirty");

            // A round: demands from the service thread, a straddler, a resident key and a duplicate.
            tier.begin_round(32);
            std::vector<std::uint32_t> statuses;
            const std::vector<std::uint32_t> keys{55, kStraddle, 70, 3, 55, 90};
            std::vector<bool> valid;
            const auto got = serve(tier, keys, statuses, valid);
            bool landed = true;
            for (std::size_t i = 0; i < keys.size(); ++i) { landed = landed && valid[i]; }
            check(landed, "demanded records (straddling one included) equal the file bytes");
            check(got[3] == tier.record(3), "a resident key is served from its slot");
            check(got[0] == got[4], "a duplicate demand shares the landing");
            // The demanded keys are hot: at the next boundary they replace the coldest residents.
            const std::vector<std::uint32_t> hot{55, kStraddle, 70, 90};
            tier.record_uses(1, hot, 50.0);
            tier.begin_round(32);
            check(tier.stats().admitted == 4, "four landings admitted");
            bool admitted = true;
            for (const auto k : hot) { admitted = admitted && matches(tier.record(k), k); }
            check(admitted, "admitted records hold their bytes in RAM");
            std::uint32_t evicted = 0;
            for (std::uint32_t k = 0; k < 50; ++k) { evicted += tier.record(k) == nullptr ? 1U : 0U; }
            check(evicted == 4, "four residents lost their host copy");
            dirty.clear();
            tier.take_dirty(dirty);
            check(dirty.size() == 8, "the dirty set names the admitted keys and their victims");
            tier.controller().check();

            // More distinct demands than ring slots: finished landings give their slots back.
            std::vector<std::uint32_t> many;
            for (std::uint32_t k = 91; k < 111; ++k) { many.push_back(k); }
            (void)serve(tier, many, statuses, valid, 4);
            bool all_many = true;
            for (std::size_t i = 0; i < many.size(); ++i) { all_many = all_many && valid[i]; }
            check(all_many, "20 demands through an 8-slot ring land correctly");
            tier.begin_round(32);
            tier.controller().check();

            // An unreadable record fails its ticket; the next round still serves.
            const auto bad = serve(tier, {kKeys - 1}, statuses, valid);
            check(bad[0] == nullptr && statuses[0] == EIO, "a read past the file's end reports EIO");
            tier.begin_round(32);
            const auto again = serve(tier, {112}, statuses, valid);
            check(again[0] != nullptr && matches(again[0], 112), "the tier serves after a failed read");
            std::cout << "host expert tier: " << tier.stats().demand_reads << " demand reads, "
                      << tier.stats().demand_failures << " failed, " << tier.stats().admitted << " admitted\n";
            tier.begin_round(32);
        }
        {
            // The warm start's second pass: the frames took keys 0 and 1 (their RAM copies become
            // shadows and give their slots up), and the refill skips keys that still have a copy.
            HostExpertTier tier(store, options());
            std::vector<std::uint32_t> ranked(50);
            for (std::uint32_t k = 0; k < 50; ++k) { ranked[k] = k; }
            check(tier.prefill(ranked) == 50, "warm fill: the first pass fills the resident slots");
            auto& host = tier.controller();
            for (const std::uint32_t k : {0U, 1U}) {
                host.queued(k);
                host.promotion_issued(k);
                host.promotion_completed(k, true);
            }
            for (const std::uint32_t k : {50U, 51U, 52U}) { ranked.push_back(k); }
            const auto refill = tier.refill_over_seeds(ranked, [](std::uint32_t k) { return k < 2; });
            check(refill.released == 2 && refill.refilled == 2 && tier.record(0) == nullptr && tier.record(1) == nullptr,
                  "warm fill: three keys want a slot, both seeds' copies give theirs up");
            check(matches(tier.record(50), 50) && matches(tier.record(51), 51) && tier.record(52) == nullptr,
                  "warm fill: the refilled records equal the file bytes");
            host.check();

            // A demotion takes a slot of the demotion list; the next boundary refills the list.
            const std::vector<std::uint32_t> hot{60};
            tier.record_uses(1, hot, 1000.0);
            std::uint32_t target = 0;
            check(host.vram_evicted(60, true, target) == expert_cache::VramEviction::kDemote &&
                      host.demotion_slots() == 3,
                  "a demotion takes a slot of the demotion list");
            tier.begin_round(32);
            check(host.demotion_slots() == 4, "the boundary refills the demotion list");
            tier.end_round();
            host.demotion_completed(60, target, false);
            check(tier.record(60) != nullptr, "the demoted record is in RAM");
            host.check();
        }
        test_unpinned(store);
        test_resize(store);
        test_growth_faults(store);
        test_resize_unpinned(store);
        test_record_fills(store);
        test_failed_fill(store);
        test_fill_timeout(store);
        test_agent_read_edges(store);
        test_stream_run_split(store);
        test_fill_room_pieces(store);
        test_resize_queued_record(store);
        test_agent_stop(store);
        test_slot_pool(store);
        test_round_ticket_recycled(store);
        if (argc > 1 && std::string_view(argv[1]) == "--fetch") {
            test_refused_victims(store);
            test_loan_record_table(store);
            test_abandoned_walk(store);
            test_shortages(store);
            test_fetch(store);
            test_fetch_stall_report(store);
            test_fetch_cancel_report(store);
            test_fetch_round_change_before_poll(store);
            test_closed_round_frees_waiting_records(store);
            test_read_ahead(store);
            test_read_ahead_past_vram(store);
            test_demand_before_guesses(store);
            test_read_ahead_failure(store);
            test_fetch_unpinned(store);
            test_fetch_shared_ticket(store);
        }
        test_stream_reads(store);
        {
            // Destruction with reads in flight.
            HostExpertTier tier(store, options());
            tier.begin_round(32);
            std::thread service([&] {
                for (std::uint32_t k = 60; k < 68; ++k) { (void)tier.demand(static_cast<int>(k / kExperts), static_cast<int>(k % kExperts)); }
            });
            service.join();
        }
        std::error_code ec;
        std::filesystem::remove(files.a, ec);
        std::filesystem::remove(files.b, ec);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "host expert tier: all checks passed\n";
    return 0;
}
