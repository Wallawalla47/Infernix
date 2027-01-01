#include "runtime/expert_offload/host_expert_tier.h"
#include "core/page_lock_limit.h"

#include "core/cpu_topology.h"
#include "ops/offloaded_sparse_moe/csf_record.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif

namespace infernix::runtime::expert_offload {
namespace {

using Clock = std::chrono::steady_clock;

// The read agent's reads, copies and compressions carry their kind in their tag (tag_of), so each completes by its
// kind's own rules (only a fill's read is read again after a timeout).
enum class ReadKind : std::uint64_t {
    kDemand,     // index: a ticket (a CPU demand, a fetch request's record or a read-ahead)
    kDemandRun,  // index: a run of tickets
    kPrefill,    // index: a fill entry (prefill, prefill_shadows, fill_unpinned, fill_room: prefill_jobs_)
    kPrefillRun, // index: a run of fill entries
    kStream,     // index: a stream entry (a read into a lent stream slot: stream_jobs_)
    kStreamRun,  // index: a run of stream entries
    kRefill,     // index: a refill id (a demotion's read into its slot: refill_jobs_)
};
// Records that follow each other in a file are read as one scatter read (Strata 0.1.41's batched
// file-tier reads): on this machine's NVMe drive (Samsung 990 PRO), unbuffered 33 MB reads of
// neighbouring records reached 7.1 GB/s, against 6.7 GB/s for separate 2.6 MB record reads at
// depth 8 (RM0e). The startup fill takes long runs; a fetch request's runs stay short, so its
// first record lands soon.
constexpr std::size_t kFillRunBytes  = std::size_t{32} << 20;
constexpr std::size_t kFetchRunBytes = std::size_t{12} << 20;
// Read-ahead (Options::ahead_min, ahead) keeps the drive reading while the device finishes a layer
// and routes the next. Decode calls (a few records each) never read ahead.
constexpr std::int32_t kAheadFetch = -2; // Ticket::fetch of a read-ahead ticket not yet adopted
// A fetch request open this long with records not landed is described (fetch_stall_report): a live agent lands a
// record in milliseconds to a few seconds, and the device gives up after 60 s.
constexpr auto kFetchStallReport = std::chrono::seconds(5);
// Ticket::holders bits.
constexpr std::uint8_t kDeviceHolder = 1;
constexpr std::uint8_t kCpuHolder    = 2;
// An open round with no work for this long (one that was abandoned without end_round) stops the
// agent's spinning; it then polls about once per millisecond.
constexpr auto kIdleSpin = std::chrono::seconds(2);

std::uint64_t now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

// A tag: the kind in the top three bits, the index, the segment (submit adds it) in the low eight.
constexpr unsigned kKindShift = 61;

std::uint64_t tag_of(ReadKind kind, std::uint64_t index, std::uint64_t segment) {
    return (static_cast<std::uint64_t>(kind) << kKindShift) | (index << 8U) | segment;
}

ReadKind kind_of(std::uint64_t tag) { return static_cast<ReadKind>(tag >> kKindShift); }

std::uint32_t index_of(std::uint64_t tag) {
    return static_cast<std::uint32_t>((tag >> 8U) & ((1ULL << (kKindShift - 8U)) - 1U));
}

void relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

// Null when the OS refuses: on Windows page-locking stops at the adapter's shared system memory.
void* pinned_allocate(std::size_t bytes) {
    void* p = nullptr;
    PageLockHold hold;
    try {
        hold = reserve_page_lock(bytes, "page-locking expert records");
    } catch (const PageLockRefused&) {
        return nullptr; // the limit refuses as the OS would, and the context stays usable
    }
    if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return p;
}

void pinned_release(void* p) { (void)cudaFreeHost(p); }

// The tier's agent (it spins while a round is open) and copier threads run on the CPU's slowest cores (a hybrid CPU's
// E-cores), leaving the fast cores to the CPU expert team (i9-13900K: 8 P-cores for 6 workers, the service, the engine
// thread and the agent). Dense8's exclusive layout 0.986x against 0.980x with them unpinned, the tier holding every
// expert 0.977x against 0.973x; IQ3_S unchanged (x_ab13, 2026-10-27). No change on a CPU of one class.
void place_on_slow_cores() noexcept {
    try {
        (void)set_current_thread_cpus(slow_core_cpus());
    } catch (...) {} // no topology: unpinned
}


} // namespace

HostExpertTier::Pinned::Pinned(Pinned&& other) noexcept
    : chunks(std::move(other.chunks)), regions(std::move(other.regions)), slots(other.slots), refused(other.refused),
      bytes(other.bytes), release(std::move(other.release)) {
    other.chunks.clear();
}

HostExpertTier::Pinned::~Pinned() {
    for (const Chunk& chunk : chunks) {
        if (chunk.memory != nullptr) { release(chunk.memory); }
    }
}

HostExpertTier::Options HostExpertTier::normalized(Options options) {
    if (!options.allocate) { options.allocate = pinned_allocate; }
    if (!options.release) { options.release = pinned_release; }
    if (options.slots_per_chunk == 0) { throw std::invalid_argument("SSD tier: slots per chunk must be positive"); }
    if (options.busiest_call != 0 && options.busiest_call >= options.ring) {
        throw std::invalid_argument("SSD tier: a ring of " + std::to_string(options.ring) + " slots cannot serve a call that holds " +
                                    std::to_string(options.busiest_call));
    }
    if (options.min_slots == 0) { options.min_slots = options.ring + options.prefetch + options.demotion + 1; }
    if (options.copy_threads == 0) {
        options.copy_threads = cpu_share(3, 2, 8);
    }
    // Two halves, at least one slot each: unpinned records promote through them, and the bounced
    // promotion loop advances by a half (ExpertResidency, zero would never advance).
    options.bounce        = std::max<std::uint32_t>(2, options.bounce / 2 * 2);
    options.stream_bounce = options.stream_bounce / 2 * 2;
    return options;
}

namespace {

// The layers' record sizes, largest first (a class per size).
std::vector<std::uint64_t> class_pitches(const ExpertStore& store) {
    std::vector<std::uint64_t> pitches;
    for (std::uint32_t l = 0; l < store.layers(); ++l) { pitches.push_back(store.record_bytes(l)); }
    std::sort(pitches.begin(), pitches.end(), std::greater<>());
    pitches.erase(std::unique(pitches.begin(), pitches.end()), pitches.end());
    return pitches;
}

// A class's demotion list: its layers' share of Options::demotion, at least one slot.
std::uint32_t class_demotion(std::uint32_t demotion, std::uint32_t class_layers, std::uint32_t layers) {
    return std::max<std::uint32_t>(1, (demotion * class_layers + layers - 1) / layers);
}

// The slots of a region's chunk that starts at slot `next`: pin_slots pins in these chunks and fill_pool page-locks
// the same ones, so the pool holds exactly the sizes the tier asks it for.
std::uint32_t chunk_slots(std::uint32_t per_chunk, std::uint32_t region_slots, std::uint32_t next) {
    return std::min(per_chunk, region_slots - next);
}

} // namespace

std::uint32_t HostExpertTier::slots_for_bytes(const ExpertStore& store, std::uint64_t bytes, const Options& raw) {
    const Options options       = normalized(raw);
    const std::uint64_t keys    = static_cast<std::uint64_t>(store.layers()) * store.experts();
    const auto pitches          = class_pitches(store);
    if (pitches.size() <= 1) {
        const std::uint64_t lists = static_cast<std::uint64_t>(options.ring) + options.prefetch + options.demotion;
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(bytes / store.record_bytes(), keys + lists));
    }
    const std::uint64_t transit =
        static_cast<std::uint64_t>(options.ring) + options.prefetch + options.bounce + options.stream_bounce;
    const std::uint64_t transit_bytes = transit * store.record_bytes();
    if (bytes <= transit_bytes) { return static_cast<std::uint32_t>(transit); }
    // Each layer gets the same share of its class's slots, so the class slots cost the layers' mean record size.
    std::uint64_t stride_sum = 0, demotions = 0;
    for (std::uint32_t l = 0; l < store.layers(); ++l) { stride_sum += store.record_bytes(l); }
    for (const std::uint64_t pitch : pitches) {
        std::uint32_t layers_here = 0;
        for (std::uint32_t l = 0; l < store.layers(); ++l) { layers_here += store.record_bytes(l) == pitch ? 1U : 0U; }
        demotions += class_demotion(options.demotion, layers_here, store.layers());
    }
    const std::uint64_t class_slots = (bytes - transit_bytes) * store.layers() / stride_sum;
    return static_cast<std::uint32_t>(transit + std::min(class_slots, keys + demotions));
}

HostExpertTier::Plan HostExpertTier::plan_slots(const ExpertStore& store, const Options& options) {
    if (store.record_bytes() % DirectReadQueue::kAlignment != 0) {
        throw std::invalid_argument("SSD tier: expert records must be a multiple of 4 KiB");
    }
    Plan plan;
    const std::uint32_t layers = store.layers(), experts = store.experts();
    const auto pitches         = class_pitches(store);
    if (pitches.size() <= 1) {
        plan.regions = {{store.record_bytes(), options.slots}};
        plan.layer_class.assign(layers, 0);
        plan.class_layers = {layers};
        return plan;
    }
    plan.layer_class.resize(layers);
    plan.class_layers.assign(pitches.size(), 0);
    for (std::uint32_t l = 0; l < layers; ++l) {
        const auto c = static_cast<std::uint8_t>(std::find(pitches.begin(), pitches.end(), store.record_bytes(l)) - pitches.begin());
        plan.layer_class[l] = c;
        ++plan.class_layers[c];
    }
    plan.transit                = options.bounce + options.stream_bounce;
    const std::uint64_t transit = static_cast<std::uint64_t>(options.ring) + options.prefetch + plan.transit;
    if (options.slots <= transit) {
        throw std::invalid_argument("SSD tier: the slots must exceed the ring, prefetch and bounce slots");
    }
    std::vector<std::uint32_t> demotion(pitches.size());
    std::uint64_t demotions = 0;
    for (std::size_t c = 0; c < pitches.size(); ++c) {
        demotion[c] = class_demotion(options.demotion, plan.class_layers[c], layers);
        demotions += demotion[c];
    }
    if (options.slots - transit <= demotions + pitches.size()) {
        throw std::invalid_argument("SSD tier: every record size needs a resident slot beyond its demotion list");
    }
    // Every layer the same share of resident slots (as each layer gets the same share of the VRAM
    // frames), then the rest one more slot per layer, class by class, while its layers have keys left.
    std::uint64_t left            = options.slots - transit - demotions;
    const std::uint64_t per_layer = std::min<std::uint64_t>(experts, left / layers);
    std::vector<std::uint64_t> residents(pitches.size());
    for (std::size_t c = 0; c < pitches.size(); ++c) {
        residents[c] = per_layer * plan.class_layers[c];
        left -= residents[c];
    }
    for (std::size_t c = 0; c < pitches.size() && left > 0 && per_layer < experts; ++c) {
        const std::uint64_t more = std::min<std::uint64_t>(left, plan.class_layers[c]);
        residents[c] += more;
        left -= more;
    }
    plan.regions.push_back({pitches[0], static_cast<std::uint32_t>(transit)});
    for (std::size_t c = 0; c < pitches.size(); ++c) {
        const auto slots = static_cast<std::uint32_t>(residents[c] + demotion[c]);
        plan.regions.push_back({pitches[c], slots});
        plan.classes.push_back({.slots = slots, .demotion = demotion[c], .transit_pitch = pitches[c] == pitches[0]});
    }
    return plan;
}

HostExpertTier::Pinned HostExpertTier::pin_slots(const Plan& plan, const Options& options) {
    Pinned out;
    out.release = options.release;
    out.regions.resize(plan.regions.size());
    std::vector<std::uint32_t> next(plan.regions.size(), 0);
    // 1: a chunk of region r was pinned; 0: the region is complete; -1: the OS refused.
    const auto pin_chunk = [&](std::uint32_t r) {
        const Region& region = plan.regions[r];
        if (next[r] >= region.slots) { return 0; }
        const std::uint32_t here  = chunk_slots(options.slots_per_chunk, region.slots, next[r]);
        const std::uint64_t bytes = static_cast<std::uint64_t>(here) * region.pitch;
        // A reused chunk of this size first (it stays page-locked between tiers), with the records it holds.
        std::byte* p = nullptr;
        std::vector<std::int32_t> kept;
        if (options.pool) {
            if (auto taken = options.pool->take(static_cast<std::size_t>(bytes), options.pool_identity, region.pitch)) {
                p = static_cast<std::byte*>(taken->memory);
                if (taken->keys.size() == here) { kept = std::move(taken->keys); }
            }
        }
        if (p == nullptr) { p = static_cast<std::byte*>(options.allocate(static_cast<std::size_t>(bytes))); }
        if (p == nullptr && options.pool && options.pool->idle_chunks() != 0) {
            // The OS refused while the host's pool holds idle page-locked chunks that no region took (another size or
            // layout): they count against the same limit, so free them and ask again before reporting a refusal (a
            // refusal reaches here only; a start that fits beside them never frees them) (RX-1388).
            options.pool->release_idle();
            p = static_cast<std::byte*>(options.allocate(static_cast<std::size_t>(bytes)));
        }
        if (p == nullptr) { return -1; }
        if (reinterpret_cast<std::uintptr_t>(p) % DirectReadQueue::kAlignment != 0) {
            options.release(p);
            throw std::runtime_error("SSD tier: expert slots must be 4 KiB-aligned");
        }
        out.chunks.push_back(
            {.memory = p, .region = r, .first = next[r], .slots = here, .bytes = bytes, .kept = std::move(kept)});
        for (std::uint32_t i = 0; i < here; ++i) {
            out.regions[r].push_back(reinterpret_cast<std::uint8_t*>(p) + static_cast<std::size_t>(i) * region.pitch);
        }
        next[r] += here;
        out.slots += here;
        out.bytes += bytes;
        return 1;
    };
    // Region 0 first (the transit slots, or the one region), then the classes' chunks in turn, so a
    // refusal leaves every class a like share.
    bool refused = false;
    for (int got = 1; got == 1;) {
        got     = pin_chunk(0);
        refused = got < 0;
    }
    for (bool more = !refused; more && !refused;) {
        more = false;
        for (std::uint32_t r = 1; r < plan.regions.size() && !refused; ++r) {
            const int got = pin_chunk(r);
            refused       = got < 0;
            more          = more || got == 1;
        }
    }
    if (refused) {
        std::uint64_t planned = 0;
        for (const Region& region : plan.regions) { planned += region.slots; }
        // Whatever is pinned after the tier (the prefix cache's Host tier, the Program's buffers)
        // must still fit below the limit the OS just reached.
        std::uint64_t freed = 0;
        while (!out.chunks.empty() && freed < options.pin_reserve) {
            const Chunk chunk = out.chunks.back();
            options.release(chunk.memory);
            out.chunks.pop_back();
            out.regions[chunk.region].resize(out.regions[chunk.region].size() - chunk.slots);
            freed += chunk.bytes;
            out.slots -= chunk.slots;
            out.bytes -= chunk.bytes;
        }
        out.refused = static_cast<std::uint32_t>(planned - out.slots);
        // The refused slots become unpinned records, whose promotions need the bounce slots.
        const std::uint32_t needed = options.min_slots + options.bounce + options.stream_bounce;
        const std::uint64_t largest = plan.regions[0].pitch;
        if (out.slots < needed || (plan.regions.size() > 1 && out.regions[0].size() < plan.regions[0].slots)) {
            throw std::runtime_error("SSD tier: the OS let Infernix page-lock only " + std::to_string(out.bytes >> 20) +
                                     " MiB of expert slots once " + std::to_string(options.pin_reserve >> 20) +
                                     " MiB are left for later pinned buffers; at least " +
                                     std::to_string((static_cast<std::uint64_t>(needed) * largest) >> 20) +
                                     " MiB are needed (Windows limits page-locked memory to the GPU's shared memory: "
                                     "close programs that use it, or lower --host-context-mib)");
        }
    }
    return out;
}

std::string HostExpertTier::read_rate_key(const std::string& identity, const ExpertStore& store) {
    std::string key = identity + "|record " + std::to_string(store.record_bytes());
    for (const auto& file : store.files()) { key += "|" + file.generic_string(); }
    return key;
}

HostExpertTier::PoolFill HostExpertTier::fill_pool(const ExpertStore& store, Options raw,
                                                   std::span<const std::uint32_t> order, HostSlotPool& pool,
                                                   const std::string& identity) {
    using Clock = std::chrono::steady_clock;
    PoolFill out;
    const auto start      = Clock::now();
    const Options options = normalized(std::move(raw));
    if (options.csf) { return out; }
    const Plan plan = plan_slots(store, options);
    if (plan.regions.size() != 1) { return out; } // records of several sizes: their classes are not filled here
    const Region region = plan.regions[0];
    // The one region's slots in the controller's order (the constructor's and HostTier's): the ring, the prefetch list
    // and the demotion list, then the free resident slots, then the bounce slots when records are unpinned. The fill
    // places the first keys of `order` into the free resident slots, so those keys are read here.
    const std::uint32_t lists      = options.ring + options.prefetch + options.demotion;
    const std::uint32_t bounce     = options.unpinned > 0 ? options.bounce + options.stream_bounce : 0;
    const std::uint32_t controller = region.slots > bounce ? region.slots - bounce : 0;
    const std::uint32_t residents  = controller > lists ? controller - lists : 0;
    const std::uint32_t keys_total = store.layers() * store.experts();
    const auto filled              = static_cast<std::uint32_t>(std::min<std::size_t>(residents, order.size()));
    if (filled == 0) { return out; }
    // The fill keeps a record in any free resident slot (slot_jobs), so the keys read here take the slots in their file
    // order: neighbouring records land in neighbouring slots and are read as one scatter read (the fill's runs).
    std::vector<std::uint32_t> placed(order.begin(), order.begin() + filled);
    std::erase_if(placed, [&](std::uint32_t key) { return key >= keys_total; });
    const auto first_segment = [&](std::uint32_t key) { return store.segments(key / store.experts(), key % store.experts())[0]; };
    std::sort(placed.begin(), placed.end(), [&](std::uint32_t a, std::uint32_t b) {
        const auto sa = first_segment(a), sb = first_segment(b);
        return sa.file != sb.file ? sa.file < sb.file : sa.offset < sb.offset;
    });
    std::vector<std::pair<std::uint32_t, std::uint32_t>> chunks; // first slot, slots
    for (std::uint32_t next = 0; next < region.slots;) {
        const std::uint32_t here = chunk_slots(options.slots_per_chunk, region.slots, next);
        chunks.emplace_back(next, here);
        next += here;
    }

    // The worker page-locks the chunks in order; this thread reads into each as it lands.
    struct Landed {
        std::size_t index      = 0;
        std::uint8_t* memory   = nullptr;
    };
    std::mutex mutex;
    std::condition_variable landed_cv;
    std::deque<Landed> landed;
    bool pinning_done = false;
    std::atomic<bool> stop{false};
    std::exception_ptr pin_error;
    int device = 0;
    (void)cudaGetDevice(&device);
    std::thread pinner([&] {
        const auto pin_start = Clock::now();
        try {
            (void)cudaSetDevice(device);
            for (std::size_t i = 0; i < chunks.size() && !stop.load(std::memory_order_acquire); ++i) {
                const std::uint64_t bytes = static_cast<std::uint64_t>(chunks[i].second) * region.pitch;
                auto* p = static_cast<std::uint8_t*>(options.allocate(static_cast<std::size_t>(bytes)));
                if (p == nullptr) { break; } // the OS refuses: the tier asks for the rest and meets the refusal itself
                if (reinterpret_cast<std::uintptr_t>(p) % DirectReadQueue::kAlignment != 0) {
                    options.release(p); // pin_slots throws on it
                    break;
                }
                {
                    std::lock_guard lock(mutex);
                    landed.push_back({i, p});
                }
                landed_cv.notify_one();
            }
        } catch (...) { pin_error = std::current_exception(); }
        out.pin_seconds = std::chrono::duration<double>(Clock::now() - pin_start).count();
        {
            std::lock_guard lock(mutex);
            pinning_done = true;
        }
        landed_cv.notify_one();
    });
    const auto finish_pinner = [&] {
        stop.store(true, std::memory_order_release);
        pinner.join();
        for (const Landed& chunk : landed) { options.release(chunk.memory); } // landed, never read into or kept
        landed.clear();
    };

    double read_seconds     = 0;
    std::uint64_t read_bytes = 0;
    try {
        DirectReadQueue::Options io = options.io;
        io.demand_depth = std::max<std::uint32_t>(io.demand_depth, 16);
        io.total_depth  = std::max(io.total_depth, io.demand_depth + io.restore_depth + io.prefetch_depth);
        DirectReadQueue queue(io);
        queue.set_faults(options.io_faults);
        std::vector<std::uint32_t> files;
        for (std::size_t i = 0; i < store.files().size(); ++i) { files.push_back(queue.open(store.files()[i], store.identity(i))); }
        std::vector<DirectReadQueue::Completion> done;
        for (;;) {
            Landed chunk;
            {
                std::unique_lock lock(mutex);
                landed_cv.wait(lock, [&] { return !landed.empty() || pinning_done; });
                if (landed.empty()) { break; }
                chunk = landed.front();
                landed.pop_front();
            }
            const auto [first, here] = chunks[chunk.index];
            std::vector<std::int32_t> keys(here, HostSlotPool::kNoKey);
            std::vector<std::uint8_t> failed(here, 0);
            std::vector<std::pair<std::uint32_t, std::uint32_t>> runs; // a read's first slot of the chunk and slots
            std::uint32_t pending = 0;
            const auto read_start = Clock::now();
            try {
                for (std::uint32_t j = 0; j < here;) {
                    const std::uint32_t slot = first + j;
                    if (slot < lists || slot >= lists + placed.size()) {
                        ++j;
                        continue;
                    }
                    const std::uint32_t key = placed[slot - lists];
                    keys[j]                 = static_cast<std::int32_t>(key);
                    std::uint8_t* at        = chunk.memory + static_cast<std::size_t>(j) * region.pitch;
                    const auto segments     = store.segments(key / store.experts(), key % store.experts());
                    if (segments.size() > 1) { // a record split across files: segment by segment
                        for (std::size_t s = 0; s < segments.size(); ++s) {
                            queue.submit({files[segments[s].file], segments[s].offset, segments[s].bytes, at + segments[s].at,
                                          DirectReadQueue::Priority::Demand, runs.size()});
                            ++pending;
                        }
                        runs.emplace_back(j, 1);
                        ++j;
                        continue;
                    }
                    // The following slots' records while each follows the last in its file (the fill's run limits).
                    DirectReadQueue::Read read;
                    read.file   = files[segments[0].file];
                    read.offset = segments[0].offset;
                    read.tag    = runs.size();
                    read.scatter.push_back({at, segments[0].bytes});
                    read.bytes        = segments[0].bytes;
                    std::uint64_t end = segments[0].offset + segments[0].bytes;
                    std::uint32_t n   = 1;
                    while (j + n < here && first + j + n < lists + placed.size() && n < DirectReadQueue::kMaxTargets) {
                        const std::uint32_t next = placed[first + j + n - lists];
                        const auto s             = store.segments(next / store.experts(), next % store.experts());
                        if (s.size() != 1 || s[0].file != segments[0].file || s[0].offset != end ||
                            read.bytes + s[0].bytes > kFillRunBytes) {
                            break;
                        }
                        keys[j + n] = static_cast<std::int32_t>(next);
                        read.scatter.push_back({chunk.memory + static_cast<std::size_t>(j + n) * region.pitch, s[0].bytes});
                        read.bytes += s[0].bytes;
                        end += s[0].bytes;
                        ++n;
                    }
                    if (n == 1) { // a lone record: a plain read
                        read.destination = at;
                        read.scatter.clear();
                    }
                    queue.submit(read);
                    ++pending;
                    runs.emplace_back(j, n);
                    j += n;
                }
                while (pending > 0) {
                    done.clear();
                    (void)queue.poll(done, std::chrono::milliseconds(50));
                    for (const auto& completion : done) {
                        --pending;
                        if (completion.status != DirectReadQueue::Status::Ok) {
                            const auto [from, count] = runs[completion.tag];
                            for (std::uint32_t k = 0; k < count; ++k) { failed[from + k] = 1; }
                        }
                    }
                }
            } catch (...) {
                queue.cancel_all();
                options.release(chunk.memory);
                throw;
            }
            read_seconds += std::chrono::duration<double>(Clock::now() - read_start).count();
            for (std::uint32_t j = 0; j < here; ++j) {
                if (keys[j] == HostSlotPool::kNoKey) { continue; }
                if (failed[j] != 0) {
                    keys[j] = HostSlotPool::kNoKey; // the tier reads it
                    ++out.failed;
                } else {
                    ++out.records;
                    read_bytes += store.record_bytes();
                }
            }
            const std::uint64_t bytes = static_cast<std::uint64_t>(here) * region.pitch;
            pool.keep(chunk.memory, static_cast<std::size_t>(bytes), identity, region.pitch, std::move(keys));
            ++out.chunks;
            out.bytes += bytes;
        }
    } catch (...) {
        finish_pinner();
        throw;
    }
    finish_pinner();
    if (pin_error) { std::rethrow_exception(pin_error); }
    // The tier's fill then reads few records: the rate its refills are timed by is this read's.
    if (read_seconds > 0 && out.records > 0) {
        pool.note_read_rate(read_rate_key(identity, store), static_cast<double>(read_bytes) / read_seconds, out.records);
    }
    out.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return out;
}

expert_cache::HostTier::Config HostExpertTier::controller_config() const {
    expert_cache::HostTier::Config config{.num_keys  = store_.layers() * store_.experts(),
                                          .ring      = options_.ring,
                                          .prefetch  = options_.prefetch,
                                          .demotion  = options_.demotion,
                                          .half_life = options_.half_life};
    if (plan_.classes.empty()) {
        config.slots        = pinned_.slots - bounce_ - stream_bounce_;
        config.shadow_floor = options_.shadow_floor;
        return config;
    }
    config.key_class.resize(config.num_keys);
    for (std::uint32_t key = 0; key < config.num_keys; ++key) {
        config.key_class[key] = plan_.layer_class[key / store_.experts()];
    }
    config.slots = options_.ring + options_.prefetch;
    for (std::size_t c = 0; c < plan_.classes.size(); ++c) {
        auto pinned = plan_.classes[c];
        pinned.slots = static_cast<std::uint32_t>(pinned_.regions[1 + c].size()); // less any refused chunks
        pinned.shadow_floor = static_cast<std::uint32_t>(static_cast<std::uint64_t>(options_.shadow_floor) *
                                                         plan_.class_layers[c] / store_.layers());
        if (pinned.slots <= pinned.demotion) {
            throw std::runtime_error("SSD tier: too few expert slots of one record size could be page-locked");
        }
        config.slots += pinned.slots;
        config.classes.push_back(pinned);
    }
    return config;
}

HostExpertTier::HostExpertTier(const ExpertStore& store, Options options)
    : store_(store), options_(normalized(std::move(options))), plan_(plan_slots(store_, options_)),
      pinned_(pin_slots(plan_, options_)),
      bounce_(options_.unpinned > 0 || pinned_.refused > 0 ? options_.bounce : 0),
      stream_bounce_(options_.unpinned > 0 || pinned_.refused > 0 ? options_.stream_bounce : 0),
      tier_(controller_config()), unpinned_of_(static_cast<std::size_t>(store.layers()) * store.experts(), -1),
      round_ticket_of_key_(static_cast<std::size_t>(store.layers()) * store.experts()) {
    // The controller's slots in its order (the ring, the prefetch list, then each class's), and the
    // bounce slots: the one region's last slots, or region 0's after the ring and the prefetch list.
    std::uint32_t resident = 0;
    if (plan_.classes.empty()) {
        const auto& all                = pinned_.regions[0];
        const std::uint32_t controller = pinned_.slots - bounce_ - stream_bounce_;
        slot_address_.assign(all.begin(), all.begin() + controller);
        bounce_address_.assign(all.begin() + controller, all.end());
        resident = controller - (options_.ring + options_.prefetch + options_.demotion);
    } else {
        const auto& transit       = pinned_.regions[0];
        const std::uint32_t lists = options_.ring + options_.prefetch;
        slot_address_.assign(transit.begin(), transit.begin() + lists);
        bounce_address_.assign(transit.begin() + lists, transit.end());
        for (std::size_t c = 0; c < plan_.classes.size(); ++c) {
            const auto& region = pinned_.regions[1 + c];
            slot_address_.insert(slot_address_.end(), region.begin(), region.end());
            resident += static_cast<std::uint32_t>(region.size()) - plan_.classes[c].demotion;
        }
    }
    stream_free_.assign(tier_.class_count(), {});
    stream_lent_.assign(tier_.class_count(), 0);
    if (options_.csf) {
        const ops::offloaded_moe::ExpertShape& shape = *options_.csf;
        if (!plan_.classes.empty() || !ops::offloaded_moe::registered_shape(shape) ||
            store_.record_bytes() < shape.record_bytes() || keys() >= static_cast<std::uint32_t>(kPoolCsf)) {
            throw std::invalid_argument("SSD tier: CSF records need NVFP4 records of one size at a registered geometry");
        }
        csf_words_ = ops::offloaded_moe::csf::Geometry::of(shape).table_words();
        csf_pitch_ = plan_.regions[0].pitch;
        slot_csf_  = std::make_unique<std::atomic<std::uint8_t>[]>(slot_address_.size());
    }
    // Unpinned records: those asked for and the slots the OS refused, at most the keys the
    // resident slots leave.
    const std::uint32_t uncovered = keys() > resident ? keys() - resident : 0;
    unpinned_count_ = std::min<std::uint32_t>(options_.unpinned + pinned_.refused, uncovered);
    if (unpinned_count_ > 0) {
        unpinned_ = std::make_unique<ResidentHostBuffer>(static_cast<std::size_t>(unpinned_count_) * store_.record_bytes());
        for (std::uint32_t i = unpinned_count_; i > 0; --i) { unpinned_free_.push_back(i - 1); }
    }
    // Reused chunks (Options::pool): the records their slots still hold, for the startup fill. A record a resident
    // slot of its own class holds is kept there (HostTier::prefill_kept checks the slot); those slots are taken last
    // by the fill's other keys, so a later fill can still keep theirs. A compressed record (kPoolCsf) is kept only by a
    // CSF tier, whose slot then holds it as compressed.
    std::vector<std::uint32_t> deferred;
    for (Chunk& chunk : pinned_.chunks) {
        for (std::uint32_t j = 0; j < chunk.kept.size(); ++j) {
            std::int32_t key         = chunk.kept[j];
            const std::int64_t slot  = controller_slot(chunk, j);
            const bool compressed    = key >= 0 && (key & kPoolCsf) != 0;
            if (compressed && slot_csf_) { key &= ~kPoolCsf; }
            if (key < 0 || static_cast<std::uint32_t>(key) >= keys() || slot < 0) { continue; }
            if (compressed) { slot_csf_[static_cast<std::uint32_t>(slot)].store(1, std::memory_order_relaxed); }
            if (kept_slot_.empty()) {
                kept_slot_.assign(keys(), -1);
                kept_key_.assign(slot_address_.size(), -1);
            }
            if (kept_slot_[static_cast<std::uint32_t>(key)] >= 0) { continue; } // a record held twice: one is enough
            kept_slot_[static_cast<std::uint32_t>(key)] = static_cast<std::int32_t>(slot);
            kept_key_[static_cast<std::uint32_t>(slot)] = key;
            deferred.push_back(static_cast<std::uint32_t>(slot));
        }
        chunk.kept.clear();
        chunk.kept.shrink_to_fit();
    }
    if (!deferred.empty()) { tier_.defer_free(deferred); }
    queue_ = std::make_unique<DirectReadQueue>(options_.io);
    queue_->set_faults(options_.io_faults);
    for (std::size_t i = 0; i < store_.files().size(); ++i) { files_.push_back(queue_->open(store_.files()[i], store_.identity(i))); }
    // A layer call reads each of its experts once, so a round demands at most its layer calls'
    // experts (every key once when a round calls each layer once), and each layer call's request
    // may leave Options::ahead read-ahead tickets unadopted.
    const std::uint32_t calls = options_.layer_calls > 0 ? options_.layer_calls : store_.layers();
    ticket_capacity_ = (options_.layer_calls > 0 ? options_.layer_calls * store_.experts() : keys()) + calls * options_.ahead;
    tickets_         = std::make_unique<Ticket[]>(ticket_capacity_);
    stream_state_    = std::make_unique<std::atomic<std::uint32_t>[]>(std::max<std::uint32_t>(options_.stream, 1));
    refill_state_    = std::make_unique<std::atomic<std::uint32_t>[]>(kRefills);
    for (std::uint32_t id = kRefills; id > 0; --id) { refill_free_.push_back(id - 1); }
    refill_slot_.assign(kRefills, kNoSlot);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        tier_.begin_round(0);
        for (const std::uint32_t s : tier_.ring()) { ring_.push_back({s, tier_.serial(s)}); }
    }
    // Copy threads: the unpinned records' copies, and the CSF compressions of the fill and the refills.
    // A thread that fails to start leaves the destructor unrun: a copier's start stops and joins the copiers started
    // (ScopedThreads), and the agent's the copiers here.
    try {
        if (unpinned_count_ > 0 || options_.csf) {
            for (std::uint32_t i = 0; i < std::max<std::uint32_t>(1, options_.copy_threads); ++i) {
                copiers_.start([this] { copier_main(); });
            }
        }
        agent_.start([this] { agent_main(); });
    } catch (...) {
        stop_threads();
        throw;
    }
}

void HostExpertTier::stop_threads() noexcept {
    agent_.join(); // the agent first: it hands the copiers their work
    copiers_.join();
}

HostExpertTier::~HostExpertTier() {
    stop_threads();
    // A shrink's decommits and releases queued on the memory worker use this tier's unpinned buffer: they finish
    // before it goes, whichever of the two its owner destroys first (a job the worker dropped is ready, broken).
    for (std::future<void>& job : releases_) {
        if (job.valid()) { job.wait(); }
    }
    queue_.reset(); // cancels and waits for any read still in flight
    // A growth that landed but was never linked: its chunks are released here (its job has run: the worker stops
    // before the tier goes, or is waited for now).
    if (growth_.valid()) {
        try {
            const Growth landed = growth_.get();
            for (const auto& chunk : landed.chunks) { options_.release(chunk.second); }
        } catch (...) {}
    }
    // Nothing writes a slot any more: the chunks go back to the pool with what their slots hold.
    if (options_.pool) { return_to_pool(); }
}

std::int64_t HostExpertTier::controller_slot(const Chunk& chunk, std::uint32_t j) const noexcept {
    const std::uint32_t at = chunk.first + j;
    if (plan_.classes.empty()) { // the one region: the controller's slots, then the bounce slots
        return at < slot_address_.size() ? static_cast<std::int64_t>(at) : -1;
    }
    if (chunk.region == 0) { // the transit region: the ring and the prefetch list, then the bounce slots
        return at < options_.ring + options_.prefetch ? static_cast<std::int64_t>(at) : -1;
    }
    std::int64_t base = static_cast<std::int64_t>(options_.ring) + options_.prefetch;
    for (std::uint32_t r = 1; r < chunk.region; ++r) { base += static_cast<std::int64_t>(pinned_.regions[r].size()); }
    return base + at;
}

std::int32_t HostExpertTier::record_key(std::uint32_t slot) const noexcept {
    const expert_cache::SlotState state = tier_.state(slot);
    if (state != expert_cache::SlotState::kResident && state != expert_cache::SlotState::kShadow) {
        return HostSlotPool::kNoKey;
    }
    // An admission copied into a smaller class completes at finish_copies: until then its slot's bytes are not the key's.
    for (const expert_cache::AdmissionCopy& copy : tier_.copies()) {
        if (copy.to == slot) { return HostSlotPool::kNoKey; }
    }
    return static_cast<std::int32_t>(tier_.key(slot));
}

void HostExpertTier::forget_kept() noexcept {
    kept_slot_.clear();
    kept_slot_.shrink_to_fit();
    kept_key_.clear();
    kept_key_.shrink_to_fit();
}

void HostExpertTier::drop_kept(std::uint32_t slot) noexcept {
    if (slot >= kept_key_.size() || kept_key_[slot] < 0) { return; }
    kept_slot_[static_cast<std::uint32_t>(kept_key_[slot])] = -1;
    kept_key_[slot]                                       = -1;
}

void HostExpertTier::return_to_pool() noexcept {
    for (Chunk& chunk : pinned_.chunks) {
        if (chunk.memory == nullptr) { continue; }
        try {
            std::vector<std::int32_t> held(chunk.slots, HostSlotPool::kNoKey);
            for (std::uint32_t j = 0; j < chunk.slots; ++j) {
                const std::int64_t slot = controller_slot(chunk, j);
                if (slot < 0) { continue; }
                held[j] = record_key(static_cast<std::uint32_t>(slot));
                if (held[j] >= 0 && slot_compressed(static_cast<std::uint32_t>(slot))) { held[j] |= kPoolCsf; }
            }
            options_.pool->keep(chunk.memory, static_cast<std::size_t>(chunk.bytes), options_.pool_identity,
                                plan_.regions[chunk.region].pitch, std::move(held));
            chunk.memory = nullptr;
        } catch (...) {} // the chunk is released with the others (Pinned)
    }
}

const std::string& HostExpertTier::unpinned_lock_failure() const noexcept {
    static const std::string none;
    return unpinned_ ? unpinned_->lock_failure() : none;
}

const std::uint8_t* HostExpertTier::slot_bytes(std::uint32_t slot) const noexcept { return slot_address_[slot]; }

const std::uint8_t* HostExpertTier::record(std::uint32_t key) const noexcept {
    const std::int32_t slot = tier_.slot_of(key);
    return slot >= 0 ? slot_bytes(static_cast<std::uint32_t>(slot)) : nullptr;
}

const std::uint8_t* HostExpertTier::record_tagged(std::uint32_t key) const noexcept {
    const std::int32_t slot = tier_.slot_of(key);
    if (slot < 0) { return nullptr; }
    const std::uint8_t* bytes = slot_bytes(static_cast<std::uint32_t>(slot));
    return slot_compressed(static_cast<std::uint32_t>(slot)) ? ops::offloaded_moe::csf::tag(bytes) : bytes;
}

const std::uint32_t* HostExpertTier::record_csf(std::uint32_t key) const noexcept {
    const std::int32_t slot = tier_.slot_of(key);
    if (slot < 0 || !slot_compressed(static_cast<std::uint32_t>(slot))) { return nullptr; }
    return reinterpret_cast<const std::uint32_t*>(slot_bytes(static_cast<std::uint32_t>(slot)) +
                                                  ops::offloaded_moe::csf::slot_table_offset(csf_words_, csf_pitch_));
}

void HostExpertTier::mark_expanded(std::uint32_t slot) noexcept { clear_csf(slot); }

std::uint32_t HostExpertTier::csf_slots() const noexcept {
    std::uint32_t n = 0;
    for (std::size_t s = 0; slot_csf_ && s < slot_address_.size(); ++s) { n += holds_csf(static_cast<std::uint32_t>(s)) ? 1U : 0U; }
    return n;
}

std::string HostExpertTier::csf_summary() const {
    if (!slot_csf_) { return {}; }
    std::uint64_t slots = 0, compressed = 0;
    const std::uint64_t at = ops::offloaded_moe::csf::slot_table_offset(csf_words_, csf_pitch_);
    for (std::size_t s = 0; s < slot_address_.size(); ++s) {
        if (!holds_csf(static_cast<std::uint32_t>(s))) { continue; }
        ++slots;
        compressed += reinterpret_cast<const std::uint32_t*>(slot_address_[s] + at)[csf_words_ - 1];
    }
    const std::uint64_t expanded = slots * options_.csf->record_bytes();
    char text[224];
    std::snprintf(text, sizeof(text),
                  "SSD expert tier: CSF records in %llu RAM slots, %.4f of their bytes (%.2f GiB less to copy or read); "
                  "%llu records left expanded",
                  static_cast<unsigned long long>(slots),
                  expanded > 0 ? static_cast<double>(compressed) / static_cast<double>(expanded) : 1.0,
                  static_cast<double>(expanded - compressed) / static_cast<double>(1ULL << 30),
                  static_cast<unsigned long long>(csf_expanded_.load(std::memory_order_relaxed)));
    return text;
}

std::int64_t HostExpertTier::slot_at(const std::uint8_t* address) const noexcept {
    // Records of one size (CSF): the one region's chunks, the controller's slots first.
    for (const Chunk& chunk : pinned_.chunks) {
        const auto* base = reinterpret_cast<const std::uint8_t*>(chunk.memory);
        if (base == nullptr || address < base || address >= base + chunk.bytes) { continue; }
        return controller_slot(chunk, static_cast<std::uint32_t>(static_cast<std::uint64_t>(address - base) /
                                                                 plan_.regions[chunk.region].pitch));
    }
    return -1;
}

void HostExpertTier::submit(std::uint32_t key, std::uint8_t* destination, std::uint64_t tag_base,
                            DirectReadQueue::Priority priority) {
    const std::uint32_t layer = key / store_.experts(), expert = key % store_.experts();
    const auto segments = store_.segments(layer, expert);
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const auto& s = segments[i];
        queue_->submit({files_[s.file], s.offset, s.bytes, destination + s.at, priority, tag_base | i});
    }
}

// Whole records that follow each other in one file. A record split across files (one that straddles
// part files, or an expert stripe's head and tail) is read segment by segment.
bool HostExpertTier::follows(std::uint32_t before, std::uint32_t key) const {
    const auto a = store_.segments(before / store_.experts(), before % store_.experts());
    const auto b = store_.segments(key / store_.experts(), key % store_.experts());
    return a.size() == 1 && b.size() == 1 && a[0].file == b[0].file && a[0].offset + a[0].bytes == b[0].offset;
}

void HostExpertTier::submit_run(std::span<const std::pair<std::uint32_t, std::uint8_t*>> run, std::uint64_t tag) {
    DirectReadQueue::Read read;
    const auto first = store_.segments(run.front().first / store_.experts(), run.front().first % store_.experts())[0];
    read.file   = files_[first.file];
    read.offset = first.offset;
    read.tag    = tag;
    for (const auto& [key, destination] : run) {
        const auto s = store_.segments(key / store_.experts(), key % store_.experts())[0];
        read.scatter.push_back({destination + s.at, s.bytes});
        read.bytes += s.bytes;
    }
    queue_->submit(read);
    agent_run_reads_.fetch_add(1, std::memory_order_relaxed);
    agent_run_records_.fetch_add(run.size(), std::memory_order_relaxed);
}

void HostExpertTier::read_records(const std::vector<std::pair<std::uint32_t, std::uint8_t*>>& jobs) {
    // The fill is all or nothing. Its keys were placed before their reads were issued, so a failed read would
    // leave a resident key over bytes never read, which the next round's pointer table hands to the kernels and
    // the CPU arms. A scatter run fails as one read, so the keys of the whole call go back: resident slots to
    // their class's free list, unpinned records to the free records (the lowest taken first, as before).
    const auto undo = [&] {
        for (const auto& [key, destination] : jobs) {
            (void)destination;
            if (unpinned_of_[key] >= 0) {
                (void)tier_.unhold(key);
                unpinned_free_.push_back(static_cast<std::uint32_t>(unpinned_of_[key]));
                unpinned_of_[key] = -1;
            } else {
                tier_.undo_prefill(key);
            }
        }
        std::sort(unpinned_free_.begin(), unpinned_free_.end(), std::greater<>());
        ++stats_.fills_undone;
    };
    std::string stopped;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        stopped = agent_failure_;
        if (stopped.empty()) {
            prefill_jobs_.insert(prefill_jobs_.end(), jobs.begin(), jobs.end());
            prefill_pending_ += static_cast<std::uint32_t>(jobs.size());
            wake_.notify_all();
            prefill_done_.wait(lock, [&] { return prefill_pending_ == 0; });
        }
    }
    if (!stopped.empty()) { // nothing reads them: the keys go back as after a failed read
        undo();
        throw std::runtime_error("SSD tier: the read agent stopped: " + stopped);
    }
    if (prefill_failures_ != 0) {
        // The count is this call's alone (an agent that stopped meanwhile added the reads still pending): left
        // standing, it failed every later fill, the successful ones included.
        const std::uint32_t failed = std::exchange(prefill_failures_, 0U);
        undo();
        throw std::runtime_error("SSD tier: " + std::to_string(failed) +
                                 " expert records could not be read from the artifact into RAM");
    }
    stats_.prefill_reads += jobs.size();
    stats_.fill_retries   = agent_fill_retries_.load(std::memory_order_relaxed);
    stats_.run_reads      = agent_run_reads_.load(std::memory_order_relaxed);
    stats_.run_records    = agent_run_records_.load(std::memory_order_relaxed);
    stats_.csf_compressed = csf_compressed_.load(std::memory_order_relaxed);
    stats_.csf_expanded   = csf_expanded_.load(std::memory_order_relaxed);
}

std::vector<std::pair<std::uint32_t, std::uint8_t*>> HostExpertTier::slot_jobs(std::span<const std::uint32_t> ranked,
                                                                               const std::function<bool(std::uint32_t)>& skip,
                                                                               bool shadow) {
    if (!kept_slot_.empty()) {
        // A reused chunk's records: the keys this fill places (in `ranked` order, each class until its free slots run
        // out, as the loop below places them) take the slots that already hold their records, unread; the loop then
        // reads the others into the free slots left, so the fill places the same keys as one without a pool.
        std::vector<std::size_t> room(tier_.class_count());
        std::size_t left = 0;
        for (std::uint32_t c = 0; c < room.size(); ++c) {
            room[c] = tier_.free_resident(static_cast<std::uint8_t>(c));
            left += room[c];
        }
        std::vector<std::pair<std::uint32_t, std::uint32_t>> kept;
        for (const std::uint32_t key : ranked) {
            if (left == 0) { break; }
            if ((skip && skip(key)) || tier_.host_copy(key) || tier_.held(key)) { continue; }
            const std::uint8_t c = tier_.class_of(key);
            if (room[c] == 0) { continue; }
            --room[c];
            --left;
            if (kept_slot_[key] >= 0) { kept.emplace_back(key, static_cast<std::uint32_t>(kept_slot_[key])); }
        }
        for (const std::uint32_t key : tier_.prefill_kept(kept, shadow)) {
            drop_kept(static_cast<std::uint32_t>(kept_slot_[key])); // the slot now holds it for this tier
            ++stats_.kept;
        }
    }
    std::vector<std::pair<std::uint32_t, std::uint8_t*>> jobs;
    for (const std::uint32_t key : ranked) {
        if (!tier_.has_free_resident()) { break; }
        if (skip && skip(key)) { continue; }
        std::int32_t slot = -1;
        const bool placed = shadow ? tier_.prefill_shadow(key, slot) : tier_.prefill(key, slot);
        if (!placed) { continue; } // already has a host copy
        drop_kept(static_cast<std::uint32_t>(slot)); // this read overwrites what the slot held
        clear_csf(static_cast<std::uint32_t>(slot)); // compressed again once read (CSF)
        jobs.emplace_back(key, const_cast<std::uint8_t*>(slot_bytes(static_cast<std::uint32_t>(slot))));
    }
    return jobs;
}

std::uint32_t HostExpertTier::prefill(std::span<const std::uint32_t> ranked,
                                      const std::function<bool(std::uint32_t)>& skip) {
    const std::uint64_t kept_before = stats_.kept;
    const auto jobs                 = slot_jobs(ranked, skip);
    const auto kept                 = static_cast<std::uint32_t>(stats_.kept - kept_before);
    // A reused pool's fill reads few records, too few to measure the drive: the rate of the largest fill it saw.
    // (of this artifact's records on these files: another source's rate is no estimate of this one's).
    const std::string rate_key = options_.pool ? read_rate_key(options_.pool_identity, store_) : std::string();
    if (options_.pool && read_rate_ <= 0) {
        if (const auto rate = options_.pool->read_rate(rate_key, jobs.size())) { read_rate_ = *rate; }
    }
    if (jobs.empty()) { return kept; }
    const auto start = std::chrono::steady_clock::now();
    read_records(jobs);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (seconds > 0) {
        const double rate = static_cast<double>(jobs.size()) * static_cast<double>(store_.record_bytes()) / seconds;
        if (!options_.pool || !options_.pool->read_rate(rate_key, jobs.size())) { read_rate_ = rate; }
        if (options_.pool) { options_.pool->note_read_rate(rate_key, rate, jobs.size()); }
    }
    return kept + static_cast<std::uint32_t>(jobs.size());
}

HostExpertTier::SeedRefill HostExpertTier::refill_over_seeds(std::span<const std::uint32_t> ranked,
                                                             const std::function<bool(std::uint32_t)>& in_vram) {
    SeedRefill out;
    if (!in_vram) { return out; }
    const std::size_t classes = tier_.class_count();
    // Each class's keys the fill places (prefill's own test, HostTier::placeable), less the free slots it has.
    const auto wanting = [&] {
        std::vector<std::int64_t> want(classes, 0);
        for (const std::uint32_t key : ranked) {
            if (key < keys() && !in_vram(key) && tier_.placeable(key)) { ++want[tier_.class_of(key)]; }
        }
        return want;
    };
    std::vector<std::int64_t> need = wanting();
    for (std::uint32_t c = 0; c < classes; ++c) {
        need[c] -= static_cast<std::int64_t>(tier_.free_resident(static_cast<std::uint8_t>(c)));
    }
    // The most-used copies give their slots first: the least-used stay, as prefill_shadows would place them.
    for (const std::uint32_t key : ranked) {
        if (key >= keys() || !in_vram(key)) { continue; }
        std::int64_t& left = need[tier_.class_of(key)];
        if (left > 0 && tier_.release_shadow(key)) {
            --left;
            ++out.released;
        }
    }
    out.refilled = prefill(ranked, in_vram);
    // No ranked key stays on the SSD while its class keeps a shadow (one of a seed `ranked` does not name, or
    // whose slot the loop above could not take): that class's shadows go and it is filled again.
    const std::vector<std::int64_t> still = wanting();
    std::uint32_t again                    = 0;
    for (std::uint32_t c = 0; c < classes; ++c) {
        if (still[c] > 0 && tier_.shadows_in(static_cast<std::uint8_t>(c)) > 0) {
            again += tier_.release_shadows(static_cast<std::uint8_t>(c));
        }
    }
    if (again > 0) {
        out.released += again;
        out.refilled += prefill(ranked, in_vram);
    }
    return out;
}

bool HostExpertTier::refill_within(double seconds) const noexcept {
    if (read_rate_ <= 0) { return true; }
    const double queued = static_cast<double>(kRefills - refill_free_.size()) + 1.0;
    return queued * static_cast<double>(store_.record_bytes()) / read_rate_ <= seconds;
}

std::uint32_t HostExpertTier::prefill_shadows(std::span<const std::uint32_t> ranked) {
    const std::uint64_t kept_before = stats_.kept;
    const auto jobs                 = slot_jobs(ranked, {}, true);
    const auto kept                 = static_cast<std::uint32_t>(stats_.kept - kept_before);
    if (jobs.empty()) { return kept; }
    read_records(jobs);
    return kept + static_cast<std::uint32_t>(jobs.size());
}

std::uint32_t HostExpertTier::fill_unpinned(std::span<const std::uint32_t> ranked,
                                            const std::function<bool(std::uint32_t)>& skip) {
    std::vector<std::pair<std::uint32_t, std::uint8_t*>> jobs;
    for (const std::uint32_t key : ranked) {
        if (unpinned_free_.empty()) { break; }
        if (tier_.host_copy(key) || tier_.held(key) || (skip && skip(key))) { continue; }
        const std::uint32_t index = unpinned_free_.back();
        unpinned_free_.pop_back();
        unpinned_of_[key] = static_cast<std::int32_t>(index);
        (void)tier_.hold(key);
        jobs.emplace_back(key, reinterpret_cast<std::uint8_t*>(unpinned_->data()) +
                                   static_cast<std::size_t>(index) * store_.record_bytes());
    }
    if (jobs.empty()) { return 0; }
    read_records(jobs);
    return static_cast<std::uint32_t>(jobs.size());
}

// ---- RAM resize

std::int64_t HostExpertTier::chunk_base(const Chunk& chunk) const noexcept {
    if (plan_.classes.empty()) { // the one region: the controller's slots, then the bounce slots
        return chunk.first + chunk.slots <= tier_.config().slots ? static_cast<std::int64_t>(chunk.first) : -1;
    }
    if (chunk.region == 0) { return -1; } // the transit slots: the ring, the prefetch list, the bounce slots
    std::int64_t base = static_cast<std::int64_t>(options_.ring) + options_.prefetch;
    for (std::uint32_t r = 1; r < chunk.region; ++r) { base += static_cast<std::int64_t>(pinned_.regions[r].size()); }
    return base + chunk.first;
}

std::vector<std::size_t> HostExpertTier::shrink_order() const {
    // Slots an issued refill may still read into (queued or in flight): their chunks stay.
    std::vector<std::uint8_t> refilling(slot_address_.size(), 0);
    for (std::uint32_t id = 0; id < kRefills; ++id) {
        if (refill_slot_[id] != kNoSlot && refill_state_[id].load(std::memory_order_acquire) == 0) {
            refilling[refill_slot_[id]] = 1;
        }
    }
    std::vector<std::pair<double, std::size_t>> order;
    for (std::size_t i = 0; i < pinned_.chunks.size(); ++i) {
        const Chunk& chunk       = pinned_.chunks[i];
        const std::int64_t first = chunk_base(chunk);
        if (chunk.memory == nullptr || first < 0) { continue; }
        double value = 0;
        bool busy    = false;
        for (std::uint32_t j = 0; j < chunk.slots; ++j) {
            const auto s = static_cast<std::uint32_t>(first) + j;
            busy         = busy || refilling[s] != 0;
            // A shadow's key stays readable in VRAM; free and listed slots hold nothing (a listed slot's replacement
            // evicts the lowest-ranked residents, the least any chunk costs).
            if (tier_.state(s) == expert_cache::SlotState::kResident) { value += tier_.lfu().value(tier_.key(s)); }
        }
        if (!busy) { order.emplace_back(value, i); }
    }
    std::sort(order.begin(), order.end(),
              [](const auto& a, const auto& b) { return a.first < b.first || (a.first == b.first && a.second > b.second); });
    std::vector<std::size_t> out;
    for (const auto& [value, i] : order) { out.push_back(i); }
    return out;
}

std::vector<std::uint32_t> HostExpertTier::ranked_without_copy() const {
    std::vector<std::uint32_t> ranked;
    for (std::uint32_t key = 0; key < keys(); ++key) {
        if (!tier_.host_copy(key) && !tier_.held(key)) { ranked.push_back(key); }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [&](std::uint32_t a, std::uint32_t b) { return tier_.lfu().value(a) > tier_.lfu().value(b); });
    return ranked;
}

void HostExpertTier::shrink(std::uint64_t bytes, HostMemoryWorker& worker) {
    if (releasing()) { throw std::logic_error("SSD tier: overlapping RAM shrinks"); }
    released_bytes_ = 0;
    if (round_open()) { throw std::logic_error("SSD tier: a RAM shrink with a round open"); }
    if (growth_.valid()) { throw std::logic_error("SSD tier: a RAM shrink while a growth is under way"); }
    forget_kept();
    settle_fills(); // their records and ring slots are settled before any is given back
    if (bytes == 0) { return; }
    // A stopped agent's reads may still land in a slot or a record (nothing tracks them any more): none is given back.
    if (!failure().empty()) { return; }
    // The last round's demands, fetches and their copies land first (a fetch's copy is a ticket in flight); then no
    // read or copy into a slot or a record is left but the stream's (into lent slots) and the refills' (shrink_order).
    drain();
    {
        std::lock_guard<std::mutex> lock(copy_mutex_);
        if (!copies_.empty() || !compressions_.empty()) { return; } // not provably quiet
    }
    // At most one job per tier. Allocate both future slots before retirement,
    // even for a pinned-only tier or a partial release spanning both tiers.
    releases_.reserve(2);
    const auto scheduled = shrink_unpinned(bytes, worker);
    if (scheduled < bytes) { released_bytes_ = shrink_pinned(bytes - scheduled, worker); }
}

std::uint64_t HostExpertTier::shrink_unpinned(std::uint64_t bytes, HostMemoryWorker& worker) {
    if (!unpinned_) { return 0; }
    const std::uint64_t record = store_.record_bytes();
    // Every allocation comes first: one failing (under the very memory pressure a shrink answers) leaves the records
    // as they were, never one off the free list or its key and not yet decommitted or listed as such.
    // The lowest-ranked held keys' records, ties to the later filled (the startup fill takes the best first): read only
    // past the free records.
    std::vector<std::uint32_t> held;
    if (static_cast<std::uint64_t>(refused_.size() + unpinned_free_.size()) * record < bytes) {
        for (std::uint32_t key = 0; key < keys(); ++key) {
            if (unpinned_of_[key] >= 0) { held.push_back(key); }
        }
        std::sort(held.begin(), held.end(), [&](std::uint32_t a, std::uint32_t b) {
            const double va = tier_.lfu().value(a), vb = tier_.lfu().value(b);
            return va < vb || (va == vb && unpinned_of_[a] > unpinned_of_[b]);
        });
    }
    const std::size_t most = refused_.size() + unpinned_free_.size() + held.size();
    std::vector<std::uint32_t> given; // record indices
    given.reserve(most);
    discards_.reserve(most);
    refused_.reserve(most);
    unpinned_decommitted_.reserve(unpinned_decommitted_.size() + most);
    std::uint64_t released = 0;
    while (released < bytes && !refused_.empty()) {
        given.push_back(refused_.back());
        refused_.pop_back();
        released += record;
    }
    while (released < bytes && !unpinned_free_.empty()) {
        given.push_back(unpinned_free_.back());
        unpinned_free_.pop_back();
        released += record;
    }
    if (released < bytes) {
        for (const std::uint32_t key : held) {
            if (released >= bytes) { break; }
            // A key the VRAM policy has queued for a frame, or whose promotion's copy has not been published, keeps
            // its record (HostTier::held_pinned): the load reads it, and no slot pin stands for a record.
            if (!tier_.unhold(key)) { continue; }
            given.push_back(static_cast<std::uint32_t>(unpinned_of_[key]));
            unpinned_of_[key] = -1;
            released += record;
        }
    }
    // Neighbouring records are decommitted as one range, on the worker: nothing reads them any more (their keys left
    // the records), and a later growth's commit of the same pages runs after it there.
    std::sort(given.begin(), given.end());
    for (std::size_t i = 0; i < given.size();) {
        std::size_t end = i + 1;
        while (end < given.size() && given[end] == given[end - 1] + 1) { ++end; }
        discards_.push_back({given[i], given[end - 1] + 1});
        i = end;
    }
    if (!discards_.empty()) {
        const auto decommit = [this, record]() noexcept {
            for (auto& range : discards_) {
                range.result = unpinned_->decommit(range.first * record, (range.end - range.first) * record);
            }
        };
        // All destination lists have room even if the worker cannot allocate a job.
        try { releases_.push_back(worker.post(decommit)); }
        catch (...) { decommit(); }
    }
    return released;
}

std::uint64_t HostExpertTier::shrink_pinned(std::uint64_t bytes, HostMemoryWorker& worker) {
    std::uint64_t released = 0;
    // The loop's own lists allocated before the first chunk leaves (as shrink_unpinned's); a retirement that throws
    // (HostTier allocates) still hands the chunks already retired to the free job and refreshes the ring below.
    const std::vector<std::size_t> order = shrink_order();
    std::vector<void*> memory;
    memory.reserve(order.size());
    std::uint32_t widest = 0;
    for (const std::size_t i : order) { widest = std::max(widest, pinned_.chunks[i].slots); }
    std::vector<std::uint32_t> slots;
    slots.reserve(widest);
    const auto settle = [&] {
        if (!memory.empty()) {
            // The device has completed every kernel that read the slots (the caller's guarantee) and the next round
            // reads the record table without them.
            const auto free_chunks = [release = options_.release, memory = std::move(memory)] {
                for (void* p : memory) { release(p); }
            };
            // A job the worker could not take runs here instead: the chunks already left the tier, so their memory
            // goes.
            std::future<void> job;
            try {
                job = worker.post(free_chunks);
            } catch (...) { free_chunks(); }
            if (job.valid()) { releases_.push_back(std::move(job)); }
        }
        if (released > 0) {
            // The ring lost slots: the agent's copy follows (no round is open, so no ticket holds a ring slot; the
            // ring keeps its length, so its copy reuses its storage).
            std::lock_guard<std::mutex> lock(mutex_);
            ring_.clear();
            for (const std::uint32_t s : tier_.ring()) { ring_.push_back({s, tier_.serial(s)}); }
            holding_.clear();
        }
    };
    try {
        for (const std::size_t i : order) {
            if (released >= bytes) { break; }
            Chunk& chunk               = pinned_.chunks[i];
            const std::uint64_t active = tier_.config().slots - tier_.retired();
            if (active < static_cast<std::uint64_t>(options_.min_slots) + chunk.slots) { continue; }
            const auto first = static_cast<std::uint32_t>(chunk_base(chunk));
            slots.clear();
            for (std::uint32_t j = 0; j < chunk.slots; ++j) { slots.push_back(first + j); }
            if (!tier_.retire(slots)) { continue; } // a pinned or lent slot, or no replacement for a list's
            memory.push_back(chunk.memory);
            chunk.memory = nullptr;
            for (std::uint32_t j = 0; j < chunk.slots; ++j) {
                slot_address_[first + j]                       = nullptr;
                pinned_.regions[chunk.region][chunk.first + j] = nullptr;
            }
            pinned_.slots -= chunk.slots;
            pinned_.bytes -= chunk.bytes;
            released += chunk.bytes;
        }
    } catch (...) {
        settle();
        throw;
    }
    settle();
    return released;
}

bool HostExpertTier::releasing() {
    std::erase_if(releases_, [](std::future<void>& job) {
        if (!ready(job)) { return false; }
        job.get();
        return true;
    });
    if (!releases_.empty()) { return true; }
    // A refused discard can have unlocked pages. Quarantine the whole
    // range until another shrink succeeds. No reuse or growth credit yet.
    for (const auto& range : discards_) {
        const bool gone = range.result == ResidentHostBuffer::Disposition::Released;
        auto& destination = gone ? unpinned_decommitted_ : refused_;
        for (auto i = range.first; i < range.end; ++i) { destination.push_back(i); }
        if (gone) { released_bytes_ += (range.end - range.first) * store_.record_bytes(); }
    }
    discards_.clear();
    return false;
}

std::uint64_t HostExpertTier::begin_growth(std::uint64_t bytes, HostMemoryWorker& worker) {
    if (growth_.valid() || releasing()) { return 0; }
    std::vector<std::pair<std::size_t, std::uint64_t>> chunks; // index, bytes
    std::uint64_t asked = 0;
    for (std::size_t i = 0; i < pinned_.chunks.size(); ++i) {
        const Chunk& chunk = pinned_.chunks[i];
        if (chunk.memory != nullptr || asked + chunk.bytes > bytes) { continue; }
        chunks.emplace_back(i, chunk.bytes);
        asked += chunk.bytes;
    }
    // Then the lowest decommitted records, neighbouring ones committed as one range.
    struct Range {
        std::size_t offset = 0, length = 0;
        std::uint32_t records = 0;
    };
    std::vector<Range> ranges;
    const std::uint64_t record = store_.record_bytes();
    if (unpinned_ && !unpinned_decommitted_.empty() && asked < bytes) {
        auto& gone = unpinned_decommitted_;
        std::sort(gone.begin(), gone.end());
        const auto take = static_cast<std::size_t>(std::min<std::uint64_t>(gone.size(), (bytes - asked) / record));
        // Allocated before the records leave `gone`: past here nothing throws until the post, whose catch puts them back.
        ranges.reserve(take);
        recommitting_.reserve(take);
        recommitting_.assign(gone.begin(), gone.begin() + static_cast<std::ptrdiff_t>(take));
        gone.erase(gone.begin(), gone.begin() + static_cast<std::ptrdiff_t>(take));
        for (std::size_t i = 0; i < take;) {
            std::size_t end = i + 1;
            while (end < take && recommitting_[end] == recommitting_[end - 1] + 1) { ++end; }
            ranges.push_back({static_cast<std::size_t>(recommitting_[i] * record), static_cast<std::size_t>((end - i) * record),
                              static_cast<std::uint32_t>(end - i)});
            i = end;
        }
        asked += take * record;
    }
    if (chunks.empty() && ranges.empty()) { return 0; }
    const bool pins_chunks = !chunks.empty();
    try {
        growth_ = worker.post([allocate = options_.allocate, release = options_.release, chunks = std::move(chunks),
                               buffer = unpinned_.get(), ranges = std::move(ranges)] {
            Growth out;
            // Every chunk obtained is in out.chunks before anything else can throw (the bookkeeping is reserved first),
            // and a failure anywhere gives all of them back: none is linked yet, so nothing else owns them.
            try {
                out.chunks.reserve(chunks.size());
                for (const auto& [index, length] : chunks) {
                    auto* p = static_cast<std::byte*>(allocate(static_cast<std::size_t>(length)));
                    if (p == nullptr) { break; } // the OS refuses to page-lock more now
                    out.chunks.emplace_back(index, p);
                    if (reinterpret_cast<std::uintptr_t>(p) % DirectReadQueue::kAlignment != 0) {
                        throw std::runtime_error("SSD tier: expert slots must be 4 KiB-aligned");
                    }
                }
                for (const Range& range : ranges) {
                    if (!buffer->recommit(range.offset, range.length)) { break; } // the OS refuses to commit more now
                    out.records += range.records;
                }
            } catch (...) {
                for (const auto& chunk : out.chunks) { release(chunk.second); }
                throw;
            }
            return out;
        });
    } catch (...) {
        // A growth the worker could not take (an allocation failing under memory pressure) did not start: its records
        // stay decommitted, as link_growth leaves those of a growth that failed, and the RAM monitor hears that the
        // tier took nothing (a refused growth: the next attempt waits longer).
        unpinned_decommitted_.insert(unpinned_decommitted_.end(), recommitting_.begin(), recommitting_.end());
        recommitting_.clear();
        return 0;
    }
    growth_pins_chunks_ = pins_chunks;
    return asked;
}

std::uint64_t HostExpertTier::link_growth() {
    if (!growth_.valid()) { return 0; }
    if (round_open()) { throw std::logic_error("SSD tier: a RAM growth linked with a round open"); }
    forget_kept();
    Growth grown;
    try {
        grown = growth_.get();
    } catch (...) {
        unpinned_decommitted_.insert(unpinned_decommitted_.end(), recommitting_.begin(), recommitting_.end());
        recommitting_.clear();
        throw;
    }
    // The records committed again are free (the lowest taken first); the rest stay decommitted.
    const auto committed = std::min<std::size_t>(grown.records, recommitting_.size());
    // This function's own allocations before the first chunk is linked: a failure here gives the grown chunks back
    // and lists the records as decommitted, as a failed growth does (those the worker committed again are committed
    // once more by a later growth, which commit allows). The decommitted list first: the rollback inserts into it.
    std::vector<std::uint32_t> slots;
    try {
        unpinned_decommitted_.reserve(unpinned_decommitted_.size() + recommitting_.size());
        std::uint32_t widest = 0;
        for (const auto& grown_chunk : grown.chunks) {
            widest = std::max(widest, pinned_.chunks[grown_chunk.first].slots);
        }
        slots.reserve(widest);
        unpinned_free_.reserve(unpinned_free_.size() + committed);
    } catch (...) {
        for (const auto& grown_chunk : grown.chunks) { options_.release(grown_chunk.second); }
        unpinned_decommitted_.insert(unpinned_decommitted_.end(), recommitting_.begin(), recommitting_.end());
        recommitting_.clear();
        throw;
    }
    std::uint64_t linked = 0;
    for (const auto& [index, p] : grown.chunks) {
        Chunk& chunk              = pinned_.chunks[index];
        chunk.memory              = p;
        const std::uint64_t pitch = plan_.regions[chunk.region].pitch;
        const auto first          = static_cast<std::uint32_t>(chunk_base(chunk));
        slots.clear();
        for (std::uint32_t j = 0; j < chunk.slots; ++j) {
            auto* at = reinterpret_cast<std::uint8_t*>(p) + static_cast<std::size_t>(j * pitch);
            pinned_.regions[chunk.region][chunk.first + j] = at;
            slot_address_[first + j]                       = at;
            slots.push_back(first + j);
            clear_csf(first + j);
        }
        tier_.restore(slots);
        pinned_.slots += chunk.slots;
        pinned_.bytes += chunk.bytes;
        linked += chunk.bytes;
    }
    unpinned_free_.insert(unpinned_free_.end(), recommitting_.begin(), recommitting_.begin() + static_cast<std::ptrdiff_t>(committed));
    std::sort(unpinned_free_.begin(), unpinned_free_.end(), std::greater<>());
    unpinned_decommitted_.insert(unpinned_decommitted_.end(), recommitting_.begin() + static_cast<std::ptrdiff_t>(committed),
                                 recommitting_.end());
    recommitting_.clear();
    linked += committed * store_.record_bytes();
    room_unfilled_ = room_unfilled_ || linked > 0;
    return linked;
}

std::uint32_t HostExpertTier::fill_room(const std::function<bool(std::uint32_t)>& skip, std::uint64_t max_bytes) {
    if (!room_unfilled_) { return 0; }
    if (round_open()) { throw std::logic_error("SSD tier: a RAM fill with a round open"); }
    settle_fills();
    // This call's piece: the best-ranked keys the free slots of their size, then the free records, can take (what
    // slot_jobs and fill_unpinned place from the whole ranking), at most max_bytes of records and at least one.
    const std::vector<std::uint32_t> ranked = ranked_without_copy();
    const std::uint64_t most = std::max<std::uint64_t>(1, max_bytes / store_.record_bytes());
    std::vector<std::size_t> room(tier_.class_count());
    for (std::uint32_t c = 0; c < room.size(); ++c) { room[c] = tier_.free_resident(static_cast<std::uint8_t>(c)); }
    std::size_t records = unpinned_free_.size();
    std::vector<std::uint32_t> piece;
    bool more = false;
    for (const std::uint32_t key : ranked) {
        if (skip && skip(key)) { continue; }
        std::size_t& slots = room[tier_.class_of(key)];
        if (slots == 0 && records == 0) { continue; }
        if (piece.size() >= most) {
            more = true;
            break;
        }
        --(slots != 0 ? slots : records);
        piece.push_back(key);
    }
    std::uint32_t filled = 0;
    try {
        if (const auto jobs = slot_jobs(piece, skip); !jobs.empty()) {
            read_records(jobs);
            filled += static_cast<std::uint32_t>(jobs.size());
        }
        filled += fill_unpinned(piece, skip);
    } catch (...) {
        room_unfilled_ = true; // the failed piece went back whole (read_records): a later call reads it again
        throw;
    }
    room_unfilled_ = more;
    return filled;
}

std::uint64_t HostExpertTier::shrinkable_bytes() const {
    std::uint64_t bytes = static_cast<std::uint64_t>(unpinned_count_ - unpinned_decommitted_.size()) * store_.record_bytes();
    // The chunks shrink would retire, in its order: each with those before it.
    std::vector<std::uint32_t> retiring;
    std::uint64_t active = tier_.config().slots - tier_.retired();
    for (const std::size_t i : shrink_order()) {
        const Chunk& chunk = pinned_.chunks[i];
        if (active < static_cast<std::uint64_t>(options_.min_slots) + chunk.slots) { continue; }
        const std::size_t before = retiring.size();
        const auto first         = static_cast<std::uint32_t>(chunk_base(chunk));
        for (std::uint32_t j = 0; j < chunk.slots; ++j) { retiring.push_back(first + j); }
        if (!tier_.retirable(retiring)) {
            retiring.resize(before);
            continue;
        }
        active -= chunk.slots;
        bytes += chunk.bytes;
    }
    return bytes;
}

std::uint64_t HostExpertTier::growable_bytes() const noexcept {
    std::uint64_t bytes = static_cast<std::uint64_t>(unpinned_decommitted_.size()) * store_.record_bytes();
    for (const Chunk& chunk : pinned_.chunks) { bytes += chunk.memory == nullptr ? chunk.bytes : 0; }
    return bytes;
}

std::uint64_t HostExpertTier::retired_chunk_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const Chunk& chunk : pinned_.chunks) { bytes += chunk.memory == nullptr ? chunk.bytes : 0; }
    return bytes;
}

std::uint64_t HostExpertTier::largest_chunk_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const Chunk& chunk : pinned_.chunks) { bytes = std::max(bytes, chunk.bytes); }
    return bytes;
}

void HostExpertTier::drain() {
    while (in_flight_.load(std::memory_order_acquire) != 0) { std::this_thread::yield(); }
}

void HostExpertTier::begin_round(std::uint32_t allowance) {
    forget_kept(); // rounds reuse slots: what a reused chunk held is known only before the first
    drain();
    // The record fills started at an earlier boundary: their keys are held now and their ring slots come back once
    // their copies have finished (they run behind every other copy and nothing waits for them); otherwise they keep
    // their slots another round, and only after kFillRounds boundaries does one wait for them (helping copy).
    if (!fills_pending_.empty()) {
        bool done = false;
        {
            std::lock_guard<std::mutex> lock(copy_mutex_);
            done = fills_left_ == 0;
        }
        if (done || ++fill_rounds_ >= kFillRounds) { settle_fills(); }
    }
    const std::uint32_t count = std::min(ticket_count_.load(std::memory_order_acquire), ticket_capacity_);
    std::vector<expert_cache::Landing> landings;
    for (std::uint32_t t = 0; t < count; ++t) {
        Ticket& ticket = tickets_[t];
        round_ticket_of_key_[ticket.key].store(0, std::memory_order_release);
        // A copied unpinned record is not admitted: its key keeps the unpinned record.
        if (ticket.state.load(std::memory_order_acquire) == 1 && !ticket.resident && !ticket.recycled &&
            ticket.copy_from == nullptr) {
            landings.push_back({ticket.slot, ticket.serial, ticket.key});
        }
    }
    const std::size_t admitted = tier_.admit(landings, false);
    stats_.admitted += admitted;
    stats_.discarded += landings.size() - admitted;
    // Landings admitted into a class of smaller records are copied there from their ring slots (the
    // agent is drained, and the ring is handed out again only below).
    if (!tier_.copies().empty()) {
        std::vector<Copy> batch;
        for (const expert_cache::AdmissionCopy& a : tier_.copies()) {
            batch.push_back({.destination = slot_address_[a.to],
                             .source      = slot_address_[a.from],
                             .bytes       = static_cast<std::size_t>(store_.record_bytes(a.key / store_.experts()))});
        }
        run_copies(batch);
        tier_.finish_copies();
        stats_.copied_admissions += batch.size();
    }
    start_fills(landings, count); // what no slot admitted, into free unpinned records
    // The demotion list refills at every boundary (design §19.3.7 §4.8): without it the first 32
    // demotions used it up, after which every VRAM victim without a host copy was dropped to the
    // SSD and the eviction gate refused demotion-worthy victims outright (T6).
    tier_.replenish_demotion_list();
    stats_.demand_reads    = agent_reads_.load(std::memory_order_relaxed);
    stats_.demand_failures = agent_failures_.load(std::memory_order_relaxed);
    stats_.read_ns         = agent_read_ns_.load(std::memory_order_relaxed);
    stats_.fetch_requests  = agent_fetch_requests_.load(std::memory_order_relaxed);
    stats_.fetch_records   = agent_fetch_records_.load(std::memory_order_relaxed);
    stats_.fetch_from_ram  = agent_fetch_from_ram_.load(std::memory_order_relaxed);
    stats_.run_reads       = agent_run_reads_.load(std::memory_order_relaxed);
    stats_.run_records     = agent_run_records_.load(std::memory_order_relaxed);
    stats_.run_splits      = agent_run_splits_.load(std::memory_order_relaxed);
    stats_.stream_reads    = agent_stream_reads_.load(std::memory_order_relaxed);
    stats_.stream_failures = agent_stream_failures_.load(std::memory_order_relaxed);
    stats_.unpinned_served = unpinned_served_.load(std::memory_order_relaxed);
    stats_.unpinned_copies = unpinned_copies_.load(std::memory_order_relaxed);
    stats_.csf_compressed  = csf_compressed_.load(std::memory_order_relaxed);
    stats_.csf_expanded    = csf_expanded_.load(std::memory_order_relaxed);
    stats_.csf_fetch_expansions = csf_fetch_expansions_.load(std::memory_order_relaxed);
    tier_.begin_round(allowance);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ring_.clear();
        for (const std::uint32_t s : tier_.ring()) {
            // A record fill still copies from it: it sits this round out.
            if (std::find(fill_slots_.begin(), fill_slots_.end(), s) != fill_slots_.end()) { continue; }
            ring_.push_back({s, tier_.serial(s)});
        }
        holding_.clear();
        ticket_count_.store(0, std::memory_order_release);
        ++round_;
        open_ = true;
    }
    wake_.notify_all();
}

void HostExpertTier::set_in_vram(std::span<const std::int32_t> frames) {
    if (options_.fetch == nullptr || options_.ahead == 0) { return; }
    if (frames.size() != keys()) { throw std::invalid_argument("host expert tier: a table of VRAM frames has one entry a key"); }
    std::vector<bool> held(frames.size());
    for (std::size_t k = 0; k < frames.size(); ++k) { held[k] = frames[k] >= 0; }
    const std::lock_guard<std::mutex> lock(mutex_);
    in_vram_.swap(held);
}

void HostExpertTier::start_fills(std::span<const expert_cache::Landing> landings, std::uint32_t used) {
    if (!unpinned_ || unpinned_free_.empty() || landings.empty() || used >= options_.ring || !fills_pending_.empty()) {
        return; // one batch at a time: an unfinished one keeps its ring slots
    }
    std::vector<const expert_cache::Landing*> wanted;
    for (const expert_cache::Landing& landing : landings) {
        // Its ring slot still holds the record as read (current serial, expanded), and no slot or record holds the key.
        if (tier_.host_copy(landing.key) || tier_.held(landing.key) || tier_.serial(landing.slot) != landing.serial ||
            slot_compressed(landing.slot)) {
            continue;
        }
        wanted.push_back(&landing);
    }
    std::stable_sort(wanted.begin(), wanted.end(), [&](const expert_cache::Landing* a, const expert_cache::Landing* b) {
        return tier_.lfu().value(a->key) > tier_.lfu().value(b->key);
    });
    const std::size_t cap = std::min({wanted.size(), unpinned_free_.size(),
                                      static_cast<std::size_t>(std::max<std::uint32_t>(1, options_.ring / 16)),
                                      static_cast<std::size_t>((options_.ring - used) / 2U)});
    if (cap == 0) { return; }
    {
        std::lock_guard<std::mutex> lock(copy_mutex_);
        for (std::size_t i = 0; i < cap; ++i) {
            const expert_cache::Landing& landing = *wanted[i];
            const std::uint32_t record           = unpinned_free_.back();
            unpinned_free_.pop_back();
            fills_pending_.push_back({landing.key, record});
            fill_slots_.push_back(landing.slot);
            fills_.push_back({.destination = reinterpret_cast<std::uint8_t*>(unpinned_->data()) +
                                             static_cast<std::size_t>(record) * store_.record_bytes(),
                              .source      = slot_address_[landing.slot],
                              .left        = &fills_left_,
                              .bytes       = static_cast<std::size_t>(store_.record_bytes(landing.key / store_.experts())),
                              .kind        = Copy::Kind::kStream});
            ++fills_left_;
        }
    }
    copy_wake_.notify_all();
}

void HostExpertTier::settle_fills() {
    if (fills_pending_.empty()) { return; }
    {
        std::unique_lock<std::mutex> lock(copy_mutex_);
        // Copies the threads have not started run here (normally every one finished during the round).
        while (!fills_.empty()) {
            const Copy copy = fills_.front();
            fills_.pop_front();
            lock.unlock();
            finish_copy(copy);
            lock.lock();
        }
        copy_done_.wait(lock, [&] { return fills_left_ == 0; });
    }
    for (const RecordFill& fill : fills_pending_) {
        // A slot (an admission, a prefill) or another record (fill_room) may have taken the key meanwhile.
        if (tier_.host_copy(fill.key) || !tier_.hold(fill.key)) {
            unpinned_free_.push_back(fill.record);
            continue;
        }
        unpinned_of_[fill.key] = static_cast<std::int32_t>(fill.record);
        ++stats_.record_fills;
    }
    std::sort(unpinned_free_.begin(), unpinned_free_.end(), std::greater<>()); // the lowest is taken first
    fills_pending_.clear();
    fill_slots_.clear();
    fill_rounds_ = 0;
}

void HostExpertTier::end_round() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ = false;
}

std::uint32_t HostExpertTier::new_ticket(std::uint32_t key, std::int32_t fetch) {
    const std::uint32_t t = ticket_count_.fetch_add(1, std::memory_order_acq_rel);
    if (t >= ticket_capacity_) { return kNoTicket; }
    Ticket& ticket = tickets_[t];
    ticket.key       = key;
    ticket.resident  = false;
    ticket.recycled  = false;
    ticket.fetch     = fetch;
    ticket.copy_from = nullptr;
    ticket.bytes     = nullptr;
    ticket.holders.store(fetch >= 0 ? kDeviceHolder : kCpuHolder, std::memory_order_relaxed);
    ticket.status.store(0, std::memory_order_relaxed);
    ticket.expand    = false;
    // The key's round ticket is published last, on every path: a CPU demand on another thread that finds it
    // (demand) reads its fields and state, which belong to this use only once they are written (indices
    // recycle each round, so the fields still hold the last use's values until then).
    const auto publish = [&] { round_ticket_of_key_[key].store(t + 1, std::memory_order_release); };
    if (const std::int32_t slot = tier_.slot_of(key); slot >= 0) { // already in RAM: nothing to read
        const auto s = static_cast<std::uint32_t>(slot);
        if (fetch >= 0 && slot_compressed(s)) {
            // A compressed record for the device's fetch (its stage reads expanded records): expanded into a ring
            // slot by a copy thread, never admitted.
            ticket.copy_from = slot_bytes(s);
            ticket.expand    = true;
            ticket.state.store(0, std::memory_order_relaxed);
            in_flight_.fetch_add(1, std::memory_order_acq_rel);
            publish();
            return t;
        }
        ticket.slot     = s;
        ticket.bytes    = slot_compressed(s) ? ops::offloaded_moe::csf::tag(slot_bytes(s)) : slot_bytes(s);
        ticket.resident = true;
        ticket.state.store(1, std::memory_order_release);
        publish();
        return t;
    }
    if (const std::uint8_t* unpinned = unpinned_record(key); unpinned != nullptr) {
        if (fetch < 0) { // the CPU reads it in place
            ticket.bytes    = unpinned;
            ticket.resident = true;
            unpinned_served_.fetch_add(1, std::memory_order_relaxed);
            ticket.state.store(1, std::memory_order_release);
            publish();
            return t;
        }
        ticket.copy_from = unpinned; // the device reads pinned memory only: a ring slot takes a copy
    }
    ticket.state.store(0, std::memory_order_relaxed);
    in_flight_.fetch_add(1, std::memory_order_acq_rel);
    publish();
    return t;
}

std::uint32_t HostExpertTier::lend_stream(std::uint32_t n) {
    const std::uint32_t total = std::min(n, options_.stream);
    // A class's share of the loan by its layers, as its RAM is (each layer the same share): the loan takes the
    // free slots the RAM plan left for it instead of evicting RAM-only experts.
    std::vector<std::uint32_t> per_class(tier_.class_count(), 0);
    for (std::size_t c = 0; c < per_class.size(); ++c) {
        per_class[c] = static_cast<std::uint32_t>(static_cast<std::uint64_t>(total) * plan_.class_layers[c] / store_.layers());
    }
    const std::vector<std::uint32_t> slots = tier_.lend(per_class);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!stream_slot_.empty()) { throw std::logic_error("SSD tier: stream slots are lent already"); }
    stream_slot_ = slots;
    stream_class_.resize(slots.size());
    for (auto& free : stream_free_) { free.clear(); }
    std::fill(stream_lent_.begin(), stream_lent_.end(), 0U);
    for (std::uint32_t s = static_cast<std::uint32_t>(slots.size()); s > 0; --s) {
        const std::uint8_t c = tier_.slot_class(slots[s - 1]);
        stream_class_[s - 1] = c;
        stream_free_[c].push_back(s - 1);
        ++stream_lent_[c];
    }
    return static_cast<std::uint32_t>(slots.size());
}

void HostExpertTier::return_stream() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stream_slot_.empty()) { return; }
        std::size_t free = 0;
        for (const auto& f : stream_free_) { free += f.size(); }
        if (free != stream_slot_.size()) { throw std::logic_error("SSD tier: a stream slot is still in use"); }
        stream_slot_.clear();
        for (auto& f : stream_free_) { f.clear(); }
        std::fill(stream_lent_.begin(), stream_lent_.end(), 0U);
    }
    tier_.give_back();
}

std::uint32_t HostExpertTier::stream_layer_cap(std::uint32_t layer) const noexcept {
    // Per layer, by its class: the least over every class left every layer without a read whenever one class lent
    // nothing.
    std::lock_guard<std::mutex> lock(mutex_);
    if (stream_lent_.empty() || layer >= plan_.layer_class.size()) { return 0; }
    const std::uint8_t c = plan_.layer_class[layer];
    return stream_lent_[c] / std::max<std::uint32_t>(1, std::min(plan_.class_layers[c], kStreamWindow));
}

std::int32_t HostExpertTier::stream_read(std::uint32_t key) {
    std::int32_t slot = -1;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& free = stream_free_[tier_.class_of(key)];
        if (!agent_failure_.empty() || free.empty()) { return -1; }
        slot = static_cast<std::int32_t>(free.back());
        free.pop_back();
        clear_csf(stream_slot_[static_cast<std::size_t>(slot)]); // the read lands expanded
        stream_state_[slot].store(0, std::memory_order_relaxed);
        stream_jobs_.emplace_back(key, static_cast<std::uint32_t>(slot));
    }
    wake_.notify_all();
    return slot;
}

const std::uint8_t* HostExpertTier::stream_wait(std::int32_t slot) noexcept {
    for (std::uint32_t spins = 0;; ++spins) {
        const std::uint32_t state = stream_state_[slot].load(std::memory_order_acquire);
        if (state == 1) { return slot_bytes(stream_slot_[static_cast<std::size_t>(slot)]); }
        if (state == 2) { return nullptr; }
        if (spins < 4096) {
            relax();
        } else {
            std::this_thread::yield();
        }
    }
}

std::uint32_t HostExpertTier::refill(std::uint32_t key, std::uint32_t slot) {
    if (refill_free_.empty()) { return kNoRefill; }
    const std::uint32_t id = refill_free_.back();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!agent_failure_.empty()) { return kNoRefill; } // nothing would read it: the caller copies the frame
        refill_free_.pop_back();
        refill_slot_[id] = slot;
        clear_csf(slot); // compressed again once read (CSF)
        refill_state_[id].store(0, std::memory_order_relaxed);
        refill_jobs_.push_back({key, slot, id});
    }
    wake_.notify_all();
    return id;
}

void HostExpertTier::stream_release(std::int32_t slot) {
    std::lock_guard<std::mutex> lock(mutex_);
    stream_free_[stream_class_[static_cast<std::size_t>(slot)]].push_back(static_cast<std::uint32_t>(slot));
}

std::uint32_t HostExpertTier::demand(int layer, int expert) noexcept {
    const std::uint32_t key = this->key(static_cast<std::uint32_t>(layer), static_cast<std::uint32_t>(expert));
    if (const std::uint32_t known = round_ticket_of_key_[key].load(std::memory_order_acquire); known != 0) {
        // The round's ticket of this key (an earlier call's CPU demand, or the device's fetch): a RAM-resident
        // record holds no ring slot. Otherwise this demand holds the ticket's slot until done(), unless take_slot
        // already gave the slot to another record (it was done with): then the slot holds that record, and the key
        // is read again on a ticket of its own.
        Ticket& ticket = tickets_[known - 1];
        if (ticket.resident) { return known - 1; }
        std::lock_guard<std::mutex> lock(mutex_); // take_slot's
        if (!ticket.recycled) {
            ticket.holders.fetch_or(kCpuHolder, std::memory_order_acq_rel);
            return known - 1;
        }
    }
    const std::uint32_t t = new_ticket(key, -1);
    if (t == kNoTicket || tickets_[t].resident) { return t; }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!agent_failure_.empty()) { // nothing will read it
            fail_ticket(t);
            return t;
        }
        new_demands_.push_back(t);
    }
    wake_.notify_all();
    return t;
}

void HostExpertTier::fail_ticket(std::uint32_t t) noexcept {
    Ticket& ticket          = tickets_[t];
    std::uint32_t pending   = 0;
    if (!ticket.state.compare_exchange_strong(pending, 2, std::memory_order_acq_rel)) { return; }
    ticket.status.store(EIO, std::memory_order_relaxed);
    ticket.holders.store(0, std::memory_order_release); // a failed ticket's slot is read by nobody
    in_flight_.fetch_sub(1, std::memory_order_acq_rel);
}

void HostExpertTier::stop_agent_for_test(std::string why) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        agent_abort_ = std::move(why);
    }
    wake_.notify_all();
}

std::string HostExpertTier::failure() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return agent_failure_;
}

std::string HostExpertTier::fetch_stall_report() const {
    if (options_.fetch == nullptr) { return {}; }
    std::string report = options_.fetch->describe();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!fetch_stall_report_.empty()) { report += "; " + fetch_stall_report_; }
    return report;
}

std::string HostExpertTier::fetch_cancel_report() const {
    if (options_.fetch == nullptr) { return {}; }
    std::string report = options_.fetch->describe();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!fetch_cancel_report_.empty()) { report += "; " + fetch_cancel_report_; }
    return report;
}

void HostExpertTier::finish_copy(const Copy& copy) {
    namespace csf = ops::offloaded_moe::csf;
    switch (copy.kind) {
    case Copy::Kind::kCopy:
        std::memcpy(copy.destination, copy.source, copy.bytes != 0 ? copy.bytes : store_.record_bytes());
        break;
    case Copy::Kind::kStream:
        copy_streaming(copy.destination, copy.source, copy.bytes != 0 ? copy.bytes : store_.record_bytes());
        break;
    case Copy::Kind::kExpand:
        csf::expand_record(*options_.csf, copy.source,
                           reinterpret_cast<const std::uint32_t*>(copy.source + csf::slot_table_offset(csf_words_, csf_pitch_)),
                           copy.destination);
        csf_fetch_expansions_.fetch_add(1, std::memory_order_relaxed);
        break;
    case Copy::Kind::kCompress: {
        // Published to readers only after this (the fill's completion, refill_state), which orders the flag too.
        const bool compressed = csf::compress_slot(*options_.csf, copy.destination, csf_pitch_);
        slot_csf_[copy.slot].store(compressed ? 1 : 0, std::memory_order_release);
        (compressed ? csf_compressed_ : csf_expanded_).fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(copy_mutex_);
        compressed_.push_back(copy.tag);
        return;
    }
    }
    std::lock_guard<std::mutex> lock(copy_mutex_);
    if (copy.left == nullptr) {
        copied_.push_back(copy.tag);
    } else if (--*copy.left == 0) {
        copy_done_.notify_all();
    }
}

void HostExpertTier::copier_main() noexcept {
    place_on_slow_cores();
    for (;;) {
        Copy copy;
        {
            std::unique_lock<std::mutex> lock(copy_mutex_);
            copy_wake_.wait(lock,
                            [&] { return copy_stop_ || !copies_.empty() || !compressions_.empty() || !fills_.empty(); });
            // A fetch's copy first, then a refill's compression, then a record fill (nothing waits for one).
            auto& queue = !copies_.empty() ? copies_ : !compressions_.empty() ? compressions_ : fills_;
            if (queue.empty()) { return; } // stopping
            copy = queue.front();
            queue.pop_front();
        }
        finish_copy(copy);
    }
}

void HostExpertTier::copy_records(std::span<const std::pair<std::uint8_t*, const std::uint8_t*>> copies) {
    std::vector<Copy> batch;
    batch.reserve(copies.size());
    for (const auto& [destination, source] : copies) {
        if (slot_csf_) { // a copy into a controller slot leaves an expanded record there
            if (const std::int64_t slot = slot_at(destination); slot >= 0) { clear_csf(static_cast<std::uint32_t>(slot)); }
        }
        batch.push_back({.destination = destination, .source = source});
    }
    run_copies(batch);
}

void HostExpertTier::run_copies(std::vector<Copy>& batch) {
    if (batch.empty()) { return; }
    std::uint32_t left = static_cast<std::uint32_t>(batch.size());
    {
        // Published whole or not at all (RX-1088): every record names this frame's countdown, so a queue that cannot
        // take them all gives back the ones it took (still at its back: nothing pops while the lock is held) before
        // the exception leaves the frame.
        std::lock_guard<std::mutex> lock(copy_mutex_);
        std::size_t published = 0;
        try {
            for (Copy& copy : batch) {
                copy.left = &left;
                copies_.push_back(copy);
                ++published;
            }
        } catch (...) {
            for (; published > 0; --published) { copies_.pop_back(); }
            throw;
        }
    }
    copy_wake_.notify_all();
    // This thread copies too, then waits for the copies the threads took.
    for (;;) {
        Copy copy;
        {
            std::unique_lock<std::mutex> lock(copy_mutex_);
            if (copies_.empty()) {
                copy_done_.wait(lock, [&] { return left == 0; });
                return;
            }
            copy = copies_.front();
            copies_.pop_front();
        }
        finish_copy(copy);
    }
}

void HostExpertTier::agent_main() noexcept {
    place_on_slow_cores();
    try {
        agent_loop();
    } catch (const std::exception& error) {
        agent_failed(error.what());
    } catch (...) {
        agent_failed("unknown exception");
    }
}

void HostExpertTier::agent_failed(std::string what) noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        agent_failure_ = what.empty() ? std::string("unknown exception") : std::move(what);
        // Reads in flight may still land in their slots; nothing admits a failed ticket's slot.
        const std::uint32_t count = std::min(ticket_count_.load(std::memory_order_acquire), ticket_capacity_);
        for (std::uint32_t t = 0; t < count; ++t) { fail_ticket(t); }
        new_demands_.clear();
        prefill_jobs_.clear();
        stream_jobs_.clear();
        // Every refill not landed fails: the queued ones and those the agent had taken or submitted, which nothing
        // completes any more (a demotion waiting for one, ExpertResidency::finish_demotions, would wait for ever).
        // An id no refill holds stays failed until refill() takes it, which a stopped agent refuses.
        for (std::uint32_t id = 0; id < kRefills; ++id) {
            std::uint32_t pending = 0;
            refill_state_[id].compare_exchange_strong(pending, 2, std::memory_order_acq_rel);
        }
        refill_jobs_.clear();
        for (std::uint32_t s = 0; s < options_.stream; ++s) { // pending stream reads fail
            std::uint32_t pending = 0;
            stream_state_[s].compare_exchange_strong(pending, 2, std::memory_order_acq_rel);
        }
        if (prefill_pending_ != 0) {
            prefill_failures_ += prefill_pending_;
            prefill_pending_ = 0;
            prefill_done_.notify_all();
        }
    } catch (...) {}
    if (options_.fetch != nullptr) { options_.fetch->fail(EIO); }
}

bool HostExpertTier::take_slot(std::uint32_t t) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ring_.empty()) {
        // The oldest holder whose reader is done gives its slot back (its landing is then not admitted).
        for (auto it = holding_.begin(); it != holding_.end(); ++it) {
            Ticket& old = tickets_[*it];
            if (old.holders.load(std::memory_order_acquire) == 0 && old.state.load(std::memory_order_acquire) != 0) {
                old.recycled = true;
                ring_.push_back({old.slot, old.serial});
                holding_.erase(it);
                break;
            }
        }
        if (ring_.empty()) { return false; }
    }
    Ticket& ticket = tickets_[t];
    ticket.slot    = ring_.back().slot;
    ticket.serial  = ring_.back().serial;
    ring_.pop_back();
    holding_.push_back(t);
    clear_csf(ticket.slot); // it receives an expanded record (a read, a copy or an expansion)
    return true;
}

const std::uint8_t* HostExpertTier::wait(std::uint32_t t, std::uint32_t& status) noexcept {
    if (t >= ticket_capacity_) {
        status = ENOBUFS;
        return nullptr;
    }
    Ticket& ticket = tickets_[t];
    for (std::uint32_t spins = 0;; ++spins) {
        const std::uint32_t state = ticket.state.load(std::memory_order_acquire);
        if (state == 1) {
            status = 0;
            return ticket.bytes;
        }
        if (state == 2) {
            status = ticket.status.load(std::memory_order_relaxed);
            return nullptr;
        }
        if (spins < 4096) {
            relax();
        } else {
            std::this_thread::yield();
        }
    }
}

bool HostExpertTier::landed(std::uint32_t t) const noexcept {
    return t >= ticket_capacity_ || tickets_[t].state.load(std::memory_order_acquire) != 0;
}

void HostExpertTier::done(std::uint32_t t) noexcept {
    if (t < ticket_capacity_) { tickets_[t].holders.fetch_and(static_cast<std::uint8_t>(~kCpuHolder), std::memory_order_acq_rel); }
}

void HostExpertTier::agent_loop() {
    // The reads in flight of each kind but the demands (a demand's state is its Ticket), by the index its tags carry.
    // Prefill reads (ReadKind::kPrefill, kPrefillRun): nothing waits for one but its fill, which ends with the last.
    struct PrefillReads {
        struct Entry {
            std::uint32_t key, remaining;
            bool failed;
            std::uint8_t* destination;
            std::uint8_t retried = 0; // per segment (bit): read again after it timed out (retry_fill)
        };
        std::vector<Entry> entries;
        std::uint32_t left = 0; // records not finished
    } prefilling;
    // Stream reads (kStream, kStreamRun): (stream slot, segments left, failed, key), published by stream_state_.
    struct StreamReads {
        struct Entry {
            std::uint32_t slot, remaining;
            bool failed;
            std::uint32_t key = 0; // read again on its own when its run's read failed (split_stream_run)
        };
        std::vector<Entry> entries;
        std::uint32_t left = 0; // records not landed
    } streaming;
    // Refill reads (kRefill), by refill id: (segments left, slot, failed), published by refill_state_.
    struct RefillReads {
        struct Entry {
            std::uint32_t remaining = 0, slot = 0;
            bool failed             = false;
        };
        std::vector<Entry> entries;
    } refilling;
    refilling.entries.resize(kRefills);
    std::vector<std::uint32_t> demands;
    std::vector<std::pair<std::uint32_t, std::uint8_t*>> prefills;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> streams;
    std::vector<RefillJob> refills;
    // The members of each scatter read in flight (tickets, fill entries or stream entries), by tag index.
    std::vector<std::vector<std::uint32_t>> runs;
    std::vector<DirectReadQueue::Completion> done;
    std::vector<std::uint64_t> copied, compressed;
    std::size_t outstanding = 0;        // reads, copies and compressions submitted and not completed
    std::deque<std::uint32_t> waiting;  // tickets of this round waiting for a ring slot, in order
    // The current fetch request: its tickets by index, and how many of them the device has released.
    std::vector<std::uint32_t> fetch_ticket;
    std::uint32_t released     = 0;
    bool fetch_failed          = false;
    // Read-ahead tickets of the last request's guess (fetch kAheadFetch until adopted), by key
    // (ticket + 1) for adoption. They stay out of round_ticket_of_key_ until adopted, so a CPU demand
    // never shares one (it reads its own copy).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ahead; // (ticket, key)
    std::vector<std::uint32_t> ahead_of_key(keys(), 0);
    const auto new_ahead_ticket = [&](std::uint32_t k) {
        const std::uint32_t t = ticket_count_.fetch_add(1, std::memory_order_acq_rel);
        if (t >= ticket_capacity_) { return kNoTicket; }
        Ticket& ticket  = tickets_[t];
        ticket.key      = k;
        ticket.resident = false;
        ticket.recycled = false;
        ticket.fetch    = kAheadFetch;
        // Every field new_ticket sets: indices recycle each round, so a stale copy_from would copy
        // another key's unpinned record into this key's ring slot. A key with an unpinned record of
        // its own is copied from it, as a fetch ticket is; any other is read from the artifact.
        ticket.copy_from = unpinned_record(k);
        ticket.expand    = false;
        ticket.bytes     = nullptr;
        ticket.holders.store(kDeviceHolder, std::memory_order_relaxed);
        ticket.status.store(0, std::memory_order_relaxed);
        ticket.state.store(0, std::memory_order_relaxed);
        in_flight_.fetch_add(1, std::memory_order_acq_rel);
        return t;
    };
    // The device (or a dropped guess) is done with a ticket's slot: its bit only, so a CPU demand sharing the ticket
    // keeps the slot, and a repeated release changes nothing.
    const auto release_device = [&](std::uint32_t t) {
        tickets_[t].holders.fetch_and(static_cast<std::uint8_t>(~kDeviceHolder), std::memory_order_acq_rel);
    };
    // Read-ahead tickets still waiting for a ring slot are dropped (nothing will read them).
    const auto drop_waiting_ahead = [&] {
        for (auto it = waiting.begin(); it != waiting.end();) {
            if (tickets_[*it].fetch == kAheadFetch) {
                if (ahead_of_key[tickets_[*it].key] == *it + 1) { ahead_of_key[tickets_[*it].key] = 0; }
                fail_ticket(*it);
                it = waiting.erase(it);
            } else {
                ++it;
            }
        }
    };
    std::uint64_t round        = 0;
    auto last_work             = Clock::now();
    auto* const fetch          = options_.fetch;
    const auto finish_ticket = [&](Ticket& ticket, std::uint32_t t, bool failed) {
        if (!failed) { ticket.bytes = slot_bytes(ticket.slot); }
        ticket.state.store(failed ? 2 : 1, std::memory_order_release);
        in_flight_.fetch_sub(1, std::memory_order_acq_rel);
        if (fetch == nullptr || ticket.fetch < 0 || static_cast<std::size_t>(ticket.fetch) >= fetch_ticket.size() ||
            fetch_ticket[static_cast<std::size_t>(ticket.fetch)] != t || fetch_failed) {
            return;
        }
        if (failed) {
            fetch->fail(EIO);
            fetch_failed = true;
        } else if (!lose_landing_.load(std::memory_order_relaxed) || !lose_landing_.exchange(false)) {
            fetch->land(static_cast<std::uint32_t>(ticket.fetch), slot_bytes(ticket.slot));
        }
    };
    // The current request's layer, sequence and poll time, and its description (fetch_stall_report).
    std::int32_t fetch_layer     = -1;
    std::uint32_t fetch_sequence = 0;
    Clock::time_point fetch_opened{}, stall_described{};
    bool stall_reported = false; // fetch_stall_report_ is set
    const auto set_stall_report = [&](std::string report) {
        std::lock_guard<std::mutex> lock(mutex_);
        stall_reported      = !report.empty();
        fetch_stall_report_ = std::move(report);
    };
    // `locked`: the caller holds mutex_ (the round-change backstop), so the ring is read under it and the copy queue
    // is left out (copy_mutex_ is not taken under mutex_).
    const auto stall_snapshot = [&](Clock::time_point now, bool locked) {
        const std::uint32_t landed = fetch->landed(), count = fetch->count();
        const auto open_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - fetch_opened).count();
        std::string s = "the agent's request " + std::to_string(fetch_sequence) + " (layer " + std::to_string(fetch_layer) +
                        ") open " + std::to_string(open_ms) + " ms: " + std::to_string(landed) + " of " +
                        std::to_string(count) + " landed, " + std::to_string(released) + " released";
        const std::uint32_t t = landed < fetch_ticket.size() ? fetch_ticket[landed] : kNoTicket;
        if (t >= ticket_capacity_) {
            s += "; record " + std::to_string(landed) + " has no ticket";
        } else {
            const Ticket& ticket = tickets_[t];
            const auto at        = std::find(waiting.begin(), waiting.end(), t);
            s += "; record " + std::to_string(landed) + ": ticket " + std::to_string(t) + " (key " + std::to_string(ticket.key) +
                 ", state " + std::to_string(ticket.state.load(std::memory_order_acquire)) + ", holders " +
                 std::to_string(ticket.holders.load(std::memory_order_acquire)) + ", index " + std::to_string(ticket.fetch) +
                 (ticket.resident ? ", resident" : ticket.copy_from == nullptr ? ", read" : ticket.expand ? ", expand" : ", copy") +
                 ", " + std::to_string(ticket.remaining) + " segments in flight, " +
                 (at != waiting.end() ? "waiting at " + std::to_string(at - waiting.begin()) : std::string("not waiting")) + ")";
        }
        std::uint32_t wait_fetch = 0, wait_ahead = 0, wait_cpu = 0;
        for (const std::uint32_t w : waiting) {
            ++(tickets_[w].fetch >= 0 ? wait_fetch : tickets_[w].fetch == kAheadFetch ? wait_ahead : wait_cpu);
        }
        s += "; waiting " + std::to_string(wait_fetch) + " fetch, " + std::to_string(wait_ahead) + " ahead, " +
             std::to_string(wait_cpu) + " CPU";
        {
            std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
            if (!locked) { lock.lock(); }
            std::uint32_t device = 0, cpu = 0, reading = 0, idle = 0;
            for (const std::uint32_t h : holding_) {
                const std::uint8_t holders = tickets_[h].holders.load(std::memory_order_acquire);
                device += (holders & kDeviceHolder) != 0 ? 1U : 0U;
                cpu += (holders & kCpuHolder) != 0 ? 1U : 0U;
                if (holders == 0) { ++(tickets_[h].state.load(std::memory_order_acquire) == 0 ? reading : idle); }
            }
            s += "; ring " + std::to_string(ring_.size()) + " free, " + std::to_string(holding_.size()) + " held (device " +
                 std::to_string(device) + ", CPU " + std::to_string(cpu) + ", unheld reading " + std::to_string(reading) +
                 ", unheld landed " + std::to_string(idle) + "); round " + std::to_string(round_) + (open_ ? " open" : " closed");
        }
        s += ", " + std::to_string(std::min(ticket_count_.load(std::memory_order_acquire), ticket_capacity_)) +
             " tickets, " + std::to_string(in_flight_.load(std::memory_order_acquire)) + " in flight; " +
             std::to_string(outstanding) + " reads and copies outstanding (" + std::to_string(streaming.left) + " stream, " +
             std::to_string(prefilling.left) + " prefill)";
        if (!locked) {
            std::lock_guard<std::mutex> lock(copy_mutex_);
            s += ", " + std::to_string(copies_.size()) + " copies queued, " + std::to_string(fills_left_) + " fills left";
        }
        return s;
    };
    for (;;) {
        bool open = false, polled = false;
        ops::offloaded_moe::FetchChannel::Request request;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (outstanding == 0 && waiting.empty() && !open_) {
                wake_.wait(lock, [&] {
                    return stop_ || open_ || !new_demands_.empty() || !prefill_jobs_.empty() || !stream_jobs_.empty() ||
                           !refill_jobs_.empty() || !agent_abort_.empty();
                });
                last_work = Clock::now();
            }
            if (!agent_abort_.empty()) { throw std::runtime_error(agent_abort_); } // stop_agent_for_test
            // Stopping abandons demands still waiting for a slot (their readers are gone).
            if (stop_ && outstanding == 0) { return; }
            demands.swap(new_demands_);
            prefills.swap(prefill_jobs_);
            streams.swap(stream_jobs_);
            refills.swap(refill_jobs_);
            open = open_;
            if (round_ != round) { // a boundary reset the tickets: the last request is over
                const std::uint64_t ended = round;
                round = round_;
                // Every boundary follows an idle device, so a request still open here is not expected: its records
                // would never land (the reset recycled its tickets and ring slots). It fails at once instead of the
                // device waiting out its bound (60 s of a spinning GPU, then kErrorFetchStalled), and the agent's view
                // of it at the change goes to the ECANCELED message (fetch_cancel_report).
                if (fetch != nullptr && !fetch_ticket.empty() && !fetch_failed && fetch->landed() < fetch->count()) {
                    fetch_cancel_report_ = "cancelled at the round change " + std::to_string(ended) + " -> " +
                                           std::to_string(round_) + ": " + stall_snapshot(Clock::now(), true);
                    fetch->fail(ECANCELED);
                }
                fetch_stall_report_.clear();
                stall_reported = false;
                fetch_ticket.clear();
                for (const auto& [t, k] : ahead) { ahead_of_key[k] = 0; }
                ahead.clear();
                released     = 0;
                fetch_failed = false;
            }
            // The poll shares the round check's critical section: begin_round's reset (under this lock) comes wholly
            // before it, and was taken just above, or wholly after it, so a request polled here is this round's (a
            // round's first request goes out only after its begin_round). Polled after the unlock (until 2026-12-04),
            // a new round's first request published while the agent thread was descheduled between the two was taken
            // under the last round's state, and the next pass's round change dropped it: its records never landed
            // (kErrorFetchStalled; ECANCELED once the backstop above existed; design §19.3.58).
            if (fetch != nullptr && open) {
                fetch->beat();
                polled = fetch->poll(request);
            }
        }
        if (open && park_.load(std::memory_order_relaxed) == 1) { // park_agent_for_test
            park_.store(2, std::memory_order_release);
            while (park_.load(std::memory_order_acquire) != 0) { std::this_thread::yield(); }
        }
        if (!open) { drop_waiting_ahead(); } // the round is over: no request will adopt them
        if (fetch != nullptr && open) {
            if (polled) {
                // A new request means the device has copied every record of the previous one.
                for (const std::uint32_t t : fetch_ticket) {
                    if (t != kNoTicket) { release_device(t); }
                }
                fetch_ticket.assign(request.experts.size(), kNoTicket);
                released     = 0;
                fetch_failed = false;
                fetch_layer    = request.layer;
                fetch_sequence = request.sequence;
                fetch_opened   = Clock::now();
                if (stall_reported) { set_stall_report({}); }
                agent_fetch_requests_.fetch_add(1, std::memory_order_relaxed);
                agent_fetch_records_.fetch_add(request.experts.size(), std::memory_order_relaxed);
                for (std::size_t i = 0; i < request.experts.size(); ++i) {
                    const std::uint32_t k = key(static_cast<std::uint32_t>(request.layer),
                                                static_cast<std::uint32_t>(request.experts[i]));
                    // A read-ahead ticket of this key is adopted: it lands as this request's record i
                    // (finish_ticket, or now if it already has), and becomes the round's ticket of k.
                    if (const std::uint32_t known = ahead_of_key[k]; known != 0 &&
                        tickets_[known - 1].state.load(std::memory_order_acquire) == 2) {
                        // A guess whose read already failed is not this request's record (RX-976): its slot goes back
                        // and the request reads the record itself below, as if it had not been guessed.
                        ahead_of_key[k] = 0;
                        release_device(known - 1);
                    }
                    if (const std::uint32_t known = ahead_of_key[k]; known != 0) {
                        const std::uint32_t t = known - 1;
                        ahead_of_key[k] = 0;
                        Ticket& ticket = tickets_[t];
                        ticket.fetch    = static_cast<std::int32_t>(i);
                        fetch_ticket[i] = t;
                        round_ticket_of_key_[k].store(t + 1, std::memory_order_release);
                        const std::uint32_t state = ticket.state.load(std::memory_order_acquire);
                        if (state == 1) {
                            fetch->land(static_cast<std::uint32_t>(i), slot_bytes(ticket.slot));
                        } else if (state == 2 && !fetch_failed) {
                            fetch->fail(EIO);
                            fetch_failed = true;
                        }
                        continue;
                    }
                    const std::uint32_t t = new_ticket(k, static_cast<std::int32_t>(i));
                    if (t == kNoTicket) {
                        fetch->fail(ENOBUFS);
                        fetch_failed = true;
                        break;
                    }
                    fetch_ticket[i] = t;
                    if (tickets_[t].resident) {
                        fetch->land(static_cast<std::uint32_t>(i), tickets_[t].bytes);
                        agent_fetch_from_ram_.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        waiting.push_back(t);
                    }
                }
                // The last guess's records this request did not name: their slots may be reused.
                drop_waiting_ahead();
                for (const auto& [t, k] : ahead) {
                    if (ahead_of_key[k] == t + 1) { // not adopted
                        ahead_of_key[k] = 0;
                        release_device(t);
                    }
                }
                ahead.clear();
                // A wide request reads the next layer's records without a host copy behind its own.
                if (!fetch_failed && options_.ahead > 0 && request.experts.size() >= options_.ahead_min &&
                    static_cast<std::uint32_t>(request.layer) + 1 < store_.layers()) {
                    const auto next = static_cast<std::uint32_t>(request.layer) + 1;
                    // Under the lock, and only while the round is still open: a ticket made after end_round could
                    // start a copy from an unpinned record once a RAM shrink's drain had found nothing in flight.
                    // One made before it counts in flight before the engine thread can close the round.
                    std::lock_guard<std::mutex> lock(mutex_);
                    for (std::uint32_t e = 0; open_ && e < store_.experts() && ahead.size() < options_.ahead; ++e) {
                        const std::uint32_t k = key(next, e);
                        if (round_ticket_of_key_[k].load(std::memory_order_acquire) != 0 || tier_.slot_of(k) >= 0 ||
                            (!in_vram_.empty() && in_vram_[k])) {
                            continue;
                        }
                        const std::uint32_t t = new_ahead_ticket(k);
                        if (t == kNoTicket) { break; }
                        ahead_of_key[k] = t + 1;
                        ahead.emplace_back(t, k);
                        waiting.push_back(t);
                    }
                }
                last_work = Clock::now();
            }
            // Records the device has copied: their ring slots may be reused.
            const std::uint32_t consumed = std::min<std::uint32_t>(fetch->consumed(), static_cast<std::uint32_t>(fetch_ticket.size()));
            for (; released < consumed; ++released) {
                if (fetch_ticket[released] != kNoTicket) {
                    release_device(fetch_ticket[released]);
                }
            }
        }
        // The CPU's experts of the present call stand before records read on a guess for the next one: both take the ring's slots.
        waiting.insert(std::ranges::find_if(waiting, [&](std::uint32_t t) { return tickets_[t].fetch == kAheadFetch; }), demands.begin(), demands.end());
        demands.clear();
        while (!waiting.empty()) {
            const std::uint32_t t = waiting.front();
            Ticket& ticket        = tickets_[t];
            // Its request failed, or its round is over (a device that gave up takes no more records, and the slots it holds come
            // back only at the next round, which waits for this ticket): nothing will read it.
            if (ticket.fetch >= 0 && (fetch_failed || !open)) {
                waiting.pop_front();
                fail_ticket(t);
                continue;
            }
            if (!take_slot(t)) { break; } // a slot frees up once the device or the CPU is done with one
            waiting.pop_front();
            ticket.submitted_ns = now_ns();
            if (ticket.copy_from != nullptr) { // an unpinned record (or a compressed resident): copied at memory speed
                ticket.remaining = 1;
                {
                    std::lock_guard<std::mutex> lock(copy_mutex_);
                    copies_.push_back({.destination = const_cast<std::uint8_t*>(slot_bytes(ticket.slot)),
                                       .source      = ticket.copy_from,
                                       .tag         = tag_of(ReadKind::kDemand, t, 0),
                                       .kind        = ticket.expand ? Copy::Kind::kExpand : Copy::Kind::kCopy});
                }
                copy_wake_.notify_one();
                if (!ticket.expand) { unpinned_copies_.fetch_add(1, std::memory_order_relaxed); }
                ++outstanding;
                last_work = Clock::now();
                continue;
            }
            ticket.remaining    = static_cast<std::uint32_t>(
                store_.segments(ticket.key / store_.experts(), ticket.key % store_.experts()).size());
            // The next waiting tickets of the same request whose records follow this one in the file
            // join it in one read while a ring slot is free for each.
            std::vector<std::uint32_t> run{t};
            std::size_t bytes = store_.record_bytes();
            while (!waiting.empty() && ticket.remaining == 1 && ticket.fetch >= 0 && !fetch_failed &&
                   run.size() < DirectReadQueue::kMaxTargets && bytes + store_.record_bytes() <= kFetchRunBytes) {
                const std::uint32_t next = waiting.front();
                if (tickets_[next].fetch < 0 || tickets_[next].copy_from != nullptr ||
                    !follows(tickets_[run.back()].key, tickets_[next].key) || !take_slot(next)) {
                    break;
                }
                waiting.pop_front();
                tickets_[next].submitted_ns = ticket.submitted_ns;
                tickets_[next].remaining    = 1;
                run.push_back(next);
                bytes += store_.record_bytes();
            }
            if (run.size() == 1) {
                submit(ticket.key, const_cast<std::uint8_t*>(slot_bytes(ticket.slot)), tag_of(ReadKind::kDemand, t, 0));
                outstanding += ticket.remaining;
            } else {
                std::vector<std::pair<std::uint32_t, std::uint8_t*>> records;
                for (const std::uint32_t member : run) {
                    records.emplace_back(tickets_[member].key, const_cast<std::uint8_t*>(slot_bytes(tickets_[member].slot)));
                }
                const auto index = static_cast<std::uint32_t>(runs.size());
                runs.push_back(std::move(run));
                submit_run(records, tag_of(ReadKind::kDemandRun, index, 0));
                ++outstanding;
            }
            last_work = Clock::now();
        }
        if (!prefills.empty()) {
            // The startup fill lands whole before the first request, so its order is free: by file
            // offset, records that follow each other are read as one run.
            const auto offset_of = [&](std::uint32_t key) {
                const auto s = store_.segments(key / store_.experts(), key % store_.experts())[0];
                return std::pair<std::uint32_t, std::uint64_t>(s.file, s.offset);
            };
            std::sort(prefills.begin(), prefills.end(),
                      [&](const auto& a, const auto& b) { return offset_of(a.first) < offset_of(b.first); });
            for (std::size_t i = 0; i < prefills.size();) {
                std::size_t end   = i + 1;
                std::size_t bytes = store_.record_bytes();
                while (end < prefills.size() && end - i < DirectReadQueue::kMaxTargets &&
                       bytes + store_.record_bytes() <= kFillRunBytes && follows(prefills[end - 1].first, prefills[end].first)) {
                    bytes += store_.record_bytes();
                    ++end;
                }
                if (end - i == 1) {
                    const auto [key, destination] = prefills[i];
                    const auto index              = static_cast<std::uint32_t>(prefilling.entries.size());
                    const auto n = static_cast<std::uint32_t>(store_.segments(key / store_.experts(), key % store_.experts()).size());
                    prefilling.entries.push_back({key, n, false, destination});
                    submit(key, destination, tag_of(ReadKind::kPrefill, index, 0));
                    outstanding += n;
                } else {
                    std::vector<std::uint32_t> members;
                    for (std::size_t k = i; k < end; ++k) {
                        members.push_back(static_cast<std::uint32_t>(prefilling.entries.size()));
                        prefilling.entries.push_back({prefills[k].first, 1, false, prefills[k].second});
                    }
                    const auto index = static_cast<std::uint32_t>(runs.size());
                    runs.push_back(std::move(members));
                    submit_run(std::span(prefills).subspan(i, end - i), tag_of(ReadKind::kPrefillRun, index, 0));
                    ++outstanding;
                }
                prefilling.left += static_cast<std::uint32_t>(end - i);
                i = end;
            }
        }
        prefills.clear();
        // Stream reads in the order asked (a layer's experts, ascending): records that follow each
        // other in a file are read as one run.
        for (std::size_t i = 0; i < streams.size();) {
            std::size_t end   = i + 1;
            std::size_t bytes = store_.record_bytes();
            while (end < streams.size() && end - i < DirectReadQueue::kMaxTargets && bytes + store_.record_bytes() <= kFillRunBytes &&
                   follows(streams[end - 1].first, streams[end].first)) {
                bytes += store_.record_bytes();
                ++end;
            }
            if (end - i == 1) {
                const auto [key, slot] = streams[i];
                const auto index       = static_cast<std::uint32_t>(streaming.entries.size());
                const auto n = static_cast<std::uint32_t>(store_.segments(key / store_.experts(), key % store_.experts()).size());
                streaming.entries.push_back({slot, n, false});
                submit(key, const_cast<std::uint8_t*>(slot_bytes(stream_slot_[slot])), tag_of(ReadKind::kStream, index, 0));
                outstanding += n;
            } else {
                std::vector<std::uint32_t> members;
                std::vector<std::pair<std::uint32_t, std::uint8_t*>> records;
                for (std::size_t k = i; k < end; ++k) {
                    members.push_back(static_cast<std::uint32_t>(streaming.entries.size()));
                    streaming.entries.push_back({streams[k].second, 1, false, streams[k].first});
                    records.emplace_back(streams[k].first, const_cast<std::uint8_t*>(slot_bytes(stream_slot_[streams[k].second])));
                }
                const auto index = static_cast<std::uint32_t>(runs.size());
                runs.push_back(std::move(members));
                submit_run(records, tag_of(ReadKind::kStreamRun, index, 0));
                ++outstanding;
            }
            streaming.left += static_cast<std::uint32_t>(end - i);
            i = end;
        }
        streams.clear();
        // Refills: one read each, into the demotion slot the boundary chose (behind the demands submitted above).
        for (const RefillJob& job : refills) {
            const auto n = static_cast<std::uint32_t>(store_.segments(job.key / store_.experts(), job.key % store_.experts()).size());
            refilling.entries[job.id] = {n, job.slot, false};
            submit(job.key, const_cast<std::uint8_t*>(slot_bytes(job.slot)), tag_of(ReadKind::kRefill, job.id, 0),
                   DirectReadQueue::Priority::Restore);
            outstanding += n;
        }
        if (!refills.empty()) { last_work = Clock::now(); }
        refills.clear();
        // A request open past kFetchStallReport with records not landed is described, again every kFetchStallReport
        // while it stays so (fetch_stall_report); the description goes once its records have landed or it failed.
        if (fetch != nullptr) {
            const bool unlanded = !fetch_ticket.empty() && !fetch_failed && fetch->landed() < fetch->count();
            if (unlanded) {
                const auto now = Clock::now();
                if (now - fetch_opened >= kFetchStallReport && (!stall_reported || now - stall_described >= kFetchStallReport)) {
                    set_stall_report(stall_snapshot(now, false));
                    stall_described = now;
                }
            } else if (stall_reported) {
                set_stall_report({});
            }
        }
        done.clear();
        // While a round is open the agent spins (a fetch request must not wait for a timer).
        queue_->poll(done, outstanding != 0 && !open ? std::chrono::microseconds(200) : std::chrono::microseconds(0));
        copied.clear();
        compressed.clear();
        if (!copiers_.empty()) {
            std::lock_guard<std::mutex> lock(copy_mutex_);
            copied.swap(copied_);
            compressed.swap(compressed_);
        }
        // A read record compressed in its slot on a copy thread (Options::csf) before its fill or refill completes.
        const auto compress = [&](std::uint8_t* destination, std::uint32_t slot, std::uint64_t tag) {
            {
                std::lock_guard<std::mutex> lock(copy_mutex_);
                compressions_.push_back({.destination = destination, .tag = tag, .kind = Copy::Kind::kCompress, .slot = slot});
            }
            copy_wake_.notify_one();
            ++outstanding;
        };
        const auto prefill_finished = [&](bool failed) {
            if (failed) { ++prefill_failures_; }
            if (--prefilling.left == 0) {
                prefilling.entries.clear();
                std::lock_guard<std::mutex> lock(mutex_);
                prefill_pending_ = 0;
                prefill_done_.notify_all();
            }
        };
        const auto ticket_read = [&](std::uint32_t t, bool ok) {
            Ticket& ticket = tickets_[t];
            if (!ok) { ticket.status.store(EIO, std::memory_order_relaxed); }
            if (--ticket.remaining == 0) {
                const bool failed = ticket.status.load(std::memory_order_relaxed) != 0;
                agent_read_ns_.fetch_add(now_ns() - ticket.submitted_ns, std::memory_order_relaxed);
                (failed ? agent_failures_ : agent_reads_).fetch_add(1, std::memory_order_relaxed);
                finish_ticket(ticket, t, failed);
            }
        };
        const auto prefill_read = [&](std::uint32_t index, bool ok) {
            PrefillReads::Entry& entry = prefilling.entries[index];
            entry.failed               = entry.failed || !ok;
            if (--entry.remaining != 0) { return; }
            if (!entry.failed && slot_csf_) {
                if (const std::int64_t slot = slot_at(entry.destination); slot >= 0) { // not an unpinned record
                    compress(entry.destination, static_cast<std::uint32_t>(slot), tag_of(ReadKind::kPrefill, index, 0));
                    return;
                }
            }
            prefill_finished(entry.failed);
        };
        const auto stream_done = [&](std::uint32_t index, bool ok) {
            StreamReads::Entry& entry = streaming.entries[index];
            entry.failed              = entry.failed || !ok;
            if (--entry.remaining == 0) {
                stream_state_[entry.slot].store(entry.failed ? 2 : 1, std::memory_order_release);
                // A failed record transferred nothing usable: counted apart, not in the bytes read (RX-972).
                (entry.failed ? agent_stream_failures_ : agent_stream_reads_).fetch_add(1, std::memory_order_relaxed);
                if (--streaming.left == 0) { streaming.entries.clear(); }
            }
        };
        const auto refill_done = [&](std::uint32_t id, bool ok) {
            RefillReads::Entry& entry = refilling.entries[id];
            entry.failed              = entry.failed || !ok;
            if (--entry.remaining != 0) { return; }
            if (!entry.failed && slot_csf_) {
                compress(const_cast<std::uint8_t*>(slot_bytes(entry.slot)), entry.slot, tag_of(ReadKind::kRefill, id, 0));
                return;
            }
            refill_state_[id].store(entry.failed ? 2 : 1, std::memory_order_release);
        };
        // A fill's read (prefill, fill_unpinned, fill_room: nothing waits for it but the fill) that timed out is read
        // once more, each record on its own: the queue's timeout bounds one read in flight whatever its size, so a
        // run of records at the queue's depth on a slow or briefly stalled drive (below about 170 MB/s for 32 MiB
        // runs) timed out twice and failed the start, where a record's own read lands. Whether it was resubmitted.
        // Stream reads and refills are not read again: a stream read or a demotion waits for them.
        const auto retry_fill = [&](std::uint32_t index, std::uint32_t segment) {
            PrefillReads::Entry& entry = prefilling.entries[index];
            const std::uint8_t bit = static_cast<std::uint8_t>(1U << (segment & 7U));
            if ((entry.retried & bit) != 0) { return false; }
            const auto segments = store_.segments(entry.key / store_.experts(), entry.key % store_.experts());
            if (segment >= segments.size()) { return false; }
            entry.retried |= bit;
            const auto& s = segments[segment];
            queue_->submit({files_[s.file], s.offset, s.bytes, entry.destination + s.at, DirectReadQueue::Priority::Demand,
                            tag_of(ReadKind::kPrefill, index, segment)});
            ++outstanding;
            agent_fill_retries_.fetch_add(1, std::memory_order_relaxed);
            return true;
        };
        // A demand or stream scatter run whose one read failed or timed out (the queue has already retried it once, whole):
        // each record is read again on its own, once, so a slow or briefly stalled drive that cannot land a long run in
        // its timeout still lands the records, and one unreadable record fails alone. The members keep their tickets,
        // slots and counts: only the reads are issued again, as single reads (which are never split again). A normal
        // run costs nothing here (RX-1227). Whether the run was resubmitted.
        const auto split_run = [&](std::uint32_t index, bool stream) {
            for (const std::uint32_t member : runs[index]) {
                if (stream) {
                    const StreamReads::Entry& entry = streaming.entries[member];
                    submit(entry.key, const_cast<std::uint8_t*>(slot_bytes(stream_slot_[entry.slot])),
                           tag_of(ReadKind::kStream, member, 0));
                } else {
                    const Ticket& ticket = tickets_[member];
                    submit(ticket.key, const_cast<std::uint8_t*>(slot_bytes(ticket.slot)), tag_of(ReadKind::kDemand, member, 0));
                }
                ++outstanding;
                agent_run_splits_.fetch_add(1, std::memory_order_relaxed);
            }
            runs[index].clear();
            return true;
        };
        for (const auto& c : done) {
            --outstanding;
            const auto index     = index_of(c.tag);
            const bool ok        = c.status == DirectReadQueue::Status::Ok;
            const bool timed_out = c.status == DirectReadQueue::Status::TimedOut;
            const bool split     = !ok && c.status != DirectReadQueue::Status::Cancelled; // not a shutdown's cancel
            switch (kind_of(c.tag)) {
            case ReadKind::kDemand:
                ticket_read(index, ok);
                break;
            case ReadKind::kDemandRun:
                if (split && split_run(index, false)) { break; }
                for (const std::uint32_t member : runs[index]) { ticket_read(member, ok); }
                runs[index].clear();
                break;
            case ReadKind::kPrefill:
                if (!(timed_out && retry_fill(index, static_cast<std::uint32_t>(c.tag & 0xFFU)))) { prefill_read(index, ok); }
                break;
            case ReadKind::kPrefillRun:
                for (const std::uint32_t member : runs[index]) {
                    if (!(timed_out && retry_fill(member, 0))) { prefill_read(member, ok); }
                }
                runs[index].clear();
                break;
            case ReadKind::kStream:
                stream_done(index, ok);
                break;
            case ReadKind::kStreamRun:
                if (split && split_run(index, true)) { break; }
                for (const std::uint32_t member : runs[index]) { stream_done(member, ok); }
                runs[index].clear();
                break;
            case ReadKind::kRefill:
                refill_done(index, ok);
                break;
            }
        }
        for (const std::uint64_t tag : copied) { // not reads: the read statistics leave them out
            --outstanding;
            const std::uint32_t t = index_of(tag);
            finish_ticket(tickets_[t], t, false);
        }
        for (const std::uint64_t tag : compressed) { // a fill's or a refill's record, now in its final form
            --outstanding;
            if (kind_of(tag) == ReadKind::kRefill) {
                refill_state_[index_of(tag)].store(1, std::memory_order_release);
            } else {
                prefill_finished(false);
            }
        }
        if (outstanding == 0) { runs.clear(); } // no run is in flight: their indices start over
        const bool worked = !done.empty() || !copied.empty() || !compressed.empty();
        if (worked) { last_work = Clock::now(); }
        if (open && !worked) {
            // Spinning through an open round costs nothing measurable: sleeping 200 us when idle instead left the SSD
            // tier's Dense8 decode where it was (0.968x against 0.966x of the full layout, 2026-10-27 x_ab7).
            if (Clock::now() - last_work > kIdleSpin) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } else {
                relax();
            }
        } else if (!open && !worked && outstanding == 0 && !waiting.empty()) {
            std::this_thread::yield(); // tickets of a closed round wait for a reader to finish
        }
    }
}

} // namespace infernix::runtime::expert_offload
