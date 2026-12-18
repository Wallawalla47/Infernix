// Elastic text KV of Qwen4 (docs/maintainer/qwen3_8-flash-next-design.md §19.3.11): the KV page planes live in
// a reserved virtual region whose base pages are backed at startup; a request that needs more pages grows the
// region by memory taken from the expert frames, and between requests (after kKvIdleShrink of idleness, with
// the cache's idle device blocks that have Host copies released first) the free top goes back to the frames.

#include "models/qwen4/program/program_impl.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::qwen4::detail {

bool ProgramImpl::map_kv(VmmRange& range, std::uint32_t pages) {
    const auto need = kv_chunks(plan_, pages);
    for (std::size_t c = 0; c < need.size(); ++c) {
        if (!need[c] || range.mapped(c)) { continue; }
        if (!range.map(c)) { return false; }
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(range.base()) + c * kKvChunkBytes, 0, kKvChunkBytes,
                                   device_.stream));
    }
    return true;
}

std::uint32_t ProgramImpl::kv_mapped_pages(const VmmRange& range, std::uint32_t from) const {
    const auto covered = [&](std::uint32_t pages) {
        const auto need = kv_chunks(plan_, pages);
        for (std::size_t c = 0; c < need.size(); ++c) {
            if (need[c] && !range.mapped(c)) { return false; }
        }
        return true;
    };
    std::uint32_t low = from, high = plan_.kv_pages; // covered(low) holds
    while (low < high) {
        const std::uint32_t mid = low + (high - low + 1) / 2;
        if (covered(mid)) { low = mid; } else { high = mid - 1; }
    }
    return low;
}

// The pool's floor was planned beside the whole graph reserve (internal_reserve: 4 MiB a graph the Program may
// instantiate); the graphs the startup capture made took what it measured, so the reserve's unspent part, less an
// allowance for the graphs still uncaptured at 4 MiB each and the reserve's fixed 128 MiB, backs pages. The reading
// is the one the plan sized against (the free VRAM above the headroom, and the OS budget unless
// --vram-past-budget). The pool's capacity is then fixed: requests never grow or shrink it.
std::optional<KvTopUp> ProgramImpl::top_up_kv() {
    if (!kv_top_up_vmm_ || kv_topped_up_) { return std::nullopt; }
    kv_topped_up_ = true;
    device_.synchronize();
    KvTopUp out;
    out.floor_pages = pool_->backed_pages();
    out.pages       = out.floor_pages;
    // Without a startup capture (the lossless route, scoring) every graph the plan bounds may come at its first use.
    const std::uint32_t uncaptured = graph_set_.at_startup ? graph_set_.first_use : plan_.bytes.graph_bound;
    out.allowance = kTopUpKeptBytes + static_cast<std::uint64_t>(uncaptured) * runtime::expert_offload::kGraphExecutableBytes;
    const VramSnapshot now = vram_->query();
    out.headroom           = runtime::expert_offload::display_headroom(now.display, false, options_.vram_headroom);
    const std::int64_t room = runtime::expert_offload::vram_room(now, out.headroom) - static_cast<std::int64_t>(out.allowance);
    // The most pages whose unmapped chunks fit in the room (chunks are shared between neighbouring pages, so the
    // count of new chunks rises with the pages).
    const auto added = [&](std::uint32_t pages) {
        std::uint64_t bytes = 0;
        const auto need     = kv_chunks(plan_, pages);
        for (std::size_t c = 0; c < need.size(); ++c) {
            if (need[c] && !kv_top_up_vmm_->mapped(c)) { bytes += kKvChunkBytes; }
        }
        return bytes;
    };
    std::uint32_t target = out.floor_pages;
    if (room > 0) {
        std::uint32_t low = out.floor_pages, high = plan_.kv_pages;
        while (low < high) {
            const std::uint32_t mid = low + (high - low + 1) / 2;
            if (added(mid) <= static_cast<std::uint64_t>(room)) { low = mid; } else { high = mid - 1; }
        }
        target = low;
    }
    if (target > out.floor_pages) {
        VmmRange& range = *kv_top_up_vmm_;
        std::vector<std::uint8_t> had(range.chunk_count());
        for (std::size_t c = 0; c < had.size(); ++c) { had[c] = range.mapped(c) ? 1U : 0U; }
        const std::size_t before = range.mapped_bytes();
        SpillGuard guard(*vram_);
        guard.begin();
        if (!map_kv(range, target)) {
            out.refused = true;
            target      = kv_mapped_pages(range, out.floor_pages);
        }
        device_.synchronize(); // the new chunks' zeroing
        out.added_bytes = range.mapped_bytes() - before;
        // Chunks the driver placed in system memory would slow every attention call: the floor stays alone.
        if (const std::uint64_t spilled = guard.end(out.added_bytes); spilled != 0) {
            diagnostic("--kv-capacity auto: " + std::to_string(spilled >> 20) + " MiB of the KV pool's top-up read as "
                           "placed in system memory and given back (" + guard.readings(out.added_bytes) + ")",
                       DiagnosticLevel::Warning);
            for (std::size_t c = 0; c < had.size(); ++c) {
                if (!had[c] && range.mapped(c)) { range.unmap(c); }
            }
            out.added_bytes = 0;
            target          = out.floor_pages;
        }
        pool_->set_backed_pages(target);
    }
    pool_->seal_capacity();
    kv_pages_ = pool_->capacity_pages();
    // The reserve now kept for graphs (memory_summary's allowance, the VRAM ledger's): the rest went to the pool.
    sizing_.reserve = out.allowance;
    out.pages = kv_pages_;
    return out;
}

// The pool grows to the amortized target (a multiple of kKvGrowPages) when memory allows; when it does not, to the
// fewest pages the request needs: the round-up can cross physical chunks the minimum does not, and an affordable
// request was refused for them (RX-1195). Only a refused first attempt costs the second.
bool ProgramImpl::grow_kv(std::uint32_t need) {
    if (!kv_vmm_ || pool_->available_pages() >= need) { return pool_->available_pages() >= need; }
    const std::uint32_t backed  = pool_->backed_pages();
    const std::uint32_t minimum = std::min(pool_->capacity_pages(), backed + (need - pool_->available_pages()));
    const std::uint32_t rounded =
        std::min(pool_->capacity_pages(), (minimum + kKvGrowPages - 1) / kKvGrowPages * kKvGrowPages);
    if (grow_kv_to(need, rounded)) { return true; }
    return minimum < rounded && grow_kv_to(need, minimum);
}

bool ProgramImpl::grow_kv_to(std::uint32_t need, std::uint32_t target) {
    const std::uint32_t backed = pool_->backed_pages();
    // A Debug line for a growth that stops (or, with `retry`, goes on from the frames) and the state it met.
    const auto refused = [&](const char* why, const std::string& detail, bool retry = false) {
        const VramSnapshot vram = vram_->query();
        diagnostic(std::string(retry ? "KV pool growth retried from the expert cache (" : "KV pool growth refused (") +
                       why + "): " + std::to_string(need) + " pages needed, " +
                       std::to_string(pool_->available_pages()) + " free of " + std::to_string(backed) + " backed (target " +
                       std::to_string(target) + ", capacity " + std::to_string(pool_->capacity_pages()) + "); expert cache " +
                       std::to_string(residency_->frames()) + " frames, " +
                       std::to_string(residency_->stats().lent_frames) + " lent; VRAM free " +
                       std::to_string(vram.device_free >> 20) + " MiB" + detail,
                   DiagnosticLevel::Debug);
        return false;
    };
    if (target - backed < need - pool_->available_pages()) { return refused("its capacity", ""); }
    const std::lock_guard<std::mutex> lock(vram_mutex_);
    // The bytes map_kv(target) will map: the chunks the target needs that are not mapped yet. Chunks an earlier
    // failed growth kept (below) can sit in some planes while another plane still lacks one, so the difference of
    // the two totals is not that amount (and wrapped below zero when a smaller target followed).
    std::size_t added = 0;
    {
        const auto chunks = kv_chunks(plan_, target);
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            if (chunks[c] != 0 && !kv_vmm_->mapped(c)) { added += kKvChunkBytes; }
        }
    }
    const std::uint64_t stride = residency_->frame_bytes();
    const std::uint32_t frames = residency_->frames();
    // Memory the sizing function would give the frames anyway comes first; the rest is taken from the frames, in
    // bytes the pools actually unmap (ExpertResidency::shrink_bytes): after a grow that stopped part way the pools
    // are uneven, and frames at the average frame freed less than the growth, or nothing (an even split grew the
    // pools under their share into the memory just freed), so an idle Engine refused a request that fit.
    const std::uint32_t spare =
        control_ ? std::max<std::uint32_t>(control_->target(vram_->query(), pool_now_), frames) - frames : 0;
    const std::uint64_t phantom     = testing::take_phantom_kv_spare(); // a test's spare the device refuses
    const std::uint64_t spare_bytes = static_cast<std::uint64_t>(spare) * stride + phantom;
    std::uint64_t freed_total       = 0; // bytes the frames unmapped for this growth, over both passes
    // What the frames must still give when `free_bytes` of device memory is taken as free: the growth less that and
    // less what they already gave (a first pass's shrink and the chunks it mapped are this growth's).
    const auto want_for = [&](std::uint64_t free_bytes) -> std::uint64_t {
        const std::uint64_t covered = free_bytes + freed_total;
        return added > covered ? added - covered : 0U;
    };
    const auto sizing = [&](std::uint64_t want) {
        return "; growth maps " + std::to_string(added >> 20) + " MiB, " + std::to_string(spare) + " spare frames, " +
               std::to_string(want >> 20) + " MiB to take from the frames, " + std::to_string(freed_total >> 20) +
               " MiB given";
    };
    device_.synchronize();
    const std::size_t mapped_before = kv_vmm_->mapped_bytes();
    // That reading is not always memory the device maps: at 85 MiB free it refused even a 2 MiB chunk with nothing
    // running, while the frames held 24 GiB, and an idle Engine refused a request that fit (HTTP 503 in the
    // agentic replay, 2026-11-28). A refused chunk sends the growth to the frames for all of it (the second pass);
    // only a refusal there stands.
    bool grown = false;
    for (const std::uint64_t free_bytes : {spare_bytes, std::uint64_t{0}}) {
        if (free_bytes == 0 && spare_bytes != 0) { testing::count_kv_growth_retry(); }
        const std::uint64_t want = want_for(free_bytes);
        if (want > residency_->pool_bytes()) {
            (void)refused("the expert cache is smaller than the growth", sizing(want));
            break;
        }
        if (want != 0) {
            const auto shrunk = residency_->shrink_bytes(want, device_.stream, *vram_);
            freed_total += shrunk.freed;
            if (shrunk.lent || shrunk.freed < want) { // a lease holds the frames, or they gave all they could
                (void)refused(shrunk.lent ? "the expert cache did not shrink: a lease holds its frames"
                                          : "the expert cache could not give the growth",
                              sizing(want) + "; it gave " + std::to_string(shrunk.freed >> 20) + " MiB, keeps " +
                                  std::to_string(shrunk.frames) + " frames");
                break;
            }
        }
        if (!(phantom != 0 && free_bytes != 0) && map_kv(*kv_vmm_, target)) {
            grown = true;
            break;
        }
        (void)refused(free_bytes != 0 ? "the device refused a KV chunk in the spare memory" : "the device refused a KV chunk",
                      sizing(want) + "; " + std::to_string((kv_vmm_->mapped_bytes() - mapped_before) >> 20) +
                          " MiB mapped before the refusal",
                      free_bytes != 0);
        if (free_bytes == 0) { break; }
    }
    if (!grown) {
        // The chunks mapped before the failure stay with the region (the next growth uses them) and count as
        // fixed bytes; the frames get back only what was not mapped (as Qwen3.5's elastic_kv.cpp), so frames and
        // KV never claim the same memory.
        const std::size_t kept   = kv_vmm_->mapped_bytes() - mapped_before;
        const std::uint32_t gave = frames - std::min(frames, residency_->frames());
        if (control_ && kept != 0) { control_->account_fixed(static_cast<std::int64_t>(kept)); }
        if (kept != 0) { kv_stray_chunks_.store(true); }
        const auto held = static_cast<std::uint32_t>(std::min<std::uint64_t>(gave, (kept + stride - 1) / stride));
        if (gave > held) { (void)residency_->resize(frames - held, device_.stream, *vram_, growth_limit()); }
        frames_now_ = residency_->frames();
        pool_now_   = residency_->pool_bytes();
        return false;
    }
    pool_->set_backed_pages(target);
    kv_grown_.store(true);
    if (control_) { control_->account_fixed(static_cast<std::int64_t>(added)); }
    frames_now_ = residency_->frames();
    pool_now_   = residency_->pool_bytes();
    diagnostic("KV pool grew to " + std::to_string(target) + " pages (" +
               std::to_string(kv_vmm_->mapped_bytes() >> 20) + " MiB); expert cache " + std::to_string(frames) +
               " -> " + std::to_string(residency_->frames()) + " frames", DiagnosticLevel::Debug);
    return true;
}

void ProgramImpl::shrink_kv(bool evict) {
    if (!kv_vmm_) { return; }
    const bool stray = kv_stray_chunks_.load();
    if (pool_->backed_pages() <= plan_.kv_base_pages && !stray) { return; }
    if (evict && prefix_ && pool_->backed_pages() > plan_.kv_base_pages) {
        // The Host writes a lane's release started pin their blocks until poll sees them land, and nothing polls
        // while the engine idles: without this the blocks of the last conversation stayed pinned, the shrink
        // released nothing and the pool kept them (with the frames they took) until the next admission.
        prefix_->poll();
        runtime::prefix_cache::PrefixCacheIndex& index = prefix_->index();
        // Only the cached blocks on the pages the shrink would release are dropped (RX-1360): the lowest step the
        // growth grid reaches where every allocated page above it is such a copy. Dropping the least recently used
        // copies instead released nothing while one newer copy sat on a high page, and lost the older ones for it.
        const auto page_of = [this](std::uint32_t device_id) { return pool_->page_number(prefix_->page(device_id)); };
        std::vector<std::uint32_t> steps; // from the backed pages down to the base
        for (std::uint32_t step = pool_->backed_pages(); step > plan_.kv_base_pages;) {
            step = std::max(plan_.kv_base_pages, step - std::min(step, kKvGrowPages));
            steps.push_back(step);
        }
        std::uint32_t evicted = 0;
        for (auto step = steps.rbegin(); step != steps.rend(); ++step) { // the lowest first
            if (pool_->can_back(*step)) { break; }
            const std::uint32_t above = pool_->allocated_pages_from(*step);
            if (above == index.device_backed_evictable_blocks_above(*step, page_of) &&
                pool_->allocated_pages() - above + pool_->reserved_pages() <= *step) {
                evicted = index.evict_backed_device_blocks_above(*step, page_of);
                break;
            }
        }
        diagnostic("idle KV shrink: " + std::to_string(evicted) + " cached blocks with Host copies released; " +
                       std::to_string(pool_->allocated_pages()) + " of " + std::to_string(pool_->backed_pages()) +
                       " backed pages in use, " + std::to_string(index.device_evictable_blocks()) +
                       " of them cached blocks without Host copies",
                   DiagnosticLevel::Debug);
    }
    // Down in growth steps, the last one to the base (Qwen3.5's elastic_kv.cpp: a pool grown to a capacity
    // off the step grid stopped above the base when a page below the base was in use, and then woke the
    // engine every kKvIdleShrink for a shrink that did nothing).
    std::uint32_t target = pool_->backed_pages();
    while (target > plan_.kv_base_pages) {
        const std::uint32_t next = std::max(plan_.kv_base_pages, target - std::min(target, kKvGrowPages));
        if (!pool_->can_back(next)) { break; }
        target = next;
    }
    // A release's shrink keeps one growth step above what is in use: the conversation's next turn takes those
    // pages again at once, and giving them back meant unmapping them, a device synchronization and a growth
    // that evicted the experts loaded into them, every turn. The step costs the frames of kKvGrowPages pages
    // until the idle shrink, which goes to the lowest step (and evicts first), returns it after kKvIdleShrink.
    if (!evict) { target = std::min(pool_->backed_pages(), target + kKvGrowPages); }
    if (target == pool_->backed_pages() && !stray) { return; }
    const std::lock_guard<std::mutex> lock(vram_mutex_);
    device_.synchronize();
    const std::size_t before = kv_vmm_->mapped_bytes();
    pool_->set_backed_pages(target);
    const auto need = kv_chunks(plan_, target);
    for (std::size_t c = 0; c < need.size(); ++c) {
        if (!need[c] && kv_vmm_->mapped(c)) { kv_vmm_->unmap(c); }
    }
    kv_grown_.store(target > plan_.kv_base_pages);
    kv_stray_chunks_.store(false);
    const std::size_t freed  = before - kv_vmm_->mapped_bytes();
    const std::uint64_t stride = residency_->frame_bytes();
    const std::uint32_t frames = residency_->frames();
    // The release is accounted before the experts grow into it: growth_limit's reserve compares this process's
    // usage with the sizing's, and read before the rebase it took the freed bytes for reserve already given back,
    // leaving the grow no room (RX-1363).
    if (control_) { control_->account_fixed(-static_cast<std::int64_t>(freed)); }
    (void)residency_->resize(frames + static_cast<std::uint32_t>(freed / stride), device_.stream, *vram_,
                             growth_limit());
    frames_now_ = residency_->frames();
    pool_now_   = residency_->pool_bytes();
    diagnostic("KV pool shrank to " + std::to_string(target) + " pages; expert cache " + std::to_string(frames) +
               " -> " + std::to_string(residency_->frames()) + " frames", DiagnosticLevel::Debug);
}

} // namespace infernix::models::qwen4::detail
