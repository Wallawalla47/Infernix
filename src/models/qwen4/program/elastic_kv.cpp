// The elastic text KV of a Program with offloaded experts (runtime/expert_offload/elastic_kv.h; design §19.3.11) over
// this Program's page pool, and the top-up of a fixed pool beside resident experts.

#include "models/qwen4/program/program_impl.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::qwen4::detail {

bool ProgramImpl::map_kv(VmmRange& range, std::uint32_t pages) {
    return runtime::expert_offload::map_kv_chunks(range, kv_chunks(plan_, pages), device_.stream);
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

bool ProgramImpl::grow_kv(std::uint32_t need) {
    if (!kv_elastic_) { return pool_->available_pages() >= need; }
    return kv_elastic_->grow(*pool_, need, *frames_, device_.stream, [this] { device_.synchronize(); });
}

void ProgramImpl::shrink_kv(bool evict) {
    if (!kv_elastic_) { return; }
    std::optional<runtime::expert_offload::ElasticKv::IdleCache> cache;
    if (evict && prefix_ && pool_->backed_pages() > plan_.kv_base_pages) {
        // The Host writes a lane's release started pin their blocks until poll sees them land, and nothing polls
        // while the engine idles: without this the blocks of the last conversation stayed pinned, the shrink
        // released nothing and the pool kept them (with the frames they took) until the next admission.
        prefix_->poll();
        cache.emplace(runtime::expert_offload::ElasticKv::IdleCache{
            prefix_->index(), [this](std::uint32_t id) { return pool_->page_number(prefix_->page(id)); }});
    }
    kv_elastic_->shrink(*pool_, *frames_, device_.stream, [this] { device_.synchronize(); }, evict, cache ? &*cache : nullptr);
}

} // namespace infernix::models::qwen4::detail
