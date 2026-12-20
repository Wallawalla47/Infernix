// The elastic text KV of a Program with offloaded experts (runtime/expert_offload/elastic_kv.h) over this Program's
// page pool: what must finish or go back before the frames give memory up, and the prefix cache's idle blocks.

#include "models/qwen3_5/program/program_impl.h"

#include <cstdint>

namespace infernix::models::qwen3_5::detail {

bool ProgramImpl::grow_kv(std::uint32_t need) {
    DeviceKVPagePool& pool = decoder->text_kv.page_pool();
    if (!kv_elastic || !offload) { return pool.available_pages() >= need; }
    return kv_elastic->grow(pool, need, offload->engine().elastic_frames(), device.stream, [this] { device.synchronize(); },
                            [this] { offload->return_stream(device.stream); });
}

void ProgramImpl::shrink_kv(bool evict) {
    if (!kv_elastic || !offload) { return; }
    DeviceKVPagePool& pool = decoder->text_kv.page_pool();
    runtime::prefix_cache::PrefixCacheIndex* index = nullptr;
    if (evict && hybrid_ && pool.backed_pages() > kv_elastic->base_pages()) {
        // The Host writes a lane's release started pin their blocks until poll sees them land, and nothing else
        // polls while the engine idles.
        hybrid_->poll();
        index = &hybrid_->index();
    }
    kv_elastic->shrink(pool, offload->engine().elastic_frames(), device.stream, [this] { device.synchronize(); }, index);
}

std::uint32_t ProgramImpl::kv_growable_pages() const noexcept {
    if (!kv_elastic) { return 0; }
    const DeviceKVPagePool& pool = decoder->text_kv.page_pool();
    return pool.capacity_pages() - pool.backed_pages();
}

} // namespace infernix::models::qwen3_5::detail
