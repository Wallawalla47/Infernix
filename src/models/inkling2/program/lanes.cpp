#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

MemoryUsage ProgramImpl::memory_usage() const noexcept {
    MemoryUsage out;
    out.device.weights   = p_.model.device_weight_bytes();
    // As the Qwen3.5 family's: the pool less the pages only the prefix cache holds (its evictable blocks, `prefix`),
    // and of the rest the pages requests hold (every allocated page but the scratch page and those blocks: a lane's
    // own, and the cached blocks its row maps).
    const std::uint64_t cached = cache_only_pages();
    out.device.prefix    = cached * plan_.page_bytes;
    out.device.kv        = plan_.kv > out.device.prefix ? plan_.kv - out.device.prefix : 0U;
    out.device.kv_used   = std::uint64_t{request_pages()} * plan_.page_bytes;
    out.device.state     = plan_.state + plan_.io + plan_.capture_stage;
    out.device.workspace = plan_.workspace;
    out.device.adapter   = p_.adapter_bytes(); // --lora's factors and --ablate's direction (0 without them)
    out.device.cuda_graphs = graph_bytes_.load(std::memory_order_relaxed);
    // The plan's untaken share less what the graphs instantiated since took from it.
    const std::uint64_t since = out.device.cuda_graphs > reserved_graphs_ ? out.device.cuda_graphs - reserved_graphs_ : 0U;
    out.device.reserved       = reserved_bytes_ > since ? reserved_bytes_ - since : 0U;
    out.host.staging   = host_.size();
    return out;
}

MemorySummary ProgramImpl::memory_summary() const noexcept {
    MemorySummary out;
    out.max_context      = o_.max_context;
    out.kv_capacity      = (plan_.kv_pages - 1U) * static_cast<std::uint32_t>(ops::inkling2::kKeyUnit); // the pool
                                                                                                      // the lanes share
    out.kv_cache         = kv_storage(o_.kv_codec);
    out.kv_payload_bytes = plan_.kv;
    out.cuda_graph_allowance_bytes = plan_.graphs;
    out.cuda_graph_measured_bytes  = graph_bytes_.load(std::memory_order_relaxed);
    out.adapter_bytes    = p_.adapter_bytes();
    return out;
}

} // namespace infernix::models::inkling2::detail
