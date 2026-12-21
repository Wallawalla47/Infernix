#include "models/mistral5/program/state.h"

#include "core/paged_kv_storage.h"

#include <stdexcept>

namespace infernix::models::mistral5 {
namespace {

DeviceKVPagePoolLayout pool(LayoutBuilder& builder, std::uint32_t pages, std::uint32_t layers,
                            KvCacheStorage storage, bool lossless = false) {
    DeviceKVPagePoolSpec spec;
    spec.page_group_count = pages;
    auto& planes = spec.geometry.planes;
    for (std::uint32_t i = 0; i < layers; ++i) {
        if (lossless) {
            planes.push_back({DType::BF16, 256, 1});
            planes.push_back({DType::BF16, 256, 1});
        } else if (storage != KvCacheStorage::Fp8Blocked) {
            const auto layout = paged_kv_storage_layout(storage, 256);
            for (const auto& p : {layout.key, layout.value}) {
                planes.push_back({p.data_dtype, p.data_leading_extent, 1});
                if (p.has_scale()) { planes.push_back({p.scale_dtype, p.scale_leading_extent, 1}); }
            }
        } else {
            planes.push_back({DType::U8, 528, 1});
        }
        planes.push_back({DType::FP8_E4M3FN, 128, 1});
        planes.push_back({DType::FP32, 1, 1});
    }
    return plan_device_kv_page_pool(builder, spec);
}

SparseMqaCache cache(const DeviceKVPagePoolLayout& layout, std::size_t& cursor, DeviceSpan backing,
                     KvCacheStorage storage) {
    const auto next = [&] { return layout.planes.at(cursor++).storage.bind(backing); };
    SparseMqaCache c;
    if (storage != KvCacheStorage::Fp8Blocked) {
        auto& kv = c.layer.kv;
        kv.storage = storage;
        kv.head_dim = 256;
        kv.num_kv_heads = 1;
        const auto planes = paged_kv_storage_layout(storage, 256);
        kv.k_pages = next();
        if (planes.key.has_scale()) { kv.k_scale_pages = next(); }
        kv.v_pages = next();
        if (planes.value.has_scale()) { kv.v_scale_pages = next(); }
    } else {
        c.blocked = next().view({528, 64, static_cast<int>(layout.spec.page_group_count)});
    }
    c.index_codes = next();
    c.index_scales = next();
    return c;
}

} // namespace

StateLayout plan_state(const TextConfig& config, StateSpec spec) {
    if (spec.lossless && (spec.storage != KvCacheStorage::BFloat16 || spec.draft_pages)) {
        throw std::invalid_argument("lossless Mistral 5 state requires BF16 pages without drafts");
    }
    if (spec.slots < 1 || spec.rows < 1 || !spec.main_pages || !config.blocks_of(Mixer::SparseMqa)) {
        throw std::invalid_argument("invalid Mistral 5 state geometry");
    }
    StateLayout layout;
    layout.spec = spec;
    LayoutBuilder b;
    layout.recurrent = plan_linear_attention_state_pool(
        b, {config.blocks_of(Mixer::Gdp), 16896, 3, 24, 64, 128, spec.slots});
    const auto layers = config.blocks_of(Mixer::SparseMqa);
    LayoutBuilder own;
    auto& region = spec.elastic_pages ? own : b;
    layout.main = pool(region, spec.main_pages, layers, spec.storage, spec.lossless);
    if (spec.draft_pages) { layout.draft = pool(region, spec.draft_pages, 1, KvCacheStorage::BFloat16); }
    if (spec.elastic_pages) { layout.page_bytes = own.finish(256); }
    if (kv_storage_has_exact_window(spec.storage)) {
        const auto plane = [&](DType type, int extent) {
            return b.add_tensor(type, {extent, kKVWindowSlots, 1, spec.slots}, 256, "MQA exact window");
        };
        for (std::uint32_t i = 0; i < layers; ++i) {
            layout.windows.push_back({plane(DType::I8, 256), plane(DType::I8, 256), plane(DType::FP16, 4),
                                      plane(DType::FP16, 4), plane(DType::I32, 2)});
        }
    }
    if (spec.storage == KvCacheStorage::Bf16Packed) { layout.flag_bytes = sizeof(std::int32_t) * spec.rows; }
    layout.bytes = b.finish(256);
    return layout;
}

DeviceKVPagePoolLayout StateLayout::page_bundle() const {
    auto result = main;
    if (draft) {
        if (draft->spec.page_group_count != main.spec.page_group_count) {
            throw std::logic_error("Mistral 5 requires paired page groups");
        }
        const auto& planes = draft->spec.geometry.planes;
        auto& all = result.spec.geometry.planes;
        all.insert(all.end(), planes.begin(), planes.end());
        result.planes.insert(result.planes.end(), draft->planes.begin(), draft->planes.end());
    }
    return result;
}

StateViews StateLayout::bind(DeviceSpan backing, Tensor selectors, std::span<std::int32_t> unpackable,
                             DeviceSpan pages) const {
    if (!page_bytes) { pages = backing; }
    if (!backing.data || !pages.data || pages.bytes < page_bytes || backing.bytes < bytes || unpackable.size_bytes() < flag_bytes ||
        (!windows.empty() && (!selectors.data || selectors.dtype != DType::I32 || !selectors.is_contiguous()))) {
        throw std::invalid_argument("Mistral 5 state backing or codec side storage is missing");
    }
    StateViews out;
    const LinearAttentionStatePool pool(backing, recurrent);
    out.all_layers = pool.all_layers_view();
    for (std::uint32_t i = 0; i < pool.layer_count(); ++i) {
        const auto layer = pool.layer_view(i);
        out.recurrent.push_back({layer.conv, layer.recurrent});
    }
    std::size_t cursor = 0;
    while (cursor < main.planes.size()) {
        auto c = cache(main, cursor, pages, spec.storage);
        if (flag_bytes) { c.layer.kv.unpackable = unpackable.data(); }
        if (!windows.empty()) {
            const auto& w = windows.at(out.attention.size());
            c.layer.kv.window = {w.k.bind(backing), w.v.bind(backing), w.ks.bind(backing), w.vs.bind(backing),
                                 w.tags.bind(backing), selectors};
        }
        out.attention.push_back(c);
    }
    if (draft) {
        cursor = 0;
        out.draft = cache(*draft, cursor, pages, KvCacheStorage::BFloat16);
    }
    return out;
}

} // namespace infernix::models::mistral5
