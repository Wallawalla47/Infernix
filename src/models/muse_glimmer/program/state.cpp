#include "models/muse_glimmer/program/state.h"

#include <stdexcept>

namespace infernix::models::muse_glimmer {

TargetStateLayout plan_target_state(LayoutBuilder& builder, std::uint32_t lanes, std::uint32_t positions,
                                    std::uint32_t pages, KvCacheStorage kv, std::uint32_t tree_columns) {
    if (lanes == 0 || lanes > 8 || positions == 0 || pages == 0) {
        throw std::invalid_argument("Muse Glimmer: invalid lane state geometry");
    }
    TargetStateLayout out;
    out.lanes          = lanes;
    out.kv             = kv;
    out.pages_per_lane = pages_through(positions);
    DeviceKVPagePoolSpec spec;
    spec.page_group_count = pages;
    for (std::uint32_t layer = 0; layer < kTargetGlobalLayers; ++layer) {
        if (kv == KvCacheStorage::BFloat16) { // K, then V
            for (const DType type : {DType::BF16, DType::FP16}) { spec.geometry.planes.push_back({type, static_cast<std::int32_t>(kKvRowValues), 1}); }
            continue;
        }
        const auto row = ops::inkling2::kv_row_bytes(target_codec(kv));
        for (const auto bytes : {row.key_code, row.key_side, row.value_code, row.value_side}) {
            spec.geometry.planes.push_back({DType::U8, static_cast<std::int32_t>(kTargetKvHeads * bytes), 1});
        }
    }
    out.pool   = plan_device_kv_page_pool(builder, spec);
    out.tables = builder.add_tensor(DType::I32, {static_cast<int>(out.pages_per_lane), static_cast<int>(lanes)}, 256,
                                    "Muse page tables");
    out.rings  = builder.add(lanes * kRingLaneBytes, 256, "Muse sliding-window rings");
    if (kv == KvCacheStorage::Bf16Packed) {
        out.unpackable = builder.add_tensor(DType::I32, {static_cast<int>(lanes + tree_columns)}, 256, "Muse unpackable rows");
    }
    return out;
}

TargetPlanes TargetStateLayout::planes(DeviceSpan backing, std::uint32_t layer) const {
    if (layer >= kTargetLayers) { throw std::out_of_range("Muse Glimmer: layer"); }
    if (target_global_layer(layer)) {
        const auto plane     = [&](std::size_t at) { return static_cast<std::uint16_t*>(pool.planes.at(at).storage.bind(backing).data); };
        const std::size_t at = layer / 4;
        if (kv != KvCacheStorage::BFloat16) { return {plane(4 * at), plane(4 * at + 2), plane(4 * at + 1), plane(4 * at + 3)}; }
        return {plane(2 * at), plane(2 * at + 1)};
    }
    auto* const first      = static_cast<std::uint16_t*>(rings.bind(backing).data);
    const std::size_t ring = std::size_t{kTargetRingSlots} * kKvRowValues;
    const std::size_t at   = std::size_t{layer - layer / 4} * 2 * ring;
    return {first + at, first + at + ring};
}

} // namespace infernix::models::muse_glimmer
