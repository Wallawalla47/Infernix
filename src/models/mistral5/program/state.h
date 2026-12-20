#pragma once

#include "core/paged_kv_cache.h"
#include "core/linear_attention_state.h"
#include "models/mistral5/config.h"
#include "models/mistral5/execution/gdp.h"
#include "models/mistral5/execution/sparse_mqa.h"

#include <optional>
#include <span>
#include <vector>

namespace infernix::models::mistral5 {

struct StateSpec {
    int slots;                  // recurrent and VQ window slots
    int rows;                   // execution table rows
    std::uint32_t main_pages;   // physical groups, including tails
    std::uint32_t draft_pages;  // independent, zero disables the drafter
    KvCacheStorage storage;
    bool lossless = false; // BF16 value words in addition to BF16 keys
    bool elastic_pages = false; // the page planes in a region of their own
};

struct StateViews {
    LinearAttentionStateAllLayersView all_layers;
    std::vector<GdpState> recurrent;
    std::vector<SparseMqaCache> attention;
    std::optional<SparseMqaCache> draft;
};

struct StateLayout {
    struct Window {
        TensorRegion k, v, ks, vs, tags;
    };

    StateSpec spec;
    LinearAttentionStatePoolLayout recurrent;
    DeviceKVPagePoolLayout main;
    std::optional<DeviceKVPagePoolLayout> draft;
    std::vector<Window> windows;
    std::size_t bytes = 0; // device backing, including alignment gaps
    std::size_t page_bytes = 0; // the page region (elastic_pages), not in `bytes`
    std::size_t flag_bytes = 0; // separate mapped host allocation for BF16 packed

    // One lease addresses matching trunk and draft page numbers.
    [[nodiscard]] DeviceKVPagePoolLayout page_bundle() const;

    // Caller zeros initial states and tags and owns the VQ selectors
    // (one per execution row in this call) and mapped overflow flags.
    [[nodiscard]] StateViews bind(DeviceSpan backing, Tensor selectors = {},
                                  std::span<std::int32_t> unpackable = {}, DeviceSpan pages = {}) const;
};

// A pool lease covers every layer's KV and index rows atomically. A draft
// page is separate from the trunk and always has BF16 K and FP16 V.
[[nodiscard]] StateLayout plan_state(const TextConfig& config, StateSpec spec);

} // namespace infernix::models::mistral5
