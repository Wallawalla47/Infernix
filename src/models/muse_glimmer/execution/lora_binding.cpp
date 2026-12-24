#include "models/muse_glimmer/execution/lora.h"

#include "models/muse_glimmer/execution/lora_layout.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <limits>
#include <regex>
#include <stdexcept>
#include <vector>

namespace infernix::models::muse_glimmer {
using namespace lora_layout;
namespace {

std::string base_named(const artifact::PeftLoraAdapter& adapter) {
    return adapter.base_model().empty() ? std::string{} : " (it names " + adapter.base_model() + ")";
}

} // namespace

LoraBinding bind_lora(const std::filesystem::path& path, bool lossless) {
    return bind_lora(std::make_shared<const artifact::PeftLoraAdapter>(path, lora_parts(lossless)), lossless);
}

LoraBinding bind_lora(std::shared_ptr<const artifact::PeftLoraAdapter> source, bool lossless) {
    LoraBinding binding;
    binding.adapter     = std::move(source);
    const auto& adapter = *binding.adapter;
    // The checkpoint's paths, or a text-only export's.
    static const std::regex kModule(R"(^model\.(language_model\.)?layers\.(\d+)\.(.+)$)");
    std::uint32_t largest = 0;
    std::string largest_module;
    std::optional<std::size_t> head;
    for (std::size_t index = 0; index < adapter.modules().size(); ++index) {
        const artifact::PeftLoraModule& m = adapter.modules()[index];
        if (!lossless && TokenLora::names_head(m.module)) {
            if (head) { refuse(adapter, "it holds module '" + m.module + "' twice"); }
            head = index;
            continue;
        }
        std::smatch match;
        const bool placed     = std::regex_match(m.module, match, kModule);
        const std::string leaf = placed ? match[3].str() : std::string{};
        const auto found = std::ranges::find_if(kLoraProjections, [&](const LoraProjection& p) { return leaf == p.path; });
        if (found == kLoraProjections.end()) {
            refuse(adapter, "it adapts module '" + m.module +
                                "'. Infernix adapts Muse Glimmer 1.5's text projections: self_attn.q_proj, k_proj, v_proj, gate_proj "
                                "and o_proj, mlp.gate_proj, up_proj and down_proj, the output head and the token embedding (not with "
                                "--lossless); not the vision tower or the drafter");
        }
        const std::string digits = match[2].str();
        std::uint64_t layer      = std::numeric_limits<std::uint64_t>::max(); // kept by a number past 64 bits
        (void)std::from_chars(digits.data(), digits.data() + digits.size(), layer);
        if (layer >= kTargetLayers) {
            refuse(adapter, "it adapts module '" + m.module + "', but this model has " + std::to_string(kTargetLayers) +
                                " layers: the adapter was trained for another base model" + base_named(adapter));
        }
        if (m.in != found->in || m.out != found->out) {
            refuse(adapter, "its module '" + m.module + "' maps [" + std::to_string(m.in) + "] to [" + std::to_string(m.out) +
                                "], but this model's projection maps [" + std::to_string(found->in) + "] to [" +
                                std::to_string(found->out) + "]: the adapter was trained for another base model" + base_named(adapter));
        }
        auto& slot = binding.layers[layer][static_cast<std::size_t>(found - kLoraProjections.begin())];
        if (slot) { refuse(adapter, "it holds module '" + m.module + "' twice"); }
        slot = index;
        if (m.rank > largest) {
            largest        = m.rank;
            largest_module = m.module;
        }
    }
    if (head || adapter.embedding()) { binding.tokens = std::make_shared<const TokenLora>(adapter, head, kTargetVocabSize, kTargetHiddenSize); }
    binding.rank = std::max(round_up16(largest), binding.tokens ? 16U : 0U);
    if (binding.rank > static_cast<std::uint32_t>(ops::kLoraMaxRank)) {
        refuse(adapter, "its rank is " + std::to_string(largest) + " (module '" + largest_module +
                            "'), and Infernix currently supports LoRA adapters up to rank " + std::to_string(ops::kLoraMaxRank));
    }
    return binding;
}

std::uint32_t LoraBinding::site_rank(std::uint32_t layer, LoraSite site) const {
    std::uint32_t largest = 0;
    for (std::size_t p = 0; p < kLoraProjections.size(); ++p) {
        if (kLoraProjections[p].site == site && layers[layer][p]) {
            largest = std::max(largest, round_up16(adapter->modules()[*layers[layer][p]].rank));
        }
    }
    return largest;
}

bool LoraBinding::always_alone(std::uint32_t layer, LoraSite site) const {
    bool any = false;
    for (std::size_t p = 0; p < kLoraProjections.size(); ++p) {
        if (kLoraProjections[p].site != site || !layers[layer][p]) { continue; }
        const artifact::PeftLoraModule& m = adapter->modules()[*layers[layer][p]];
        if (m.always != m.rank) { return false; }
        any = true;
    }
    return any;
}

std::size_t LoraBinding::device_bytes() const {
    std::size_t bytes = region(std::size_t{4} * rank * LoraTerms::kColumns * 2);
    for (std::uint32_t l = 0; l < kTargetLayers; ++l) {
        for (std::size_t p = 0; p < kLoraProjections.size(); ++p) {
            if (!layers[l][p] || always_alone(l, kLoraProjections[p].site)) { continue; }
            const std::size_t r = site_rank(l, kLoraProjections[p].site);
            bytes += r * kLoraProjections[p].in * 2; // a site's rows of A are one block, aligned as a whole
            bytes += region(r * kLoraProjections[p].out * 2) + kAlignment;
        }
    }
    return region(bytes) + (tokens ? region(tokens->bytes()) : 0);
}

std::size_t LoraBinding::lossless_device_bytes() const {
    std::size_t bytes = kAlignment;
    for (const auto& layer : layers) {
        for (std::size_t p = 0; p < layer.size(); ++p) {
            if (!layer[p]) { continue; }
            const std::size_t r = round_up16(adapter->modules()[*layer[p]].rank);
            bytes += region(r * kLoraProjections[p].in * 6) + region(r * kLoraProjections[p].out * 4);
        }
    }
    return bytes;
}

std::string LoraBinding::describe() const {
    std::size_t attention = 0, mlp = 0, adapted = 0;
    for (const auto& layer : layers) {
        std::size_t here = 0;
        for (std::size_t p = 0; p < layer.size(); ++p) {
            if (!layer[p]) { continue; }
            const LoraSite site = kLoraProjections[p].site;
            (site == LoraSite::AttentionInput || site == LoraSite::AttentionOutput ? attention : mlp) += 1;
            ++here;
        }
        adapted += here != 0 ? 1 : 0;
    }
    const auto& modules = adapter->modules();
    if (adapted == 0) { return tokens->describe() + ", " + adapter->dtype() + " factors"; }
    const auto [low, high] =
        std::ranges::minmax_element(modules, {}, [](const artifact::PeftLoraModule& m) { return m.rank; });
    const auto [weak, strong] =
        std::ranges::minmax_element(modules, {}, [](const artifact::PeftLoraModule& m) { return m.scale; });
    char line[512];
    std::snprintf(line, sizeof(line), "%zu attention and %zu MLP projections in %zu layers, rank %u%s, scale %g%s, %s factors, base %s",
                  attention, mlp, adapted, high->rank,
                  low->rank != high->rank ? (" (from " + std::to_string(low->rank) + ")").c_str() : "",
                  static_cast<double>(strong->scale), weak->scale != strong->scale ? " (varies)" : "", adapter->dtype().c_str(),
                  adapter->base_model().empty() ? "unnamed" : adapter->base_model().c_str());
    return tokens ? std::string(line) + "; " + tokens->describe() : std::string(line);
}

} // namespace infernix::models::muse_glimmer
