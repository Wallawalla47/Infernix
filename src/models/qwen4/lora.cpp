#include "models/qwen4/lora.h"

#include "models/lora_pair.h"

#include "artifact/schema.h"
#include "infernix/ops/lora.h"

#include <algorithm>
#include <charconv>
#include <initializer_list>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::qwen4 {
namespace {

// " (it names <base>)" when the adapter names its base model.
std::string base_named(const artifact::PeftLoraAdapter& adapter) {
    return adapter.base_model().empty() ? std::string{} : " (it names " + adapter.base_model() + ")";
}

// A refusal names the adapter, what it adapts that this model or Infernix cannot, and why.
[[noreturn]] void refuse(const artifact::PeftLoraAdapter& adapter, const std::string& what) {
    throw artifact::ArtifactError("LoRA adapter " + adapter.weights_path().parent_path().string() + " is refused: " +
                                  what);
}

std::uint64_t aligned(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }

constexpr const char* kAdapted =
    "Infernix adapts Qwen4-35B-A3B's linear_attn in_proj_qkv, in_proj_z, in_proj_a, in_proj_b and out_proj, its "
    "self_attn q_proj, k_proj, v_proj, o_proj and indexer.index_qk_proj, its mlp.shared_expert gate_proj, up_proj "
    "and down_proj, mlp.shared_expert_gate, the routed experts (mlp.experts) and the router (mlp.gate), "
    "the hyper-connections (input_mix_weight_down, input_mix_weight_up, block_inject_weight), the per-layer embeddings' "
    "key_proj and value_proj, the output head and the token embedding";

} // namespace

artifact::PeftParts lora_parts(const TextConfig& text) noexcept { return {.experts = !text.lossless, .embedding = !text.lossless, .whole = !text.lossless}; }

std::string lora_key(const std::string& module) {
    std::string key = lora_module_key(module);
    return key.find("hyper_connection") == std::string::npos ? key : std::string{}; // merged into the mixes' matrices
}

LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text, bool looped) {
    return bind_lora(std::make_shared<const artifact::PeftLoraAdapter>(path, lora_parts(text)), text, looped);
}

LoraBinding bind_lora(std::shared_ptr<const artifact::PeftLoraAdapter> adapter, const TextConfig& text, bool looped) {
    if (text.loops()) { throw std::logic_error("Qwen4 LoRA: bind the adapter to the stored layers, before the loop"); }
    LoraBinding binding;
    binding.lossless = text.lossless;
    binding.layers.resize(text.num_hidden_layers);
    // PEFT's module paths: the multimodal model's "model.language_model.layers.N", or a text-only export's
    // "model.layers.N".
    static const std::regex kModule(R"(^model\.(language_model\.)?layers\.(\d+)\.(self_attn|mlp|linear_attn|ple|attn_hyper_connection|mlp_hyper_connection)\.(.+)$)");
    const std::uint64_t H = text.hidden_size;
    const AttentionConfig& at = text.attention;
    const GdnConfig& g        = text.gdn;
    std::vector<SharedExpertModules> banked(text.moe.shared_bank ? text.num_hidden_layers : 0); // MoeConfig::shared_bank
    const auto rows16         = [](std::uint64_t n) { return static_cast<std::uint32_t>((n + 15) / 16 * 16); };
    binding.rows              = {.gdn_qkv     = rows16(g.conv_channels()),
                                 .gdn_z       = rows16(g.value_width()),
                                 .gdn_control = rows16(g.value_heads),
                                 .query       = rows16(2ULL * at.query_width()),
                                 .key         = rows16(at.key_width()),
                                 .value       = rows16(at.key_width()),
                                 .index_qk    = rows16(std::uint64_t(text.qsa.index_heads) * text.qsa.index_head_dim +
                                                       text.qsa.index_head_dim),
                                 .shared      = rows16(text.moe.shared_intermediate),
                                 .router      = rows16(text.moe.experts),
                                 .ple_key     = rows16(text.residual_width()),
                                 .ple_value   = rows16(H)};
    static const std::regex kFinalMixer(R"(^model\.(language_model\.)?hyper_connection_mixer\.(.+)$)");
    std::string max_rank_module;
    std::optional<std::size_t> head;
    for (std::size_t index = 0; index < adapter->modules().size(); ++index) {
        const artifact::PeftLoraModule& m = adapter->modules()[index];
        std::smatch match;
        if (!text.lossless && TokenLora::names_head(m.module)) {
            if (head) { refuse(*adapter, "it holds module '" + m.module + "' twice"); }
            head = index;
            continue;
        }
        // A hyper-connection mix's module: W_down [rank, S H], the injection rows [S, S H] and W_up [S H, rank], as the checkpoint names them.
        const auto mix = [&](LoraMix& into, const std::string& leaf, bool injects) {
            const std::uint64_t W = text.residual_width(), R = text.hc.rank;
            std::optional<std::size_t>* slot = leaf == "input_mix_weight_down" ? &into.down : leaf == "input_mix_weight_up" ? &into.up : injects && leaf == "block_inject_weight" ? &into.inject : nullptr;
            if (text.lossless) { refuse(*adapter, "it adapts the hyper-connections ('" + m.module + "'), which --lossless does not adapt"); }
            if (slot == nullptr) { refuse(*adapter, "it adapts module '" + m.module + "'. " + kAdapted); }
            const std::uint64_t in = leaf == "input_mix_weight_up" ? R : W, out = leaf == "input_mix_weight_up" ? W : leaf == "block_inject_weight" ? text.hc.streams : R;
            if (m.in != in || m.out != out) {
                refuse(*adapter, "its module '" + m.module + "' maps [" + std::to_string(m.in) + "] to [" + std::to_string(m.out) + "], but this model's maps [" + std::to_string(in) +
                                     "] to [" + std::to_string(out) + "]: the adapter was trained for another base model" + base_named(*adapter));
            }
            if (*slot) { refuse(*adapter, "it holds module '" + m.module + "' twice"); }
            *slot = index;
        };
        if (std::regex_match(m.module, match, kFinalMixer)) {
            mix(binding.final_mixer, match[2].str(), false);
            continue;
        }
        if (!std::regex_match(m.module, match, kModule)) {
            refuse(*adapter, "it adapts module '" + m.module +
                                 "', which is not a text layer's attention, linear-attention or MLP projection. " +
                                 kAdapted + "; not the vision tower, MTP or the drafter");
        }
        // A layer number past 64 bits is past every model's layers: it keeps the maximum and is refused below (stoull
        // would throw out_of_range, past the refusal).
        const std::string layer_digits = match[2].str();
        std::uint64_t layer = std::numeric_limits<std::uint64_t>::max();
        (void)std::from_chars(layer_digits.data(), layer_digits.data() + layer_digits.size(), layer);
        const std::string block = match[3].str(), leaf = match[4].str();
        if (layer >= text.num_hidden_layers) {
            refuse(*adapter, "it adapts module '" + m.module + "' in layer " + layer_digits +
                                 ", but this model has " + std::to_string(text.num_hidden_layers) +
                                 " layers: the adapter was trained for another base model" + base_named(*adapter));
        }
        LoraLayer& target = binding.layers[layer];
        const auto expect = [&](std::uint64_t in, std::uint64_t out) {
            if (m.in != in || m.out != out) {
                refuse(*adapter, "its module '" + m.module + "' maps [" + std::to_string(m.in) + "] to [" +
                                     std::to_string(m.out) + "], but this model's projection maps [" +
                                     std::to_string(in) + "] to [" + std::to_string(out) +
                                     "]: the adapter was trained for another base model" + base_named(*adapter));
            }
        };
        const auto place = [&](std::optional<std::size_t>& slot) {
            if (slot) { refuse(*adapter, "it holds module '" + m.module + "' twice"); }
            slot = index;
        };
        const MixerKind kind = text.layer_types.at(layer);
        if (block == "attn_hyper_connection" || block == "mlp_hyper_connection") {
            mix(block == "attn_hyper_connection" ? target.attn_hc : target.mlp_hc, leaf, true);
            continue;
        }
        if (block == "ple") {
            if (text.lossless) { refuse(*adapter, "it adapts the per-layer embeddings ('" + m.module + "'), which --lossless does not adapt"); }
            if (layer != text.ple.layer || (leaf != "key_proj" && leaf != "value_proj")) { refuse(*adapter, "it adapts per-layer embedding module '" + m.module + "'. " + kAdapted); }
            expect(text.ple.embed_dim, leaf == "key_proj" ? text.residual_width() : H);
            place(leaf == "key_proj" ? target.ple_key : target.ple_value);
        } else if (block == "linear_attn") {
            if (kind != MixerKind::Gdn) {
                refuse(*adapter, "it adapts linear-attention module '" + m.module +
                                     "', but that layer is a full-attention layer in this model: the adapter was "
                                     "trained for another base model" + base_named(*adapter));
            }
            if (leaf == "in_proj_qkv") {
                expect(H, g.conv_channels()); // query, key, then value channels
                place(target.gdn_qkv);
            } else if (leaf == "in_proj_z") {
                expect(H, g.value_width());
                place(target.gdn_z);
            } else if (leaf == "in_proj_a") {
                expect(H, g.value_heads);
                place(target.gdn_a);
            } else if (leaf == "in_proj_b") {
                expect(H, g.value_heads);
                place(target.gdn_b);
            } else if (leaf == "out_proj") {
                expect(g.value_width(), H);
                place(target.gdn_out);
            } else {
                refuse(*adapter, "it adapts linear-attention module '" + m.module + "'. " + kAdapted);
            }
        } else if (block == "self_attn") {
            if (kind != MixerKind::Attention) {
                refuse(*adapter, "it adapts attention module '" + m.module +
                                     "', but that layer is a linear-attention (Gated DeltaNet) layer in this model: "
                                     "the adapter was trained for another base model" + base_named(*adapter));
            }
            if (leaf == "q_proj") {
                expect(H, 2ULL * at.query_width()); // each head's query rows, then its output gate's
                place(target.query);
            } else if (leaf == "k_proj") {
                expect(H, at.key_width());
                place(target.key);
            } else if (leaf == "v_proj") {
                expect(H, at.key_width());
                place(target.value);
            } else if (leaf == "indexer.index_qk_proj") {
                // The index query's rows (index_heads x index_head_dim), then the one index key head's.
                expect(H, std::uint64_t(text.qsa.index_heads) * text.qsa.index_head_dim + text.qsa.index_head_dim);
                place(target.index_qk);
            } else if (leaf == "o_proj") {
                expect(at.query_width(), H);
                place(target.output);
            } else {
                refuse(*adapter, "it adapts attention module '" + m.module + "'. " + kAdapted);
            }
        } else {
            const auto shared = [&](std::optional<std::size_t>& slot, std::optional<std::size_t> SharedExpertModules::* part) {
                if (text.moe.shared_bank) {
                    if (text.lossless) {
                        refuse(*adapter, "it adapts shared-expert module '" + m.module + "', which this artifact stores in its expert bank and --lossless does not adapt there");
                    }
                    place(banked[layer].*part);
                    if (!looped) { return; }
                }
                place(slot);
            };
            const std::uint64_t I = text.moe.shared_intermediate;
            if (leaf == "shared_expert.gate_proj") {
                expect(H, I);
                shared(target.shared_gate, &SharedExpertModules::gate);
            } else if (leaf == "shared_expert.up_proj") {
                expect(H, I);
                shared(target.shared_up, &SharedExpertModules::up);
            } else if (leaf == "shared_expert.down_proj") {
                expect(I, H);
                shared(target.shared_down, &SharedExpertModules::down);
            } else if (leaf == "shared_expert_gate") {
                expect(H, 1);
                place(target.shared_score);
            } else if (leaf == "gate") {
                if (text.lossless) { refuse(*adapter, "it adapts the router ('" + m.module + "'), which --lossless does not adapt"); }
                expect(H, text.moe.experts);
                place(target.router);
            } else {
                refuse(*adapter, "it adapts MLP module '" + m.module +
                                     "'. " + kAdapted);
            }
        }
        if (m.rank > binding.max_rank) {
            binding.max_rank = m.rank;
            max_rank_module  = m.module;
        }
    }
    if (lora_padded_rank(binding.max_rank) > kLoraMaxRank) {
        refuse(*adapter, "its rank is " + std::to_string(binding.max_rank) + " (module '" + max_rank_module +
                             "'), and Infernix currently supports LoRA adapters up to rank " +
                             std::to_string(kLoraMaxRank));
    }
    // Whole trained rows (modules_to_save): the router's and the shared expert's score's.
    for (std::size_t index = 0; index < adapter->whole_weights().size(); ++index) {
        const artifact::PeftWholeWeight& w = adapter->whole_weights()[index];
        std::smatch match;
        const bool placed      = std::regex_match(w.module, match, kModule) && match[3].str() == "mlp" && (match[4].str() == "gate" || match[4].str() == "shared_expert_gate");
        const std::string leaf = placed ? match[4].str() : std::string{}, digits = placed ? match[2].str() : std::string{};
        std::uint64_t layer    = std::numeric_limits<std::uint64_t>::max();
        (void)std::from_chars(digits.data(), digits.data() + digits.size(), layer);
        if (layer >= text.num_hidden_layers) { refuse(*adapter, "it replaces the whole weight of '" + w.module + "', which Infernix does not take: only the router's (mlp.gate) and the shared expert's score's"); }
        if (w.in != H || w.out != (leaf == "gate" ? text.moe.experts : 1U)) { refuse(*adapter, "its whole weight '" + w.module + "' has another shape than this model's" + base_named(*adapter)); }
        auto& slot = leaf == "gate" ? binding.layers[layer].whole_router : binding.layers[layer].whole_score;
        if (slot || (leaf == "gate" ? binding.layers[layer].router : binding.layers[layer].shared_score)) { refuse(*adapter, "it changes '" + w.module + "' twice"); }
        slot = index;
    }
    if (head || adapter->embedding()) { binding.tokens = std::make_shared<const TokenLora>(*adapter, head, text.vocab_size, H); }
    if (!adapter->expert_pairs().empty() || std::ranges::any_of(banked, &SharedExpertModules::any)) {
        static const std::regex kExperts(R"(^model\.(language_model\.)?layers\.(\d+)\.mlp\.experts$)");
        const auto layer_of = [&](const std::string& module) {
            std::smatch match;
            if (!std::regex_match(module, match, kExperts)) { refuse(*adapter, "it adapts experts at '" + module + "'. " + kAdapted); }
            const std::string digits = match[2].str();
            std::size_t layer        = std::numeric_limits<std::size_t>::max();
            (void)std::from_chars(digits.data(), digits.data() + digits.size(), layer);
            return layer;
        };
        binding.experts = std::make_shared<ExpertLoraBank>(
            adapter, artifact::ExpertGeometry{.experts = text.moe.experts, .hidden = H, .intermediate = text.moe.intermediate, .gated = true},
            text.num_hidden_layers, layer_of, banked);
        if (binding.experts->empty()) { binding.experts.reset(); }
    }
    binding.adapter = std::move(adapter);
    return binding;
}

std::uint64_t LoraBinding::device_bytes() const {
    std::uint64_t bytes = 0;
    if (!lossless) {
        (void)site_layout(&bytes);
        return bytes + (experts ? experts->bytes() : 0) + (tokens ? tokens->bytes() : 0);
    }
    for (const artifact::PeftLoraModule& m : adapter->modules()) {
        const std::uint64_t r = lora_padded_rank(m.rank);
        bytes += aligned(r * 3 * m.in * sizeof(std::uint16_t)) + aligned(m.out * r * sizeof(float));
    }
    return bytes;
}

std::vector<LoraSiteLayout> LoraBinding::site_layout(std::uint64_t* bytes) const {
    std::vector<LoraSiteLayout> sites;
    std::uint64_t size = 0;
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        const LoraLayer& l = layers[layer];
        // A slot of a parent: the module (if the adapter has it) and its rows in the parent (0: its own out).
        struct Slot {
            const std::optional<std::size_t>* module;
            std::uint32_t rows;
        };
        using Parent = std::initializer_list<Slot>;
        const auto site = [&](LoraSiteKind kind, std::initializer_list<Parent> parents) {
            LoraSiteLayout s{.layer = layer, .kind = kind};
            for (const Parent& parent : parents) {
                for (const Slot& slot : parent) {
                    if (slot.module->has_value()) { s.modules.push_back(**slot.module); }
                }
            }
            if (s.modules.empty()) { return; }
            for (const std::size_t i : s.modules) { s.rank = std::max(s.rank, lora_term_rank(module(i).rank)); }
            constexpr std::uint64_t kChunk = ops::kLoraShrinkChunk;
            s.in       = lossless ? module(s.modules.front()).in : (module(s.modules.front()).in + kChunk - 1) / kChunk * kChunk; // one input a site (bind_lora's shapes)
            s.a_offset = size;
            size += aligned(s.modules.size() * s.rank * s.in * sizeof(std::uint16_t));
            for (const Parent& parent : parents) {
                bool any            = false;
                std::uint32_t total = 0;
                for (const Slot& slot : parent) {
                    any |= slot.module->has_value();
                    total += slot.rows != 0 ? slot.rows
                             : slot.module->has_value() ? static_cast<std::uint32_t>((module(**slot.module).out + 15) / 16 * 16)
                                                         : 0;
                }
                if (!any) { continue; }
                std::uint32_t row = 0;
                for (const Slot& slot : parent) {
                    const std::uint32_t n =
                        slot.rows != 0 ? slot.rows
                        : slot.module->has_value() ? static_cast<std::uint32_t>((module(**slot.module).out + 15) / 16 * 16)
                                                    : 0;
                    if (slot.module->has_value()) {
                        s.b_offsets.push_back(size + std::uint64_t(row) * s.rank * sizeof(std::uint16_t));
                        s.parent_rows.push_back(row);
                    }
                    row += n;
                }
                size += aligned(std::uint64_t(total) * s.rank * sizeof(std::uint16_t));
            }
            sites.push_back(std::move(s));
        };
        site(LoraSiteKind::GdnInput, {{{&l.gdn_qkv, rows.gdn_qkv}, {&l.gdn_z, rows.gdn_z}},
                                      {{&l.gdn_a, rows.gdn_control}, {&l.gdn_b, rows.gdn_control}}});
        site(LoraSiteKind::AttentionInput, {{{&l.query, rows.query},
                                             {&l.key, rows.key},
                                             {&l.value, rows.value},
                                             {&l.index_qk, rows.index_qk}}});
        site(LoraSiteKind::MixerOutput, {{{&l.gdn_out, 0}}, {{&l.output, 0}}}); // a layer's mixer is one or the other
        // The router's rows stand before the score's only where the adapter has them.
        site(LoraSiteKind::SharedInput, {{{&l.shared_gate, rows.shared}, {&l.shared_up, rows.shared}},
                                         {{&l.router, l.router ? rows.router : 0}, {&l.shared_score, 0}}});
        site(LoraSiteKind::SharedDown, {{{&l.shared_down, 0}}});
        site(LoraSiteKind::Ple, {{{&l.ple_key, rows.ple_key}, {&l.ple_value, rows.ple_value}}});
    }
    if (bytes != nullptr) { *bytes = size; }
    return sites;
}

bool LoraBinding::rewrites() const noexcept {
    return final_mixer.any() || std::any_of(layers.begin(), layers.end(), [](const LoraLayer& l) { return l.attn_hc.any() || l.mlp_hc.any() || l.whole_router || l.whole_score; });
}

void require_lora_widths(const LoraBinding& binding, const TextConfig& text) {
    const auto takes = [](std::uint32_t width) {
        constexpr auto kChunk = static_cast<std::uint32_t>(ops::kLoraShrinkChunk);
        return width % kChunk == 0 || (width % 16 == 0 && width < kChunk * static_cast<std::uint32_t>(ops::kLoraShrinkGroup));
    };
    const auto refuse_width = [&](const char* what, std::uint32_t width) {
        throw artifact::ArtifactError("LoRA adapter " + binding.source().string() + " is refused: it adapts " + what + ", whose " + std::to_string(width) +
                                      " inputs on this model Infernix's LoRA kernels do not take");
    };
    for (const LoraLayer& layer : binding.layers) {
        if (layer.shared_down && !takes(text.moe.shared_intermediate)) { refuse_width("the shared expert's down_proj", text.moe.shared_intermediate); }
        if ((layer.ple_key || layer.ple_value) && !takes(text.ple.embed_dim)) { refuse_width("the per-layer embeddings' projections", text.ple.embed_dim); }
    }
}

std::string LoraBinding::describe() const {
    // Each adapted projection kind, the layers it covers, and the ranks.
    std::map<std::string, std::uint32_t> kinds; // kind -> layers
    std::uint32_t adapted = 0, min_rank = max_rank;
    const auto count = [&](const std::optional<std::size_t>& slot, const char* name) {
        if (!slot) { return; }
        kinds[name] += 1;
        min_rank = std::min(min_rank, module(*slot).rank);
    };
    for (const LoraLayer& l : layers) {
        adapted += l.any() ? 1U : 0U;
        count(l.gdn_qkv, "in_proj_qkv");
        count(l.gdn_z, "in_proj_z");
        count(l.gdn_a, "in_proj_a");
        count(l.gdn_b, "in_proj_b");
        count(l.gdn_out, "out_proj");
        count(l.query, "q_proj");
        count(l.key, "k_proj");
        count(l.value, "v_proj");
        count(l.index_qk, "index_qk_proj");
        count(l.output, "o_proj");
        count(l.shared_gate, "shared gate_proj");
        count(l.shared_up, "shared up_proj");
        count(l.shared_down, "shared down_proj");
        count(l.shared_score, "shared_expert_gate");
        count(l.router, "router");
        count(l.ple_key, "PLE key_proj");
        count(l.ple_value, "PLE value_proj");
        for (const LoraMix* mix : {&l.attn_hc, &l.mlp_hc}) {
            count(mix->down, "hyper-connection down");
            count(mix->inject, "hyper-connection inject");
            count(mix->up, "hyper-connection up");
        }
        kinds["whole router"] += l.whole_router ? 1U : 0U;
        kinds["whole shared_expert_gate"] += l.whole_score ? 1U : 0U;
    }
    std::erase_if(kinds, [](const auto& kind) { return kind.second == 0; });
    count(final_mixer.down, "final mix down");
    count(final_mixer.up, "final mix up");
    std::ostringstream out;
    const std::string beside = (experts ? experts->describe() : std::string()) + (experts && tokens ? "; " : "") + (tokens ? tokens->describe() : std::string());
    if (kinds.empty()) {
        out << (beside.empty() ? std::string("nothing") : beside) << (adapter->rslora() ? " (rsLoRA)" : "") << ", " << adapter->dtype() << " factors";
        return out.str();
    }
    out << adapter->modules().size() << " modules in " << adapted << " of " << layers.size() << " layers (";
    bool first = true;
    for (const auto& [name, n] : kinds) {
        out << (first ? "" : ", ") << name << " x" << n;
        first = false;
    }
    out << "), rank " << (min_rank == max_rank ? std::to_string(max_rank)
                                               : std::to_string(min_rank) + "-" + std::to_string(max_rank))
        << (adapter->rslora() ? " (rsLoRA)" : "") << (beside.empty() ? beside : "; " + beside) << ", " << adapter->dtype() << " factors";
    return out.str();
}

std::vector<float> lora_query_rows(const std::vector<float>& b, std::uint32_t heads, std::uint32_t head_dim,
                                   std::uint32_t rank) {
    const std::size_t d = head_dim;
    if (b.size() != 2 * std::size_t(heads) * d * rank) {
        throw std::logic_error("Qwen4 LoRA: q_proj's lora_B is not [2 x query width, rank]");
    }
    std::vector<float> out(b.size());
    for (std::size_t head = 0; head < heads; ++head) {
        for (std::size_t part = 0; part < 2; ++part) {
            for (std::size_t j = 0; j < d; ++j) {
                const std::size_t from = (head * 2 * d + part * d + j) * rank;
                const std::size_t to   = (part * heads * d + head * d + j) * rank;
                std::copy_n(b.begin() + static_cast<std::ptrdiff_t>(from), rank,
                            out.begin() + static_cast<std::ptrdiff_t>(to));
            }
        }
    }
    return out;
}

} // namespace infernix::models::qwen4
