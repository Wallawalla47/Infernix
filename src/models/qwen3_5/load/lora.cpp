#include "models/qwen3_5/load/lora.h"

#include "artifact/schema.h"
#include "infernix/ops/lora.h"

#include <algorithm>
#include <charconv>
#include <array>
#include <cstdio>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::qwen3_5 {
namespace {

std::uint32_t round_up16(std::uint32_t value) { return (value + 15U) / 16U * 16U; }

// " (it names <base>)" when the adapter names its base model.
std::string base_named(const artifact::PeftLoraAdapter& adapter) {
    return adapter.base_model().empty() ? std::string{} : " (it names " + adapter.base_model() + ")";
}

// A refusal names the adapter, what it adapts that this model or Infernix cannot, and why.
[[noreturn]] void refuse(const artifact::PeftLoraAdapter& adapter, const std::string& what) {
    throw artifact::ArtifactError("LoRA adapter " + adapter.weights_path().parent_path().string() + " is refused: " +
                                  what);
}

} // namespace

artifact::PeftParts lora_parts(const TextConfig& text) noexcept { return {.experts = std::holds_alternative<MoeConfig>(text.ffn), .embedding = true}; }

LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text, bool shared_bank) {
    return bind_lora(std::make_shared<const artifact::PeftLoraAdapter>(path, lora_parts(text)), text, shared_bank);
}

LoraBinding bind_lora(std::shared_ptr<const artifact::PeftLoraAdapter> adapter, const TextConfig& text, bool shared_bank) {
    LoraBinding binding;
    binding.layers.resize(text.num_hidden_layers);
    const auto* dense = std::get_if<DenseConfig>(&text.ffn);
    const auto* mixture = std::get_if<MoeConfig>(&text.ffn);
    std::vector<MoeLoraModules> mixtures(mixture != nullptr ? text.num_hidden_layers : 0);
    std::vector<SharedExpertModules> banked(shared_bank ? text.num_hidden_layers : 0);
    // PEFT's module paths for a Qwen3.5 checkpoint: the multimodal model's "model.language_model.layers.N", or a
    // text-only export's "model.layers.N".
    static const std::regex kModule(R"(^model\.(language_model\.)?layers\.(\d+)\.(self_attn|mlp|linear_attn)\.(.+)$)");
    std::uint32_t max_rank = 0;
    std::string max_rank_module;
    std::optional<std::size_t> head;
    for (std::size_t index = 0; index < adapter->modules().size(); ++index) {
        const artifact::PeftLoraModule& m = adapter->modules()[index];
        std::smatch match;
        if (TokenLora::names_head(m.module)) {
            if (head) { refuse(*adapter, "it holds module '" + m.module + "' twice"); }
            head = index;
            continue;
        }
        if (!std::regex_match(m.module, match, kModule)) {
            refuse(*adapter, "it adapts module '" + m.module +
                                 "', which is not a text layer's attention, linear-attention or MLP projection. Infernix "
                                 "adapts the text layers' q_proj, k_proj, v_proj, o_proj, linear_attn's in_proj_qkv, "
                                 "in_proj_z, in_proj_a, in_proj_b and out_proj, and gate_proj, up_proj and down_proj, the "
                                 "output head and the token embedding, not the vision tower or MTP");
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
                                     std::to_string(m.out) + "], but this model's projection maps [" + std::to_string(in) +
                                     "] to [" + std::to_string(out) + "]: the adapter was trained for another base model" +
                                     base_named(*adapter));
            }
        };
        const auto place = [&](std::optional<std::size_t>& slot) {
            if (slot) { refuse(*adapter, "it holds module '" + m.module + "' twice"); }
            slot = index;
        };
        if (block == "linear_attn") {
            if (text.layer_types.at(layer) != MixerKind::LinearAttention || !text.gdn) {
                refuse(*adapter, "it adapts linear-attention module '" + m.module +
                                     "', but that layer is a full-attention layer in this model: the adapter was trained "
                                     "for another base model" + base_named(*adapter));
            }
            const GdnConfig& g = *text.gdn;
            if (leaf == "in_proj_qkv") {
                expect(text.hidden_size, 2 * g.key_width() + g.value_width()); // query, key, then value channels
                place(target.gdn_qkv);
            } else if (leaf == "in_proj_z") {
                expect(text.hidden_size, g.value_width());
                place(target.gdn_z);
            } else if (leaf == "in_proj_a") {
                expect(text.hidden_size, g.linear_num_value_heads);
                place(target.gdn_a);
            } else if (leaf == "in_proj_b") {
                expect(text.hidden_size, g.linear_num_value_heads);
                place(target.gdn_b);
            } else if (leaf == "out_proj") {
                expect(g.value_width(), text.hidden_size);
                place(target.gdn_output);
            } else {
                refuse(*adapter, "it adapts linear-attention module '" + m.module +
                                     "'; Infernix adapts in_proj_qkv, in_proj_z, in_proj_a, in_proj_b and out_proj");
            }
        } else if (block == "self_attn") {
            if (text.layer_types.at(layer) != MixerKind::FullAttention || !text.attention) {
                refuse(*adapter, "it adapts attention module '" + m.module +
                                     "', but that layer is a linear-attention (Gated DeltaNet) layer in this model: the "
                                     "adapter was trained for another base model" + base_named(*adapter));
            }
            const AttentionConfig& a = *text.attention;
            if (leaf == "q_proj") {
                expect(text.hidden_size, 2 * a.query_width()); // each head's query rows, then its output gate's
                place(target.query);
            } else if (leaf == "k_proj") {
                expect(text.hidden_size, a.key_width());
                place(target.key);
            } else if (leaf == "v_proj") {
                expect(text.hidden_size, a.key_width());
                place(target.value);
            } else if (leaf == "o_proj") {
                expect(a.query_width(), text.hidden_size);
                place(target.output);
            } else {
                refuse(*adapter, "it adapts attention module '" + m.module +
                                     "'; Infernix adapts q_proj, k_proj, v_proj and o_proj");
            }
        } else {
            if (mixture != nullptr) {
                MoeLoraModules& own       = mixtures[layer];
                const std::uint64_t inner = mixture->shared_expert_intermediate_size;
                if (leaf == "gate") {
                    expect(text.hidden_size, mixture->num_experts);
                    place(own.router);
                } else if (leaf == "shared_expert_gate") {
                    expect(text.hidden_size, 1);
                    place(own.score);
                } else if (leaf == "shared_expert.gate_proj") {
                    expect(text.hidden_size, inner);
                    place(shared_bank ? banked[layer].gate : own.gate);
                } else if (leaf == "shared_expert.up_proj") {
                    expect(text.hidden_size, inner);
                    place(shared_bank ? banked[layer].up : own.up);
                } else if (leaf == "shared_expert.down_proj") {
                    expect(inner, text.hidden_size);
                    place(shared_bank ? banked[layer].down : own.down);
                } else {
                    refuse(*adapter, "it adapts MLP module '" + m.module +
                                         "'; Infernix adapts a mixture's experts, its router (gate), and its shared_expert gate_proj, up_proj and down_proj "
                                         "and shared_expert_gate");
                }
            } else if (leaf == "gate_proj") {
                expect(text.hidden_size, dense->intermediate_size);
                place(target.gate);
            } else if (leaf == "up_proj") {
                expect(text.hidden_size, dense->intermediate_size);
                place(target.up);
            } else if (leaf == "down_proj") {
                expect(dense->intermediate_size, text.hidden_size);
                place(target.down);
            } else {
                refuse(*adapter, "it adapts MLP module '" + m.module +
                                     "'; Infernix adapts gate_proj, up_proj and down_proj");
            }
        }
        if (m.rank > max_rank) {
            max_rank        = m.rank;
            max_rank_module = m.module;
        }
    }
    binding.padded_rank = round_up16(max_rank);
    if (binding.padded_rank > static_cast<std::uint32_t>(ops::kLoraMaxRank)) {
        refuse(*adapter, "its rank is " + std::to_string(max_rank) + " (module '" + max_rank_module +
                             "'), and Infernix currently supports LoRA adapters up to rank " +
                             std::to_string(ops::kLoraMaxRank));
    }
    // The shrink reads its input in groups of 1024 values.
    constexpr std::uint64_t kGroup = static_cast<std::uint64_t>(ops::kLoraShrinkChunk) * ops::kLoraShrinkGroup;
    const auto shrinkable = [&](std::uint64_t k, const char* what) {
        if (k % kGroup != 0) {
            refuse(*adapter, std::string("this model's ") + what + " width " + std::to_string(k) +
                                 " is not a multiple of 1024, which Infernix's LoRA kernels need");
        }
    };
    shrinkable(text.hidden_size, "the hidden");
    if (head || adapter->embedding()) { binding.tokens = std::make_shared<const TokenLora>(*adapter, head, text.vocab_size, text.hidden_size); }
    if (std::any_of(mixtures.begin(), mixtures.end(), [](const MoeLoraModules& m) { return m.any(); })) {
        binding.moe = std::make_shared<const MoeLora>(*adapter, mixtures, mixture->num_experts, mixture->shared_expert_intermediate_size);
    }
    if (!adapter->expert_pairs().empty() || std::ranges::any_of(banked, &SharedExpertModules::any)) {
        static const std::regex kExperts(R"(^model\.(language_model\.)?layers\.(\d+)\.mlp\.experts$)");
        auto experts = std::make_shared<const ExpertLoraBank>(
            adapter, artifact::ExpertGeometry{.experts = mixture->num_experts, .hidden = text.hidden_size, .intermediate = mixture->moe_intermediate_size, .gated = true},
            text.num_hidden_layers, [&](const std::string& module) {
                std::smatch match;
                if (!std::regex_match(module, match, kExperts)) { refuse(*adapter, "it adapts experts at '" + module + "', which this model does not have"); }
                const std::string digits = match[2].str();
                std::size_t layer        = std::numeric_limits<std::size_t>::max();
                (void)std::from_chars(digits.data(), digits.data() + digits.size(), layer);
                return layer;
            },
            banked);
        if (!experts->empty()) { binding.experts = std::move(experts); }
    }
    if (text.attention) { shrinkable(text.attention->query_width(), "the attention output"); }
    if (text.gdn) { shrinkable(text.gdn->value_width(), "the linear-attention output"); }
    if (dense != nullptr) { shrinkable(dense->intermediate_size, "the MLP intermediate"); }
    binding.modules    = adapter->modules();
    if (adapter->gated() != nullptr) {
        // A module that one of two joined adapters has is read as that adapter's own, so that equal factors are laid out once (execution/lora_parameters.cpp).
        binding.parts.resize(binding.modules.size());
        for (std::size_t i = 0; i < binding.modules.size(); ++i) {
            const artifact::PeftLoraModule& m = binding.modules[i];
            if (m.always != 0 && m.always != m.rank) { continue; }
            const auto& of = m.always != 0 ? adapter->always_on() : adapter->gated();
            const auto own = std::ranges::find(of->modules(), m.module, &artifact::PeftLoraModule::module);
            if (own == of->modules().end()) { throw std::logic_error("LoRA binding: a joined module has no source"); }
            binding.parts[i] = {LoraPart{std::shared_ptr<const artifact::SafetensorsFile>(of, &of->file()), own->a_tensor, own->b_tensor, m.rank}};
        }
    }
    binding.source     = adapter->weights_path().parent_path();
    binding.dtype      = adapter->dtype();
    binding.base_model = adapter->base_model();
    // The file lives as long as the adapter that owns it.
    binding.file = std::shared_ptr<const artifact::SafetensorsFile>(adapter, &adapter->file());
    return binding;
}

std::vector<float> LoraBinding::read_a(std::size_t index) const {
    if (index >= parts.size() || parts[index].empty()) { return file->read_f32(module(index).a_tensor); }
    const artifact::PeftLoraModule& m = module(index);
    std::vector<float> a(static_cast<std::size_t>(m.rank) * m.in, 0.0F);
    for (const LoraPart& part : parts[index]) {
        const std::vector<float> rows = part.file->read_f32(part.a_tensor);
        if (rows.size() != static_cast<std::size_t>(part.rank) * m.in || part.offset + part.rank > m.rank) {
            throw std::logic_error("LoRA binding: a part's lora_A does not fit module " + m.module);
        }
        std::copy(rows.begin(), rows.end(), a.begin() + static_cast<std::ptrdiff_t>(part.offset * m.in));
    }
    return a;
}

std::vector<float> LoraBinding::read_b(std::size_t index) const {
    if (index < parts.size() && !parts[index].empty()) {
        const artifact::PeftLoraModule& m = module(index);
        std::vector<float> b(m.out * m.rank, 0.0F);
        for (const LoraPart& part : parts[index]) {
            const std::vector<float> columns = part.file->read_f32(part.b_tensor);
            if (columns.size() != m.out * part.rank || part.offset + part.rank > m.rank ||
                (!part.b_rank_scale.empty() && part.b_rank_scale.size() != part.rank)) {
                throw std::logic_error("LoRA binding: a part's lora_B does not fit module " + m.module);
            }
            for (std::uint64_t row = 0; row < m.out; ++row) {
                for (std::uint32_t j = 0; j < part.rank; ++j) {
                    float value = columns[row * part.rank + j];
                    if (!part.b_rank_scale.empty()) { value *= part.b_rank_scale[j]; }
                    b[row * m.rank + part.offset + j] = value * part.b_factor;
                }
            }
        }
        return b;
    }
    std::vector<float> b = file->read_f32(module(index).b_tensor);
    if (index < b_rank_scales.size() && !b_rank_scales[index].empty()) {
        const std::vector<float>& scales = b_rank_scales[index];
        const std::size_t rank           = module(index).rank;
        if (scales.size() != rank || b.size() % rank != 0) {
            throw std::logic_error("LoRA binding: a rank scale row does not match module " + module(index).module);
        }
        for (std::size_t i = 0; i < b.size(); ++i) { b[i] *= scales[i % rank]; }
    }
    return b;
}

LoraBinding merge_lora(const LoraBinding& loop, const LoraBinding& user, std::span<const std::uint32_t> layer_of) {
    if (layer_of.size() != loop.layers.size()) {
        throw std::logic_error("merge_lora: one stored layer per binding layer is needed");
    }
    static constexpr std::array<std::optional<std::size_t> LoraLayer::*, 12> kSlots{
        &LoraLayer::query,   &LoraLayer::key,   &LoraLayer::value, &LoraLayer::output, &LoraLayer::gate,
        &LoraLayer::up,      &LoraLayer::down,  &LoraLayer::gdn_qkv, &LoraLayer::gdn_z, &LoraLayer::gdn_a,
        &LoraLayer::gdn_b,   &LoraLayer::gdn_output};
    LoraBinding out;
    out.file       = loop.file;
    out.source     = loop.source;
    out.dtype      = loop.dtype;
    out.base_model = loop.base_model;
    out.tokens     = user.tokens; // the head and the embedding run once, outside the loop
    out.layers.resize(loop.layers.size());
    std::uint32_t max_rank = 0;
    std::string max_rank_module;
    const auto add = [&](artifact::PeftLoraModule m, std::vector<float> scales, std::vector<LoraPart> parts) {
        if (m.rank > max_rank) {
            max_rank        = m.rank;
            max_rank_module = m.module;
        }
        out.modules.push_back(std::move(m));
        out.b_rank_scales.push_back(std::move(scales));
        out.parts.push_back(std::move(parts));
        return out.modules.size() - 1;
    };
    const auto user_part = [&](std::size_t index, std::uint32_t offset, float factor) {
        const artifact::PeftLoraModule& m = user.module(index);
        LoraPart part{user.file, m.a_tensor, m.b_tensor, m.rank, offset, {}, factor, true};
        if (index < user.parts.size() && user.parts[index].size() == 1) { // a joined adapter's module that one of the two has
            part.file = user.parts[index][0].file, part.a_tensor = user.parts[index][0].a_tensor, part.b_tensor = user.parts[index][0].b_tensor;
        }
        return part;
    };
    for (std::size_t i = 0; i < loop.layers.size(); ++i) {
        const LoraLayer& own   = loop.layers[i];
        const LoraLayer& extra = user.layers.at(layer_of[i]);
        for (const auto slot : kSlots) {
            const std::optional<std::size_t>& u = own.*slot;
            const std::optional<std::size_t>& x = extra.*slot;
            if (!u && !x) { continue; }
            if (u && !x) {
                // The update alone, read from the loop adapter's file as before.
                artifact::PeftLoraModule m = loop.module(*u);
                m.always                   = m.rank;
                out.layers[i].*slot = add(std::move(m),
                                          *u < loop.b_rank_scales.size() ? loop.b_rank_scales[*u] : std::vector<float>{},
                                          {});
                continue;
            }
            if (!u) {
                // The --lora module alone, with its own scale.
                artifact::PeftLoraModule m = user.module(*x);
                out.layers[i].*slot      = add(m, {}, {user_part(*x, 0, 1.0F)});
                continue;
            }
            const artifact::PeftLoraModule& update = loop.module(*u);
            const artifact::PeftLoraModule& lora   = user.module(*x);
            if (update.in != lora.in || update.out != lora.out) {
                throw std::logic_error("merge_lora: module " + lora.module + " differs in shape from the update");
            }
            const std::uint32_t offset = round_up16(update.rank);
            LoraPart first{loop.file, update.a_tensor, update.b_tensor, update.rank, 0,
                           *u < loop.b_rank_scales.size() ? loop.b_rank_scales[*u] : std::vector<float>{}, 1.0F};
            artifact::PeftLoraModule m = update;
            m.module                   = update.module + "+" + lora.module;
            m.rank                     = offset + lora.rank;
            m.always                   = offset + lora.always;
            m.alpha                    = update.scale * static_cast<float>(m.rank);
            out.layers[i].*slot = add(std::move(m), {}, {std::move(first), user_part(*x, offset, lora.scale / update.scale)});
        }
    }
    out.padded_rank = std::max({round_up16(max_rank), loop.padded_rank, user.padded_rank});
    if (out.padded_rank > static_cast<std::uint32_t>(ops::kLoraMaxRank)) {
        throw artifact::ArtifactError("LoRA adapter " + user.source.string() + " is refused beside the loop adapter: " +
                                      "together with the loop's updates its module '" + max_rank_module +
                                      "' takes rank " + std::to_string(max_rank) + ", and Infernix supports up to " +
                                      std::to_string(ops::kLoraMaxRank) + " (the loop's rank, padded to 16, plus the "
                                      "adapter's)");
    }
    return out;
}

std::string LoraBinding::describe() const {
    if (modules.empty() && (experts || tokens)) {
        return (experts ? experts->describe() : std::string()) + (experts && tokens ? "; " : "") + (tokens ? tokens->describe() : std::string()) + ", " + dtype + " factors";
    }
    if (modules.empty()) { return "no projections (a single pass runs the base model)"; }
    std::size_t attention = 0, linear = 0, mlp = 0, layers_adapted = 0;
    for (const LoraLayer& layer : layers) {
        attention += (layer.query ? 1 : 0) + (layer.key ? 1 : 0) + (layer.value ? 1 : 0) + (layer.output ? 1 : 0);
        linear += (layer.gdn_qkv ? 1 : 0) + (layer.gdn_z ? 1 : 0) + (layer.gdn_a ? 1 : 0) + (layer.gdn_b ? 1 : 0) +
                  (layer.gdn_output ? 1 : 0);
        mlp += (layer.gate ? 1 : 0) + (layer.up ? 1 : 0) + (layer.down ? 1 : 0);
        layers_adapted += layer.any() ? 1 : 0;
    }
    std::uint32_t min_rank = 0xFFFFFFFFU, max_rank = 0;
    float min_scale = 0, max_scale = 0;
    bool first = true;
    for (const auto& m : modules) {
        min_rank  = std::min(min_rank, m.rank);
        max_rank  = std::max(max_rank, m.rank);
        min_scale = first ? m.scale : std::min(min_scale, m.scale);
        max_scale = first ? m.scale : std::max(max_scale, m.scale);
        first     = false;
    }
    char text[512];
    const std::string kinds = linear > 0 ? std::to_string(attention) + " attention, " + std::to_string(linear) +
                                               " linear-attention and " + std::to_string(mlp) + " MLP"
                                         : std::to_string(attention) + " attention and " + std::to_string(mlp) + " MLP";
    std::snprintf(text, sizeof(text),
                  "%s projections in %zu layers, rank %u%s, scale %g%s, %s factors, base %s", kinds.c_str(),
                  layers_adapted, max_rank,
                  min_rank != max_rank ? (" (from " + std::to_string(min_rank) + ")").c_str() : "",
                  static_cast<double>(max_scale), min_scale != max_scale ? " (varies)" : "",
                  dtype.c_str(), base_model.empty() ? "unnamed" : base_model.c_str());
    std::string out = text;
    if (moe) { out += "; " + moe->describe(); }
    if (experts) { out += "; " + experts->describe(); }
    if (tokens) { out += "; " + tokens->describe(); }
    return out;
}

std::uint32_t site_always_ranks(const LoraBinding& binding, std::size_t index, std::uint32_t split) {
    const std::uint32_t always = binding.module(index).always;
    if (split == 0 || index >= binding.parts.size()) { return always; }
    for (const LoraPart& part : binding.parts[index]) {
        if (part.lora) { return always > part.offset ? split + (always - part.offset) : part.offset; }
    }
    return always;
}

void require_invariant_lora(const LoraBinding& binding, const LoraBinding* always) {
    bool alone = false;
    for (std::size_t i = 0; i < binding.layers.size(); ++i) { alone = alone || (binding.layers[i].gdn_control() && (always == nullptr || !always->layers[i].gdn_control())); }
    if (!alone) { return; }
    throw artifact::ArtifactError("LoRA adapter " + binding.source.string() + " is refused: --dynamic-lora with --reproducible "
                                  "takes none on in_proj_a or in_proj_b, which run other kernels than the unadapted model, so a "
                                  "request the gate leaves alone would change beside a selected one; use the default route or --lora");
}

} // namespace infernix::models::qwen3_5
