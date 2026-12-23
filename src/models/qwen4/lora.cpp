#include "models/qwen4/lora.h"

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
    "self_attn q_proj, k_proj, v_proj, o_proj and indexer.index_qk_proj, and its mlp.shared_expert gate_proj, up_proj "
    "and down_proj and mlp.shared_expert_gate";

} // namespace

LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text) {
    auto adapter = std::make_shared<const artifact::PeftLoraAdapter>(path);
    if (text.loops()) { throw std::logic_error("Qwen4 LoRA: bind the adapter to the stored layers, before the loop"); }
    LoraBinding binding;
    binding.lossless = text.lossless;
    binding.layers.resize(text.num_hidden_layers);
    // PEFT's module paths: the multimodal model's "model.language_model.layers.N", or a text-only export's
    // "model.layers.N".
    static const std::regex kModule(R"(^model\.(language_model\.)?layers\.(\d+)\.(self_attn|mlp|linear_attn)\.(.+)$)");
    const std::uint64_t H = text.hidden_size;
    const AttentionConfig& at = text.attention;
    const GdnConfig& g        = text.gdn;
    const auto rows16         = [](std::uint64_t n) { return static_cast<std::uint32_t>((n + 15) / 16 * 16); };
    binding.rows              = {.gdn_qkv     = rows16(g.conv_channels()),
                                 .gdn_z       = rows16(g.value_width()),
                                 .gdn_control = rows16(g.value_heads),
                                 .query       = rows16(2ULL * at.query_width()),
                                 .key         = rows16(at.key_width()),
                                 .value       = rows16(at.key_width()),
                                 .index_qk    = rows16(std::uint64_t(text.qsa.index_heads) * text.qsa.index_head_dim +
                                                       text.qsa.index_head_dim),
                                 .shared      = rows16(text.moe.shared_intermediate)};
    std::string max_rank_module;
    for (std::size_t index = 0; index < adapter->modules().size(); ++index) {
        const artifact::PeftLoraModule& m = adapter->modules()[index];
        std::smatch match;
        if (!std::regex_match(m.module, match, kModule)) {
            refuse(*adapter, "it adapts module '" + m.module +
                                 "', which is not a text layer's attention, linear-attention or MLP projection. " +
                                 kAdapted + "; not the per-layer embeddings, the hyper-connections, the vision tower, "
                                            "MTP, the drafter, the embeddings or the head");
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
        if (block == "linear_attn") {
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
            const auto shared = [&](std::optional<std::size_t>& slot) {
                if (text.moe.shared_bank) {
                    refuse(*adapter, "it adapts shared-expert module '" + m.module +
                                         "', but this artifact stores the shared expert in its expert bank, whose "
                                         "projections Infernix does not adapt");
                }
                place(slot);
            };
            const std::uint64_t I = text.moe.shared_intermediate;
            if (leaf == "shared_expert.gate_proj") {
                expect(H, I);
                shared(target.shared_gate);
            } else if (leaf == "shared_expert.up_proj") {
                expect(H, I);
                shared(target.shared_up);
            } else if (leaf == "shared_expert.down_proj") {
                expect(I, H);
                shared(target.shared_down);
            } else if (leaf == "shared_expert_gate") {
                expect(H, 1);
                place(target.shared_score);
            } else if (leaf == "gate") {
                refuse(*adapter, "it adapts the router ('" + m.module +
                                     "'), which Infernix does not adapt (a router's update moves which experts every "
                                     "token reads). " + kAdapted);
            } else {
                refuse(*adapter, "it adapts MLP module '" + m.module +
                                     "': Infernix does not adapt the routed experts. " + kAdapted);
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
    binding.adapter = std::move(adapter);
    return binding;
}

std::uint64_t LoraBinding::device_bytes() const {
    std::uint64_t bytes = 0;
    if (!lossless) {
        (void)site_layout(&bytes);
        return bytes;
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
            s.in       = module(s.modules.front()).in; // the site's modules read one input (bind_lora's shapes)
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
        site(LoraSiteKind::SharedInput, {{{&l.shared_gate, rows.shared}, {&l.shared_up, rows.shared}}, {{&l.shared_score, 0}}});
        site(LoraSiteKind::SharedDown, {{{&l.shared_down, 0}}});
    }
    if (bytes != nullptr) { *bytes = size; }
    return sites;
}

void require_lora_widths(const LoraBinding& binding, const TextConfig& text) {
    const std::uint32_t width = text.moe.shared_intermediate;
    if (width % static_cast<std::uint32_t>(ops::kLoraShrinkChunk) == 0 ||
        std::none_of(binding.layers.begin(), binding.layers.end(),
                     [](const LoraLayer& layer) { return layer.shared_down.has_value(); })) {
        return;
    }
    throw artifact::ArtifactError("LoRA adapter " + binding.source().string() + " is refused: it adapts the shared expert's down_proj, whose " +
                                  std::to_string(width) + " inputs on this model are no multiple of " +
                                  std::to_string(ops::kLoraShrinkChunk) + ", which Infernix's LoRA kernels need; --lossless takes it");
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
    }
    std::ostringstream out;
    out << adapter->modules().size() << " modules in " << adapted << " of " << layers.size() << " layers (";
    bool first = true;
    for (const auto& [name, n] : kinds) {
        out << (first ? "" : ", ") << name << " x" << n;
        first = false;
    }
    out << "), rank " << (min_rank == max_rank ? std::to_string(max_rank)
                                               : std::to_string(min_rank) + "-" + std::to_string(max_rank))
        << (adapter->rslora() ? " (rsLoRA)" : "") << ", " << adapter->dtype() << " factors";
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
