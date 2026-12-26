#include "models/mistral5/load/lora.h"

#include "infernix/ops/lora.h"

#include "infernix/ops/lossless_lora.h"
#include "models/mistral5/load/trunk.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace infernix::models::mistral5 {
namespace {

struct AdapterRows {
    const char* name;
    int rows;
};

std::size_t region(std::size_t& bytes, std::size_t size) {
    const auto offset = bytes;
    bytes += (size + 255) / 256 * 256;
    return offset;
}

// The checkpoint's name of a projection that an export numbering logical blocks calls `leaf`: NemoChonk's own (mixer, ffn), the Transformers
// port's (self_attn, mlp) or the older remote-code port's; empty when the block has no such projection. The ports split in_proj_qkv as the
// checkpoint's wq, wk and wv, in that order.
std::string checkpoint_name(const Block& block, std::string_view leaf) {
    struct Name {
        std::string_view leaf, checkpoint;
    };
    static constexpr Name kGdp[] = {{"q_proj", "wq"}, {"k_proj", "wk"}, {"v_proj", "wv"}, {"o_proj", "wo"}, {"o_gate_proj", "wo_gate"},
                                    {"decay_proj", "w_decay"}, {"beta_proj", "w_beta"}, {"in_proj_qkv", "in_proj_qkv"}, {"in_proj_z", "wo_gate"},
                                    {"in_proj_a", "w_decay"}, {"in_proj_b", "w_beta"}, {"out_proj", "wo"}};
    static constexpr Name kMqa[] = {{"q_proj", "wq"}, {"k_proj", "wk"}, {"v_proj", "wv"}, {"o_proj", "wo"}, {"indexer.wq_b", "indexer.wq_b"},
                                    {"indexer.wk", "indexer.wk"}, {"indexer.weights_proj", "indexer.weights_proj"}, {"indexer_wq_b", "indexer.wq_b"},
                                    {"indexer_wk", "indexer.wk"}, {"indexer_weights_proj", "indexer.weights_proj"}};
    static constexpr Name kMoe[] = {{"gate", "gate"}, {"shared_w1", "shared_experts.w1"}, {"shared_w2", "shared_experts.w2"},
                                    {"shared_experts.up_proj", "shared_experts.w1"}, {"shared_experts.down_proj", "shared_experts.w2"},
                                    {"routed_expert_down_proj", "routed_expert_down_proj"}, {"routed_expert_up_proj", "routed_expert_up_proj"},
                                    {"fc1_latent_proj", "routed_expert_down_proj"}, {"fc2_latent_proj", "routed_expert_up_proj"}};
    static constexpr Name kDense[] = {{"w1", "ffn.ffn.w1"}, {"w2", "ffn.ffn.w2"}, {"up_proj", "ffn.ffn.w1"}, {"down_proj", "ffn.ffn.w2"}};
    const auto find = [&](std::span<const Name> names, const std::string& base) {
        for (const auto& name : names) {
            if (name.leaf == leaf) { return base + std::string(name.checkpoint); }
        }
        return std::string();
    };
    const auto within = [&](std::string_view parent) {
        const bool inside = leaf.starts_with(parent);
        if (inside) { leaf.remove_prefix(parent.size()); }
        return inside;
    };
    if (within("mixer.") || within("self_attn.")) {
        return find(block.mixer == Mixer::Gdp ? std::span<const Name>(kGdp) : kMqa, "layers." + std::to_string(block.position) + ".attention.");
    }
    if (block.ffn == Ffn::None || !(within("ffn.") || within("mlp."))) { return {}; }
    return find(block.ffn == Ffn::Moe ? std::span<const Name>(kMoe) : kDense, "layers." + std::to_string(block.ffn_position) + ".");
}

// The logical block of a module path "model.language_model.layers.<block>.<leaf>" (or a text-only export's "model.layers."), and its leaf;
// {none, ""} for the checkpoint's own paths, which count positions.
std::pair<const Block*, std::string_view> logical_block(const TextConfig& cfg, std::string_view module) {
    for (const std::string_view prefix : {"model.language_model.layers.", "model.layers."}) {
        if (!module.starts_with(prefix)) { continue; }
        const std::string_view rest = module.substr(prefix.size());
        std::size_t index           = cfg.blocks.size();
        const auto [end, ec]        = std::from_chars(rest.data(), rest.data() + rest.size(), index);
        if (ec != std::errc{} || end == rest.data() + rest.size() || *end != '.' || index >= cfg.blocks.size()) {
            throw std::invalid_argument("Mistral 5 LoRA names a block this model does not have: " + std::string(module));
        }
        return {&cfg.blocks[index], rest.substr(static_cast<std::size_t>(end - rest.data()) + 1)};
    }
    return {nullptr, {}};
}

} // namespace

artifact::PeftParts lora_parts(bool lossless) noexcept { return {.experts = !lossless, .embedding = !lossless}; }

std::string lora_key(const TextConfig& cfg, const std::string& module) {
    if (TokenLora::names_head(module)) { return "lm_head"; }
    if (const auto [block, leaf] = logical_block(cfg, module); block != nullptr) {
        if (std::string known = checkpoint_name(*block, leaf); !known.empty()) { return known; }
    }
    return module;
}

LoraBinding bind_lora(const TextConfig& cfg, std::span<const LayerBinding> layers, const std::filesystem::path& path, bool lossless) {
    return path.empty() ? LoraBinding{} : bind_lora(cfg, layers, std::make_shared<const artifact::PeftLoraAdapter>(path, lora_parts(lossless)), lossless);
}

LoraBinding bind_lora(const TextConfig& cfg, std::span<const LayerBinding> layers, std::shared_ptr<const artifact::PeftLoraAdapter> adapter, bool lossless) {
    LoraBinding binding;
    binding.lossless = lossless;
    binding.adapter = std::move(adapter);
    const auto& modules = binding.adapter->modules();
    std::unordered_map<std::string, std::size_t> remaining;
    std::optional<std::size_t> head;
    for (std::size_t i = 0; i < modules.size(); ++i) {
        const auto& m = modules[i];
        if (!lossless && !head && TokenLora::names_head(m.module)) {
            head = i;
            continue;
        }
        // The consolidated weights count positions in hybrid_layer_pattern, which a dense FFN also takes; the exports count blocks.
        if (!remaining.emplace(lora_key(cfg, m.module), i).second || !m.rank || m.rank > ops::kLoraMaxRank) {
            throw std::invalid_argument("Mistral 5 LoRA requires unique modules of rank 1..128: " + m.module);
        }
    }
    for (const auto& block : cfg.blocks) {
        const auto mixer = "layers." + std::to_string(block.position) + ".attention.";
        const auto ffn = "layers." + std::to_string(block.ffn_position) + ".";
        const auto group = [&](LoraGroup LoraLayer::* parent, const std::string& prefix, int k,
                               std::initializer_list<AdapterRows> members) {
            LoraBinding::Site site{block.index, parent, k};
            int first = 0;
            for (const auto& member : members) {
                const auto found = remaining.find(prefix + member.name);
                if (found != remaining.end()) {
                    const auto& m = modules[found->second];
                    if (m.in != std::uint64_t(k) || m.out != std::uint64_t(member.rows)) {
                        throw std::invalid_argument("Mistral 5 LoRA projection shape mismatch: " + m.module);
                    }
                    site.rank = std::max(site.rank, static_cast<int>(m.rank));
                    site.slices.push_back({found->second, 0, first});
                    remaining.erase(found);
                }
                first += member.rows;
            }
            if (site.slices.empty()) { return; }
            const int step = lossless ? 4 : 16;
            const int rank = site.rank = (site.rank + step - 1) / step * step;
            site.a = region(binding.bytes, site.slices.size() * rank * k * (lossless ? 6 : 2));
            for (auto& part : site.slices) {
                const auto n = modules[part.module].out;
                const auto rows = lossless ? n : (n + 15) / 16 * 16;
                part.b = region(binding.bytes, rows * rank * (lossless ? 4 : 2));
            }
            binding.sites.push_back(std::move(site));
        };
        if (block.mixer == Mixer::Gdp) {
            // A port's fused in_proj_qkv is one term over the rows of wq, wk and wv; one of those beside it stays unbound and is refused.
            if (remaining.contains(mixer + "in_proj_qkv")) {
                group(&LoraLayer::input, mixer, 3072, {{"in_proj_qkv", 16896}, {"wo_gate", 1536}});
            } else {
                group(&LoraLayer::input, mixer, 3072, {{"wq", 3072}, {"wk", 9216}, {"wv", 4608}, {"wo_gate", 1536}});
            }
            group(&LoraLayer::gates, mixer, 3072, {{"w_decay", 24}, {"w_beta", 72}});
            group(&LoraLayer::output, mixer, 1536, {{"wo", 3072}});
        } else {
            group(&LoraLayer::input, mixer, 3072, {{"wq", 4096}, {"wk", 256}, {"wv", 256}});
            group(&LoraLayer::output, mixer, 4096, {{"wo", 3072}});
            const auto indexer = mixer + "indexer.";
            group(&LoraLayer::index_query, indexer, 3072, {{"wq_b", 512}});
            const auto& index = std::get<SparseMqaBinding>(layers[block.index].mixer);
            if (index.weights) {
                group(&LoraLayer::index_key, indexer, 3072, {{"wk", 128}});
                group(&LoraLayer::index_weights, indexer, 3072, {{"weights_proj", 4}});
            } else {
                group(&LoraLayer::index_key, indexer, 3072, {{"wk", 128}, {"weights_proj", 4}});
            }
        }
        if (block.ffn == Ffn::Dense) {
            group(&LoraLayer::ffn_up, ffn, 3072, {{"ffn.ffn.w1", 12288}});
            group(&LoraLayer::ffn_down, ffn, 12288, {{"ffn.ffn.w2", 3072}});
        } else if (block.ffn == Ffn::Moe) {
            group(&LoraLayer::ffn_up, ffn, 3072, {{"shared_experts.w1", 4096}});
            group(&LoraLayer::ffn_down, ffn, 4096, {{"shared_experts.w2", 3072}});
            group(&LoraLayer::latent_down, ffn, 3072, {{"routed_expert_down_proj", 768}});
            group(&LoraLayer::latent_up, ffn, 768, {{"routed_expert_up_proj", 3072}});
            if (!lossless) { group(&LoraLayer::router, ffn, 3072, {{"gate", 512}}); }
        }
    }
    if (!remaining.empty()) {
        const std::string& left = remaining.begin()->first;
        for (const char* part : {".attention.wq", ".attention.wk", ".attention.wv"}) {
            const std::string_view name(part);
            if (left.size() <= name.size() || left.compare(left.size() - name.size(), name.size(), name) != 0) { continue; }
            const std::string fused = left.substr(0, left.size() - 2) + "in_proj_qkv";
            const bool taken        = std::any_of(modules.begin(), modules.end(), [&](const auto& m) { return lora_key(cfg, m.module) == fused; });
            if (taken) {
                throw std::invalid_argument("Mistral 5 LoRA: one adapter adapts " + fused + ", the fused form, and the other " + left +
                                            ", a part of it. Infernix does not join the two; save one of them with the other's module names");
            }
        }
        throw std::invalid_argument("Mistral 5 LoRA does not target this projection: " + left);
    }
    if (!binding.adapter->expert_pairs().empty()) {
        // "layers.<position>.experts" as the checkpoint counts blocks, or a PEFT export's logical block.
        const auto block_of = [&](const std::string& module) {
            if (const auto [block, leaf] = logical_block(cfg, module); block != nullptr) {
                return block->ffn == Ffn::Moe && (leaf == "ffn.experts" || leaf == "mlp.experts") ? static_cast<std::size_t>(block->index)
                                                                                                  : std::numeric_limits<std::size_t>::max();
            }
            for (const auto& block : cfg.blocks) {
                if (block.ffn == Ffn::Moe && module == "layers." + std::to_string(block.ffn_position) + ".experts") {
                    return static_cast<std::size_t>(block.index);
                }
            }
            return std::numeric_limits<std::size_t>::max();
        };
        auto experts = std::make_shared<const ExpertLoraBank>(
            binding.adapter, artifact::ExpertGeometry{.experts = 512, .hidden = 768, .intermediate = 4096, .gated = false}, cfg.blocks.size(), block_of);
        if (!experts->empty()) {
            binding.experts_at = region(binding.bytes, experts->bytes());
            binding.experts    = std::move(experts);
        }
    }
    if (head || binding.adapter->embedding()) {
        binding.tokens    = std::make_shared<const TokenLora>(*binding.adapter, head, cfg.vocab_size, cfg.hidden);
        binding.tokens_at = region(binding.bytes, binding.tokens->bytes());
    }
    if (binding.sites.empty() && !binding.experts && !binding.tokens) { throw std::invalid_argument("Mistral 5 LoRA has no text projections"); }
    return binding;
}

LoraParameters prepare_lora(const LoraBinding& binding, std::size_t blocks, bool upload) {
    LoraParameters out;
    if (!binding.adapter) { return out; }
    out.layers.resize(blocks);
    if (upload) { out.factors = DeviceBuffer(binding.bytes); }
    const auto* base = static_cast<const std::byte*>(out.factors.p);
    const bool exact = binding.lossless;
    out.experts = binding.experts;
    if (binding.experts) {
        // A geometry-only pass keeps the shapes at addresses no call reads.
        const auto* at = upload ? base + binding.experts_at : reinterpret_cast<const std::byte*>(std::uintptr_t{256});
        if (upload) {
            binding.experts->upload([&](std::uint64_t offset, const void* data, std::size_t size) { out.factors.copy_from_host(data, size, binding.experts_at + offset); });
        }
        for (std::size_t i = 0; i < blocks; ++i) {
            if (binding.experts->adapts(i)) { out.layers[i].experts = binding.experts->device(i, at); }
        }
    }
    if (binding.tokens) {
        const auto* at = upload ? base + binding.tokens_at : reinterpret_cast<const std::byte*>(std::uintptr_t{256}); // as the experts'
        if (upload) {
            binding.tokens->upload([&](std::uint64_t offset, const void* data, std::size_t size) { out.factors.copy_from_host(data, size, binding.tokens_at + offset); });
        }
        out.head      = binding.tokens->head(at);
        out.embedding = binding.tokens->embedding(at);
    }
    for (const auto& site : binding.sites) {
        auto& group = out.layers.at(site.block).*site.parent;
        group.rank = site.rank;
        group.k = site.k;
        group.count = static_cast<int>(site.slices.size());
        if (upload) { group.a = base + site.a; }
        for (int i = 0; i < group.count; ++i) {
            const auto& part = site.slices[i];
            const auto& m = binding.adapter->modules().at(part.module);
            auto& term = group.terms.at(i);
            term.first = part.first;
            term.rows = static_cast<int>(m.out);
            term.scale = m.scale;
            group.always.module_rows = group.rank;
            group.always.always[i] = static_cast<int>(m.always);
            if (!upload) { continue; }
            term.b = base + part.b;
            const auto& file = binding.adapter->file();
            const auto rank = static_cast<std::size_t>(group.rank);
            std::vector<std::uint16_t> a;
            {
                const auto src = file.read_f32(m.a_tensor);
                if (exact) {
                    if (!ops::lossless_lora_split3(src.data(), m.rank, site.k, a)) {
                        throw std::invalid_argument("cannot split LoRA factor exactly: " + m.a_tensor);
                    }
                } else {
                    a.resize(src.size());
                    std::transform(src.begin(), src.end(), a.begin(), artifact::peft_factor_to_bf16);
                }
            }
            a.resize(rank * site.k * (exact ? 3 : 1), 0);
            const auto stride = a.size() * sizeof(a[0]);
            out.factors.copy_from_host(a.data(), stride, site.a + i * stride);

            const auto b = file.read_f32(m.b_tensor);
            if (exact) {
                if (!ops::lossless_lora_split3(b.data(), term.rows, m.rank, a)) {
                    throw std::invalid_argument("cannot split LoRA factor exactly: " + m.b_tensor);
                }
                std::vector<float> matrix(m.out * rank);
                for (std::size_t row = 0; row < m.out; ++row) {
                    std::copy_n(b.data() + row * m.rank, m.rank, matrix.data() + row * rank);
                }
                out.factors.copy_from_host(matrix.data(), matrix.size() * sizeof(float), part.b);
            } else {
                std::vector<std::uint16_t> matrix((m.out + 15) / 16 * 16 * rank);
                for (std::size_t row = 0; row < m.out; ++row) {
                    const auto* src = b.data() + row * m.rank;
                    std::transform(src, src + m.rank, matrix.data() + row * rank, artifact::peft_factor_to_bf16);
                }
                out.factors.copy_from_host(matrix.data(), matrix.size() * sizeof(matrix[0]), part.b);
            }
        }
    }
    return out;
}

} // namespace infernix::models::mistral5
