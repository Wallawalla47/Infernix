#include "models/mistral5/load/lora.h"

#include "infernix/ops/lora.h"

#include <charconv>
#include "infernix/ops/lossless_lora.h"
#include "models/mistral5/load/trunk.h"

#include <algorithm>
#include <stdexcept>
#include <string>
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

} // namespace

LoraBinding bind_lora(const TextConfig& cfg, std::span<const LayerBinding> layers,
                      const std::filesystem::path& path, bool lossless) {
    LoraBinding binding;
    if (path.empty()) { return binding; }
    binding.lossless = lossless;
    binding.adapter = std::make_shared<artifact::PeftLoraAdapter>(path);
    const auto& modules = binding.adapter->modules();
    std::unordered_map<std::string, std::size_t> remaining;
    for (std::size_t i = 0; i < modules.size(); ++i) {
        const auto& m = modules[i];
        // NemoChonk's PEFT export indexes logical blocks. The consolidated weights index
        // positions in hybrid_layer_pattern, which also counts a block's following FFN.
        std::string name = m.module;
        constexpr std::string_view prefix = "model.language_model.layers.";
        if (name.starts_with(prefix)) {
            const auto dot = name.find('.', prefix.size());
            std::size_t index = 0;
            if (dot == std::string::npos) { throw std::invalid_argument("invalid Nano LoRA path: " + name); }
            const auto [end, ec] = std::from_chars(name.data() + prefix.size(), name.data() + dot, index);
            if (ec != std::errc{} || end != name.data() + dot || index >= cfg.blocks.size()) {
                throw std::invalid_argument("invalid Nano LoRA block: " + name);
            }
            const auto& block = cfg.blocks[index];
            const std::string leaf = name.substr(dot + 1);
            const auto base = "layers." + std::to_string(block.position) + ".";
            if (leaf == "mixer.o_proj") { name = base + "attention.wo"; }
            if (block.ffn == Ffn::Moe && leaf == "ffn.shared_w2") { name = base + "shared_experts.w2"; }
            if (block.ffn == Ffn::Moe && leaf == "ffn.routed_expert_up_proj") { name = base + "routed_expert_up_proj"; }
        }
        if (!remaining.emplace(name, i).second || !m.rank || m.rank > ops::kLoraMaxRank) {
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
            group(&LoraLayer::input, mixer, 3072, {{"wq", 3072}, {"wk", 9216}, {"wv", 4608}, {"wo_gate", 1536}});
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
        }
    }
    if (!remaining.empty()) {
        throw std::invalid_argument("Mistral 5 LoRA does not target this projection: " + remaining.begin()->first);
    }
    if (binding.sites.empty()) { throw std::invalid_argument("Mistral 5 LoRA has no text projections"); }
    return binding;
}

LoraParameters prepare_lora(const LoraBinding& binding, std::size_t blocks, bool upload) {
    LoraParameters out;
    if (!binding.adapter) { return out; }
    out.layers.resize(blocks);
    if (upload) { out.factors = DeviceBuffer(binding.bytes); }
    const auto* base = static_cast<const std::byte*>(out.factors.p);
    const bool exact = binding.lossless;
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
