#include "models/muse_glimmer/execution/lora.h"

#include "artifact/schema.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <limits>
#include <regex>
#include <stdexcept>
#include <vector>

namespace infernix::models::muse_glimmer {
namespace {

constexpr std::size_t kAlignment = 256;

std::uint32_t round_up16(std::uint32_t value) { return (value + 15U) / 16U * 16U; }
std::size_t region(std::size_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; }

[[noreturn]] void refuse(const artifact::PeftLoraAdapter& adapter, const std::string& what) {
    throw artifact::ArtifactError("LoRA adapter " + adapter.weights_path().parent_path().string() + " is refused: " + what);
}

std::string base_named(const artifact::PeftLoraAdapter& adapter) {
    return adapter.base_model().empty() ? std::string{} : " (it names " + adapter.base_model() + ")";
}

} // namespace

LoraBinding bind_lora(const std::filesystem::path& path) {
    LoraBinding binding;
    binding.adapter     = std::make_shared<const artifact::PeftLoraAdapter>(path);
    const auto& adapter = *binding.adapter;
    // The checkpoint's paths, or a text-only export's.
    static const std::regex kModule(R"(^model\.(language_model\.)?layers\.(\d+)\.(.+)$)");
    std::uint32_t largest = 0;
    std::string largest_module;
    for (std::size_t index = 0; index < adapter.modules().size(); ++index) {
        const artifact::PeftLoraModule& m = adapter.modules()[index];
        std::smatch match;
        const bool placed     = std::regex_match(m.module, match, kModule);
        const std::string leaf = placed ? match[3].str() : std::string{};
        const auto found = std::ranges::find_if(kLoraProjections, [&](const LoraProjection& p) { return leaf == p.path; });
        if (found == kLoraProjections.end()) {
            refuse(adapter, "it adapts module '" + m.module +
                                "'. Infernix adapts Muse Glimmer 1.5's text projections: self_attn.q_proj, k_proj, v_proj, gate_proj "
                                "and o_proj, mlp.gate_proj, up_proj and down_proj; not the embeddings, the output head, the vision "
                                "tower or the drafter");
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
    binding.rank = round_up16(largest);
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

std::size_t LoraBinding::device_bytes() const {
    std::size_t bytes = region(std::size_t{4} * rank * LoraTerms::kColumns * 2);
    for (std::uint32_t l = 0; l < kTargetLayers; ++l) {
        for (std::size_t p = 0; p < kLoraProjections.size(); ++p) {
            if (!layers[l][p]) { continue; }
            const std::size_t r = site_rank(l, kLoraProjections[p].site);
            bytes += r * kLoraProjections[p].in * 2; // a site's rows of A are one block, aligned as a whole
            bytes += region(r * kLoraProjections[p].out * 2) + kAlignment;
        }
    }
    return region(bytes);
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
    return line;
}

LoraTerms::LoraTerms(const LoraBinding& binding) : memory_(binding.device_bytes()) {
    auto* const base   = static_cast<std::byte*>(memory_.p);
    std::size_t cursor = 0;
    const auto take    = [&](std::size_t bytes) {
        const std::size_t at = cursor;
        cursor += region(bytes);
        if (cursor > memory_.bytes) { throw std::logic_error("--lora: the factors outgrew their planned size"); }
        return at;
    };
    shrunk_ = reinterpret_cast<std::uint16_t*>(base + take(std::size_t{4} * binding.rank * kColumns * 2));
    for (std::uint32_t l = 0; l < kTargetLayers; ++l) {
        for (std::size_t s = 0; s < kLoraSites; ++s) {
            const std::uint32_t rank = binding.site_rank(l, static_cast<LoraSite>(s));
            if (rank == 0) { continue; }
            std::vector<std::size_t> present;
            for (std::size_t p = 0; p < kLoraProjections.size(); ++p) {
                if (kLoraProjections[p].site == static_cast<LoraSite>(s) && binding.layers[l][p]) { present.push_back(p); }
            }
            const std::size_t in = kLoraProjections[present.front()].in;
            Site& site           = sites_[l][s];
            const std::size_t a  = take(present.size() * rank * in * 2);
            site.a               = {base + a, static_cast<std::int32_t>(present.size() * rank), static_cast<std::int32_t>(in)};
            site.terms.rank      = static_cast<std::int32_t>(rank);
            for (std::size_t i = 0; i < present.size(); ++i) {
                const LoraProjection& projection  = kLoraProjections[present[i]];
                const artifact::PeftLoraModule& m = binding.adapter->modules()[*binding.layers[l][present[i]]];
                { // A's rows, then zero rows to the site's rank
                    const std::vector<float> values = binding.adapter->file().read_f32(m.a_tensor);
                    std::vector<std::uint16_t> stage(rank * in, 0);
                    for (std::size_t v = 0; v < m.rank * in; ++v) { stage[v] = artifact::peft_factor_to_bf16(values[v]); }
                    memory_.copy_from_host(stage.data(), stage.size() * 2, a + i * rank * in * 2);
                }
                const std::size_t b = take(std::size_t{rank} * projection.out * 2);
                { // B's rows, each with zeros to the site's rank; every projection's rows are a multiple of 16
                    const std::vector<float> values = binding.adapter->file().read_f32(m.b_tensor);
                    std::vector<std::uint16_t> stage(std::size_t{rank} * projection.out, 0);
                    for (std::size_t row = 0; row < projection.out; ++row) {
                        for (std::size_t j = 0; j < m.rank; ++j) {
                            stage[row * rank + j] = artifact::peft_factor_to_bf16(values[row * m.rank + j]);
                        }
                    }
                    memory_.copy_from_host(stage.data(), stage.size() * 2, b);
                }
                ops::LoraTermTarget& target = site.terms.targets[site.terms.count++];
                target.b                    = reinterpret_cast<const std::uint16_t*>(base + b);
                target.u                    = shrunk_ + i * rank;
                target.u_stride             = site.a.rows;
                target.rows                 = static_cast<std::int32_t>(projection.out);
                target.scale                = m.scale;
                site.first_row[i]           = projection.first_row;
            }
        }
    }
}

void LoraTerms::add(std::uint32_t layer, LoraSite at, const Tensor& x, Tensor& y, cudaStream_t stream) const {
    const Site& site = sites_[layer][static_cast<std::size_t>(at)];
    if (site.terms.count == 0) { return; }
    const std::int32_t columns = x.ne[1];
    if (columns > kColumns || x.ne[0] != site.a.k || y.ne[1] != columns) {
        throw std::logic_error("--lora: a call the adapter's terms were not planned for");
    }
    Tensor u(shrunk_, DType::BF16, {site.a.rows, columns});
    ops::lora_shrink(x, site.a, u, stream);
    ops::LoraTermArgs terms = site.terms;
    terms.columns           = columns;
    for (std::int32_t i = 0; i < terms.count; ++i) {
        terms.targets[i].y        = static_cast<std::uint16_t*>(y.data) + site.first_row[static_cast<std::size_t>(i)];
        terms.targets[i].y_stride = y.ne[0];
    }
    ops::lora_term_add(terms, stream);
}

LosslessLoraTerms::LosslessLoraTerms(const LoraBinding& binding) : rank_(binding.rank), memory_(binding.lossless_device_bytes()) {
    const auto* const base = static_cast<const std::byte*>(memory_.p);
    std::size_t cursor     = 0;
    for (std::uint32_t l = 0; l < kTargetLayers; ++l) {
        for (std::size_t p = 0; p < kLoraProjections.size(); ++p) {
            if (!binding.layers[l][p]) { continue; }
            const LoraProjection& projection  = kLoraProjections[p];
            const artifact::PeftLoraModule& m = binding.adapter->modules()[*binding.layers[l][p]];
            const std::size_t rank            = round_up16(m.rank);
            // A factor's exact BF16 planes; the kernels split B's values the same way.
            const auto split = [&](const std::vector<float>& values, std::size_t rows, std::size_t cols, const char* factor) {
                std::vector<std::uint16_t> planes;
                if (!ops::lossless_lora_split3(values.data(), static_cast<std::int64_t>(rows), static_cast<std::int64_t>(cols), planes)) {
                    refuse(*binding.adapter, m.module + "'s " + factor + " holds a nonzero value below 2^-110, which the lossless route cannot split exactly");
                }
                return planes;
            };
            Term& term = terms_[l][p];
            term.rank  = static_cast<std::int32_t>(rank);
            term.scale = m.scale;
            { // zero rows to the padded rank
                auto planes = split(binding.adapter->file().read_f32(m.a_tensor), m.rank, projection.in, "lora_A");
                planes.resize(rank * 3 * projection.in, 0);
                memory_.copy_from_host(planes.data(), planes.size() * 2, cursor);
                term.a3 = base + cursor;
                cursor += region(planes.size() * 2);
            }
            {
                const std::vector<float> values = binding.adapter->file().read_f32(m.b_tensor);
                (void)split(values, projection.out, m.rank, "lora_B");
                std::vector<float> stage(rank * projection.out, 0.F);
                for (std::size_t row = 0; row < projection.out; ++row) {
                    std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(row * m.rank), m.rank, stage.begin() + static_cast<std::ptrdiff_t>(row * rank));
                }
                memory_.copy_from_host(stage.data(), stage.size() * 4, cursor);
                term.b = reinterpret_cast<const float*>(base + cursor);
                cursor += region(stage.size() * 4);
            }
        }
    }
}

std::size_t LosslessLoraTerms::workspace_bytes(std::uint32_t rank, std::int32_t columns) {
    const auto r      = static_cast<std::int32_t>(rank);
    std::size_t bytes = 0;
    for (const LoraProjection& p : kLoraProjections) {
        bytes = std::max({bytes, ops::lossless_lora_shrink_workspace_bytes(r, static_cast<std::int32_t>(p.in), columns),
                          ops::lossless_lora_add_workspace_bytes(static_cast<std::int32_t>(p.out), r, columns)});
    }
    return bytes + region(std::size_t{4} * rank * static_cast<std::size_t>(columns)) + kAlignment;
}

void LosslessLoraTerms::add(std::uint32_t layer, std::size_t at, const Tensor& x, Tensor& y, WorkspaceArena& workspace,
                            cudaStream_t stream) const {
    const Term& term = terms_[layer][at];
    if (term.a3 == nullptr) { return; }
    const auto scope = workspace.scope();
    Tensor u         = workspace.alloc(DType::FP32, {term.rank, x.ne[1]});
    ops::lossless_lora_shrink(x, term.a3, term.rank, u, workspace, stream);
    ops::lossless_lora_add(y, 0, term.b, static_cast<std::int32_t>(kLoraProjections[at].out), term.rank, u, 0, term.scale, workspace, stream);
}

} // namespace infernix::models::muse_glimmer
