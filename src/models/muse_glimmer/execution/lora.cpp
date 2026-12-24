#include "models/muse_glimmer/execution/lora.h"
#include "models/muse_glimmer/execution/lora_layout.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace infernix::models::muse_glimmer {
using namespace lora_layout;

float lora_value_bound(const LoraBinding& binding, std::uint32_t layer, std::span<const float> gain) {
    constexpr std::size_t kValue = 2;
    static_assert(kLoraProjections[kValue].first_row == (kTargetQueryHeads + kTargetKvHeads) * kTargetHeadDim);
    if (!binding.layers.at(layer)[kValue]) { return 0.F; }
    const artifact::PeftLoraModule& m = binding.adapter->modules()[*binding.layers[layer][kValue]];
    const std::vector<float> a = binding.adapter->file().read_f32(m.a_tensor), b = binding.adapter->file().read_f32(m.b_tensor);
    const std::size_t in = kLoraProjections[kValue].in;
    if (gain.size() != in) { throw std::logic_error("--lora: a value bound under another norm's gain"); }
    double shrink = 0.0, widest = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double v = static_cast<double>(a[i]) * (1.0 + gain[i % in]);
        shrink += v * v;
    }
    for (std::size_t row = 0; row < b.size() / m.rank; ++row) {
        double sum = 0.0;
        for (std::size_t j = 0; j < m.rank; ++j) { sum += static_cast<double>(b[row * m.rank + j]) * b[row * m.rank + j]; }
        widest = std::max(widest, sum);
    }
    return static_cast<float>(std::fabs(static_cast<double>(m.scale)) * std::sqrt(widest * shrink * static_cast<double>(in)));
}

LoraTerms::LoraTerms(const LoraBinding& binding, const LoraTerms* always) : memory_(binding.device_bytes()) {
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
            if (binding.always_alone(l, static_cast<LoraSite>(s))) {
                if (always == nullptr || always->sites_[l][s].terms.count == 0) { throw std::logic_error("--lora: a joined adapter's terms without the always-on one's"); }
                site                      = always->sites_[l][s];
                for (std::size_t i = 0; i < present.size(); ++i) { site.terms.targets[i].u = shrunk_ + i * rank; } // add() writes U to these terms' own workspace
                site.a.always.module_rows = static_cast<std::int32_t>(rank);
                std::fill_n(site.a.always.always, present.size(), static_cast<std::int32_t>(rank)); // every row, in every column
                continue;
            }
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
                site.a.always.module_rows   = static_cast<std::int32_t>(rank);
                site.a.always.always[i]     = static_cast<std::int32_t>(m.always);
                site.first_row[i]           = projection.first_row;
            }
        }
    }
    if (binding.tokens) {
        const std::size_t at = take(binding.tokens->bytes());
        binding.tokens->upload([&](std::uint64_t offset, const void* data, std::size_t bytes) { memory_.copy_from_host(data, bytes, at + offset); });
        head_      = binding.tokens->head(base + at);
        embedding_ = binding.tokens->embedding(base + at);
    }
}

void LoraTerms::add(std::uint32_t layer, LoraSite at, const Tensor& x, Tensor& y, cudaStream_t stream,
                    ops::LoraLaneMask lanes) const {
    const Site& site = sites_[layer][static_cast<std::size_t>(at)];
    if (site.terms.count == 0) { return; }
    const std::int32_t columns = x.ne[1];
    if (columns > kColumns || x.ne[0] != site.a.k || y.ne[1] != columns) {
        throw std::logic_error("--lora: a call the adapter's terms were not planned for");
    }
    Tensor u(shrunk_, DType::BF16, {site.a.rows, columns});
    auto weight = site.a;
    weight.lanes = lanes;
    ops::lora_shrink(x, weight, u, stream);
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
