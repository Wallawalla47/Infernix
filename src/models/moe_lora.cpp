#include "models/moe_lora.h"


#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models {
namespace {

constexpr std::size_t kBoundary = 128; // values: 256 bytes

std::int32_t up16(std::uint64_t n) { return static_cast<std::int32_t>((n + 15) / 16 * 16); }

} // namespace

MoeLora::MoeLora(const artifact::PeftLoraAdapter& adapter, std::span<const MoeLoraModules> layers, std::uint32_t experts, std::uint32_t shared) : layers_(layers.size()) {
    const auto& all = adapter.modules();
    for (std::size_t index = 0; index < layers.size(); ++index) {
        Layer& l  = layers_[index];
        l.modules = layers[index];
        l.offset  = bytes_;
        if (!l.modules.any()) { continue; }
        const auto reserve = [&](std::size_t values) {
            const std::size_t at = l.data.size();
            l.data.resize(at + (values + kBoundary - 1) / kBoundary * kBoundary, 0);
            return at;
        };
        // One input's modules, A over A at the largest of their ranks, a multiple of 16; the U rows of each.
        using Slot      = std::pair<const std::optional<std::size_t>*, std::int32_t>; // a module and its first row in its parent
        const auto site = [&](std::initializer_list<const std::optional<std::size_t>*> modules, std::vector<std::int32_t>& offsets) {
            Site s;
            for (const auto* m : modules) {
                if (m->has_value()) { s.rank = std::max(s.rank, up16(all[**m].rank)), s.k = static_cast<std::int32_t>(all[**m].in); }
            }
            s.always.module_rows = s.rank;
            for (const auto* m : modules) {
                if (m->has_value()) { s.always.always[s.rows / s.rank] = static_cast<std::int32_t>(all[**m].always); }
                offsets.push_back(m->has_value() ? s.rows : -1);
                s.rows += m->has_value() ? s.rank : 0;
            }
            if (s.rank > ops::kLoraMaxRank) { throw std::logic_error("MoE LoRA: the binding let a rank past the kernels' largest"); }
            s.a             = reserve(static_cast<std::size_t>(s.rows) * s.k);
            std::size_t row = 0;
            for (const auto* m : modules) {
                if (!m->has_value()) { continue; }
                const std::vector<float> a = adapter.file().read_f32(all[**m].a_tensor);
                std::transform(a.begin(), a.end(), l.data.begin() + static_cast<std::ptrdiff_t>(s.a + row * s.k), artifact::peft_factor_to_bf16);
                row += static_cast<std::size_t>(s.rank);
            }
            return s;
        };
        // A parent's B, every row of it: the parts in order, each with its row count; a part without a module keeps zero rows and no term.
        const auto parent = [&](std::int32_t rank, std::initializer_list<std::pair<Slot, std::uint32_t>> parts) {
            Parent p;
            for (const auto& [slot, rows] : parts) { p.rows += static_cast<std::int32_t>(rows); }
            p.at             = reserve(static_cast<std::size_t>(up16(static_cast<std::uint64_t>(p.rows))) * rank);
            std::int32_t row = 0;
            for (const auto& [slot, rows] : parts) {
                const auto& [module, offset] = slot;
                if (module->has_value()) {
                    const auto& m              = all[**module];
                    const std::vector<float> b = adapter.file().read_f32(m.b_tensor);
                    for (std::size_t i = 0; i < rows; ++i) {
                        for (std::size_t j = 0; j < m.rank; ++j) {
                            l.data[p.at + (static_cast<std::size_t>(row) + i) * rank + j] = artifact::peft_factor_to_bf16(b[i * m.rank + j]);
                        }
                    }
                }
                row += static_cast<std::int32_t>(rows);
                p.segment[static_cast<std::size_t>(p.segments++)] = {row, offset, module->has_value() ? all[**module].scale : 0.0F};
            }
            return p;
        };
        const MoeLoraModules& m = l.modules;
        if (m.gate || m.up || m.router || m.score) {
            std::vector<std::int32_t> u;
            l.input = site({&m.gate, &m.up, &m.router, &m.score}, u);
            if (m.gate || m.up) { l.gate_up = parent(l.input->rank, {{{&m.gate, u[0]}, shared}, {{&m.up, u[1]}, shared}}); }
            if (m.router || m.score) { l.routing = parent(l.input->rank, {{{&m.router, u[2]}, experts}, {{&m.score, u[3]}, 1U}}); }
        }
        if (m.down) {
            std::vector<std::int32_t> u;
            l.product = site({&m.down}, u);
            l.down    = parent(l.product->rank, {{{&m.down, 0}, static_cast<std::uint32_t>(all[*m.down].out)}});
        }
        bytes_ += l.data.size() * sizeof(std::uint16_t);
    }
}

void MoeLora::upload(const std::function<void(std::uint64_t, const void*, std::size_t)>& write) const {
    for (const Layer& l : layers_) {
        if (!l.data.empty()) { write(l.offset, l.data.data(), l.data.size() * sizeof(std::uint16_t)); }
    }
}

ops::MoeLoraTerms MoeLora::device(std::size_t layer, const void* base) const {
    const Layer& l  = layers_.at(layer);
    const auto at   = [&](std::size_t values) -> const void* { return static_cast<const std::uint8_t*>(base) + l.offset + values * sizeof(std::uint16_t); };
    const auto shrink = [&](const std::optional<Site>& s) { return s ? ops::LoraShrinkWeight{at(s->a), s->rows, s->k, {}, s->always} : ops::LoraShrinkWeight{}; };
    const auto addend = [&](const std::optional<Parent>& p, const std::optional<Site>& s) {
        ops::LoraAddend out;
        if (!p) { return out; }
        out.b = at(p->at), out.rank = s->rank, out.u_rows = s->rows, out.segments = p->segments, out.segment = p->segment;
        return out;
    };
    ops::MoeLoraTerms out;
    out.input   = shrink(l.input);
    out.gate_up = addend(l.gate_up, l.input);
    out.routing = addend(l.routing, l.input);
    out.product = shrink(l.product);
    out.down    = addend(l.down, l.product);
    return out;
}

std::string MoeLora::describe() const {
    std::size_t n[5]{};
    for (const Layer& l : layers_) {
        n[0] += l.modules.router.has_value();
        n[1] += l.modules.score.has_value();
        n[2] += l.modules.gate.has_value();
        n[3] += l.modules.up.has_value();
        n[4] += l.modules.down.has_value();
    }
    std::string out;
    const char* names[] = {"router", "shared_expert_gate", "shared gate_proj", "shared up_proj", "shared down_proj"};
    for (std::size_t i = 0; i < 5; ++i) {
        if (n[i] > 0) { out += (out.empty() ? "" : ", ") + std::string(names[i]) + " x" + std::to_string(n[i]); }
    }
    return out;
}

} // namespace infernix::models
