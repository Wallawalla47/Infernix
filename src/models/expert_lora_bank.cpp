#include "models/expert_lora_bank.h"

#include "artifact/schema.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>

namespace infernix::models {
namespace {

using artifact::ExpertPart;

constexpr std::size_t kBoundary = 128; // values: 256 bytes

std::size_t aligned(std::size_t values) { return (values + kBoundary - 1) / kBoundary * kBoundary; }

// One factor, [experts or 1, rank, width] FP32.
struct Matrix {
    std::vector<float> v;
    std::size_t experts = 0, rank = 0, width = 0;

    [[nodiscard]] float* row(std::size_t e, std::size_t j) { return v.data() + (e * rank + j) * width; }
    [[nodiscard]] const float* row(std::size_t e, std::size_t j) const { return v.data() + (e * rank + j) * width; }
};

// b [experts or 1, out, rank] as rows of a rank.
Matrix by_rank(const std::vector<float>& b, std::size_t experts, std::size_t out, std::size_t rank) {
    Matrix m{std::vector<float>(b.size()), experts, rank, out};
    for (std::size_t e = 0; e < experts; ++e) {
        const float* from = b.data() + e * out * rank;
        for (std::size_t i = 0; i < out; ++i) {
            for (std::size_t j = 0; j < rank; ++j) { m.row(e, j)[i] = from[i * rank + j]; }
        }
    }
    return m;
}

// Whether every expert's rows are, rank by rank, one direction times a number of its own, to the precision of a BF16 value (what rounding the rows leaves);
// then `m` becomes that direction, the largest expert's own row, and `size` [experts, rank] the numbers.
bool one_direction(Matrix& m, std::vector<double>& size) {
    if (m.experts < 2) { return false; }
    constexpr double kResidual = 0x1p-8;
    std::vector<std::size_t> largest(m.rank);
    std::vector<double> norm(m.experts * m.rank);
    size.assign(m.experts * m.rank, 0.0);
    for (std::size_t j = 0; j < m.rank; ++j) {
        for (std::size_t e = 0; e < m.experts; ++e) {
            const float* r = m.row(e, j);
            double sum     = 0;
            for (std::size_t i = 0; i < m.width; ++i) { sum += double(r[i]) * r[i]; }
            norm[e * m.rank + j] = sum;
            if (sum > norm[largest[j] * m.rank + j]) { largest[j] = e; }
        }
        const float* d  = m.row(largest[j], j);
        const double dd = norm[largest[j] * m.rank + j];
        if (dd == 0) { continue; }
        for (std::size_t e = 0; e < m.experts; ++e) {
            const float* r = m.row(e, j);
            double dot     = 0;
            for (std::size_t i = 0; i < m.width; ++i) { dot += double(r[i]) * d[i]; }
            const double times = dot / dd, rest = norm[e * m.rank + j] - times * dot; // |r - times d|^2
            if (rest > kResidual * kResidual * norm[e * m.rank + j]) { return false; }
            size[e * m.rank + j] = times;
        }
    }
    Matrix one{std::vector<float>(m.rank * m.width), 1, m.rank, m.width};
    for (std::size_t j = 0; j < m.rank; ++j) { std::copy_n(m.row(largest[j], j), m.width, one.row(0, j)); }
    m = std::move(one);
    return true;
}

void repeat(Matrix& m, std::size_t experts) {
    if (m.experts == experts) { return; }
    const std::vector<float> one = m.v;
    m.v.resize(one.size() * experts);
    for (std::size_t e = 1; e < experts; ++e) { std::copy(one.begin(), one.end(), m.v.begin() + static_cast<std::ptrdiff_t>(e * one.size())); }
    m.experts = experts;
}

// Row j of each expert times its number.
void scale_rows(Matrix& m, const std::vector<double>& size, std::size_t experts) {
    repeat(m, experts);
    for (std::size_t e = 0; e < experts; ++e) {
        for (std::size_t j = 0; j < m.rank; ++j) {
            const auto times = static_cast<float>(size[e * m.rank + j]);
            float* r         = m.row(e, j);
            for (std::size_t i = 0; i < m.width; ++i) { r[i] *= times; }
        }
    }
}

struct Pair {
    Matrix a, b; // b by rank
};

// A module's factors, its scale in A, each stored once where the experts have it in common.
Pair pair_of(const artifact::PeftExperts& experts, const artifact::PeftExpertModule& m) {
    artifact::ExpertFactors f = experts.load(m);
    const std::size_t E = m.experts, r = m.rank;
    Pair p{{std::move(f.a), m.shared_a ? 1U : E, r, m.in}, by_rank(f.b, m.shared_b ? 1U : E, m.out, r)};
    for (float& v : p.a.v) { v *= m.scale; }
    std::vector<double> size;
    if (one_direction(p.b, size)) {
        scale_rows(p.a, size, E);
    } else if (one_direction(p.a, size)) {
        scale_rows(p.b, size, E);
    }
    return p;
}

// A shared expert's module as a bank of one expert.
Pair pair_of(const artifact::PeftLoraAdapter& adapter, const artifact::PeftLoraModule& m) {
    Pair p{{adapter.file().read_f32(m.a_tensor), 1, m.rank, m.in}, by_rank(adapter.file().read_f32(m.b_tensor), 1, m.out, m.rank)};
    for (float& v : p.a.v) { v *= m.scale; }
    return p;
}

// Two factors of one input over each other: [experts or 1, rank a + rank b, width].
Matrix stacked(Matrix a, Matrix b) {
    const std::size_t experts = std::max(a.experts, b.experts);
    repeat(a, experts);
    repeat(b, experts);
    Matrix m{std::vector<float>(a.v.size() + b.v.size()), experts, a.rank + b.rank, a.width};
    for (std::size_t e = 0; e < experts; ++e) {
        std::copy_n(a.row(e, 0), a.rank * a.width, m.row(e, 0));
        std::copy_n(b.row(e, 0), b.rank * b.width, m.row(e, a.rank));
    }
    return m;
}

} // namespace

ExpertLoraBank::ExpertLoraBank(std::shared_ptr<const artifact::PeftLoraAdapter> adapter, const artifact::ExpertGeometry& geometry, std::size_t layers,
                               const std::function<std::size_t(const std::string&)>& layer_of, std::span<const SharedExpertModules> shared)
    : layers_(layers), gated_(geometry.gated) {
    if (!shared.empty() && shared.size() != layers) { throw std::logic_error("expert LoRA: the shared expert's modules do not cover the layers"); }
    if (adapter->expert_pairs().empty() && std::ranges::none_of(shared, &SharedExpertModules::any)) { return; }
    const artifact::PeftExperts experts(*adapter, geometry);
    const auto refuse = [&](const std::string& what) {
        throw artifact::ArtifactError("LoRA adapter " + adapter->weights_path().parent_path().string() + " is refused: " + what);
    };
    // A layer's modules by the rows they adapt.
    struct Parts {
        const artifact::PeftExpertModule* of[4]{};
    };
    std::vector<Parts> parts(layers);
    bool fused = false;
    for (const artifact::PeftExpertModule& m : experts.modules()) {
        const std::size_t layer = layer_of(m.module);
        if (layer >= layers) { refuse("module '" + m.module + "' names a layer this model does not have"); }
        auto& slot = parts[layer].of[static_cast<std::size_t>(m.part)];
        if (slot != nullptr) { refuse("it adapts the same rows of the experts of '" + m.module + "' twice"); }
        slot  = &m;
        fused = fused || (m.form == artifact::PeftExpertModule::Form::Fused && m.rank > 1);
    }
    const auto part = [&](std::size_t layer, ExpertPart p) { return parts[layer].of[static_cast<std::size_t>(p)]; };
    for (std::size_t layer = 0; layer < layers; ++layer) {
        const auto *both = part(layer, ExpertPart::GateUp), *gate = part(layer, ExpertPart::Gate), *up = part(layer, ExpertPart::Up);
        if (both != nullptr && (gate != nullptr || up != nullptr)) { refuse("it adapts the gate and up rows of '" + both->module + "' both together and apart"); }
        const std::uint32_t over_x = both != nullptr ? both->rank : (gate != nullptr ? gate->rank : 0) + (up != nullptr ? up->rank : 0);
        const std::uint32_t over_h = part(layer, ExpertPart::Down) != nullptr ? part(layer, ExpertPart::Down)->rank : 0;
        if (std::max(over_x, over_h) > static_cast<std::uint32_t>(ops::kExpertLoraMaxRank)) {
            refuse("its routed experts take " + std::to_string(std::max(over_x, over_h)) + " ranks over one input in layer " + std::to_string(layer) + ", and Infernix takes at most " +
                   std::to_string(ops::kExpertLoraMaxRank));
        }
    }
    if (fused) {
        order_ = experts.order() == artifact::FusedOrder::RankExpert ? "lora_B by rank then expert" : "lora_B by expert then rank";
        if (!experts.order_decided()) { order_ += " (PEFT's order; the values do not tell)"; }
    }

    const auto pack = [&](std::size_t index) {
        Layer& to = layers_[index];
        std::vector<std::pair<std::size_t*, Matrix>> blocks;
        const auto *both = part(index, ExpertPart::GateUp), *gate = part(index, ExpertPart::Gate), *up = part(index, ExpertPart::Up), *down = part(index, ExpertPart::Down);
        blocks.reserve(10);
        const auto rows  = [&](std::optional<Rows>& slot, Matrix b, std::int32_t first) {
            slot = Rows{0, first, static_cast<std::int32_t>(b.rank), b.experts == 1};
            blocks.emplace_back(&slot->at, std::move(b));
        };
        const auto input = [&](Factors& of, Matrix a) {
            of.in_rank   = static_cast<std::int32_t>(a.rank);
            of.in_shared = a.experts == 1;
            blocks.emplace_back(&of.in_a, std::move(a));
        };
        // A gate module and an up module, either alone too; and a down module.
        const auto apart = [&](Factors& of, std::optional<Pair> gate, std::optional<Pair> up) {
            if (gate && up) {
                const auto first = static_cast<std::int32_t>(gate->a.rank);
                input(of, stacked(std::move(gate->a), std::move(up->a)));
                rows(of.gate, std::move(gate->b), 0);
                rows(of.up, std::move(up->b), first);
            } else if (gate || up) {
                Pair p = std::move(gate ? *gate : *up);
                input(of, std::move(p.a));
                rows(gate ? of.gate : of.up, std::move(p.b), 0);
            }
        };
        const auto lower = [&](Factors& of, Pair p) {
            of.down_rank     = static_cast<std::int32_t>(p.a.rank);
            of.down_a_shared = p.a.experts == 1;
            of.down_b_shared = p.b.experts == 1;
            blocks.emplace_back(&of.down_a, std::move(p.a));
            blocks.emplace_back(&of.down_b, std::move(p.b));
        };
        const auto of_experts = [&](const artifact::PeftExpertModule* m) { return m != nullptr ? std::optional<Pair>(pair_of(experts, *m)) : std::nullopt; };
        if (both != nullptr) { // one A for both; the gate's rows are the first half of B
            Pair p              = pair_of(experts, *both);
            const std::size_t I = p.b.width / 2;
            Matrix halves[2];
            for (std::size_t half = 0; half < 2; ++half) {
                halves[half] = {std::vector<float>(p.b.v.size() / 2), p.b.experts, p.b.rank, I};
                for (std::size_t e = 0; e < p.b.experts; ++e) {
                    for (std::size_t j = 0; j < p.b.rank; ++j) { std::copy_n(p.b.row(e, j) + half * I, I, halves[half].row(e, j)); }
                }
            }
            input(to.experts, std::move(p.a));
            rows(to.experts.gate, std::move(halves[0]), 0);
            rows(to.experts.up, std::move(halves[1]), 0);
        } else {
            apart(to.experts, of_experts(gate), of_experts(up));
        }
        if (down != nullptr) { lower(to.experts, pair_of(experts, *down)); }
        if (!shared.empty()) {
            const SharedExpertModules& own = shared[index];
            const auto of_shared = [&](const std::optional<std::size_t>& m) { return m ? std::optional<Pair>(pair_of(*adapter, adapter->modules().at(*m))) : std::nullopt; };
            apart(to.shared, of_shared(own.gate), of_shared(own.up));
            if (own.down) { lower(to.shared, *of_shared(own.down)); }
        }
        std::size_t size = 0;
        for (auto& [at, m] : blocks) {
            *at = size;
            size += aligned(m.v.size());
        }
        to.size = size;
        to.data.assign(size, 0);
        for (const auto& [at, m] : blocks) { std::transform(m.v.begin(), m.v.end(), to.data.begin() + static_cast<std::ptrdiff_t>(*at), artifact::peft_factor_to_bf16); }
    };
    // Layers are independent; a few threads, since an adapter of rank 32 on every expert of Qwen4-35B-A3B is 1.8 G values.
    std::atomic<std::size_t> next{0};
    std::mutex failed;
    std::exception_ptr failure;
    {
        std::vector<std::jthread> workers;
        for (unsigned w = 0; w < std::clamp(std::thread::hardware_concurrency() / 2, 1U, 8U); ++w) {
            workers.emplace_back([&] {
                for (std::size_t i = next++; i < layers; i = next++) {
                    try {
                        pack(i);
                    } catch (...) {
                        const std::lock_guard lock(failed);
                        if (!failure) { failure = std::current_exception(); }
                        next = layers;
                    }
                }
            });
        }
    }
    if (failure) { std::rethrow_exception(failure); }
    for (Layer& layer : layers_) {
        layer.offset = bytes_;
        bytes_ += layer.size * sizeof(std::uint16_t);
        for (const Factors* of : {&layer.experts, &layer.shared}) {
            gate_up_  = gate_up_ || of->in_rank > 0;
            down_     = down_ || of->down_rank > 0;
            max_rank_ = std::max({max_rank_, static_cast<int>(of->in_rank), static_cast<int>(of->down_rank)});
        }
        shared_ = shared_ || layer.shared.in_rank > 0 || layer.shared.down_rank > 0;
        host_.push_back(factors(layer.experts, layer.data.data()));
    }
}

ops::ExpertLoraFactors ExpertLoraBank::factors(const Factors& l, const std::uint16_t* base) const {
    ops::ExpertLoraFactors f;
    f.gate_rows     = gated_;
    const auto rows = [&](const std::optional<Rows>& r) {
        return r ? ops::ExpertLoraFactors::Rows{base + r->at, r->first, r->rank, r->shared} : ops::ExpertLoraFactors::Rows{};
    };
    if (l.in_rank > 0) {
        f.in_a = base + l.in_a, f.in_rank = l.in_rank, f.in_a_shared = l.in_shared;
        f.gate = rows(l.gate);
        f.up   = rows(l.up);
    }
    if (l.down_rank > 0) {
        f.down_a = base + l.down_a, f.down_b = base + l.down_b, f.down_rank = l.down_rank;
        f.down_a_shared = l.down_a_shared, f.down_b_shared = l.down_b_shared;
    }
    return f;
}

ops::ExpertLoraFactors ExpertLoraBank::device(std::size_t layer, const void* base) const {
    const Layer& l = layers_.at(layer);
    return factors(l.experts, reinterpret_cast<const std::uint16_t*>(static_cast<const std::uint8_t*>(base) + l.offset));
}

ops::ExpertLoraFactors ExpertLoraBank::device_shared(std::size_t layer, const void* base) const {
    const Layer& l = layers_.at(layer);
    return factors(l.shared, reinterpret_cast<const std::uint16_t*>(static_cast<const std::uint8_t*>(base) + l.offset));
}

void ExpertLoraBank::upload(const std::function<void(std::uint64_t, const void*, std::size_t)>& write) const {
    for (const Layer& l : layers_) {
        if (l.size > 0) { write(l.offset, l.data.data(), l.size * sizeof(std::uint16_t)); }
    }
}

std::string ExpertLoraBank::describe() const {
    if (empty()) { return {}; }
    std::string out;
    const auto count = [&](const char* whose, Factors Layer::* of) {
        std::size_t adapted = 0, gate = 0, up = 0, down = 0;
        for (const Layer& l : layers_) {
            const Factors& f = l.*of;
            adapted += f.in_rank > 0 || f.down_rank > 0;
            gate += f.gate.has_value();
            up += f.up.has_value();
            down += f.down_rank > 0;
        }
        if (adapted == 0) { return; }
        out += (out.empty() ? "" : ", ") + std::string(whose) + " of " + std::to_string(adapted) + " layers (";
        const auto part = [&](const char* name, std::size_t n) {
            if (n > 0) { out += (out.back() == '(' ? "" : ", ") + std::string(name) + " x" + std::to_string(n); }
        };
        part("gate", gate);
        part("up", up);
        part("down", down);
        out += ")";
    };
    count("routed experts", &Layer::experts);
    count("shared expert", &Layer::shared);
    return out + ", up to " + std::to_string(max_rank_) + " ranks an input" + (order_.empty() ? "" : ", " + order_);
}

} // namespace infernix::models
