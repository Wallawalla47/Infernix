// A --lora adapter's mixture parts as the engine lays them out (models/expert_lora_bank.h, models/moe_lora.h), against the adapter's own factors. Host-only.
//
// 1. For every stored form (one module an expert, stacked factors with a shared half, PEFT's fused gate and up rows), each expert's packed factors multiply to
//    scale * B A of the adapter, value for value within the rounding of the two factors to BF16; an expert or a layer the adapter leaves out has none.
// 2. Shared storage preserves the independently rounded factors even under cancellation.
// 3. MoeLora: the router's, the score's and the shared expert's rows stand where their addends' segments say.
// 4. A shared expert's modules stand beside the routed experts' factors, at its own ranks, and no CPU expert sees them.
// 5. Two modules on the same rows, a layer the model lacks and more ranks than the kernels take are refused by name.

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "models/expert_lora_bank.h"
#include "models/moe_lora.h"
#include "ops/common/canonical_math.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
namespace sw = infernix::test::safetensors_writer;
using Json   = nlohmann::json;
using artifact::PeftLoraAdapter;
using artifact::PeftParts;
using models::ExpertLoraBank;

constexpr std::uint32_t kExperts = 6;
constexpr std::uint64_t kHidden = 32, kInner = 24;
const artifact::ExpertGeometry kGeometry{kExperts, kHidden, kInner, true};

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void rejects(const std::function<void()>& call, const std::string& needle, const std::string& label) {
    try {
        call();
    } catch (const artifact::ArtifactError& error) {
        require(std::string(error.what()).find(needle) != std::string::npos, label + ": the message lacks '" + needle + "': " + error.what());
        return;
    }
    throw std::runtime_error(label + ": accepted");
}

std::vector<float> random_values(std::mt19937& rng, std::size_t n) {
    std::normal_distribution<float> normal;
    std::vector<float> out(n);
    for (float& v : out) { v = normal(rng); }
    return out;
}

std::string path(int layer) { return "base_model.model.model.layers." + std::to_string(layer) + ".mlp.experts"; }

std::shared_ptr<const PeftLoraAdapter> written(const sw::TempDir& dir, const std::vector<sw::TensorSpec>& tensors, int rank, int alpha) {
    sw::write(dir.path / "adapter_model.safetensors", tensors);
    sw::write_json(dir.path / "adapter_config.json", {{"peft_type", "LORA"}, {"r", rank}, {"lora_alpha", alpha}, {"bias", "none"}});
    return std::make_shared<const PeftLoraAdapter>(dir.path, PeftParts{.experts = true});
}

std::size_t layer_of(const std::string& module) { return static_cast<std::size_t>(std::stoul(module.substr(std::string("model.layers.").size()))); }

double value(std::uint16_t h) { return ops::canon::bf16_to_f32(h); }

// Expert e's packed update of `out` rows over `in` inputs: rows [first, first + rank) of a, b by rank.
void check_product(const std::string& label, const std::uint16_t* a, bool a_shared, int a_ranks, int first, const std::uint16_t* b, bool b_shared, int rank, std::uint64_t in,
                   std::uint64_t out, std::uint32_t e, const std::function<double(std::uint64_t, std::uint64_t)>& want, double size) {
    double worst = 0;
    for (std::uint64_t i = 0; i < out; ++i) {
        for (std::uint64_t k = 0; k < in; ++k) {
            double got = 0;
            for (int j = 0; j < rank; ++j) {
                got += value(b[(std::uint64_t(b_shared ? 0 : e) * rank + j) * out + i]) * value(a[(std::uint64_t(a_shared ? 0 : e) * a_ranks + first + j) * in + k]);
            }
            worst = std::max(worst, std::fabs(got - want(i, k)));
        }
    }
    require(worst <= size, label + ": expert " + std::to_string(e) + "'s update is off by " + std::to_string(worst) + " (bound " + std::to_string(size) + ")");
}

// Two BF16 roundings (2^-9 each) of a rank's products of values up to 5 in size.
double bound(int rank, double scale) { return rank * 25.0 * std::fabs(scale) * 0x1p-7; }

void separate_modules() {
    std::mt19937 rng(1);
    constexpr int kRank = 3, kAlpha = 6;
    const sw::TempDir dir("expert_bank_each");
    std::vector<sw::TensorSpec> tensors;
    struct Part {
        const char* name;
        std::uint64_t in, out;
        std::vector<std::vector<float>> a, b;
    };
    std::vector<Part> parts{{"gate_proj", kHidden, kInner, {}, {}}, {"up_proj", kHidden, kInner, {}, {}}, {"down_proj", kInner, kHidden, {}, {}}};
    for (Part& p : parts) {
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            p.a.push_back(random_values(rng, kRank * p.in));
            p.b.push_back(random_values(rng, kRank * p.out));
            if (e == 4) { // the adapter leaves expert 4 out
                std::fill(p.a.back().begin(), p.a.back().end(), 0.0F);
                continue;
            }
            const std::string at = path(1) + "." + std::to_string(e) + "." + p.name;
            tensors.push_back({at + ".lora_A.weight", "F32", {kRank, p.in}, p.a.back()});
            tensors.push_back({at + ".lora_B.weight", "F32", {p.out, kRank}, p.b.back()});
        }
    }
    const ExpertLoraBank bank(written(dir, tensors, kRank, kAlpha), kGeometry, 3, layer_of);
    require(!bank.adapts(0) && bank.adapts(1) && !bank.adapts(2) && bank.host(0) == nullptr, "only layer 1 is adapted");
    const ops::ExpertLoraFactors& f = *bank.host(1);
    require(f.gate_up() && f.down() && f.gate_rows && f.in_rank == 2 * kRank && f.gate.first == 0 && f.up.first == kRank && !f.in_a_shared && !f.gate.shared && !f.down_b_shared,
            "gate and up stand one over the other on their input");
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        const auto want = [&](const Part& p) {
            return [&p, e](std::uint64_t i, std::uint64_t k) {
                double sum = 0;
                for (int j = 0; j < kRank; ++j) { sum += double(p.b[e][i * kRank + j]) * p.a[e][std::uint64_t(j) * p.in + k]; }
                return sum * kAlpha / kRank;
            };
        };
        check_product("gate", f.in_a, false, f.in_rank, f.gate.first, f.gate.b, false, kRank, kHidden, kInner, e, want(parts[0]), bound(kRank, 2));
        check_product("up", f.in_a, false, f.in_rank, f.up.first, f.up.b, false, kRank, kHidden, kInner, e, want(parts[1]), bound(kRank, 2));
        check_product("down", f.down_a, false, kRank, 0, f.down_b, false, kRank, kInner, kHidden, e, want(parts[2]), bound(kRank, 2));
    }
    // A device copy is the host copy at another address.
    std::vector<std::uint8_t> copy(bank.bytes());
    bank.upload([&](std::uint64_t at, const void* data, std::size_t bytes) { std::copy_n(static_cast<const std::uint8_t*>(data), bytes, copy.begin() + static_cast<std::ptrdiff_t>(at)); });
    const ops::ExpertLoraFactors d = bank.device(1, copy.data());
    require(d.in_rank == f.in_rank && std::equal(d.up.b, d.up.b + kExperts * kRank * kInner, f.up.b) && std::equal(d.down_a, d.down_a + kExperts * kRank * kInner, f.down_a) &&
                reinterpret_cast<std::uintptr_t>(d.down_b) % 256 == reinterpret_cast<std::uintptr_t>(copy.data()) % 256,
            "the uploaded layout");
}

void shared_expert() {
    std::mt19937 rng(6);
    const sw::TempDir dir("expert_bank_shared");
    struct Module {
        const char* name;
        std::uint64_t in, out;
        std::uint32_t rank;
        std::vector<float> a, b;
    };
    std::vector<Module> modules{{"gate_proj", kHidden, kInner, 2, {}, {}}, {"up_proj", kHidden, kInner, 5, {}, {}}, {"down_proj", kInner, kHidden, 3, {}, {}}};
    std::vector<sw::TensorSpec> tensors;
    Json ranks = Json::object();
    for (Module& m : modules) {
        const std::string at = std::string("model.layers.2.mlp.shared_expert.") + m.name;
        m.a = random_values(rng, m.rank * m.in), m.b = random_values(rng, m.rank * m.out);
        tensors.push_back({"base_model.model." + at + ".lora_A.weight", "F32", {m.rank, m.in}, m.a});
        tensors.push_back({"base_model.model." + at + ".lora_B.weight", "F32", {m.out, m.rank}, m.b});
        ranks[at] = m.rank;
    }
    // One layer also adapts the routed experts' down rows.
    tensors.push_back({path(1) + ".w2.lora_A.weight", "F32", {kExperts, 2, kInner}, random_values(rng, kExperts * 2 * kInner)});
    tensors.push_back({path(1) + ".w2.lora_B.weight", "F32", {kExperts, kHidden, 2}, random_values(rng, kExperts * kHidden * 2)});
    sw::write(dir.path / "adapter_model.safetensors", tensors);
    sw::write_json(dir.path / "adapter_config.json", {{"peft_type", "LORA"}, {"r", 2}, {"rank_pattern", ranks}, {"lora_alpha", 4}, {"bias", "none"}});
    const auto adapter = std::make_shared<const PeftLoraAdapter>(dir.path, PeftParts{.experts = true});
    std::vector<models::SharedExpertModules> shared(3);
    for (std::size_t i = 0; i < adapter->modules().size(); ++i) {
        const std::string& name = adapter->modules()[i].module;
        (name.ends_with("gate_proj") ? shared[2].gate : name.ends_with("up_proj") ? shared[2].up : shared[2].down) = i;
    }
    const ExpertLoraBank bank(adapter, kGeometry, 3, layer_of, shared);
    require(bank.shared() && bank.adapts(2) && bank.host(2) == nullptr && bank.host(1) != nullptr && !bank.adapts(0), "layer 2 has a shared expert's factors alone");
    std::vector<std::uint8_t> copy(bank.bytes());
    bank.upload([&](std::uint64_t at, const void* data, std::size_t bytes) { std::copy_n(static_cast<const std::uint8_t*>(data), bytes, copy.begin() + static_cast<std::ptrdiff_t>(at)); });
    require(!bank.device_shared(1, copy.data()).present() && !bank.device(2, copy.data()).present(), "each layer's own parts");
    const ops::ExpertLoraFactors f = bank.device_shared(2, copy.data());
    require(f.in_rank == 7 && f.gate.first == 0 && f.gate.rank == 2 && f.up.first == 2 && f.up.rank == 5 && f.down_rank == 3 && f.in_a_shared && f.down_a_shared && f.down_b_shared,
            "one expert's factors at its own ranks");
    for (std::size_t part = 0; part < 3; ++part) {
        const Module& m = modules[part];
        const auto want = [&](std::uint64_t i, std::uint64_t k) {
            double sum = 0;
            for (std::uint32_t j = 0; j < m.rank; ++j) { sum += double(m.b[i * m.rank + j]) * m.a[std::uint64_t(j) * m.in + k]; }
            return sum * 4 / m.rank;
        };
        const bool down = part == 2;
        check_product(m.name, down ? f.down_a : f.in_a, true, down ? 3 : f.in_rank, part == 1 ? 2 : 0, down ? f.down_b : part == 0 ? f.gate.b : f.up.b, true, static_cast<int>(m.rank), m.in,
                      m.out, 0, want, bound(static_cast<int>(m.rank), 4.0 / m.rank));
    }
}

// `noise`: how far each expert's down direction strays from the common one.
void one_direction(float noise, bool stored_once) {
    std::mt19937 rng(2);
    constexpr int kRank = 2;
    const sw::TempDir dir("expert_bank_direction");
    const std::vector<float> direction = random_values(rng, kHidden * kRank), stray = random_values(rng, kExperts * kHidden * kRank);
    const std::vector<float> size = random_values(rng, kExperts * kRank), a = random_values(rng, kExperts * kRank * kInner);
    std::vector<float> b(kExperts * kHidden * kRank);
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        for (std::uint64_t i = 0; i < kHidden; ++i) {
            for (int j = 0; j < kRank; ++j) {
                b[(e * kHidden + i) * kRank + j] = (stored_once ? 1.0f : size[e * kRank + j]) * (direction[i * kRank + j] + noise * stray[(e * kHidden + i) * kRank + j]);
            }
        }
    }
    const ExpertLoraBank bank(written(dir, {{path(0) + ".w2.lora_A.weight", "F32", {kExperts, kRank, kInner}, a}, {path(0) + ".w2.lora_B.weight", "F32", {kExperts, kHidden, kRank}, b}},
                                      kRank, 1),
                              kGeometry, 1, layer_of);
    const ops::ExpertLoraFactors& f = *bank.host(0);
    require(!f.gate_up() && f.down() && f.down_b_shared == stored_once && !f.down_a_shared, stored_once ? "one direction is stored once" : "different directions are stored apart");
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        check_product("one direction", f.down_a, false, kRank, 0, f.down_b, f.down_b_shared, kRank, kInner, kHidden, e,
                      [&](std::uint64_t i, std::uint64_t k) {
                          double sum = 0;
                          for (int j = 0; j < kRank; ++j) { sum += double(b[(e * kHidden + i) * kRank + j]) * a[(std::uint64_t(e) * kRank + j) * kInner + k]; }
                          return sum / kRank;
                      },
                      bound(kRank, 1));
    }
}

void cancellation() {
    constexpr int rank = 2;
    const sw::TempDir dir("expert_bank_cancellation");
    std::vector<float> a(kExperts * rank * kInner), b(kExperts * kHidden * rank);
    a[rank * kInner] = 1;
    a[(rank + 1) * kInner] = -1;
    b[0] = b[1] = 1;
    b[kHidden * rank] = b[kHidden * rank + 1] = 0.5f;
    b[(kHidden + 1) * rank] = 1.0f / 1024;
    const ExpertLoraBank bank(written(dir, {{path(0) + ".w2.lora_A.weight", "F32", {kExperts, rank, kInner}, a},
                                            {path(0) + ".w2.lora_B.weight", "F32", {kExperts, kHidden, rank}, b}},
                                      rank, rank), kGeometry, 1, layer_of);
    const auto& f = *bank.host(0);
    check_product("cancellation", f.down_a, f.down_a_shared, rank, 0, f.down_b, f.down_b_shared, rank,
                  kInner, kHidden, 1, [](auto i, auto k) { return i == 1 && k == 0 ? 1.0 / 1024 : 0.0; }, 0.0);
}

// Stacked factors with halves every expert shares, and gate and up rows in one pair.
void shared_halves() {
    std::mt19937 rng(3);
    constexpr int kRank = 4;
    const sw::TempDir dir("expert_bank_shared");
    const auto in = random_values(rng, kRank * kHidden), gate = random_values(rng, kExperts * kInner * kRank), down_a = random_values(rng, kExperts * kRank * kInner),
               down_b = random_values(rng, kHidden * kRank);
    const ExpertLoraBank bank(written(dir,
                                      {{path(0) + ".w1.lora_A.weight", "F32", {1, kRank, kHidden}, in}, {path(0) + ".w1.lora_B.weight", "F32", {kExperts, kInner, kRank}, gate},
                                       {path(0) + ".w2.lora_A.weight", "F32", {kExperts, kRank, kInner}, down_a}, {path(0) + ".w2.lora_B.weight", "F32", {1, kHidden, kRank}, down_b}},
                                      kRank, kRank),
                              kGeometry, 1, layer_of);
    const ops::ExpertLoraFactors& f = *bank.host(0);
    require(f.in_a_shared && f.gate.b != nullptr && f.up.b == nullptr && f.down_b_shared && f.in_rank == kRank, "shared halves are stored once");
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        check_product("shared input half", f.in_a, true, kRank, 0, f.gate.b, false, kRank, kHidden, kInner, e,
                      [&](std::uint64_t i, std::uint64_t k) {
                          double sum = 0;
                          for (int j = 0; j < kRank; ++j) { sum += double(gate[(e * kInner + i) * kRank + j]) * in[std::uint64_t(j) * kHidden + k]; }
                          return sum;
                      },
                      bound(kRank, 1));
    }
}

void refusals() {
    std::mt19937 rng(4);
    const auto pair = [&](const std::string& at, std::uint64_t in, std::uint64_t out, std::uint64_t rank) {
        return std::vector<sw::TensorSpec>{{at + ".lora_A.weight", "F32", {kExperts, rank, in}, random_values(rng, kExperts * rank * in)},
                                           {at + ".lora_B.weight", "F32", {kExperts, out, rank}, random_values(rng, kExperts * out * rank)}};
    };
    const sw::TempDir layer("expert_bank_layer"), ranks("expert_bank_ranks");
    rejects([&] { ExpertLoraBank(written(layer, pair(path(7) + ".w2", kInner, kHidden, 2), 2, 2), kGeometry, 3, layer_of); }, "a layer this model does not have", "layer 7 of 3");
    auto many = pair(path(0) + ".w1", kHidden, kInner, 128);
    for (auto& t : pair(path(0) + ".w3", kHidden, kInner, 129)) { many.push_back(t); }
    sw::write(ranks.path / "adapter_model.safetensors", many);
    sw::write_json(ranks.path / "adapter_config.json", {{"peft_type", "LORA"}, {"r", 128}, {"rank_pattern", {{"experts.w3", 129}}}, {"lora_alpha", 1}, {"bias", "none"}});
    rejects([&] { ExpertLoraBank(std::make_shared<const PeftLoraAdapter>(ranks.path, PeftParts{.experts = true}), kGeometry, 1, layer_of); }, "takes at most 256", "257 ranks on one input");
}

void moe_parts() {
    std::mt19937 rng(5);
    const sw::TempDir dir("moe_lora");
    constexpr std::uint32_t kShared = 48;
    struct Module {
        const char* name;
        std::uint64_t in, out;
        std::uint32_t rank;
    };
    const std::vector<Module> modules{{"gate", kHidden, kExperts, 2}, {"shared_expert.up_proj", kHidden, kShared, 20}, {"shared_expert_gate", kHidden, 1, 1}, {"shared_expert.down_proj", kShared, kHidden, 4}};
    std::vector<sw::TensorSpec> tensors;
    Json ranks = Json::object();
    for (const Module& m : modules) {
        const std::string at = std::string("model.layers.0.mlp.") + m.name;
        tensors.push_back({"base_model.model." + at + ".lora_A.weight", "F32", {m.rank, m.in}, random_values(rng, m.rank * m.in)});
        tensors.push_back({"base_model.model." + at + ".lora_B.weight", "F32", {m.out, m.rank}, random_values(rng, m.rank * m.out)});
        ranks[at] = m.rank;
    }
    sw::write(dir.path / "adapter_model.safetensors", tensors);
    sw::write_json(dir.path / "adapter_config.json", {{"peft_type", "LORA"}, {"r", 8}, {"rank_pattern", ranks}, {"lora_alpha", 4}, {"bias", "none"}});
    const PeftLoraAdapter adapter(dir.path);
    models::MoeLoraModules own;
    for (std::size_t i = 0; i < adapter.modules().size(); ++i) {
        const std::string& name = adapter.modules()[i].module;
        (name.ends_with("mlp.gate") ? own.router : name.ends_with("up_proj") ? own.up : name.ends_with("shared_expert_gate") ? own.score : own.down) = i;
    }
    const std::vector<models::MoeLoraModules> layers{{}, own};
    const models::MoeLora moe(adapter, layers, kExperts, kShared);
    require(!moe.adapts(0) && moe.adapts(1), "one adapted layer");
    std::vector<std::uint8_t> copy(moe.bytes());
    moe.upload([&](std::uint64_t at, const void* data, std::size_t bytes) { std::copy_n(static_cast<const std::uint8_t*>(data), bytes, copy.begin() + static_cast<std::ptrdiff_t>(at)); });
    const ops::MoeLoraTerms l = moe.device(1, copy.data());
    require(l.input.rows == 3 * 32 && l.input.k == static_cast<std::int32_t>(kHidden) && l.gate_up.rank == 32 && l.product.rows == 16, "one shrink a site at its largest rank, padded to 16");
    require(l.gate_up.segments == 2 && l.gate_up.segment[0].u_offset < 0 && l.gate_up.segment[0].row_end == static_cast<std::int32_t>(kShared), "the gate rows take no term");
    // Every addend row by row: sum over its segment's U rows of B times A is the module's update.
    const auto check = [&](const ops::LoraShrinkWeight& a, const ops::LoraAddend& addend, std::int32_t row, std::size_t module, std::int32_t module_row) {
        std::int32_t s = 0;
        while (addend.segment[static_cast<std::size_t>(s)].row_end <= row) { ++s; }
        const ops::LoraSegment& segment = addend.segment[static_cast<std::size_t>(s)];
        const auto& m                   = adapter.modules()[module];
        const auto fa = adapter.file().read_f32(m.a_tensor), fb = adapter.file().read_f32(m.b_tensor);
        const auto* pa = static_cast<const std::uint16_t*>(a.a);
        const auto* pb = static_cast<const std::uint16_t*>(addend.b);
        for (std::int32_t k = 0; k < a.k; ++k) {
            double got = 0, want = 0;
            for (std::int32_t j = 0; j < addend.rank; ++j) { got += value(pb[std::int64_t(row) * addend.rank + j]) * value(pa[std::int64_t(segment.u_offset + j) * a.k + k]); }
            for (std::uint32_t j = 0; j < m.rank; ++j) { want += double(fb[std::size_t(module_row) * m.rank + j]) * fa[std::size_t(j) * m.in + k]; }
            require(std::fabs(got * segment.scale - want * m.scale) <= bound(static_cast<int>(m.rank), m.scale), m.module + ": row " + std::to_string(module_row));
        }
    };
    check(l.input, l.routing, 0, *own.router, 0);
    check(l.input, l.routing, kExperts - 1, *own.router, kExperts - 1);
    check(l.input, l.routing, kExperts, *own.score, 0);
    check(l.input, l.gate_up, kShared, *own.up, 0);
    check(l.input, l.gate_up, 2 * kShared - 1, *own.up, kShared - 1);
    check(l.product, l.down, 7, *own.down, 7);
}

} // namespace

int main() {
    try {
        separate_modules();
        one_direction(0.0F, true);
        one_direction(0.0F, false);
        one_direction(0.1F, false);
        cancellation();
        shared_halves();
        shared_expert();
        refusals();
        moe_parts();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "expert lora bank: ok\n";
    return 0;
}
