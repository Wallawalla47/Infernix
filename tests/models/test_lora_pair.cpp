// --lora beside --dynamic-lora: the two adapters as a selected request runs them (artifact::PeftLoraAdapter's joining constructor, models/lora_pair.h,
// models/expert_lora_bank.h). Host-only.
//
// 1. A projection that both adapt is one module whose update is the FP64 sum of theirs, the always-on adapter's ranks first and unchanged, also where the adapters
//    spell its path differently and where one of them scales by zero; one that a single adapter has keeps its factors.
// 2. A layer's routed experts: the same, with the always-on adapter's packed ranks bit for bit those it has without the other.
// 3. What a start would rewrite for every request is left out of the always-on adapter and refused in the gated one; two sizes of one projection and more ranks than
//    the kernels take are refused, naming both adapters.
// 4. bind_loras binds one adapter as itself, and two as the pair.

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "models/expert_lora_bank.h"
#include "models/lora_pair.h"
#include "ops/common/canonical_math.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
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
using artifact::PeftLoraModule;
using artifact::PeftParts;
using Adapter = std::shared_ptr<const PeftLoraAdapter>;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void rejects(const std::function<void()>& call, const std::vector<std::string>& needles, const std::string& label) {
    try {
        call();
    } catch (const artifact::ArtifactError& error) {
        for (const std::string& needle : needles) {
            require(std::string(error.what()).find(needle) != std::string::npos, label + ": the message lacks '" + needle + "': " + error.what());
        }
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

struct Module {
    std::string path;
    std::uint64_t in, out;
    std::uint32_t rank;
};

// An adapter of random factors with one alpha.
Adapter written(const sw::TempDir& dir, const std::vector<Module>& modules, float alpha, unsigned seed, std::vector<sw::TensorSpec> more = {}, PeftParts parts = {}, const Json& config = Json::object()) {
    std::mt19937 rng(seed);
    Json ranks = Json::object();
    for (const Module& m : modules) {
        more.push_back({"base_model.model." + m.path + ".lora_A.weight", "F32", {m.rank, m.in}, random_values(rng, m.rank * m.in)});
        more.push_back({"base_model.model." + m.path + ".lora_B.weight", "F32", {m.out, m.rank}, random_values(rng, m.rank * m.out)});
        ranks[m.path] = m.rank;
    }
    sw::write(dir.path / "adapter_model.safetensors", more);
    Json all = {{"peft_type", "LORA"}, {"r", 2}, {"rank_pattern", ranks}, {"lora_alpha", alpha}, {"bias", "none"}};
    all.update(config);
    sw::write_json(dir.path / "adapter_config.json", all);
    return std::make_shared<const PeftLoraAdapter>(dir.path, parts);
}

const PeftLoraModule* module_of(const PeftLoraAdapter& adapter, const std::string& key) {
    const auto& all  = adapter.modules();
    const auto found = std::ranges::find_if(all, [&](const PeftLoraModule& m) { return models::lora_module_key(m.module) == key; });
    return found == all.end() ? nullptr : &*found;
}

// scale * B A, [out, in], in FP64.
std::vector<double> update(const PeftLoraAdapter& adapter, const std::string& key) {
    const PeftLoraModule* const m = module_of(adapter, key);
    if (m == nullptr) { return {}; }
    const auto a = adapter.file().read_f32(m->a_tensor), b = adapter.file().read_f32(m->b_tensor);
    require(a.size() == m->rank * m->in && b.size() == m->rank * m->out, key + ": the factors' sizes");
    std::vector<double> out(m->out * m->in, 0.0);
    for (std::uint64_t i = 0; i < m->out; ++i) {
        for (std::uint32_t j = 0; j < m->rank; ++j) {
            for (std::uint64_t k = 0; k < m->in; ++k) { out[i * m->in + k] += double(m->scale) * b[i * m->rank + j] * a[std::uint64_t(j) * m->in + k]; }
        }
    }
    return out;
}

const std::string kQuery = "model.layers.3.self_attn.q_proj", kDown = "model.layers.3.mlp.down_proj", kOutput = "model.layers.3.self_attn.o_proj";
const std::string kSpelled = "model.language_model.layers.3.self_attn.q_proj";

void joined_modules(float alpha_always, float alpha_gated) {
    const sw::TempDir first("pair_always"), second("pair_gated");
    const Adapter always = written(first, {{kSpelled, 40, 24, 4}, {kDown, 16, 40, 3}}, alpha_always, 1), gated = written(second, {{kQuery, 40, 24, 3}, {kOutput, 24, 40, 5}}, alpha_gated, 2);
    const Adapter both = models::join_adapters(always, gated, models::lora_module_key);
    require(both->modules().size() == 3 && both->always_on() == always && both->gated() == gated, "three projections of two adapters");
    const PeftLoraModule &q = *module_of(*both, kQuery), &d = *module_of(*both, kDown), &o = *module_of(*both, kOutput);
    require(q.rank == 7 && q.always == 4 && d.rank == 3 && d.always == 3 && o.rank == 5 && o.always == 0, "the ranks, the always-on adapter's first");
    for (const std::string& key : {kQuery, kDown, kOutput}) {
        const auto got = update(*both, key), a = update(*always, key), g = update(*gated, key);
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double want = (a.empty() ? 0.0 : a[i]) + (g.empty() ? 0.0 : g[i]);
            require(std::fabs(got[i] - want) <= 1e-4 * (1 + std::fabs(double(alpha_always)) + std::fabs(double(alpha_gated))), key + ": the update of both is not the sum of theirs");
        }
    }
    if (alpha_always != 0.0F) {
        const PeftLoraModule& own = *module_of(*always, kQuery);
        const auto a = both->file().read_f32(q.a_tensor), b = both->file().read_f32(q.b_tensor), own_a = always->file().read_f32(own.a_tensor), own_b = always->file().read_f32(own.b_tensor);
        bool same = q.scale == own.scale && std::equal(own_a.begin(), own_a.end(), a.begin());
        for (std::uint64_t row = 0; row < q.out; ++row) { same = same && std::equal(own_b.begin() + std::ptrdiff_t(row * 4), own_b.begin() + std::ptrdiff_t(row * 4 + 4), b.begin() + std::ptrdiff_t(row * 7)); }
        require(same, "the always-on adapter's own factors changed");
    }
}

constexpr std::uint32_t kExperts = 6;
constexpr std::uint64_t kHidden = 32, kInner = 24;

std::string experts_path(int layer) { return "base_model.model.model.layers." + std::to_string(layer) + ".mlp.experts"; }
std::size_t layer_of(const std::string& module) { return std::size_t(std::stoul(module.substr(std::string("model.layers.").size()))); }
double value(std::uint16_t h) { return ops::canon::bf16_to_f32(h); }

// `down_direction`: the always-on adapter's down rows are one direction for every expert, stored once alone and for each expert beside the other's.
void joined_experts(bool down_direction) {
    std::mt19937 rng(7);
    const sw::TempDir first("pair_experts_always"), second("pair_experts_gated");
    const auto stacked = [&](const std::string& at, std::uint64_t in, std::uint64_t out, std::uint64_t rank, bool one_b) {
        return std::vector<sw::TensorSpec>{{at + ".lora_A.weight", "F32", {kExperts, rank, in}, random_values(rng, kExperts * rank * in)},
                                           {at + ".lora_B.weight", "F32", {one_b ? 1 : kExperts, out, rank}, random_values(rng, (one_b ? 1 : kExperts) * out * rank)}};
    };
    const auto of = [&](const sw::TempDir& dir, std::vector<std::vector<sw::TensorSpec>> parts, float alpha) {
        std::vector<sw::TensorSpec> all;
        for (auto& p : parts) { all.insert(all.end(), p.begin(), p.end()); }
        return written(dir, {}, alpha, 0, std::move(all), PeftParts{.experts = true}, {{"r", 2}, {"rank_pattern", {{"experts.w1", 3}}}});
    };
    // Layer 0 the always-on adapter alone, layer 1 both, layer 2 the gated one alone. w1: gate, w2: down, w3: up.
    const Adapter always = of(first, {stacked(experts_path(0) + ".w3", kHidden, kInner, 2, false), stacked(experts_path(1) + ".w3", kHidden, kInner, 2, false),
                                      stacked(experts_path(1) + ".w2", kInner, kHidden, 2, down_direction)}, 4);
    const Adapter gated = of(second, {stacked(experts_path(1) + ".w1", kHidden, kInner, 3, false), stacked(experts_path(1) + ".w3", kHidden, kInner, 2, false),
                                      stacked(experts_path(1) + ".w2", kInner, kHidden, 2, true), stacked(experts_path(2) + ".w2", kInner, kHidden, 2, true)}, 6);
    const artifact::ExpertGeometry geometry{kExperts, kHidden, kInner, true};
    const models::ExpertLoraBank a(always, geometry, 3, layer_of), g(gated, geometry, 3, layer_of), both(models::join_adapters(always, gated, models::lora_module_key), geometry, 3, layer_of);
    const ops::ExpertLoraFactors &f = *both.host(1), &fa = *a.host(1), &fg = *g.host(1);
    require(f.gate.rank == 3 && f.gate.always == 0 && f.up.rank == 4 && f.up.always == 2 && f.down_rank == 4 && f.down_always == 2, "layer 1's ranks, the always-on adapter's first");
    require(both.host(0)->up.rank == 2 && both.host(0)->up.always == 2 && !both.host(0)->down() && both.host(2)->down_rank == 2 && both.host(2)->down_always == 0 && !both.host(2)->gate_up(),
            "a layer that one adapter adapts has its ranks alone");
    struct Part {
        const std::uint16_t *a, *b;
        bool a_shared, b_shared;
        int a_ranks, first, rank;
    };
    const auto rows = [](const ops::ExpertLoraFactors& x, const ops::ExpertLoraFactors::Rows& r) { return Part{x.in_a, r.b, x.in_a_shared, r.shared, x.in_rank, r.first, r.b != nullptr ? r.rank : 0}; };
    const auto down = [](const ops::ExpertLoraFactors& x) { return Part{x.down_a, x.down_b, x.down_a_shared, x.down_b_shared, x.down_rank, 0, x.down_rank}; };
    // Expert e's value of A's row j over input k, and of B's column j at output i.
    const auto at_a = [](const Part& p, std::uint64_t in, std::uint32_t e, int j, std::uint64_t k) { return p.a[(std::uint64_t(p.a_shared ? 0 : e) * p.a_ranks + p.first + j) * in + k]; };
    const auto at_b = [](const Part& p, std::uint64_t out, std::uint32_t e, int j, std::uint64_t i) { return p.b[(std::uint64_t(p.b_shared ? 0 : e) * p.rank + j) * out + i]; };
    const auto compare = [&](const char* name, const Part& one, const Part& of_a, const Part& of_g, std::uint64_t in, std::uint64_t out) {
        require(one.rank == of_a.rank + of_g.rank, std::string(name) + ": the ranks of both");
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            bool same = true;
            for (int j = 0; j < of_a.rank; ++j) {
                for (std::uint64_t k = 0; k < in; ++k) { same = same && at_a(one, in, e, j, k) == at_a(of_a, in, e, j, k); }
                for (std::uint64_t i = 0; i < out; ++i) { same = same && at_b(one, out, e, j, i) == at_b(of_a, out, e, j, i); }
            }
            for (int j = 0; j < of_g.rank; ++j) {
                for (std::uint64_t k = 0; k < in; ++k) { same = same && at_a(one, in, e, of_a.rank + j, k) == at_a(of_g, in, e, j, k); }
                for (std::uint64_t i = 0; i < out; ++i) { same = same && at_b(one, out, e, of_a.rank + j, i) == at_b(of_g, out, e, j, i); }
            }
            require(same, std::string(name) + ": expert " + std::to_string(e) + "'s ranks are not those of each adapter alone");
        }
    };
    compare("gate", rows(f, f.gate), rows(fa, fa.gate), rows(fg, fg.gate), kHidden, kInner);
    compare("up", rows(f, f.up), rows(fa, fa.up), rows(fg, fg.up), kHidden, kInner);
    compare("down", down(f), down(fa), down(fg), kInner, kHidden);
    double size = 0; // the comparison saw factors, not zeros
    for (std::uint64_t i = 0; i < kHidden; ++i) { size += std::fabs(value(at_b(down(f), kHidden, 0, 0, i))); }
    require(size > 0.1, "the down factors are zero");
}

void refusals() {
    const sw::TempDir first("pair_always"), second("pair_gated"), third("pair_whole");
    const Adapter always = written(first, {{kQuery, 40, 24, 100}, {kDown, 16, 40, 3}}, 4, 1);
    rejects([&] { (void)models::join_adapters(always, written(second, {{kQuery, 40, 32, 3}}, 4, 2), models::lora_module_key); }, {"q_proj", first.path.string(), second.path.string()}, "two sizes");
    rejects([&] { (void)models::join_adapters(always, written(second, {{kQuery, 40, 24, 29}}, 4, 2), models::lora_module_key); }, {"q_proj", "100 and 29 ranks", "at most 128", second.path.string()},
            "129 ranks on one projection");
    require(models::join_adapters(always, written(second, {{kQuery, 40, 24, 28}}, 4, 2), models::lora_module_key)->modules().size() == 2, "128 ranks run");
    // A module that a family applies to its weights has no key.
    const models::LoraModuleKey key = [](const std::string& module) { return module.ends_with("down_proj") ? std::string{} : models::lora_module_key(module); };
    const Adapter gated             = written(second, {{kQuery, 40, 24, 3}}, 4, 2);
    models::require_gateable(*gated, key);
    require(models::join_adapters(always, gated, key)->modules().size() == 1, "what a start applies for every request is not in the joined adapter");
    rejects([&] { models::require_gateable(*always, key); }, {"down_proj", "--lora takes it"}, "a gated adapter on weights that the start rewrites");
    const Adapter whole = written(third, {{kQuery, 40, 24, 2}}, 4, 3, {{"base_model.model.model.layers.3.mlp.gate.weight", "F32", {6, 32}, std::vector<float>(6 * 32, 1.0F)}},
                                  PeftParts{.whole = true}, {{"modules_to_save", {"mlp.gate"}}});
    rejects([&] { models::require_gateable(*whole, models::lora_module_key); }, {"mlp.gate"}, "a gated adapter with a whole weight");
}

void bindings() {
    const sw::TempDir first("pair_always"), second("pair_gated");
    (void)written(first, {{kQuery, 40, 24, 4}}, 4, 1), (void)written(second, {{kQuery, 40, 24, 3}}, 4, 2);
    struct Bound {
        std::uint32_t rank, always;
    };
    const auto bind = [&](const std::filesystem::path& always, const std::filesystem::path& gated) {
        return models::bind_loras(always, gated, PeftParts{}, models::lora_module_key, [](const Adapter& adapter) { return Bound{adapter->modules()[0].rank, adapter->modules()[0].always}; });
    };
    const auto none = bind({}, {}), one = bind(first.path, {}), other = bind({}, second.path), both = bind(first.path, second.path);
    require(!none.lora && !none.always, "no adapter");
    require(one.lora && one.lora->rank == 4 && one.lora->always == 0 && !one.always, "--lora alone");
    require(other.lora && other.lora->rank == 3 && other.lora->always == 0 && !other.always, "--dynamic-lora alone");
    require(both.lora && both.lora->rank == 7 && both.lora->always == 4 && both.always && both.always->rank == 4 && both.always->always == 0, "the pair");
}

} // namespace

int main() {
    try {
        joined_modules(8, 6);
        joined_modules(8, 0);
        joined_modules(0, 6);
        joined_experts(false);
        joined_experts(true);
        refusals();
        bindings();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "lora pair: ok\n";
    return 0;
}
