// The routed-expert, embedding and whole-weight parts of Hugging Face PEFT adapters (artifact/peft_experts.h).
//
// 1. The three stored forms of one adapter (PEFT's parameter form in either order of lora_B's columns, one module an expert, stacked factors) load as
//    the same per-expert factors, bit for bit.
// 2. fused_order tells the orders apart on experts trained unequally and on one refusal direction written for every expert, and says so when it cannot.
// 3. Rank and alpha follow the parameter's own rank_pattern / alpha_pattern key, not the fused tensor's row count.
// 4. Factors of another geometry, uneven ranks, and the parts a model does not take are refused by name.

#include "artifact/peft_experts.h"
#include "artifact/schema.h"
#include "safetensors_writer.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix::artifact;
using Json = nlohmann::json;
using infernix::test::safetensors_writer::TensorSpec;
using infernix::test::safetensors_writer::write_json;
using Dir = infernix::test::safetensors_writer::TempDir;

constexpr std::uint32_t kExperts = 16, kRank = 4;
constexpr std::uint64_t kHidden = 48, kInner = 20;
const ExpertGeometry kGeometry{kExperts, kHidden, kInner, true};
const std::string kPath   = "model.language_model.layers.3.mlp.experts";
const std::string kPrefix = "base_model.model.";

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void rejects(const std::function<void()>& call, const std::string& needle, const std::string& label) {
    try {
        call();
    } catch (const ArtifactError& error) {
        require(std::string(error.what()).find(needle) != std::string::npos, label + ": the message lacks '" + needle + "': " + error.what());
        return;
    }
    throw std::runtime_error(label + ": accepted");
}

struct Truth {
    std::uint64_t in = 0, out = 0;
    std::vector<float> a, b; // [experts, rank, in], [experts, out, rank]
};

// Experts trained unequally: expert e's columns share a size of their own. `copies`: every expert's column j is the same direction instead.
Truth truth(std::uint64_t in, std::uint64_t out, unsigned seed, bool copies) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    Truth t{in, out, std::vector<float>(kExperts * kRank * in), std::vector<float>(kExperts * out * kRank)};
    for (float& v : t.a) { v = normal(rng); }
    std::vector<float> direction(out * kRank);
    for (float& v : direction) { v = normal(rng); }
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        const float size = std::exp(1.5F * normal(rng));
        for (std::uint64_t i = 0; i < out; ++i) {
            for (std::uint32_t j = 0; j < kRank; ++j) {
                t.b[(e * out + i) * kRank + j] = copies ? direction[i * kRank + j] * (1.0F + 1e-3F * normal(rng)) : size * normal(rng);
            }
        }
    }
    return t;
}

std::vector<float> fused_b(const Truth& t, FusedOrder order) {
    std::vector<float> b(t.b.size());
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        for (std::uint64_t i = 0; i < t.out; ++i) {
            for (std::uint32_t j = 0; j < kRank; ++j) {
                const std::size_t c                    = order == FusedOrder::RankExpert ? j * kExperts + e : e * kRank + j;
                b[i * (std::size_t(kExperts) * kRank) + c] = t.b[(e * t.out + i) * kRank + j];
            }
        }
    }
    return b;
}

std::vector<TensorSpec> fused(const Truth& gate_up, const Truth& down, FusedOrder order) {
    const std::uint64_t columns = std::uint64_t(kExperts) * kRank;
    return {{kPrefix + kPath + ".base_layer.lora_A.weight", "F32", {columns, gate_up.in}, gate_up.a},
            {kPrefix + kPath + ".base_layer.lora_B.weight", "F32", {gate_up.out, columns}, fused_b(gate_up, order)},
            {kPrefix + kPath + ".lora_A.weight", "F32", {columns, down.in}, down.a},
            {kPrefix + kPath + ".lora_B.weight", "F32", {down.out, columns}, fused_b(down, order)}};
}

Json config() {
    return {{"peft_type", "LORA"}, {"r", kRank}, {"lora_alpha", 2 * kRank}, {"bias", "none"}, {"target_parameters", {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}}};
}

void write(const Dir& dir, const std::vector<TensorSpec>& tensors, const Json& c) {
    infernix::test::safetensors_writer::write(dir.path / "adapter_model.safetensors", tensors, {});
    write_json(dir.path / "adapter_config.json", c);
}

const PeftExpertModule& part(const PeftExperts& experts, ExpertPart which) {
    for (const PeftExpertModule& m : experts.modules()) {
        if (m.part == which) { return m; }
    }
    throw std::runtime_error("an expert part is missing");
}

constexpr PeftParts kAll{.experts = true, .embedding = true, .whole = true};

void forms() {
    for (const bool copies : {false, true}) {
        const Truth gate_up = truth(kHidden, 2 * kInner, 1, false), down = truth(kInner, kHidden, 2, copies);
        for (const FusedOrder order : {FusedOrder::RankExpert, FusedOrder::ExpertRank}) {
            Dir dir("fused");
            write(dir, fused(gate_up, down, order), config());
            const PeftLoraAdapter adapter(dir.path, kAll);
            const PeftExperts experts(adapter, kGeometry);
            require(experts.modules().size() == 2 && experts.order_decided() && experts.order() == order, "the fused order was not read from the factors");
            for (const auto& [which, t] : {std::pair{ExpertPart::GateUp, &gate_up}, std::pair{ExpertPart::Down, &down}}) {
                const PeftExpertModule& m = part(experts, which);
                require(m.rank == kRank && m.in == t->in && m.out == t->out && m.scale == 2.0F && !m.shared_a && !m.shared_b && m.module == kPath, "fused module");
                const ExpertFactors f = experts.load(m);
                require(f.a == t->a && f.b == t->b, "fused factors differ from the expert's own");
            }
        }
    }
    // One module an expert; expert 5 is not in the adapter.
    {
        const Truth down = truth(kInner, kHidden, 3, false), gate = truth(kHidden, kInner, 4, false);
        std::vector<TensorSpec> tensors;
        for (const auto& [leaf, t] : {std::pair{"down_proj", &down}, std::pair{"gate_proj", &gate}}) {
            for (std::uint32_t e = 0; e < kExperts; ++e) {
                if (e == 5) { continue; }
                const std::string name = kPrefix + kPath + "." + std::to_string(e) + "." + leaf;
                const auto a = t->a.begin() + std::ptrdiff_t(e * kRank * t->in), b = t->b.begin() + std::ptrdiff_t(e * t->out * kRank);
                tensors.push_back({name + ".lora_A.weight", "F32", {kRank, t->in}, {a, a + std::ptrdiff_t(kRank * t->in)}});
                tensors.push_back({name + ".lora_B.weight", "F32", {t->out, kRank}, {b, b + std::ptrdiff_t(t->out * kRank)}});
            }
        }
        {
            auto ambiguous = tensors;
            for (auto tensor : tensors) {
                const auto at = tensor.name.find(".0.gate_proj.");
                if (at == std::string::npos) { continue; }
                tensor.name.replace(at, 13, ".0.w1.");
                ambiguous.push_back(std::move(tensor));
            }
            Dir alias("alias");
            write(alias, ambiguous, config());
            rejects([&] {
                const PeftLoraAdapter adapter(alias.path, kAll);
                (void)PeftExperts(adapter, kGeometry);
            }, "duplicate projection", "two aliases of the same expert");
        }
        Dir dir("each");
        write(dir, tensors, config());
        const PeftLoraAdapter adapter(dir.path, kAll);
        const PeftExperts experts(adapter, kGeometry);
        for (const auto& [which, t] : {std::pair{ExpertPart::Down, &down}, std::pair{ExpertPart::Gate, &gate}}) {
            const ExpertFactors f = experts.load(part(experts, which));
            for (std::uint32_t e = 0; e < kExperts; ++e) {
                for (std::size_t i = 0; i < kRank * t->in; ++i) { require(f.a[e * kRank * t->in + i] == (e == 5 ? 0.0F : t->a[e * kRank * t->in + i]), "each A"); }
                for (std::size_t i = 0; i < kRank * t->out; ++i) { require(f.b[e * kRank * t->out + i] == (e == 5 ? 0.0F : t->b[e * kRank * t->out + i]), "each B"); }
            }
        }
    }
    // Stacked, with the halves on the hidden width shared by every expert.
    {
        const Truth down = truth(kInner, kHidden, 5, false), up = truth(kHidden, kInner, 6, false);
        const std::vector<float> one_a(up.a.begin(), up.a.begin() + std::ptrdiff_t(kRank * kHidden)), one_b(down.b.begin(), down.b.begin() + std::ptrdiff_t(kHidden * kRank));
        Dir dir("stacked");
        Json c = config();
        c.erase("target_parameters");
        write(dir,
              {{kPrefix + kPath + ".w3.lora_A.weight", "F32", {1, kRank, kHidden}, one_a},
               {kPrefix + kPath + ".w3.lora_B.weight", "F32", {kExperts, kInner, kRank}, up.b},
               {kPrefix + kPath + ".w2.lora_A.weight", "F32", {kExperts, kRank, kInner}, down.a},
               {kPrefix + kPath + ".w2.lora_B.weight", "F32", {1, kHidden, kRank}, one_b}},
              c);
        const PeftLoraAdapter adapter(dir.path, kAll);
        const PeftExperts experts(adapter, kGeometry);
        const PeftExpertModule &u = part(experts, ExpertPart::Up), &d = part(experts, ExpertPart::Down);
        require(u.shared_a && !u.shared_b && !d.shared_a && d.shared_b, "shared halves");
        require(experts.load(u).a == one_a && experts.load(u).b == up.b && experts.load(d).a == down.a && experts.load(d).b == one_b, "stacked factors");
    }
}

void order_unknown() {
    // Equal experts with columns of their own: nothing tells the orders apart, and PEFT's is taken.
    std::mt19937 rng(9);
    std::normal_distribution<float> normal;
    std::vector<float> b(kHidden * kExperts * kRank);
    for (float& v : b) { v = normal(rng); }
    require(!fused_order(b, kHidden, kExperts, kRank).decided, "an order was read from factors that do not show one");
    require(!fused_order(b, kHidden, kExperts * kRank, 1).decided, "rank 1 has one order");
}

void patterns_and_refusals() {
    const Truth gate_up = truth(kHidden, 2 * kInner, 1, false), down = truth(kInner, kHidden, 2, false);
    const auto with = [&](const Json& c, const ExpertGeometry& geometry, const PeftParts& parts = kAll) {
        Dir dir("refused");
        write(dir, fused(gate_up, down, FusedOrder::RankExpert), c);
        const PeftLoraAdapter adapter(dir.path, parts);
        return PeftExperts(adapter, geometry).modules();
    };
    Json c             = config();
    c["r"]             = 64;
    c["rank_pattern"]  = {{"mlp\\.experts\\.gate_up_proj", kRank}, {"mlp\\.experts\\.down_proj", kRank}};
    c["alpha_pattern"] = {{"mlp\\.experts\\.gate_up_proj", 3 * kRank}};
    for (const PeftExpertModule& m : with(c, kGeometry)) {
        require(m.scale == (m.part == ExpertPart::GateUp ? 3.0F : 2.0F * kRank / kRank), "the parameter's own rank and alpha");
    }
    rejects([&] { (void)with(config(), {kExperts * 2, kHidden, kInner, true}); }, "rank 2", "twice the experts");
    rejects([&] { (void)with(config(), {kExperts, kHidden + 16, kInner, true}); }, "another base model", "another width");
    rejects([&] { (void)with(config(), kGeometry, {}); }, "target_parameters", "a model without expert support");
    // An embedding and a whole router weight: read where asked for, refused by name elsewhere.
    Dir dir("parts");
    Json saved               = config();
    saved["modules_to_save"] = {"mlp.gate"};
    std::vector<TensorSpec> tensors{{kPrefix + "model.language_model.embed_tokens.lora_embedding_A", "F32", {kRank, 100}, std::vector<float>(kRank * 100, 0.5F)},
                                    {kPrefix + "model.language_model.embed_tokens.lora_embedding_B", "F32", {kHidden, kRank}, std::vector<float>(kHidden * kRank, 0.25F)},
                                    {kPrefix + "model.language_model.layers.3.mlp.gate.weight", "F32", {kExperts, kHidden}, std::vector<float>(kExperts * kHidden, 1.0F)}};
    write(dir, tensors, saved);
    const PeftLoraAdapter adapter(dir.path, kAll);
    require(adapter.embedding() && adapter.embedding()->rank == kRank && adapter.embedding()->vocabulary == 100 && adapter.embedding()->width == kHidden &&
                adapter.embedding()->scale == 2.0F,
            "embedding");
    require(adapter.whole_weights().size() == 1 && adapter.whole_weights()[0].module == "model.language_model.layers.3.mlp.gate" && adapter.whole_weights()[0].in == kHidden, "whole weight");
    rejects([&] { PeftLoraAdapter plain(dir.path); }, "modules_to_save", "a model without whole weights");
}

} // namespace

int main() {
    try {
        forms();
        order_unknown();
        patterns_and_refusals();
    } catch (const std::exception& error) {
        std::cerr << "peft experts: " << error.what() << "\n";
        return 1;
    }
    std::cout << "peft experts: passed\n";
    return 0;
}
