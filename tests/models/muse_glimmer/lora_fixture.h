#pragma once

#include "artifact/safetensors_writer.h"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::test::muse_lora {
namespace sw = infernix::test::safetensors_writer;
using Json = nlohmann::json;

constexpr std::uint32_t kRank = 8, kAlpha = 16;

inline void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct Module {
    std::string path;
    std::uint64_t in, out;
    std::uint32_t rank = kRank;
};

struct Factors {
    std::vector<float> a, b;
};

// Writes the adapter and returns its factors, in module order.
inline std::vector<Factors> write_adapter(const std::filesystem::path& dir, const std::vector<Module>& modules) {
    std::vector<sw::TensorSpec> tensors;
    std::vector<Factors> factors;
    Json ranks = Json::object();
    int seed   = 1;
    for (const Module& m : modules) {
        Factors f{sw::pattern(m.rank * m.in, seed), sw::pattern(m.out * m.rank, seed + 1)};
        seed += 2;
        tensors.push_back({"base_model.model." + m.path + ".lora_A.weight", "F32", {m.rank, m.in}, f.a});
        tensors.push_back({"base_model.model." + m.path + ".lora_B.weight", "F32", {m.out, m.rank}, f.b});
        if (m.rank != kRank) { ranks[m.path] = m.rank; }
        factors.push_back(std::move(f));
    }
    sw::write(dir / "adapter_model.safetensors", tensors);
    sw::write_json(dir / "adapter_config.json",
                   {{"peft_type", "LORA"}, {"r", kRank}, {"lora_alpha", kAlpha}, {"rank_pattern", ranks}, {"bias", "none"}});
    return factors;
}

const std::string kWhole   = "model.language_model.layers.3."; // every projection
const std::string kPartial = "model.layers.5.";                // the text-only path, one projection of two sites

inline std::vector<Module> modules() {
    return {{kWhole + "self_attn.q_proj", 6656, 4096},   {kWhole + "self_attn.k_proj", 6656, 256, 24},
            {kWhole + "self_attn.v_proj", 6656, 256},    {kWhole + "self_attn.gate_proj", 6656, 4096},
            {kWhole + "self_attn.o_proj", 4096, 6656},   {kWhole + "mlp.gate_proj", 6656, 19968},
            {kWhole + "mlp.up_proj", 6656, 19968, 40},   {kWhole + "mlp.down_proj", 19968, 6656},
            {kPartial + "self_attn.v_proj", 6656, 256},  {kPartial + "mlp.up_proj", 6656, 19968}};
}

} // namespace infernix::test::muse_lora
