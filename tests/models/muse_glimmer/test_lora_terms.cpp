// --lora on Muse Glimmer 1.5 (models/muse_glimmer/execution/lora.h), on generated adapters.
//
// Binding (host): the eight projections of a layer under both path forms, ranks padded to 16 a site, and every refusal by
// name: other modules, a layer past the model, a wrong shape, a rank above 128.
//
// Terms (device) against an FP64 oracle over the represented BF16 factors, x and y: y' = y + s B (A x) on each projection's
// own rows of its site's output, the rows named here independently. The criterion (pointwise) follows the Op's two
// roundings to BF16 and its FP32 sums: |y' - ref| <= 2^-8 |ref| + |s| sum_j |B| (2^-8 |U| + (K + 2) 2^-23 sum_k |A x|) +
// (rank + 4) 2^-23 (|y| + |s| sum_j |B U|). Rows of projections the adapter leaves alone keep their bits, and a column has
// the same bits alone as in a call of 70.

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "core/arena.h"
#include "models/muse_glimmer/execution/lora.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::muse_glimmer;
namespace sw = infernix::test::safetensors_writer;
using Json   = nlohmann::json;

constexpr std::uint32_t kRank = 8, kAlpha = 16;

void require(bool condition, const std::string& message) {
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
std::vector<Factors> write_adapter(const std::filesystem::path& dir, const std::vector<Module>& modules) {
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

std::vector<Module> modules() {
    return {{kWhole + "self_attn.q_proj", 6656, 4096},   {kWhole + "self_attn.k_proj", 6656, 256, 24},
            {kWhole + "self_attn.v_proj", 6656, 256},    {kWhole + "self_attn.gate_proj", 6656, 4096},
            {kWhole + "self_attn.o_proj", 4096, 6656},   {kWhole + "mlp.gate_proj", 6656, 19968},
            {kWhole + "mlp.up_proj", 6656, 19968, 40},   {kWhole + "mlp.down_proj", 19968, 6656},
            {kPartial + "self_attn.v_proj", 6656, 256},  {kPartial + "mlp.up_proj", 6656, 19968}};
}

void binds_and_refuses() {
    sw::TempDir dir("muse_lora");
    (void)write_adapter(dir.path, modules());
    const LoraBinding bound = bind_lora(dir.path);
    require(bound.rank == 48, "the largest rank (40) pads to 48");
    require(bound.site_rank(3, LoraSite::AttentionInput) == 32 && bound.site_rank(3, LoraSite::AttentionOutput) == 16 &&
                bound.site_rank(3, LoraSite::MlpInput) == 48 && bound.site_rank(5, LoraSite::AttentionOutput) == 0 &&
                bound.site_rank(4, LoraSite::MlpInput) == 0,
            "a site runs at its own modules' rank");
    require(bound.describe().find("6 attention and 4 MLP projections in 2 layers, rank 40 (from 8)") != std::string::npos,
            "the description counts: " + bound.describe());

    const auto refused = [](const Module& m, const std::string& needle) {
        sw::TempDir other("muse_lora_refusal");
        (void)write_adapter(other.path, {m});
        try {
            (void)bind_lora(other.path);
        } catch (const artifact::ArtifactError& error) {
            require(std::string(error.what()).find(needle) != std::string::npos,
                    m.path + ": refused, but the message lacks '" + needle + "': " + error.what());
            return;
        }
        throw std::runtime_error(m.path + ": accepted");
    };
    refused({"lm_head", 6656, 1024}, "Infernix adapts Muse Glimmer 1.5's text projections");
    refused({"model.language_model.embed_tokens", 1024, 6656}, "not the embeddings");
    refused({"model.vision_tower.layers.3.attn.q_proj", 1024, 1024}, "the vision tower");
    refused({kWhole + "mlp.experts", 6656, 6656}, "Infernix adapts");
    refused({"model.layers.52.mlp.up_proj", 6656, 19968}, "this model has 52 layers");
    refused({"model.layers.99999999999999999999.mlp.up_proj", 6656, 19968}, "this model has 52 layers");
    refused({kWhole + "self_attn.k_proj", 6656, 512}, "another base model");
    refused({kWhole + "self_attn.q_proj", 6656, 4096, 136}, "up to rank 128");
}

float widened(std::uint16_t value) {
    const std::uint32_t bits = std::uint32_t{value} << 16;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

// BF16 values in about [-4, 4].
std::vector<std::uint16_t> random_bf16(std::size_t count, std::uint32_t seed) {
    std::mt19937 engine(seed);
    std::vector<std::uint16_t> out(count);
    for (auto& v : out) {
        const std::uint32_t draw = engine();
        v = static_cast<std::uint16_t>((draw & 0x8000U) | ((118U + (draw >> 16) % 11U) << 7) | (draw & 0x7FU));
    }
    return out;
}

struct Target {
    std::size_t module; // in modules()
    std::size_t first_row;
};

void matches_the_oracle() {
    sw::TempDir dir("muse_lora_terms");
    const auto all     = modules();
    const auto factors = write_adapter(dir.path, all);
    const LoraTerms terms(bind_lora(dir.path));
    struct Case {
        std::uint32_t layer;
        LoraSite site;
        int in, out;
        std::vector<Target> targets;
    };
    const std::vector<Case> cases{{3, LoraSite::AttentionInput, 6656, 8704, {{0, 0}, {1, 4096}, {2, 4352}, {3, 4608}}},
                                  {3, LoraSite::AttentionOutput, 4096, 6656, {{4, 0}}},
                                  {3, LoraSite::MlpInput, 6656, 39936, {{5, 0}, {6, 19968}}},
                                  {3, LoraSite::MlpOutput, 19968, 6656, {{7, 0}}},
                                  {5, LoraSite::AttentionInput, 6656, 8704, {{8, 4352}}},
                                  {5, LoraSite::MlpInput, 6656, 39936, {{9, 19968}}},
                                  {5, LoraSite::AttentionOutput, 4096, 6656, {}}};
    constexpr int kColumns = 70, kChecked = 5;
    for (const Case& c : cases) {
        const std::size_t in = static_cast<std::size_t>(c.in), out = static_cast<std::size_t>(c.out);
        const std::string label = "layer " + std::to_string(c.layer) + " site " + std::to_string(static_cast<int>(c.site));
        const auto x = random_bf16(in * kColumns, 7U + c.layer), y = random_bf16(out * kColumns, 99U + c.layer);
        DeviceBuffer dx(x.size() * 2), dy(y.size() * 2);
        dx.copy_from_host(x.data(), x.size() * 2);
        const auto run = [&](int first, int columns) {
            dy.copy_from_host(y.data(), y.size() * 2);
            const Tensor from(static_cast<std::uint16_t*>(dx.p) + first * in, DType::BF16, {c.in, columns});
            Tensor to(static_cast<std::uint16_t*>(dy.p) + first * out, DType::BF16, {c.out, columns});
            terms.add(c.layer, c.site, from, to, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { throw std::runtime_error(label + ": the device failed"); }
            std::vector<std::uint16_t> result(y.size());
            dy.copy_to_host(result.data(), result.size() * 2);
            return result;
        };
        const auto got = run(0, kColumns);
        std::vector<bool> adapted(out, false);
        for (const Target& target : c.targets) {
            const Module& m    = all[target.module];
            const Factors& f   = factors[target.module];
            const double scale = static_cast<double>(kAlpha) / m.rank;
            for (std::size_t n = 0; n < m.out; ++n) { adapted[target.first_row + n] = true; }
            for (int t = 0; t < kColumns; t += kColumns / kChecked) {
                std::vector<double> u(m.rank), size(m.rank);
                for (std::size_t j = 0; j < m.rank; ++j) {
                    for (std::size_t k = 0; k < in; ++k) {
                        const double product = static_cast<double>(f.a[j * in + k]) * widened(x[static_cast<std::size_t>(t) * in + k]);
                        u[j] += product;
                        size[j] += std::abs(product);
                    }
                }
                for (std::size_t n = 0; n < m.out; ++n) {
                    const std::size_t at = static_cast<std::size_t>(t) * out + target.first_row + n;
                    const double before  = widened(y[at]);
                    double term = 0, spread = 0, magnitude = 0;
                    for (std::size_t j = 0; j < m.rank; ++j) {
                        const double b = f.b[n * m.rank + j];
                        term += b * u[j];
                        magnitude += std::abs(b * u[j]);
                        spread += std::abs(b) * (std::ldexp(std::abs(u[j]), -8) + std::ldexp(static_cast<double>(in + 2) * size[j], -23));
                    }
                    const double reference = before + scale * term;
                    const double limit     = std::ldexp(std::abs(reference), -8) + 1.01 * scale * spread +
                                         std::ldexp((m.rank + 4) * (std::abs(before) + scale * magnitude), -23);
                    const double error = std::abs(widened(got[at]) - reference);
                    require(error <= limit, label + " " + m.path + ": row " + std::to_string(n) + " column " + std::to_string(t) +
                                                " is " + std::to_string(widened(got[at])) + ", the oracle " +
                                                std::to_string(reference) + " (limit " + std::to_string(limit) + ")");
                }
            }
        }
        for (std::size_t i = 0; i < got.size(); ++i) {
            require(adapted[i % out] || got[i] == y[i], label + ": a row without a term changed");
        }
        for (const int t : {0, 33, kColumns - 1}) {
            const auto alone = run(t, 1);
            const auto at    = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(t) * out);
            require(std::equal(alone.begin() + at, alone.begin() + at + c.out, got.begin() + at),
                    label + ": column " + std::to_string(t) + " alone has other bits");
        }
    }
}

} // namespace

int main() {
    try {
        binds_and_refuses();
        matches_the_oracle();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
