// --lora on Muse Glimmer 1.5 (models/muse_glimmer/execution/lora.h), on generated adapters.
//
// Terms (device) against an FP64 oracle over the represented BF16 factors, x and y: y' = y + s B (A x) on each projection's
// own rows of its site's output, the rows named here independently. The criterion (pointwise) follows the Op's two
// roundings to BF16 and its FP32 sums: |y' - ref| <= 2^-8 |ref| + |s| sum_j |B| (2^-8 |U| + (K + 2) 2^-23 sum_k |A x|) +
// (rank + 4) 2^-23 (|y| + |s| sum_j |B U|). Rows of projections the adapter leaves alone keep their bits, and a column has
// the same bits alone as in a call of 70.
//
// Two adapters joined (models/lora_pair.h), the first the --lora one: under a lane mask a column left out has the bits of the first adapter's own terms at every
// site, those that only it adapts and whose factors stand once included, and a selected column has other bits exactly where the second adapter adapts the site.

#include "lora_fixture.h"
#include "artifact/schema.h"
#include "core/arena.h"
#include "models/lora_pair.h"
#include "models/muse_glimmer/execution/lora.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::muse_glimmer;
namespace sw = infernix::test::safetensors_writer;
using Json   = nlohmann::json;

using namespace infernix::test::muse_lora;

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

void joined_adapters() {
    const sw::TempDir first("muse_lora_always"), second("muse_lora_gated");
    const auto all = modules();
    (void)write_adapter(first.path, all);
    (void)write_adapter(second.path, {all[7], all[4]}); // layer 3's o_proj and down_proj, under other seeds than the first adapter's
    const auto open   = [](const sw::TempDir& dir) { return std::make_shared<const artifact::PeftLoraAdapter>(dir.path, lora_parts(false)); };
    const auto always = open(first);
    const LoraBinding own = bind_lora(always), joined = bind_lora(models::join_adapters(always, open(second), models::lora_module_key));
    require(joined.always_alone(3, LoraSite::AttentionInput) && joined.always_alone(3, LoraSite::MlpInput) && !joined.always_alone(3, LoraSite::MlpOutput) &&
                !own.always_alone(3, LoraSite::AttentionInput) && joined.device_bytes() < own.device_bytes(),
            "the sites that the first adapter alone adapts stand once");
    const LoraTerms alone(own), both(joined, &alone);
    constexpr int kColumns = 6;
    DeviceBuffer flags(2), slots(kColumns * 4);
    const std::uint8_t on[2] = {0, 1};
    std::vector<std::int32_t> lanes(kColumns);
    for (int t = 0; t < kColumns; ++t) { lanes[static_cast<std::size_t>(t)] = t % 2; }
    flags.copy_from_host(on, 2), slots.copy_from_host(lanes.data(), slots.bytes);
    const ops::LoraLaneMask mask{static_cast<const std::uint8_t*>(flags.p), static_cast<const std::int32_t*>(slots.p), 1};
    struct Case {
        LoraSite site;
        int in, out;
        bool second;
    };
    for (const Case& c : {Case{LoraSite::AttentionInput, 6656, 8704, false}, Case{LoraSite::AttentionOutput, 4096, 6656, true}, Case{LoraSite::MlpInput, 6656, 39936, false},
                          Case{LoraSite::MlpOutput, 19968, 6656, true}}) {
        const std::size_t in = static_cast<std::size_t>(c.in), out = static_cast<std::size_t>(c.out);
        const auto x = random_bf16(in * kColumns, 17U), other = random_bf16(in * kColumns, 18U), y = random_bf16(out * kColumns, 19U);
        const auto run = [&](const LoraTerms& terms, const std::vector<std::uint16_t>& input, const ops::LoraLaneMask& columns) {
            DeviceBuffer dx(input.size() * 2), dy(y.size() * 2);
            dx.copy_from_host(input.data(), dx.bytes), dy.copy_from_host(y.data(), dy.bytes);
            Tensor to(dy.p, DType::BF16, {c.out, kColumns});
            terms.add(3, c.site, Tensor(dx.p, DType::BF16, {c.in, kColumns}), to, nullptr, columns);
            if (cudaDeviceSynchronize() != cudaSuccess) { throw std::runtime_error("the device failed"); }
            std::vector<std::uint16_t> result(y.size());
            dy.copy_to_host(result.data(), dy.bytes);
            return result;
        };
        const auto want = run(alone, x, {});
        (void)run(alone, other, {}); // the first adapter's workspace then holds another call's U
        const auto got = run(both, x, mask), every = run(both, x, {});
        for (int t = 0; t < kColumns; ++t) {
            const auto at    = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(t) * out);
            const auto same  = [&](const std::vector<std::uint16_t>& v) { return std::equal(got.begin() + at, got.begin() + at + c.out, v.begin() + at); };
            const std::string label = "joined, site " + std::to_string(static_cast<int>(c.site)) + " column " + std::to_string(t);
            require(same(t % 2 == 0 ? want : every), label + ": other bits than " + (t % 2 == 0 ? "the first adapter alone" : "a call with every column selected"));
            require(t % 2 == 0 || same(want) != c.second, label + ": the second adapter's term");
        }
    }
}

} // namespace

int main() {
    try {
        matches_the_oracle();
        joined_adapters();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
