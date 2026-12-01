// --ablate on Inkling 2 (docs/ablate.md): each of a forward's 48 visits takes its own layer's alpha on its own pass
// (host only; no device is touched).
//
// A sidecar gives every (layer, lane, pass) a distinct alpha: lists of three on the looped core 6-17, numbers on the
// prelude 0-5 and the coda 18-23. The visit order is written out here independently of TextConfig (the prelude once,
// the core three times in order, the coda once); for every visit, the cut prepared for it (models::ablate_visit_alphas
// over inkling2::ablate_visits) must be exactly that layer's alpha on that pass, in both lanes.

#include "models/ablate/binding.h"
#include "models/ablate/parameters.h"
#include "models/inkling2/config.h"
#include "models/inkling2/execution/parameters.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
using Json = nlohmann::json;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

constexpr std::uint32_t kLayers = 24, kH = 16, kCoreStart = 6, kCoreEnd = 18, kPasses = 3;

// Distinct for every (layer, lane, pass): layers step 0.01, passes 0.001, the mlp lane adds 0.5.
double alpha_of(std::uint32_t layer, int lane, std::uint32_t pass) {
    return 0.01 * (layer + 1) + 0.001 * pass + 0.5 * lane;
}

} // namespace

int main() {
    try {
        models::inkling2::TextConfig c;
        c.num_hidden_layers = kLayers;
        c.hidden_size       = kH;
        c.loop.core_start   = kCoreStart;
        c.loop.core_end     = kCoreEnd;
        c.loop.passes       = kPasses;

        // The visit order, independently: (layer, pass).
        std::vector<std::pair<std::uint32_t, std::uint32_t>> order;
        for (std::uint32_t l = 0; l < kCoreStart; ++l) { order.emplace_back(l, 0); }
        for (std::uint32_t p = 0; p < kPasses; ++p) {
            for (std::uint32_t l = kCoreStart; l < kCoreEnd; ++l) { order.emplace_back(l, p); }
        }
        for (std::uint32_t l = kCoreEnd; l < kLayers; ++l) { order.emplace_back(l, 0); }
        require(order.size() == 48, "48 visits");

        const std::vector<models::AblateVisit> visits = models::inkling2::ablate_visits(c);
        require(visits.size() == order.size(), "ablate_visits gives one entry a visit");
        for (std::size_t v = 0; v < order.size(); ++v) {
            require(visits[v].layer == order[v].first && visits[v].pass == order[v].second,
                    "visit " + std::to_string(v) + " runs layer " + std::to_string(order[v].first) + " pass " +
                        std::to_string(order[v].second + 1));
        }

        const std::filesystem::path dir = std::filesystem::temp_directory_path() / "inkling2-ablate-visits";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        {
            std::vector<float> d(kH, 0.0F);
            d[0] = 1.0F;
            std::ofstream out(dir / "d.f32.bin", std::ios::binary);
            out.write(reinterpret_cast<const char*>(d.data()), static_cast<std::streamsize>(d.size() * sizeof(float)));
        }
        Json tables[2] = {Json::object(), Json::object()};
        for (int lane = 0; lane < 2; ++lane) {
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                if (l >= kCoreStart && l < kCoreEnd) {
                    Json passes = Json::array();
                    for (std::uint32_t p = 0; p < kPasses; ++p) { passes.push_back(alpha_of(l, lane, p)); }
                    tables[lane][std::to_string(l)] = passes;
                } else {
                    tables[lane][std::to_string(l)] = alpha_of(l, lane, 0);
                }
            }
        }
        {
            std::ofstream out(dir / "sidecar.json");
            out << Json{{"format", "ablate-direction-v2"},   {"direction_dtype", "float32"},
                        {"direction_dim", kH},                {"direction_file", "d.f32.bin"},
                        {"alpha_attn_per_layer", tables[0]}, {"alpha_mlp_per_layer", tables[1]},
                        {"generation", {{"source", "test_ablate_visits"}}}}
                       .dump();
        }
        const models::AblateSidecarBinding binding =
            models::bind_ablate(dir / "sidecar.json", kLayers, kH, c.layer_passes());
        const std::vector<std::array<float, 2>> alphas = models::ablate_visit_alphas(binding.sidecar, visits);
        require(alphas.size() == order.size(), "one pair of alphas a visit");
        for (std::size_t v = 0; v < order.size(); ++v) {
            for (int lane = 0; lane < 2; ++lane) {
                const auto want = static_cast<float>(alpha_of(order[v].first, lane, order[v].second));
                require(alphas[v][static_cast<std::size_t>(lane)] == want,
                        "visit " + std::to_string(v) + (lane == 0 ? " attn" : " mlp") + ": alpha " +
                            std::to_string(alphas[v][static_cast<std::size_t>(lane)]) + ", want " + std::to_string(want));
            }
        }
        require(binding.describe().find("per pass on 6-17") != std::string::npos,
                "the startup line names the layers cut per pass: " + binding.describe());

        // Without pass counts (as a model without a loop binds it) the same lists are refused by name.
        bool refused = false;
        try {
            (void)models::bind_ablate(dir / "sidecar.json", kLayers, kH);
        } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("runs once") != std::string::npos;
        }
        require(refused, "a per-pass list on a model without a loop is refused by name");
        std::filesystem::remove_all(dir);
        std::cout << "48 visits: each takes its layer's alpha on its pass, both lanes\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
