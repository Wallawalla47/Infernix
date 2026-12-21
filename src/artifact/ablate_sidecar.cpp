#include "artifact/ablate_sidecar.h"

#include "artifact/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::artifact {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("ablate-sidecar: " + what); }

constexpr std::string_view kFormat = "ablate-direction-v3";
constexpr double kAlphaMax         = 4.0; // beyond this the cut is a projection removal, not an ablation
constexpr double kMinNorm          = 0.5; // a direction this far from unit is a broken file, not a weak cut

constexpr std::array<std::string_view, 2> kMetadataKeys{"format", "config"};
constexpr std::array<std::string_view, 4> kTensors{"direction", "direction_attn", "direction_mlp", "gate"};
constexpr std::array<std::string_view, 7> kKeys{"alpha_per_layer", "alpha_attn_per_layer", "alpha_mlp_per_layer",
                                                "generation",      "artifact_id",          "gate",
                                                "gate_fit"};
constexpr std::array<std::string_view, 4> kGateKeys{"layers", "weights", "thresholds", "calibration"};
constexpr double kGateUnitTolerance = 1.0e-5; // the gate's rows are used as stored: each must already be unit length

template <std::size_t N> bool known(const std::array<std::string_view, N>& keys, const std::string& key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

const std::string& required_string(const nlohmann::json& cfg, const char* key) {
    if (!cfg.contains(key) || !cfg.at(key).is_string() || cfg.at(key).get_ref<const std::string&>().empty()) {
        fail(std::string(key) + " must be a non-empty string");
    }
    return cfg.at(key).get_ref<const std::string&>();
}

float checked_alpha(const nlohmann::json& value, const std::string& what, const std::string& where) {
    if (!value.is_number()) { fail(what + ": " + where + " is not a number"); }
    const double alpha = value.get<double>();
    if (!std::isfinite(alpha) || alpha < 0.0 || alpha > kAlphaMax) {
        fail(what + ": alpha outside [0, " + std::to_string(kAlphaMax) + "] at " + where);
    }
    return static_cast<float>(alpha);
}

// One alpha table: {"3": 1.9, "8": [0.0, 0.4, 1.2]} into [layer][pass]. Keys must be bare integers inside the layer
// range. A number is the alpha of every pass of its layer; a list, allowed only on a layer run more than once, gives one
// alpha per pass and must have exactly that many. Values are finite inside [0, kAlphaMax]; anything else fails the boot.
void read_table(const nlohmann::json& table, const std::string& what, const std::vector<std::uint32_t>& passes,
                std::vector<std::vector<float>>& out) {
    const auto n_layers = static_cast<std::uint32_t>(passes.size());
    if (!table.is_object()) { fail(what + " must be an object of layer -> alpha"); }
    for (const auto& entry : table.items()) {
        std::size_t consumed = 0;
        unsigned long layer  = 0;
        try {
            layer = std::stoul(entry.key(), &consumed);
        } catch (...) {
            consumed = 0;
        }
        if (consumed != entry.key().size() || layer >= n_layers) {
            fail(what + ": key outside 0.." + std::to_string(n_layers - 1) + ": '" + entry.key() + "'");
        }
        const std::uint32_t runs = passes[layer];
        const std::string where  = "layer " + entry.key();
        if (entry.value().is_array()) {
            if (runs < 2) {
                fail(what + ": " + where + " runs once in this model: give one alpha, not a list");
            }
            if (entry.value().size() != runs) {
                fail(what + ": " + where + " runs " + std::to_string(runs) + " times: its list has " +
                     std::to_string(entry.value().size()) + " alphas, not " + std::to_string(runs));
            }
            for (std::uint32_t pass = 0; pass < runs; ++pass) {
                out[layer][pass] = checked_alpha(entry.value().at(pass), what,
                                                 where + " pass " + std::to_string(pass + 1));
            }
            continue;
        }
        out[layer].assign(runs, checked_alpha(entry.value(), what, where));
    }
}

// A tensor's rows of hidden_size float32 values, as stored: dtype F32 (no conversion: the gate's rows are used exactly
// as the fitter wrote them) and shape [rows, hidden_size], `rows` one of `allowed_rows`. Returns the values; `rows_out`
// gets the row count.
std::vector<float> read_rows(const SafetensorsFile& file, const std::string& name, const std::uint32_t hidden_size,
                             std::initializer_list<std::uint64_t> allowed_rows, std::uint64_t& rows_out) {
    const SafetensorsTensor& t = file.tensor(name);
    std::string want;
    for (const std::uint64_t r : allowed_rows) {
        want += (want.empty() ? "[" : " or [") + std::to_string(r) + ", " + std::to_string(hidden_size) + "]";
    }
    if (t.dtype != "F32") { fail("tensor '" + name + "' is " + t.dtype + ": F32 is required"); }
    if (t.shape.size() != 2 || t.shape[1] != hidden_size ||
        std::find(allowed_rows.begin(), allowed_rows.end(), t.shape[0]) == allowed_rows.end()) {
        std::string shape;
        for (const std::uint64_t extent : t.shape) { shape += (shape.empty() ? "" : ", ") + std::to_string(extent); }
        fail("tensor '" + name + "' has shape [" + shape + "]; this model needs " + want);
    }
    rows_out = t.shape[0];
    std::vector<float> values(static_cast<std::size_t>(t.elements()));
    file.read_into(t, std::as_writable_bytes(std::span(values)));
    return values;
}

// Normalizes the direction row by row. `required[r]` says whether row r is read by a cut: a required row that is
// non-finite or far from unit fails the boot; an unrequired one is zeroed and carried, so a stack still loads for the
// layers that do use it.
void normalize_direction(const std::uint32_t rows, const std::uint32_t hidden_size, const std::vector<bool>& required,
                         std::vector<float>& d) {
    for (std::uint32_t row = 0; row < rows; ++row) {
        const bool required_row = row < required.size() && required[row];
        float* v                = d.data() + static_cast<std::size_t>(row) * hidden_size;
        double norm             = 0.0;
        bool finite             = true;
        for (std::uint32_t h = 0; h < hidden_size; ++h) {
            if (!std::isfinite(v[h])) {
                finite = false;
                break;
            }
            norm += static_cast<double>(v[h]) * v[h];
        }
        norm = std::sqrt(norm);
        if (!finite) {
            if (required_row) { fail("non-finite direction value in row " + std::to_string(row)); }
            std::memset(v, 0, hidden_size * sizeof(float));
            continue;
        }
        if (!(norm > kMinNorm)) {
            // An uncut layer may hold a placeholder row; a cut layer may not. That is the difference
            // between a stack the fitter left empty and a stack that silently stops ablating.
            if (required_row) {
                fail("row " + std::to_string(row) + " is degenerate (norm " + std::to_string(norm) +
                     ") but this layer is cut");
            }
            std::memset(v, 0, hidden_size * sizeof(float));
            continue;
        }
        for (std::uint32_t h = 0; h < hidden_size; ++h) {
            v[h] = static_cast<float>(static_cast<double>(v[h]) / norm);
        }
    }
}

// The refusal gate (--dynamic-ablation, docs/ablate.md): its layers, weights and thresholds from the config's "gate"
// object, its unit rows from the "gate" tensor, read as stored (the fitter wrote the FP32 rows it calibrated the
// thresholds with, so the engine's score is the fitter's).
AblateSidecar::Gate read_gate(const nlohmann::json& g, const SafetensorsFile& file, const std::uint32_t n_layers,
                              const std::uint32_t hidden_size) {
    if (!g.is_object()) { fail("gate must be an object: layers, weights, thresholds and calibration"); }
    for (const auto& entry : g.items()) {
        if (!known(kGateKeys, entry.key())) { fail("unknown key 'gate." + entry.key() + "'"); }
    }
    AblateSidecar::Gate gate;
    if (!g.contains("layers") || !g.at("layers").is_array() || g.at("layers").empty()) {
        fail("gate.layers must be a non-empty list of layers");
    }
    for (const auto& layer : g.at("layers")) {
        if (!layer.is_number_integer() || layer.get<std::int64_t>() < 0 ||
            layer.get<std::int64_t>() >= static_cast<std::int64_t>(n_layers) ||
            (!gate.layers.empty() && layer.get<std::int64_t>() <= static_cast<std::int64_t>(gate.layers.back()))) {
            fail("gate.layers must be distinct ascending layers 0.." + std::to_string(n_layers - 1));
        }
        gate.layers.push_back(static_cast<std::uint32_t>(layer.get<std::int64_t>()));
    }
    if (!g.contains("weights") || !g.at("weights").is_array() || g.at("weights").size() != gate.layers.size()) {
        fail("gate.weights must hold one number a layer");
    }
    for (const auto& w : g.at("weights")) {
        if (!w.is_number() || !std::isfinite(w.get<double>())) { fail("gate.weights must be finite numbers"); }
        gate.weights.push_back(w.get<double>());
    }
    const auto threshold = [&](const char* form) {
        const bool ok = g.contains("thresholds") && g.at("thresholds").is_object() && g.at("thresholds").size() == 2 &&
                        g.at("thresholds").contains(form) && g.at("thresholds").at(form).is_number() &&
                        std::isfinite(g.at("thresholds").at(form).get<double>());
        if (!ok) { fail("gate.thresholds must be {\"off\": number, \"on\": number}, both finite"); }
        return g.at("thresholds").at(form).get<double>();
    };
    gate.threshold_off = threshold("off");
    gate.threshold_on  = threshold("on");
    if (!g.contains("calibration") || !g.at("calibration").is_string() ||
        g.at("calibration").get_ref<const std::string&>().empty()) {
        fail("gate.calibration must say how the thresholds were chosen (the rule and the prompts they were read on)");
    }
    gate.calibration = g.at("calibration").get<std::string>();
    if (!file.tensors().contains("gate")) { fail("a gate needs its rows: the file has no tensor 'gate'"); }
    std::uint64_t rows = 0;
    gate.direction     = read_rows(file, "gate", hidden_size, {gate.layers.size()}, rows);
    for (std::size_t r = 0; r < gate.layers.size(); ++r) {
        double norm = 0.0;
        for (std::uint32_t h = 0; h < hidden_size; ++h) {
            const float v = gate.direction[r * hidden_size + h];
            if (!std::isfinite(v)) { fail("non-finite gate direction value"); }
            norm += static_cast<double>(v) * v;
        }
        if (std::abs(std::sqrt(norm) - 1.0) > kGateUnitTolerance) {
            fail("the gate direction's row " + std::to_string(r) + " must be unit length (norm " +
                 std::to_string(std::sqrt(norm)) + ")");
        }
    }
    return gate;
}

} // namespace

AblateSidecar AblateSidecar::load(const std::filesystem::path& path, const std::uint32_t n_layers,
                                  const std::uint32_t hidden_size, const std::span<const std::uint32_t> layer_passes,
                                  const Use use) {
    if (!layer_passes.empty() && layer_passes.size() != n_layers) {
        throw std::logic_error("ablate-sidecar: one pass count a layer, or none");
    }
    std::error_code exists_error;
    if (!std::filesystem::is_regular_file(path, exists_error)) { fail("sidecar not found: " + path.string()); }
    std::unique_ptr<SafetensorsFile> file;
    try {
        file = std::make_unique<SafetensorsFile>(path);
    } catch (const std::exception& error) {
        // A sidecar.json is the old format (ablate-direction-v2): say how to get the one file this reads.
        const bool old = path.extension() == ".json";
        fail(std::string(error.what()) +
             (old ? " (an old-format sidecar.json: convert it to a .safetensors sidecar with the launcher's Convert, "
                    "on its Models page)"
                  : ""));
    }
    const auto& metadata = file->metadata();
    for (const auto& entry : metadata) {
        if (!known(kMetadataKeys, entry.first)) {
            fail("unknown metadata key '" + entry.first + "' in " + path.string());
        }
    }
    const auto format = metadata.find("format");
    const bool standalone = format != metadata.end() && format->second == "ablate-gate-v1";
    if (standalone && use != Use::GateOnly) { fail("a standalone gate requires --dynamic-lora"); }
    if (!standalone && (format == metadata.end() || format->second != kFormat)) {
        fail("unsupported format '" + (format == metadata.end() ? std::string("<missing>") : format->second) +
             "' in " + path.string() + ": expected " + std::string(kFormat) +
             " (a safetensors file whose metadata names it)");
    }
    for (const auto& entry : file->tensors()) {
        if (!known(kTensors, entry.first)) { fail("unknown tensor '" + entry.first + "' in " + path.string()); }
    }
    const auto config_text = metadata.find("config");
    if (config_text == metadata.end()) { fail("the metadata has no config"); }
    nlohmann::json cfg;
    try {
        cfg = nlohmann::json::parse(config_text->second);
    } catch (const std::exception& error) {
        fail("the metadata's config is not JSON: " + std::string(error.what()));
    }
    if (!cfg.is_object()) { fail("the metadata's config must hold a JSON object"); }
    for (const auto& entry : cfg.items()) {
        if (standalone) {
            if (entry.key() != "gate" && entry.key() != "gate_fit" && entry.key() != "artifact_id" &&
                entry.key() != "n_layers" && entry.key() != "position") {
                fail("unknown standalone gate key '" + entry.key() + "'");
            }
            continue;
        }
        if (!known(kKeys, entry.key())) { fail("unknown config key '" + entry.key() + "' in " + path.string()); }
    }

    AblateSidecar sidecar;
    sidecar.n_layers    = n_layers;
    sidecar.hidden_size = hidden_size;
    sidecar.passes.assign(n_layers, 1U);
    for (std::uint32_t l = 0; l < static_cast<std::uint32_t>(layer_passes.size()); ++l) {
        if (layer_passes[l] == 0) { throw std::logic_error("ablate-sidecar: a layer runs at least once"); }
        sidecar.passes[l] = layer_passes[l];
    }
    if (use == Use::GateOnly) {
        if (standalone) {
            if (!cfg.contains("n_layers") || !cfg.at("n_layers").is_number_unsigned() ||
                cfg.at("n_layers") != n_layers || required_string(cfg, "position") != "last_user_end" ||
                file->tensors().size() != 1) {
                fail("expected a matching layer count, last_user_end and only the gate tensor");
            }
        }
        if (standalone || cfg.contains("artifact_id")) { sidecar.artifact_id = required_string(cfg, "artifact_id"); }
        if (cfg.contains("gate_fit") && !cfg.at("gate_fit").is_object()) { fail("gate_fit must be an object"); }
        if (!cfg.contains("gate")) { fail("--ablation-gate needs a fitted gate"); }
        sidecar.gate = read_gate(cfg.at("gate"), *file, n_layers, hidden_size);
        return sidecar;
    }
    for (auto& table : sidecar.alpha) {
        table.resize(n_layers);
        for (std::uint32_t l = 0; l < n_layers; ++l) { table[l].assign(sidecar.passes[l], 0.0F); }
    }

    // --- alphas --------------------------------------------------------------------------------
    const bool has_shared = cfg.contains("alpha_per_layer");
    const bool has_attn   = cfg.contains("alpha_attn_per_layer");
    const bool has_mlp    = cfg.contains("alpha_mlp_per_layer");
    if (has_shared && (has_attn || has_mlp)) {
        fail("name a layer once: give alpha_per_layer alone, or the per-lane tables");
    }
    if (has_shared) {
        read_table(cfg.at("alpha_per_layer"), "alpha_per_layer", sidecar.passes,
                   sidecar.alpha[static_cast<std::size_t>(Lane::Attn)]);
        sidecar.alpha[static_cast<std::size_t>(Lane::Mlp)] = sidecar.alpha[static_cast<std::size_t>(Lane::Attn)];
    }
    if (has_attn) {
        read_table(cfg.at("alpha_attn_per_layer"), "alpha_attn_per_layer", sidecar.passes,
                   sidecar.alpha[static_cast<std::size_t>(Lane::Attn)]);
    }
    if (has_mlp) {
        read_table(cfg.at("alpha_mlp_per_layer"), "alpha_mlp_per_layer", sidecar.passes,
                   sidecar.alpha[static_cast<std::size_t>(Lane::Mlp)]);
    }

    // --- provenance: the engine logs it and does not interpret it, and still requires it ---------
    if (!cfg.contains("generation") || !cfg.at("generation").is_object()) {
        fail("a generation block must name where the direction came from (generation.source)");
    }
    const nlohmann::json& gen = cfg.at("generation");
    if (!gen.contains("source") || !gen.at("source").is_string() ||
        gen.at("source").get_ref<const std::string&>().empty()) {
        fail("generation.source must say what produced the direction (e.g. the seed corpus and the extraction "
             "that cut it)");
    }
    for (const char* key : {"seed", "notes"}) {
        if (gen.contains(key) && !gen.at(key).is_string()) { fail(std::string("generation.") + key + " must be a string"); }
    }
    std::string line = "source=" + gen.at("source").get<std::string>();
    if (gen.contains("seed")) { line += ", seed=" + gen.at("seed").get<std::string>(); }
    if (gen.contains("notes")) { line += ", " + gen.at("notes").get<std::string>(); }
    sidecar.generation = std::move(line);
    if (cfg.contains("artifact_id")) { sidecar.artifact_id = required_string(cfg, "artifact_id"); }

    // --- direction: per-lane stacks, or one shared row, or a per-layer stack (its shape says which) -----------
    const bool has_attn_dir = file->tensors().contains("direction_attn");
    const bool has_mlp_dir  = file->tensors().contains("direction_mlp");
    if (has_attn_dir != has_mlp_dir) {
        fail("give both 'direction_attn' and 'direction_mlp', or neither: a lane without its own stack reads 'direction'");
    }
    if (has_attn_dir) {
        // Each lane's stack is normalized against its own lane's cuts, as the shared stack is against either lane's.
        for (const Lane lane : {Lane::Attn, Lane::Mlp}) {
            const std::size_t li = static_cast<std::size_t>(lane);
            std::uint64_t rows   = 0;
            sidecar.d_lane_host[li] =
                read_rows(*file, lane == Lane::Attn ? "direction_attn" : "direction_mlp", hidden_size, {1U, n_layers}, rows);
            sidecar.per_layer_direction_lane[li] = rows != 1U;
            std::vector<bool> required(static_cast<std::size_t>(rows), false);
            for (std::uint32_t l = 0; l < n_layers; ++l) {
                if (sidecar.lane_cut(l, lane)) { required[sidecar.per_layer_direction_lane[li] ? l : 0U] = true; }
            }
            normalize_direction(static_cast<std::uint32_t>(rows), hidden_size, required, sidecar.d_lane_host[li]);
        }
    }
    if (file->tensors().contains("direction")) {
        std::uint64_t rows = 0;
        sidecar.d_host      = read_rows(*file, "direction", hidden_size, {1U, n_layers}, rows);
        sidecar.per_layer_direction = rows != 1U;
        std::vector<bool> required(static_cast<std::size_t>(rows), false);
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            if (sidecar.layer_cut(l)) { required[sidecar.per_layer_direction ? l : 0U] = true; }
        }
        normalize_direction(static_cast<std::uint32_t>(rows), hidden_size, required, sidecar.d_host);
    } else if (!has_attn_dir) {
        fail("the file has no tensor 'direction' (or a 'direction_attn' / 'direction_mlp' pair)");
    }

    // --- gate: its config object and its rows go together --------------------------------------
    if (cfg.contains("gate")) {
        sidecar.gate = read_gate(cfg.at("gate"), *file, n_layers, hidden_size);
    } else if (file->tensors().contains("gate")) {
        fail("tensor 'gate' without a gate in the config");
    }
    // The gate's fit record is the fitter's (its calibration scores); the engine does not read it.
    if (cfg.contains("gate_fit") && (!cfg.contains("gate") || !cfg.at("gate_fit").is_object())) {
        fail("gate_fit must be an object, beside a gate");
    }
    return sidecar;
}

bool AblateSidecar::lane_cut(const std::uint32_t layer, const Lane lane) const noexcept {
    const auto& a = alpha[static_cast<std::size_t>(lane >= Lane::kLanes ? Lane::Mlp : lane)];
    if (layer >= static_cast<std::uint32_t>(a.size())) { return false; }
    return std::any_of(a[layer].begin(), a[layer].end(), [](const float v) { return v != 0.0F; });
}

bool AblateSidecar::per_pass(const std::uint32_t layer, const Lane lane) const noexcept {
    const auto& a = alpha[static_cast<std::size_t>(lane >= Lane::kLanes ? Lane::Mlp : lane)];
    if (layer >= static_cast<std::uint32_t>(a.size()) || a[layer].empty()) { return false; }
    return std::any_of(a[layer].begin(), a[layer].end(), [&](const float v) { return v != a[layer].front(); });
}

std::uint32_t AblateSidecar::layers_cut(const Lane lane) const noexcept {
    std::uint32_t n = 0;
    for (std::uint32_t l = 0; l < n_layers; ++l) { n += lane_cut(l, lane) ? 1U : 0U; }
    return n;
}

} // namespace infernix::artifact
