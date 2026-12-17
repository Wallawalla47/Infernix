#include "launcher/sidecar_convert.h"

#include "launcher/sha256.h"

#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace infernix::launcher {
namespace {

constexpr std::string_view kOldFormat     = "ablate-direction-v2";
constexpr std::string_view kNewFormat     = "ablate-direction-v3";
constexpr const char* kCalibrationFile    = "gate-calibration.json";
constexpr std::uint64_t kMaxJsonBytes     = 1ull << 20;  // a sidecar.json is a few kB
constexpr std::uint64_t kMaxRowsBytes     = 256ull << 20; // a per-layer stack of a large model is a few MB
// The fields of an ablate-direction-v2 sidecar.json; those after the layout fields are carried into the new config.
constexpr std::array<std::string_view, 6> kLayoutKeys = {"format",         "direction_dtype", "direction_dim",
                                                          "direction_layout", "direction_file", "default_alpha"};
constexpr std::array<std::string_view, 6> kCarriedKeys = {"alpha_per_layer", "alpha_attn_per_layer",
                                                           "alpha_mlp_per_layer", "generation", "artifact_id", "gate"};
constexpr std::array<std::string_view, 5> kGateKeys = {"layers", "weights", "thresholds", "calibration",
                                                       "direction_file"};

[[noreturn]] void bad(const std::string& why) { throw std::invalid_argument(why); }

template <std::size_t N>
bool one_of(const std::array<std::string_view, N>& keys, std::string_view key) {
    for (const std::string_view k : keys) {
        if (k == key) { return true; }
    }
    return false;
}

std::uint64_t size_or_zero(const std::filesystem::path& path) {
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(path, error);
    return error ? 0 : static_cast<std::uint64_t>(size);
}

// A file the sidecar.json names: a plain name beside it, never a path that leaves its folder.
std::filesystem::path beside(const std::filesystem::path& json, const Json& name, const std::string& field) {
    if (!name.is_string()) { bad(field + " must be a file name"); }
    const std::string text = name.get<std::string>();
    if (text.empty() || text == "." || text == ".." || text.find_first_of("/\\:") != std::string::npos) {
        bad(field + " '" + text + "' is not a file name beside sidecar.json");
    }
    return json.parent_path() / utf8_path(text);
}

// A rows file's bytes: a whole number of `dim`-wide float32 rows.
std::string read_rows(const std::filesystem::path& path, std::uint64_t dim, const std::string& field) {
    const std::uint64_t size = size_or_zero(path);
    if (size == 0) { bad(field + " " + path_utf8(path.filename()) + " is missing or empty"); }
    if (size > kMaxRowsBytes) { bad(field + " " + path_utf8(path.filename()) + " is larger than a sidecar's rows"); }
    if (size % (dim * 4) != 0) {
        bad(field + " " + path_utf8(path.filename()) + " is " + std::to_string(size) +
            " bytes: not whole rows of " + std::to_string(dim) + " float32 values");
    }
    std::optional<std::string> bytes = read_file(path);
    if (!bytes || bytes->size() != size) { bad(field + " " + path_utf8(path.filename()) + " cannot be read"); }
    return std::move(*bytes);
}

Json read_json(const std::filesystem::path& path) {
    if (size_or_zero(path) > kMaxJsonBytes) { bad(path_utf8(path.filename()) + " is too large for a sidecar.json"); }
    const std::optional<std::string> text = read_file(path);
    if (!text) { bad(path_utf8(path.filename()) + " cannot be read"); }
    try {
        return Json::parse(*text);
    } catch (const Json::exception&) {
        bad(path_utf8(path.filename()) + " is not JSON");
    }
}

// The parts of an old sidecar: the new config, the direction's rows and the gate's.
struct OldParts {
    Json config;
    std::string direction;
    std::uint64_t rows = 0;
    std::uint64_t dim  = 0;
    std::string gate;
    std::vector<std::filesystem::path> files; // every old file, sidecar.json first
};

OldParts read_parts(const std::filesystem::path& json) {
    const Json old = read_json(json);
    if (!old.is_object() || json_or<std::string>(old, "format", "") != kOldFormat) {
        bad("not an " + std::string(kOldFormat) + " sidecar.json");
    }
    for (const auto& entry : old.items()) {
        if (!one_of(kLayoutKeys, entry.key()) && !one_of(kCarriedKeys, entry.key())) {
            bad("unknown field '" + entry.key() + "'");
        }
    }
    if (json_or<std::string>(old, "direction_dtype", "") != "float32") { bad("direction_dtype must be float32"); }
    if (old.contains("default_alpha") && (!old["default_alpha"].is_number() || old["default_alpha"].get<double>() != 0.0)) {
        bad("default_alpha must be 0");
    }
    OldParts parts;
    const Json& dim = old.value("direction_dim", Json{});
    if (!dim.is_number_unsigned() || dim.get<std::uint64_t>() == 0 || dim.get<std::uint64_t>() > (1u << 20)) {
        bad("direction_dim must be the model's hidden size");
    }
    parts.dim                 = dim.get<std::uint64_t>();
    const Json layout_value   = old.value("direction_layout", Json("shared"));
    if (!layout_value.is_string()) { bad("direction_layout must be shared or per_layer"); }
    const std::string layout  = layout_value.get<std::string>();
    if (layout != "shared" && layout != "per_layer") { bad("direction_layout must be shared or per_layer"); }
    const std::filesystem::path direction_file = beside(json, old.value("direction_file", Json{}), "direction_file");
    parts.direction = read_rows(direction_file, parts.dim, "the direction file");
    parts.rows      = parts.direction.size() / (parts.dim * 4);
    if (layout == "shared" && parts.rows != 1) {
        bad("a shared direction is one row: " + path_utf8(direction_file.filename()) + " holds " +
            std::to_string(parts.rows));
    }
    parts.files = {json, direction_file};
    parts.config = Json::object();
    for (const std::string_view key : kCarriedKeys) {
        if (old.contains(key)) { parts.config[std::string(key)] = old[std::string(key)]; }
    }
    // What the engine's reader (src/artifact/ablate_sidecar.cpp) requires of the config, so that a file this makes is
    // one --ablate loads: the provenance, and one table form (the shared alphas, or the per-lane ones).
    {
        const Json generation = parts.config.value("generation", Json{});
        if (!generation.is_object() || json_or<std::string>(generation, "source", "").empty()) {
            bad("generation.source must say what produced the direction (the engine refuses a sidecar without it)");
        }
        if (parts.config.contains("alpha_per_layer") &&
            (parts.config.contains("alpha_attn_per_layer") || parts.config.contains("alpha_mlp_per_layer"))) {
            bad("name a layer once: alpha_per_layer alone, or the per-lane tables (the engine refuses both)");
        }
    }
    if (parts.config.contains("gate")) {
        Json& gate = parts.config["gate"];
        if (!gate.is_object()) { bad("gate must be an object"); }
        for (const auto& entry : gate.items()) {
            if (!one_of(kGateKeys, entry.key())) { bad("unknown field 'gate." + entry.key() + "'"); }
        }
        const std::filesystem::path rows_file = beside(json, gate.value("direction_file", Json{}), "gate.direction_file");
        parts.gate = read_rows(rows_file, parts.dim, "the gate's rows file");
        const Json& layers = gate.value("layers", Json{});
        if (!layers.is_array() || parts.gate.size() != layers.size() * parts.dim * 4) {
            bad("the gate's rows file " + path_utf8(rows_file.filename()) + " is not one row for each gate layer");
        }
        gate.erase("direction_file");
        parts.files.push_back(rows_file);
        const std::filesystem::path calibration = json.parent_path() / kCalibrationFile;
        if (size_or_zero(calibration) != 0) {
            const Json fit = read_json(calibration);
            if (!fit.is_object()) { bad(std::string(kCalibrationFile) + " is not a JSON object"); }
            parts.config["gate_fit"] = fit;
            parts.files.push_back(calibration);
        }
    }
    return parts;
}

void put_le64(std::string& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) { out.push_back(static_cast<char>((value >> (8 * i)) & 0xFF)); }
}

// The safetensors bytes: the metadata (format, config), the direction's data, then the gate's.
std::string encode(const OldParts& parts) {
    Json header = {{"__metadata__", {{"format", std::string(kNewFormat)}, {"config", parts.config.dump()}}},
                   {"direction",
                    {{"dtype", "F32"},
                     {"shape", {parts.rows, parts.dim}},
                     {"data_offsets", {0, parts.direction.size()}}}}};
    if (!parts.gate.empty()) {
        header["gate"] = {{"dtype", "F32"},
                          {"shape", {parts.gate.size() / (parts.dim * 4), parts.dim}},
                          {"data_offsets", {parts.direction.size(), parts.direction.size() + parts.gate.size()}}};
    }
    std::string text = header.dump();
    text.append((8 - text.size() % 8) % 8, ' ');
    std::string out;
    put_le64(out, text.size());
    out += text;
    out += parts.direction;
    out += parts.gate;
    return out;
}

bool cuts(const Json& config) {
    for (const char* table : {"alpha_per_layer", "alpha_attn_per_layer", "alpha_mlp_per_layer"}) {
        if (!config.contains(table) || !config[table].is_object()) { continue; }
        for (const auto& entry : config[table].items()) {
            const Json& v = entry.value();
            if (v.is_number() && v.get<double>() > 0.0) { return true; }
            if (v.is_array()) {
                for (const Json& a : v) {
                    if (a.is_number() && a.get<double>() > 0.0) { return true; }
                }
            }
        }
    }
    return false;
}

// Whether `folder` lies in a tools/ablate run folder (a run.json of its schema at most three levels up).
bool in_ablate_run(const std::filesystem::path& folder) {
    std::filesystem::path dir = folder;
    for (int level = 0; level < 4 && !dir.empty(); ++level, dir = dir.parent_path()) {
        const std::filesystem::path run = dir / "run.json";
        if (size_or_zero(run) == 0 || size_or_zero(run) > kMaxJsonBytes) { continue; }
        const std::optional<std::string> text = read_file(run);
        if (!text) { continue; }
        const Json json = Json::parse(*text, nullptr, false);
        if (json.is_object() && json.value("schema", std::string{}).starts_with("infernix-ablate-run-")) { return true; }
        if (dir == dir.parent_path()) { break; }
    }
    return false;
}

} // namespace

std::filesystem::path old_sidecar_target(const std::filesystem::path& json) {
    const std::filesystem::path folder = json.parent_path();
    if (in_ablate_run(folder)) { return folder / "sidecar.safetensors"; }
    std::filesystem::path name = folder.filename();
    name += ".safetensors";
    return folder / name;
}

std::optional<OldSidecar> read_old_sidecar(const std::filesystem::path& json) {
    const std::uint64_t size = size_or_zero(json);
    if (size == 0 || size > kMaxJsonBytes) { return std::nullopt; }
    const std::optional<std::string> text = read_file(json);
    if (!text || text->find(kOldFormat) == std::string::npos) { return std::nullopt; } // not one: skip the parse
    const Json old = Json::parse(*text, nullptr, false);
    if (!old.is_object() || json_or<std::string>(old, "format", "") != kOldFormat || !cuts(old)) { return std::nullopt; }
    OldSidecar sidecar;
    sidecar.key    = sha256_hex(path_utf8(json)).substr(0, 32);
    sidecar.name   = path_utf8(json.parent_path().filename());
    sidecar.path   = json;
    sidecar.target = old_sidecar_target(json);
    try {
        const OldParts parts = read_parts(json);
        for (const std::filesystem::path& file : parts.files) { sidecar.bytes += size_or_zero(file); }
        std::error_code error;
        if (std::filesystem::exists(sidecar.target, error)) {
            sidecar.problem = path_utf8(sidecar.target.filename()) + " is already in its folder";
        }
    } catch (const std::exception& error) { // a wrong-typed field is a problem of this file, not of the scan
        sidecar.bytes   = size;
        sidecar.problem = error.what();
    }
    return sidecar;
}

std::string encode_old_sidecar(const std::filesystem::path& json) { return encode(read_parts(json)); }

SidecarConversion convert_old_sidecar(const std::filesystem::path& json) {
    const OldParts parts = read_parts(json);
    SidecarConversion out;
    out.target  = old_sidecar_target(json);
    out.kept_as = json.parent_path() / kConvertedOldSidecar;
    std::error_code error;
    if (std::filesystem::exists(out.target, error)) {
        bad(path_utf8(out.target.filename()) + " is already in " + path_utf8(json.parent_path()));
    }
    if (std::filesystem::exists(out.kept_as, error)) {
        bad(std::string(kConvertedOldSidecar) + " is already in " + path_utf8(json.parent_path()));
    }
    const std::string bytes = encode(parts);
    write_file_atomic(out.target, bytes);
    // Read back: every byte as encoded, the tensors' bytes the old files' and the config the old fields.
    const std::optional<std::string> back = read_file(out.target);
    bool same = back && *back == bytes && back->size() >= 8;
    if (same) {
        std::uint64_t n = 0;
        for (int i = 0; i < 8; ++i) { n |= static_cast<std::uint64_t>(static_cast<unsigned char>((*back)[i])) << (8 * i); }
        try {
            const Json header = Json::parse(back->substr(8, n));
            const Json& meta  = header.at("__metadata__");
            same = meta.at("format").get<std::string>() == kNewFormat &&
                   Json::parse(meta.at("config").get<std::string>()) == parts.config &&
                   back->size() == 8 + n + parts.direction.size() + parts.gate.size() &&
                   back->compare(8 + n, parts.direction.size(), parts.direction) == 0 &&
                   back->compare(8 + n + parts.direction.size(), std::string::npos, parts.gate) == 0;
        } catch (const Json::exception&) {
            same = false;
        }
    }
    if (!same) {
        std::filesystem::remove(out.target, error);
        bad("the converted file did not read back as written; nothing was changed");
    }
    std::filesystem::rename(json, out.kept_as, error);
    if (error) {
        std::error_code ignored;
        std::filesystem::remove(out.target, ignored);
        bad("cannot rename sidecar.json to " + std::string(kConvertedOldSidecar) + ": " + error_text(error));
    }
    out.kept.assign(parts.files.begin() + 1, parts.files.end());
    return out;
}

} // namespace infernix::launcher
