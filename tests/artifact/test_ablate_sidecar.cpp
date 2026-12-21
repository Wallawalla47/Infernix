// The ablation sidecar reader (artifact::AblateSidecar, docs/ablate.md), host only: the single-file format (a
// safetensors file whose metadata holds the format and the config, with the direction and the gate's rows as tensors),
// the two lane tables, the per-layer direction stack, the provenance requirement, and every way a sidecar can be wrong.
// A model's device copy (the bindings at load) is not exercised here; the engine boot covers it.
// Every case prints a verdict line.

#include "artifact/ablate_sidecar.h"
#include "safetensors_writer.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {

using infernix::artifact::AblateSidecar;
using infernix::test::safetensors_writer::TensorSpec;
using Json = nlohmann::json;

constexpr std::uint32_t kLayers = 4;
constexpr std::uint32_t kH      = 8;
constexpr const char* kFormat   = "ablate-direction-v3";

int failures = 0;
int checks   = 0;

void check(const bool ok, const std::string& what) {
    ++checks;
    if (!ok) { ++failures; }
    std::printf("  %-4s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// The direction tensor: row r is (axis r % H = 1.0, axis r+1 = 0.5), not unit yet (the loader normalizes it);
// `degenerate_row0` leaves row 0 zero (legal only on an uncut layer).
TensorSpec direction(const std::uint32_t rows, const bool degenerate_row0 = false) {
    std::vector<float> v(static_cast<std::size_t>(rows) * kH, 0.0F);
    for (std::uint32_t r = 0; r < rows; ++r) {
        float* row = v.data() + static_cast<std::size_t>(r) * kH;
        if (degenerate_row0 && r == 0) { continue; }
        row[r % kH]       = 1.0F;
        row[(r + 1) % kH] = 0.5F;
    }
    return {"direction", "F32", {rows, kH}, v};
}

// The gate's rows: `floats` values in rows of kH, each row unit length as written (0.6, -0.8), the last scaled by
// `scale`.
TensorSpec gate_rows(const float scale = 1.0F, const std::size_t floats = 2 * kH) {
    std::vector<float> v(floats, 0.0F);
    for (std::size_t r = 0; r * kH < floats; ++r) {
        const float k = (r + 1) * kH >= floats ? scale : 1.0F;
        v[r * kH + r % kH] = 0.6F * k;
        if (r * kH + (r + 1) % kH < floats) { v[r * kH + (r + 1) % kH] = -0.8F * k; }
    }
    return {"gate", "F32", {floats / kH, kH}, v};
}

// Writes <dir>/sidecar.safetensors: metadata {"format": kFormat, "config": `config`} and `tensors`; `edit` may alter
// the header before it is written.
void write_sidecar(const std::filesystem::path& dir, const std::string& config, const std::vector<TensorSpec>& tensors,
                   const std::function<void(Json&)>& edit = {}) {
    infernix::test::safetensors_writer::write(dir / "sidecar.safetensors", tensors, [&](Json& header) {
        header["__metadata__"] = {{"format", kFormat}, {"config", config}};
        if (edit) { edit(header); }
    });
}

// Returns the loader's exception text, or "" when it accepted the sidecar. `passes` is each layer's pass count on a
// looped model (empty: every layer runs once).
std::string try_load(const std::filesystem::path& dir, AblateSidecar& out, const std::vector<std::uint32_t>& passes = {}) {
    try {
        out = AblateSidecar::load(dir / "sidecar.safetensors", kLayers, kH, passes);
        return {};
    } catch (const std::exception& error) {
        return error.what();
    }
}

// A looped model of kLayers layers: layers 1 and 2 run three times, 0 and 3 once.
const std::vector<std::uint32_t> kLooped = {1, 3, 3, 1};

bool threw(const std::string& message, const std::string& want, const std::string& label) {
    const bool ok = message.find(want) != std::string::npos;
    check(ok, label + (ok ? "" : "  [got: " + message + "]"));
    if (!ok && message.empty()) { check(false, label + " (it loaded anyway)"); }
    return ok;
}

struct Scratch {
    std::filesystem::path dir;
    explicit Scratch(const std::string& tag) : dir(std::filesystem::temp_directory_path() / ("ablate-v3-" + tag)) {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
    }
    ~Scratch() { std::filesystem::remove_all(dir); }
};

// A valid cut: one shared row, layer 1's attention lane.
const std::string kCut = R"({"generation":{"source":"test"},"alpha_attn_per_layer":{"1":1.0}})";

}  // namespace

int main() {
    AblateSidecar s;

    // --- one table for both lanes --------------------------------------------------------------
    std::printf("alpha_per_layer\n");
    {
        Scratch t("both");
        write_sidecar(t.dir, R"({"generation":{"source":"test","notes":"one table"},"alpha_per_layer":{"1":1.955,"2":1.955}})",
                      {direction(1)});
        const std::string err = try_load(t.dir, s);
        check(err.empty(), "a single table loads" + (err.empty() ? "" : "  [got: " + err + "]"));
        check(!s.per_layer_direction, "a [1, H] direction is shared");
        check(s.alpha_for(1, AblateSidecar::Lane::Attn) == 1.955F, "it cuts the attention lane");
        check(s.alpha_for(1, AblateSidecar::Lane::Mlp) == 1.955F, "and the MLP lane with the same alpha");
        check(s.alpha_for(0, AblateSidecar::Lane::Attn) == 0.0F, "an unlisted layer stays cut-free");
        check(s.artifact_id.empty(), "a sidecar naming no artifact has an empty artifact_id");
        check(s.generation == "source=test, one table", "the provenance line names source and notes");
        double norm = 0.0;
        for (const float v : s.d_host) { norm += static_cast<double>(v) * v; }
        check(std::fabs(norm - 1.0) < 1e-6, "the direction is normalized on load");
    }
    {
        Scratch t("artifact");
        write_sidecar(t.dir, R"({"artifact_id":"abc123","generation":{"source":"test"},"alpha_mlp_per_layer":{"3":1.0}})",
                      {direction(1)});
        const std::string err = try_load(t.dir, s);
        check(err.empty() && s.artifact_id == "abc123",
              "artifact_id names the artifact the direction was fitted on" + (err.empty() ? "" : "  [got: " + err + "]"));
    }

    // --- the two lanes decide independently ---------------------------------------------------
    std::printf("\nper-lane alphas\n");
    {
        Scratch t("lanes");
        write_sidecar(t.dir, R"({"generation":{"source":"test: refuse/comply pairs, own model"},
                                 "alpha_attn_per_layer":{"1":2.0,"2":2.0,"3":0.0},"alpha_mlp_per_layer":{"2":1.0}})",
                      {direction(1)});
        const std::string err = try_load(t.dir, s);
        check(err.empty(), "per-lane tables load" + (err.empty() ? "" : "  [got: " + err + "]"));
        check(s.alpha_for(1, AblateSidecar::Lane::Attn) == 2.0F, "layer 1: attention cut");
        check(s.alpha_for(1, AblateSidecar::Lane::Mlp) == 0.0F, "layer 1: MLP untouched");
        check(s.alpha_for(2, AblateSidecar::Lane::Attn) == 2.0F, "layer 2: attention cut");
        check(s.alpha_for(2, AblateSidecar::Lane::Mlp) == 1.0F, "layer 2: both lanes, different strengths");
        check(!s.layer_cut(0), "layer 0: not cut at all");
        check(s.layer_cut(1), "layer 1: cut on one lane is enough to count");
        check(!s.layer_cut(3), "an explicit 0.0 is not a cut, so the lane stays fused");
    }

    // --- a direction stack, one row per layer ---------------------------------------------------
    std::printf("\nper-layer direction stack\n");
    {
        Scratch t("stack");
        write_sidecar(t.dir, R"({"generation":{"source":"test: per-layer extraction"},"alpha_attn_per_layer":{"0":1.0}})",
                      {direction(kLayers)});
        const std::string err = try_load(t.dir, s);
        check(err.empty(), "stack loads" + (err.empty() ? "" : "  [got: " + err + "]"));
        check(s.per_layer_direction, "a [layers, H] direction is per layer");
        check(s.d_host.size() == kLayers * kH, "stack holds one row per layer");
        bool each_unit = true;
        for (std::uint32_t r = 0; r < kLayers; ++r) {
            double n = 0.0;
            for (std::uint32_t h = 0; h < kH; ++h) {
                const float v = s.d_host[static_cast<std::size_t>(r) * kH + h];
                n += static_cast<double>(v) * v;
            }
            if (std::fabs(n - 1.0) > 1e-6) { each_unit = false; }
        }
        check(each_unit, "every row normalized on its own");
        check(s.host_d(2) == s.host_d(0) + 2 * kH, "row 2 sits two rows in (host view of the same walk)");
        // Row r is (axis r = 1.0, axis r+1 = 0.5), so after normalization its leading component is 1/sqrt(1.25) on its
        // own axis and 0 on the next row's: a shifted single vector would put row 0's column 1 at 0.447, not 0.894.
        const float lead = 1.0F / std::sqrt(1.25F);
        check(std::fabs(s.host_d(0)[0] - lead) < 1e-6F && std::fabs(s.host_d(0)[1] - 0.5F * lead) < 1e-6F,
              "row 0 normalized to its own axis pair");
        check(s.host_d(1)[0] == 0.0F && std::fabs(s.host_d(1)[1] - lead) < 1e-6F,
              "row 1 points on its own axes, so the stack is rows and not one shifted vector");
    }

    // --- the ways it must refuse -------------------------------------------------------------
    std::printf("\nfail-loud contract\n");
    {
        Scratch t("stack-zero");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_attn_per_layer":{"0":1.0}})",
                      {direction(kLayers, /*degenerate_row0=*/true)});
        threw(try_load(t.dir, s), "degenerate", "a cut layer whose row is zero fails the boot");
    }
    {
        // The trap in a shared direction: row 0 is the only row, and "this layer is uncut" means nothing when one vector
        // serves all four. A zeroed row must still fail.
        Scratch t("shared-zero");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_attn_per_layer":{"2":1.0}})",
                      {direction(1, /*degenerate_row0=*/true)});
        threw(try_load(t.dir, s), "degenerate", "a degenerate SHARED direction fails even when layer 0 is uncut");
    }
    {
        Scratch t("stack-unused-zero");
        write_sidecar(t.dir, kCut, {direction(kLayers, /*degenerate_row0=*/true)});
        const std::string err = try_load(t.dir, s);
        check(err.empty(), "an uncut layer may carry a placeholder row" + (err.empty() ? "" : "  [got: " + err + "]"));
    }
    {
        Scratch t("provenance");
        write_sidecar(t.dir, R"({"alpha_attn_per_layer":{"1":1.0}})", {direction(1)});
        threw(try_load(t.dir, s), "generation", "a sidecar with no provenance is refused");
    }
    {
        Scratch t("empty-source");
        write_sidecar(t.dir, R"({"generation":{"notes":"no source named"},"alpha_attn_per_layer":{"1":1.0}})",
                      {direction(1)});
        threw(try_load(t.dir, s), "source", "an empty generation.source is refused");
    }
    {
        Scratch t("double");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_per_layer":{"1":1.0},"alpha_attn_per_layer":{"1":3.0}})",
                      {direction(1)});
        threw(try_load(t.dir, s), "name a layer once", "a layer named in two tables is refused, not merged");
    }
    for (const char* format : {"ablate-direction-v2", "ablate-direction-v4", "pt"}) {
        Scratch t("format");
        write_sidecar(t.dir, kCut, {direction(1)}, [&](Json& h) { h["__metadata__"]["format"] = format; });
        threw(try_load(t.dir, s), "unsupported format",
              std::string("another format (") + format + ") is refused, never guessed at");
    }
    {
        Scratch t("format-missing");
        write_sidecar(t.dir, kCut, {direction(1)}, [](Json& h) { h["__metadata__"].erase("format"); });
        threw(try_load(t.dir, s), "unsupported format '<missing>'", "a file whose metadata names no format is refused");
    }
    {
        // A v2 sidecar.json given to --ablate: not a safetensors file.
        Scratch t("json");
        std::ofstream(t.dir / "sidecar.safetensors") << R"({"format":"ablate-direction-v2"})";
        threw(try_load(t.dir, s), "not a safetensors file", "a file that is not safetensors is refused as such");
        std::filesystem::copy_file(t.dir / "sidecar.safetensors", t.dir / "sidecar.json");
        std::string err;
        try {
            (void)AblateSidecar::load(t.dir / "sidecar.json", kLayers, kH, {});
        } catch (const std::exception& error) { err = error.what(); }
        threw(err, "launcher's Convert", "an old sidecar.json is refused, naming the launcher's converter");
    }
    {
        Scratch t("missing");
        threw(try_load(t.dir, s), "not found", "a missing sidecar fails the boot, never a silent no-op");
    }
    {
        // A misspelt lane table would otherwise load as a sidecar that leaves that lane uncut.
        Scratch t("unknown-key");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_attn_per_layer":{"1":1.0},"alpha_mpl_per_layer":{"1":1.0}})",
                      {direction(1)});
        threw(try_load(t.dir, s), "unknown config key 'alpha_mpl_per_layer'", "an unknown config key is refused by name");
    }
    {
        // v2's fields are not v3's: its files' layout keys (and default_alpha) are refused by name.
        Scratch t("v2-key");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"default_alpha":0,"alpha_attn_per_layer":{"1":1.0}})",
                      {direction(1)});
        threw(try_load(t.dir, s), "unknown config key 'default_alpha'", "a v2 field in the config is refused by name");
    }
    {
        Scratch t("unknown-metadata");
        write_sidecar(t.dir, kCut, {direction(1)}, [](Json& h) { h["__metadata__"]["alpha_attn_per_layer"] = "{}"; });
        threw(try_load(t.dir, s), "unknown metadata key 'alpha_attn_per_layer'",
              "a metadata key besides format and config is refused by name (a table there would not be read)");
    }
    {
        Scratch t("no-config");
        write_sidecar(t.dir, kCut, {direction(1)}, [](Json& h) { h["__metadata__"].erase("config"); });
        threw(try_load(t.dir, s), "no config", "a sidecar without its config is refused");
    }
    {
        Scratch t("config-text");
        write_sidecar(t.dir, "{\"generation\":", {direction(1)});
        threw(try_load(t.dir, s), "not JSON", "a config that is not JSON is refused");
        write_sidecar(t.dir, "[1,2]", {direction(1)});
        threw(try_load(t.dir, s), "JSON object", "a config that is not an object is refused");
    }
    {
        Scratch t("unknown-tensor");
        write_sidecar(t.dir, kCut, {direction(1), TensorSpec{"directoin", "F32", {1, kH}, std::vector<float>(kH, 1.0F)}});
        threw(try_load(t.dir, s), "unknown tensor 'directoin'", "an unknown tensor is refused by name");
    }
    {
        Scratch t("no-direction");
        write_sidecar(t.dir, kCut, {});
        threw(try_load(t.dir, s), "no tensor 'direction'", "a sidecar with no direction is refused");
    }
    {
        // The rows are used as F32: a half-precision direction is refused, not widened behind the fit.
        Scratch t("dtype");
        TensorSpec half = direction(1);
        half.dtype      = "BF16";
        write_sidecar(t.dir, kCut, {half});
        threw(try_load(t.dir, s), "F32 is required", "a direction that is not F32 is refused");
    }
    for (const auto& [shape, label] : std::vector<std::pair<std::vector<std::uint64_t>, std::string>>{
             {{1, 2 * kH}, "a direction for another model's width"},
             {{2, kH}, "a stack of neither one row nor one a layer"},
             {{kH}, "a one-dimensional direction"}}) {
        Scratch t("shape");
        std::uint64_t count = 1;
        for (const std::uint64_t extent : shape) { count *= extent; }
        write_sidecar(t.dir, kCut, {TensorSpec{"direction", "F32", shape, std::vector<float>(count, 0.5F)}});
        threw(try_load(t.dir, s), "has shape", label + " is refused");
    }
    {
        Scratch t("notes-type");
        write_sidecar(t.dir, R"({"generation":{"source":"test","notes":7},"alpha_attn_per_layer":{"1":1.0}})", {direction(1)});
        threw(try_load(t.dir, s), "generation.notes", "provenance notes that are not text are refused");
    }
    {
        Scratch t("alpha-range");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_attn_per_layer":{"1":5.0}})", {direction(1)});
        threw(try_load(t.dir, s), "outside", "alpha above the ceiling is refused");
    }
    {
        Scratch t("alpha-neg");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_attn_per_layer":{"1":-0.5}})", {direction(1)});
        threw(try_load(t.dir, s), "outside", "a negative alpha is refused (it would add the direction back)");
    }
    {
        Scratch t("layer-key");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_attn_per_layer":{"99":1.0}})", {direction(1)});
        threw(try_load(t.dir, s), "outside 0..3", "a layer key past the model is refused");
    }

    // --- per-pass alphas on a model that runs layers more than once ------------------------------
    std::printf("\nper-pass alphas (layers 1 and 2 run three times)\n");
    using Lane = AblateSidecar::Lane;
    {
        Scratch t("passes");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_attn_per_layer":{"0":0.5,"1":1.25},
                                 "alpha_mlp_per_layer":{"1":[0.0,0.25,1.5],"2":[0,0,0],"3":2.0}})",
                      {direction(1)});
        const std::string err = try_load(t.dir, s, kLooped);
        check(err.empty(), "lists of one alpha a pass load on looped layers" + (err.empty() ? "" : "  [got: " + err + "]"));
        check(s.passes == kLooped, "the sidecar keeps each layer's pass count");
        check(s.alpha_for(1, Lane::Attn, 0) == 1.25F && s.alpha_for(1, Lane::Attn, 1) == 1.25F &&
                  s.alpha_for(1, Lane::Attn, 2) == 1.25F,
              "a number on a looped layer cuts every pass with it");
        check(!s.per_pass(1, Lane::Attn), "and is not per pass");
        check(s.alpha_for(1, Lane::Mlp, 0) == 0.0F && s.alpha_for(1, Lane::Mlp, 1) == 0.25F &&
                  s.alpha_for(1, Lane::Mlp, 2) == 1.5F,
              "a list gives each pass its own alpha, in pass order");
        check(s.per_pass(1, Lane::Mlp) && s.lane_cut(1, Lane::Mlp), "a list whose first pass is 0 still cuts the layer");
        check(!s.lane_cut(2, Lane::Mlp) && !s.layer_cut(2), "an all-zero list leaves the layer uncut");
        check(s.layers_cut(Lane::Mlp) == 2 && s.layers_cut(Lane::Attn) == 2, "layers_cut counts a layer cut on any pass");
        check(s.alpha_for(3, Lane::Mlp, 0) == 2.0F && s.alpha_for(3, Lane::Mlp, 1) == 0.0F,
              "a layer run once has one pass");
    }
    {
        Scratch t("passes-shared");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_per_layer":{"2":[1.0,0.0,0.5]}})", {direction(1)});
        const std::string err = try_load(t.dir, s, kLooped);
        check(err.empty() && s.alpha_for(2, Lane::Attn, 2) == 0.5F && s.alpha_for(2, Lane::Mlp, 2) == 0.5F &&
                  s.alpha_for(2, Lane::Mlp, 1) == 0.0F,
              "alpha_per_layer takes a list for both lanes" + (err.empty() ? "" : "  [got: " + err + "]"));
    }
    {
        // Row 1 is the per-layer stack's degenerate row; layer 1's mlp lane cuts its last pass only.
        Scratch t("passes-row");
        std::vector<float> rows(static_cast<std::size_t>(kLayers) * kH, 0.0F);
        for (std::uint32_t r = 0; r < kLayers; ++r) {
            if (r != 1) { rows[static_cast<std::size_t>(r) * kH + r] = 1.0F; }
        }
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"1":[0,0,1.0]}})",
                      {TensorSpec{"direction", "F32", {kLayers, kH}, rows}});
        threw(try_load(t.dir, s, kLooped), "degenerate",
              "a layer cut on one pass only reads its row: a degenerate row is refused, not served uncut");
    }
    {
        Scratch t("passes-once");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"3":[1.0]}})", {direction(1)});
        threw(try_load(t.dir, s, kLooped), "runs once", "a list on a layer the model runs once is refused");
        threw(try_load(t.dir, s), "runs once", "a list on a model without a loop is refused");
    }
    {
        Scratch t("passes-length");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"1":[1.0,1.0]}})", {direction(1)});
        threw(try_load(t.dir, s, kLooped), "runs 3 times", "a list of the wrong length is refused");
    }
    {
        Scratch t("passes-range");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"1":[1.0,-0.5,1.0]}})",
                      {direction(1)});
        threw(try_load(t.dir, s, kLooped), "pass 2", "a list's out-of-range alpha is refused by its pass");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"1":[1.0,"x",1.0]}})",
                      {direction(1)});
        threw(try_load(t.dir, s, kLooped), "not a number", "a list's non-number is refused");
    }

    // --- the refusal gate (--dynamic-ablation) -------------------------------------------------
    std::printf("\ngate\n");
    const auto gated = [](const std::string& gate, const std::string& extra = "") {
        return R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"1":1.0},"gate":)" + gate + extra + "}";
    };
    const std::string kGate = R"({"layers":[1,3],"weights":[0.25,0.5],"thresholds":{"off":0.42,"on":0.49},
                                  "calibration":"4th-lowest of 87 harmful prompts a form"})";
    {
        Scratch t("gate-only");
        const auto path = t.dir / "sidecar.safetensors";
        const auto read = [&] { return AblateSidecar::load(path, kLayers, kH, {}, AblateSidecar::Use::GateOnly); };
        write_sidecar(t.dir, gated(kGate), {direction(1), gate_rows()});
        const auto from_cut = read();
        check(from_cut.gate && from_cut.d_host.empty() && !from_cut.layer_cut(1), "gate selection ignores cut");
        Json config = {{"gate", Json::parse(kGate)}, {"n_layers", kLayers}, {"position", "last_user_end"},
                       {"artifact_id", "0123456789abcdef0123456789abcdef"}};
        const auto write = [&] {
            write_sidecar(t.dir, config.dump(), {gate_rows()}, [](Json& h) {
                h["__metadata__"]["format"] = "ablate-gate-v1";
            });
        };
        write();
        const auto only = read();
        check(only.gate && from_cut.gate && only.gate->direction == from_cut.gate->direction &&
                  only.gate->threshold(true) == 0.49 && only.d_host.empty(), "standalone gate keeps fitted values");
        const auto rejected = [](auto run) {
            try { run(); } catch (const std::runtime_error&) { return true; }
            return false;
        };
        check(rejected([&] { (void)AblateSidecar::load(path, kLayers, kH); }), "a gate cannot act as a cut");
        config["n_layers"] = kLayers + 1;
        write();
        check(rejected(read), "standalone gate checks depth");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"1":1.0}})", {direction(1)});
        check(rejected(read), "an ungated cut cannot select a LoRA");
    }
    {
        Scratch t("gate");
        write_sidecar(t.dir, gated(kGate, R"(,"gate_fit":{"scores":{"off":[0.5,0.6]},"rank":4})"),
                      {direction(1), gate_rows()});
        const std::string err = try_load(t.dir, s);
        check(err.empty() && s.gate.has_value(), "a gate (with its fit record) loads" + (err.empty() ? "" : "  [got: " + err + "]"));
        if (s.gate) {
            check(s.gate->layers == std::vector<std::uint32_t>{1, 3} && s.gate->weights == std::vector<double>{0.25, 0.5},
                  "its layers and weights as written");
            check(s.gate->threshold(false) == 0.42 && s.gate->threshold(true) == 0.49,
                  "its thresholds by form (thinking off, on)");
            check(s.gate->direction.size() == 2 * kH && s.gate->direction[0] == 0.6F && s.gate->direction[1] == -0.8F &&
                      s.gate->direction[kH + 1] == 0.6F,
                  "its rows as stored (never renormalized: the fitter's scores are the engine's)");
            check(s.gate->calibration == "4th-lowest of 87 harmful prompts a form", "its calibration note");
        }
    }
    {
        Scratch t("no-gate");
        write_sidecar(t.dir, R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"1":1.0}})", {direction(1)});
        const std::string err = try_load(t.dir, s);
        check(err.empty() && !s.gate.has_value(), "a sidecar without a gate has none");
    }
    struct GateRefusal {
        const char* tag;
        std::string config;
        std::vector<TensorSpec> tensors;
        const char* want;
        const char* label;
    };
    const std::string rest = R"(,"weights":[1,1],"thresholds":{"off":1,"on":2},"calibration":"c"})";
    const std::vector<TensorSpec> both = {direction(1), gate_rows()};
    for (const GateRefusal& r : std::vector<GateRefusal>{
             {"gate-layer", gated(R"({"layers":[1,4])" + rest), both, "gate.layers", "a gate layer past the model is refused"},
             {"gate-layer-neg", gated(R"({"layers":[-1,1])" + rest), both, "gate.layers", "a negative gate layer is refused"},
             {"gate-layer-order", gated(R"({"layers":[2,1])" + rest), both, "gate.layers",
              "gate layers out of order (or repeated) are refused"},
             {"gate-weights", gated(R"({"layers":[1,2],"weights":[1],"thresholds":{"off":1,"on":2},"calibration":"c"})"), both,
              "gate.weights", "a gate with a weight missing is refused"},
             {"gate-threshold", gated(R"({"layers":[1,2],"weights":[1,1],"thresholds":{"off":1},"calibration":"c"})"), both,
              "gate.thresholds", "a gate without a threshold for each form is refused"},
             {"gate-calibration", gated(R"({"layers":[1,2],"weights":[1,1],"thresholds":{"off":1,"on":2}})"), both,
              "gate.calibration", "a gate that does not say how its thresholds were chosen is refused"},
             {"gate-key", gated(R"({"layers":[1,2],"weights":[1,1],"thresholds":{"off":1,"on":2},"calibration":"c","tau":2})"),
              both, "unknown key 'gate.tau'", "an unknown gate key is refused by name"},
             {"gate-v2-file", gated(R"({"layers":[1,2],"direction_file":"gate.f32.bin")" + rest), both,
              "unknown key 'gate.direction_file'", "v2's gate row file is refused: the rows are the tensor"},
             {"gate-missing", gated(R"({"layers":[1,2])" + rest), {direction(1)}, "no tensor 'gate'",
              "a gate without its rows is refused"},
             {"gate-size", gated(R"({"layers":[1,2])" + rest), {direction(1), gate_rows(1.0F, 3 * kH)}, "has shape",
              "gate rows of another count than one a layer are refused"},
             {"gate-unit", gated(R"({"layers":[1,2])" + rest), {direction(1), gate_rows(1.001F)}, "unit length",
              "a gate row that is not unit length is refused (not normalized behind the fit)"},
             {"gate-type", gated("3"), both, "gate must be an object", "a gate that is not an object is refused"},
             {"gate-orphan-rows", R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"1":1.0}})", both,
              "without a gate", "gate rows without a gate in the config are refused"},
             {"gate-fit-alone", R"({"generation":{"source":"test"},"alpha_mlp_per_layer":{"1":1.0},"gate_fit":{}})",
              {direction(1)}, "gate_fit", "a gate fit record without a gate is refused"},
             {"gate-fit-type", gated(R"({"layers":[1,2])" + rest, R"(,"gate_fit":"x")"), both, "gate_fit",
              "a gate fit record that is not an object is refused"},
         }) {
        Scratch t(r.tag);
        write_sidecar(t.dir, r.config, r.tensors);
        threw(try_load(t.dir, s), r.want, r.label);
    }

    std::printf("\n%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
