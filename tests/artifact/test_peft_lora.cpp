// Hugging Face PEFT LoRA adapters (--lora): the safetensors reader and PeftLoraAdapter's configuration handling.
//
// 1. Factors round-trip exactly from F32, BF16 and F16 files; the header's ranges are validated.
// 2. Modules pair their lora_A and lora_B; rank and alpha come from r / lora_alpha or the first matching
//    rank_pattern / alpha_pattern key (PEFT's `(.*\.)?(key)$` match); the scale is alpha / r, or alpha / sqrt(r)
//    with use_rslora.
// 3. Every feature that is not plain LoRA on linear weights, and every tensor that cannot be placed, is refused by
//    name, as are GGUF adapters and a missing adapter_config.json.

#include "artifact/peft_lora.h"
#include "artifact/safetensors.h"
#include "artifact/schema.h"
#include "safetensors_writer.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix::artifact;
using Json = nlohmann::json;
namespace fs = std::filesystem;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// The call must throw ArtifactError whose message contains `needle`.
void rejects(const std::function<void()>& call, const std::string& needle, const std::string& label) {
    try {
        call();
    } catch (const ArtifactError& error) {
        require(std::string(error.what()).find(needle) != std::string::npos,
                label + ": refused, but the message lacks '" + needle + "': " + error.what());
        return;
    }
    throw std::runtime_error(label + ": accepted");
}

using infernix::test::safetensors_writer::pattern;
using infernix::test::safetensors_writer::TensorSpec;
using infernix::test::safetensors_writer::write_json;
using Dir = infernix::test::safetensors_writer::TempDir;

void write_safetensors(const fs::path& path, const std::vector<TensorSpec>& tensors,
                       const std::function<void(Json&)>& edit = {}) {
    infernix::test::safetensors_writer::write(path, tensors, edit);
}

const std::string kPrefix = "base_model.model.";
const std::string kQ      = "model.language_model.layers.3.self_attn.q_proj";
const std::string kDown   = "model.language_model.layers.3.mlp.down_proj";

// Two modules: q_proj rank 16 [128 <- 64], down_proj rank 32 [64 <- 96].
std::vector<TensorSpec> factors(const std::string& dtype) {
    return {{kPrefix + kQ + ".lora_A.weight", dtype, {16, 64}, pattern(16 * 64, 1)},
            {kPrefix + kQ + ".lora_B.weight", dtype, {128, 16}, pattern(128 * 16, 2)},
            {kPrefix + kDown + ".lora_A.weight", dtype, {32, 96}, pattern(32 * 96, 3)},
            {kPrefix + kDown + ".lora_B.weight", dtype, {64, 32}, pattern(64 * 32, 4)}};
}

Json config() {
    return {{"peft_type", "LORA"},
            {"r", 16},
            {"lora_alpha", 32},
            {"bias", "none"},
            {"use_dora", false},
            {"use_rslora", false},
            {"modules_to_save", nullptr},
            {"rank_pattern", {{"down_proj", 32}}},
            {"alpha_pattern", {{"layers.3.mlp.down_proj", 8}}},
            {"target_modules", {"q_proj", "down_proj"}},
            {"base_model_name_or_path", "Qwen/Qwen3.8-27B"},
            {"peft_version", "0.17.1"},
            {"eva_config", nullptr},
            {"loftq_config", Json::object()}};
}


const PeftLoraModule& module_named(const PeftLoraAdapter& adapter, const std::string& name) {
    for (const auto& m : adapter.modules()) {
        if (m.module == name) { return m; }
    }
    throw std::runtime_error("module " + name + " missing");
}

// Each factor is read by its own type.
void mixed_types() {
    Dir dir("mixed_types");
    auto tensors     = factors("BF16");
    tensors[2].dtype = "F32";
    tensors[3].dtype = "F16";
    write_safetensors(dir.path / "adapter_model.safetensors", tensors);
    write_json(dir.path / "adapter_config.json", config());
    const PeftLoraAdapter adapter(dir.path);
    require(adapter.dtype() == "BF16 and F16 and F32", "the types named: " + adapter.dtype());
    const auto& down = module_named(adapter, kDown);
    const Dir plain("mixed_types_plain");
    write_safetensors(plain.path / "adapter_model.safetensors", factors("F32"));
    write_json(plain.path / "adapter_config.json", config());
    const PeftLoraAdapter whole(plain.path);
    require(adapter.file().read_f32(down.a_tensor) == whole.file().read_f32(down.a_tensor), "an F32 factor beside BF16 ones keeps its values");
}

void valid_adapters() {
    for (const std::string dtype : {"F32", "BF16", "F16"}) {
        Dir dir("valid_" + dtype);
        const auto tensors = factors(dtype);
        write_safetensors(dir.path / "adapter_model.safetensors", tensors);
        write_json(dir.path / "adapter_config.json", config());
        for (const fs::path& given : {dir.path, dir.path / "adapter_model.safetensors"}) {
            const PeftLoraAdapter adapter(given);
            require(adapter.modules().size() == 2, "two modules expected");
            require(adapter.dtype() == dtype, "dtype " + dtype);
            require(adapter.base_model() == "Qwen/Qwen3.8-27B", "base model");
            const auto& q    = module_named(adapter, kQ);
            const auto& down = module_named(adapter, kDown);
            require(q.rank == 16 && q.in == 64 && q.out == 128, "q_proj shape");
            require(down.rank == 32 && down.in == 96 && down.out == 64, "down_proj shape (rank_pattern)");
            require(q.scale == 2.0F, "q_proj scale lora_alpha / r");
            require(down.scale == 0.25F, "down_proj scale alpha_pattern / rank_pattern");
            require(adapter.parameter_count() == 16ULL * (64 + 128) + 32ULL * (96 + 64), "parameter count");
            // Exact round trip of every factor.
            for (const TensorSpec& t : tensors) {
                const std::vector<float> read = adapter.file().read_f32(t.name);
                require(read == t.values, "factor " + t.name + " (" + dtype + ") changed on reading");
            }
        }
    }
    // rsLoRA: alpha / sqrt(r).
    {
        Dir dir("rslora");
        write_safetensors(dir.path / "adapter_model.safetensors", factors("BF16"));
        Json c          = config();
        c["use_rslora"] = true;
        write_json(dir.path / "adapter_config.json", c);
        const PeftLoraAdapter adapter(dir.path);
        require(adapter.rslora(), "rslora flag");
        require(module_named(adapter, kQ).scale == 8.0F, "rsLoRA q_proj scale 32 / sqrt(16)");
        require(std::fabs(module_named(adapter, kDown).scale - static_cast<float>(8.0 / std::sqrt(32.0))) == 0.0F,
                "rsLoRA down_proj scale 8 / sqrt(32)");
    }
    // A pattern key matches the module path's tail on a dot boundary only: "proj" does not match "q_proj".
    {
        Dir dir("pattern_boundary");
        write_safetensors(dir.path / "adapter_model.safetensors", factors("BF16"));
        Json c             = config();
        c["alpha_pattern"] = {{"proj", 1}, {"layers.3.mlp.down_proj", 8}};
        write_json(dir.path / "adapter_config.json", c);
        const PeftLoraAdapter adapter(dir.path);
        require(module_named(adapter, kQ).scale == 2.0F, "pattern 'proj' must not match q_proj");
    }
    // Two keys match down_proj: the first in the file's order wins (PEFT's get_pattern_key), not the alphabetically
    // first ("down_proj" sorts before "mlp.down_proj").
    {
        Dir dir("pattern_order");
        write_safetensors(dir.path / "adapter_model.safetensors", factors("BF16"));
        Json c = config();
        c.erase("alpha_pattern");
        std::string text = c.dump();
        text.pop_back(); // the closing brace
        text += R"(,"alpha_pattern":{"mlp.down_proj":8,"down_proj":4}})";
        std::ofstream(dir.path / "adapter_config.json", std::ios::binary) << text;
        const PeftLoraAdapter adapter(dir.path);
        require(module_named(adapter, kDown).scale == 0.25F, "the first matching alpha_pattern key in file order (8 / 32)");
    }
    // A null alpha_pattern reads as no overrides: down_proj takes lora_alpha (32 / 32).
    {
        Dir dir("pattern_null");
        write_safetensors(dir.path / "adapter_model.safetensors", factors("BF16"));
        Json c             = config();
        c["alpha_pattern"] = nullptr;
        write_json(dir.path / "adapter_config.json", c);
        const PeftLoraAdapter adapter(dir.path);
        require(module_named(adapter, kDown).scale == 1.0F, "a null alpha_pattern gives lora_alpha / r (32 / 32)");
    }
    // A large finite scale FP32 holds is kept exactly as PEFT computes it, though its alpha lies past FP32's range
    // (alpha 1e39 / rank 32), and a zero alpha gives a zero scale.
    {
        Dir dir("large_scale");
        write_safetensors(dir.path / "adapter_model.safetensors", factors("BF16"));
        Json c             = config();
        c["alpha_pattern"] = {{"down_proj", 1e39}, {"q_proj", 0}};
        write_json(dir.path / "adapter_config.json", c);
        const PeftLoraAdapter adapter(dir.path);
        require(module_named(adapter, kDown).scale == static_cast<float>(1e39 / 32.0), "scale 1e39 / 32");
        require(module_named(adapter, kDown).alpha == 1e39, "the configured alpha is reported as stated");
        require(module_named(adapter, kQ).scale == 0.0F, "a zero alpha gives a zero scale");
    }
}

void refusals() {
    const auto with_config = [](const std::string& label, const std::function<void(Json&)>& edit,
                                const std::string& needle) {
        Dir dir("refuse");
        write_safetensors(dir.path / "adapter_model.safetensors", factors("BF16"));
        Json c = config();
        edit(c);
        write_json(dir.path / "adapter_config.json", c);
        rejects([&] { PeftLoraAdapter adapter(dir.path); }, needle, label);
    };
    with_config("DoRA", [](Json& c) { c["use_dora"] = true; }, "use_dora");
    // A refusal says the adapter is refused, what it uses, and Infernix's plain-LoRA scope.
    with_config("DoRA wording", [](Json& c) { c["use_dora"] = true; },
                " is refused: it is a DoRA adapter (use_dora is set): its weights carry magnitudes. Infernix applies "
                "plain LoRA only");
    with_config("LoRA bias", [](Json& c) { c["lora_bias"] = true; }, "lora_bias");
    with_config("bias all", [](Json& c) { c["bias"] = "all"; }, "bias");
    with_config("modules_to_save", [](Json& c) { c["modules_to_save"] = {"lm_head"}; }, "modules_to_save");
    with_config("fan_in_fan_out", [](Json& c) { c["fan_in_fan_out"] = true; }, "fan_in_fan_out");
    with_config("layer_replication", [](Json& c) { c["layer_replication"] = {{0, 4}}; }, "layer_replication");
    with_config("trainable tokens", [](Json& c) { c["trainable_token_indices"] = {1, 2}; }, "trainable_token_indices");
    with_config("aLoRA", [](Json& c) { c["alora_invocation_tokens"] = {7}; }, "alora_invocation_tokens");
    with_config("target_parameters", [](Json& c) { c["target_parameters"] = {"experts.gate_up_proj"}; },
                "target_parameters");
    with_config("variant config", [](Json& c) { c["arrow_config"] = {{"top_k", 3}}; }, "arrow_config");
    with_config("not LoRA", [](Json& c) { c["peft_type"] = "IA3"; }, "peft_type");
    with_config("rank mismatch", [](Json& c) { c["r"] = 8; }, "rank");
    with_config("bad pattern", [](Json& c) { c["rank_pattern"] = {{"(", 4}}; },
                " is refused: its adapter_config.json's rank_pattern / alpha_pattern key '(' is not a regular expression");
    // Values of the wrong type are refused by name (a nlohmann type error named neither the adapter nor the key).
    with_config("alpha as text", [](Json& c) { c["lora_alpha"] = "32"; }, "states lora_alpha as \"32\", not a number");
    with_config("rank as text", [](Json& c) { c["r"] = "16"; }, "states r as \"16\", not a positive integer");
    with_config("negative rank", [](Json& c) { c["r"] = -16; }, "states r as -16");
    with_config("rslora as text", [](Json& c) { c["use_rslora"] = "yes"; }, "states use_rslora as \"yes\"");
    with_config("pattern rank as text", [](Json& c) { c["rank_pattern"] = {{"q_proj", "16"}}; },
                "states rank_pattern['q_proj'] as \"16\"");
    with_config("pattern alpha as text", [](Json& c) { c["alpha_pattern"] = {{"q_proj", "x"}}; },
                "states alpha_pattern['q_proj'] as \"x\"");
    // A pattern map that is not an object (RX-65): read as empty, down_proj silently took lora_alpha (scale 1, 4x the
    // intended 0.25) or r.
    with_config("alpha_pattern in a list", [](Json& c) { c["alpha_pattern"] = Json::array({c["alpha_pattern"]}); },
                "states alpha_pattern as [{\"layers.3.mlp.down_proj\":8}], not an object mapping module patterns");
    with_config("alpha_pattern as text", [](Json& c) { c["alpha_pattern"] = "layers.3.mlp.down_proj"; },
                "states alpha_pattern as \"layers.3.mlp.down_proj\", not an object");
    with_config("rank_pattern as a list", [](Json& c) { c["rank_pattern"] = Json::array(); },
                "states rank_pattern as [], not an object");
    // A scale FP32 cannot hold is refused, not clipped or flushed.
    with_config("infinite scale", [](Json& c) { c["alpha_pattern"] = {{"down_proj", 1e50}}; },
                "module 'model.language_model.layers.3.mlp.down_proj': alpha 1e+50 over rank 32 gives scale "
                "3.125e+48, which FP32 cannot hold");
    with_config("scale past FLT_MAX", [](Json& c) { c["lora_alpha"] = 6e39; }, "which FP32 cannot hold");
    with_config("scale rounding to zero", [](Json& c) { c["alpha_pattern"] = {{"down_proj", 1e-50}}; },
                "which FP32 cannot hold");
    // A nonzero alpha whose quotient already rounds to zero in double (RX-406) is refused as well; the scale is zero
    // only from a configured zero alpha (valid_adapters).
    static constexpr double kTiny = std::numeric_limits<double>::denorm_min();
    with_config("alpha underflowing in the division", [](Json& c) { c["lora_alpha"] = kTiny; },
                "which FP32 cannot hold");
    with_config("pattern alpha underflowing in the division", [](Json& c) { c["alpha_pattern"] = {{"down_proj", kTiny}}; },
                "which FP32 cannot hold");
    with_config("rsLoRA alpha underflowing in the division",
                [](Json& c) {
                    c["use_rslora"] = true;
                    c["lora_alpha"] = kTiny;
                },
                "gives scale 0, which FP32 cannot hold");
    with_config("bias as boolean", [](Json& c) { c["bias"] = true; }, "states bias as true");
    with_config("peft_type as number", [](Json& c) { c["peft_type"] = 3; }, "states peft_type as 3, not a string");
    with_config("peft_type null", [](Json& c) { c["peft_type"] = nullptr; }, "adapter of no stated type");
    with_config("base model as number", [](Json& c) { c["base_model_name_or_path"] = 27; },
                "states base_model_name_or_path as 27, not a string");

    // IC-D170: initialisations that take part of the base weight out before training. Those that only choose the factors'
    // first values are plain adapters.
    for (const char* init : {"pissa", "pissa_niter_16", "olora", "OLoRA", "corda", "astra", "loftq", "lora_ga"}) {
        with_config(std::string("initialization ") + init, [init](Json& c) { c["init_lora_weights"] = init; }, "path_initial_model_for_weight_conversion");
    }
    for (const Json& init : {Json(true), Json(false), Json(nullptr), Json("gaussian"), Json("eva"), Json("orthogonal"), Json("mica"), Json("nora")}) {
        Dir dir("init");
        write_safetensors(dir.path / "adapter_model.safetensors", factors("BF16"));
        Json c = config();
        c["init_lora_weights"] = init;
        write_json(dir.path / "adapter_config.json", c);
        PeftLoraAdapter adapter(dir.path);
        if (adapter.modules().empty()) { throw std::runtime_error("init_lora_weights " + init.dump() + " is a plain adapter's"); }
    }
    // IC-D169: PEFT saves the untouched base weight beside the factors of a head or an embedding it targets.
    {
        Dir dir("base_copy");
        auto t = factors("BF16");
        t.push_back({kPrefix + kQ + ".base_layer.weight", "BF16", {4, 4}, pattern(16, 6)});
        write_safetensors(dir.path / "adapter_model.safetensors", t);
        write_json(dir.path / "adapter_config.json", config());
        PeftLoraAdapter adapter(dir.path);
        if (adapter.base_copies() != std::vector<std::string>{kQ} || adapter.modules().size() != 2) {
            throw std::runtime_error("a saved base weight was not left out");
        }
    }

    const auto with_tensors = [](const std::string& label, std::vector<TensorSpec> tensors, const std::string& needle) {
        Dir dir("tensors");
        write_safetensors(dir.path / "adapter_model.safetensors", tensors);
        write_json(dir.path / "adapter_config.json", config());
        rejects([&] { PeftLoraAdapter adapter(dir.path); }, needle, label);
    };
    {
        auto t = factors("BF16");
        t.push_back({kPrefix + kQ + ".lora_magnitude_vector", "BF16", {128, 1}, pattern(128, 5)});
        with_tensors("DoRA magnitude", t, "not a lora_A or lora_B factor");
    }
    {
        auto t = factors("BF16"); // no factors of its own: a trained copy
        t.push_back({kPrefix + "model.layers.0.self_attn.other.base_layer.weight", "BF16", {4, 4}, pattern(16, 6)});
        with_tensors("base weight of an unadapted module", t, "not a lora_A or lora_B factor");
    }
    {
        auto t = factors("BF16");
        t.erase(t.begin() + 1); // q_proj's lora_B
        with_tensors("lone lora_A", t, "lacks its lora_B");
    }
    {
        auto t = factors("BF16");
        t.push_back({"model.embed_tokens.weight", "BF16", {4, 4}, pattern(16, 6)});
        with_tensors("foreign tensor", t, "not a PEFT adapter's");
    }
    with_tensors("short tensor name", {{"w", "BF16", {4, 4}, pattern(16, 6)}}, "not a PEFT adapter's");
    {
        auto t   = factors("BF16");
        t[0].shape = {16, 64, 1};
        with_tensors("three-dimensional factor", t, "two-dimensional");
    }

    // GGUF and the paths.
    {
        Dir dir("gguf");
        std::ofstream(dir.path / "adapter.gguf") << "GGUF";
        rejects([&] { PeftLoraAdapter adapter(dir.path / "adapter.gguf"); }, "GGUF", "gguf adapter");
        write_safetensors(dir.path / "adapter_model.safetensors", factors("BF16"));
        rejects([&] { PeftLoraAdapter adapter(dir.path); }, "adapter_config.json", "missing config");
        rejects([&] { PeftLoraAdapter adapter(dir.path / "absent"); }, "does not exist", "missing directory");
    }
}

// A safetensors file whose header is `header` verbatim (a JSON object no writer would emit), then `data_bytes` zeros.
void write_raw_safetensors(const fs::path& path, const std::string& header, std::size_t data_bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const std::uint64_t length = header.size();
    for (int i = 0; i < 8; ++i) { out.put(static_cast<char>((length >> (8 * i)) & 0xFF)); }
    out << header << std::string(data_bytes, '\0');
}

void safetensors_validation() {
    Dir dir("header");
    const fs::path file = dir.path / "x.safetensors";
    // RX-942: a tensor declared twice, identically or not, is refused rather than read from its last declaration.
    for (const char* second : {R"({"dtype":"F32","shape":[1],"data_offsets":[0,4]})",
                               R"({"dtype":"F32","shape":[1],"data_offsets":[4,8]})"}) {
        write_raw_safetensors(file,
                              std::string(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":)") + second + "}",
                              8);
        rejects([&] { SafetensorsFile f(file); }, "duplicate", "a tensor declared twice");
    }
    const std::vector<TensorSpec> two{{"a", "F32", {2, 2}, pattern(4, 1)}, {"b", "F32", {2}, pattern(2, 2)}};
    write_safetensors(file, two, [](Json& h) { h["b"]["data_offsets"] = {8, 16}; });
    rejects([&] { SafetensorsFile f(file); }, "overlap", "overlapping ranges");
    write_safetensors(file, two, [](Json& h) { h["b"]["data_offsets"] = {16, 32}; });
    rejects([&] { SafetensorsFile f(file); }, "'b'", "range past the data");
    write_safetensors(file, two, [](Json& h) { h["a"]["shape"] = {3, 2}; });
    rejects([&] { SafetensorsFile f(file); }, "'a'", "shape against bytes");
    write_safetensors(file, two, [](Json& h) { h["a"]["dtype"] = "Q9"; });
    rejects([&] { SafetensorsFile f(file); }, "'a'", "unknown dtype");
    // Members of the wrong type are refused naming the tensor (nlohmann's type error named neither it nor the file),
    // and a fractional extent is not truncated to a shape the bytes happen to match (2.5 x 2 read as 2 x 2).
    write_safetensors(file, two, [](Json& h) { h["a"]["dtype"] = 7; });
    rejects([&] { SafetensorsFile f(file); }, "'a': dtype is not a string", "a numeric dtype");
    write_safetensors(file, two, [](Json& h) { h["a"]["shape"] = "2,2"; });
    rejects([&] { SafetensorsFile f(file); }, "'a': shape is not a list", "a string shape");
    write_safetensors(file, two, [](Json& h) { h["a"]["shape"] = Json::array({2.5, 2}); });
    rejects([&] { SafetensorsFile f(file); }, "'a': shape is not a list", "a fractional extent");
    write_safetensors(file, two, [](Json& h) { h["a"]["shape"] = Json::array({-2, -2}); });
    rejects([&] { SafetensorsFile f(file); }, "'a': shape is not a list", "a negative extent");
    write_safetensors(file, two, [](Json& h) { h["b"]["data_offsets"] = Json::array({"16", "24"}); });
    rejects([&] { SafetensorsFile f(file); }, "'b': data_offsets is not a [begin, end] pair", "string data offsets");
    // A shape whose element count wraps 64 bits (2^62 x 4 F32 elements read as 0) stated with no bytes.
    write_safetensors(file, two, [](Json& h) {
        h["z"] = {{"dtype", "F32"}, {"shape", {std::uint64_t{1} << 62, 4}}, {"data_offsets", {24, 24}}};
    });
    rejects([&] { SafetensorsFile f(file); }, "exceeds 64 bits", "a shape whose element count wraps");
    write_safetensors(file, two);
    const SafetensorsFile ok(file);
    require(ok.tensors().size() == 2 && ok.metadata().at("format") == "pt", "valid header");
    require(ok.read_f32("a") == two[0].values && ok.read_f32("b") == two[1].values, "F32 round trip");
    rejects([&] { (void)ok.tensor("c"); }, "'c'", "absent tensor");
    {
        std::ofstream(file, std::ios::binary | std::ios::trunc) << "abc";
        rejects([&] { SafetensorsFile f(file); }, "not a safetensors file", "truncated file");
    }
}

// PEFT writes base_model_name_or_path as null for an adapter trained on no named model (and older PEFT versions leave
// peft_version null): such an adapter loads, the null strings read as empty.
void null_strings() {
    Dir dir("null_strings");
    write_safetensors(dir.path / "adapter_model.safetensors", factors("BF16"));
    Json c                       = config();
    c["base_model_name_or_path"] = nullptr;
    c["peft_version"]            = nullptr;
    write_json(dir.path / "adapter_config.json", c);
    const PeftLoraAdapter adapter(dir.path);
    require(adapter.modules().size() == 2, "null strings: two modules expected");
    require(adapter.base_model().empty(), "null strings: base model should read as empty");
}

// DR RX-943: a factor word that is an infinity or NaN is refused when the factors are read (it would poison every output
// of the adapter while it reads as loaded); the largest finite values of each format are read, as are ordinary ones.
void nonfinite_factors() {
    Dir dir("nonfinite");
    const fs::path file = dir.path / "adapter_model.safetensors";
    const float infinity = std::numeric_limits<float>::infinity();
    const float nan      = std::numeric_limits<float>::quiet_NaN();
    for (const std::string dtype : {"F32", "BF16"}) {
        for (const float bad : {infinity, -infinity, nan}) {
            write_safetensors(file, {{"a", dtype, {2, 2}, {0.5F, bad, 0.25F, 1.0F}}});
            const SafetensorsFile read(file);
            rejects([&] { (void)read.read_f32("a"); }, "infinity or NaN", dtype + " factor with a nonfinite word");
        }
    }
    const float largest_bf16 = 3.3895314e38F; // 0x7F7F0000: the largest finite BF16
    write_safetensors(file, {{"a", "F32", {1, 2}, {std::numeric_limits<float>::max(), -0.0F}},
                             {"b", "BF16", {1, 2}, {largest_bf16, -largest_bf16}}});
    const SafetensorsFile finite(file);
    require(finite.read_f32("a")[0] == std::numeric_limits<float>::max(), "the largest finite F32 is read");
    require(finite.read_f32("b")[1] == -largest_bf16, "the largest finite BF16 is read");
}

// DR RX-943 (rest): a finite FP32 factor that rounds to a BF16 infinity is refused when the fast routes convert it; the
// largest finite BF16, a value just below the rounding boundary and ordinary values convert (ties to even, NaN stays NaN).
float float_from_bits(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void bf16_overflow_factors() {
    const float largest_bf16 = 3.3895314e38F; // 0x7F7F0000
    require(peft_factor_to_bf16(largest_bf16) == 0x7F7FU, "the largest finite BF16 converts to itself");
    require(peft_factor_to_bf16(-largest_bf16) == 0xFF7FU, "the most negative finite BF16 converts to itself");
    require(peft_factor_to_bf16(1.0F) == 0x3F80U, "1.0 converts");
    require(peft_factor_to_bf16(std::numeric_limits<float>::quiet_NaN()) == 0x7FC0U, "NaN stays NaN");
    // 0x7F7F8000 is the tie between the largest BF16 and infinity: the even neighbour is infinity, which is refused.
    const float tie = float_from_bits(0x7F7F8000U);
    rejects([&] { (void)peft_factor_to_bf16(tie); }, "rounds to infinity", "a tie that rounds up to infinity");
    rejects([&] { (void)peft_factor_to_bf16(std::numeric_limits<float>::max()); }, "rounds to infinity",
            "FLT_MAX");
    rejects([&] { (void)peft_factor_to_bf16(-std::numeric_limits<float>::max()); }, "rounds to infinity",
            "-FLT_MAX");
    require(peft_factor_to_bf16(float_from_bits(0x7F7F7FFFU)) == 0x7F7FU, "just below the tie rounds down");
}

} // namespace

int main() {
    try {
        bf16_overflow_factors();
        nonfinite_factors();
        valid_adapters();
        mixed_types();
        null_strings();
        refusals();
        safetensors_validation();
    } catch (const std::exception& error) {
        std::cerr << "peft lora test: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
