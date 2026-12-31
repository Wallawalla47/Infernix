#include "artifact/peft_lora.h"

#include "artifact/schema.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>

namespace infernix::artifact {
namespace {

// adapter_config.json in its file order: PEFT takes the first rank_pattern / alpha_pattern key that matches a module in
// the order the file lists them, where a sorted map would try them alphabetically.
using ConfigJson = nlohmann::ordered_json;

constexpr std::string_view kPrefix  = "base_model.model.";
constexpr std::string_view kASuffix = ".lora_A.weight";
constexpr std::string_view kBSuffix = ".lora_B.weight";
constexpr std::string_view kEmbeddingA = ".lora_embedding_A";
constexpr std::string_view kEmbeddingB = ".lora_embedding_B";
constexpr std::string_view kWeight     = ".weight";

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
    return text;
}

// A configuration value that turns on a feature this route does not implement: a true boolean, or a non-null value
// that is not an empty list, object or string.
bool feature_set(const ConfigJson& config, const char* key) {
    if (!config.contains(key)) { return false; }
    const ConfigJson& value = config.at(key);
    if (value.is_null()) { return false; }
    if (value.is_boolean()) { return value.get<bool>(); }
    if (value.is_array() || value.is_object() || value.is_string()) { return !value.empty(); }
    return true;
}

// PEFT's pattern lookup (peft.utils.other.get_pattern_key): the first key of rank_pattern / alpha_pattern that matches
// the module path as `(.*\.)?(key)$`. `adapter` names the adapter in a refusal.
template <typename T>
const T* pattern_value(const std::vector<std::pair<std::string, T>>& patterns, const std::string& module, const std::string& adapter) {
    for (const auto& [key, value] : patterns) {
        try {
            if (std::regex_match(module, std::regex("(.*\\.)?(" + key + ")"))) { return &value; }
        } catch (const std::regex_error&) {
            throw ArtifactError("LoRA adapter " + adapter + " is refused: its adapter_config.json's rank_pattern / "
                                "alpha_pattern key '" + key + "' is not a regular expression");
        }
    }
    return nullptr;
}

// A routed expert's path: "...experts", "...experts.base_layer", "...experts.7.down_proj" or "...experts.w2"; not a shared expert's.
bool expert_path(std::string_view module) {
    for (std::size_t at = 0; (at = module.find("experts", at)) != std::string_view::npos; at += 7) {
        const bool starts = at == 0 || module[at - 1] == '.', ends = at + 7 == module.size() || module[at + 7] == '.';
        if (starts && ends) { return true; }
    }
    return false;
}

} // namespace

PeftLoraFiles peft_lora_files(const std::filesystem::path& path) {
    std::error_code error;
    if (std::filesystem::is_directory(path, error)) {
        return {path / "adapter_model.safetensors", path / "adapter_config.json"};
    }
    return {path, path.parent_path() / "adapter_config.json"};
}

PeftLoraAdapter::PeftLoraAdapter(const std::filesystem::path& path, const PeftParts& parts) {
    const std::string extension = lower(path.extension().string());
    if (extension == ".gguf") {
        throw ArtifactError("LoRA adapter " + path.string() +
                            " is refused: it is a GGUF adapter (llama.cpp's export), which Infernix does not read; give "
                            "the adapter's Hugging Face PEFT folder (adapter_model.safetensors with adapter_config.json "
                            "beside it)");
    }
    if (std::error_code error; !std::filesystem::exists(path, error)) {
        throw ArtifactError("LoRA adapter " + path.string() + " does not exist");
    }
    if (!std::filesystem::is_directory(path) && extension != ".safetensors") {
        throw ArtifactError("LoRA adapter " + path.string() +
                            " is refused: give the adapter's Hugging Face PEFT folder, or its "
                            "adapter_model.safetensors with adapter_config.json beside it");
    }
    const PeftLoraFiles files           = peft_lora_files(path);
    const std::filesystem::path weights = files.weights;
    config_path_                        = files.config;
    if (!std::filesystem::is_regular_file(weights)) {
        throw ArtifactError("LoRA adapter " + path.string() + " is refused: its weights file " + weights.string() +
                            " does not exist");
    }
    if (!std::filesystem::is_regular_file(config_path_)) {
        throw ArtifactError("LoRA adapter " + path.string() + " is refused: " + config_path_.string() +
                            " is missing, and the adapter's rank, alpha and options come from it");
    }
    ConfigJson config;
    {
        std::ifstream in(config_path_, std::ios::binary);
        std::stringstream text;
        text << in.rdbuf();
        config_text_ = text.str();
        try {
            config = ConfigJson::parse(config_text_);
        } catch (const Json::exception& error) {
            throw ArtifactError("LoRA adapter " + config_path_.parent_path().string() + " is refused: " +
                                config_path_.string() + " is not JSON (" + error.what() + ")");
        }
    }
    // A refusal says what the adapter uses and that Infernix applies plain LoRA only.
    const auto refuse = [&](const std::string& what) {
        throw ArtifactError("LoRA adapter " + config_path_.parent_path().string() + " is refused: it " + what +
                            ". Infernix applies plain LoRA only: W x + scale * B (A x) on linear projections, without "
                            "PEFT's variants");
    };
    // PEFT writes these strings or null (base_model_name_or_path is null for an adapter trained on no named model):
    // null and absent read as empty, and another type is refused by name (nlohmann's value() would throw its own
    // type error, naming neither the adapter nor the key).
    const auto text = [&](const char* key) {
        if (!config.contains(key) || config.at(key).is_null()) { return std::string{}; }
        if (!config.at(key).is_string()) {
            throw ArtifactError("LoRA adapter " + config_path_.parent_path().string() + " is refused: its " +
                                "adapter_config.json states " + key + " as " + config.at(key).dump() + ", not a string");
        }
        return config.at(key).get<std::string>();
    };
    const std::string peft_type = text("peft_type");
    if (peft_type != "LORA") {
        refuse("is a PEFT " + (peft_type.empty() ? std::string("adapter of no stated type") : "'" + peft_type + "' adapter") +
               ", not a LoRA one (adapter_config.json's peft_type is '" + peft_type + "')");
    }
    if (feature_set(config, "use_dora")) { refuse("is a DoRA adapter (use_dora is set): its weights carry magnitudes"); }
    if (feature_set(config, "lora_bias")) { refuse("trains a bias beside lora_B (lora_bias is set)"); }
    if (config.contains("bias") && config.at("bias").is_string() && config.at("bias").get<std::string>() != "none") {
        refuse("trains the base model's biases (bias is '" + config.at("bias").get<std::string>() + "', not 'none')");
    }
    // PEFT's bias is one of the strings "none", "all" and "lora_only"; any other value is no adapter PEFT wrote.
    if (config.contains("bias") && !config.at("bias").is_string() && !config.at("bias").is_null()) {
        refuse("states bias as " + config.at("bias").dump() + " (PEFT's bias is a string: 'none', 'all' or 'lora_only')");
    }
    // Each of these changes the computation. (layers_to_transform and layers_pattern only restrict which modules carry
    // factors, which the tensors present decide here.)
    struct Feature {
        const char* key;
        const char* what;
    };
    for (const Feature& feature : {
             Feature{"modules_to_save", "carries whole trained copies of modules (modules_to_save is set)"},
             Feature{"layer_replication", "replicates layers (layer_replication is set), changing the model's depth"},
             Feature{"fan_in_fan_out", "stores its factors for Conv1D layers (fan_in_fan_out is set)"},
             Feature{"alora_invocation_tokens",
                     "is an activated LoRA (alora_invocation_tokens is set), applied only after its invocation tokens"},
             Feature{"use_qalora", "is a QA-LoRA adapter (use_qalora is set)"},
             Feature{"target_parameters", "adapts parameters directly (target_parameters is set), not projections"},
             Feature{"trainable_token_indices", "trains token embeddings (trainable_token_indices is set)"},
             Feature{"use_bdlora", "is a BD-LoRA adapter (use_bdlora is set)"},
             Feature{"megatron_config", "keeps Megatron's parallel layers (megatron_config is set)"},
         }) {
        const std::string_view key = feature.key;
        if ((key == "target_parameters" && parts.experts) || (key == "modules_to_save" && parts.whole)) { continue; } // the tensors say which
        if (feature_set(config, feature.key)) { refuse(feature.what); }
    }
    // These take part of the base weight out before training (PEFT's tuners/lora/layer.py, each `*_init` that writes the base
    // layer's weight), and PEFT repeats that when it loads the adapter. Added to the plain base the part counts twice.
    if (config.contains("init_lora_weights") && config.at("init_lora_weights").is_string()) {
        std::string init = config.at("init_lora_weights").get<std::string>();
        std::transform(init.begin(), init.end(), init.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        for (const std::string_view method : {"pissa", "corda", "olora", "astra", "loftq", "lora_ga"}) {
            if (init.compare(0, method.size(), method) != 0) { continue; }
            refuse("was trained on base weights that its initialization had changed (init_lora_weights is '" + init +
                   "'), so its factors do not fit the model as published. Save it with PEFT's path_initial_model_for_weight_conversion "
                   "(PiSSA, CorDA and OLoRA), which writes a plain adapter, or merge it into its own base model");
        }
    }
    // A variant's own configuration (arrow, KaSA, VeLoRA, MonteCLoRA, ...) may change the computation; only the
    // initialization methods' (LoftQ, EVA, CorDA, LoRA-GA), which act before training, are accepted when set.
    for (const auto& [key, value] : config.items()) {
        if (key.size() > 7 && key.substr(key.size() - 7) == "_config" && key != "loftq_config" &&
            key != "eva_config" && key != "corda_config" && key != "lora_ga_config" && feature_set(config, key.c_str())) {
            refuse("uses a LoRA variant (" + key + " is set) whose computation differs from plain LoRA");
        }
    }
    // The scalars the factors' scale reads, by PEFT's types: refused by name when the file states another type (a
    // nlohmann type error would name neither the adapter nor the key).
    const auto wrong_type = [&](const std::string& key, const ConfigJson& value, const char* want) {
        throw ArtifactError("LoRA adapter " + config_path_.parent_path().string() + " is refused: its " +
                            "adapter_config.json states " + key + " as " + value.dump() + ", not " + want);
    };
    if (config.contains("use_rslora") && !config.at("use_rslora").is_null() && !config.at("use_rslora").is_boolean()) {
        wrong_type("use_rslora", config.at("use_rslora"), "true or false");
    }
    if (config.contains("lora_alpha") && !config.at("lora_alpha").is_number()) {
        wrong_type("lora_alpha", config.at("lora_alpha"), "a number");
    }
    if (config.contains("r") && !config.at("r").is_number_unsigned()) { wrong_type("r", config.at("r"), "a positive integer"); }
    // PEFT writes each pattern map as an object ({} when unused); absent and null read as empty. Any other container
    // (an object wrapped in a list, a string) is refused: read as empty, every module would silently take r and
    // lora_alpha instead of its override.
    for (const char* patterns : {"rank_pattern", "alpha_pattern"}) {
        if (!config.contains(patterns) || config.at(patterns).is_null()) { continue; }
        if (!config.at(patterns).is_object()) {
            wrong_type(patterns, config.at(patterns), "an object mapping module patterns to values");
        }
        const bool rank = std::string_view(patterns) == "rank_pattern";
        for (const auto& [key, value] : config.at(patterns).items()) {
            if (rank ? !value.is_number_unsigned() : !value.is_number()) {
                wrong_type(std::string(patterns) + "['" + key + "']", value, rank ? "a positive integer" : "a number");
            }
        }
    }
    rslora_       = config.contains("use_rslora") && config.at("use_rslora").is_boolean() &&
              config.at("use_rslora").get<bool>();
    base_model_   = text("base_model_name_or_path");
    peft_version_ = text("peft_version");
    if (config.contains("lora_alpha")) { default_alpha_ = config.at("lora_alpha").get<double>(); }
    if (config.contains("r")) { default_rank_ = config.at("r").get<std::uint64_t>(); }
    if (config.contains("rank_pattern") && config.at("rank_pattern").is_object()) {
        for (const auto& [key, value] : config.at("rank_pattern").items()) { rank_pattern_.emplace_back(key, value.get<std::uint64_t>()); }
    }
    if (config.contains("alpha_pattern") && config.at("alpha_pattern").is_object()) {
        for (const auto& [key, value] : config.at("alpha_pattern").items()) { alpha_pattern_.emplace_back(key, value.get<double>()); }
    }

    file_ = std::make_unique<SafetensorsFile>(weights);
    {
        const auto written = std::filesystem::last_write_time(weights);
        weights_mtime_     = std::chrono::duration_cast<std::chrono::seconds>(written.time_since_epoch()).count();
    }
    // Pair every lora_A with its lora_B; any other tensor is a feature this route does not apply.
    std::map<std::string, std::pair<std::string, std::string>> pairs; // module -> (A, B)
    std::map<std::string, std::pair<std::string, std::string>> embeddings;
    std::set<std::string> dtypes;
    std::vector<std::pair<std::string, std::string>> base_copies; // module and tensor
    const std::string where = "LoRA adapter " + weights.string() + " is refused: ";
    const auto refuse_tensor = [&](const std::string& name) {
        throw ArtifactError("LoRA adapter " + weights.string() + " is refused: it holds tensor '" + name +
                            "', which is not a lora_A or lora_B factor. Infernix applies plain LoRA only, without "
                            "DoRA magnitudes, biases, embeddings or saved modules");
    };
    for (const auto& [name, tensor] : file_->tensors()) {
        std::string_view view = name;
        if (view.substr(0, kPrefix.size()) != kPrefix) {
            throw ArtifactError("LoRA adapter " + weights.string() + " is refused: tensor '" + name +
                                "' is not a PEFT adapter's (their names start with base_model.model.)");
        }
        view.remove_prefix(kPrefix.size());
        if (ends_with(view, kASuffix)) {
            pairs[std::string(view.substr(0, view.size() - kASuffix.size()))].first = name;
        } else if (ends_with(view, kBSuffix)) {
            pairs[std::string(view.substr(0, view.size() - kBSuffix.size()))].second = name;
        } else if (parts.embedding && ends_with(view, kEmbeddingA)) {
            embeddings[std::string(view.substr(0, view.size() - kEmbeddingA.size()))].first = name;
        } else if (parts.embedding && ends_with(view, kEmbeddingB)) {
            embeddings[std::string(view.substr(0, view.size() - kEmbeddingB.size()))].second = name;
        } else if (constexpr std::string_view kBase = ".base_layer.weight"; ends_with(view, kBase)) {
            base_copies.emplace_back(std::string(view.substr(0, view.size() - kBase.size())), name);
            continue;
        } else if (parts.whole && ends_with(view, kWeight) && view.find("lora_") == std::string_view::npos && tensor.shape.size() == 2 &&
                   (tensor.dtype == "F32" || tensor.dtype == "BF16" || tensor.dtype == "F16")) {
            std::string module(view.substr(0, view.size() - kWeight.size()));
            // PEFT keeps a saved module under "<module>.modules_to_save" in older files.
            if (constexpr std::string_view kSaved = ".modules_to_save"; ends_with(module, kSaved)) { module.resize(module.size() - kSaved.size()); }
            whole_.push_back({std::move(module), name, tensor.shape[1], tensor.shape[0]});
            continue;
        } else {
            refuse_tensor(name);
        }
        if (tensor.dtype != "F32" && tensor.dtype != "BF16" && tensor.dtype != "F16") {
            throw ArtifactError("LoRA adapter " + weights.string() + " is refused: tensor '" + name + "' is " +
                                tensor.dtype + "; Infernix reads LoRA factors stored as F32, BF16 or F16 (not "
                                "quantized ones)");
        }
        dtypes.insert(tensor.dtype);
        if (tensor.shape.size() != 2 && !(parts.experts && tensor.shape.size() == 3 && expert_path(view))) {
            throw ArtifactError("LoRA adapter " + weights.string() + " is refused: tensor '" + name +
                                "' is not two-dimensional, as a LoRA factor is");
        }
    }
    // Where an adapter targets the output head or the embedding, PEFT saves the untouched base weight beside its factors
    // (save_embedding_layers). The model has that weight; one without factors of its own is a trained copy.
    for (const auto& [module, name] : base_copies) {
        if (!pairs.contains(module) && !embeddings.contains(module)) { refuse_tensor(name); }
        base_copies_.push_back(module);
    }
    for (const std::string& type : dtypes) { dtype_ += (dtype_.empty() ? "" : " and ") + type; }
    for (const auto& [module, names] : embeddings) {
        if (names.first.empty() || names.second.empty()) { throw ArtifactError(where + "embedding '" + module + "' lacks one of its two factors"); }
        const SafetensorsTensor &a = file_->tensor(names.first), &b = file_->tensor(names.second);
        if (embedding_) { throw ArtifactError(where + "it adapts two embeddings, '" + embedding_->module + "' and '" + module + "'"); }
        if (a.shape[0] != b.shape[1] || a.shape[0] == 0 || a.shape[0] > std::numeric_limits<std::uint32_t>::max()) {
            throw ArtifactError(where + "the ranks of embedding '" + module + "' differ between its factors");
        }
        embedding_ = PeftEmbedding{module, names.first, names.second, static_cast<std::uint32_t>(a.shape[0]), a.shape[1], b.shape[0], scaling(module, a.shape[0]).second};
    }
    if (pairs.empty() && !embedding_) {
        throw ArtifactError("LoRA adapter " + weights.string() + " is refused: it holds no LoRA factors");
    }
    for (const auto& [module, names] : pairs) {
        if (names.first.empty() || names.second.empty()) {
            throw ArtifactError("LoRA adapter " + weights.string() + " is refused: module '" + module +
                                "' lacks its " + (names.first.empty() ? "lora_A" : "lora_B") + " factor");
        }
        if (parts.experts && expert_path(module)) {
            expert_pairs_.push_back({module, names.first, names.second});
            continue;
        }
        const SafetensorsTensor& a = file_->tensor(names.first);
        const SafetensorsTensor& b = file_->tensor(names.second);
        if (a.shape[0] != b.shape[1] || a.shape[0] == 0) {
            throw ArtifactError("LoRA adapter " + weights.string() + " is refused: module '" + module +
                                "' has lora_A [" + std::to_string(a.shape[0]) + ", " + std::to_string(a.shape[1]) +
                                "] and lora_B [" + std::to_string(b.shape[0]) + ", " + std::to_string(b.shape[1]) +
                                "], whose ranks differ");
        }
        if (a.shape[0] > std::numeric_limits<std::uint32_t>::max()) { // the narrowing below would read another rank
            throw ArtifactError("LoRA adapter " + weights.string() + " is refused: module '" + module + "' has rank " +
                                std::to_string(a.shape[0]) + ", past the 32-bit ranks Infernix reads");
        }
        PeftLoraModule m;
        m.module   = module;
        m.a_tensor = names.first;
        m.b_tensor = names.second;
        m.rank     = static_cast<std::uint32_t>(a.shape[0]);
        m.in       = a.shape[1];
        m.out      = b.shape[0];
        std::tie(m.alpha, m.scale) = scaling(module, m.rank);
        modules_.push_back(std::move(m));
    }
}

namespace {

// [out, rank a + rank b]: `a` beside `b`, each times its factor.
std::vector<float> beside(const std::vector<float>& a, std::size_t rank_a, float times_a, const std::vector<float>& b, std::size_t rank_b, float times_b, std::size_t out_rows) {
    const auto scaled = [](float value, float factor) {
        const float result = value * factor;
        if (!std::isfinite(result) || (value != 0 && factor != 0 && result == 0)) {
            throw ArtifactError("joined LoRA factor is outside FP32 range");
        }
        return result;
    };
    std::vector<float> out(out_rows * (rank_a + rank_b));
    for (std::size_t i = 0; i < out_rows; ++i) {
        float* row = out.data() + i * (rank_a + rank_b);
        for (std::size_t j = 0; j < rank_a; ++j) { row[j] = scaled(a[i * rank_a + j], times_a); }
        for (std::size_t j = 0; j < rank_b; ++j) { row[rank_a + j] = scaled(b[i * rank_b + j], times_b); }
    }
    return out;
}

} // namespace

PeftLoraAdapter::PeftLoraAdapter(std::shared_ptr<const PeftLoraAdapter> always_on, std::shared_ptr<const PeftLoraAdapter> gated,
                                 const std::function<std::string(const std::string&)>& key)
    : config_path_(gated->config_path_), config_text_(always_on->config_text_ + "\n" + gated->config_text_), base_model_(gated->base_model_),
      peft_version_(gated->peft_version_), dtype_(always_on->dtype_ == gated->dtype_ ? gated->dtype_ : always_on->dtype_ + " and " + gated->dtype_),
      rslora_(gated->rslora_), always_on_(std::move(always_on)), gated_(std::move(gated)) {
    const std::shared_ptr<const PeftLoraAdapter> a = always_on_, g = gated_;
    std::map<std::string, SafetensorsFile::Computed> tensors;
    // One adapter's factor as it is, under a name of its own.
    const auto own = [&](const std::shared_ptr<const PeftLoraAdapter>& of, const std::string& tensor) {
        std::string name = (of == a ? "always-on:" : "gated:") + tensor;
        tensors[name]    = {of->file_->tensor(tensor).shape, [of, tensor] { return of->file_->read_f32(tensor); }};
        return name;
    };
    // One scale for both: the always-on adapter's, whose factors then stay what they are alone.
    struct Scales {
        float scale, always_on, gated;
    };
    const auto scales = [](float s_a, float s_g) { return s_a != 0.0F ? Scales{s_a, 1.0F, s_g / s_a} : Scales{s_g, 0.0F, 1.0F}; };
    const auto differ = [&](const std::string& module) {
        return ArtifactError("LoRA adapters " + a->weights_path().parent_path().string() + " and " + g->weights_path().parent_path().string() + " do not fit one model: module '" +
                             module + "' has other sizes in each");
    };
    std::map<std::string, std::size_t> at; // key -> index into modules_
    for (const PeftLoraModule& m : a->modules_) {
        const std::string name = key(m.module);
        if (name.empty()) { continue; }
        at.emplace(name, modules_.size());
        PeftLoraModule& to = modules_.emplace_back(m);
        to.a_tensor        = own(a, m.a_tensor);
        to.b_tensor        = own(a, m.b_tensor);
        to.always          = m.rank;
    }
    for (const PeftLoraModule& m : g->modules_) {
        const auto found = at.find(key(m.module));
        if (found == at.end()) {
            PeftLoraModule& to = modules_.emplace_back(m);
            to.a_tensor        = own(g, m.a_tensor);
            to.b_tensor        = own(g, m.b_tensor);
            continue;
        }
        PeftLoraModule& to = modules_[found->second];
        if (to.in != m.in || to.out != m.out || to.rank != to.always) { throw differ(m.module); } // (a rank past the first's: the gated adapter names the projection twice)
        const Scales s             = scales(to.scale, m.scale);
        if (!std::isfinite(s.gated) || (m.scale != 0 && s.gated == 0)) {
            throw ArtifactError("joined LoRA scale ratio is outside FP32 range for " + m.module);
        }
        const std::string first_a  = to.a_tensor.substr(to.a_tensor.find(':') + 1), first_b = to.b_tensor.substr(to.b_tensor.find(':') + 1);
        const std::uint32_t r_a    = to.rank, r_g = m.rank;
        const std::uint64_t in     = m.in, out = m.out;
        tensors.erase(to.a_tensor);
        tensors.erase(to.b_tensor);
        to.a_tensor          = "both:" + first_a;
        to.b_tensor          = "both:" + first_b;
        tensors[to.a_tensor] = {{r_a + r_g, in}, [=, second = m.a_tensor] { 
                                    std::vector<float> rows = a->file_->read_f32(first_a);
                                    const std::vector<float> below = g->file_->read_f32(second);
                                    rows.insert(rows.end(), below.begin(), below.end());
                                    return rows;
                                }};
        tensors[to.b_tensor] = {{out, r_a + r_g}, [=, second = m.b_tensor] {
                                    return beside(a->file_->read_f32(first_b), r_a, s.always_on, g->file_->read_f32(second), r_g, s.gated, out);
                                }};
        to.rank += m.rank;
        to.scale = s.scale;
    }
    embedding_ = g->embedding_ ? g->embedding_ : a->embedding_;
    for (const auto* of : {&a, &g}) { expert_pairs_.insert(expert_pairs_.end(), (*of)->expert_pairs_.begin(), (*of)->expert_pairs_.end()); }
    file_ = std::make_unique<SafetensorsFile>(g->weights_path(), std::move(tensors));
}

std::pair<double, float> PeftLoraAdapter::scaling(const std::string& path, std::uint64_t factors) const {
    // PEFT's per-module rank and alpha: the pattern's when one matches the module path, else r and lora_alpha.
    const std::string source         = config_path_.parent_path().string(), refused = "LoRA adapter " + file_->path().string() + " is refused: ";
    const std::uint64_t* rank_value  = pattern_value(rank_pattern_, path, source);
    const double* alpha_value        = pattern_value(alpha_pattern_, path, source);
    const std::uint64_t rank         = rank_value != nullptr ? *rank_value : default_rank_;
    if (rank != factors) {
        throw ArtifactError(refused + "adapter_config.json gives module '" + path + "' rank " + std::to_string(rank) + ", but its factors have rank " +
                            std::to_string(factors));
    }
    const double alpha = alpha_value != nullptr ? *alpha_value : default_alpha_;
    // PEFT computes the scaling in Python floats (doubles, from the configured alpha) and multiplies by it in the
    // factors' dtype.
    const double scale = rslora_ ? alpha / std::sqrt(static_cast<double>(rank)) : alpha / static_cast<double>(rank);
    // The kernels take the scale as FP32. One FP32 cannot hold (an infinite alpha, a quotient past FLT_MAX, or a
    // nonzero alpha whose scale rounds to zero, in the division or the conversion) is refused, never clipped: the
    // module would add an infinite or no update.
    if (!std::isfinite(scale) || std::fabs(scale) > static_cast<double>(std::numeric_limits<float>::max()) ||
        (alpha != 0.0 && static_cast<float>(scale) == 0.0F)) {
        std::ostringstream figures;
        figures << "alpha " << alpha << " over " << (rslora_ ? "sqrt(rank) " : "rank ") << rank << " gives scale " << scale;
        throw ArtifactError(refused + "module '" + path + "': " + figures.str() + ", which FP32 cannot hold");
    }
    return {alpha, static_cast<float>(scale)};
}

std::uint16_t peft_factor_to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        if ((bits & 0x007FFFFFU) != 0) { return static_cast<std::uint16_t>((bits >> 16) | 0x0040U); }
        return static_cast<std::uint16_t>(bits >> 16); // a stored infinity (the reader refuses it before this)
    }
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        throw ArtifactError("a LoRA factor value " + std::to_string(value) +
                            " is finite in FP32 but rounds to infinity in BF16, which the fast routes would upload");
    }
    return static_cast<std::uint16_t>(bits >> 16);
}

PeftLoraAdapter::~PeftLoraAdapter() = default;

std::uint64_t PeftLoraAdapter::weights_bytes() const noexcept { return file_->file_bytes(); }

std::uint64_t PeftLoraAdapter::parameter_count() const noexcept {
    if (gated_ != nullptr) { return always_on_->parameter_count() + gated_->parameter_count(); }
    std::uint64_t count = 0;
    for (const auto& m : modules_) { count += m.rank * (m.in + m.out); }
    for (const auto& pair : expert_pairs_) { count += file_->tensor(pair.a_tensor).elements() + file_->tensor(pair.b_tensor).elements(); }
    if (embedding_) { count += embedding_->rank * (embedding_->vocabulary + embedding_->width); }
    return count;
}

} // namespace infernix::artifact
