#include "launcher/option_support.h"

#include "launcher/util.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <limits>

namespace infernix::launcher {
namespace {

// Options that need something of the artifact.
constexpr std::array<std::string_view, 6> kNeedsVision = {"--vision",          "--vision-offload",  "--vision-max-merged",
                                                          "--media-cache-mib", "--media-live-mib", "--media-preprocess-threads"};

// infernix-serve's non-negative int (serve_options.cpp parse_nonnegative_int: strtol, so "00", "+0" and "-0" are 0):
// true for a valid non-zero count. An invalid value is left for the server to refuse, not read as an offload.
bool nonzero_count(const std::string& text) {
    errno            = 0;
    char* end        = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (errno == ERANGE || end == text.c_str() || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        return false;
    }
    return value != 0;
}

// --host-context-mib 0, as infernix-serve reads a size in MiB (serve_options.cpp parse_host_context_mib: decimal digits, a
// fraction allowed): "0", "00", "0.0". Any other text is a size, `auto`, or left for the server to refuse.
bool zero_host_tier(const Args& args) {
    const std::optional<std::string> host = flag_value(args, "--host-context-mib");
    return host && host->starts_with('0') && !host->ends_with('.') && host->find_first_not_of("0.") == std::string::npos &&
           std::count(host->begin(), host->end(), '.') <= 1;
}

bool contains_text(const std::string& text, std::string_view needle) { return text.find(needle) != std::string::npos; }

std::string recipe_of(const ScannedModel& model) { return lower(model.recipe.value_or("")); }

// nvidia/Qwen3.8-Flash-Next-FP4-Local, by its recipe or names.
bool fp4_local(const ScannedModel& model) {
    const std::string text = recipe_of(model) + " " + lower(model.name) + " " + lower(model.file_name);
    return contains_text(text, "fp4-local") || contains_text(text, "fp4_local") || contains_text(text, "fp4local");
}

// Qwen4-35B-A3B's NVFP4 artifacts (RadixArk's or NVIDIA's experts), not the FP8 artifact's block-FP8 experts: the routed experts
// hold most of the model's parameters, so the quantization label names their format.
bool qwen4_35b_nvfp4(const ScannedModel& model) {
    return model.family == "qwen4-35b-a3b" && contains_text(lower(model.quantization.value_or("")), "nvfp4");
}

// --a16-activations has something to change: Inkling's prompt experts (A4R3 on its NVFP4 layers, W8A16 on its MXFP8 ones), the NVFP4 and FP8 layers of NVIDIA's NVFP4 27B,
// Flash-Next's W4A4 experts, Muse Glimmer 1.5's NVFP4 layers and Qwen4-35B-A3B's NVFP4 prompt experts (other artifacts already run 16-bit: the option's
// help).
bool takes_a16(const ScannedModel& model) {
    const std::string formats = recipe_of(model) + " " + lower(model.quantization.value_or(""));
    switch (model_kind(model)) {
    case ModelKind::Inkling2:
    case ModelKind::Mistral5: // its prompt fast paths and head screen
        return true;
    case ModelKind::Qwen35Dense:
        return contains_text(formats, "nvfp4");
    case ModelKind::MuseGlimmer: // its 8-bit weights take 16 bits by themselves
        return !muse_eight_bit(model);
    case ModelKind::FlashNext: {
        // Qwen4-35B-A3B's NVFP4 artifacts run their prompt experts on three A4 terms by default (expert-a4-residual-3), which
        // the option replaces with 16-bit activations; the FP8 artifact's block-FP8 experts already take 16-bit
        // activations (its expert-fp8-pair prompt route stays), so the option changes nothing there.
        if (model.family == "qwen4-35b-a3b") { return qwen4_35b_nvfp4(model); }
        const std::string named = recipe_of(model) + " " + lower(model.name);
        return contains_text(formats, "nvfp4") && !fp4_local(model) && !contains_text(named, "orcarouter") &&
               !contains_text(named, "uncensored");
    }
    default:
        return false;
    }
}

} // namespace

ModelKind model_kind(const ScannedModel& model) {
    if (model.model_type == "qwen3_5_text") { return ModelKind::Qwen35Dense; }
    if (model.model_type == "qwen3_5_moe_text") {
        return model.offloaded_experts ? ModelKind::Qwen35MoeOffloaded : ModelKind::Qwen35Moe;
    }
    if (model.model_type == "qwen4_exp_text" || model.model_type == "qwen4_moe_text") { return ModelKind::FlashNext; }
    if (model.model_type == "inkling2_loop_text") { return ModelKind::Inkling2; }
    if (model.model_type == "mistral_large5") { return ModelKind::Mistral5; }
    if (model.model_type == "muse_glimmer_text") { return ModelKind::MuseGlimmer; }
    return ModelKind::Unknown;
}

bool supports_option(const OptionTable& table, const ScannedModel& model, std::string_view flag) {
    const ModelKind kind = model_kind(model);
    if (kind == ModelKind::Unknown) { return true; }
    // The artifacts whose routed experts offer 4-bit activations as an option: NVIDIA FP4-Local and Qwen4-35B-A3B's
    // NVFP4 artifacts (RadixArk's NVFP4 experts and their static input scales; opt-in, lossier than the 16-bit default;
    // not the FP8 artifact's block-FP8 experts).
    if (flag == "--expert-a4-activations") {
        if (kind == ModelKind::Mistral5) { return model.nano_a4_experts; }
        return kind == ModelKind::FlashNext && (fp4_local(model) || qwen4_35b_nvfp4(model));
    }
    if (flag == "--a16-activations") { return takes_a16(model); }
    if (flag == "--weights") { return !weight_sets(model).empty(); }
    // YaRN raises the context ceiling to the native length times its factor, at most the Engine's 1,048,576 positions
    // (qwen4 TextConfig::context_ceiling): a model whose native length is already that (Qwen4-35B-A3B) has nothing to
    // gain from it.
    if (flag == "--rope-yarn-factor" && model.native_context >= kMaxContextPositions) { return false; }
    // A drafter artifact: what the configure page's drafter field offers (classify_family's accepts_draft_model). A
    // Qwen4-35B-A3B artifact that bundles its DFlash2 drafter takes none.
    if (flag == "--draft-model" && !model.accepts_draft_model) { return false; }
    if (flag == "--lm-head-draft" || flag == "--no-lm-head-draft") {
        // On Inkling its proposal/token_rank parameter, and a drafter it shortlists for (DSpark or a DFlash2 companion:
        // the Engine refuses the flag without one).
        return model.has_proposal && (kind != ModelKind::Inkling2 || model.has_dspark || model.has_draft_companion);
    }
    if (std::find(kNeedsVision.begin(), kNeedsVision.end(), flag) != kNeedsVision.end() && !model.has_vision) {
        return false;
    }
    // The model kind's: infernix-serve's option table.
    const OptionTable::Row* row = table.row(flag);
    return row == nullptr || std::find(row->applies.begin(), row->applies.end(),
                                       table.kind_name(model.model_type, model.offloaded_experts)) != row->applies.end();
}

std::vector<std::string> spec_values(const ScannedModel& model) {
    std::vector<std::string> values = {"off", "auto"};
    if (model.has_mtp) { values.emplace_back("mtp"); }
    if (model_kind(model) == ModelKind::Mistral5) { return values; }
    if (model.has_dflash) { values.emplace_back("dflash"); }
    // A drafter artifact is a DFlash2 companion except on the Qwen3.8-27B, whose is a DSpine drafter, and on
    // Qwen4-35B-A3B, which takes a DSpine2 drafter beside its bundled DFlash2 one (drafter_fits).
    const bool dspine_target = model.family == "qwen3.8-27b" || model.family == "qwen4-35b-a3b";
    if (model.has_dflash2 || (model.accepts_draft_model && model.family != "qwen3.8-27b")) {
        values.emplace_back("dflash2");
    }
    if (model.has_dspark) { values.emplace_back("dspark"); }
    if (model.accepts_draft_model && dspine_target) { values.emplace_back("dspine"); }
    return values;
}

std::vector<std::string> weight_sets(const ScannedModel& model) {
    // A model the launcher does not know is not restricted: infernix-serve is the one to say.
    if (model_kind(model) == ModelKind::Mistral5 || model_kind(model) == ModelKind::Unknown) { return {"dense8", "mixed8", "exact"}; }
    if (model.bf16_dense && model.dense8_default) { return {"dense8", "exact"}; }
    if (model.bf16_dense) { return {"exact", "dense8"}; }
    return {};
}

bool keeps_experts_offloaded(const Args& args) {
    // As the Engine decides residency (qwen4_instance.cpp resident_expert_banks): any of these asks for the
    // offloaded mode; --expert-ram-mib auto and --expert-tail-skip 0 ask for nothing.
    const std::optional<std::string> ram  = flag_value(args, "--expert-ram-mib");
    const std::optional<std::string> skip = flag_value(args, "--expert-tail-skip");
    return has_flag(args, "--expert-csf") || flag_value(args, "--expert-stripe").has_value() ||
           (ram && *ram != "auto") || (skip && nonzero_count(*skip));
}

bool saves_prefix_cache(const Args& args) {
    return !has_flag(args, "--no-prefix-reuse") && !has_flag(args, "--causal-scoring") && !zero_host_tier(args);
}

bool refuses_zero_host_tier(const ScannedModel& model, const Args& args) {
    switch (model_kind(model)) {
    case ModelKind::Qwen35Dense:
    case ModelKind::Qwen35Moe:
    case ModelKind::Qwen35MoeOffloaded:
    case ModelKind::Unknown:
        return false;
    case ModelKind::FlashNext:
    case ModelKind::Inkling2:
    case ModelKind::Mistral5:
    case ModelKind::MuseGlimmer:
        break;
    }
    // A scoring server and one without the cache have no use for the size.
    return zero_host_tier(args) && !has_flag(args, "--no-prefix-reuse") && !has_flag(args, "--causal-scoring");
}

bool supports_context_auto(const ScannedModel& model, const Args& args) {
    // Resident experts (Qwen4-35B-A3B's NVFP4 artifacts) leave the KV pool all the VRAM it may take.
    return model_kind(model) == ModelKind::Unknown || (!model.offloaded_experts && !keeps_experts_offloaded(args));
}

std::vector<std::string> strip_unsupported_options(const OptionTable& table, Args& args, const ScannedModel& model,
                                                   const TakesValue& takes_value) {
    std::vector<std::string> removed;
    if (model_kind(model) == ModelKind::Unknown) { return removed; }
    const auto drop = [&](const std::string& flag) {
        remove_flag(args, flag, takes_value);
        removed.push_back(flag);
    };
    for (std::size_t i = 0; i < args.size();) {
        if (!args[i].starts_with("--")) {
            ++i;
            continue;
        }
        const std::string flag = args[i].substr(0, args[i].find('='));
        if (!supports_option(table, model, flag)) {
            drop(flag); // every occurrence goes, so the walk continues at the same index
        } else {
            ++i;
        }
    }
    if (model_kind(model) != ModelKind::Mistral5 && flag_value(args, "--kv-dtype") == "fp8-blocked") {
        drop("--kv-dtype");
    }
    if (const std::optional<std::string> weights = flag_value(args, "--weights")) {
        const std::vector<std::string> sets = weight_sets(model);
        if (std::find(sets.begin(), sets.end(), *weights) == sets.end()) { drop("--weights"); }
    }
    if (const std::optional<std::string> spec = flag_value(args, "--spec")) {
        const std::vector<std::string> values = spec_values(model);
        if (std::find(values.begin(), values.end(), *spec) == values.end()) { drop("--spec"); }
    }
    if (flag_value(args, "--max-context").value_or("") == "auto" && !supports_context_auto(model, args)) {
        drop("--max-context");
    }
    return removed;
}

nlohmann::json option_support_json(const OptionTable& table, const ScannedModel& model) {
    nlohmann::json unsupported = nlohmann::json::array();
    const auto note = [&](std::string_view flag) {
        if (!supports_option(table, model, flag)) { unsupported.push_back(std::string(flag)); }
    };
    for (const OptionTable::Row& row : table.rows) { note(row.flag); }
    for (const std::string_view flag : kNeedsVision) {
        if (table.row(flag) == nullptr) { note(flag); }
    }
    for (const std::string_view flag : {"--expert-a4-activations", "--a16-activations", "--lm-head-draft"}) {
        note(flag);
    }
    return {{"unsupported", unsupported}, {"spec_values", spec_values(model)}, {"weight_sets", weight_sets(model)},
            {"fp8_blocked", model_kind(model) == ModelKind::Mistral5},
            {"context_auto", supports_context_auto(model)}};
}

} // namespace infernix::launcher
