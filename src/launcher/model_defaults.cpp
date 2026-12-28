#include "launcher/model_defaults.h"

#include "launcher/option_support.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <string>

namespace infernix::launcher {
namespace {

// The artifact's file name without its extension and part numbering.
std::string stem_of(const ScannedModel& model) {
    std::string stem = path_utf8(model.path.stem());
    const std::size_t of = stem.rfind("-of-");
    if (of != std::string::npos && of >= 6 && stem[of - 6] == '-') { stem.resize(of - 6); }
    return stem;
}

} // namespace

const ScannedDrafter* best_drafter(const LibraryScan& scan, const ScannedModel& model) {
    const ScannedDrafter* best = nullptr;
    for (const ScannedDrafter& drafter : scan.drafters) {
        if (std::find(drafter.compatible_models.begin(), drafter.compatible_models.end(), model.key) ==
            drafter.compatible_models.end()) {
            continue;
        }
        // DSpine is an opt-in for long agent and coding sessions (4-10 % slower on short chats), and DSpine2 an
        // opt-in for long contexts at one request (12-23 % slower than Qwen4-35B-A3B's bundled DFlash2 on short prompts,
        // docs/maintainer/dspine2.md): never a default.
        if (drafter.kind == "dspine" || drafter.kind == "dspine2") { continue; }
        // Nor a companion where the artifact brings its own DFlash2 drafter: the user may choose it.
        if (model.has_dflash2) { continue; }
        // Several copies of compatible drafters: the newest file.
        if (best == nullptr || drafter.modified > best->modified) { best = &drafter; }
    }
    return best;
}

const ScannedNgramVolume* best_ngram_volume(const LibraryScan& scan, const ScannedModel& model) {
    const ScannedNgramVolume* best = nullptr;
    int best_rank                  = 0;
    for (const ScannedNgramVolume& volume : scan.ngram_volumes) {
        const std::optional<int> rank = ngram_rank(model, volume);
        if (!rank) { continue; }
        if (best == nullptr || *rank < best_rank) {
            best      = &volume;
            best_rank = *rank;
        }
    }
    return best;
}

Args default_args(const OptionTable& table, const LibraryScan& scan, const ScannedModel& model) {
    Args args;
    // Only what this model takes (option_support.h).
    const auto add = [&](std::string_view flag, std::string_view value = {}) {
        if (!supports_option(table, model, flag)) { return; }
        args.emplace_back(flag);
        if (!value.empty()) { args.emplace_back(value); }
    };
    if (model_kind(model) == ModelKind::Mistral5) {
        // 256K of INT8 KV takes 492 of 7,709 expert frames: decode -1.5 and -2.5 % (2026-12-20, two prompts).
        add("--max-context", "262144");
        add("--max-concurrency", "1");
        add("--kv-capacity", "auto");
        add("--kv-dtype", "int8");
        add("--spec", model.has_mtp ? "auto" : "off");
        if (model.has_mtp) { add("--draft-tokens", "auto"); }
        add("--pending-timeout-ms", "900000");
        return args;
    }
    const bool inkling               = model_kind(model) == ModelKind::Inkling2;
    const bool has_drafter_component = model.has_mtp || model.has_dflash || model.has_dflash2;

    if (model.family == "qwen3.8-flash-next" || (model.family == "qwen4-35b-a3b" && model.offloaded_experts)) {
        // Offloaded experts (Flash-Next's, the FP8 35B's): the KV pool grows into the expert frames as contexts need it.
        add("--max-context", "262144");
    } else if (model.family == "qwen3.8-27b" || model.family == "qwen3.6-27b" || model.family == "qwen4-35b-a3b" ||
               inkling || model_kind(model) == ModelKind::MuseGlimmer) {
        // Every KV page stays on the GPU: infernix-serve sizes the context at startup to the largest the KV
        // cache holds beside the weights and the headroom (2026-11-14, a headless 32 GB RTX 5090 with the 22 GB
        // NVIDIA NVFP4 artifact, INT8 KV, two lanes, DFlash2: 256,896 tokens, the whole KV pool). Inkling 2's lanes
        // share its pool the same way, as do Qwen4-35B-A3B's beside its resident experts, and a fixed default could
        // exceed the card.
        add("--max-context", "auto");
    } else if (model.native_context != 0) {
        add("--max-context", std::to_string(std::min<std::uint64_t>(model.native_context, 262144)));
    }
    add("--max-concurrency", "2");
    add("--kv-dtype", "int8");

    // Speculative decoding: the Engine picks the drafter measured fastest for the artifact.
    // Inkling 2's DFlash2 companion only for an artifact without the bundled DSpark drafter, which won the agentic replay
    // against it (2026-11-26, docs/inkling2-mini.md); the user may still choose it (--draft-model).
    const ScannedDrafter* drafter =
        model.accepts_draft_model && !(inkling && model.has_dspark) ? best_drafter(scan, model) : nullptr;
    // Inkling 2: auto drafts with DSpark when the artifact bundles it, else with a companion, else plainly.
    if (has_drafter_component || drafter != nullptr || inkling) {
        add("--spec", "auto");
        add("--draft-tokens", "auto");
    }
    if (drafter != nullptr) { add("--draft-model", path_utf8(drafter->path)); }
    if (model.family == "qwen3.8-27b" && model.has_dflash2) { add("--ngram-draft-tokens", "auto"); }

    if (model.needs_ngram_volume && !model.own_ngram_volume) {
        if (const ScannedNgramVolume* volume = best_ngram_volume(scan, model)) {
            add("--ngram-volume", path_utf8(volume->path));
        }
    }

    add("--preserve-thinking");
    add("--tolerant-tool-calls", "on");
    // Agent clients queue several requests; let them wait for a lane instead of failing.
    add("--pending-timeout-ms", "900000");
    return args;
}

std::string default_alias(const LibraryScan& scan, const ScannedModel& model,
                          const std::map<std::string, std::string>& reserved) {
    // Every earlier model's alias is taken first, by the same rule, so one name is never given twice (a model called
    // "Foo-2" keeps that name against the second "Foo"); names compare as the launcher's lookup does, without case.
    // Another artifact's configuration's explicit id is taken throughout.
    std::set<std::string> taken;
    const auto alias_for = [&taken, &reserved](const ScannedModel& one) {
        const auto unavailable = [&](const std::string& alias) {
            const std::string key = lower(alias);
            if (taken.contains(key)) { return true; }
            const auto held = reserved.find(key);
            return held != reserved.end() && held->second != one.key;
        };
        const std::string base = stem_of(one);
        std::string alias      = base;
        for (int index = 2; unavailable(alias); ++index) { alias = base + "-" + std::to_string(index); }
        taken.insert(lower(alias));
        return alias;
    };
    for (const ScannedModel& other : scan.models) {
        if (&other == &model || other.key == model.key) { break; }
        (void)alias_for(other);
    }
    return alias_for(model);
}

} // namespace infernix::launcher
