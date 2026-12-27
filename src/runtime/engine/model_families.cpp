#include "runtime/engine/model_families.h"

#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "runtime/engine/diagnostics.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::runtime {
namespace {

[[nodiscard]] bool may_draft(const EngineOptions& options) noexcept {
    return options.purpose == EnginePurpose::Generation && (options.speculative.backend_auto || options.speculative.backend != SpeculativeBackend::None);
}

// Whether --spec auto looks for a drafter artifact beside the model's.
[[nodiscard]] bool wants_companions(const EngineOptions& options) noexcept {
    const SpeculativeOptions& speculative = options.speculative;
    return speculative.backend_auto && speculative.draft_model.empty() && !options.lossless &&
           options.purpose == EnginePurpose::Generation;
}

// A family that takes its KV format's default from the front ends.
void settle_kv_default(EngineOptions& options) noexcept { options.kv_cache_auto = false; }

} // namespace

// ---- media identities ------------------------------------------------------------------------------------------------

std::vector<PromptMediaItem> media_items_of(const models::qwen3_5::PreparedPrompt& prompt) {
    std::vector<PromptMediaItem> items;
    if (!prompt) { return items; }
    // An item's identity: the leading bytes of its encoded bytes' SHA-256.
    for (const models::qwen3_5::VisionItem& item : models::qwen3_5::PreparedPromptAccess::view(prompt).vision_items) {
        if (item.token_spans.empty()) { continue; }
        std::uint64_t content = 0;
        std::memcpy(&content, item.content_digest.data(), sizeof(content));
        items.push_back({.first_token = static_cast<std::uint32_t>(item.token_spans.front().begin), .content = content});
    }
    return items;
}

std::vector<PromptMediaItem> media_items_of(const models::inkling2::PreparedPrompt& prompt) {
    std::vector<PromptMediaItem> items;
    if (!prompt) { return items; }
    // An image's identity: the prefix-cache key of the images from the first through it.
    const models::inkling2::PreparedPromptData& data = prompt.data();
    for (std::size_t i = 0; i < data.images.size(); ++i) {
        items.push_back({.first_token = data.images[i].first_token,
                         .content     = i < data.image_prefix_keys.size() ? data.image_prefix_keys[i] : 0});
    }
    return items;
}

std::vector<PromptMediaItem> media_items_of(const models::mistral5::PreparedPrompt& prompt) {
    std::vector<PromptMediaItem> items;
    if (!prompt) { return items; }
    for (const auto& item : prompt.data().images) {
        items.push_back({.first_token = item.first_token, .content = item.cumulative_key});
    }
    return items;
}

std::vector<PromptMediaItem> media_items_of(const models::muse_glimmer::PreparedPrompt& prompt) {
    std::vector<PromptMediaItem> items;
    if (!prompt || prompt.data().media == nullptr) { return items; }
    // An item's identity: the prefix-cache key of the items from the first through it.
    const auto& data = prompt.data();
    for (std::size_t i = 0; i < data.media->size() && i < data.media_keys.size(); ++i) {
        items.push_back({.first_token = (*data.media)[i].positions.front(), .content = data.media_keys[i]});
    }
    return items;
}

// ---- Qwen3.5 ---------------------------------------------------------------------------------------------------------

bool Qwen35Family::recognises(const artifact::Reader&) { return false; } // by the others not recognising it

EngineOptions Qwen35Family::normalize(EngineOptions options, const OpenedArtifact& artifact) {
    settle_kv_default(options);
    bool offloaded_experts = false;
    std::optional<models::qwen3_5::BundledDrafters> drafters;
    ArtifactHeads heads;
    std::exception_ptr unreadable = artifact.error;
    if (artifact.reader) {
        try {
            offloaded_experts = artifact_offloads_experts(*artifact.reader);
            drafters          = artifact_drafters(*artifact.reader);
            heads             = artifact_heads(*artifact.reader);
        } catch (const std::exception&) { unreadable = std::current_exception(); }
    }
    constexpr auto kArchitecture = models::Architecture::Qwen3_5;
    validate_engine_options(options, kArchitecture, offloaded_experts);
    if (drafters) {
        resolve_auto_speculative_backend(options, kArchitecture, offloaded_experts, *drafters);
    } else if (options.speculative.backend_auto && options.purpose == EnginePurpose::Generation && unreadable) {
        std::rethrow_exception(unreadable);
    }
    return normalize_engine_options(std::move(options), kArchitecture, offloaded_experts, heads);
}

ConstructedFamily<ModelInstance> Qwen35Family::construct(EngineOptions& options, DeviceContext& device,
                                                         const StartContext& start) {
    const bool tree_auto_requested = options.speculative.draft_tree_auto;
    ConstructedModel made          = construct_model(options, device, start.plan, start.shelf);
    if (start.plan == nullptr && tree_auto_requested && !options.speculative.draft_tree_auto) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "automatic tree verification does not run here (an artifact whose GDN input "
                           "projections are not single FP8, NVFP4 or Q8 parents, fixed speculation, MTP without "
                           "sampled-mtp-drafts or beside adaptive-mtp's draft lengths, or --draft-tokens "
                           "auto's adaptive-dflash widths, which verify chains faster); rounds verify chains");
    }
    return {std::move(made.instance), std::move(made.load), std::move(made.model_metadata)};
}

// ---- Qwen4 -----------------------------------------------------------------------------------------------------------

bool Qwen4Family::recognises(const artifact::Reader& reader) { return artifact_is_qwen4(reader); }

EngineOptions Qwen4Family::normalize(EngineOptions options, const OpenedArtifact& artifact) {
    settle_kv_default(options);
    std::vector<std::filesystem::path> companions;
    bool dspine2_draft_model = false;
    std::optional<models::qwen3_5::BundledDrafters> drafters;
    ArtifactHeads heads;
    std::exception_ptr unreadable;
    try {
        const artifact::Reader& reader        = *artifact.reader;
        const SpeculativeOptions& speculative = options.speculative;
        if (wants_companions(options)) { companions = dflash2_companions_beside(options.artifact_path, reader.directory()); }
        // --spec auto with --draft-model: a DSpine2 drafter artifact (one dspine2 component) or a DFlash2 one.
        if (speculative.backend_auto && !speculative.draft_model.empty()) {
            try {
                dspine2_draft_model = artifact::Reader(speculative.draft_model).directory().components.contains("dspine2");
            } catch (const std::exception&) {} // the load reports an unreadable drafter
        }
        drafters = artifact_drafters(reader);
        heads    = artifact_heads(reader);
    } catch (const std::exception&) { unreadable = std::current_exception(); }
    constexpr auto kArchitecture = models::Architecture::Qwen4;
    validate_engine_options(options, kArchitecture, false);
    if (drafters) {
        resolve_auto_speculative_backend(options, kArchitecture, false, *drafters, companions, dspine2_draft_model);
    } else if (options.speculative.backend_auto && options.purpose == EnginePurpose::Generation && unreadable) {
        std::rethrow_exception(unreadable);
    }
    return normalize_engine_options(std::move(options), kArchitecture, false, heads);
}

ConstructedFamily<Qwen4Instance> Qwen4Family::construct(EngineOptions& options, DeviceContext& device,
                                                        const StartContext& start) {
    // Half the default prompt chunk needs about half its workspace, some hundred MiB that can keep the experts in VRAM on a card of 24 GB.
    // Not on the reproducible routes, whose replies can depend on the chunk.
    const auto narrower_chunk = [](EngineOptions asked) {
        if (asked.prefill_chunk == 0 && asked.fast_paths && asked.purpose == EnginePurpose::Generation) { asked.prefill_chunk = kResidentPrefillChunk / 2; }
        return asked;
    };
    const auto with_resident_experts = [&]() -> ConstructedQwen4 {
        const auto made_with = [&](const EngineOptions& asked, bool head_copy) {
            return construct_qwen4(asked, device, start.plan, start.slot_pool, start.shelf, ResidentExperts::WithRoom, head_copy);
        };
        const auto again = [&] { if (start.plan != nullptr) { *start.plan = {}; } };
        if (options.head_screens && options.purpose == EnginePurpose::Generation) {
            // The output head's copy saves some time and takes some hundred MiB: it is the first thing to go.
            try {
                return made_with(options, true);
            } catch (const ResidentExpertsRefused&) { again(); }
        }
        try {
            return made_with(options, false);
        } catch (const ResidentExpertsRefused&) {
            const EngineOptions narrower = narrower_chunk(options);
            if (narrower.prefill_chunk == options.prefill_chunk) { throw; }
            again();
            ConstructedQwen4 out = made_with(narrower, false);
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "prompts are read %u tokens at a time, not %u: that leaves the routed experts room in VRAM", narrower.prefill_chunk, kResidentPrefillChunk);
            return out;
        }
    };
    ConstructedQwen4 made = [&] {
        try {
            return with_resident_experts();
        } catch (const ResidentExpertsRefused& resident) {
            // The card's size chose resident experts, but what other programs hold now leaves too little
            // room: the offloaded route, which needs less VRAM, is tried before refusing (RX-1076), and planned as it starts.
            const EngineOptions asked = options;
            const std::string context = offload_resident_options(options);
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "the routed experts do not fit in the VRAM that is free now (%s): starting with them offloaded%s",
                               resident.what(), context.c_str());
            const auto both = [&](const std::string& offloaded) {
                return std::string(resident.what()) + "; with the experts offloaded: " + offloaded;
            };
            if (start.plan != nullptr) { *start.plan = {}; }
            try {
                ConstructedQwen4 offloaded = construct_qwen4(options, device, start.plan, start.slot_pool, start.shelf, ResidentExperts::Never);
                if (start.plan != nullptr) {
                    if (!start.plan->fits && resident.runs) { throw std::runtime_error(start.plan->error); }
                    if (!start.plan->fits) { start.plan->error = both(start.plan->error); }
                    else if (asked.max_context_auto) { start.plan->max_context = options.max_context; } // what the start takes for auto
                }
                return offloaded;
            } catch (const std::exception& offloaded) {
                if (!resident.runs) { throw std::runtime_error(both(offloaded.what())); }
                // The small context is better than no server: too little RAM for the experts, say.
                publish_diagnostic(asked.diagnostic_observer, DiagnosticLevel::Warning,
                                   "with the experts offloaded it does not start (%s): they stay in VRAM, beside a small context", offloaded.what());
                options = narrower_chunk(asked);
                if (start.plan != nullptr) { *start.plan = {}; }
                return construct_qwen4(options, device, start.plan, start.slot_pool, start.shelf, ResidentExperts::AnyContext);
            }
        }
    }();
    if (start.plan != nullptr) { return {}; }
    options = std::move(made.options);
    return {std::move(made.instance), std::move(made.load), std::move(made.model_metadata)};
}

// ---- Inkling 2 -------------------------------------------------------------------------------------------------------

bool Inkling2Family::recognises(const artifact::Reader& reader) { return artifact_is_inkling2(reader); }

EngineOptions Inkling2Family::normalize(EngineOptions options, const OpenedArtifact& artifact) {
    settle_kv_default(options);
    bool drafter = false, ranking = false;
    std::vector<std::filesystem::path> companions;
    try {
        drafter = artifact_has_inkling2_drafter(*artifact.reader);
        ranking = artifact.reader->directory().bindings.contains("proposal/token_rank");
        if (wants_companions(options)) {
            companions = inkling2_dflash2_companions_beside(options.artifact_path, artifact.reader->directory());
        }
    } catch (const std::exception&) {} // the load reports it
    return normalize_inkling2_options(std::move(options), drafter, companions, ranking);
}

ConstructedFamily<Inkling2Instance> Inkling2Family::construct(EngineOptions& options, DeviceContext& device,
                                                              const StartContext& start) {
    ConstructedInkling2 made = construct_inkling2(options, device, start.plan, start.shelf);
    if (start.plan == nullptr) { options = std::move(made.options); }
    return {std::move(made.instance), std::move(made.load), std::move(made.model_metadata)};
}

// ---- Mistral 5 Nano --------------------------------------------------------------------------------------------------

bool Mistral5Family::recognises(const artifact::Reader& reader) {
    const auto text = reader.directory().components.find("text");
    if (text == reader.directory().components.end()) { return false; }
    const auto& config = text->second.config;
    return config.value("model_type", "") == "mistral_large5" &&
           config.value("architectures", nlohmann::json{}) == nlohmann::json::array({"MistralLarge5ForCausalLM"});
}

EngineOptions Mistral5Family::normalize(EngineOptions options, const OpenedArtifact& artifact) {
    if (options.kv_cache_auto && options.reference) { options.kv_cache = KvCacheStorage::Fp8Blocked; }
    settle_kv_default(options);
    bool q2_draft = false, indexed = false;
    try {
        if (may_draft(options)) {
            q2_draft             = models::mistral5::has_q2_draft(*artifact.reader);
            const auto& proposal = artifact.reader->directory().component("text").proposal;
            indexed              = proposal && proposal->indexed && proposal->rows == 131072;
        }
    } catch (const std::exception&) {} // the load reports it
    return normalize_mistral5_options(std::move(options), q2_draft, indexed);
}

ConstructedFamily<Mistral5Instance> Mistral5Family::construct(EngineOptions& options, DeviceContext& device,
                                                              const StartContext& start) {
    ConstructedMistral5 made = construct_mistral5(options, device, start.plan, start.shelf);
    return {std::move(made.instance), std::move(made.load), std::move(made.metadata)};
}

// ---- Muse Glimmer 1.5 ------------------------------------------------------------------------------------------------

bool MuseGlimmerFamily::recognises(const artifact::Reader& reader) { return artifact_is_muse_glimmer(reader); }

EngineOptions MuseGlimmerFamily::normalize(EngineOptions options, const OpenedArtifact& artifact) {
    // Its KV default is its own: kv_cache_auto stays for its normalization.
    return normalize_muse_glimmer_options(std::move(options), artifact_has_muse_glimmer_drafter(*artifact.reader),
                                          artifact_has_eight_bit_muse_glimmer(*artifact.reader));
}

ConstructedFamily<MuseGlimmerInstance> MuseGlimmerFamily::construct(EngineOptions& options, DeviceContext& device,
                                                                    const StartContext& start) {
    // Resident, but its weights are not yet a kind the shelf keeps.
    if (start.shelf) { start.shelf->release(); }
    ConstructedMuseGlimmer made = construct_muse_glimmer(options, device, start.plan);
    if (start.plan == nullptr) { options = std::move(made.options); }
    return {std::move(made.instance), std::move(made.load), std::move(made.model_metadata)};
}

// ---- the choice ------------------------------------------------------------------------------------------------------

namespace {

template <class... Families>
ChosenFamily choose(std::type_identity<FamilyList<Families...>>, EngineOptions options) {
    OpenedArtifact artifact;
    try {
        artifact.reader = std::make_unique<artifact::Reader>(options.artifact_path);
    } catch (const std::exception&) { artifact.error = std::current_exception(); }
    typename FamilyList<Families...>::Choice family; // the first
    if (artifact.reader) {
        const auto ask = [&]<class F>(std::type_identity<F> candidate) {
            try {
                if (!F::recognises(*artifact.reader)) { return false; }
            } catch (const std::exception&) { return false; } // a malformed text component: the load reports it
            family = candidate;
            return true;
        };
        (void)(ask(std::type_identity<Families>{}) || ...);
    }
    return std::visit(
        [&]<class F>(std::type_identity<F>) { return ChosenFamily{family, F::normalize(std::move(options), artifact)}; }, family);
}

} // namespace

ChosenFamily choose_family(EngineOptions options) {
    return choose(std::type_identity<ModelFamilies>{}, std::move(options));
}

} // namespace infernix::runtime
