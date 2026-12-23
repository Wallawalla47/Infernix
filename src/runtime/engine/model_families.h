#pragma once

// The model families the Engine serves: the one list its facade (engine.cpp) dispatches over, at compile time. A new
// family adds a descriptor here (its definitions in model_families.cpp) and its name to ModelFamilies; the ModelFamily
// concept then names what is missing, instead of a feature silently staying off for it.
//
// A descriptor only names what the family already has: its own start-up sequence, options and frontend stay in its
// instance (inkling2_instance.*, ...) and its models/ folder.

#include "artifact/reader.h"
#include "core/device.h"
#include "core/temporary_switches.h"
#include "infernix/engine.h"
#include "infernix/model_kinds.h"
#include "infernix/types/memory.h"
#include "infernix/types/options.h"
#include "infernix/types/request.h"
#include "infernix/types/stats.h"
#include "runtime/contract/sampling.h"
#include "runtime/engine/inkling2_instance.h"
#include "runtime/engine/mistral5_instance.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/model_shelf.h"
#include "runtime/engine/muse_glimmer_instance.h"
#include "runtime/engine/qwen4_instance.h"
#include "runtime/expert_offload/host_slot_pool.h"

#include <concepts>
#include <cstdint>
#include <exception>
#include <memory>
#include <type_traits>
#include <variant>
#include <vector>

namespace infernix::runtime {

// What a start gives its family's construction beside the options.
struct StartContext {
    EnginePlan* plan = nullptr; // Engine::plan: only the plan is made, and no instance
    // A start on an EngineHost: its idle page-locked expert slots and its kept Model.
    std::shared_ptr<expert_offload::HostSlotPool> slot_pool;
    std::shared_ptr<ModelShelf> shelf;
};

template <class InstanceType>
struct ConstructedFamily {
    std::unique_ptr<InstanceType> instance; // null for a plan
    LoadSummary load;
    ModelMetadata model_metadata;
};

// The artifact a start names, opened once for every family's questions. Unreadable: `reader` is null and `error` says why.
struct OpenedArtifact {
    std::unique_ptr<artifact::Reader> reader;
    std::exception_ptr error;
};

// A prompt's media, in order, for the server's prefix-miss report (PreparedPrompt::media_items).
[[nodiscard]] std::vector<PromptMediaItem> media_items_of(const models::qwen3_5::PreparedPrompt& prompt);
[[nodiscard]] std::vector<PromptMediaItem> media_items_of(const models::inkling2::PreparedPrompt& prompt);
[[nodiscard]] std::vector<PromptMediaItem> media_items_of(const models::mistral5::PreparedPrompt& prompt);
[[nodiscard]] std::vector<PromptMediaItem> media_items_of(const models::muse_glimmer::PreparedPrompt& prompt);

// clang-format off
// What a descriptor F names:
//   Instance          its instance: a ModelContract (the Program contract EngineCore asserts), `frontend`, `program`
//   kSwitches         the temporary switches its start reports
//   kTopKLimit        the largest top-k its sampling takes
//   kTakesHostSlots   whether an EngineHost's idle expert slots serve its starts (else a start releases them)
//   kSelectsWinners   whether its scoring selects the best token alone (else ScoreOptions::argmax_only ranks one)
//   kLastUserStates   whether its scoring finds the last user message's end (ScoreOptions::hidden_states_at_last_user_end)
//   recognises        whether the artifact's text component is the family's; may throw on a malformed one
//   normalize         the options its start runs, or a refusal; `artifact` is the opened one
//   construct         its instance (or, with StartContext::plan, the plan alone); `options` become the ones it runs
//   capacity          the longest prompt a request may have
//   shutdown_save     the prefix cache file's save at the stop (empty: none ran)
template <class F>
concept ModelFamily = requires(const artifact::Reader& reader, const OpenedArtifact& artifact, EngineOptions& options,
                               const EngineOptions& running, DeviceContext& device, const StartContext& start,
                               const typename F::Instance& instance,
                               const typename F::Instance::ModelContract::PreparedPrompt& prompt) {
    { F::kSwitches } -> std::convertible_to<temporary_switches::Scope>;
    { F::kTopKLimit } -> std::convertible_to<std::int32_t>;
    { F::kTakesHostSlots } -> std::convertible_to<bool>;
    { F::kSelectsWinners } -> std::convertible_to<bool>;
    { F::kLastUserStates } -> std::convertible_to<bool>;
    { F::recognises(reader) } -> std::same_as<bool>;
    { F::normalize(std::move(options), artifact) } -> std::same_as<EngineOptions>;
    { F::construct(options, device, start) } -> std::same_as<ConstructedFamily<typename F::Instance>>;
    { F::capacity(instance, running) } -> std::same_as<std::uint32_t>;
    { F::shutdown_save(instance).has_value() } -> std::same_as<bool>;
    { media_items_of(prompt) } -> std::same_as<std::vector<PromptMediaItem>>;
    { instance.frontend.sampling_defaults() } -> std::convertible_to<ModelSamplingDefaults>;
};
// clang-format on

// Qwen3.5, dense and MoE (Qwen3.6-27B/35B-A3B, Qwen3.8-27B, Qwen3.5-122B). Also what an artifact no other family
// recognises starts as, so an unreadable or unknown one is refused by its load.
struct Qwen35Family {
    using Instance                        = ModelInstance;
    static constexpr auto kSwitches       = temporary_switches::Scope::Qwen3_5;
    static constexpr auto kTopKLimit      = runtime::kTopKLimit;
    static constexpr bool kTakesHostSlots = false;
    static constexpr bool kSelectsWinners = false;
    static constexpr bool kLastUserStates = true;
    static bool recognises(const artifact::Reader& reader);
    static EngineOptions normalize(EngineOptions options, const OpenedArtifact& artifact);
    static ConstructedFamily<Instance> construct(EngineOptions& options, DeviceContext& device, const StartContext& start);
    static std::uint32_t capacity(const Instance& instance, const EngineOptions&) { return instance.capacity; }
    static auto shutdown_save(const Instance& instance) { return instance.program->hybrid_shutdown_save(); }
};

// Qwen3.8-Flash-Next and Qwen4-35B-A3B.
struct Qwen4Family {
    using Instance                        = Qwen4Instance;
    static constexpr auto kSwitches       = temporary_switches::Scope::Qwen4;
    static constexpr auto kTopKLimit      = runtime::kTopKLimit;
    static constexpr bool kTakesHostSlots = true;
    static constexpr bool kSelectsWinners = false;
    static constexpr bool kLastUserStates = true;
    static bool recognises(const artifact::Reader& reader);
    static EngineOptions normalize(EngineOptions options, const OpenedArtifact& artifact);
    static ConstructedFamily<Instance> construct(EngineOptions& options, DeviceContext& device, const StartContext& start);
    static std::uint32_t capacity(const Instance& instance, const EngineOptions&) { return instance.capacity; }
    static auto shutdown_save(const Instance& instance) { return instance.program->prefix_shutdown_save(); }
};

struct Inkling2Family {
    using Instance                        = Inkling2Instance;
    static constexpr auto kSwitches       = temporary_switches::Scope::Inkling2;
    static constexpr auto kTopKLimit      = runtime::kTopKLimit;
    static constexpr bool kTakesHostSlots = false;
    static constexpr bool kSelectsWinners = true;
    static constexpr bool kLastUserStates = false; // no such readout
    static bool recognises(const artifact::Reader& reader);
    static EngineOptions normalize(EngineOptions options, const OpenedArtifact& artifact);
    static ConstructedFamily<Instance> construct(EngineOptions& options, DeviceContext& device, const StartContext& start);
    static std::uint32_t capacity(const Instance& instance, const EngineOptions&) { return instance.capacity; }
    static auto shutdown_save(const Instance& instance) { return instance.program->prefix_shutdown_save(); }
};

struct Mistral5Family {
    using Instance                        = Mistral5Instance;
    static constexpr auto kSwitches       = temporary_switches::Scope::Mistral5;
    static constexpr auto kTopKLimit      = runtime::kTopKLimit;
    static constexpr bool kTakesHostSlots = false;
    static constexpr bool kSelectsWinners = true;
    static constexpr bool kLastUserStates = true;
    static bool recognises(const artifact::Reader& reader);
    static EngineOptions normalize(EngineOptions options, const OpenedArtifact& artifact);
    static ConstructedFamily<Instance> construct(EngineOptions& options, DeviceContext& device, const StartContext& start);
    static std::uint32_t capacity(const Instance&, const EngineOptions& running) { return running.max_context; }
    static auto shutdown_save(const Instance& instance) { return instance.program->prefix_shutdown_save(); }
};

struct MuseGlimmerFamily {
    using Instance                        = MuseGlimmerInstance;
    static constexpr auto kSwitches       = temporary_switches::Scope::MuseGlimmer;
    static constexpr auto kTopKLimit      = model_kind(OptionModel::MuseGlimmer).maximum_top_k;
    static constexpr bool kTakesHostSlots = false;
    static constexpr bool kSelectsWinners = false;
    static constexpr bool kLastUserStates = true;
    static bool recognises(const artifact::Reader& reader);
    static EngineOptions normalize(EngineOptions options, const OpenedArtifact& artifact);
    static ConstructedFamily<Instance> construct(EngineOptions& options, DeviceContext& device, const StartContext& start);
    static std::uint32_t capacity(const Instance& instance, const EngineOptions&) { return instance.capacity; }
    static auto shutdown_save(const Instance& instance) { return instance.program->prefix_shutdown_save(); }
};

template <ModelFamily... Families>
struct FamilyList {
    // One of the families, as a value.
    using Choice = std::variant<std::type_identity<Families>...>;
    // `Holder<F>` of the family that started, or nothing.
    template <template <class> class Holder>
    using Started = std::variant<std::monostate, Holder<Families>...>;
};

// The first is what an artifact none of the others recognises starts as.
using ModelFamilies = FamilyList<Qwen35Family, Qwen4Family, Inkling2Family, Mistral5Family, MuseGlimmerFamily>;

// The family of a start and the options it runs: defaults that depend on the model (the hybrid prefix cache's, --spec
// auto's drafter) need the artifact's architecture and drafters, read once here. An unreadable artifact is reported by
// the Qwen3.5 model construction, after option validation, or here when --spec auto needs its drafters.
struct ChosenFamily {
    ModelFamilies::Choice family;
    EngineOptions options;
};
[[nodiscard]] ChosenFamily choose_family(EngineOptions options);

} // namespace infernix::runtime
