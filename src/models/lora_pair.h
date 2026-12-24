#pragma once

// --lora and --dynamic-lora together (docs/lora.md), for every model family: the adapter of every request, and the one that only the requests the gate selects run,
// with it. Each family binds what a start runs through its own bind function; a call then takes one binding or the other.

#include "artifact/peft_lora.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace infernix::models {

// A module path's name in the model, for joining two adapters that may spell it differently; empty for a module that a family merges into the weights at the start.
using LoraModuleKey = std::function<std::string(const std::string&)>;

// "model.language_model." and "model.llm." as "model.", and the output head's names as "lm_head".
[[nodiscard]] std::string lora_module_key(const std::string& module);

// The two adapters as a selected request runs them. Refuses (artifact::ArtifactError) a projection whose ranks together pass the kernels' largest.
[[nodiscard]] std::shared_ptr<const artifact::PeftLoraAdapter> join_adapters(std::shared_ptr<const artifact::PeftLoraAdapter> always_on,
                                                                              std::shared_ptr<const artifact::PeftLoraAdapter> gated, const LoraModuleKey& key);
// Refuses a --dynamic-lora adapter that changes weights which the start rewrites for every request: whole weights, and modules without a key.
void require_gateable(const artifact::PeftLoraAdapter& gated, const LoraModuleKey& key);

template <class Binding>
struct BoundLoras {
    // What every request runs, or under --dynamic-lora a selected one: the gated adapter, joined with the always-on one if there is one.
    std::optional<Binding> lora;
    // With both: the always-on adapter alone, for calls without a selected request.
    std::optional<Binding> always;
};

// `bind(adapter)`: the family's binding of one adapter. An empty path: none.
template <class Bind>
[[nodiscard]] auto bind_loras(const std::filesystem::path& always_on, const std::filesystem::path& gated, const artifact::PeftParts& parts, const LoraModuleKey& key,
                              Bind&& bind) {
    using Adapter = std::shared_ptr<const artifact::PeftLoraAdapter>;
    BoundLoras<decltype(bind(Adapter{}))> out;
    const auto read = [&](const std::filesystem::path& path) { return path.empty() ? Adapter{} : std::make_shared<const artifact::PeftLoraAdapter>(path, parts); };
    const Adapter every = read(always_on), some = read(gated);
    if (some != nullptr) { require_gateable(*some, key); }
    if (every != nullptr && some != nullptr) {
        out.always.emplace(bind(every)); // first: its refusals name it, the joined one's then the gated adapter
        out.lora.emplace(bind(join_adapters(every, some, key)));
    } else if (every != nullptr || some != nullptr) {
        out.lora.emplace(bind(every != nullptr ? every : some));
    }
    return out;
}

} // namespace infernix::models
