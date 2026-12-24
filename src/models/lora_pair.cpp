#include "models/lora_pair.h"

#include "artifact/schema.h"
#include "infernix/ops/lora.h"
#include "models/token_lora.h"

#include <string_view>

namespace infernix::models {

std::string lora_module_key(const std::string& module) {
    if (TokenLora::names_head(module)) { return "lm_head"; }
    for (const std::string_view prefix : {"model.language_model.", "model.llm."}) {
        if (module.starts_with(prefix)) { return "model." + module.substr(prefix.size()); }
    }
    return module;
}

void require_gateable(const artifact::PeftLoraAdapter& gated, const LoraModuleKey& key) {
    const auto refuse = [&](const std::string& module) {
        throw artifact::ArtifactError("LoRA adapter " + gated.weights_path().parent_path().string() + " is refused under --dynamic-lora: it changes '" + module +
                                      "', which Infernix rewrites at startup for every request; --lora takes it");
    };
    if (!gated.whole_weights().empty()) { refuse(gated.whole_weights().front().module); }
    for (const artifact::PeftLoraModule& m : gated.modules()) {
        if (key(m.module).empty()) { refuse(m.module); }
    }
}

std::shared_ptr<const artifact::PeftLoraAdapter> join_adapters(std::shared_ptr<const artifact::PeftLoraAdapter> always_on, std::shared_ptr<const artifact::PeftLoraAdapter> gated,
                                                               const LoraModuleKey& key) {
    auto joined = std::make_shared<const artifact::PeftLoraAdapter>(always_on, gated, key);
    for (const artifact::PeftLoraModule& m : joined->modules()) {
        if (m.always == 0 || m.always == m.rank || m.rank <= static_cast<std::uint32_t>(ops::kLoraMaxRank)) { continue; }
        throw artifact::ArtifactError("LoRA adapters " + always_on->weights_path().parent_path().string() + " (--lora) and " + gated->weights_path().parent_path().string() +
                                      " (--dynamic-lora) do not run together: '" + m.module + "' would take " + std::to_string(m.always) + " and " +
                                      std::to_string(m.rank - m.always) + " ranks, and Infernix takes at most " + std::to_string(ops::kLoraMaxRank) + " on one projection");
    }
    return joined;
}

} // namespace infernix::models
