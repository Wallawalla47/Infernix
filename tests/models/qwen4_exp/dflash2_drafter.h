#pragma once

// The DFlash2 drafter a Qwen4Exp real test runs with: INFERNIX_QWEN4_DFLASH2 names a companion artifact
// (Qwen3.8-Flash-Next's), or "bundled" for the artifact's own (Qwen4-35B-A3B bundles RadixArk's), which an empty
// draft model selects.

#include <string>
#include <string_view>

namespace infernix::test {

[[nodiscard]] inline std::string dflash2_draft_model(const char* named) {
    if (named == nullptr || std::string_view(named) == "bundled") { return {}; }
    return named;
}

} // namespace infernix::test
