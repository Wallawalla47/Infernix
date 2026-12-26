#pragma once

// Where a prompt leaves the cached blocks (hybrid-prefix-cache-spec §7.1).
//
//   branch   three prompts that share a long beginning and no snapshot near its end. The second leaves one where it parts from
//            the first, though that cuts one of its calls, and the third starts there. Neither the cut nor the start changes a token.

#include "models/conformance/family_record.h"

#include <cstdint>
#include <string>
#include <utility>

namespace infernix::test::conformance {

inline int branch(const FamilyRecord& family, const char* artifact) {
    Engine engine = start_engine(start_options(family, artifact, 1));
    constexpr std::uint32_t kShared = 3000, kBlocks = kShared / 64 * 64, kOutputs = 24;
    const Tokens shared = prompt(engine, kShared, 5000);
    const auto ending   = [&](int salt) {
        Tokens ids        = shared;
        const Tokens tail = prompt(engine, 2000, salt);
        ids.insert(ids.end(), tail.begin(), tail.end());
        return ids;
    };
    const Tokens second = ending(6000), third = ending(7000);
    const Run second_cold = generate(engine, second, kOutputs, false), third_cold = generate(engine, third, kOutputs, false);
    (void)generate(engine, ending(8000), 1, true);
    const Run parts = generate(engine, second, kOutputs, true);
    int failures    = check(parts.reused + 1024 <= kBlocks && parts.blocks >= kBlocks,
                            "the second prompt shares " + std::to_string(parts.blocks) + " tokens of blocks and starts at " + std::to_string(parts.reused));
    const Run starts = generate(engine, third, kOutputs, true);
    failures += check(starts.reused + 64 >= kBlocks && starts.reused <= kShared, "the third starts where the second parted (" + std::to_string(starts.reused) + ")");
    failures += check(parts.tokens == second_cold.tokens, "the cut changes no token");
    failures += check(starts.tokens == third_cold.tokens, "nor does the start there");
    return failures;
}

} // namespace infernix::test::conformance
