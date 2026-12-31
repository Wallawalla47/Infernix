#pragma once

// Where a prompt leaves the cached blocks (hybrid-prefix-cache-spec §7.1).
//
//   branch   three prompts that share a long beginning and no snapshot near its end. The second leaves one where it parts from
//            the first (at the preceding grid point on Qwen4), and the third resumes there. Both replies match cold runs.

#include "models/conformance/family_record.h"

#include <cstdint>
#include <string>
#include <utility>

namespace infernix::test::conformance {

inline int branch(const FamilyRecord& family, const char* artifact) {
    // FreeCacheResume can change reduction order. Test exact agreement on
    // the reproducible route, whose Qwen4 snapshots lie on the prefill grid.
    auto options = start_options(family, artifact, 1);
    options.fast_path_candidates.clear();
    Engine engine = start_engine(options);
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
    const auto boundary = family.free_resume ? kBlocks / options.prefill_chunk * options.prefill_chunk : kBlocks;
    failures += check((family.free_resume ? starts.reused == boundary : starts.reused + 64 >= boundary && starts.reused <= kShared), "the third starts where the second parted (" + std::to_string(starts.reused) + ")");
    failures += check(parts.tokens == second_cold.tokens, "sharing the branch changes no token");
    failures += check(starts.tokens == third_cold.tokens, "nor does the start there");
    return failures;
}

} // namespace infernix::test::conformance
