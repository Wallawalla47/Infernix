// The Engine conformance suite: one set of scenarios for every model family, through the public Engine on a real
// artifact. A family is a record in family_record.h; a scenario it does not support is named there with its reason and
// reported as absent. Skips (77) without the family's artifact variable.
//
//   infernix_conformance_real_test FAMILY [SCENARIO...]     (no scenario: all of them but the absent ones)
//
// A scenario named here runs even where the record calls it absent: how an open defect is seen to fail.
//
// Everything runs on the reproducible route, where a request's tokens depend on nothing but the request; `reply`, `next_turn`,
// `tool_hold`, `waiting`, `turn_start`, `turn_start_pass`, `turn_start_paused`, `hold_end`, `side_by_side`, `free_lane` and
// `slow_grammar` run on the default one, where every family keeps replies. `scoring` runs on both.
//
// In every scenario a Program foresees each prefill unit that completes a prompt (Program::prefill_may_complete).

#include "models/conformance/branch.h"
#include "models/conformance/drafting.h"
#include "models/conformance/family_record.h"
#include "models/conformance/images.h"
#include "models/conformance/memory.h"
#include "models/conformance/paused.h"
#include "models/conformance/plan.h"
#include "models/conformance/reply.h"
#include "models/conformance/requests.h"
#include "models/conformance/scoring.h"
#include "models/conformance/side_by_side.h"
#include "models/conformance/slow_grammar.h"
#include "models/conformance/ssd.h"
#include "models/conformance/tool_hold.h"
#include "models/conformance/turn_start.h"
#include "models/conformance/waiting.h"
#include "models/conformance/withdrawal.h"
#include "models/qwen4/resident_experts.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <string_view>
#include <vector>

namespace {

using namespace infernix::test;
using namespace infernix::test::conformance;

struct Scenario {
    std::string_view name;
    int (*run)(const FamilyRecord&, const char* artifact);
};
constexpr Scenario kScenarios[] = {{"withdrawal", withdrawal}, {"requests", requests}, {"branch", branch}, {"paused", paused}, {"paused_prompt", paused_prompt},
                                   {"memory", memory},         {"plan", plan},         {"reply", reply},       {"next_turn", next_turn},
                                   {"tool_hold", tool_hold},   {"waiting", waiting},   {"paused_counts", paused_counts},
                                   {"turn_start", turn_start}, {"turn_start_pass", turn_start_pass}, {"turn_start_paused", turn_start_paused},
                                   {"hold_end", hold_end},     {"packed_rows", packed_rows},
                                   {"side_by_side", side_by_side}, {"free_lane", free_lane}, {"slow_grammar", slow_grammar},
                                   {"images", images},         {"ssd", ssd},           {"drafting", drafting},   {"scoring", scoring},
                                   {"beside_replies", beside_replies}};

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    const auto family = args.empty() ? std::end(kFamilies) : std::ranges::find(kFamilies, args[0], &FamilyRecord::name);
    const auto asked  = [&](std::string_view name) {
        return args.size() == 1 || std::find(args.begin() + 1, args.end(), name) != args.end();
    };
    const bool known = !args.empty() && std::all_of(args.begin() + 1, args.end(), [](std::string_view name) {
        return std::ranges::find(kScenarios, name, &Scenario::name) != std::end(kScenarios);
    });
    if (family == std::end(kFamilies) || !known) {
        std::fprintf(stderr, "usage: infernix_conformance_real_test FAMILY [SCENARIO...]\n  families:");
        for (const FamilyRecord& f : kFamilies) { std::fprintf(stderr, " %s", std::string(f.name).c_str()); }
        std::fprintf(stderr, "\n  scenarios:");
        for (const Scenario& s : kScenarios) { std::fprintf(stderr, " %s", std::string(s.name).c_str()); }
        std::fprintf(stderr, "\n");
        return 2;
    }
    const char* artifact = real_test_artifact(family->artifact_variable);
    if (artifact == nullptr) { return 77; }

    const bool offloaded = !family->absent_offloaded.empty() && !resident_experts(start_options(*family, artifact, 2));
    int failures         = 0;
    for (const Scenario& scenario : kScenarios) {
        if (!asked(scenario.name)) { continue; }
        const std::string name(scenario.name);
        const auto absent_in = [&](std::span<const Absence> list) {
            const auto absent = std::ranges::find(list, scenario.name, &Absence::scenario);
            if (absent == list.end() || args.size() != 1) { return false; }
            std::printf("-- %s: absent, %s\n", name.c_str(), std::string(absent->reason).c_str());
            return true;
        };
        if (absent_in(family->absent) || (offloaded && absent_in(family->absent_offloaded))) { continue; }
        const auto start = std::chrono::steady_clock::now();
        int failed       = 0;
        try {
            failed = scenario.run(*family, artifact);
        } catch (const std::exception& error) {
            infernix::runtime::testing::set_nonfinite_fault(0);
            std::printf("  FAIL %s\n", error.what());
            failed = 1;
        }
        if (failed == kSkipped) {
            std::printf("-- %s: skipped\n", name.c_str());
            continue;
        }
        if (const auto unforeseen = infernix::runtime::testing::unforeseen_prompt_ends().exchange(0); unforeseen != 0) {
            std::printf("  FAIL %llu prompts ended in a unit the Program had said would not end one\n", static_cast<unsigned long long>(unforeseen));
            ++failed;
        }
        failures += failed;
        std::printf("-- %s: %s (%.1f s)\n", name.c_str(), failed == 0 ? "PASSED" : "FAILED",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    return failures == 0 ? 0 : 1;
}
