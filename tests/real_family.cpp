#include "real_family.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::test {
namespace {

struct Member {
    std::string_view name;
    RealTestEntry entry = nullptr;
    bool repeatable     = false; // INFERNIX_REAL_TEST_REPEATABLE
};

std::vector<Member>& registry() {
    static std::vector<Member> tests;
    return tests;
}

const Member* find_member(std::string_view name) {
    const auto found = std::find_if(registry().begin(), registry().end(),
                                    [&](const Member& member) { return member.name == name; });
    return found == registry().end() ? nullptr : &*found;
}

enum class Verdict { Passed, Skipped, Failed };

const char* verdict_name(Verdict verdict) {
    switch (verdict) {
    case Verdict::Passed: return "PASSED";
    case Verdict::Skipped: return "SKIPPED";
    case Verdict::Failed: return "FAILED";
    }
    return "FAILED";
}

// One case: its member name and arguments (argv[0] = the member).
struct Case {
    std::vector<char*> argv;
    std::string label;
};

Verdict run_case(const Case& c) {
    const Member* found = find_member(c.argv.front());
    if (found == nullptr) {
        std::printf("FAIL: no case %s in this executable (--list names them)\n", c.label.c_str());
        return Verdict::Failed;
    }
    std::vector<char*> argv = c.argv;
    argv.push_back(nullptr);
    int code = 1;
    // A case's throw (a refused option, a CUDA error) is a failure with its message, not a silent abort, and the cases
    // after it still run.
    try {
        code = found->entry(static_cast<int>(argv.size() - 1), argv.data());
    } catch (const std::exception& error) {
        std::printf("FAIL: %s: %s\n", c.label.c_str(), error.what());
        code = 1;
    } catch (...) {
        std::printf("FAIL: %s: a non-standard exception\n", c.label.c_str());
        code = 1;
    }
    std::fflush(stdout);
    std::fflush(stderr);
    return code == 0 ? Verdict::Passed : code == 77 ? Verdict::Skipped : Verdict::Failed;
}

} // namespace

RealTestRegistration::RealTestRegistration(const char* name, RealTestEntry entry, bool repeatable) {
    registry().push_back(Member{name, entry, repeatable});
}

int run_real_cases(int argc, char** argv) {
    auto& tests = registry();
    std::sort(tests.begin(), tests.end(), [](const Member& a, const Member& b) { return a.name < b.name; });
    // A name registered twice would run whichever came first for both: refuse the executable (DR-833).
    const auto twin = std::adjacent_find(tests.begin(), tests.end(),
                                         [](const Member& a, const Member& b) { return a.name == b.name; });
    if (twin != tests.end()) {
        std::printf("FAIL: the real case %s is registered twice in this executable\n", std::string(twin->name).c_str());
        return 2;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--list") == 0) {
        for (const Member& member : tests) { std::printf("%s\n", std::string(member.name).c_str()); }
        return 0;
    }
    // Split "<member> [arguments...] [+ <member> [arguments...]]..." into cases.
    std::vector<Case> cases;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "+") == 0) {
            if (cases.empty()) { cases.emplace_back(); } // a leading "+": an empty case, refused below
            cases.emplace_back();
            continue;
        }
        if (cases.empty()) { cases.emplace_back(); }
        cases.back().argv.push_back(argv[i]);
        cases.back().label += (cases.back().label.empty() ? "" : " ") + std::string(argv[i]);
    }
    if (cases.empty() || std::any_of(cases.begin(), cases.end(), [](const Case& c) { return c.argv.empty(); })) {
        std::fprintf(stderr, "usage: %s <case> [arguments...] [+ <case> [arguments...]]... | --list\n",
                     argc > 0 ? argv[0] : "real test family");
        return 2;
    }
    // A member runs at most once a process: its file-scope state (counters, probed options) is set for one run. A
    // repeatable member keeps none.
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const Member* member = find_member(cases[i].argv.front());
        if (member != nullptr && member->repeatable) { continue; }
        for (std::size_t j = 0; j < i; ++j) {
            if (std::strcmp(cases[i].argv.front(), cases[j].argv.front()) == 0) {
                std::fprintf(stderr, "FAIL: %s runs twice in one process (%s, %s)\n", cases[i].argv.front(),
                             cases[j].label.c_str(), cases[i].label.c_str());
                return 2;
            }
        }
    }
    if (cases.size() == 1) {
        const Verdict verdict = run_case(cases.front());
        return verdict == Verdict::Passed ? 0 : verdict == Verdict::Skipped ? 77 : 1;
    }
    std::vector<std::pair<std::string, Verdict>> verdicts;
    for (const Case& c : cases) {
        std::printf("== case %s\n", c.label.c_str());
        const auto start      = std::chrono::steady_clock::now();
        const Verdict verdict = run_case(c);
        const double seconds  = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("-- case %s: %s (%.1f s)\n", c.label.c_str(), verdict_name(verdict), seconds);
        verdicts.emplace_back(c.label, verdict);
    }
    int passed = 0, skipped = 0, failed = 0;
    std::string skipped_names, failed_names;
    for (const auto& [label, verdict] : verdicts) {
        if (verdict == Verdict::Passed) {
            ++passed;
        } else if (verdict == Verdict::Skipped) {
            ++skipped;
            skipped_names += (skipped_names.empty() ? "" : ", ") + label;
        } else {
            ++failed;
            failed_names += (failed_names.empty() ? "" : ", ") + label;
        }
    }
    std::printf("cases: %d passed, %d skipped%s%s%s, %d failed%s%s%s\n", passed, skipped, skipped ? " (" : "",
                skipped_names.c_str(), skipped ? ")" : "", failed, failed ? " (" : "", failed_names.c_str(),
                failed ? ")" : "");
    if (failed > 0) { return 1; }
    return passed == 0 ? 77 : 0;
}

} // namespace infernix::test

int main(int argc, char** argv) {
    // Unbuffered: CTest reads stdout through a pipe, which buffers it whole, so a run killed at its timeout would lose
    // every line it printed, the case it hung in included.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    return infernix::test::run_real_cases(argc, argv);
}
