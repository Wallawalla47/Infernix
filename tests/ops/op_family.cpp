#include "ops/op_family.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::test {
namespace {

std::vector<std::pair<std::string_view, OpTestEntry>>& registry() {
    static std::vector<std::pair<std::string_view, OpTestEntry>> tests;
    return tests;
}

} // namespace

OpTestRegistration::OpTestRegistration(const char* name, OpTestEntry entry) {
    registry().emplace_back(name, entry);
}

int run_op_family(int argc, char** argv) {
    auto& tests = registry();
    std::sort(tests.begin(), tests.end());
    // A name registered twice would run whichever came first for both: refuse the executable (DR-833).
    const auto twin = std::adjacent_find(tests.begin(), tests.end(),
                                         [](const auto& a, const auto& b) { return a.first == b.first; });
    if (twin != tests.end()) {
        std::cerr << "FAIL: the op test " << twin->first << " is registered twice in this executable\n";
        return 2;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--list") == 0) {
        for (const auto& [name, entry] : tests) { std::cout << name << '\n'; }
        return 0;
    }
    if (argc >= 2) {
        for (const auto& [name, entry] : tests) {
            if (name != argv[1]) { continue; }
            // An Op's throw (a refused argument, a CUDA error) is a failure with its message, not a silent abort.
            try {
                return entry(argc - 1, argv + 1);
            } catch (const std::exception& error) {
                std::cout.flush();
                std::cerr << "FAIL: " << name << ": " << error.what() << '\n';
                return 1;
            }
        }
    }
    std::cerr << "usage: " << (argc > 0 ? argv[0] : "op test family") << " <test> [arguments...] | --list\n";
    return 2;
}

} // namespace infernix::test

int main(int argc, char** argv) {
    // Unbuffered: CTest reads stdout through a pipe, which buffers it whole, so a test killed at its timeout (a hung
    // kernel) would lose every line it printed, the case it hung in included.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    return infernix::test::run_op_family(argc, argv);
}
