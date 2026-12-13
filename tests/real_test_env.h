#pragma once

// The environment a real test reads: an artifact, a tokenizer, an optional drafter or table, a probe switch. A
// variable that is set but empty counts as unset (CU-21), so `export INFERNIX_QWEN4_ARTIFACT=` skips a test as an
// unset one does instead of starting it on an empty path; every family reads its variables through these.

#include <cstdio>
#include <cstdlib>

namespace infernix::test {

// The variable's value, or nullptr when it is unset or empty.
inline const char* test_env(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr || *value == '\0' ? nullptr : value;
}

// The artifact `variable` names, or nullptr (after printing the skip reason) when it names none.
inline const char* real_test_artifact(const char* variable) {
    const char* value = test_env(variable);
    if (value == nullptr) { std::printf("skip: %s is not set\n", variable); }
    return value;
}

} // namespace infernix::test
