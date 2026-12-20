// The choice between a copy from the request's history and its ordinary round (runtime/speculative/copy_policy.h): no copy
// before an ordinary round is timed, long copies where they are accepted and cheap, none where they are rejected or cost
// more than they give, contexts timed apart, and both rounds still probed while copies win.

#include "runtime/speculative/copy_policy.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

using infernix::runtime::speculative::CopyPolicy;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

void test_first_round() {
    CopyPolicy policy;
    CopyPolicy::Request request;
    require(policy.choose(request, 40, 7, 100) == 0, "a copy before any ordinary round was timed");
    policy.observe_ordinary(request, false, 1, 2, 100, 20.0);
    require(policy.choose(request, 40, 0, 100) == 0, "a copy of nothing");
    require(policy.choose(request, 40, 7, 100) == 7, "an accepted cheap copy was not taken whole");
    require(policy.choose(request, 40, 3, 100) == 3, "a copy longer than its source");
    require(policy.choose(request, 40, 7, 5000) == 0, "a context took another context's times");
}

// Copies always rejected: the policy stops taking them.
void test_rejected() {
    CopyPolicy policy;
    CopyPolicy::Request request;
    policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
    int copies = 0;
    for (int i = 0; i < 200; ++i) {
        const int k = policy.choose(request, 20, 7, 100);
        if (k != 0) {
            ++copies;
            policy.observe_copy(request, 20, k, 0, 100, 30.0);
        } else {
            policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
        }
    }
    require(copies > 0 && copies < 20, "rejected copies: " + std::to_string(copies));
}

// Copies always accepted at 1 ms a draft over a 20 ms round: long copies, with both kinds of probe.
void test_accepted() {
    CopyPolicy policy;
    CopyPolicy::Request request;
    policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
    int full = 0, ordinary = 0;
    for (int i = 0; i < 160; ++i) {
        const int k = policy.choose(request, 20, 7, 100);
        if (k == 0) {
            ++ordinary;
            policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
            continue;
        }
        full += k == 7;
        policy.observe_copy(request, 20, k, k, 100, 20.0 + k);
    }
    require(full > 120 && ordinary >= 15 && ordinary <= 25,
            "accepted copies: " + std::to_string(full) + " whole, " + std::to_string(ordinary) + " ordinary rounds");
}

// A verified draft costs nearly a round (every expert misses): an ordinary round of two tokens is faster than any copy.
void test_expensive() {
    CopyPolicy policy;
    CopyPolicy::Request request;
    policy.observe_ordinary(request, true, 1, 2, 100, 20.0);
    for (int k = 1; k <= 7; ++k) { policy.observe_copy(request, 20, k, k, 100, 20.0 + 30.0 * k); }
    require(policy.choose(request, 20, 7, 100) == 0, "a copy slower than the ordinary round was taken");
}

void test_expected_tokens() {
    require(CopyPolicy::expected_tokens(1.0, 7) == 8.0 && CopyPolicy::expected_tokens(0.0, 7) == 1.0 &&
                std::abs(CopyPolicy::expected_tokens(0.5, 2) - 1.75) < 1e-12,
            "expected tokens");
}

} // namespace

int main() {
    try {
        test_first_round();
        test_rejected();
        test_accepted();
        test_expensive();
        test_expected_tokens();
        std::puts("PASS copy policy");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
