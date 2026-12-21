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

// A tree runs only where its tokens a ms beat the chain's, and the loser is still tried now and then.
void test_trees() {
    using Tree = CopyPolicy::Tree;
    CopyPolicy policy;
    CopyPolicy::Request request;
    require(policy.tree_rate(request, Tree::Copy, 4, 8, 16, 100) == 0 && !policy.take_tree(Tree::Copy, 0, 1),
            "a tree before any round was timed");
    policy.observe_ordinary(request, true, 3, 3, 100, 20.0);
    policy.observe_copy(request, 20, 7, 7, 100, 25.0);
    const auto chain = [&] { return policy.copy_rate(request, 20, 7, 100); };
    const auto tree  = [&] {
        return policy.tree_rate(request, Tree::Copy, CopyPolicy::expected_tokens(request.accept[3], 7), 8, 16, 100);
    };
    require(tree() > 0 && !policy.take_tree(Tree::Copy, tree(), chain()), "an unmeasured wide tree was taken");
    int taken = 0;
    for (int i = 0; i < 400; ++i) {
        if (!policy.take_tree(Tree::Copy, tree(), chain())) { continue; }
        ++taken;
        policy.observe_tree(request, Tree::Copy, 20, 7, 7, 8, 16, 100, 60.0); // slow, and no side path ever wins
    }
    require(taken >= 2 && taken <= 6, "slow trees: " + std::to_string(taken));
    for (int i = 0; i < 40; ++i) { policy.observe_tree(request, Tree::Copy, 20, 7, 2, 8, 16, 100, 26.0); }
    require(request.tree_gain[0] > 2 && policy.take_tree(Tree::Copy, tree(), chain()), "a faster tree was not taken");
    require(request.tree_gain[1] == 1.1, "a copy's tree changed the drafter's");
    const double ordinary = policy.ordinary_rate(request, 100);
    for (int i = 0; i < 40; ++i) { policy.observe_tree(request, Tree::Drafter, 0, 3, 1, 4, 8, 100, 22.0); }
    require(policy.tree_rate(request, Tree::Drafter, request.tokens, 4, 8, 100) > ordinary, "a drafter's tree");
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
        test_trees();
        test_expected_tokens();
        std::puts("PASS copy policy");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
