// The beginning that scoring windows share (models/score_beginning.h): a window that goes on from the kept state is cut into the calls,
// with the tokens, that it has alone, and one context before many continuations is computed once.
#include "models/score_beginning.h"

#include <algorithm>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace infernix::models;
using infernix::TokenId;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

struct Request {
    std::vector<TokenId> tokens;
    std::uint32_t first_target = 1;
    bool shared_prompt         = false;
    std::uint64_t kind         = 0;
    std::optional<std::uint32_t> read_at;

    [[nodiscard]] ScoreWindow window() const {
        return {.tokens = tokens, .first_target = first_target, .read_at = read_at.value_or(first_target - 1U),
                .prompt_end = score_prompt_end(first_target, shared_prompt), .kind = kind};
    }
};

// A sequence state is what computed it: each call's end and tokens. Every position's key is its call's.
struct Machine {
    std::uint32_t chunk;
    ScoreBeginning beginning{chunk};
    std::uint64_t state = 0, kept = 0;
    std::vector<std::uint64_t> keys = std::vector<std::uint64_t>(1U << 14);
    std::uint64_t computed = 0;

    static std::uint64_t mix(std::uint64_t h, std::uint64_t v) { return (h ^ v) * 0x9e3779b97f4a7c15ULL + (h >> 29U); }

    std::vector<std::uint64_t> run(const Request& request, const Request* next, bool fails = false) {
        const ScoreWindow window = request.window();
        std::optional<ScoreWindow> after;
        if (next != nullptr) { after = next->window(); }
        const auto plan = beginning.begin(window, after ? &*after : nullptr);
        check(plan.resumed <= window.limit(), "a position whose result is returned was not computed");
        state = plan.resumed != 0 ? kept : mix(request.kind + 1, 7);
        for (std::uint32_t at = plan.resumed; at < window.fed();) {
            if (at == plan.save && plan.save != 0) {
                kept = state;
                beginning.saved(at);
            }
            const std::uint32_t width = beginning.call(window, at);
            check(width != 0 && width <= chunk, "a call is as wide as the chunk at most");
            for (std::uint32_t i = 0; i < width; ++i) { state = mix(state, static_cast<std::uint64_t>(request.tokens[at + i])); }
            state = mix(state, width);
            for (std::uint32_t i = 0; i < width; ++i) { keys[at + i] = mix(state, i); }
            at += width;
            computed += width;
            if (fails && at >= window.fed() / 2) {
                state = 0; // whatever it was
                return {};
            }
        }
        beginning.finish(window);
        std::vector<std::uint64_t> out(keys.begin(), keys.begin() + window.fed()); // what the last call attended
        out.push_back(state);
        return out;
    }
};

std::vector<std::uint64_t> alone(std::uint32_t chunk, const Request& request) { return Machine{chunk}.run(request, nullptr); }

// A window that takes no part (an image, a gated prompt): it overwrites the state and the keys.
void stranger(Machine& machine) {
    machine.beginning.drop();
    machine.state = 0;
    std::ranges::fill(machine.keys, std::uint64_t{0});
}

std::vector<TokenId> text(std::mt19937& random, std::size_t count) {
    std::vector<TokenId> out(count);
    for (auto& t : out) { t = static_cast<TokenId>(random() % 1000); }
    return out;
}

// Contexts, questions behind them and continuations in a random order, some windows failing half-way.
void random_windows() {
    std::mt19937 random(5);
    for (const std::uint32_t chunk : {100U, 128U, 512U, 1500U, 2048U, 4096U, 16384U}) {
        std::vector<std::vector<TokenId>> contexts;
        for (const std::size_t n : {200U, 1100U, 1500U, 2048U, 4500U, 9000U}) { contexts.push_back(text(random, n)); }
        contexts.push_back(contexts.back());
        contexts.back().resize(5000);
        std::vector<Request> requests;
        for (int i = 0; i < 400; ++i) {
            Request r;
            r.tokens = contexts[random() % contexts.size()];
            if (random() % 3 == 0) {
                const auto question = text(random, 1 + random() % 1400);
                r.tokens.insert(r.tokens.end(), question.begin(), question.end());
            }
            r.first_target    = static_cast<std::uint32_t>(random() % 7 == 0 ? 1 + random() % r.tokens.size() : r.tokens.size());
            r.shared_prompt   = random() % 5 != 0;
            r.kind            = random() % 9 == 0 ? 1 : 0;
            if (random() % 11 == 0) { r.read_at = static_cast<std::uint32_t>(random() % r.first_target); }
            const auto answer = text(random, 1 + random() % 60);
            r.tokens.insert(r.tokens.end(), answer.begin(), answer.end());
            for (std::uint32_t repeat = 1 + random() % 3; repeat != 0; --repeat) { requests.push_back(r); }
        }
        Machine machine{chunk};
        bool same = true;
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const Request* next = i + 1 < requests.size() && random() % 2 == 0 ? &requests[i + 1] : nullptr;
            if (random() % 17 == 0) { stranger(machine); }
            if (random() % 13 == 0) {
                (void)machine.run(requests[i], next, true);
                continue;
            }
            same = same && machine.run(requests[i], next) == alone(chunk, requests[i]);
        }
        check(same, "chunk " + std::to_string(chunk) + ": a window is not computed as it is alone");
    }
}

// The tokens that `requests` compute one after the other, each seeing the next one or not.
std::uint64_t computed(std::uint32_t chunk, const std::vector<Request>& requests, bool waiting) {
    Machine machine{chunk};
    for (std::size_t i = 0; i < requests.size(); ++i) {
        (void)machine.run(requests[i], waiting && i + 1 < requests.size() ? &requests[i + 1] : nullptr);
    }
    return machine.computed;
}

void many_continuations() {
    std::mt19937 random(6);
    const auto context = text(random, 3000);
    const auto with    = [&](std::vector<TokenId> tail, std::uint32_t first, bool shared) {
        Request r{.tokens = context, .first_target = first, .shared_prompt = shared};
        r.tokens.insert(r.tokens.end(), tail.begin(), tail.end());
        return r;
    };
    std::vector<Request> answers, questions, windows;
    for (int i = 0; i < 4; ++i) {
        answers.push_back(with(text(random, 21), 3000, true));
        questions.push_back(with(text(random, 621), 3601, true));
        windows.push_back(with(text(random, 1000), 1, false));
    }
    // 2,944 is the context's last call end: 3,020 tokens fed by the first, 76 by each of the others.
    for (const bool waiting : {false, true}) {
        check(computed(2048, answers, waiting) == 3020 + 3 * 76, "one prompt, four answers: the prompt is computed once");
    }
    // Four questions behind one context: only a multiple of the chunk is a call end of them all. The second one keeps it, where
    // the first one cannot see the second.
    check(computed(1024, questions, true) == 3620 + 3 * (3620 - 2048), "one context, four questions: from the second one on");
    check(computed(1024, questions, false) == 2 * 3620 + 2 * (3620 - 2048), "one context, four questions: from the third one on");
    check(computed(1024, windows, false) == 4 * 3999, "a window whose first token counts takes nothing");
}

void prompt_ends() {
    check(score_prompt_end(1025, true) == 1024 && score_prompt_end(1024, true) == 0 && score_prompt_end(3001, true) == 2944 &&
              score_prompt_end(3001, false) == 0 && score_prompt_end(1, true) == 0,
          "the prompt's last multiple of 128 tokens, from 1,024 on");
}

} // namespace

int main() {
    prompt_ends();
    many_continuations();
    random_windows();
    if (failures == 0) { std::cout << "score beginning: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
