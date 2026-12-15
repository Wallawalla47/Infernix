// GenerationService::score's preparation control (RX-307) on a real causal-scoring server of a Qwen4 artifact: a raw
// prompt and continuation are tokenized under the request's disconnect predicate and --pending-timeout-ms deadline.
//   - control: a request that is never cancelled scores (the predicate is read before the preparation, between the
//     prompt and the continuation, after it, then by the score queue);
//   - a disconnect seen at the second or third read (between the prompt and the continuation, after the continuation)
//     answers 499 client_disconnected, with no further read (the request never reaches the score queue, which reads
//     it too) and nothing left behind: the next score equals the control's;
//   - a deadline already passed at the first check answers 503 request_queue_timeout (the predicate's first read
//     outlasts it), and one that passes between the prompt and the continuation does too;
//   - the request slots come back: more requests than --max-pending-requests (4) complete one after another.
// Skips (77) unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact.
//
//   INFERNIX_QWEN4_ARTIFACT=out.infernix [INFERNIX_QWEN4_NGRAM=v.ngram] infernix_qwen4_score_service_real_test

#include "real_test_env.h"
#include "serve/generation_service.h"
#include "serve/score.h"
#include "serve/serve_options.h"

#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace infernix::serve;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

ScoreRequest make_request() {
    ScoreRequest request;
    request.apply_chat_template = false;
    request.prompt              = "The quick brown fox jumps over the lazy dog. Then it";
    request.continuation        = " runs away into the forest.";
    request.top_k               = 2;
    return request;
}

struct Result {
    int status = 0;
    std::string code;
    ScoreOutcome outcome;
};

// Scores with a predicate whose n-th read (1-based) runs `at_read`; every read is counted.
Result run(GenerationService& service, std::size_t& reads, const std::function<bool(std::size_t)>& at_read) {
    reads = 0;
    Result result;
    try {
        result.outcome = service.score(make_request(), [&] { return at_read(++reads); });
        result.status  = 200;
    } catch (const ApiException& error) {
        result.status = error.error().status;
        result.code   = error.error().code;
    }
    return result;
}

bool same_scores(const ScoreOutcome& a, const ScoreOutcome& b) {
    if (a.target_ids.size() != b.target_ids.size() || a.target_ids.empty()) { return false; }
    return a.target_ids == b.target_ids && a.logprobs == b.logprobs;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr) {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    try {
        std::vector<std::string> arguments{"infernix-serve",       artifact,           "--causal-scoring",
                                           "--max-context",        "256",              "--pending-timeout-ms",
                                           "1000",                 "--max-pending-requests", "4"};
        // A table-backed artifact (the 35B, Flash-Next) needs its n-gram volume, as the other Qwen4 real tests pass it.
        if (const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM"); ngram != nullptr && *ngram != '\0') {
            arguments.insert(arguments.end(), {"--ngram-volume", ngram});
        }
        std::vector<char*> argv;
        for (std::string& argument : arguments) { argv.push_back(argument.data()); }
        GenerationService service(parse_serve_options(static_cast<int>(argv.size()), argv.data()));

        std::size_t reads  = 0;
        const Result control = run(service, reads, [](std::size_t) { return false; });
        check(control.status == 200 && !control.outcome.target_ids.empty(), "control: an uncancelled score completes");
        check(reads >= 4, "control: the predicate is read before, between and after the preparation and by the queue (" +
                              std::to_string(reads) + " reads)");

        for (const std::size_t at : {std::size_t{2}, std::size_t{3}}) {
            const Result cancelled = run(service, reads, [&](std::size_t n) { return n == at; });
            check(cancelled.status == 499 && cancelled.code == "client_disconnected",
                  "a disconnect at read " + std::to_string(at) + " answers 499");
            check(reads == at, "no read after the disconnect: the request never reached the score queue (" +
                                   std::to_string(reads) + " reads)");
            const Result next = run(service, reads, [](std::size_t) { return false; });
            check(next.status == 200 && same_scores(next.outcome, control.outcome),
                  "the score after a disconnect at read " + std::to_string(at) + " equals the control's");
        }

        for (const std::size_t at : {std::size_t{1}, std::size_t{2}}) {
            const Result expired = run(service, reads, [&](std::size_t n) {
                if (n == at) { std::this_thread::sleep_for(std::chrono::milliseconds(1100)); }
                return false;
            });
            check(expired.status == 503 && expired.code == "request_queue_timeout",
                  "a deadline passed at read " + std::to_string(at) + " answers 503 request_queue_timeout");
            check(reads == at, "no further read after the expiry (" + std::to_string(reads) + " reads)");
        }

        bool all_complete = true;
        for (int i = 0; i < 6; ++i) {
            all_complete = all_complete && run(service, reads, [](std::size_t) { return false; }).status == 200;
        }
        check(all_complete, "the request slots are all back: six more scores complete");
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("%s\n", failures == 0 ? "all checks passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}
