// A --causal-scoring server over loopback HTTP: its generation routes refuse (501 generation_not_enabled) before
// anything runs, POST /v1/score answers through the backend, and a generation server refuses /v1/score (501
// scoring_not_enabled). No Engine: the backends stand in for GenerationService (the scores themselves are
// Engine::score_tokens', perplexity's path).
#include "http_loopback_harness.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace infernix::serve;
using infernix::serve::test::LoopbackBackend;
using infernix::serve::test::LoopbackServer;

constexpr const char* kModel = "scoring-test-model";

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

// A causal-scoring Engine's backend: nothing generates, and /v1/score returns one canned position.
class ScoringBackend final : public LoopbackBackend {
public:
    ScoringBackend() : LoopbackBackend(kModel) { options_.purpose = infernix::EnginePurpose::CausalScoring; }

    const infernix::EngineOptions& engine_options() const override { return options_; }

    GenerationOutcome run(PreparedRequest&, const StreamSink*, std::function<bool()>) override {
        ++generations;
        throw std::logic_error("a scoring server generated");
    }

    ScoreOutcome score(const ScoreRequest& request, std::function<bool()>) override {
        last_continuation = request.continuation;
        return canned_outcome(request);
    }

    // The flat result the route serializes: the first target twice (a repeated token names one string), top_k
    // alternatives per position that repeat ids across positions, a token whose bytes are not UTF-8 (a fragment), one
    // with characters the JSON escapes, hidden states and a gate decision on request.
    static ScoreOutcome canned_outcome(const ScoreRequest& request) {
        ScoreOutcome outcome;
        outcome.top_k         = request.top_k;
        outcome.prompt_tokens = 5;
        outcome.target_ids    = {11, 12, 11};
        outcome.logprobs      = {-0.25F, -3.0F, -0.1F};
        outcome.texts.set(11, " Paris");
        outcome.texts.set(12, "say \"hi\"\n\xC3");
        outcome.texts.set(13, "caf\xC3\xA9 \xF0\x9F\x98\x80");
        outcome.texts.set(14, "\\ \x01 \xE2\x82");
        for (std::size_t position = 0; position < outcome.target_ids.size(); ++position) {
            for (std::uint32_t k = 0; k < request.top_k; ++k) {
                outcome.top_ids.push_back(static_cast<infernix::TokenId>(11 + (position + k) % 4));
                outcome.top_logprobs.push_back(-0.5F * static_cast<float>(k + 1));
            }
        }
        if (request.hidden_states) {
            outcome.hidden_states       = {0.5F, -1.25F, 0.0078125F, 3.0F, -0.375F, 1024.0F};
            outcome.hidden_state_layers = 2;
        }
        if (request.apply_chat_template) {
            outcome.chat_template_applied = true;
            outcome.enable_thinking       = false;
            outcome.ablation_gate         = infernix::AblationGateDecision{.score = 1.5, .threshold = 2.0, .cut = false};
        }
        return outcome;
    }

    int generations = 0;
    std::string last_continuation;

private:
    infernix::EngineOptions options_;
};

// A generation server's backend: /v1/score keeps GenerationBackend's refusal.
class GeneratingBackend final : public LoopbackBackend {
public:
    GeneratingBackend() : LoopbackBackend(kModel) {}

    GenerationOutcome run(PreparedRequest&, const StreamSink*, std::function<bool()>) override {
        GenerationOutcome outcome;
        outcome.text              = "hello";
        outcome.prompt_tokens     = 8;
        outcome.completion_tokens = 1;
        return outcome;
    }
};

// RX-57: a decision reads its evidence once. The backend's resolution turns each URL into bytes that differ per
// call (a URL whose response changes); every question must then carry the bytes of the one call.
class EvidenceBackend final : public LoopbackBackend {
public:
    EvidenceBackend() : LoopbackBackend(kModel) {}

    std::vector<infernix::TokenId> tokenize_text(std::string_view text) const override {
        return {static_cast<infernix::TokenId>(std::hash<std::string_view>{}(text) % 100000)};
    }

    // The service's own selection (read_media_sources_once) over a read that refuses an empty source as
    // media_acquire::acquire_bytes does.
    void resolve_media_sources(std::vector<ContentPart>& parts, std::function<bool()>,
                               std::chrono::steady_clock::time_point deadline) const override {
        ++resolutions;
        evidence_deadline = deadline;
        read_media_sources_once(parts, [this](const infernix::product::media_acquire::Source& source) {
            if (source.value.empty()) { throw std::invalid_argument("media source is empty"); }
            const std::string body = "image read " + std::to_string(resolutions);
            return std::vector<std::uint8_t>(body.begin(), body.end());
        });
    }

    PreparedRequest prepare(const GenerationRequest& request, GenerationConsumerMode mode,
                            infernix::GenerationObservationOptions observation,
                            std::function<bool()> cancelled) const override {
        question_deadlines.push_back(request.pending_deadline);
        first_token_observed.push_back(static_cast<bool>(observation.first_token));
        for (const ChatTurn& turn : request.messages) {
            for (const ContentPart& part : turn.content) {
                if (part.kind == ContentKind::Image) { images.push_back(part.source); }
            }
        }
        return LoopbackBackend::prepare(request, mode, std::move(observation), std::move(cancelled));
    }

    GenerationOutcome run(PreparedRequest&, const StreamSink*, std::function<bool()>) override {
        std::this_thread::sleep_for(run_delay);
        return {};
    }

    std::chrono::milliseconds run_delay{0};
    mutable std::vector<bool> first_token_observed;
    mutable int resolutions = 0;
    mutable std::vector<infernix::product::media_acquire::Source> images;
    mutable std::chrono::steady_clock::time_point evidence_deadline{};
    mutable std::vector<std::optional<std::chrono::steady_clock::time_point>> question_deadlines;
};

Json chat_body() {
    return Json{{"model", kModel}, {"max_tokens", 4}, {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}};
}

Json score_body() {
    return Json{{"model", kModel}, {"apply_chat_template", false}, {"prompt", "The capital of France is"},
                {"continuation", " Paris"}, {"top_k", 0}};
}

Json body_of(const httplib::Result& result) {
    if (!result) { return Json(); }
    return Json::parse(result->body, nullptr, false);
}

void test_scoring_server() {
    ScoringBackend backend;
    const LoopbackServer server(backend);
    for (const char* path : {"/v1/chat/completions", "/v1/responses", "/v1/decide"}) {
        Json body = chat_body();
        if (std::string(path) == "/v1/responses") {
            body = Json{{"model", kModel}, {"input", "hi"}};
        } else if (std::string(path) == "/v1/decide") {
            body = Json{{"model", kModel},
                        {"questions", Json::array({{{"kind", "yes_no"}, {"question", "Is the sky blue?"}}})}};
        }
        const httplib::Result result = server.post(path, body);
        const Json answer            = body_of(result);
        check(result && result->status == 501, std::string(path) + " on a scoring server answers 501");
        check(answer.is_object() && answer.contains("error") &&
                  answer["error"].value("code", std::string()) == "generation_not_enabled",
              std::string(path) + " names generation_not_enabled");
    }
    {
        const httplib::Result result = server.post("/v1/messages", chat_body());
        const Json answer            = body_of(result);
        check(result && result->status == 501, "/v1/messages on a scoring server answers 501");
        check(answer.is_object() && answer.value("type", std::string()) == "error" &&
                  answer["error"].value("message", std::string()).find("--causal-scoring") != std::string::npos,
              "/v1/messages answers an Anthropic error naming --causal-scoring");
    }
    check(backend.generations == 0, "a scoring server ran no generation");
    {
        // RX-1178: no generation lanes to report, so no fabricated idle slots.
        httplib::Client client("127.0.0.1", server.port());
        const httplib::Result slots = client.Get("/slots");
        check(slots && slots->status == 501 && slots->body.find("slots_not_supported") != std::string::npos,
              "a scoring server's /slots did not refuse");
    }

    const httplib::Result scored = server.post("/v1/score", score_body());
    const Json answer            = body_of(scored);
    check(scored && scored->status == 200, "/v1/score on a scoring server answers 200");
    check(answer.is_object() && answer.value("object", std::string()) == "score" &&
              answer["positions"].size() == 3 && answer["positions"][0]["token"] == " Paris" &&
              answer["positions"][2]["token"] == " Paris" && answer["positions"][1]["token_id"] == 12 &&
              answer["usage"]["prompt_tokens"] == 5 && answer["usage"]["continuation_tokens"] == 3,
          "/v1/score returns the backend's positions and usage");
    check(backend.last_continuation == " Paris", "/v1/score passes the continuation through");

    // The response carries the flat result's content: repeated targets and alternatives, escaping, UTF-8 fragments
    // replaced by U+FFFD, hidden layers and the ablation gate.
    Json rich        = score_body();
    rich["top_k"]    = 3;
    rich["hidden_states"] = true;
    const httplib::Result rich_result = server.post("/v1/score", rich);
    check(rich_result && rich_result->status == 200, "/v1/score's top_k and hidden-state request answers 200");
    const Json rich_answer = body_of(rich_result);
    check(rich_answer.is_object() && rich_answer["positions"][1]["token"] == "say \"hi\"\n\xEF\xBF\xBD" &&
              rich_answer["positions"][1]["top_logprobs"].size() == 3 && rich_answer["hidden_states"].size() == 2 &&
              !rich_answer.contains("ablation_gate"),
          "/v1/score escapes, replaces an invalid byte and keeps the requested widths");
    Json templated        = Json{{"model", kModel}, {"apply_chat_template", true}, {"prompt", "hello"},
                                 {"continuation", "Hi"}, {"top_k", 1}};
    const httplib::Result templated_result = server.post("/v1/score", templated);
    check(templated_result && templated_result->status == 200 && body_of(templated_result).contains("ablation_gate"),
          "/v1/score's templated response carries the gate decision");

    Json unknown        = score_body();
    unknown["logprobs"] = true;
    const httplib::Result refused = server.post("/v1/score", unknown);
    check(refused && refused->status == 400 &&
              body_of(refused)["error"].value("code", std::string()) == "unknown_field",
          "/v1/score refuses an unknown field before scoring");
}

// Ten questions over four lanes, one of which (the second) ends only once every other has: it can, because the others go on through the
// lanes it leaves free. No more than four run at a time, and they are submitted in their order.
class LanesBackend final : public LoopbackBackend {
public:
    LanesBackend() : LoopbackBackend(kModel) { options_.max_concurrency = 4; }
    const infernix::EngineOptions& engine_options() const override { return options_; }
    std::vector<infernix::TokenId> tokenize_text(std::string_view text) const override { // the labels are single tokens
        return {static_cast<infernix::TokenId>(std::hash<std::string_view>{}(text) % 100000)};
    }

    PreparedRequest prepare(const GenerationRequest& request, GenerationConsumerMode, infernix::GenerationObservationOptions,
                            std::function<bool()>) const override {
        const std::lock_guard lock(mutex_);
        PreparedRequest prepared;
        prepared.prompt_tokens = static_cast<int>(asked.size()); // which question it is
        asked.push_back(request.messages.empty() || request.messages.back().content.empty() ? std::string() : request.messages.back().content.back().text);
        return prepared;
    }

    GenerationOutcome run(PreparedRequest& prepared, const StreamSink*, std::function<bool()>) override {
        std::unique_lock lock(mutex_);
        most = std::max(most, ++running_);
        if (prepared.prompt_tokens == 1) {
            changed_.wait_for(lock, std::chrono::seconds(5), [&] { return ended_ == 9; });
            ended_before_the_long_one = ended_;
        } else {
            lock.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            lock.lock();
        }
        ++ended_;
        --running_;
        changed_.notify_all();
        return {};
    }

    mutable std::vector<std::string> asked;
    int most = 0, ended_before_the_long_one = 0;

private:
    infernix::EngineOptions options_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    int running_ = 0, ended_ = 0;
};

void test_decide_fills_free_lanes() {
    LanesBackend backend;
    const LoopbackServer server(backend);
    Json body;
    body["model"] = kModel;
    body["state"] = "the evidence";
    for (int q = 0; q < 10; ++q) {
        const std::string id                  = "q" + std::to_string(q);
        body["questions"][id]["type"]         = "noul";
        body["questions"][id]["instructions"] = "Is it so for number " + std::to_string(q) + "?";
    }
    const httplib::Result result = server.post("/v1/decide", body);
    check(static_cast<bool>(result), "a decision of ten questions got no response");
    check(backend.ended_before_the_long_one == 9,
          "the questions behind a long one waited for it: " + std::to_string(backend.ended_before_the_long_one) + " of 9 had ended");
    check(backend.most == 4, "ten questions over four lanes ran " + std::to_string(backend.most) + " at a time");
    bool ordered = backend.asked.size() == 10;
    for (std::size_t q = 0; ordered && q < 10; ++q) { ordered = backend.asked[q].find("number " + std::to_string(q) + "?") != std::string::npos; }
    check(ordered, "the questions were not submitted in their order");
}

void test_decide_reads_evidence_once() {
    EvidenceBackend backend;
    backend.run_delay = std::chrono::milliseconds(60);
    const LoopbackServer server(backend);
    Json body;
    body["model"] = kModel;
    body["state"] = Json::array({Json{{"type", "image_url"}, {"image_url", {{"url", "http://127.0.0.1:9/image.png"}}}},
                                 Json{{"type", "text"}, {"text", "the evidence"}}});
    for (const char* id : {"a", "b", "c"}) {
        body["questions"][id]["type"]         = "choice";
        body["questions"][id]["instructions"] = std::string("Pick one for ") + id;
        body["questions"][id]["criteria"]     = Json{{"left", nullptr}, {"right", nullptr}};
    }
    const httplib::Result result = server.post("/v1/decide", body);
    // The fake backend generates nothing, so the questions answer errors; what matters is what each was given.
    check(static_cast<bool>(result), "a decision over an image URL got no response");
    check(backend.resolutions == 1, "the decision's evidence was not read exactly once");
    bool same = backend.images.size() == 3;
    for (const auto& source : backend.images) {
        same = same && source.kind == infernix::product::media_acquire::SourceKind::Bytes &&
               std::string(source.bytes.begin(), source.bytes.end()) == "image read 1" &&
               source.value == "http://127.0.0.1:9/image.png";
    }
    check(same, "the questions did not all carry the one read of the image URL");
    // DR-665: the evidence reads and the first question's pending wait share the decision's deadline.
    check(backend.question_deadlines.size() == 3 && backend.evidence_deadline != std::chrono::steady_clock::time_point{} &&
              backend.question_deadlines[0] == backend.evidence_deadline,
          "the decision's first question did not share its evidence deadline");
    // RX-731: a later question waited for its siblings' execution in this server, not in the Engine's queue; its
    // pending window starts with its wave (the one lane runs the questions one wave each).
    check(backend.question_deadlines.size() == 3 && backend.question_deadlines[0] && backend.question_deadlines[1] &&
              backend.question_deadlines[2] &&
              *backend.question_deadlines[1] >= *backend.question_deadlines[0] + backend.run_delay &&
              *backend.question_deadlines[2] >= *backend.question_deadlines[1] + backend.run_delay,
          "a later question's pending deadline did not start after the earlier questions ran");
    // RX-866: every question reports its first committed token to the TTFT histogram.
    check(backend.first_token_observed.size() == 3 && backend.first_token_observed[0] && backend.first_token_observed[1] &&
              backend.first_token_observed[2],
          "a decision's questions did not install the first-token observer");
}

// RX-57's selection: the media parts whose sources name something are read, once each; a text part (whose source is
// the default, an empty path) and a document with no source are not. The first version took every part whose source
// was a URL or a path, so a decision over an image and text failed with "media source is empty" once the image read.
void test_media_sources_read_once() {
    using infernix::product::media_acquire::SourceKind;
    const auto media = [](ContentKind kind, SourceKind source_kind, std::string value) {
        ContentPart part;
        part.kind         = kind;
        part.source.kind  = source_kind;
        part.source.value = std::move(value);
        return part;
    };
    ContentPart text;
    text.kind = ContentKind::Text;
    text.text = "the evidence";
    std::vector<ContentPart> parts = {media(ContentKind::Image, SourceKind::Url, "https://example.com/a.png"), text,
                                      media(ContentKind::Image, SourceKind::Path, "evidence/b.png"),
                                      media(ContentKind::Document, SourceKind::Path, ""),
                                      media(ContentKind::Video, SourceKind::Url, "https://example.com/c.mp4")};
    std::vector<std::string> read;
    try {
        read_media_sources_once(parts, [&read](const infernix::product::media_acquire::Source& source) {
            if (source.value.empty()) { throw std::invalid_argument("media source is empty"); }
            read.push_back(source.value);
            return std::vector<std::uint8_t>{1, 2, 3};
        });
    } catch (const std::exception& exception) {
        check(false, (std::string("reading a decision's media failed: ") + exception.what()).c_str());
        return;
    }
    check(read == std::vector<std::string>{"https://example.com/a.png", "evidence/b.png", "https://example.com/c.mp4"},
          "the media sources read were not exactly the three that name something, in order");
    const auto bytes_of = [](const ContentPart& part) {
        return part.source.kind == SourceKind::Bytes && part.source.bytes == std::vector<std::uint8_t>{1, 2, 3};
    };
    check(bytes_of(parts[0]) && bytes_of(parts[2]) && bytes_of(parts[4]) &&
              parts[0].source.value == "https://example.com/a.png",
          "a read part does not carry its bytes and keep its URL or path");
    check(parts[1].source.kind == SourceKind::Path && parts[1].source.bytes.empty() && parts[1].text == "the evidence",
          "the text part was changed");
    check(parts[3].source.kind == SourceKind::Path && parts[3].source.bytes.empty(),
          "the document with no source was changed");
}

void test_generation_server() {
    GeneratingBackend backend;
    const LoopbackServer server(backend);
    const httplib::Result scored = server.post("/v1/score", score_body());
    check(scored && scored->status == 501 &&
              body_of(scored)["error"].value("code", std::string()) == "scoring_not_enabled",
          "/v1/score on a generation server answers 501 scoring_not_enabled");
    const httplib::Result chat = server.post("/v1/chat/completions", chat_body());
    check(chat && chat->status == 200, "a generation server still answers chat completions");
}

} // namespace

int main() {
    try {
        test_scoring_server();
        test_generation_server();
        test_decide_reads_evidence_once();
        test_decide_fills_free_lanes();
        test_media_sources_read_once();
    } catch (const std::exception& exception) {
        std::cerr << "FAIL: " << exception.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "http scoring routes: all checks passed\n";
    return 0;
}
