// A --causal-scoring server over loopback HTTP: its generation routes refuse (501 generation_not_enabled) before
// anything runs, POST /v1/score answers through the backend, and a generation server refuses /v1/score (501
// scoring_not_enabled). No Engine: the backends stand in for GenerationService (the scores themselves are
// Engine::score_tokens', perplexity's path).
#include "http_loopback_harness.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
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
        ScoreOutcome outcome;
        outcome.top_k         = request.top_k;
        outcome.prompt_tokens = 5;
        outcome.positions.push_back(ScoredPosition{
            .id = 11, .text = " Paris", .logprob = -0.25F, .top = {}});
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
    void resolve_media_sources(std::vector<ContentPart>& parts, std::function<bool()>) const override {
        ++resolutions;
        read_media_sources_once(parts, [this](const infernix::product::media_acquire::Source& source) {
            if (source.value.empty()) { throw std::invalid_argument("media source is empty"); }
            const std::string body = "image read " + std::to_string(resolutions);
            return std::vector<std::uint8_t>(body.begin(), body.end());
        });
    }

    PreparedRequest prepare(const GenerationRequest& request, GenerationConsumerMode mode,
                            infernix::GenerationObservationOptions observation,
                            std::function<bool()> cancelled) const override {
        for (const ChatTurn& turn : request.messages) {
            for (const ContentPart& part : turn.content) {
                if (part.kind == ContentKind::Image) { images.push_back(part.source); }
            }
        }
        return LoopbackBackend::prepare(request, mode, std::move(observation), std::move(cancelled));
    }

    GenerationOutcome run(PreparedRequest&, const StreamSink*, std::function<bool()>) override { return {}; }

    mutable int resolutions = 0;
    mutable std::vector<infernix::product::media_acquire::Source> images;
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

    const httplib::Result scored = server.post("/v1/score", score_body());
    const Json answer            = body_of(scored);
    check(scored && scored->status == 200, "/v1/score on a scoring server answers 200");
    check(answer.is_object() && answer.value("object", std::string()) == "score" &&
              answer["positions"].size() == 1 && answer["positions"][0]["token"] == " Paris" &&
              answer["usage"]["prompt_tokens"] == 5 && answer["usage"]["continuation_tokens"] == 1,
          "/v1/score returns the backend's positions and usage");
    check(backend.last_continuation == " Paris", "/v1/score passes the continuation through");

    Json unknown        = score_body();
    unknown["logprobs"] = true;
    const httplib::Result refused = server.post("/v1/score", unknown);
    check(refused && refused->status == 400 &&
              body_of(refused)["error"].value("code", std::string()) == "unknown_field",
          "/v1/score refuses an unknown field before scoring");
}

void test_decide_reads_evidence_once() {
    EvidenceBackend backend;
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
