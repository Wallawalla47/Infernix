// Citations and PDF documents (serve/citations.h, serve/documents.h, media/pdf/pdf.h): the sentence chunker, chunk
// IDs, the cite-tag parser at every split of its input, document rendering and history re-rendering, the Anthropic
// response blocks (aggregate and streamed alike), and PDFs read through PDFium (skipped in a build without it).

#include "media/decode/decode.h"
#include "media/pdf/pdf.h"
#include "serve/anthropic_messages.h"
#include "serve/citations.h"
#include "serve/documents.h"
#include "serve/generation_service.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace infernix::serve;
using Json        = nlohmann::json;
using RequestBody = infernix::serve::RequestJson;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

std::string api_code(const std::function<void()>& action) {
    try {
        action();
    } catch (const ApiException& error) { return error.error().code.empty() ? "<" + error.error().param + ">" : error.error().code; }
    catch (...) { return "wrong_exception"; }
    return {};
}

std::vector<std::string> pieces(std::string_view text) {
    std::vector<std::string> out;
    for (const SentenceSpan& span : split_sentences(text)) {
        out.emplace_back(text.substr(span.byte_begin, span.byte_end - span.byte_begin));
    }
    return out;
}

int test_sentences() {
    int failures = 0;
    const std::string text = "The grass is green. The sky is blue.";
    const std::vector<SentenceSpan> spans = split_sentences(text);
    failures += check(spans.size() == 2 && spans[0].point_begin == 0 && spans[0].point_end == 20 &&
                          spans[1].point_begin == 20 && spans[1].point_end == 36,
                      "Anthropic's example sentences are [0,20) and [20,36)");
    failures += check(pieces("See e.g. the notes. Next one.") ==
                          std::vector<std::string>{"See e.g. the notes. ", "Next one."},
                      "an abbreviation before a lowercase word ended a sentence");
    failures += check(pieces("It weighs 3.5 kg. Really?! Yes.") ==
                          std::vector<std::string>{"It weighs 3.5 kg. ", "Really?! ", "Yes."},
                      "a decimal point or repeated marks split wrongly");
    failures += check(pieces("He said \"stop.\" Then left.") ==
                          std::vector<std::string>{"He said \"stop.\" ", "Then left."},
                      "a closing quote did not stay with its sentence");
    failures += check(pieces("Title\n\nBody text here.") == std::vector<std::string>{"Title\n\n", "Body text here."},
                      "a blank line did not end a chunk");
    // A contents page (as PDFium extracts the CUDA guide's): dot leaders and page numbers end no chunk.
    const std::string contents = "10.8.1.11 tex2DLod() . . . . . . . . . . . . . . 174\n"
                                 "10.8.1.12 tex2DLod() for sparse CUDA arrays . . . . . . 174\n"
                                 "10.8.1.13 tex3D() . . . . . . . . . . . . . . . . . 175\n";
    failures += check(split_sentences(contents).size() == 1, "a contents page's dot leaders were cut into " +
                                                                  std::to_string(split_sentences(contents).size()) +
                                                                  " chunks");
    failures += check(pieces("See Fig. 3 below. Then stop.") ==
                          std::vector<std::string>{"See Fig. 3 below. ", "Then stop."},
                      "an abbreviation before a number ended a sentence");
    // A numbered list and a numbered heading (the CUDA guide's page 40): an item's number starts its chunk.
    failures += check(pieces("Steps:\n1. Install it.\n2. Configure it.") ==
                          std::vector<std::string>{"Steps:\n1. Install it.\n", "2. Configure it."},
                      "a numbered list's chunks begin at the wrong place");
    failures += check(pieces("See the nvcc user manual.\n6.1.1. Compilation Workflow\nSource files compile.") ==
                          std::vector<std::string>{"See the nvcc user manual.\n",
                                                   "6.1.1. Compilation Workflow\nSource files compile."},
                      "a numbered heading's chunk begins at the wrong place");
    failures += check(pieces("It opened in 2019. 2020 was better.") ==
                          std::vector<std::string>{"It opened in 2019. ", "2020 was better."},
                      "a sentence ending in a number did not end");
    failures += check(pieces("  \n\nHello. World.") == std::vector<std::string>{"  \n\nHello. ", "World."},
                      "leading whitespace made a chunk of its own");
    const std::string wide = "\xE4\xBB\x8A\xE6\x97\xA5\xE3\x80\x82\xE6\x98\x8E\xE6\x97\xA5\xE3\x80\x82"; // 今日。明日。
    const std::vector<SentenceSpan> cjk = split_sentences(wide);
    failures += check(cjk.size() == 2 && cjk[0].point_end == 3 && cjk[1].point_end == 6,
                      "full-width sentence marks did not split or count code points");
    std::string table;
    for (int i = 0; i < 600; ++i) { table += "cell "; }
    std::size_t covered = 0;
    bool bounded        = true;
    for (const SentenceSpan& span : split_sentences(table)) {
        bounded = bounded && span.point_end - span.point_begin <= kMaximumSentenceCodePoints + 5U;
        covered += span.byte_end - span.byte_begin;
    }
    failures += check(bounded && covered == table.size(), "a long unpunctuated text gave an unbounded chunk");
    for (const std::string_view sample : {std::string_view("a. b. c."), std::string_view("x"),
                                          std::string_view("  "), std::string_view("Q? A! Done.\n\n\nEnd")}) {
        std::string joined;
        for (const std::string& piece : pieces(sample)) { joined += piece; }
        failures += check(joined == sample, "sentences do not concatenate to the text: " + std::string(sample));
    }
    failures += check(split_sentences("").empty(), "an empty text has a chunk");
    return failures;
}

// Two text documents' sources: "The grass is green. The sky is blue." and "Water is wet."
CitationRegistry sample_registry() {
    CitationRegistry registry;
    CitableSource first;
    first.kind   = DocumentSource::Kind::Document;
    first.format = DocumentSource::Format::Text;
    first.index  = 0;
    first.title  = "Notes";
    first.chunks = {CitationChunk{.text = "The grass is green. ", .start = 0, .end = 20, .page = 0},
                    CitationChunk{.text = "The sky is blue.", .start = 20, .end = 36, .page = 0}};
    registry.add(first);
    CitableSource second;
    second.index  = 1;
    second.chunks = {CitationChunk{.text = "Water is wet.", .start = 0, .end = 13, .page = 0}};
    registry.add(second);
    return registry;
}

int test_registry() {
    int failures                    = 0;
    const CitationRegistry registry = sample_registry();
    failures += check(registry.parse_id("0.1") == CitationId{0, 1} && registry.parse_id("1.0") == CitationId{1, 0},
                      "valid IDs were not found");
    for (const std::string_view bad : {"2.0", "0.2", "1", "a.b", ".1", "0.", "0.1.2", "-1.0"}) {
        failures += check(!registry.parse_id(bad), "an invalid ID was accepted: " + std::string(bad));
    }
    const std::vector<ResolvedCitation> citations =
        registry.resolve({CitationId{0, 0}, CitationId{0, 1}, CitationId{1, 0}, CitationId{0, 0}});
    failures += check(citations.size() == 3 && citations[0].first == 0 && citations[0].last == 1 &&
                          citations[0].cited_text() == "The grass is green. The sky is blue." &&
                          citations[1].source == &registry.sources()[1] && citations[2].first == 0,
                      "consecutive IDs of one source did not merge into one citation");
    CitationLocation location{.kind = CitationLocation::Kind::Char, .source_index = 0, .start = 20, .end = 36,
                              .cited_text = "The sky is blue."};
    failures += check(registry.ids_for(location) == std::vector<CitationId>{CitationId{0, 1}},
                      "a char location did not map back to its chunk");
    // The whitespace that separates a sentence from the next is not part of what a range must cover (RX-255).
    const auto first_chunk = std::vector<CitationId>{CitationId{0, 0}};
    for (const std::uint64_t end : {19ULL, 20ULL}) {
        location = {.kind = CitationLocation::Kind::Char, .source_index = 0, .start = 0, .end = end, .cited_text = ""};
        failures += check(registry.ids_for(location) == first_chunk,
                          "a char range ending at " + std::to_string(end) + " did not map to its sentence");
    }
    location = {.kind = CitationLocation::Kind::Char, .source_index = 0, .start = 19, .end = 20, .cited_text = " "};
    failures += check(registry.ids_for(location).empty(), "a char range of whitespace alone mapped to a sentence");
    // A range inside a sentence, or across two, cites every sentence it overlaps.
    location = {.kind = CitationLocation::Kind::Char, .source_index = 0, .start = 10, .end = 25, .cited_text = ""};
    failures += check(registry.ids_for(location) == std::vector<CitationId>{CitationId{0, 0}, CitationId{0, 1}},
                      "a char range across two sentences did not cite both");
    location.source_index = 5;
    failures += check(registry.ids_for(location).empty(), "a citation of a missing document mapped to IDs");
    return failures;
}

struct Parsed {
    std::string text; // plain and cited text with spans marked as {ids|text}
    std::size_t invalid_tags = 0;
};

std::string describe(const std::vector<ResolvedCitation>& citations) {
    std::string out;
    for (const ResolvedCitation& citation : citations) {
        if (!out.empty()) { out += ','; }
        out += std::to_string(citation.source->index) + ":" + std::to_string(citation.first) + "-" +
               std::to_string(citation.last);
    }
    return out;
}

Parsed run_parser(const CitationRegistry& registry, const std::vector<std::string_view>& feeds) {
    CiteParser parser(registry);
    std::vector<CiteParser::Event> events;
    for (const std::string_view feed : feeds) {
        for (CiteParser::Event& event : parser.feed(feed)) { events.push_back(std::move(event)); }
    }
    for (CiteParser::Event& event : parser.finish()) { events.push_back(std::move(event)); }
    Parsed out;
    for (const CiteParser::Event& event : events) {
        switch (event.kind) {
        case CiteParser::Event::Kind::Text:
            out.text += event.text;
            break;
        case CiteParser::Event::Kind::Open:
            out.text += "{" + describe(event.citations) + "|";
            break;
        case CiteParser::Event::Kind::Close:
            out.text += "}";
            break;
        case CiteParser::Event::Kind::Attach:
            out.text += "{^" + describe(event.citations) + "|" + event.text + "}";
            break;
        }
    }
    out.invalid_tags = parser.invalid_tags();
    return out;
}

int test_cite_parser() {
    int failures                    = 0;
    const CitationRegistry registry = sample_registry();
    // A closing tag is text past the tag limit, however the feeds split it (RX-254): one of exactly the limit (the
    // `>` is its 512th byte) closes, one byte longer does not.
    const std::string closer_pad(CiteParser::kMaximumCiteTagBytes - 7U, ' ');
    const std::string long_pad(CiteParser::kMaximumCiteTagBytes - 6U, ' ');
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"A <cite ids=\"0.1\">claim</cite" + closer_pad + "> tail", "A {0:1-1|claim} tail"},
        {"A <cite ids=\"0.1\">claim</cite" + long_pad + "> tail",
         "A {0:1-1|claim</cite" + long_pad + "> tail}"},
        {"A <cite ids=\"0.1\">claim</cite> end.", "A {0:1-1|claim} end."},
        {"<cite ids='0.0, 0.1'>both</cite>", "{0:0-1|both}"},
        {"<cite ids=\"[0.1]\">bracketed</cite>", "{0:1-1|bracketed}"},
        {"x <cite ids=\"9.9\">dropped tag</cite> y", "x dropped tag y"},
        {"<cite ids=\"0.1,9.9\">partly valid</cite>", "{0:1-1|partly valid}"},
        {"<cite ids=\"3\">bare number</cite>", "bare number"},
        {"<cite>Book Title</cite> stays", "<cite>Book Title</cite> stays"},
        {"stray </cite> close", "stray </cite> close"},
        {"<cite ids=\"0.0\">a <cite ids=\"0.1\">b</cite> c</cite>.", "{0:0-0|a }{0:1-1|b} c."},
        {"<cite ids=\"0.0\"></cite>empty", "empty"},
        {"Sales rose <cite ids=\"0.1\">.</cite> Next", "Sales rose {^0:1-1|.} Next"},
        {"<cite ids=\"0.1\"> (</cite>x", "{^0:1-1| (}x"},
        {"<cite ids=\"0.1\">, \xC3\xA9t\xC3\xA9</cite>", "{0:1-1|, \xC3\xA9t\xC3\xA9}"},
        {"cut <cite ids=\"0.0\">mid", "cut {0:0-0|mid}"},
        {"cut tag <cite ids=\"0.", "cut tag "},
        {"a <", "a <"},
        {"x < y <b>bold</b> <ci", "x < y <b>bold</b> <ci"},
        {"<cite ids=\"1.0\">w</cite><cite ids=\"0.0\">g</cite>", "{1:0-0|w}{0:0-0|g}"},
    };
    for (const auto& [input, expected] : cases) {
        const Parsed whole = run_parser(registry, {input});
        failures += check(whole.text == expected, "cite parser on '" + input + "' gave '" + whole.text + "'");
        // Every split into two feeds, and one byte at a time, gives the same spans.
        for (std::size_t split = 0; split <= input.size(); ++split) {
            const std::string_view view(input);
            const Parsed parts = run_parser(registry, {view.substr(0, split), view.substr(split)});
            if (parts.text != whole.text) {
                failures += check(false, "cite parser split at " + std::to_string(split) + " of '" + input + "'");
                break;
            }
        }
        std::vector<std::string_view> bytes;
        for (std::size_t i = 0; i < input.size(); ++i) { bytes.push_back(std::string_view(input).substr(i, 1)); }
        failures += check(run_parser(registry, bytes).text == whole.text, "cite parser fed bytewise on '" + input + "'");
    }
    failures += check(run_parser(registry, {"<cite ids=\"9.9\">x</cite>"}).invalid_tags == 1,
                      "a tag naming nothing was not counted");
    std::string long_tag = "<cite ids=\"";
    long_tag += std::string(CiteParser::kMaximumCiteTagBytes, '0');
    failures += check(run_parser(registry, {long_tag, " rest"}).text == long_tag + " rest",
                      "an overlong tag start was held instead of released as text");
    return failures;
}

RequestBody text_document(std::string text, bool citations, std::string title = "Notes") {
    return RequestBody{{"type", "document"},
                       {"source", RequestBody{{"type", "text"}, {"media_type", "text/plain"}, {"data", std::move(text)}}},
                       {"title", std::move(title)},
                       {"citations", RequestBody{{"enabled", citations}}}};
}

RequestBody messages_body(RequestBody messages) {
    return RequestBody{{"model", "local"}, {"max_tokens", 256}, {"messages", std::move(messages)}};
}

GenerationRequest resolved(const GenerationRequest& request, DocumentResolution* resolution = nullptr) {
    DocumentResolution result = resolve_documents(request, {});
    GenerationRequest out     = result.request ? *result.request : request;
    if (resolution != nullptr) { *resolution = std::move(result); }
    return out;
}

std::string turn_text(const ChatTurn& turn) {
    std::string text;
    for (const ContentPart& part : turn.content) { text += part.text; }
    return text;
}

int test_document_rendering() {
    int failures = 0;
    RequestBody user{{"role", "user"},
                     {"content", RequestBody::array({text_document("The grass is green. The sky is blue.", true),
                                                     text_document("Water is wet.", true, "Second"),
                                                     RequestBody{{"type", "text"}, {"text", "Colours?"}}})}};
    const AnthropicMessagesRequest parsed =
        parse_anthropic_messages_request(messages_body(RequestBody::array({user})), RequestLimits{});
    DocumentResolution resolution;
    const GenerationRequest request = resolved(parsed.generation, &resolution);
    const std::string text          = turn_text(request.messages[0]);
    const std::string instruction   = citation_instruction();
    failures += check(text == "<document>\n<title>Notes</title>\n[0.0] The grass is green. [0.1] The sky is blue.\n"
                              "</document>\n" +
                                  instruction + "\n<document>\n<title>Second</title>\n[1.0] Water is wet.\n</document>\nColours?",
                      "citable documents rendered as:\n" + text);
    failures += check(resolution.citations != nullptr && resolution.citations->sources().size() == 2 &&
                          resolution.citations->sources()[1].chunks[0].text == "Water is wet.",
                      "the registry does not hold both documents");

    RequestBody mixed = user;
    mixed["content"][1]["citations"]["enabled"] = false;
    failures += check(api_code([&] {
                          (void)parse_anthropic_messages_request(messages_body(RequestBody::array({mixed})), {});
                      }) == "<messages>",
                      "citations on some documents only were accepted");
    RequestBody formatted              = messages_body(RequestBody::array({user}));
    formatted["output_config"]         = RequestBody{{"format", RequestBody{{"type", "json_schema"},
                                                                  {"schema", RequestBody{{"type", "object"}}}}}};
    failures += check(api_code([&] { (void)parse_anthropic_messages_request(formatted, {}); }) ==
                          "<output_config.format>",
                      "citations with a structured output format were accepted");

    RequestBody search{{"role", "user"},
                       {"content", RequestBody::array({RequestBody{
                                       {"type", "search_result"},
                                       {"source", "https://example.com/a"},
                                       {"title", "A"},
                                       {"citations", RequestBody{{"enabled", true}}},
                                       {"content", RequestBody::array({RequestBody{{"type", "text"}, {"text", "One."}},
                                                                       RequestBody{{"type", "text"}, {"text", "Two."}}})}}})}};
    const GenerationRequest searched = resolved(
        parse_anthropic_messages_request(messages_body(RequestBody::array({search})), {}).generation);
    failures += check(turn_text(searched.messages[0]) ==
                          "<search_result>\n<source>https://example.com/a</source>\n<title>A</title>\n[0.0] One.\n\n"
                          "[0.1] Two.\n</search_result>\n" +
                              instruction + "\n",
                      "a citable search result rendered as:\n" + turn_text(searched.messages[0]));
    return failures;
}

infernix::serve::GenerationOutcome outcome_with(std::string text) {
    GenerationOutcome outcome;
    outcome.text          = std::move(text);
    outcome.finish_reason = infernix::FinishReason::StopToken;
    return outcome;
}

// The blocks of an SSE stream, rebuilt as an SDK accumulates them: text and citations per text block.
Json stream_blocks(const std::vector<std::string>& events) {
    Json blocks = Json::array();
    for (const std::string& event : events) {
        const std::size_t data = event.find("data: ");
        if (data == std::string::npos) { continue; }
        const Json payload = Json::parse(event.substr(data + 6));
        const std::string type = payload.value("type", "");
        if (type == "content_block_start" && payload["content_block"]["type"] == "text") {
            Json block{{"type", "text"}, {"text", ""}};
            if (payload["content_block"].contains("citations")) { block["citations"] = Json::array(); }
            blocks.push_back(block);
        } else if (type == "content_block_delta") {
            const Json& delta = payload["delta"];
            if (delta["type"] == "text_delta") {
                blocks.back()["text"] = blocks.back()["text"].get<std::string>() + delta["text"].get<std::string>();
            } else if (delta["type"] == "citations_delta") {
                blocks.back()["citations"].push_back(delta["citation"]);
            }
        }
    }
    Json kept = Json::array();
    for (const Json& block : blocks) {
        if (!block["text"].get<std::string>().empty()) { kept.push_back(block); }
    }
    return kept;
}

int test_response_blocks() {
    int failures = 0;
    auto registry = std::make_shared<const CitationRegistry>(sample_registry());
    const std::string raw =
        "The sky <cite ids=\"0.1\">is blue</cite>, and <cite ids=\"0.0,1.0\">grass is green</cite> <ci";
    const GenerationOutcome outcome = outcome_with(raw);
    const AnthropicResponseIdentity identity{.request_id = "req_1", .message_id = "msg_1", .model = "local"};
    const Json response = Json::parse(make_anthropic_messages_response(identity, outcome, false, registry.get()));
    const Json& content = response["content"];
    failures += check(content.size() == 5 && content[0]["text"] == "The sky " && content[1]["text"] == "is blue" &&
                          content[1]["citations"].size() == 1 &&
                          content[1]["citations"][0] == Json{{"type", "char_location"},
                                                             {"cited_text", "The sky is blue."},
                                                             {"document_index", 0},
                                                             {"document_title", "Notes"},
                                                             {"start_char_index", 20},
                                                             {"end_char_index", 36}} &&
                          content[3]["citations"].size() == 2 && content[3]["citations"][1]["document_title"].is_null() &&
                          content[4]["text"] == " <ci" && !content[0].contains("citations"),
                      "aggregate cited blocks: " + content.dump());
    const Json aggregate = [&] {
        Json blocks = Json::array();
        for (const Json& block : content) {
            Json copy{{"type", "text"}, {"text", block["text"]}};
            if (block.contains("citations")) { copy["citations"] = block["citations"]; }
            blocks.push_back(copy);
        }
        return blocks;
    }();
    // The stream gives the same blocks at every split of the text.
    for (std::size_t split = 0; split <= raw.size(); ++split) {
        AnthropicMessagesStream stream(identity, 0, false, {}, false, registry);
        std::vector<std::string> events{stream.start()};
        for (std::string& event : stream.content_delta(raw.substr(0, split))) { events.push_back(std::move(event)); }
        for (std::string& event : stream.content_delta(raw.substr(split))) { events.push_back(std::move(event)); }
        for (std::string& event : stream.finish(outcome)) { events.push_back(std::move(event)); }
        if (stream_blocks(events) != aggregate) {
            failures += check(false, "streamed blocks at split " + std::to_string(split) + ": " +
                                         stream_blocks(events).dump());
            break;
        }
    }
    // A tag around punctuation alone cites the text before it, aggregate and streamed alike.
    const std::string trailing = "Grass is green <cite ids=\"0.0\">.</cite> And <cite ids=\"0.1\">.</cite>";
    const Json attached =
        Json::parse(make_anthropic_messages_response(identity, outcome_with(trailing), false, registry.get()))["content"];
    failures += check(attached.size() == 2 && attached[0]["text"] == "Grass is green ." &&
                          attached[0]["citations"][0]["cited_text"] == "The grass is green. " &&
                          attached[1]["text"] == " And ." && attached[1]["citations"].size() == 1,
                      "a tag around punctuation did not cite the text before it: " + attached.dump());
    for (std::size_t split = 0; split <= trailing.size(); ++split) {
        AnthropicMessagesStream stream(identity, 0, false, {}, false, registry);
        std::vector<std::string> events{stream.start()};
        for (std::string& event : stream.content_delta(trailing.substr(0, split))) { events.push_back(std::move(event)); }
        for (std::string& event : stream.content_delta(trailing.substr(split))) { events.push_back(std::move(event)); }
        for (std::string& event : stream.finish(outcome_with(trailing))) { events.push_back(std::move(event)); }
        if (stream_blocks(events) != attached) {
            failures += check(false, "streamed attached citation at split " + std::to_string(split) + ": " +
                                         stream_blocks(events).dump());
            break;
        }
    }
    // DR-032: undecided cite text with no text block open yet is flushed before reasoning opens its block.
    {
        AnthropicMessagesStream stream(identity, 0, false, {}, false, registry);
        (void)stream.start();
        (void)stream.content_delta("<cite ids=\"0.1\">.");
        std::string joined;
        for (const std::string& event : stream.reasoning_delta("thinking")) { joined += event; }
        const std::size_t dot      = joined.find("\"text\":\".\"");
        const std::size_t thinking = joined.find("\"type\":\"thinking\"");
        failures += check(thinking != std::string::npos && dot != std::string::npos && dot < thinking,
                          "pending cite text was held across the start of a thinking block: " + joined);
    }
    // Without citations the text stays one block, cite tags and all.
    const Json plain = Json::parse(make_anthropic_messages_response(identity, outcome, false, nullptr));
    failures += check(plain["content"].size() == 1 && plain["content"][0]["text"] == raw,
                      "a response without citations was split");
    return failures;
}

int test_history_identity() {
    int failures = 0;
    RequestBody user{{"role", "user"},
                     {"content", RequestBody::array({text_document("The grass is green. The sky is blue.", true),
                                                     RequestBody{{"type", "text"}, {"text", "Colours?"}}})}};
    DocumentResolution first;
    (void)resolved(parse_anthropic_messages_request(messages_body(RequestBody::array({user})), {}).generation, &first);
    const std::string raw = "Both: <cite ids=\"0.1\">the sky is blue</cite> and <cite ids=\"0.0,0.1\">grass is "
                            "green and sky blue</cite>. <cite ids=\"0.1,0.0\">reversed</cite>";
    const AnthropicResponseIdentity identity{.request_id = "req_1", .message_id = "msg_1", .model = "local"};
    const Json response =
        Json::parse(make_anthropic_messages_response(identity, outcome_with(raw), false, first.citations.get()));
    RequestBody assistant{{"role", "assistant"}, {"content", RequestBody::parse(response["content"].dump())}};
    RequestBody next{{"role", "user"}, {"content", "More?"}};
    const GenerationRequest history = resolved(
        parse_anthropic_messages_request(messages_body(RequestBody::array({user, assistant, next})), {}).generation);
    failures += check(turn_text(history.messages[1]) == raw,
                      "an echoed cited turn did not render as the model wrote it: " + turn_text(history.messages[1]));
    // The prompt the Engine gets holds the same text.
    ServeOptions options;
    const infernix::PromptInput input =
        to_prompt_input(history, resolve_prompt_semantics(history, options), [](const ContentPart&) {
            return infernix::OwnedMedia{};
        });
    std::string prompt_text;
    for (const infernix::MessagePart& part : input.messages[1].parts) { prompt_text += part.text; }
    failures += check(prompt_text == raw, "the echoed cited turn's prompt parts differ from the model's text");
    return failures;
}

// A minimal PDF: one US Letter page per entry, its text in 12-point Helvetica at the top left (an empty entry draws
// a red box over x 100-400, y 400-600 points, origin bottom left, and no text, as a scanned page would have).
std::vector<std::uint8_t> make_pdf(const std::vector<std::string>& pages, const std::string& box = "0 0 612 792") {
    std::string pdf = "%PDF-1.4\n";
    std::vector<std::size_t> offsets;
    const auto object = [&](const std::string& body) {
        offsets.push_back(pdf.size());
        pdf += std::to_string(offsets.size()) + " 0 obj\n" + body + "\nendobj\n";
    };
    object("<< /Type /Catalog /Pages 2 0 R >>");
    std::string kids;
    for (std::size_t page = 0; page < pages.size(); ++page) { kids += std::to_string(4 + 2 * page) + " 0 R "; }
    object("<< /Type /Pages /Kids [" + kids + "] /Count " + std::to_string(pages.size()) + " >>");
    object("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    for (std::size_t page = 0; page < pages.size(); ++page) {
        object("<< /Type /Page /Parent 2 0 R /MediaBox [" + box + "] /Resources << /Font << /F1 3 0 R >> >> "
               "/Contents " +
               std::to_string(5 + 2 * page) + " 0 R >>");
        const std::string stream = pages[page].empty() ? "1 0 0 rg 100 400 300 200 re f"
                                                       : "BT /F1 12 Tf 72 720 Td (" + pages[page] + ") Tj ET";
        object("<< /Length " + std::to_string(stream.size()) + " >>\nstream\n" + stream + "\nendstream");
    }
    const std::size_t xref = pdf.size();
    pdf += "xref\n0 " + std::to_string(offsets.size() + 1) + "\n0000000000 65535 f \n";
    for (const std::size_t offset : offsets) {
        char entry[32];
        std::snprintf(entry, sizeof(entry), "%010zu 00000 n \n", offset);
        pdf += entry;
    }
    pdf += "trailer\n<< /Size " + std::to_string(offsets.size() + 1) + " /Root 1 0 R >>\nstartxref\n" +
           std::to_string(xref) + "\n%%EOF\n";
    return std::vector<std::uint8_t>(pdf.begin(), pdf.end());
}

GenerationRequest pdf_request(const std::vector<std::vector<std::uint8_t>>& pdfs, bool citations) {
    GenerationRequest request;
    ChatTurn turn;
    turn.role = infernix::ChatRole::User;
    for (const std::vector<std::uint8_t>& bytes : pdfs) {
        auto document        = std::make_shared<DocumentSource>();
        document->format     = DocumentSource::Format::Pdf;
        document->title      = "Report";
        document->citations  = citations;
        document->pdf.kind   = infernix::product::media_acquire::SourceKind::Bytes;
        document->pdf.bytes  = bytes;
        ContentPart part;
        part.kind     = ContentKind::Document;
        part.document = std::move(document);
        turn.content.push_back(std::move(part));
    }
    request.messages.push_back(std::move(turn));
    return request;
}

DocumentResolveOptions pdf_options(std::uint64_t vision_tokens, std::uint64_t max_context) {
    DocumentResolveOptions options;
    if (vision_tokens != 0) {
        options.vision = infernix::VisionImageBudget{
            .prompt_tokens = vision_tokens, .token_edge = 32, .min_pixels = 65'536, .max_pixels = 16'777'216};
    }
    options.max_context = max_context;
    options.acquire     = [](const infernix::product::media_acquire::Source& source) { return source.bytes; };
    return options;
}

std::vector<const ContentPart*> images_of(const GenerationRequest& request) {
    std::vector<const ContentPart*> images;
    for (const ContentPart& part : request.messages[0].content) {
        if (part.kind == ContentKind::Image) { images.push_back(&part); }
    }
    return images;
}

// Two requests rendering the same page at once (audit 2026-11-18 F-16): the page is cached and counted once, whichever
// stores it first (the second appended a duplicate and counted its bytes again, so the cache evicted early). Each
// request waits in its first checkpoint until both have missed the cache. One of them draws the page; the other gets that image.
int test_pdf_cache_concurrent_render() {
    if (!infernix::media::pdf::available()) { return 0; }
    infernix::serve::PdfCache cache(64ULL << 20);
    const std::vector<std::uint8_t> pdf = make_pdf({"One page."});
    (void)cache.text(pdf);
    const std::size_t text_bytes = cache.retained_bytes();
    const std::vector<infernix::media::pdf::RenderRequest> page{{.number = 1, .size = {.width = 64, .height = 64}}};
    std::atomic<int> arrived{0};
    const std::function<void()> checkpoint = [&] {
        thread_local bool counted = false;
        if (counted) { return; }
        counted = true;
        ++arrived;
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (arrived.load() < 2 && std::chrono::steady_clock::now() < limit) { std::this_thread::yield(); }
    };
    std::array<std::vector<infernix::serve::PdfPageImage>, 2> images;
    std::thread first([&] { images[0] = cache.images(pdf, page, checkpoint); });
    std::thread second([&] { images[1] = cache.images(pdf, page, checkpoint); });
    first.join();
    second.join();
    const std::size_t image_bytes = images[0].empty() || !images[0][0] ? 0 : images[0][0]->size();
    if (images[0] != images[1]) { return check(false, "a page two requests asked for at once was drawn twice"); }
    return check(arrived.load() == 2 && image_bytes != 0 && cache.retained_bytes() == text_bytes + image_bytes,
                 "a page two requests rendered at once was cached twice (retained " +
                     std::to_string(cache.retained_bytes() - text_bytes) + " bytes for a " +
                     std::to_string(image_bytes) + "-byte image)");
}

// IC-D363: a long PDF whose pages were drawn in one size, then in another: from the second time on the new size comes from
// the cache. And of a PDF whose images do not all fit, those that do are drawn once.
int test_pdf_cache_keeps_the_size_in_use() {
    if (!infernix::media::pdf::available()) { return 0; }
    const std::vector<std::uint8_t> pdf = make_pdf(std::vector<std::string>(8, "A page."));
    const auto pages = [](int side) {
        std::vector<infernix::media::pdf::RenderRequest> out;
        for (std::uint32_t number = 1; number <= 8; ++number) { out.push_back({.number = number, .size = {.width = side, .height = side}}); }
        return out;
    };
    int drawn                              = 0; // pages, while a pass draws: its checkpoint comes before each
    const std::function<void()> checkpoint = [&] { ++drawn; };
    const auto draws = [&](infernix::serve::PdfCache& cache, int side) {
        drawn = 0;
        const auto images = cache.images(pdf, pages(side), checkpoint);
        return images.size() == 8 && std::ranges::all_of(images, [](const auto& image) { return image != nullptr; }) ? drawn : -1;
    };
    int failures = 0;
    // Eight images of 256 x 256 take 1.5 MiB, of 224 x 224 1.15: either size fits in 2 MiB, not both.
    infernix::serve::PdfCache cache(2ULL << 20);
    (void)cache.text(pdf);
    const int first = draws(cache, 256), again = draws(cache, 256), other = draws(cache, 224), other_again = draws(cache, 224);
    failures += check(first >= 8 && again == 0 && other >= 8 && other_again == 0,
                      "pages drawn: " + std::to_string(first) + ", again " + std::to_string(again) + ", in another size " +
                          std::to_string(other) + ", again " + std::to_string(other_again));
    failures += check(cache.retained_bytes() <= (2ULL << 20), "the cache is over its size");
    infernix::serve::PdfCache small(1ULL << 20);
    (void)small.text(pdf);
    const int whole = draws(small, 256), rest = draws(small, 256);
    failures += check(whole >= 8 && rest > 0 && rest < whole && small.retained_bytes() <= (1ULL << 20),
                      "of a PDF larger than the cache " + std::to_string(rest) + " of " + std::to_string(whole) + " pages were drawn again");
    return failures;
}

// IC-D362: parallel tool results in another order than their calls. The history follows the calls; the citation's index
// counts the results as the client sent them.
int test_citation_index_of_reordered_results() {
    const auto result = [](const char* id, const char* source) {
        return RequestBody{{"type", "tool_result"},
                           {"tool_use_id", id},
                           {"content", RequestBody::array({{{"type", "search_result"},
                                                            {"source", source},
                                                            {"title", source},
                                                            {"citations", {{"enabled", true}}},
                                                            {"content", RequestBody::array({{{"type", "text"}, {"text", source}}})}}})}};
    };
    const auto call = [](const char* id) { return RequestBody{{"type", "tool_use"}, {"id", id}, {"name", "look"}, {"input", RequestBody::object()}}; };
    const RequestBody messages = RequestBody::array({{{"role", "user"}, {"content", "Look twice."}},
                                                     {{"role", "assistant"}, {"content", RequestBody::array({call("a"), call("b")})}},
                                                     {{"role", "user"}, {"content", RequestBody::array({result("b", "second"), result("a", "first")})}}});
    RequestBody body = messages_body(messages);
    body["tools"]    = RequestBody::array({{{"name", "look"}, {"input_schema", {{"type", "object"}}}}});
    DocumentResolution resolution;
    (void)resolved(parse_anthropic_messages_request(body, {}).generation, &resolution);
    int failures = 0;
    std::map<std::string, std::size_t> index;
    for (const auto& source : resolution.citations->sources()) { index[source.source] = source.index; }
    failures += check(index == std::map<std::string, std::size_t>{{"first", 1}, {"second", 0}},
                      "a search result's index does not count the results as the request holds them");
    return failures;
}

// Page sizing under a token budget on the 32-pixel grid (RX-256).
int test_render_size() {
    using infernix::media::pdf::render_size;
    using infernix::media::pdf::RenderSize;
    int failures = 0;
    // A 100:1 page: its short edge rounds up to one grid step and the long edge's rounding overshoots the budget,
    // yet 32 x 2048 fits the 64-token budget and the processor's aspect bound.
    const RenderSize narrow = render_size(30, 3000, {.max_pixels = 65'536, .min_pixels = 0, .edge_multiple = 32});
    failures += check(narrow == RenderSize{.width = 32, .height = 2048},
                      "a 30 x 3000 page sized to " + std::to_string(narrow.width) + " x " + std::to_string(narrow.height));
    // Rounding down falls below the minimum: the nearest aspect among all admissible grid sizes, 224 x 320.
    const RenderSize letter =
        render_size(612, 792, {.max_pixels = 78'848, .min_pixels = 65'536, .edge_multiple = 32, .max_points_scale = 2.0});
    failures += check(letter == RenderSize{.width = 224, .height = 320},
                      "a Letter page under a 77-token cap sized to " + std::to_string(letter.width) + " x " +
                          std::to_string(letter.height));
    // An elongated page that no admissible size keeps within the processor's aspect bound renders none.
    failures += check(render_size(10, 3000, {.max_pixels = 65'536, .min_pixels = 0, .edge_multiple = 32}) ==
                          RenderSize{},
                      "a page past the aspect bound got an image");
    return failures;
}

int test_pdf() {
    if (!infernix::media::pdf::available()) {
        auto tool = pdf_request({make_pdf({"x"})}, false);
        for (auto& turn : tool.messages) { turn.role = infernix::ChatRole::Tool; }
        const auto noted = resolve_documents(tool, pdf_options(0, 0));
        const int failures = check(noted.request && noted.request->messages.front().content.front().text.find(
                                       "[This PDF could not be read: ") != std::string::npos,
                                   "a tool-result PDF without PDFium needs an unread note");
        return failures + check(api_code([] { (void)resolve_documents(pdf_request({make_pdf({"x"})}, false), pdf_options(0, 0)); }) ==
                         "documents_not_supported",
                     "a PDF was accepted by a build without PDFium");
    }
    int failures = 0;
    const std::vector<std::uint8_t> pdf = make_pdf({"First page. It has two sentences.", "Second page here."});
    const std::vector<infernix::media::pdf::PageText> text = infernix::media::pdf::read_text(pdf, 100);
    failures += check(text.size() == 2 && text[0].text.find("First page. It has two sentences.") != std::string::npos &&
                          text[1].number == 2 && text[0].width_points == 612.0 && text[0].height_points == 792.0,
                      "PDF page text or size was not read");
    bool too_many = false;
    try {
        (void)infernix::media::pdf::read_text(pdf, 1);
    } catch (const infernix::media::pdf::Error& error) {
        too_many = error.kind() == infernix::media::pdf::ErrorKind::TooManyPages;
    }
    failures += check(too_many, "a PDF over the page limit was read");
    const infernix::media::pdf::RenderSize size = infernix::media::pdf::render_size(
        612, 792, {.max_pixels = 1'048'576, .min_pixels = 65'536, .edge_multiple = 32, .max_points_scale = 2.0});
    failures += check(size.width == 896 && size.height == 1152, "a Letter page at 1M pixels did not size to 896 x 1152");
    // At the processor's minimum the grid sizes round below it; the nearest size within the bounds is kept.
    const infernix::media::pdf::RenderSize smallest = infernix::media::pdf::render_size(
        612, 792, {.max_pixels = 65'536, .min_pixels = 65'536, .edge_multiple = 32, .max_points_scale = 2.0});
    failures += check(smallest.width == 256 && smallest.height == 256,
                      "a Letter page at the minimum sized to " + std::to_string(smallest.width) + " x " +
                          std::to_string(smallest.height));
    const infernix::media::pdf::RenderSize near_min = infernix::media::pdf::render_size(
        612, 792, {.max_pixels = 90'000, .min_pixels = 65'536, .edge_multiple = 32, .max_points_scale = 2.0});
    failures += check(near_min.width % 32 == 0 && near_min.height % 32 == 0 &&
                          near_min.width * near_min.height >= 65'536 && near_min.width * near_min.height <= 90'000,
                      "a page just above the minimum left the bounds");
    const infernix::media::pdf::RenderRequest render_request{.number = 1, .size = size};
    const std::vector<infernix::media::pdf::RenderedPage> rendered =
        infernix::media::pdf::render(pdf, std::span(&render_request, 1));
    bool white_corner = rendered.size() == 1 && rendered[0].rgb.size() == 896U * 1152U * 3U &&
                        rendered[0].rgb[0] == 255 && rendered[0].rgb[1] == 255 && rendered[0].rgb[2] == 255;
    // The text (baseline 72 points below the top, 896 / 612 pixels a point) inks only the page's top rows.
    std::size_t ink_top = 0;
    std::size_t ink_rest = 0;
    for (std::size_t y = 0; white_corner && y < 1152U; ++y) {
        for (std::size_t x = 0; x < 896U; ++x) {
            if (rendered[0].rgb[(y * 896U + x) * 3U] < 128) { (y < 160U ? ink_top : ink_rest) += 1; }
        }
    }
    failures += check(white_corner && ink_top > 0 && ink_rest == 0, "a rendered page's text is not at its top on white");
    // The textless page's red box (rows 192-392 points from the top, columns 100-400) comes out red, not blue:
    // PDFium's BGRx is converted to RGB.
    const std::vector<std::uint8_t> box_pdf = make_pdf({""});
    const std::vector<infernix::media::pdf::RenderedPage> box =
        infernix::media::pdf::render(box_pdf, std::span(&render_request, 1));
    const auto pixel = [&](std::size_t x, std::size_t y) { return &box[0].rgb[(y * 896U + x) * 3U]; };
    const std::uint8_t* inside  = pixel(366, 427); // the box's centre: 250 x 292 points from the top left
    const std::uint8_t* outside = pixel(366, 100);
    failures += check(inside[0] > 200 && inside[1] < 60 && inside[2] < 60 && outside[0] == 255 && outside[2] == 255,
                      "the red box rendered as (" + std::to_string(inside[0]) + "," + std::to_string(inside[1]) + "," +
                          std::to_string(inside[2]) + ")");
    const std::vector<std::uint8_t> encoded =
        infernix::media::decode::encode_raw_rgb(rendered[0].width, rendered[0].height, rendered[0].rgb);
    const infernix::media::decode::Image decoded = infernix::media::decode::decode_image(encoded, {});
    failures += check(decoded.width == 896 && decoded.height == 1152 && decoded.rgb == rendered[0].rgb,
                      "raw RGB did not round-trip through decode_image");

    // Two requests read and render two PDFs at once: PDFium's lock is taken per page, and each result equals its
    // read alone.
    {
        std::vector<std::string> first_pages;
        std::vector<std::string> second_pages;
        for (int page = 0; page < 60; ++page) {
            first_pages.push_back("First document page " + std::to_string(page) + ".");
            second_pages.push_back(page % 7 == 0 ? std::string() : "Second document page " + std::to_string(page) + ".");
        }
        const std::vector<std::uint8_t> first  = make_pdf(first_pages);
        const std::vector<std::uint8_t> second = make_pdf(second_pages);
        const auto read = [](const std::vector<std::uint8_t>& bytes) {
            std::string text;
            for (const auto& page : infernix::media::pdf::read_text(bytes, 100)) { text += page.text + "\f"; }
            std::vector<infernix::media::pdf::RenderRequest> requests;
            for (std::uint32_t page = 1; page <= 60; page += 6) { requests.push_back({.number = page, .size = {256, 320}}); }
            for (const auto& image : infernix::media::pdf::render(bytes, requests)) {
                text.append(image.rgb.begin(), image.rgb.end());
            }
            return text;
        };
        const std::string alone_first  = read(first);
        const std::string alone_second = read(second);
        bool same = true;
        for (int round = 0; round < 4 && same; ++round) {
            std::string together_first;
            std::string together_second;
            std::thread a([&] { together_first = read(first); });
            std::thread b([&] { together_second = read(second); });
            a.join();
            b.join();
            same = together_first == alone_first && together_second == alone_second;
        }
        failures += check(same, "PDFs read at once differ from their reads alone");
    }

    // Text only without vision; with vision every page also as an image, from the budget.
    const GenerationRequest text_only = *resolve_documents(pdf_request({pdf}, false), pdf_options(0, 0)).request;
    failures += check(images_of(text_only).empty() && turn_text(text_only.messages[0]).find("<page number=\"2\">\nSecond page here.") != std::string::npos,
                      "a PDF without vision was not text only:\n" + turn_text(text_only.messages[0]));
    const GenerationRequest with_images = *resolve_documents(pdf_request({pdf}, false), pdf_options(32'768, 131'072)).request;
    failures += check(images_of(with_images).size() == 2 &&
                          images_of(with_images)[0]->source.media_type == kPdfPageImageMediaType,
                      "a PDF with vision did not get its page images");
    // A later PDF does not change an earlier one's pages (the budget is spent in request order).
    const GenerationRequest two =
        *resolve_documents(pdf_request({pdf, make_pdf({"Other.", "More.", "Most."})}, false), pdf_options(2'048, 0)).request;
    const GenerationRequest one = *resolve_documents(pdf_request({pdf}, false), pdf_options(2'048, 0)).request;
    failures += check(images_of(two).size() >= 2 && images_of(one).size() == 2 &&
                          images_of(two)[0]->source.bytes == images_of(one)[0]->source.bytes,
                      "a later PDF resized an earlier PDF's pages");
    // Too little budget for every page: the page without a text layer gets an image, the others none.
    const GenerationRequest scarce = *resolve_documents(pdf_request({make_pdf({"Text one.", "Text two.", ""})}, false),
                                                        pdf_options(128, 0))
                                          .request;
    failures += check(images_of(scarce).size() == 1 && turn_text(scarce.messages[0]).find("<page number=\"3\">\n</page>") != std::string::npos,
                      "a scarce budget did not go to the page without text");
    failures += check(api_code([] { (void)resolve_documents(pdf_request({make_pdf({""})}, false), pdf_options(0, 0)); }) ==
                          "pdf_no_text",
                      "a PDF without a text layer was accepted without vision");
    {
        // A label of 60 x 40 points cannot reach the least image: the reason is its size, not the budget.
        const DocumentResolveOptions least = pdf_options(2'048, 0);
        std::string said;
        try {
            (void)resolve_documents(pdf_request({make_pdf({""}, "0 0 60 40")}, false), least);
        } catch (const ApiException& refused) { said = refused.error().message; }
        failures += check(said.find("too small") != std::string::npos, "a page too small to show is refused with: " + said);
    }
    // A 300-page scan at --max-context 65536: the budget (16,384 tokens) gives the smallest image (64 tokens) to
    // its first 256 pages; the other 44 say they were not read.
    {
        const GenerationRequest scan =
            *resolve_documents(pdf_request({make_pdf(std::vector<std::string>(300))}, false), pdf_options(32'768, 65'536))
                 .request;
        const std::string text = turn_text(scan.messages[0]);
        std::size_t notes      = 0;
        for (std::size_t at = text.find(kPdfPageUnreadOverBudget); at != std::string::npos;
             at = text.find(kPdfPageUnreadOverBudget, at + 1)) {
            ++notes;
        }
        failures += check(images_of(scan).size() == 256 && notes == 44 &&
                              text.find(std::string("<page number=\"300\">\n") + std::string(kPdfPageUnreadOverBudget)) !=
                                  std::string::npos,
                          "a 300-page scan gave " + std::to_string(images_of(scan).size()) + " images and " +
                              std::to_string(notes) + " notes");
    }
    // 1,000 pages a request: one PDF over it, and two that only together are.
    failures += check(api_code([] {
                          (void)resolve_documents(pdf_request({make_pdf(std::vector<std::string>(1'001, "Page."))}, false),
                                                  pdf_options(0, 0));
                      }) == "pdf_too_many_pages",
                      "a 1,001-page PDF was accepted");
    {
        const std::vector<std::uint8_t> half = make_pdf(std::vector<std::string>(600, "Page."));
        failures += check(api_code([&] { (void)resolve_documents(pdf_request({half, half}, false), pdf_options(0, 0)); }) ==
                              "pdf_too_many_pages",
                          "two PDFs of 1,200 pages together were accepted");
        failures += check(resolve_documents(pdf_request({half}, false), pdf_options(0, 0)).request.has_value(),
                          "a 600-page PDF was refused");
    }
    // The request's page budget is checked before a PDF's pages are read, for a cached PDF too (RX-257): 950 pages,
    // then 300 more, reads 950 pages and none of the 300.
    {
        const std::vector<std::uint8_t> big   = make_pdf(std::vector<std::string>(950, "Big."));
        const std::vector<std::uint8_t> small = make_pdf(std::vector<std::string>(300, "Small."));
        std::size_t read_pages                = 0;
        DocumentResolveOptions options        = pdf_options(0, 0);
        options.checkpoint                    = [&] { ++read_pages; };
        failures += check(api_code([&] { (void)resolve_documents(pdf_request({big, small}, false), options); }) ==
                              "pdf_too_many_pages",
                          "950 and 300 pages together were accepted");
        failures += check(read_pages == 950, "pages read before the page-limit error: " + std::to_string(read_pages));
        infernix::serve::PdfCache cache(256ULL << 20);
        options.cache = &cache;
        failures += check(resolve_documents(pdf_request({big}, false), options).request.has_value() &&
                              resolve_documents(pdf_request({small}, false), options).request.has_value(),
                          "a 950-page and a 300-page PDF were not read alone");
        read_pages = 0;
        failures += check(api_code([&] { (void)resolve_documents(pdf_request({big, small}, false), options); }) ==
                                  "pdf_too_many_pages" &&
                              read_pages == 0,
                          "cached PDFs of 950 and 300 pages were accepted together");
        auto tool = pdf_request({big, small}, false);
        for (auto& turn : tool.messages) { turn.role = infernix::ChatRole::Tool; }
        const auto noted = resolve_documents(tool, options);
        std::string content;
        for (const auto& turn : noted.request->messages) {
            for (const auto& part : turn.content) { content += part.text; }
        }
        failures += check(content.find("Big.") != std::string::npos &&
                              content.find("950 already read") != std::string::npos && read_pages == 0,
                          "a tool-result PDF over the shared budget needs a note beside the readable PDF");
    }
    failures += check(api_code([] {
                          (void)resolve_documents(pdf_request({std::vector<std::uint8_t>{'n', 'o', 't'}}, false),
                                                  pdf_options(0, 0));
                      }) == "invalid_pdf",
                      "bytes that are not a PDF were accepted");

    { // In a tool's result, which an agent sends again on every turn, a note says why instead; beside it a good PDF is read.
        GenerationRequest request = pdf_request({std::vector<std::uint8_t>{'n', 'o', 't'}, pdf}, false);
        for (infernix::serve::ChatTurn& turn : request.messages) { turn.role = infernix::ChatRole::Tool; }
        const DocumentResolution noted = resolve_documents(request, pdf_options(0, 0));
        std::string text;
        for (const auto& turn : noted.request->messages) {
            for (const auto& part : turn.content) { text += part.text; }
        }
        failures += check(text.find("[This PDF could not be read: ") != std::string::npos && text.find("It has two sentences.") != std::string::npos,
                          "an unreadable PDF in a tool result: " + text);
    }

    // Page citations: the sentences a tag names, located by page.
    DocumentResolution cited = resolve_documents(pdf_request({pdf}, true), pdf_options(0, 0));
    const AnthropicResponseIdentity identity{.request_id = "req_1", .message_id = "msg_1", .model = "local"};
    const Json response = Json::parse(make_anthropic_messages_response(
        identity, outcome_with("<cite ids=\"0.1,0.2\">two sentences</cite>"), false, cited.citations.get()));
    const Json& citation = response["content"][0]["citations"][0];
    failures += check(response["content"][0]["citations"].size() == 1 && citation["type"] == "page_location" &&
                          citation["start_page_number"] == 1 && citation["end_page_number"] == 3 &&
                          citation["cited_text"].get<std::string>().find("It has two sentences.") != std::string::npos,
                      "a PDF citation: " + response["content"].dump());
    CitationLocation location{.kind         = CitationLocation::Kind::Page,
                              .source_index = 0,
                              .start        = 1,
                              .end          = 3,
                              .cited_text   = citation["cited_text"].get<std::string>()};
    failures += check(cited.citations->ids_for(location) == std::vector<CitationId>{CitationId{0, 1}, CitationId{0, 2}},
                      "a page citation did not map back to the sentences it cited");
    return failures;
}

// The page images of a resolved request as "WxH", in prompt order, from the raw RGB container's header (decode.h).
std::vector<std::string> page_sizes(const DocumentResolution& resolution) {
    std::vector<std::string> sizes;
    for (const ChatTurn& turn : resolution.request->messages) {
        for (const ContentPart& part : turn.content) {
            if (part.source.media_type != kPdfPageImageMediaType) { continue; }
            const auto side = [&](std::size_t at) {
                std::uint32_t value = 0;
                for (std::size_t i = 0; i < 4; ++i) { value |= std::uint32_t{part.source.bytes.at(at + i)} << (8U * i); }
                return value;
            };
            sizes.push_back(std::to_string(side(8)) + "x" + std::to_string(side(12)));
        }
    }
    return sizes;
}

// A user turn with one image or video of these bytes.
ChatTurn media_turn(ContentKind kind, std::vector<std::uint8_t> bytes) {
    ContentPart part;
    part.kind              = kind;
    part.type_raw          = kind == ContentKind::Image ? "image_url" : "video_url";
    part.source.kind       = infernix::product::media_acquire::SourceKind::Bytes;
    part.source.media_type = kind == ContentKind::Image ? "image/png" : "video/mp4";
    part.source.bytes      = std::move(bytes);
    ChatTurn turn;
    turn.role = infernix::ChatRole::User;
    turn.content.push_back(std::move(part));
    return turn;
}

// The start of a PNG of width x height: its headers, which are all the sizing reads.
std::vector<std::uint8_t> png_header(std::uint32_t width, std::uint32_t height) {
    std::vector<std::uint8_t> bytes{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 'I', 'H', 'D', 'R'};
    for (const std::uint32_t side : {width, height}) {
        for (int shift = 24; shift >= 0; shift -= 8) { bytes.push_back(static_cast<std::uint8_t>(side >> shift)); }
    }
    return bytes;
}

// IC-D1: a long PDF's pages keep their sizes while the request's media fit the prompt's vision tokens, and make room
// for the other images and videos where they do not, in steps. The limits are the Qwen models': 32,768 vision tokens a
// prompt at a context of 131,072. A 1920 x 1080 screenshot takes 2,040 of them, 32 Letter pages 32,256.
int test_pdf_pages_beside_media() {
    if (!infernix::media::pdf::available()) { return 0; }
    constexpr std::uint64_t kVisionTokens = 32'768;
    constexpr std::uint64_t kContext      = 131'072;
    using Sizes                           = std::vector<std::string>;
    infernix::serve::PdfCache cache(infernix::serve::kPdfCacheBytes);
    int acquired = 0;
    const auto options_with = [&](bool limited, std::uint64_t page_token_limit) {
        DocumentResolveOptions options = pdf_options(kVisionTokens, kContext);
        options.cache                  = &cache;
        options.page_token_limit       = page_token_limit;
        options.acquire                = [&](const infernix::product::media_acquire::Source& source) {
            ++acquired;
            return source.bytes;
        };
        if (limited) {
            options.vision.image_tokens = [](const infernix::VisionImageBudget& budget, int width, int height,
                                             std::uint32_t) {
                const auto cells = [&](int side) {
                    return (static_cast<std::uint64_t>(side) + budget.token_edge / 2U) / budget.token_edge;
                };
                return cells(width) * cells(height);
            };
        }
        return options;
    };
    constexpr std::uint64_t kNoLimit = std::numeric_limits<std::uint64_t>::max();
    const auto resolve = [&](const GenerationRequest& request) {
        return resolve_documents(request, options_with(true, kNoLimit));
    };
    // The sizes without the rule: what the pages get by what precedes them alone.
    const auto unshrunk = [&](const GenerationRequest& request) {
        return page_sizes(resolve_documents(request, options_with(false, kNoLimit)));
    };
    int failures                         = 0;
    const GenerationRequest alone        = pdf_request({make_pdf(std::vector<std::string>(32, "Page."))}, false);
    const std::vector<std::uint8_t> icon = png_header(256, 256);
    const std::vector<std::uint8_t> shot = png_header(1920, 1080);

    // Alone, and beside media that fit, before or after it: the sizes stay.
    acquired                      = 0;
    const DocumentResolution only = resolve(alone);
    failures += check(page_sizes(only) == Sizes(32, "896x1152") && only.page_tokens == 32'256 && acquired == 1,
                      "a PDF alone did not keep its page sizes, or read more than the PDF");
    GenerationRequest icon_after = alone;
    icon_after.messages.push_back(media_turn(ContentKind::Image, icon));
    failures += check(page_sizes(resolve(icon_after)) == Sizes(32, "896x1152"),
                      "an image that fits beside a PDF changed the PDF's page sizes");
    GenerationRequest icon_before = alone;
    icon_before.messages.insert(icon_before.messages.begin(), media_turn(ContentKind::Image, icon));
    const Sizes before = page_sizes(resolve(icon_before));
    failures += check(before.size() == 32 && before == unshrunk(icon_before),
                      "an image that fits before a PDF changed the PDF's page sizes");

    // A screenshot in a later turn makes the pages shrink instead of taking the prompt over its vision tokens. Its bytes
    // are read once, and the translation takes them.
    GenerationRequest with_shot = alone;
    with_shot.messages.push_back(media_turn(ContentKind::Image, shot));
    acquired                       = 0;
    const DocumentResolution shrunk = resolve(with_shot);
    const ContentPart& kept         = shrunk.request->messages.back().content.back();
    failures += check(page_sizes(shrunk) == Sizes(32, "832x1088") && shrunk.page_tokens == 28'288 &&
                          shrunk.page_tokens + 2'040 <= kVisionTokens && !shrunk.unsized_media,
                      "a screenshot after a long PDF did not make its pages shrink to fit");
    failures += check(acquired == 2 && kept.charged && kept.source.bytes == shot,
                      "the screenshot was not read once and handed on");
    // Large screenshots before the PDF, which its budget counts at 1,024 tokens each: twelve of them take 24,480.
    GenerationRequest shots_before = alone;
    for (int shot_index = 0; shot_index < 12; ++shot_index) {
        shots_before.messages.insert(shots_before.messages.begin(), media_turn(ContentKind::Image, shot));
    }
    const DocumentResolution fitted = resolve(shots_before);
    failures += check(page_sizes(fitted).size() == 32 && fitted.page_tokens + 12 * 2'040 <= kVisionTokens,
                      "screenshots before a long PDF leave the prompt over its vision tokens");

    // One more screenshot every turn: the sizes change on every second turn, down to the smallest page, and stay when
    // not even that fits (the processor then refuses the prompt).
    GenerationRequest conversation = alone;
    Sizes last                     = page_sizes(only);
    int changes                    = 0;
    for (int turn = 1; turn <= 16; ++turn) {
        conversation.messages.push_back(media_turn(ContentKind::Image, shot));
        const DocumentResolution step = resolve(conversation);
        const Sizes sizes             = page_sizes(step);
        const bool fits = step.page_tokens + static_cast<std::uint64_t>(turn) * 2'040 <= kVisionTokens;
        failures += check(sizes.size() == 32 && fits == (turn <= 15),
                          "turn " + std::to_string(turn) + ": " + std::to_string(step.page_tokens) + " page tokens");
        if (turn == 15) { failures += check(sizes == Sizes(32, "256x256"), "the last pages are not the smallest"); }
        if (turn == 16) { failures += check(sizes == page_sizes(only), "pages shrank although they cannot fit"); }
        if (turn <= 15 && sizes != last) { ++changes; }
        last = sizes;
    }
    failures += check(changes == 8, "15 screenshots changed the page sizes " + std::to_string(changes) + " times, not 8");

    // Without a PDF nothing is read, nor for a model without a vision limit of its own.
    GenerationRequest text_document;
    text_document.messages.push_back(media_turn(ContentKind::Image, shot));
    ContentPart note;
    note.kind     = ContentKind::Document;
    note.document = std::make_shared<DocumentSource>(DocumentSource{.text = "A note."});
    text_document.messages.back().content.push_back(note);
    acquired = 0;
    (void)resolve(text_document);
    failures += check(acquired == 0, "an image beside a text document was read to size pages");
    acquired = 0;
    failures += check(unshrunk(with_shot) == Sizes(32, "896x1152") && acquired == 1,
                      "a model without a vision limit had its pages shrunk, or its image read twice");

    // A video, whose tokens only the processor knows: the prompt is prepared again a step smaller until it fits.
    GenerationRequest with_video = alone;
    with_video.messages.push_back(media_turn(ContentKind::Video, {1, 2, 3}));
    int attempts = 0;
    const auto prepare_beside = [&](std::uint64_t video_tokens) {
        attempts = 0;
        return infernix::serve::prepare_with_fitting_pages(
            [&](std::uint64_t limit) { return resolve_documents(with_video, options_with(true, limit)); },
            [&](const DocumentResolution& documents) {
                ++attempts;
                const std::uint64_t total = documents.page_tokens + video_tokens;
                if (total > kVisionTokens) {
                    throw infernix::RequestError(infernix::ContextLengthDetails{
                        .prompt_tokens = total - 1U, .max_context = kVisionTokens, .exact = false, .vision = true});
                }
                return documents.page_tokens;
            });
    };
    failures += check(prepare_beside(500) == 32'256 && attempts == 1, "a video that fits changed the pages");
    const std::uint64_t beside_video = prepare_beside(9'000);
    failures += check(beside_video == 19'712 && attempts == 4,
                      "pages beside a video of 9,000 tokens took " + std::to_string(beside_video) + " tokens after " +
                          std::to_string(attempts) + " attempts");
    std::optional<infernix::ContextLengthDetails> refused;
    try {
        (void)prepare_beside(32'700);
    } catch (const infernix::RequestError& error) { refused = error.context_length(); }
    failures += check(refused && refused->vision && attempts == 9,
                      "a video that leaves no room for the smallest pages: " + std::to_string(attempts) + " attempts");
    // Another refusal is not retried.
    attempts     = 0;
    bool overrun = false;
    try {
        (void)infernix::serve::prepare_with_fitting_pages(
            [&](std::uint64_t limit) { return resolve_documents(with_video, options_with(true, limit)); },
            [&](const DocumentResolution&) -> int {
                ++attempts;
                throw infernix::RequestError(
                    infernix::ContextLengthDetails{.prompt_tokens = 200'000, .max_context = 131'072});
            });
    } catch (const infernix::RequestError&) { overrun = true; }
    failures += check(overrun && attempts == 1, "a prompt over the context was prepared again with smaller pages");
    return failures;
}

// DR-057, 144, 145, 220, 221, 264, 281, 677 and 936: empty and reversed ranges, Unicode whitespace, blank-line and
// CR-only paragraph breaks, a quotation the document no longer holds, and CJK punctuation inside a cite tag.
int test_citation_boundaries() {
    int failures = 0;
    const std::string nbsp = "\xC2\xA0", narrow_nbsp = "\xE2\x80\xAF";
    // DR-221: a no-break space after a full stop separates sentences like any other space.
    for (const std::string& space : {nbsp, narrow_nbsp}) {
        failures += check(pieces("First one." + space + "Second one.").size() == 2,
                          "a Unicode space did not end a sentence");
    }
    // DR-264 and DR-677: a blank line ends a sentence before a lowercase word, and CR alone makes line breaks.
    failures += check(pieces("First ends.\n\nsecond paragraph").size() == 2, "a blank line before lowercase text did not break");
    failures += check(pieces("First ends.\r\n\r\nsecond paragraph").size() == 2, "a CRLF blank line did not break");
    failures += check(pieces("alpha beta\r\rgamma delta").size() == 2, "a CR-only blank line did not break");
    failures += check(pieces("alpha beta\r\ngamma delta").size() == 1, "one CRLF made a paragraph break");

    CitationRegistry registry = sample_registry();
    CitableSource blank;
    blank.index  = 2;
    blank.chunks = {CitationChunk{.text = "   ", .start = 0, .end = 3, .page = 0}};
    registry.add(blank);
    CitableSource trailing;
    trailing.index  = 3;
    trailing.chunks = {CitationChunk{.text = "Water is wet." + nbsp, .start = 0, .end = 14, .page = 0}};
    registry.add(trailing);
    const auto ids = [&](std::size_t source, std::uint64_t start, std::uint64_t end, std::string cited = "") {
        return registry.ids_for({.kind = CitationLocation::Kind::Char, .source_index = source, .start = start, .end = end, .cited_text = std::move(cited)});
    };
    // DR-057: empty or reversed ranges inside a chunk cite nothing; the adjacent nonempty one does.
    failures += check(ids(0, 25, 25).empty() && ids(0, 30, 22).empty() && ids(0, 25, 26) == std::vector<CitationId>{CitationId{0, 1}},
                      "an empty or reversed char range cited a chunk");
    // DR-220: a blank document has no citable text; DR-144: nor does a trailing no-break space.
    failures += check(ids(2, 0, 3).empty(), "a whitespace-only document gave a citation");
    failures += check(ids(3, 13, 14).empty() && ids(3, 0, 14) == std::vector<CitationId>{CitationId{3, 0}},
                      "a trailing no-break space was cited as text");
    // DR-281: the coordinates name a different text than the one the answer cited.
    failures += check(ids(0, 20, 36, "Something the document never said.").empty() &&
                          ids(0, 20, 36, "The sky is blue.") == std::vector<CitationId>{CitationId{0, 1}},
                      "a citation of text the source does not hold was bound to it");

    // DR-936: a PDF quotation no longer on the page is not widened to the page.
    CitationRegistry pdf;
    CitableSource page;
    page.format = DocumentSource::Format::Pdf;
    page.chunks = {CitationChunk{.text = "One. ", .start = 0, .end = 0, .page = 1},
                   CitationChunk{.text = "Two. ", .start = 0, .end = 0, .page = 1},
                   CitationChunk{.text = "Three.", .start = 0, .end = 0, .page = 1}};
    pdf.add(page);
    const auto page_ids = [&](std::string cited) {
        return pdf.ids_for({.kind = CitationLocation::Kind::Page, .source_index = 0, .start = 1, .end = 2, .cited_text = std::move(cited)});
    };
    failures += check(page_ids("Two. ") == std::vector<CitationId>{CitationId{0, 1}} && page_ids("A stale quote.").empty() &&
                          page_ids("").size() == 3,
                      "a stale PDF quotation was widened to its whole page");

    // DR-145: a tag around CJK punctuation attaches to the text before it, however the stream is cut.
    const std::string input = "Sales rose <cite ids=\"0.1\">\xE3\x80\x82</cite> Next";
    const Parsed whole      = run_parser(sample_registry(), {input});
    failures += check(whole.text == "Sales rose {^0:1-1|\xE3\x80\x82} Next", "CJK punctuation opened a cited span: " + whole.text);
    std::vector<std::string_view> bytes;
    for (std::size_t i = 0; i < input.size(); ++i) { bytes.push_back(std::string_view(input).substr(i, 1)); }
    failures += check(run_parser(sample_registry(), bytes).text == whole.text, "a split CJK character changed the spans");
    failures += check(run_parser(sample_registry(), {"<cite ids=\"0.1\">\xE4\xB8\xAD\xE6\x96\x87</cite>"}).text ==
                          "{0:1-1|\xE4\xB8\xAD\xE6\x96\x87}",
                      "CJK letters did not open a cited span");
    return failures;
}

// IC-D292: a chunk outside the location's range is passed over without reading its text. The oracle reads every
// chunk whole (a chunk's significant range: its first to one past its last character that is no whitespace).
int test_char_locations_against_every_chunk() {
    // Whitespace, then not: ASCII, U+00A0, U+3000 and U+2028 against letters of one to four bytes.
    const std::array<std::string, 9> spaces = {" ", "\n", "\t", "\r", "\xC2\xA0", "\xE3\x80\x80", "\xE2\x80\xA8", " ", " "};
    const std::array<std::string, 6> letters = {"a", "b", ".", "\xC3\xA9", "\xE4\xB8\xAD", "\xF0\x9F\x99\x82"};
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto below    = [&](std::uint64_t n) {
        state ^= state << 13U;
        state ^= state >> 7U;
        state ^= state << 17U;
        return state % n;
    };
    int failures = 0;
    for (int document = 0; document < 2000 && failures == 0; ++document) {
        CitableSource source;
        source.format = document % 4 == 3 ? DocumentSource::Format::Content : DocumentSource::Format::Text;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> significant;
        std::uint64_t point = 0;
        const std::uint64_t chunks = below(7);
        for (std::uint64_t index = 0; index < chunks; ++index) {
            CitationChunk chunk;
            chunk.start               = point;
            std::uint64_t first       = 0;
            std::uint64_t last        = 0;
            bool seen                 = false;
            const std::uint64_t length = below(9);
            const bool blank           = below(5) == 0;
            for (std::uint64_t at = 0; at < length; ++at, ++point) {
                if (blank || below(3) == 0) {
                    chunk.text += spaces[below(spaces.size())];
                    continue;
                }
                chunk.text += letters[below(letters.size())];
                if (!seen) { first = point; }
                seen = true;
                last = point + 1U;
            }
            chunk.end = point;
            if (source.format == DocumentSource::Format::Content) {
                chunk.start = index;
                chunk.end   = index + 1U;
                first       = chunk.start;
                last        = chunk.end;
                seen        = true;
            }
            significant.push_back(seen ? std::pair{first, last} : std::pair{chunk.start, chunk.start});
            source.chunks.push_back(std::move(chunk));
        }
        const DocumentSource::Format format = source.format;
        CitationRegistry registry;
        registry.add(std::move(source));
        const std::uint64_t limit = (format == DocumentSource::Format::Content ? chunks : point) + 3U;
        for (std::uint64_t start = 0; start < limit; ++start) {
            for (std::uint64_t end = 0; end < limit; ++end) {
                std::vector<CitationId> expected;
                for (std::size_t chunk = 0; end > start && chunk < significant.size(); ++chunk) {
                    const auto [from, to] = significant[chunk];
                    if (from < to && from < end && to > start) {
                        expected.push_back(CitationId{0, static_cast<std::uint32_t>(chunk)});
                    }
                }
                const CitationLocation location{.kind = format == DocumentSource::Format::Text ? CitationLocation::Kind::Char
                                                                                               : CitationLocation::Kind::ContentBlock,
                                                .source_index = 0, .start = start, .end = end, .cited_text = ""};
                if (registry.ids_for(location) != expected) {
                    failures += check(false, "document " + std::to_string(document) + ": [" + std::to_string(start) + ", " +
                                                 std::to_string(end) + ") cites other chunks than the whole scan");
                    start = end = limit;
                }
            }
        }
    }

    // 500 citations over a 1 MB text: each walks only the chunks its range overlaps (about 2 s before).
    CitableSource large;
    large.format = DocumentSource::Format::Text;
    const std::string sentence = "The measured value of the sample was recorded in the table below. ";
    for (std::uint64_t at = 0; at + sentence.size() <= (std::size_t{1} << 20U); at += sentence.size()) {
        large.chunks.push_back(CitationChunk{.text = sentence, .start = at, .end = at + sentence.size(), .page = 0});
    }
    const std::uint64_t width = sentence.size();
    CitationRegistry registry;
    registry.add(std::move(large));
    const auto began = std::chrono::steady_clock::now();
    std::size_t cited = 0;
    for (std::uint64_t citation = 0; citation < 500; ++citation) {
        cited += registry.ids_for({.kind = CitationLocation::Kind::Char, .source_index = 0, .start = citation * width,
                                   .end = citation * width + 10, .cited_text = ""})
                     .size();
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    std::cout << "500 citations over 1 MB: " << seconds * 1000.0 << " ms\n";
    failures += check(cited == 500, "the large document's citations did not each cite one sentence");
    failures += check(seconds < 0.25, "citations read the whole document each");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_char_locations_against_every_chunk();
    failures += test_sentences();
    failures += test_citation_boundaries();
    failures += test_registry();
    failures += test_cite_parser();
    failures += test_document_rendering();
    failures += test_response_blocks();
    failures += test_history_identity();
    failures += test_render_size();
    failures += test_pdf();
    failures += test_pdf_pages_beside_media();
    failures += test_pdf_cache_concurrent_render();
    failures += test_pdf_cache_keeps_the_size_in_use();
    failures += test_citation_index_of_reordered_results();
    if (failures != 0) {
        std::cerr << failures << " citation check(s) failed\n";
        return 1;
    }
    std::cout << "citations: all checks passed\n";
    return 0;
}
