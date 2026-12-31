// Measures a model's token-frequency ranking through the public Engine, as NInfer measured Qwen's: the model's own most
// probable token at every assistant position of a chat corpus (teacher-forced on the corpus's text), counted per stratum.
//
//   infernix_token_ranking <artifact> --corpus train.jsonl --output PREFIX --vocab V [--context N]
//
// The corpus is tools/freq_corpus/prepare_corpus.py's JSONL. Writes PREFIX.counts.i64 (int64 LE; row 0 = total[V], rows
// 1..5 = strata[V] in the order below) and PREFIX.manifest.json, both only when the whole corpus was read and at least
// one position was ranked. Every five minutes (and at the end) it saves PREFIX.checkpoint, one file holding the
// counts, the progress and what they were measured from (artifact, corpus prefix, vocabulary, context): a stopped run
// resumes from it, and a checkpoint of other inputs is refused. A second run on the same PREFIX is refused while one
// holds PREFIX.lock.

#include "models/digest.h"
#include "infernix/engine.h"

#include "bench_io.h"
#include "bench_lock.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using nlohmann::json;
namespace fs = std::filesystem;

constexpr std::array<std::string_view, 5> kStrata{"en_chat", "zh_chat", "other_chat", "code", "math"};
constexpr std::string_view kMagic = "TKRKCHK1";

struct Options {
    fs::path artifact, corpus, output, ngram_volume;
    std::int32_t vocab   = 0;
    std::uint32_t context = 4096;
};

struct Progress {
    std::uint64_t lines = 0, used = 0, skipped = 0, truncated = 0, windows = 0, forwarded = 0, emitted = 0, hits = 0;
    std::array<std::uint64_t, kStrata.size()> strata{};
    double seconds = 0;
    // The corpus lines [0, lines) as bytes (each followed by one LF), hashed: the identity of the consumed prefix.
    std::uint64_t corpus_hash = 14695981039346656037ULL;
    std::string first_skip; // why the first conversation was skipped
};

Options parse(int argc, char** argv) {
    if (argc < 2) { throw std::invalid_argument("usage: infernix_token_ranking <artifact> --corpus F --output P --vocab V [--context N]"); }
    Options out;
    out.artifact = argv[1];
    for (int i = 2; i < argc; i += 2) {
        const std::string_view key = argv[i];
        if (i + 1 >= argc) { throw std::invalid_argument(std::string(key) + " needs a value"); }
        const char* value = argv[i + 1];
        if (key == "--corpus") {
            out.corpus = value;
        } else if (key == "--output") {
            out.output = value;
        } else if (key == "--vocab") {
            out.vocab = static_cast<std::int32_t>(bench_io::parse_count(value, "--vocab", 1, INT32_MAX));
        } else if (key == "--context") {
            out.context = static_cast<std::uint32_t>(bench_io::parse_count(value, "--context", 128, UINT32_MAX));
        } else if (key == "--ngram-volume") {
            out.ngram_volume = value; // Qwen3.8-Flash-Next
        } else {
            throw std::invalid_argument("unknown option " + std::string(key));
        }
    }
    if (out.corpus.empty() || out.output.empty() || out.vocab <= 0 || out.context < 128) {
        throw std::invalid_argument("--corpus, --output, --vocab and a --context of at least 128 are required");
    }
    return out;
}

fs::path with_suffix(const fs::path& prefix, std::string_view suffix) {
    fs::path out = prefix;
    out += suffix;
    return out;
}

int stratum_of(const std::string& name) {
    const auto it = std::find(kStrata.begin(), kStrata.end(), name);
    if (it == kStrata.end()) { throw std::runtime_error("unknown stratum " + name); }
    return static_cast<int>(it - kStrata.begin());
}

// Some chat templates write the reasoning block only on the last assistant turn (Qwen3.6's). The earlier turns are then
// history in a form the model never writes, and its top token there is mostly the end of the turn, so they are not
// counted. A template that opens every assistant turn the same way keeps them all.
void keep_turns_in_model_form(const infernix::Engine& engine, infernix::ChatTokens& chat) {
    const std::size_t n = chat.ids.size();
    const auto opens_turn = [&](std::size_t i) { return chat.generated[i] != 0 && (i == 0 || chat.generated[i - 1] == 0); };
    const auto reasons    = [&](std::size_t i) { return engine.detokenize(std::span(&chat.ids[i], 1)) == "<think>"; };
    bool any_reasoning    = false;
    for (std::size_t i = 0; i < n && !any_reasoning; ++i) { any_reasoning = opens_turn(i) && reasons(i); }
    if (!any_reasoning) { return; }
    for (std::size_t i = 0; i < n;) {
        if (!opens_turn(i)) {
            ++i;
            continue;
        }
        std::size_t end = i;
        while (end < n && chat.generated[end] != 0) { ++end; }
        if (!reasons(i)) { std::fill(chat.generated.begin() + static_cast<std::ptrdiff_t>(i),
                                     chat.generated.begin() + static_cast<std::ptrdiff_t>(end), std::uint8_t{0}); }
        i = end;
    }
}

// The roles a corpus record may use, each as the chat template renders it. The corpus is text turns: a role this tool
// cannot render faithfully (a tool result needs its call) is an error, not a different conversation.
infernix::ChatRole role_of(const std::string& name) {
    if (name == "user") { return infernix::ChatRole::User; }
    if (name == "assistant") { return infernix::ChatRole::Assistant; }
    if (name == "system") { return infernix::ChatRole::System; }
    if (name == "developer") { return infernix::ChatRole::Developer; }
    throw std::runtime_error("unsupported message role `" + name + "` (user, assistant, system and developer only)");
}

infernix::PromptInput prompt_of(const json& record) {
    infernix::PromptInput input;
    for (const json& message : record.at("messages")) {
        infernix::ChatMessage out;
        out.role = role_of(message.at("role").get<std::string>());
        out.parts.push_back(infernix::MessagePart{.kind  = infernix::MessagePartKind::Text,
                                                  .text  = message.at("content").get<std::string>(),
                                                  .media = {}});
        input.messages.push_back(std::move(out));
    }
    return input;
}

json totals(const Progress& p, const std::vector<std::int64_t>& counts, std::int32_t vocab) {
    std::uint64_t distinct = 0;
    for (std::int32_t i = 0; i < vocab; ++i) { distinct += counts[static_cast<std::size_t>(i)] != 0 ? 1U : 0U; }
    return {{"convs_seen", p.lines},
            {"convs_used", p.used},
            {"convs_skipped", p.skipped},
            {"convs_truncated", p.truncated},
            {"windows", p.windows},
            {"tokens_forwarded", p.forwarded},
            {"emit_positions", p.emitted},
            {"argmax_equals_corpus_token", p.hits},
            {"distinct_emitted_tokens", distinct},
            {"seconds", p.seconds}};
}

std::string hex(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(value));
    return text;
}

// What a checkpoint's counts were measured from (everything but the corpus prefix, which is checked as the prefix is
// read again): the artifact's size and the hash of its first MiB, the settings that decide what is counted.
json fingerprint(const Options& o) {
    std::ifstream artifact(o.artifact, std::ios::binary);
    std::vector<char> head(1 << 20);
    artifact.read(head.data(), static_cast<std::streamsize>(head.size()));
    if (artifact.bad()) { throw std::runtime_error("cannot read " + o.artifact.string()); }
    const auto got = static_cast<std::size_t>(artifact.gcount());
    std::error_code ec;
    return {{"artifact", o.artifact.filename().string()},
            {"artifact_bytes", fs::file_size(o.artifact, ec)},
            {"artifact_head_hash", hex(bench_io::fnv1a64(head.data(), got))},
            {"ngram_volume", o.ngram_volume.filename().string()},
            {"vocab", o.vocab},
            {"context", o.context},
            {"strata", kStrata}};
}

// One checkpoint file, written whole and renamed into place: magic, the JSON header's size, the header (progress,
// fingerprint, the counts' size) and the counts. The counts and the position they were counted to cannot come from
// different saves.
void save_checkpoint(const Options& o, const Progress& p, const std::vector<std::int64_t>& counts, const json& print) {
    const std::size_t counts_bytes = counts.size() * sizeof(std::int64_t);
    const std::string header = json{{"lines", p.lines},         {"used", p.used},       {"skipped", p.skipped},
                                    {"truncated", p.truncated}, {"windows", p.windows}, {"forwarded", p.forwarded},
                                    {"emitted", p.emitted},     {"hits", p.hits},       {"strata", p.strata},
                                    {"seconds", p.seconds},     {"corpus_hash", hex(p.corpus_hash)},
                                    {"fingerprint", print},     {"counts_bytes", counts_bytes}}
                                   .dump();
    bench_io::StagedOutput out(with_suffix(o.output, ".checkpoint"));
    const std::uint64_t size = header.size();
    out.stream().write(kMagic.data(), static_cast<std::streamsize>(kMagic.size()));
    out.stream().write(reinterpret_cast<const char*>(&size), sizeof size);
    out.stream().write(header.data(), static_cast<std::streamsize>(header.size()));
    out.stream().write(reinterpret_cast<const char*>(counts.data()), static_cast<std::streamsize>(counts_bytes));
    out.commit();
}

// Loads PREFIX.checkpoint when there is one: every byte it announces must be there, and its fingerprint must be this
// run's. Returns the corpus hash the first p.lines lines must have.
bool resume(const Options& o, Progress& p, std::vector<std::int64_t>& counts, const json& print, std::uint64_t& expected_hash) {
    const fs::path path = with_suffix(o.output, ".checkpoint");
    if (!fs::exists(path)) { return false; }
    std::ifstream in(path, std::ios::binary);
    std::vector<char> bytes(static_cast<std::size_t>(fs::file_size(path)));
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in || static_cast<std::size_t>(in.gcount()) != bytes.size()) { throw std::runtime_error("cannot read all of " + path.string()); }
    if (bytes.size() < kMagic.size() + 8 || std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0) {
        throw std::runtime_error(path.string() + " is not a checkpoint of this tool");
    }
    std::uint64_t header_size = 0;
    std::memcpy(&header_size, bytes.data() + kMagic.size(), sizeof header_size);
    const std::size_t header_at = kMagic.size() + 8;
    if (header_size > bytes.size() - header_at) { throw std::runtime_error(path.string() + " is truncated"); }
    const json s = json::parse(std::string_view(bytes.data() + header_at, header_size));
    const std::size_t counts_bytes = s.at("counts_bytes").get<std::size_t>();
    if (counts_bytes != counts.size() * sizeof(std::int64_t) || bytes.size() != header_at + header_size + counts_bytes) {
        throw std::runtime_error(path.string() + " is truncated or was written for another vocabulary");
    }
    if (s.at("fingerprint") != print) {
        throw std::runtime_error(path.string() + " was measured from other inputs (artifact, vocabulary, context or settings): " +
                                 s.at("fingerprint").dump() + " vs " + print.dump() + "; remove it to start again");
    }
    std::memcpy(counts.data(), bytes.data() + header_at + header_size, counts_bytes);
    p.lines = s.at("lines"), p.used = s.at("used"), p.skipped = s.at("skipped"), p.truncated = s.at("truncated");
    p.windows = s.at("windows"), p.forwarded = s.at("forwarded"), p.emitted = s.at("emitted"), p.hits = s.at("hits");
    p.strata  = s.at("strata").get<std::array<std::uint64_t, kStrata.size()>>();
    p.seconds = s.at("seconds");
    expected_hash = std::stoull(s.at("corpus_hash").get<std::string>(), nullptr, 16);
    return true;
}

void fold_line(std::uint64_t& hash, const std::string& line) {
    hash = bench_io::fnv1a64(line.data(), line.size(), hash);
    hash = bench_io::fnv1a64("\n", 1, hash);
}

int run(const Options& o) {
    // Neither the outputs, the checkpoint nor the lock may be a file this run reads.
    for (const std::string_view suffix : {".counts.i64", ".manifest.json", ".checkpoint", ".lock"}) {
        bench_io::refuse_alias(with_suffix(o.output, suffix), {o.corpus, o.artifact, o.ngram_volume}, "output");
    }
    bench_io::ExclusiveFile lock(with_suffix(o.output, ".lock"));
    const json print = fingerprint(o);

    infernix::EngineOptions engine_options;
    engine_options.artifact_path = o.artifact;
    engine_options.purpose       = infernix::EnginePurpose::CausalScoring;
    engine_options.max_context   = o.context;
    engine_options.prefill_chunk = o.context / 128 * 128;
    if (!o.ngram_volume.empty()) { engine_options.ngram_volume_path = o.ngram_volume; }
    infernix::Engine engine(std::move(engine_options));

    const std::size_t rows = kStrata.size() + 1, vocab = static_cast<std::size_t>(o.vocab);
    std::vector<std::int64_t> counts(rows * vocab, 0);
    Progress p;
    std::uint64_t expected_hash = 0;
    if (resume(o, p, counts, print, expected_hash)) { std::cout << "resuming after " << p.lines << " conversations" << std::endl; }
    const std::uint64_t resume_at = p.lines;
    const double earlier          = p.seconds;
    p.corpus_hash                 = 14695981039346656037ULL;

    std::ifstream corpus(o.corpus, std::ios::binary);
    if (!corpus) { throw std::runtime_error("cannot read " + o.corpus.string()); }
    const Clock::time_point started = Clock::now();
    Clock::time_point next_save = started + std::chrono::minutes(5), next_print = started + std::chrono::seconds(30);
    std::string line;
    std::uint64_t index = 0;

    const auto skip = [&](const std::string& why) {
        ++p.skipped;
        if (p.first_skip.empty()) { p.first_skip = "conversation " + std::to_string(index) + ": " + why; }
    };
    const auto process = [&](const std::string& text) {
        const json record = json::parse(text);
        const int stratum = stratum_of(record.at("stratum").get<std::string>());
        infernix::PromptInput input = prompt_of(record); // an unsupported role stops the run, it is not a skipped conversation
        infernix::ChatTokens chat;
        try {
            chat = engine.tokenize_chat(std::move(input));
        } catch (const std::exception& error) {
            skip(error.what());
            return;
        }
        const std::size_t n = chat.ids.size();
        if (n < 2) {
            skip("fewer than two tokens");
            return;
        }
        keep_turns_in_model_form(engine, chat);
        ++p.used;
        p.truncated += n > o.context ? 1U : 0U;
        // Each assistant position is scored once, with up to `context` tokens and at least half of them as history.
        std::size_t position = 1;
        while (position < n) {
            if (chat.generated[position] == 0) {
                ++position;
                continue;
            }
            const std::size_t begin = position <= o.context / 2 ? 0 : position - o.context / 2;
            const std::size_t end   = std::min<std::size_t>(n, begin + o.context);
            std::vector<infernix::TokenId> window(chat.ids.begin() + static_cast<std::ptrdiff_t>(begin),
                                                  chat.ids.begin() + static_cast<std::ptrdiff_t>(end));
            infernix::ScoreOptions options;
            options.argmax_only = true;
            const infernix::ScoreResult result =
                engine.score_tokens(std::move(window), static_cast<std::uint32_t>(position - begin), std::move(options));
            ++p.windows;
            p.forwarded += end - begin;
            for (std::size_t target = position; target < end; ++target) {
                if (chat.generated[target] == 0) { continue; }
                const infernix::TokenId id = result.top_ids[target - position];
                if (id < 0 || id >= o.vocab) { throw std::runtime_error("a scored id lies outside the vocabulary"); }
                ++counts[static_cast<std::size_t>(id)];
                ++counts[(static_cast<std::size_t>(stratum) + 1) * vocab + static_cast<std::size_t>(id)];
                ++p.strata[static_cast<std::size_t>(stratum)];
                ++p.emitted;
                p.hits += id == chat.ids[target] ? 1U : 0U;
            }
            position = end;
        }
    };

    while (std::getline(corpus, line)) {
        ++index;
        fold_line(p.corpus_hash, line);
        if (index <= resume_at) {
            if (index == resume_at && p.corpus_hash != expected_hash) {
                throw std::runtime_error("the first " + std::to_string(resume_at) + " lines of " + o.corpus.string() +
                                         " are not the ones the checkpoint was counted from; remove " +
                                         with_suffix(o.output, ".checkpoint").string() + " to start again");
            }
            continue;
        }
        p.lines = index;
        process(line);
        // Time-driven, whether or not this line counted anything: a long run of skipped lines is checkpointed too.
        const Clock::time_point now = Clock::now();
        p.seconds = earlier + std::chrono::duration<double>(now - started).count();
        if (now >= next_print) {
            std::cout << p.lines << " conversations, " << p.emitted << " positions, "
                      << static_cast<std::uint64_t>(static_cast<double>(p.forwarded) / std::max(p.seconds, 1e-3)) << " tok/s" << std::endl;
            next_print = now + std::chrono::seconds(30);
        }
        if (now >= next_save) {
            save_checkpoint(o, p, counts, print);
            next_save = now + std::chrono::minutes(5);
        }
    }
    // The loop also ends when the corpus could not be read: only a stream that reached its end is a whole corpus.
    if (corpus.bad() || !corpus.eof()) { throw std::runtime_error("reading " + o.corpus.string() + " failed after " + std::to_string(index) + " lines"); }
    if (resume_at > index) { throw std::runtime_error(o.corpus.string() + " has fewer lines than the checkpoint's " + std::to_string(resume_at)); }
    p.seconds = earlier + std::chrono::duration<double>(Clock::now() - started).count();
    if (p.emitted == 0) {
        throw std::runtime_error("no assistant position was ranked: " + std::to_string(p.lines) + " conversations seen, " +
                                 std::to_string(p.skipped) + " skipped" +
                                 (p.first_skip.empty() ? "" : " (first: " + p.first_skip + ")") +
                                 "; nothing was published");
    }
    save_checkpoint(o, p, counts, print);
    engine.stop();

    json strata = json::object();
    for (std::size_t i = 0; i < kStrata.size(); ++i) { strata[std::string(kStrata[i])] = p.strata[i]; }
    json final_totals = totals(p, counts, o.vocab);
    if (p.skipped != 0) { final_totals["first_skip"] = p.first_skip; }
    const json manifest{
        {"artifact_type", "freq_measure_ranking"},
        {"schema_version", 1},
        {"status", "complete"},
        {"mode", "teacher_forced_argmax"},
        {"serving_form", "chat-template conversations; the model's argmax at each assistant token, teacher-forced on the corpus"},
        {"corpus", o.corpus.filename().string()},
        {"weights", o.artifact.filename().string()},
        {"measured_from", print}, // the artifact whose tokenizer the ids belong to (tools/freq_corpus/bind_ranking.py)
        {"counts_file", with_suffix(o.output, ".counts.i64").filename().string()},
        {"counts_layout", "int64 LE; row 0 = total[vocab]; rows 1..5 = strata[vocab] in strata_order"},
        {"counts_version", 1},
        {"counts_sha256", infernix::models::sha256_hex(infernix::models::sha256(std::span<const std::uint8_t>(
                               reinterpret_cast<const std::uint8_t*>(counts.data()), counts.size() * sizeof(std::int64_t))))},
        {"counts_rows", rows},
        {"vocab", o.vocab},
        {"context", o.context},
        {"strata_order", kStrata},
        {"strata_emit_counts", strata},
        {"totals", final_totals}};
    // The manifest of an earlier run describes the counts being replaced: it goes first, so a failure between the two
    // writes leaves counts with no manifest (an incomplete run), never new counts under the old totals.
    {
        std::error_code removed;
        fs::remove(with_suffix(o.output, ".manifest.json"), removed);
        if (removed) { throw std::runtime_error("cannot remove the earlier " + with_suffix(o.output, ".manifest.json").string() + ": " + removed.message()); }
    }
    bench_io::write_file_atomic(with_suffix(o.output, ".counts.i64"), counts.data(), counts.size() * sizeof(std::int64_t));
    const std::string text = manifest.dump(1);
    bench_io::write_file_atomic(with_suffix(o.output, ".manifest.json"), text.data(), text.size());
    std::cout << "done: " << manifest.at("totals").dump() << std::endl;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << std::endl;
        return 1;
    }
}
