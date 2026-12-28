// The quality tools' outputs against their inputs (apps/perplexity/output_paths.h, candidates RX-72), on temporary
// files:
//
// 1. open_reference_files reads --kl-reference before it creates --save-top-tokens: the same file under its own
//    name, a relative alias or a hard link is refused and keeps every byte; a comparison recorded for other windows
//    is refused before the output exists; distinct files open both, and the saved one round-trips.
// 2. refuse_output_collisions: certify's derived outputs (OUT.json against a reference part's metadata), two outputs
//    naming one file, and unrelated files.
// 3. ReferenceReader's row checks (candidates RX-74): close ties read unchanged; a NaN target, a repeated id, an
//    inverted score order, a negative id and a bad row late in a later window are refused naming the window and
//    position; a target more probable than the recorded winner is refused (RX-413), and the divergence refuses an
//    invalid target on either side (RX-412).
// 4. DR-484/485/486/488/479/159/476: ReferenceWriter refuses the rows the reader refuses and publishes only a finished
//    file (an unfinished one leaves an earlier reference as it was); stored target log-probabilities are checked
//    against their top tokens; a token dump is written through a staged file; one physical document is one corpus
//    stream; the report's files and the corpus documents are outputs' collisions.
// 5. IC-D425/426/430: an adapter's two files are inputs; a comparison is read to its end before the new reference is
//    published; an unlisted target's probability counts towards the row's mass.

#include "infernix/types/basic.h"
#include "corpus.h"
#include "output_paths.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace infernix::perplexity;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// The call must throw; its message must contain `needle`.
void refused(const std::function<void()>& call, const std::string& needle, const std::string& label) {
    try {
        call();
    } catch (const std::exception& error) {
        require(std::string(error.what()).find(needle) != std::string::npos,
                label + ": refused, but the message lacks '" + needle + "': " + error.what());
        return;
    }
    throw std::runtime_error(label + ": accepted");
}

std::vector<char> bytes_of(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

const ReferenceHeader kHeader{
    .corpus_id = "corpus-a", .mode = "main", .context = 64, .stride = 32, .top_k = 2, .vocabulary = "00000000000000aa"};

ReferenceWindow window() {
    return ReferenceWindow{.stream_index    = 0,
                           .target_begin    = 1,
                           .target_end      = 2,
                           .input_hash      = 7,
                           .target_logprobs = {-0.5F},
                           .top_ids         = {11, 12},
                           .top_logprobs    = {-0.3F, -1.5F}};
}

void write_reference(const fs::path& path) {
    ReferenceWriter writer(path, kHeader);
    writer.write(window());
    writer.finish();
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() / ("infernix_quality_outputs_" + std::to_string(std::random_device{}()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

void reference_files() {
    TempDir dir;
    const fs::path reference = dir.path / "lossless.ref";
    write_reference(reference);
    const std::vector<char> original = bytes_of(reference);
    require(original.size() > 40, "the reference holds its window");

    const auto intact = [&](const std::string& label) {
        require(bytes_of(reference) == original, label + ": the reference changed");
    };
    // The same file under its own name, a relative alias and a hard link.
    refused([&] { (void)open_reference_files(reference, reference, kHeader); }, "is the same file as --kl-reference",
            "save over the comparison");
    intact("save over the comparison");
    const fs::path alias = dir.path / "sub" / ".." / "lossless.ref";
    fs::create_directories(dir.path / "sub");
    refused([&] { (void)open_reference_files(alias, reference, kHeader); }, "is the same file", "a relative alias");
    intact("a relative alias");
    const fs::path link = dir.path / "linked.ref";
    std::error_code link_error;
    fs::create_hard_link(reference, link, link_error);
    if (!link_error) {
        refused([&] { (void)open_reference_files(link, reference, kHeader); }, "is the same file", "a hard link");
        intact("a hard link");
    } else {
        std::printf("hard link not available here (%s): case skipped\n", link_error.message().c_str());
    }
    // A comparison recorded for other windows is refused before the output is created.
    const fs::path fresh = dir.path / "design.ref";
    ReferenceHeader other = kHeader;
    other.context         = 128;
    refused([&] { (void)open_reference_files(fresh, reference, other); }, "--kl-reference was recorded for",
            "a comparison of other windows");
    require(!fs::exists(fresh), "a refused comparison created --save-top-tokens");
    intact("a comparison of other windows");
    // RX-1255: a comparison recorded under another vocabulary is refused (its ids name other tokens).
    ReferenceHeader respelled = kHeader;
    respelled.vocabulary      = "00000000000000bb";
    refused([&] { (void)open_reference_files(fresh, reference, respelled); }, "recorded with another vocabulary",
            "a comparison under another vocabulary");
    require(!fs::exists(fresh), "a refused vocabulary created --save-top-tokens");
    // Distinct files: both open; the comparison reads back and the saved one round-trips.
    {
        ReferenceFiles files = open_reference_files(fresh, reference, kHeader);
        require(files.save.has_value() && files.compare.has_value(), "distinct files open both");
        const ReferenceWindow read = files.compare->next();
        require(read.top_ids == window().top_ids, "the comparison reads its window");
        files.compare->finish();
        files.save->write(read);
        files.save->finish();
    }
    intact("distinct files");
    ReferenceReader saved(fresh);
    require(saved.next().top_logprobs == window().top_logprobs, "the saved reference round-trips");
    saved.finish();
}

// A reference of `windows` windows of `positions` rows each, three top tokens a row (ids 10, 11, 12 at -1.25, -1.25,
// -2: a tie kept in its stored order), with `spoil` applied to the window it names.
template <class T>
void put(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <class T>
void put_all(std::ofstream& out, const std::vector<T>& values) {
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
}

void put_text(std::ofstream& out, const std::string& text) {
    put(out, static_cast<std::uint32_t>(text.size()));
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

// A reference file as the format lays it out (apps/perplexity/distribution.cpp), whatever its rows hold.
struct RawReference {
    std::ofstream out;
    RawReference(const fs::path& path, const ReferenceHeader& header) : out(path, std::ios::binary | std::ios::trunc) {
        out.write("NINFTOPK", 8);
        put(out, std::uint32_t{2});
        put(out, header.top_k);
        put(out, header.context);
        put(out, header.stride);
        put_text(out, header.corpus_id);
        put_text(out, header.mode);
        put_text(out, header.vocabulary);
    }
    void write(const ReferenceWindow& window) {
        put(out, window.stream_index);
        put(out, window.target_begin);
        put(out, window.target_end);
        put(out, window.input_hash);
        put_all(out, window.target_logprobs);
        put_all(out, window.top_ids);
        put_all(out, window.top_logprobs);
    }
    void finish() {
        put(out, std::numeric_limits<std::uint32_t>::max());
        out.close();
    }
};

fs::path rows_reference(const fs::path& dir, const std::string& name, std::uint32_t windows, std::uint64_t positions,
                        std::uint32_t spoiled, const std::function<void(ReferenceWindow&)>& spoil) {
    ReferenceHeader header = kHeader;
    header.top_k           = 3;
    const fs::path path    = dir / name;
    RawReference writer(path, header);
    for (std::uint32_t w = 0; w < windows; ++w) {
        ReferenceWindow row{.stream_index = w, .target_begin = 1, .target_end = 1 + positions, .input_hash = 7};
        for (std::uint64_t p = 0; p < positions; ++p) {
            row.target_logprobs.push_back(-1.5F);
            row.top_ids.insert(row.top_ids.end(), {10, 11, 12});
            row.top_logprobs.insert(row.top_logprobs.end(), {-1.25F, -1.25F, -2.0F});
        }
        if (w == spoiled && spoil) { spoil(row); }
        writer.write(row);
    }
    writer.finish();
    return path;
}

// Reads every window of the reference; the last must be refused with `needle` in the message.
void refused_late(const fs::path& path, std::uint32_t windows, const std::string& needle, const std::string& label) {
    ReferenceReader reader(path);
    for (std::uint32_t w = 0; w + 1 < windows; ++w) { (void)reader.next(); }
    refused([&] { (void)reader.next(); }, needle, label);
}

void reference_rows() {
    TempDir dir;
    // Close ties: read back unchanged and in order.
    {
        const fs::path path = rows_reference(dir.path, "ties.ref", 2, 4, 0, nullptr);
        ReferenceReader reader(path);
        for (int w = 0; w < 2; ++w) {
            const ReferenceWindow read = reader.next();
            require(read.top_ids == std::vector<infernix::TokenId>({10, 11, 12, 10, 11, 12, 10, 11, 12, 10, 11, 12}) &&
                        read.top_logprobs.size() == 12 && read.top_logprobs[1] == -1.25F,
                    "tied scores read back unchanged and in their stored order");
        }
        reader.finish();
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // The two isolated errors of the review: a NaN target, and a token listed twice.
    refused_late(rows_reference(dir.path, "nan.ref", 1, 1, 0, [&](ReferenceWindow& w) { w.target_logprobs[0] = nan; }),
                 1, "window 0 position 1: the target log-probability is not finite", "a NaN target");
    refused_late(rows_reference(dir.path, "twice.ref", 1, 1, 0,
                                [](ReferenceWindow& w) {
                                    w.top_ids      = {4, 4, 12};
                                    w.top_logprobs = {-1.0F, -1.0F, -2.0F};
                                }),
                 1, "token 4 is listed twice", "a repeated id");
    refused_late(rows_reference(dir.path, "order.ref", 1, 1, 0,
                                [](ReferenceWindow& w) { w.top_logprobs = {-2.0F, -0.3F, -3.0F}; }),
                 1, "top score 1 is above the one before it", "an inverted order");
    refused_late(rows_reference(dir.path, "negative.ref", 1, 1, 0, [](ReferenceWindow& w) { w.top_ids[2] = -1; }), 1,
                 "top id 2 is negative", "a negative id");
    refused_late(rows_reference(dir.path, "inf.ref", 1, 1, 0,
                                [](ReferenceWindow& w) { w.top_logprobs[2] = -std::numeric_limits<float>::infinity(); }),
                 1, "top score 2 is not finite", "an infinite top score");
    // Rows no distribution gives (RX-178): a positive target log-probability, a positive top score, and top tokens
    // whose probabilities sum to 1.69; FP32 rounding's few units in the last place above 0 and 1 still read.
    refused_late(rows_reference(dir.path, "positive.ref", 1, 1, 0, [](ReferenceWindow& w) { w.target_logprobs[0] = 0.5F; }),
                 1, "the target log-probability 0.500000 is above 0", "a positive target log-probability");
    refused_late(rows_reference(dir.path, "score.ref", 1, 1, 0,
                                [](ReferenceWindow& w) { w.top_logprobs = {0.25F, -1.25F, -2.0F}; }),
                 1, "top score 0 (0.250000) is above 0", "a positive top score");
    refused_late(rows_reference(dir.path, "mass.ref", 1, 1, 0,
                                [](ReferenceWindow& w) { w.top_logprobs = {-0.25F, -0.25F, -2.0F}; }),
                 1, "the top tokens' probabilities sum to 1.69", "top probabilities summing above 1");
    {
        const fs::path path = rows_reference(dir.path, "rounding.ref", 1, 1, 0, [](ReferenceWindow& w) {
            w.target_logprobs[0] = 1.0e-7F;
            w.top_logprobs       = {1.0e-7F, -20.0F, -21.0F};
        });
        ReferenceReader reader(path);
        require(reader.next().top_logprobs[0] == 1.0e-7F, "a row FP32 rounding puts just above 0 and 1 reads");
        reader.finish();
    }
    {
        bool divergence_refused = false;
        try {
            const std::array<float, 2> impossible{-0.25F, -0.3F};
            const std::array<float, 2> fine{-1.0F, -2.0F};
            (void)position_divergence(impossible, fine, true, -0.25F, -1.0F);
        } catch (const std::runtime_error&) { divergence_refused = true; }
        require(divergence_refused, "the divergence of top probabilities summing above 1 is refused");
    }
    // RX-413: a target more probable than the recorded winner (0.8 against 0.4, runner-up 0.3) is refused naming the
    // position; a coherent target, a target tied with the winner and one inside the rounding allowance read.
    const auto winner = [](ReferenceWindow& w) { w.top_logprobs = {std::log(0.4F), std::log(0.3F), -3.0F}; };
    refused_late(rows_reference(dir.path, "outrank.ref", 1, 1, 0,
                                [&](ReferenceWindow& w) {
                                    winner(w);
                                    w.target_logprobs[0] = std::log(0.8F);
                                }),
                 1, "window 0 position 1: the target log-probability", "a target more probable than the winner");
    for (const float target : {std::log(0.2F), std::log(0.4F), std::log(0.4F) + 5.0e-4F}) {
        ReferenceReader reader(rows_reference(dir.path, "coherent.ref", 1, 1, 0, [&](ReferenceWindow& w) {
            winner(w);
            w.target_logprobs[0] = target;
        }));
        require(reader.next().target_logprobs[0] == target, "a target not above the winner reads");
        reader.finish();
    }
    // RX-412: position_divergence applies the target rule to both targets, whichever side is bad.
    {
        const std::array<float, 2> top{-1.0F, -2.0F};
        const float nan = std::numeric_limits<float>::quiet_NaN();
        require(position_divergence(top, top, true, -1.0F, -1.0F).delta_nll == 0.0, "valid targets give a zero change");
        for (const float bad : {0.25F, nan, std::numeric_limits<float>::infinity()}) {
            refused([&] { (void)position_divergence(top, top, true, bad, -1.0F); }, "invalid reference target",
                    "a bad reference target");
            refused([&] { (void)position_divergence(top, top, true, -1.0F, bad); }, "invalid evaluated target",
                    "a bad evaluated target");
        }
        require(position_divergence(top, top, true, 1.0e-7F, -1.0F).delta_nll > 0.0,
                "a target FP32 rounding puts just above 0 is used as it is");
        // IC-285: a row whose mass passes 1 by rounding says by how much; a proper one says nothing.
        const std::array<float, 1> whole{0.0F}, above{5.0e-5F};
        const auto rounded = position_divergence(whole, above, true, -1.0F, -1.0F);
        require(rounded.kl < 0.0 && rounded.excess > 4.9e-5 && rounded.excess < 5.1e-5, "the excess of a rounded row");
        require(position_divergence(top, top, true, -1.0F, -1.0F).excess == 0.0, "a proper row has no excess");
    }
    // RX-362: bytes after the end marker are refused by finish() and by the try_next iteration (certify's reader),
    // told apart from a missing marker; a clean file and an early stop still read.
    {
        const fs::path clean = rows_reference(dir.path, "clean.ref", 2, 2, 0, nullptr);
        const std::vector<char> original = bytes_of(clean);
        const auto variant = [&](const std::string& name, const std::function<void(std::vector<char>&)>& edit) {
            std::vector<char> data = original;
            edit(data);
            const fs::path path = dir.path / name;
            std::ofstream out(path, std::ios::binary);
            out.write(data.data(), static_cast<std::streamsize>(data.size()));
            return path;
        };
        const fs::path suffix = variant("suffix.ref", [](std::vector<char>& d) { d.insert(d.end(), {'x', 'y'}); });
        const fs::path doubled = variant("doubled.ref", [&](std::vector<char>& d) { d.insert(d.end(), original.begin(), original.end()); });
        const fs::path unmarked = variant("unmarked.ref", [](std::vector<char>& d) { d.resize(d.size() - 4); });
        for (const fs::path& path : {suffix, doubled}) {
            const std::string label = path.filename().string();
            refused([&] { ReferenceReader r(path); (void)r.next(); (void)r.next(); r.finish(); },
                    "bytes after its end marker", label + " through finish");
            refused([&] { ReferenceReader r(path); while (r.try_next()) {} },
                    "bytes after its end marker", label + " through try_next");
        }
        refused([&] { ReferenceReader r(unmarked); (void)r.next(); (void)r.next(); r.finish(); },
                "truncated top-token reference", "a missing end marker through finish");
        refused([&] { ReferenceReader r(unmarked); while (r.try_next()) {} },
                "truncated top-token reference", "a missing end marker through try_next");
        refused([&] { ReferenceReader r(clean); (void)r.next(); r.finish(); }, "more windows", "an unread window");
        ReferenceReader iterated(clean);
        int count = 0;
        while (iterated.try_next()) { ++count; }
        require(count == 2 && !iterated.try_next(), "a clean reference iterates to its end");
        iterated.finish();
        ReferenceReader partial(suffix); // an explicit early stop never reaches the marker
        (void)partial.next();
    }
    // A bad row late in a later window: the windows before it read, then the third window is refused at its last row.
    refused_late(rows_reference(dir.path, "late.ref", 3, 64, 2,
                                [&](ReferenceWindow& w) { w.top_logprobs[63 * 3 + 2] = nan; }),
                 3, "window 2 position 64: top score 2 is not finite", "a late bad row");
}

void collisions() {
    TempDir dir;
    const fs::path part = dir.path / "ref.part0";
    write_reference(part);
    std::ofstream(fs::path(part.string() + ".json")) << "{}";
    const auto out_files = [&](const fs::path& out) {
        return std::vector<NamedPath>{{"--out", out}, {"--out (.json)", fs::path(out.string() + ".json")}};
    };
    const std::vector<NamedPath> inputs{{"--reference", part},
                                        {"--reference's metadata", fs::path(part.string() + ".json")},
                                        {"--corpus", dir.path / "corpus.json"}};
    // OUT named as the part: OUT itself, and OUT.json the part's metadata.
    refused([&] { refuse_output_collisions(out_files(part), inputs); }, "--out " + part.string() + " is the same file",
            "certify --out naming a reference part");
    // A derived output alone: OUT.json is the part's metadata when OUT is "ref.part0" spelt otherwise.
    const std::vector<NamedPath> json_only{{"--out (.json)", fs::path(part.string() + ".json")}};
    refused([&] { refuse_output_collisions(json_only, inputs); }, "is the same file as --reference's metadata",
            "a derived output over an input");
    // Two outputs naming one file (not yet created).
    const std::vector<NamedPath> twice{{"--save-top-tokens", dir.path / "x.ref"}, {"--save-tokens", dir.path / "x.ref"}};
    refused([&] { refuse_output_collisions(twice, {}); }, "are the same file", "two outputs");
    // Unrelated files, and outputs left empty, pass.
    refuse_output_collisions(out_files(dir.path / "design"), inputs);
    const std::vector<NamedPath> empty{{"--save-tokens", fs::path{}}};
    refuse_output_collisions(empty, inputs);
    require(bytes_of(part).size() > 40, "the part is intact");
}

// DR-484/488: the writer refuses what the reader refuses, and publishes a finished file only.
void writer_publication() {
    TempDir dir;
    const fs::path path = dir.path / "out.ref";
    const fs::path staging = dir.path / "out.ref.tmp";
    write_reference(path);
    const std::vector<char> earlier = bytes_of(path);
    {
        // A run that stops (a refused comparison, a failed window) before finish() leaves the earlier reference.
        ReferenceWriter writer(path, kHeader);
        writer.write(window());
        require(fs::exists(staging), "the new reference is written beside its name");
        require(bytes_of(path) == earlier, "the earlier reference is untouched while the new one is written");
    }
    require(!fs::exists(staging), "an unfinished reference leaves no staging file");
    require(bytes_of(path) == earlier, "an unfinished reference leaves the earlier one as it was");
    {
        ReferenceWriter writer(path, kHeader);
        ReferenceWindow other = window();
        other.input_hash      = 99;
        writer.write(other);
        writer.finish();
    }
    require(!fs::exists(staging) && bytes_of(path) != earlier, "a finished reference replaces the earlier one");
    ReferenceReader reader(path);
    require(reader.next().input_hash == 99, "the published reference reads back");
    reader.finish();
    // A writer moved into an optional (open_reference_files) keeps its staging file.
    {
        std::optional<ReferenceWriter> held;
        held.emplace(dir.path / "held.ref", kHeader);
        ReferenceWriter moved(std::move(*held));
        moved.write(window());
        moved.finish();
    }
    require(fs::exists(dir.path / "held.ref") && !fs::exists(dir.path / "held.ref.tmp"), "a moved writer publishes");

    // Rows the reader refuses are refused when written.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::function<void(ReferenceWindow&)> spoilers[] = {
        [&](ReferenceWindow& w) { w.target_logprobs[0] = nan; },
        [](ReferenceWindow& w) { w.top_ids = {4, 4}; },
        [](ReferenceWindow& w) { w.top_logprobs = {-2.0F, -0.3F}; },
        [](ReferenceWindow& w) { w.top_ids[1] = -1; }};
    for (const auto& spoil : spoilers) {
        ReferenceWriter writer(dir.path / "bad.ref", kHeader);
        ReferenceWindow bad = window();
        spoil(bad);
        refused([&] { writer.write(bad); }, "invalid top-token reference row", "a row the reader would refuse");
    }
    require(!fs::exists(dir.path / "bad.ref") && !fs::exists(dir.path / "bad.ref.tmp"), "refused rows publish nothing");
}

// IC-D426: a comparison holding other windows than the run is found before the new reference takes its name.
void comparison_before_publication() {
    TempDir dir;
    const fs::path earlier = dir.path / "earlier.ref";
    write_reference(earlier);
    const std::vector<char> original = bytes_of(earlier);
    // One window beyond the run's; a missing end marker; bytes after it.
    const fs::path longer = dir.path / "longer.ref";
    {
        ReferenceWriter writer(longer, kHeader);
        writer.write(window());
        writer.write(window());
        writer.finish();
    }
    const fs::path unmarked = dir.path / "unmarked.ref";
    write_reference(unmarked);
    fs::resize_file(unmarked, fs::file_size(unmarked) - 4);
    const fs::path trailing = dir.path / "trailing.ref";
    write_reference(trailing);
    std::ofstream(trailing, std::ios::binary | std::ios::app) << "x";

    const std::pair<fs::path, std::string> bad[] = {
        {longer, "more windows"}, {unmarked, "truncated"}, {trailing, "bytes after its end marker"}};
    for (const auto& [comparison, needle] : bad) {
        for (const fs::path& save : {earlier, dir.path / "absent.ref"}) {
            {
                ReferenceFiles files = open_reference_files(save, comparison, kHeader);
                files.save->write(files.compare->next());
                refused([&] { files.finish(); }, needle, comparison.filename().string());
            }
            require(bytes_of(earlier) == original, "a failed comparison replaced the saved reference");
            require(!fs::exists(dir.path / "absent.ref"), "a failed comparison published a reference");
        }
    }
    // A matching comparison publishes.
    {
        ReferenceFiles files = open_reference_files(dir.path / "absent.ref", earlier, kHeader);
        files.save->write(files.compare->next());
        files.finish();
    }
    require(bytes_of(dir.path / "absent.ref") == original, "a clean comparison publishes the reference");
}

// IC-D425: an adapter selection is two files, neither of them the path the command line names, and both are inputs.
void adapter_files_are_inputs() {
    TempDir dir;
    const fs::path lora = dir.path / "lora";
    const fs::path loop = dir.path / "loop";
    fs::create_directories(lora);
    fs::create_directories(loop);
    const std::array<fs::path, 4> files{lora / "adapter_model.safetensors", lora / "adapter_config.json",
                                        loop / "ckpt_1.safetensors", loop / "ckpt_1.json"};
    for (const fs::path& file : files) { std::ofstream(file) << "original"; }
    const auto refuses = [&](const fs::path& out, const fs::path& lora_path, const fs::path& loop_path) {
        const std::vector<NamedPath> inputs = load_inputs(dir.path / "model.infernix", lora_path, loop_path);
        refused([&] { refuse_output_collisions(export_files(std::nullopt, out), inputs); }, "is the same file",
                "--save-tokens " + out.string());
    };
    for (const fs::path& selection : {lora, files[0]}) {
        refuses(files[0], selection, {});
        refuses(files[1], selection, {});
        refuses(lora / "." / "adapter_config.json", selection, {});
    }
    for (const fs::path& selection : {loop, files[2]}) {
        refuses(files[2], {}, selection);
        refuses(files[3], {}, selection);
    }
    // The sidecar, which no option names.
    refuses(dir.path / "model.infernix.ngram", {}, {});
    // An export whose staging file (<out>.tmp, truncated on creation) is another name of an input.
    std::error_code link_error;
    fs::create_hard_link(files[1], dir.path / "d.tmp", link_error);
    if (!link_error) { refuses(dir.path / "d", lora, {}); }
    // A new file beside the adapter's passes.
    refuse_output_collisions(export_files(std::nullopt, lora / "tokens.json"),
                             load_inputs(dir.path / "model.infernix", lora, loop));
    for (const fs::path& file : files) {
        const std::vector<char> data = bytes_of(file);
        require(std::string(data.begin(), data.end()) == "original", "an input changed");
    }
}

// DR-485: a stored target log-probability must agree with the row's top tokens for the token the run scores.
void reference_targets() {
    const fs::path path = "ref";
    const auto with_target = [](float stored) {
        ReferenceWindow row = window(); // top tokens 11 (-0.3) and 12 (-1.5)
        row.target_logprobs = {stored};
        return row;
    };
    const auto check = [&](float stored, infernix::TokenId target) {
        check_reference_targets(with_target(stored), std::vector<infernix::TokenId>{target}, 2, path);
    };
    check(-0.3F, 11);
    check(-1.5F, 12);
    check(-4.0F, 99); // outside the listed tokens, below the last one and within the mass they leave
    refused([&] { check(-0.5F, 11); }, "is listed with log-probability", "a target stored away from its listed entry");
    refused([&] { check(-0.5F, 12); }, "is listed with log-probability", "a second listed target");
    refused([&] { check(-0.5F, 99); }, "is outside the top tokens", "an unlisted target more probable than the cutoff");
    refused([&] { check_reference_targets(with_target(-0.3F), std::vector<infernix::TokenId>{11, 12}, 2, path); },
            "target tokens", "a different number of targets");

    // IC-D430: an unlisted target's probability comes on top of the listed ones. 0.60 + 0.35 leave 0.05.
    const auto beside = [&](double first, double second, double target, infernix::TokenId id) {
        ReferenceWindow row = window();
        row.top_logprobs    = {static_cast<float>(std::log(first)), static_cast<float>(std::log(second))};
        row.target_logprobs = {static_cast<float>(std::log(target))};
        check_reference_targets(row, std::vector<infernix::TokenId>{id}, 2, path);
    };
    refused([&] { beside(0.60, 0.35, 0.30, 3); }, "above 1", "three tokens of 125 %");
    beside(0.60, 0.35, 0.03, 3);
    beside(0.60, 0.35, 0.35, 12);   // listed: counted once
    beside(0.50, 0.20, 0.20, 3);    // tied with the last listed token
    beside(0.60, 0.35, 0.0505, 3);  // 1.0005: inside the rounding allowance
    refused([&] { beside(0.60, 0.35, 0.052, 3); }, "above 1", "a sum of 1.002");
}

// DR-479/159/476/486: one physical document is one stream; the report's files and the corpus documents are not
// available to an output; a token dump is written through a staged file.
void documents_reports_and_dumps() {
    TempDir dir;
    std::ofstream(dir.path / "a.txt") << "alpha text";
    std::ofstream(dir.path / "b.txt") << "beta text";
    const auto manifest = [&](const std::string& first, const std::string& second) {
        const fs::path path = dir.path / "manifest.json";
        std::ofstream(path) << R"({"corpus_id": "c", "streams": [{"id": "s1", "domain": "d", "path": ")" << first
                            << R"("}, {"id": "s2", "domain": "d", "path": ")" << second
                            << R"("}], "modes": {"quick": ["s1", "s2"], "full": ["s1", "s2"]}})";
        return path;
    };
    refused([&] { (void)load_corpus(manifest("a.txt", "a.txt"), false); }, "are the same document", "one file under two ids");
    refused([&] { (void)load_corpus(manifest("a.txt", "./a.txt"), false); }, "are the same document",
            "one file under two spellings");
    const CorpusSelection corpus = load_corpus(manifest("a.txt", "b.txt"), false);
    require(corpus.streams.size() == 2 && corpus.streams[1].text == "beta text", "two documents load");
    const std::vector<NamedPath> documents = corpus_documents(corpus);
    const std::vector<NamedPath> over_document{{"--save-tokens", dir.path / "a.txt"}};
    refused([&] { refuse_output_collisions(over_document, documents); }, "is the same file as the corpus document s1",
            "a token dump over a document");
    const std::vector<NamedPath> elsewhere{{"--save-tokens", dir.path / "tokens.json"}};
    refuse_output_collisions(elsewhere, documents);
    // RX-751: an export is written through `<path>.tmp`, which truncates a document of that name.
    std::ofstream(dir.path / "d.tmp") << "delta text";
    const CorpusSelection staged = load_corpus(manifest("a.txt", "d.tmp"), false);
    const std::vector<NamedPath> staged_documents = corpus_documents(staged);
    refused([&] { refuse_output_collisions(export_files(std::nullopt, dir.path / "d"), staged_documents); },
            "is the same file as the corpus document s2", "a token dump whose staging file is a document");
    refused([&] { refuse_output_collisions(export_files(dir.path / "d", std::nullopt), staged_documents); },
            "is the same file as the corpus document s2", "a top-token reference whose staging file is a document");
    refuse_output_collisions(export_files(dir.path / "e", dir.path / "f"), staged_documents);
    // The report's files in an output directory.
    std::vector<NamedPath> outputs{{"--save-tokens", dir.path / "out" / "report.json"}};
    for (NamedPath& file : report_files(dir.path / "out")) { outputs.push_back(std::move(file)); }
    refused([&] { refuse_output_collisions(outputs, {}); }, "are the same file", "a token dump named like the report");
    outputs[0].path = dir.path / "out" / "report.json.tmp";
    refused([&] { refuse_output_collisions(outputs, {}); }, "are the same file", "a token dump named like the report's staging");

    // A staged text file replaces what is there and leaves no staging file; an unwritable place gives an error.
    const fs::path dump = dir.path / "dump.json";
    std::ofstream(dump) << "earlier";
    write_file_staged(dump, R"({"windows": []})");
    const std::vector<char> data = bytes_of(dump);
    const std::string written(data.begin(), data.end());
    require(written == R"({"windows": []})","the dump replaces the earlier file");
    require(!fs::exists(dir.path / "dump.json.tmp"), "the staging file is gone");
    refused([&] { write_file_staged(dir.path / "missing" / "dump.json", "x"); }, "cannot create", "an unwritable place");
}

} // namespace

// RX-1255: the fingerprint follows every id's spelling (moving one byte between two tokens changes it) and a
// version-1 reference, which records none, is refused.
void vocabulary_fingerprints() {
    const auto spelled = [](std::vector<std::string> spellings) {
        return infernix::perplexity::vocabulary_fingerprint(
            spellings.size(), [&](infernix::TokenId id) { return spellings[static_cast<std::size_t>(id)]; });
    };
    require(spelled({"a", "bc"}) == spelled({"a", "bc"}) && spelled({"a", "bc"}).size() == 16,
            "the fingerprint is a stable 16-digit value");
    require(spelled({"a", "bc"}) != spelled({"ab", "c"}), "a moved byte left the fingerprint unchanged");
    require(spelled({"a", "bc"}) != spelled({"bc", "a"}), "swapped ids left the fingerprint unchanged");
    TempDir dir;
    const fs::path old = dir.path / "v1.ref";
    {
        std::ofstream out(old, std::ios::binary);
        out.write("NINFTOPK", 8);
        const std::uint32_t fields[] = {1U, 2U, 64U, 32U};
        out.write(reinterpret_cast<const char*>(fields), sizeof(fields));
    }
    refused([&] { infernix::perplexity::ReferenceReader reader(old); }, "records no vocabulary",
            "a version-1 reference");
}

int main() {
    try {
        vocabulary_fingerprints();
        reference_files();
        collisions();
        reference_rows();
        writer_publication();
        reference_targets();
        comparison_before_publication();
        adapter_files_are_inputs();
        documents_reports_and_dumps();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "quality outputs test: %s\n", error.what());
        return 1;
    }
    std::printf("quality outputs test: ok\n");
    return 0;
}
