// The quality tools' outputs against their inputs (apps/perplexity/output_paths.h, candidates RX-72), on temporary
// files:
//
// 1. open_reference_files reads --kl-reference before it creates --save-top-tokens: the same file under its own
//    name, a relative alias or a hard link is refused and keeps every byte; a comparison recorded for other windows
//    is refused before the output exists; distinct files open both, and the saved one round-trips.
// 2. refuse_output_collisions: certify's derived outputs (OUT.json against a reference part's metadata), two outputs
//    naming one file, and unrelated files.

#include "output_paths.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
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

const ReferenceHeader kHeader{.corpus_id = "corpus-a", .mode = "main", .context = 64, .stride = 32, .top_k = 2};

ReferenceWindow window() {
    return ReferenceWindow{.stream_index    = 0,
                           .target_begin    = 1,
                           .target_end      = 2,
                           .input_hash      = 7,
                           .target_logprobs = {-0.5F},
                           .top_ids         = {11, 12},
                           .top_logprobs    = {-0.25F, -1.5F}};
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

} // namespace

int main() {
    try {
        reference_files();
        collisions();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "quality outputs test: %s\n", error.what());
        return 1;
    }
    std::printf("quality outputs test: ok\n");
    return 0;
}
