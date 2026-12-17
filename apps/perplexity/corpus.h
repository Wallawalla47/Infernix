#pragma once

#include "output_paths.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace infernix::perplexity {

struct CorpusStream {
    std::string id;
    std::string domain;
    std::filesystem::path path;
    std::filesystem::path file; // the file the text was read from (path resolved against the manifest's directory)
    std::string text;
};

struct CorpusSelection {
    std::string corpus_id;
    std::string mode;
    std::filesystem::path source;
    std::vector<CorpusStream> streams;
};

// The documents of the selection, as inputs an output must not overwrite (named by stream id).
[[nodiscard]] std::vector<NamedPath> corpus_documents(const CorpusSelection& corpus);

[[nodiscard]] CorpusSelection load_corpus(const std::filesystem::path& manifest, bool quick);
[[nodiscard]] CorpusSelection load_custom_text(const std::filesystem::path& path);

} // namespace infernix::perplexity
