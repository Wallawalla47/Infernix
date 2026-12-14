#pragma once

// The quality tools' output files checked against their inputs before any output is created (candidates RX-72).
// infernix-perplexity created --save-top-tokens before it opened --kl-reference, and infernix-certify's reference
// created --out before it read --reference's parts or refused an invalid combination: a copied command that named one
// file as both truncated a costly reference on opening. Both tools call these first.

#include "distribution.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace infernix::perplexity {

// A file a tool reads or writes, named by its option ("--kl-reference", "--out (.json)").
struct NamedPath {
    std::string role;
    std::filesystem::path path;
};

// Whether two paths name one file: by identity when both exist (std::filesystem::equivalent, so a link, a hard link
// or another spelling of the path counts), else by their absolute normal forms (case-insensitively on Windows).
[[nodiscard]] bool same_file(const std::filesystem::path& a, const std::filesystem::path& b);

// Throws std::invalid_argument, naming both options, when an output is the same file as an input or as another
// output. Paths left empty are not given and are skipped.
void refuse_output_collisions(std::span<const NamedPath> outputs, std::span<const NamedPath> inputs);

// infernix-perplexity's top-token files: the reference to compare against (`compare`, --kl-reference) is opened and
// checked against `header` (its corpus, mode, context and stride) before the reference to save (`save`,
// --save-top-tokens) is created, and the two must be different files, so a refusal leaves every file as it was.
struct ReferenceFiles {
    std::optional<ReferenceWriter> save;
    std::optional<ReferenceReader> compare;
};
[[nodiscard]] ReferenceFiles open_reference_files(const std::optional<std::filesystem::path>& save,
                                                  const std::optional<std::filesystem::path>& compare,
                                                  const ReferenceHeader& header);

} // namespace infernix::perplexity
