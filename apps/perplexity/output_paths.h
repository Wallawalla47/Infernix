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
#include <string_view>
#include <vector>

namespace infernix::perplexity {

// A file a tool reads or writes, named by its option ("--kl-reference", "--out (.json)").
struct NamedPath {
    std::string role;
    std::filesystem::path path;
};

// The files infernix-perplexity writes into its output directory: the report and the file it is written through.
[[nodiscard]] std::vector<NamedPath> report_files(const std::filesystem::path& directory);

// The files the two token exports (--save-top-tokens, --save-tokens) write: each given export's own path and the
// `<path>.tmp` it is written through, which is truncated on creation (candidates RX-751).
[[nodiscard]] std::vector<NamedPath> export_files(const std::optional<std::filesystem::path>& save_top_tokens,
                                                  const std::optional<std::filesystem::path>& save_tokens);

// What loading reads without a path on the command line naming it, for both tools' output checks: the artifact's
// continuation files and its n-gram sidecar (RX-1254), and both files of a --lora and of a --loop-adapter selection,
// found as their loaders find them. Empty paths: none. A selection that cannot be resolved adds nothing: the load
// refuses it.
[[nodiscard]] std::vector<NamedPath> load_inputs(const std::filesystem::path& model,
                                                 const std::filesystem::path& lora = {},
                                                 const std::filesystem::path& loop_adapter = {});

// Writes `text` to `path` through `<path>.tmp`, renamed over it once flushed and closed without error: a late
// buffered write failure is an error and leaves no partial file under the name (candidates DR-486).
void write_file_staged(const std::filesystem::path& path, std::string_view text);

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
    // Ends the run: the comparison is checked to its end before the new reference takes its name, so one that holds
    // other windows than the run leaves the destination as it was (IC-D426).
    void finish();
};
[[nodiscard]] ReferenceFiles open_reference_files(const std::optional<std::filesystem::path>& save,
                                                  const std::optional<std::filesystem::path>& compare,
                                                  const ReferenceHeader& header);

} // namespace infernix::perplexity
