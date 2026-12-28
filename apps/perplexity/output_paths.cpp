#include "output_paths.h"

#include "artifact/peft_lora.h"
#include "artifact/reader.h"
#include "models/qwen3_5/load/loop_files.h"

#include <algorithm>
#include <cwctype>
#include <fstream>
#include <stdexcept>
#include <system_error>

namespace infernix::perplexity {
namespace {

std::filesystem::path normal_form(const std::filesystem::path& path) {
    std::error_code error;
    std::filesystem::path full = std::filesystem::weakly_canonical(path, error);
    if (error) { full = std::filesystem::absolute(path, error); }
    return full.lexically_normal();
}

} // namespace

std::vector<NamedPath> report_files(const std::filesystem::path& directory) {
    return {{"the report", directory / "report.json"}, {"the report's staging file", directory / "report.json.tmp"}};
}

std::vector<NamedPath> export_files(const std::optional<std::filesystem::path>& save_top_tokens,
                                    const std::optional<std::filesystem::path>& save_tokens) {
    std::vector<NamedPath> files;
    const auto add = [&files](const char* role, const std::optional<std::filesystem::path>& path) {
        if (!path) { return; }
        files.push_back({role, *path});
        files.push_back({std::string("the staging file of ") + role, path->string() + ".tmp"});
    };
    add("--save-top-tokens", save_top_tokens);
    add("--save-tokens", save_tokens);
    return files;
}

std::vector<NamedPath> load_inputs(const std::filesystem::path& model, const std::filesystem::path& lora,
                                   const std::filesystem::path& loop_adapter) {
    std::vector<NamedPath> files;
    if (!model.empty()) {
        std::filesystem::path sidecar = model;
        sidecar += ".ngram";
        files.push_back({"the artifact's n-gram sidecar", sidecar});
        try {
            const artifact::Reader reader(model);
            for (std::size_t file = 1; file < reader.directory().files.size(); ++file) {
                files.push_back({"a continuation file of the artifact", reader.file_path(file)});
            }
        } catch (const std::exception&) {} // an artifact that cannot be read is refused by the load
    }
    if (!lora.empty()) {
        const artifact::PeftLoraFiles adapter = artifact::peft_lora_files(lora);
        files.push_back({"--lora's weights", adapter.weights});
        files.push_back({"--lora's configuration", adapter.config});
    }
    if (!loop_adapter.empty()) {
        try {
            const models::qwen3_5::LoopAdapterFiles adapter = models::qwen3_5::loop_adapter_files(loop_adapter);
            files.push_back({"--loop-adapter's weights", adapter.weights});
            files.push_back({"--loop-adapter's configuration", adapter.config});
        } catch (const std::exception&) {} // refused by the load
    }
    return files;
}

void write_file_staged(const std::filesystem::path& path, std::string_view text) {
    std::filesystem::path staging = path;
    staging += ".tmp";
    {
        std::ofstream out(staging, std::ios::binary | std::ios::trunc);
        if (!out) { throw std::runtime_error("cannot create " + staging.string()); }
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        out.flush();
        if (!out) {
            out.close();
            std::error_code ignored;
            std::filesystem::remove(staging, ignored);
            throw std::runtime_error("cannot write " + path.string());
        }
        out.close();
        if (out.fail()) {
            std::error_code ignored;
            std::filesystem::remove(staging, ignored);
            throw std::runtime_error("cannot write " + path.string());
        }
    }
    std::error_code error;
    std::filesystem::rename(staging, path, error);
    if (error) {
        std::error_code ignored;
        std::filesystem::remove(staging, ignored);
        throw std::runtime_error("cannot write " + path.string() + ": " + error.message());
    }
}

bool same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
    std::error_code error;
    if (std::filesystem::exists(a, error) && std::filesystem::exists(b, error)) {
        const bool same = std::filesystem::equivalent(a, b, error);
        if (!error) { return same; }
    }
#ifdef _WIN32
    std::wstring left = normal_form(a).native(), right = normal_form(b).native();
    const auto fold   = [](std::wstring& text) {
        std::transform(text.begin(), text.end(), text.begin(), [](wchar_t c) { return std::towlower(c); });
    };
    fold(left);
    fold(right);
    return left == right;
#else
    return normal_form(a) == normal_form(b);
#endif
}

void refuse_output_collisions(std::span<const NamedPath> outputs, std::span<const NamedPath> inputs) {
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const NamedPath& out = outputs[i];
        if (out.path.empty()) { continue; }
        for (const NamedPath& in : inputs) {
            if (!in.path.empty() && same_file(out.path, in.path)) {
                throw std::invalid_argument(out.role + " " + out.path.string() + " is the same file as " + in.role +
                                            " " + in.path.string() + ": writing it would destroy that input");
            }
        }
        for (std::size_t j = i + 1; j < outputs.size(); ++j) {
            const NamedPath& other = outputs[j];
            if (!other.path.empty() && same_file(out.path, other.path)) {
                throw std::invalid_argument(out.role + " " + out.path.string() + " and " + other.role + " " +
                                            other.path.string() + " are the same file");
            }
        }
    }
}

ReferenceFiles open_reference_files(const std::optional<std::filesystem::path>& save,
                                    const std::optional<std::filesystem::path>& compare, const ReferenceHeader& header) {
    if (save && compare) {
        const NamedPath outputs[] = {{"--save-top-tokens", *save}};
        const NamedPath inputs[]  = {{"--kl-reference", *compare}};
        refuse_output_collisions(outputs, inputs);
    }
    ReferenceFiles files;
    if (compare) {
        files.compare.emplace(*compare);
        const ReferenceHeader& saved = files.compare->header();
        if (saved.corpus_id != header.corpus_id || saved.mode != header.mode || saved.context != header.context ||
            saved.stride != header.stride) {
            throw std::runtime_error("--kl-reference was recorded for corpus " + saved.corpus_id + " / " + saved.mode +
                                     " with context/stride " + std::to_string(saved.context) + "/" +
                                     std::to_string(saved.stride));
        }
        if (saved.vocabulary != header.vocabulary) {
            throw std::runtime_error("--kl-reference was recorded with another vocabulary (fingerprint " +
                                     saved.vocabulary + ", this model's " + header.vocabulary +
                                     "): its token ids name other tokens here");
        }
    }
    if (save) { files.save.emplace(*save, header); }
    return files;
}

void ReferenceFiles::finish() {
    if (compare) { compare->finish(); }
    if (save) { save->finish(); }
}

} // namespace infernix::perplexity
