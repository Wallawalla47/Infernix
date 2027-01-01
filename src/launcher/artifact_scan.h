#pragma once

// Finds Infernix/NInfer v3 artifacts, Qwen3.8-Flash-Next n-gram volumes, LoRA adapters and ablation
// sidecars in the model folders by reading their headers only: models (a `text` component), companion
// drafters (no `text`), n-gram volumes, adapter folders (adapter_config.json) and sidecars
// (.safetensors files of the sidecar format), with the facts the launcher shows, matches and configures by.

#include "launcher/sidecar_convert.h"
#include "launcher/util.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace infernix::launcher {

struct NgramTableFacts {
    std::string format; // the artifact's own table: "fp8", "iq4_nl", "bf16", "nvfp4", "q8_0", "bf16_p12" or "unknown"
    std::uint64_t rows      = 0;
    std::uint32_t row_bytes = 0;
    std::string volume_id; // 32 hex digits
};

struct ScannedModel {
    std::string key; // artifact_id hex
    std::string name;
    std::string file_name;
    std::filesystem::path path;
    std::vector<std::filesystem::path> locations;
    std::string format; // "infernix" | "ninfer"
    std::string family;
    std::string family_label;
    std::string model_type;
    std::string architecture;
    std::optional<std::string> recipe;
    std::optional<std::string> quantization; // "NVFP4 + FP8": the weight formats holding most parameters
    std::uint64_t bytes   = 0;
    std::size_t file_count = 0;
    std::vector<std::filesystem::path> part_files; // the continuation files present, beside `path`
    std::vector<std::string> missing_files;
    std::vector<std::string> components;
    bool has_vision          = false;
    bool has_mtp             = false;
    bool has_dflash          = false;
    bool has_dflash2         = false;
    bool has_dspark          = false; // Inkling 2's bundled drafter
    bool has_proposal        = false; // a proposal head (--lm-head-draft); on Inkling 2 its proposal/token_rank parameter
    bool offloaded_experts   = false;
    bool nano_a4_experts     = false; // Every routed text bank permits MXFP4 activations.
    bool dense8_default      = false; // artifact default for --weights, overridden by --lossless
    bool bf16_dense          = false; // Qwen4-35B-A3B: its dense layers are 16-bit, so --weights dense8 can convert them
    bool needs_ngram_volume  = false;
    bool accepts_draft_model = false; // --draft-model: a DFlash2 companion (Flash-Next, Inkling 2), DSpine (27B),
                                      // DSpine2 or a DFlash2 companion (Qwen4-35B-A3B)
    bool has_draft_companion = false; // a drafter artifact that fits this model lies in the library (drafter_fits)
    std::uint64_t native_context = 0;
    std::uint64_t hidden_size    = 0;
    std::uint64_t num_layers     = 0;
    std::uint64_t vocab_size     = 0;
    std::optional<std::uint64_t> num_experts;
    std::optional<NgramTableFacts> ngram_table;
    std::optional<std::filesystem::path> expert_state;
    std::optional<std::filesystem::path> own_ngram_volume;
    std::int64_t modified = 0;
};

struct ScannedDrafter {
    std::string key;
    std::string name;
    std::string file_name;
    std::filesystem::path path;
    std::uint64_t bytes = 0;
    std::string kind; // components joined with "+"
    std::optional<std::string> target_architecture;
    std::uint64_t target_hidden_size = 0;
    std::uint64_t target_layers      = 0;
    std::uint64_t target_vocab       = 0;
    std::vector<std::string> compatible_models;
    std::int64_t modified = 0;
};

struct ScannedNgramVolume {
    std::string key; // volume_id hex
    std::string name;
    std::string file_name;
    std::filesystem::path path;
    std::uint64_t bytes          = 0;
    std::uint64_t expected_bytes = 0; // header + blocks from the header's geometry
    std::string format;     // "fp8" | "iq4_nl" | "bf16" | "nvfp4" | "q8_0" | "bf16_p12" | "unknown"
    std::uint16_t tag       = 0;
    std::uint16_t fp8_scale = 0;
    std::uint64_t rows      = 0;
    std::uint32_t row_bytes = 0;
    std::vector<std::string> compatible_models;
    std::vector<std::string> own_for;
    std::int64_t modified = 0;
};

// What a PEFT LoRA adapter's adapter_config.json says (each field absent when the file does not say it).
struct AdapterConfigFacts {
    std::optional<std::string> peft_type;
    std::optional<std::string> base_model; // base_model_name_or_path
    std::optional<std::uint64_t> rank;     // r
    std::optional<std::uint64_t> max_rank; // the largest of r and the rank_pattern's ranks
    std::optional<double> alpha;           // lora_alpha
    std::vector<std::string> target_modules; // when the config lists them (not a pattern)
    bool rslora = false;
};

// A Hugging Face PEFT LoRA adapter (`--lora`): a folder holding adapter_config.json and adapter_model.safetensors.
// The launcher shows what its config says; infernix-serve decides whether it can apply it (--plan).
struct ScannedAdapter {
    std::string key;            // 32 hex digits of its folder's path's SHA-256 (an adapter has no id of its own)
    std::string name;           // the folder's name: the repository's, when the launcher downloaded it
    std::filesystem::path path; // the folder
    std::uint64_t bytes = 0;    // adapter_model.safetensors
    AdapterConfigFacts config;
    std::vector<std::string> compatible_models; // artifacts of the base model named by the adapter
    std::int64_t modified = 0;
};

// An ablation sidecar (`--ablate`, docs/ablate.md): one .safetensors file whose metadata names the format
// ablate-direction-v3. A sidecar that cuts no layer (tools/ablate's base direction) and the trial sidecars of a
// tools/ablate run's fit/ folder are not listed. infernix-serve checks the rest at load (and --plan).
struct ScannedSidecar {
    std::string key;            // 32 hex digits of its file's path's SHA-256
    std::string name;           // its file's stem (a run's sidecar.safetensors: its folder's name)
    std::filesystem::path path; // the .safetensors file: what --ablate takes
    std::uint64_t bytes          = 0; // the file
    std::uint64_t direction_dim  = 0; // the hidden size it was fitted for
    std::uint64_t rows           = 1; // 1 (one shared direction) or one per layer
    std::uint64_t attn_layers    = 0; // layers whose attention lane it cuts (alpha above 0)
    std::uint64_t mlp_layers     = 0; // layers whose MLP lane it cuts
    std::uint64_t layer_bound    = 0; // 1 + the highest layer index its tables name
    bool gate_only               = false; // standalone detector, layer_bound is the exact model depth
    bool gated                   = false; // it has a gate (--dynamic-ablation on needs one)
    std::optional<std::string> artifact_id;     // the artifact it was fitted on (32 hex digits)
    std::optional<std::string> fitted_artifact; // generation.fitted_under.artifact: that artifact's file name
    std::optional<std::string> source;          // generation.source
    std::vector<std::string> compatible_models; // the models whose geometry it fits
    std::vector<std::string> fitted_models;     // of those, the one whose id it names
    std::int64_t modified = 0;
};

struct ScannedDir {
    std::filesystem::path path;
    bool exists               = false;
    std::size_t models        = 0;
    std::size_t drafters      = 0;
    std::size_t ngram_volumes = 0;
    std::size_t adapters      = 0;
    std::size_t sidecars      = 0;
    // The room on its drive when it was scanned (nullopt when the drive did not say).
    std::optional<std::uint64_t> free_bytes;
    std::optional<std::uint64_t> total_bytes;
    // Why it was not scanned, or scanned only in part.
    std::optional<std::string> error;
};

struct ScanIssue {
    std::filesystem::path path;
    std::string message;
};

struct LibraryScan {
    std::int64_t scanned_at = 0;
    std::vector<ScannedDir> dirs;
    std::vector<ScannedModel> models;
    std::vector<ScannedDrafter> drafters;
    std::vector<ScannedNgramVolume> ngram_volumes;
    std::vector<ScannedAdapter> adapters;
    std::vector<ScannedSidecar> sidecars;
    std::vector<OldSidecar> old_sidecars; // ablate-direction-v2 sidecar.json files, for Convert (sidecar_convert.h)
    std::vector<ScanIssue> issues;

    [[nodiscard]] const ScannedModel* model(std::string_view key) const;
    [[nodiscard]] const ScannedDrafter* drafter(std::string_view key) const;
};

// A folder that is gone (its drive dropped out) does not take the running model along: with `running`'s folder missing in `scan`,
// its entry is carried over from `before`, so that requests which name it still find it.
void keep_running_model(LibraryScan& scan, const LibraryScan& before, std::string_view running);

// What identifies one state of a file for a cache: its size, its write time at full resolution and, where the filesystem
// keeps it, its change time (NTFS ChangeTime, POSIX ctime: set by every write, and not by a tool that restores the
// write time) and file id. A file copied over with the same size and the old timestamp differs; empty when unreadable.
[[nodiscard]] std::string file_identity(const std::filesystem::path& path);

// Scans each folder to `depth` levels of subfolders (0: the folder itself), reading headers only.
[[nodiscard]] LibraryScan scan_library(const std::vector<std::filesystem::path>& dirs, int depth);

// The rank of an n-gram volume for a model (lower is better): its own table first, then FP8, NVFP4,
// IQ4_NL, Q8_0, BF16 P12 and BF16; nullopt when the model cannot read it.
[[nodiscard]] std::optional<int> ngram_rank(const ScannedModel& model, const ScannedNgramVolume& volume);

// Parses one artifact entry's directory JSON into a model or drafter (exposed for tests). `path` is
// the entry; its continuation files are checked beside it.
struct ParsedEntry {
    std::optional<ScannedModel> model;
    std::optional<ScannedDrafter> drafter;
};
[[nodiscard]] ParsedEntry parse_artifact_directory(const std::filesystem::path& path,
                                                   const std::array<std::uint8_t, 16>& artifact_id,
                                                   const Json& directory, std::uint64_t entry_payload_offset);

// Parses the first bytes of an n-gram volume (nullopt when it is not one).
[[nodiscard]] std::optional<ScannedNgramVolume> parse_ngram_header(const std::filesystem::path& path,
                                                                   std::string_view header);

// The facts of an adapter_config.json (fields of the wrong type are left out).
[[nodiscard]] AdapterConfigFacts parse_adapter_config(const Json& config);
[[nodiscard]] Json to_json(const AdapterConfigFacts& facts);

// Whether a drafter artifact drafts for this model (--draft-model): a model that takes one, the drafter's kind its
// family's (a DSpine drafter for the Qwen3.8-27B, --spec dspine; a DFlash2 companion for the others that take one,
// such as Qwen3.8-Flash-Next) and every target dimension the drafter records equal to the model's.
[[nodiscard]] bool drafter_fits(const ScannedModel& model, const ScannedDrafter& drafter);

// Muse Glimmer 1.5 with its text in 8 bits (q8_g128_fp16), not Meta's NVFP4 form.
[[nodiscard]] bool muse_eight_bit(const ScannedModel& model);

// Whether an adapter was trained on this model's base: a dense Qwen3.5-architecture model whose family (Qwen3.8-27B,
// Qwen3.6-27B) the adapter's base_model_name_or_path names, or Inkling 2 Mini, which it names as such (the --lora models).
[[nodiscard]] bool adapter_matches(const ScannedModel& model, const ScannedAdapter& adapter);

// A safetensors file's sidecar facts from its parsed header and the size of its data section (exposed for tests):
// accepts ablate-gate-v1 and ablate-direction-v3 with at least one cut; `issue` when it claims to be one and is
// malformed (its config not a JSON object, no F32 direction tensor inside the data, bad tables).
[[nodiscard]] std::optional<ScannedSidecar> parse_sidecar(const std::filesystem::path& path, const Json& header,
                                                          std::uint64_t data_bytes, std::optional<std::string>& issue);

// Whether a sidecar fits a model's geometry: its direction has the model's hidden size, one row or one per layer, and
// its tables name no layer past the model's.
[[nodiscard]] bool sidecar_fits(const ScannedModel& model, const ScannedSidecar& sidecar);

// Where the Engine will put a Qwen4-35B-A3B artifact's routed experts on this GPU (DR-935): an artifact the scan reads
// as resident (NVFP4 banks) is marked offloaded only when the Engine would not even try to keep them in VRAM
// (qwen4_instance.cpp resident_expert_banks: the dense weights, experts and drafter + 1 GiB; here the artifact's size,
// which also counts what stays in RAM, so it errs towards offloaded). Then its defaults take a finite context, as
// --max-context auto is refused on offloaded experts. On a borderline card the server's own plan decides, and offloads
// with a context of its own where auto does not fit (IC-D414). Unknown VRAM changes nothing.
void place_expert_banks(ScannedModel& model, std::optional<std::uint64_t> vram_total);

// The API's Library object without each model's `config` (the launcher adds it).
[[nodiscard]] Json to_json(const LibraryScan& scan);

} // namespace infernix::launcher
