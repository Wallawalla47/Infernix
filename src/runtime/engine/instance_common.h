#pragma once

// Start-up steps the three model families' constructions share (construct_model, construct_qwen4,
// construct_inkling2): plain functions over the values each passes, so each family keeps its own
// sequence and only the step's logic and its observable texts live here once. Sizing formulas
// shared by Engine::plan live in engine_plan.h; the Host-memory ledger's in expert_memory.h.

#include "artifact/formats.h"
#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "infernix/types/options.h"
#include "infernix/types/stats.h"
#include "models/ablate/binding.h"
#include "runtime/prefix_cache/persist_result.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::runtime {

// The extra VRAM headroom an automatic KV capacity retries with, once, when the startup CUDA Graphs needed more device
// memory than their allowance left (the driver's per-executable cost varies): fewer KV pages. The allowance is measured
// at 2.2-4.1 MiB an executable, and 1 GiB covers the largest graph set (~274 MiB) several times (NInfer 193675826's
// calibration retry, adapted).
inline constexpr std::size_t kGraphRetryHeadroomBytes = std::size_t{1} << 30;

// Refusals the families' starts share, word for word.
inline constexpr const char* kMaxConcurrencyRange = "Engine max_concurrency must be in [1,8]";
inline constexpr const char* kMaxContextAutoOffloaded =
    "--max-context auto sizes one request to the whole KV cache, which offloaded experts share the VRAM "
    "with (their expert cache would shrink to nothing): give --max-context N (infernix-serve --plan "
    "reports the largest that fits)";
inline constexpr const char* kMaxContextAutoScoring = "--max-context auto sizes a generation server: causal scoring takes N";
inline constexpr const char* kMaxContextNoFit = "--max-context auto: no context fits beside the weights in the free VRAM";
inline constexpr const char* kPrefixCacheNeedsHostTier =
    "--host-context-mib 0 leaves the prefix cache no room: its snapshots live in RAM alone. Give it a size (or auto), or "
    "turn the cache off with --no-prefix-reuse";

// Whether `path` names an artifact by its extension: .infernix or .ninfer (the same v3 container; Infernix began as a
// fork of NInfer), in any case, as Windows names files and as the launcher's scan finds them (RX-987).
[[nodiscard]] bool artifact_extension(const std::filesystem::path& path);

// The .infernix and .ninfer artifacts in `artifact_path`'s folder, other than that artifact itself, that open and
// that `accepts` takes, sorted by path (a continuation part or an unreadable file is skipped). The families' DFlash2
// companion searches (dflash2_companions_beside, inkling2_dflash2_companions_beside) differ only in `accepts`.
[[nodiscard]] std::vector<std::filesystem::path>
artifacts_beside(const std::filesystem::path& artifact_path, const std::function<bool(const artifact::Directory&)>& accepts);

// Appends each byte as two lower-case hex digits.
void append_hex(std::string& out, std::span<const std::byte> bytes);
void append_hex(std::string& out, std::span<const std::uint8_t> bytes);

// A drafter companion's ring rides in every saved snapshot, so a persisted prefix cache's signature names that
// artifact: ";draft=<hex id>" when the model has one, else nothing.
void append_draft_signature(std::string& signature, const std::optional<artifact::ArtifactId>& draft_artifact_id);

// The LoadSummary record of a prefix cache file's restore at startup.
[[nodiscard]] LoadSummary::PrefixCacheRestore restore_summary(const prefix_cache::PersistResult& loaded);

// How long a request may wait for a sibling's snapshot: it stays in the FIFO meanwhile, so the predicted wait is kept
// well inside its queue timeout (half of --pending-timeout).
[[nodiscard]] double prefix_coalesce_wait_seconds(const EngineOptions& options);

// A prefix cache file no longer used leaves its kept SSD file behind, which nothing removes: the start names each
// one in `ssd_directory` other than `kept` (another running server's is among them, so none is deleted).
void report_unused_kept_ssd_files(const EngineOptions& options, const std::filesystem::path& ssd_directory,
                                  const std::filesystem::path& kept);

// The same for a family whose cache takes its settings from the options as they are (lane_cache_config): nothing without a kept file.
void report_unused_kept_ssd_files(const EngineOptions& options);

// The LoadSummary's read and upload figures: a start that took a kept Model (`reused`) read and uploaded nothing.
// `draft`: a DFlash2 companion's own materialization, loaded serially after the main one: its bytes, counts and upload
// time add, the staging peak is the larger of the two (the staging is reused one after the other).
void fill_load_stats(LoadSummary& summary, const artifact::MaterializationStats& stats, bool reused,
                     std::chrono::steady_clock::time_point start,
                     const artifact::MaterializationStats* draft = nullptr);

// The model facts every family's ModelMetadata starts from (/v1/models).
[[nodiscard]] ModelMetadata base_metadata(std::string model_id, std::uint64_t vocab_size, std::uint64_t embedding_size,
                                          std::uint64_t native_context);

// ModelMetadata's weight totals from a family's bound weights (each has `name` and `view`): the logical elements and the
// encoded payload bytes of every distinct weight parent, routed experts included whether they are resident, pinned or
// streamed from the SSD tier, so the totals describe the model and not the residency a start chose (RX-1118). Several
// weights can share a parent (tied embeddings, packed projections): each is counted once. `weights_id` is the format
// covering the most elements. A companion artifact's weights (a DFlash2 or DSpine drafter's, named "dflash2/" or "dspine/",
// present only when a companion is loaded) are a separate artifact and are left out.
template <class Bound>
void add_weight_totals(ModelMetadata& metadata, std::span<const Bound> weights, bool companion_loaded) {
    std::set<const WeightParent*> counted;
    std::map<std::string, std::uint64_t> elements_by_format;
    for (const Bound& weight : weights) {
        const std::string_view name = weight.name;
        if (companion_loaded && (name.starts_with("dflash2/") || name.starts_with("dspine/"))) { continue; }
        for (const auto& part : weight.view.parts) {
            if (part.parent == nullptr || !counted.insert(part.parent).second) { continue; }
            metadata.parameters += part.parent->geometry.elements;
            metadata.weight_bytes += part.parent->geometry.bytes;
            elements_by_format[std::string(artifact::format_name(part.parent->geometry.format))] +=
                part.parent->geometry.elements;
        }
    }
    std::uint64_t dominant = 0;
    for (const auto& [name, elements] : elements_by_format) {
        if (elements > dominant) {
            dominant            = elements;
            metadata.weights_id = name;
        }
    }
}

// "<prefix>weights kept on the EngineHost by an earlier Engine (N GiB), not read again" (Debug), for a start that took
// a kept Model holding `device_bytes`.
void report_weights_reused(const EngineOptions& options, const char* prefix, std::uint64_t device_bytes);

// --ablate (docs/ablate.md): the startup log names the cut applied, and warns when the sidecar names another artifact
// than `loaded` as the one its direction was fitted on (the geometry matches, so it loads, but it was not measured
// there). Nothing without a sidecar.
void report_ablate_sidecar(const EngineOptions& options, const models::AblateSidecarBinding* ablate,
                           const artifact::ArtifactId& loaded);

// The running executable (path, size and time): the build a persisted prefix cache is bound to when the caller gives no
// HybridContextCacheOptions::persistent_identity (RX-1262). Empty when the file cannot be named.
[[nodiscard]] std::string process_binary_identity();

// The startup log's lines on the adapters and the summary's names. `lora`: what a request runs that takes the most of them (Model::lora), as "<directory>: <what>";
// `always`: under --dynamic-lora beside --lora, the --lora adapter alone (Model::always_lora), else empty.
void report_adapters(const EngineOptions& options, const std::string& always, const std::string& lora, std::uint64_t device_bytes = 0); // 0: beside a loop adapter, whose line has the bytes
void name_adapters(const EngineOptions& options, const std::string& always, const std::string& lora, LoadSummary& summary);
// --dynamic-ablation on (docs/ablate.md#dynamic-ablation): the startup log states the rule the gate applies.
void report_ablation_gate(const EngineOptions& options, const artifact::AblateSidecar::Gate& gate);

// --chat-template's file, whole; std::invalid_argument where it cannot be read.
[[nodiscard]] inline std::string read_chat_template(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::invalid_argument("cannot read the chat template " + path.string()); }
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

} // namespace infernix::runtime
