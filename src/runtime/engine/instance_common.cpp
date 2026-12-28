#include "runtime/engine/instance_common.h"

#include "runtime/engine/diagnostics.h"
#include "runtime/prefix_cache/persist_file.h"

#include <algorithm>
#include <cctype>
#include <exception>
#include <system_error>
#include <utility>

namespace infernix::runtime {

bool artifact_extension(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension == ".infernix" || extension == ".ninfer";
}

std::vector<std::filesystem::path>
artifacts_beside(const std::filesystem::path& artifact_path, const std::function<bool(const artifact::Directory&)>& accepts) {
    std::vector<std::filesystem::path> out;
    const std::filesystem::path folder =
        artifact_path.has_parent_path() ? artifact_path.parent_path() : std::filesystem::path(".");
    std::error_code error;
    for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
        const std::filesystem::path& path = it->path();
        std::error_code ignored;
        if (!artifact_extension(path) || !it->is_regular_file(ignored) ||
            std::filesystem::equivalent(path, artifact_path, ignored)) {
            continue;
        }
        try {
            const artifact::Reader reader(path); // a continuation part or an unreadable file throws
            if (!accepts(reader.directory())) { continue; }
            // A companion whose continuation parts are not all there (a download in progress) would pass on its entry
            // alone and abort the start when its weights load, where the bundled drafter would have served (RX-1160):
            // each part's header and length are checked here, as the load will.
            for (std::size_t part = 1; part < reader.directory().files.size(); ++part) { (void)reader.file_path(part); }
            out.push_back(path);
        } catch (const std::exception&) {}
    }
    std::sort(out.begin(), out.end());
    return out;
}

namespace {
constexpr char kHex[] = "0123456789abcdef";
} // namespace

void append_hex(std::string& out, std::span<const std::byte> bytes) {
    for (const std::byte byte : bytes) {
        out += kHex[std::to_integer<unsigned>(byte) >> 4U];
        out += kHex[std::to_integer<unsigned>(byte) & 15U];
    }
}

void append_hex(std::string& out, std::span<const std::uint8_t> bytes) {
    for (const std::uint8_t byte : bytes) {
        out += kHex[byte >> 4U];
        out += kHex[byte & 15U];
    }
}

void append_draft_signature(std::string& signature, const std::optional<artifact::ArtifactId>& draft_artifact_id) {
    if (!draft_artifact_id) { return; }
    signature += ";draft=";
    append_hex(signature, *draft_artifact_id);
}

LoadSummary::PrefixCacheRestore restore_summary(const prefix_cache::PersistResult& loaded) {
    return LoadSummary::PrefixCacheRestore{
        .attempted           = true,
        .restored            = loaded.ok,
        .message             = loaded.message,
        .blocks              = loaded.blocks,
        .snapshots           = loaded.snapshots,
        .bytes               = loaded.bytes,
        .seconds             = loaded.seconds,
        .saved_blocks        = loaded.saved_blocks,
        .saved_snapshots     = loaded.saved_snapshots,
        .required_host_bytes = loaded.required_host_bytes,
        .host_bytes          = loaded.host_bytes,
        .ssd_blocks          = loaded.ssd_blocks,
        .ssd_snapshots       = loaded.ssd_snapshots,
        .ssd_message         = loaded.ssd_message,
    };
}

double prefix_coalesce_wait_seconds(const EngineOptions& options) {
    return static_cast<double>(options.pending_timeout_ms) / 1000.0 / 2.0;
}

void report_unused_kept_ssd_files(const EngineOptions& options, const std::filesystem::path& ssd_directory,
                                  const std::filesystem::path& kept) {
    for (const prefix_cache::KeptSsdFile& other : prefix_cache::other_kept_ssd_files(ssd_directory, kept)) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "SSD prefix cache: %s (%llu MiB) is not used by this server", other.path.string().c_str(),
                           static_cast<unsigned long long>(other.bytes >> 20));
    }
}

void report_unused_kept_ssd_files(const EngineOptions& options) {
    const ContextCacheOptions& cache = options.context_cache;
    if (!cache.enabled || cache.ssd_capacity_bytes == 0 || cache.hybrid.persistent_file.empty()) { return; }
    report_unused_kept_ssd_files(options, cache.ssd_directory, prefix_cache::kept_ssd_file(cache.ssd_directory, cache.hybrid.persistent_file));
}

void fill_load_stats(LoadSummary& summary, const artifact::MaterializationStats& stats, bool reused,
                     std::chrono::steady_clock::time_point start, const artifact::MaterializationStats* draft) {
    summary.load_seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    summary.weights_reused       = reused;
    summary.upload_seconds       = reused ? 0.0 : stats.upload_seconds + (draft ? draft->upload_seconds : 0.0);
    summary.artifact_bytes_read  = reused ? 0U : stats.read_bytes + (draft ? draft->read_bytes : 0U);
    summary.host_to_device_bytes = reused ? 0U : stats.h2d_bytes + (draft ? draft->h2d_bytes : 0U);
    summary.peak_staging_bytes =
        reused ? 0U : std::max(stats.peak_staging_bytes, draft ? draft->peak_staging_bytes : std::uint64_t{0});
    summary.device_object_count = stats.device_object_count + (draft ? draft->device_object_count : 0U);
    summary.host_object_count   = stats.host_object_count + (draft ? draft->host_object_count : 0U);
}

ModelMetadata base_metadata(std::string model_id, std::uint64_t vocab_size, std::uint64_t embedding_size,
                            std::uint64_t native_context) {
    ModelMetadata metadata;
    metadata.model_id       = std::move(model_id);
    metadata.vocab_size     = vocab_size;
    metadata.embedding_size = embedding_size;
    metadata.native_context = native_context;
    return metadata;
}

void report_weights_reused(const EngineOptions& options, const char* prefix, std::uint64_t device_bytes) {
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Debug,
                       "%sweights kept on the EngineHost by an earlier Engine (%.1f GiB), not read again", prefix,
                       static_cast<double>(device_bytes) / (1024.0 * 1024.0 * 1024.0));
}

void report_ablate_sidecar(const EngineOptions& options, const models::AblateSidecarBinding* ablate,
                           const artifact::ArtifactId& loaded) {
    if (ablate == nullptr) { return; }
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "ablation sidecar %s: %s",
                       ablate->path.string().c_str(), ablate->describe().c_str());
    if (const std::string warning = ablate->artifact_mismatch(loaded); !warning.empty()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning, "%s", warning.c_str());
    }
}

void report_adapters(const EngineOptions& options, const std::string& always, const std::string& lora, std::uint64_t device_bytes) {
    const std::string size = device_bytes == 0 ? "on every visit of its layers, beside the loop's updates"
                                               : std::to_string((device_bytes + (1U << 20) - 1) >> 20) + " MiB of VRAM" + (always.empty() ? "" : " for both");
    if (always.empty()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, options.dynamic_lora() ? "LoRA adapter of the requests the gate selects %s; %s" : "LoRA adapter %s; %s",
                           lora.c_str(), size.c_str());
        return;
    }
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "LoRA adapter of every request %s", always.c_str());
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "LoRA adapter of the requests the gate selects, joined with it: %s; %s", lora.c_str(), size.c_str());
}

void name_adapters(const EngineOptions& options, const std::string& always, const std::string& lora, LoadSummary& summary) {
    if (options.dynamic_lora()) {
        summary.lora_adapter         = always;
        summary.dynamic_lora_adapter = lora;
    } else {
        summary.lora_adapter = lora;
    }
}

void report_ablation_gate(const EngineOptions& options, const artifact::AblateSidecar::Gate& gate) {
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "%s: each request runs on %s unless its gate score (%zu "
                       "layer(s), at the end of one of its user messages) reaches %.6g with thinking off or %.6g on, "
                       "and then with %s (its conversation's later requests too)",
                       options.dynamic_lora() ? "--dynamic-lora" : "--dynamic-ablation on",
                       options.lora_path.empty() ? "the stock model" : "the model with the --lora adapter",
                       gate.layers.size(), gate.threshold_off, gate.threshold_on,
                       !options.dynamic_lora() ? "the sidecar's cut" : options.lora_path.empty() ? "the LoRA adapter" : "both adapters");
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "--dynamic-ablation gate calibration: %s",
                       gate.calibration.c_str());
}

} // namespace infernix::runtime
