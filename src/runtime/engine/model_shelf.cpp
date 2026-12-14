#include "runtime/engine/model_shelf.h"

#include "models/inkling2/model.h"
#include "models/qwen3_5/model.h"
#include "models/qwen4/model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <filesystem>
#include <system_error>

namespace infernix::runtime {
namespace {

// The file's stamp; a directory's (a LoRA adapter's, a loop adapter's) is each regular file in it.
void stamp(const std::filesystem::path& path, std::vector<FileStamp>& out) {
    if (path.empty()) { return; }
    std::error_code error;
    const auto add = [&](const std::filesystem::path& file) {
        std::error_code e;
        FileStamp s;
        s.path  = std::filesystem::absolute(file, e).lexically_normal().string();
        s.size  = std::filesystem::file_size(file, e);
        s.mtime = e ? 0 : static_cast<std::int64_t>(std::filesystem::last_write_time(file, e).time_since_epoch().count());
        out.push_back(std::move(s));
    };
    if (std::filesystem::is_directory(path, error)) {
        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(path, error)) {
            if (entry.is_regular_file(error)) { files.push_back(entry.path()); }
        }
        std::sort(files.begin(), files.end());
        for (const auto& file : files) { add(file); }
    } else {
        add(path);
    }
}

} // namespace

ModelKey model_key(models::Architecture architecture, const EngineOptions& options, const models::LoadOptions& load,
                   const artifact::Reader& reader) {
    ModelKey key;
    key.architecture = architecture;
    key.device       = options.device;
    const auto add_artifact = [&key](const artifact::Reader& artifact) {
        for (std::size_t file = 0; file < artifact.directory().files.size(); ++file) {
            stamp(artifact.file_path(file), key.files);
        }
        key.artifacts.push_back(artifact.artifact_id());
    };
    add_artifact(reader);
    if (!load.draft_model.empty()) { add_artifact(artifact::Reader(load.draft_model)); }
    stamp(load.loop_adapter, key.files);
    key.load = load;
    if (architecture == models::Architecture::Qwen4) {
        // A Qwen4 Model holds the --lora binding and the --ablate sidecar's binding (its Parameters read their files):
        // a changed adapter or sidecar is another model.
        stamp(load.lora, key.files);
        stamp(load.ablate, key.files);
    } else {
        key.load.lora.clear();
        key.load.ablate.clear();
    }
    if (architecture == models::Architecture::Inkling2Loop && !load.speculative_enabled()) {
        key.load.purpose = EnginePurpose::Generation;
    }
    return key;
}

ModelShelf::~ModelShelf() { release(); }

std::unique_ptr<models::inkling2::Model> ModelShelf::take_inkling2(const ModelKey& key) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (key_ && *key_ == key && inkling2_) {
        key_.reset();
        return std::move(inkling2_);
    }
    release_locked();
    return nullptr;
}

std::unique_ptr<models::qwen3_5::Model> ModelShelf::take_qwen3_5(const ModelKey& key) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (key_ && *key_ == key && qwen3_5_) {
        key_.reset();
        return std::move(qwen3_5_);
    }
    release_locked();
    return nullptr;
}

KeptMemory ModelShelf::peek_qwen4(const ModelKey& key) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (key_ && qwen4_) {
        ModelKey kept       = *key_;
        kept.load.stream_experts = key.load.stream_experts;
        if (kept == key) {
            const auto& stats = qwen4_->storage_stats();
            KeptMemory memory;
            memory.device_bytes = qwen4_->device_weight_bytes();
            memory.host_bytes   = qwen4_->host_weight_bytes();
            memory.pinned_bytes = stats.pinned_bytes + qwen4_->packed().host_bytes;
            return memory;
        }
    }
    release_locked();
    return {};
}

std::unique_ptr<models::qwen4::Model> ModelShelf::take_qwen4(const ModelKey& key) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (key_ && *key_ == key && qwen4_) {
        key_.reset();
        return std::move(qwen4_);
    }
    release_locked();
    return nullptr;
}

void ModelShelf::keep(ModelKey key, std::unique_ptr<models::inkling2::Model> model) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    release_locked();
    if (!model) { return; }
    key_      = std::move(key);
    inkling2_ = std::move(model);
}

void ModelShelf::keep(ModelKey key, std::unique_ptr<models::qwen3_5::Model> model) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    release_locked();
    if (!model) { return; }
    key_     = std::move(key);
    qwen3_5_ = std::move(model);
}

void ModelShelf::keep(ModelKey key, std::unique_ptr<models::qwen4::Model> model) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    release_locked();
    if (!model) { return; }
    key_   = std::move(key);
    qwen4_ = std::move(model);
}

void ModelShelf::release() noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    release_locked();
}

void ModelShelf::release_locked() noexcept {
    // The weights are freed on their device; the caller's device is restored after, as a start that frees a kept
    // Model goes on to read and allocate on its own (candidates RX-296).
    int caller          = -1;
    const bool restore  = key_ && cudaGetDevice(&caller) == cudaSuccess && caller != key_->device;
    if (key_) { (void)cudaSetDevice(key_->device); }
    inkling2_.reset();
    qwen3_5_.reset();
    qwen4_.reset();
    key_.reset();
    if (restore) { (void)cudaSetDevice(caller); }
}

std::uint64_t ModelShelf::kept_device_bytes() const noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (inkling2_) { return inkling2_->device_weight_bytes(); }
    if (qwen3_5_) { return qwen3_5_->storage_stats().device_capacity_bytes + qwen3_5_->draft_artifact_device_bytes(); }
    if (qwen4_) { return qwen4_->device_weight_bytes(); }
    return 0;
}

} // namespace infernix::runtime
