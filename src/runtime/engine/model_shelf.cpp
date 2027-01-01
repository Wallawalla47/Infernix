#include "runtime/engine/model_shelf.h"

#include "models/inkling2/model.h"
#include "models/mistral5/load/trunk.h"
#include "models/qwen3_5/model.h"
#include "models/qwen4/model.h"

#include <cuda_runtime.h>

#include "models/digest.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>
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

// The absolute, lexically normal spelling of a path (empty stays empty).
std::filesystem::path normalized(const std::filesystem::path& path) {
    if (path.empty()) { return path; }
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, error);
    return error ? path : absolute.lexically_normal();
}

// Frees `model` on the device it was loaded on, restoring the caller's.
template <class Model>
void destroy_on(int device, std::unique_ptr<Model>& model) noexcept {
    int caller         = -1;
    const bool restore = cudaGetDevice(&caller) == cudaSuccess && caller != device;
    (void)cudaSetDevice(device);
    model.reset();
    if (restore) { (void)cudaSetDevice(caller); }
}

} // namespace

std::string text_sha256(std::string_view text) {
    return models::sha256_hex(models::sha256(text));
}

// Commit to the validated operands, including normalized direction rows and
// every per-pass alpha, rather than rereading a file that may have changed.
std::string ablation_identity(const models::AblateSidecarBinding* binding) {
    if (!binding) { return {}; }
    const auto& s = binding->sidecar;
    std::string data;
    const auto scalar = [&](const auto& x) { data.append(reinterpret_cast<const char*>(&x), sizeof(x)); };
    const auto array = [&](const auto& values) {
        scalar(static_cast<std::uint64_t>(values.size()));
        if (!values.empty()) { data.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(values[0])); }
    };
    scalar(s.n_layers);
    scalar(s.hidden_size);
    scalar(s.per_layer_direction);
    array(s.passes);
    array(s.d_host);
    for (const auto& lane : s.alpha) {
        scalar(static_cast<std::uint64_t>(lane.size()));
        for (const auto& layer : lane) { array(layer); }
    }
    scalar(s.gate.has_value());
    if (const auto& g = s.gate) {
        array(g->layers);
        array(g->weights);
        scalar(g->threshold_off);
        scalar(g->threshold_on);
        array(g->direction);
    }
    return text_sha256(data);
}

std::string content_sha256(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { return {}; }
    std::ostringstream text;
    text << in.rdbuf();
    return models::sha256_hex(models::sha256(std::string_view(text.str())));
}

LoraFiles::LoraFiles(const artifact::PeftLoraAdapter& adapter) : config_text(adapter.config_text()) {
    const auto add = [&](const artifact::PeftLoraAdapter& a) { files.insert(files.end(), {a.weights_path(), a.config_path()}); };
    if (adapter.gated() != nullptr) {
        add(*adapter.always_on());
        add(*adapter.gated());
    } else {
        add(adapter);
    }
}

ModelKey model_key(models::Architecture architecture, const EngineOptions& options, const models::LoadOptions& load,
                   const artifact::Reader& reader, const LoraFiles& lora) {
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
    if (architecture == models::Architecture::Mistral5) {
        key.nano_weights = options.dense_weights;
        key.nano_experts = options.mistral5_reference_experts;
        key.nano_logits = options.logits_dtype;
        key.nano_a8 = options.a8_activations;
        stamp(options.expert_stripe_path, key.files);
    }
    if (!load.draft_model.empty()) { add_artifact(artifact::Reader(load.draft_model)); }
    stamp(load.loop_adapter, key.files);
    key.load = load;
    // The companion and the loop adapter are identified by their stamped files above; their spelling (relative or
    // absolute) in the load options must not make the same files another model (DR RX-1158).
    key.load.draft_model  = normalized(load.draft_model);
    key.load.loop_adapter = normalized(load.loop_adapter);
    if (architecture == models::Architecture::Qwen4 || architecture == models::Architecture::Mistral5) {
        // Qwen4 holds the LoRA and ablation bindings. Nano holds its materialized LoRA factors.
        // A changed adapter or sidecar is another model. The adapter is its two files as the loader resolved them (the
        // configuration's alpha scales every module), not whatever else its folder holds.
        for (const std::filesystem::path& file : lora.files) { stamp(file, key.files); }
        if (!lora.config_text.empty()) { key.lora_config_sha256 = text_sha256(lora.config_text); }
        stamp(load.ablate, key.files);
    } else {
        key.load.lora.clear();
        key.load.gated_lora.clear();
        key.load.ablate.clear();
    }
    if (architecture == models::Architecture::Inkling2Loop && !load.speculative_enabled()) {
        key.load.purpose = EnginePurpose::Generation;
    }
    return key;
}

ModelShelf::~ModelShelf() { release_locked(); }

void ModelShelf::Lease::end() noexcept {
    if (shelf_ != nullptr && id_ != 0) { shelf_->end_lease(id_); }
    shelf_  = nullptr;
    id_     = 0;
    memory_ = {};
}

void ModelShelf::end_lease(std::uint64_t id) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (gate_.end(id)) { release_locked(); }
}

void ModelShelf::drop_locked() noexcept {
    if (gate_.request_release()) { release_locked(); }
}

std::unique_ptr<models::inkling2::Model> ModelShelf::take_inkling2(const ModelKey& key) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (key_ && *key_ == key && inkling2_ && !gate_.held()) {
        key_.reset();
        return std::move(inkling2_);
    }
    drop_locked();
    return nullptr;
}

std::unique_ptr<models::qwen3_5::Model> ModelShelf::take_qwen3_5(const ModelKey& key) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (key_ && *key_ == key && qwen3_5_ && !gate_.held()) {
        key_.reset();
        return std::move(qwen3_5_);
    }
    drop_locked();
    return nullptr;
}

VramSnapshot KeptMemory::credit(VramSnapshot reading) const noexcept {
    const auto less = [](std::uint64_t value, std::uint64_t bytes) { return value - std::min(value, bytes); };
    reading.device_free += device_bytes;
    reading.local_usage = less(reading.local_usage, device_bytes);
    reading.physical_used = less(reading.physical_used, device_bytes);
    if (reading.physical_free != 0) { reading.physical_free += device_bytes; }
    reading.nonlocal_usage = less(reading.nonlocal_usage, pinned_bytes);
    return reading;
}

ModelShelf::Lease ModelShelf::lease_offloaded(const ModelKey& key) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (gate_.held()) { return {}; } // another start's plan counts the kept Model; this one plans without it
    if (key_ && (qwen4_ || mistral5_)) {
        ModelKey kept            = *key_;
        kept.load.stream_experts = key.load.stream_experts;
        kept.load.tall_experts   = key.load.tall_experts; // follows the placement
        if (kept == key) {
            Lease lease;
            lease.shelf_                = this;
            lease.id_                   = gate_.begin();
            if (mistral5_) {
                const auto& stats = mistral5_->backing.stats();
                lease.memory_.device_bytes = mistral5_->device_weight_bytes();
                lease.memory_.host_bytes = stats.pinned_bytes + stats.retained_host_bytes;
                lease.memory_.pinned_bytes = stats.pinned_bytes;
            } else {
                lease.memory_.device_bytes = qwen4_->device_weight_bytes();
                lease.memory_.host_bytes   = qwen4_->host_weight_bytes();
                lease.memory_.pinned_bytes = qwen4_->storage_stats().pinned_bytes + qwen4_->packed().host_bytes;
            }
            return lease;
        }
    }
    release_locked();
    return {};
}

std::unique_ptr<models::qwen4::Model> ModelShelf::take_qwen4(Lease& lease, const ModelKey& key) {
    return take_leased(lease, key, qwen4_);
}

std::unique_ptr<models::mistral5::TextTrunk> ModelShelf::take_mistral5(Lease& lease, const ModelKey& key) {
    return take_leased(lease, key, mistral5_);
}

template<class Model>
std::unique_ptr<Model> ModelShelf::take_leased(Lease& lease, const ModelKey& key, std::unique_ptr<Model>& kept) {
    const std::lock_guard<std::mutex> lock(mutex_);
    const std::uint64_t id = std::exchange(lease.id_, 0);
    lease.memory_          = {};
    bool free_now          = false;
    if (id != 0) {
        free_now = gate_.end(id);
    } else if (gate_.held()) {
        return nullptr; // another start's lease holds the Model; nothing here is this start's to take or free
    }
    if (!free_now && key_ && *key_ == key && kept) {
        key_.reset();
        return std::move(kept);
    }
    release_locked();
    return nullptr;
}

void ModelShelf::keep(ModelKey key, std::unique_ptr<models::inkling2::Model> model) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (gate_.held()) {
        destroy_on(key.device, model);
        return;
    }
    release_locked();
    if (!model) { return; }
    key_      = std::move(key);
    inkling2_ = std::move(model);
}

void ModelShelf::keep(ModelKey key, std::unique_ptr<models::qwen3_5::Model> model) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (gate_.held()) {
        destroy_on(key.device, model);
        return;
    }
    release_locked();
    if (!model) { return; }
    key_     = std::move(key);
    qwen3_5_ = std::move(model);
}

void ModelShelf::keep(ModelKey key, std::unique_ptr<models::qwen4::Model> model) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (gate_.held()) {
        destroy_on(key.device, model);
        return;
    }
    release_locked();
    if (!model) { return; }
    key_   = std::move(key);
    qwen4_ = std::move(model);
}

void ModelShelf::keep(ModelKey key, std::unique_ptr<models::mistral5::TextTrunk> model) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (gate_.held()) {
        destroy_on(key.device, model);
        return;
    }
    release_locked();
    if (!model) { return; }
    key_ = std::move(key);
    mistral5_ = std::move(model);
}

void ModelShelf::release() noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    drop_locked();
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
    mistral5_.reset();
    key_.reset();
    if (restore) { (void)cudaSetDevice(caller); }
}

std::uint64_t ModelShelf::kept_device_bytes() const noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (inkling2_) { return inkling2_->device_weight_bytes(); }
    if (qwen3_5_) { return qwen3_5_->storage_stats().device_capacity_bytes + qwen3_5_->draft_artifact_device_bytes(); }
    if (qwen4_) { return qwen4_->device_weight_bytes(); }
    if (mistral5_) { return mistral5_->device_weight_bytes(); }
    return 0;
}

std::uint64_t ModelShelf::kept_pinned_bytes() const noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto pinned = [](const artifact::MaterializationStats& stats, const artifact::MaterializationStats* draft) {
        return stats.pinned_bytes + (draft != nullptr ? draft->pinned_bytes : 0U);
    };
    if (inkling2_) { return pinned(inkling2_->storage_stats(), inkling2_->draft_storage_stats()); }
    if (mistral5_) { return mistral5_->backing.stats().pinned_bytes; }
    if (qwen3_5_) { return pinned(qwen3_5_->storage_stats(), qwen3_5_->draft_storage_stats()); }
    if (qwen4_) {
        return pinned(qwen4_->storage_stats(), qwen4_->draft_storage_stats()) + qwen4_->packed().host_bytes;
    }
    return 0;
}

} // namespace infernix::runtime
