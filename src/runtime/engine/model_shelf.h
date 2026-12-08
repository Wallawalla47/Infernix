#pragma once

// What an EngineHost keeps of a resident model between the Engines started on it (EngineHost, include/infernix/engine.h):
// the last Inkling 2 or Qwen3.5-family Model a start on the host loaded, its weights resident in device memory, for the
// next start whose weights would be the same (ModelKey). That start takes the Model instead of reading and uploading
// the artifact again, and binds its own --lora and --ablate (host data read at load: the device weights are the same
// for every adapter); it builds its own Parameters, Program and frontend as without the host. A Model is kept by one
// start at a time: a start takes it, and its Engine gives it back when it ends, after its Program. A start whose key
// differs frees the kept Model before it reads the device's free memory (VRAM holds one model), as every start on the
// host of another architecture does.

#include "infernix/types.h"
#include "models/registry.h"
#include "models/load_options.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::inkling2 {
class Model;
}
namespace infernix::models::qwen3_5 {
class Model;
}

namespace infernix::runtime {

// A file a Model's weights were read from, as it was then (a rewritten file is another model).
struct FileStamp {
    std::string path;
    std::uintmax_t size = 0;
    std::int64_t mtime  = 0;
    bool operator==(const FileStamp&) const = default;
};

// The weights a start loads: the architecture, the device, the artifact's and its companions' files, and the load
// options that change the device weights (models::LoadOptions with --lora and --ablate left out: a start binds its own).
struct ModelKey {
    models::Architecture architecture = models::Architecture::Qwen3_5;
    int device                        = 0;
    std::vector<FileStamp> files;
    models::LoadOptions load;
    bool operator==(const ModelKey&) const = default;
};

// The key of a start of `architecture` with `options` whose loader takes `load` (Inkling 2: a start without a drafter
// loads the same weights for generation and scoring, so the purpose is left out there).
[[nodiscard]] ModelKey model_key(models::Architecture architecture, const EngineOptions& options,
                                 const models::LoadOptions& load);

class ModelShelf {
public:
    explicit ModelShelf() = default;
    ~ModelShelf();
    ModelShelf(const ModelShelf&)            = delete;
    ModelShelf& operator=(const ModelShelf&) = delete;

    // The kept Model when its key is `key` (the shelf is empty after); otherwise null, and a kept Model of another key
    // is freed first.
    [[nodiscard]] std::unique_ptr<models::inkling2::Model> take_inkling2(const ModelKey& key);
    [[nodiscard]] std::unique_ptr<models::qwen3_5::Model> take_qwen3_5(const ModelKey& key);
    // Keeps `model` (an Engine's, after its Program ended), freeing what the shelf kept before.
    void keep(ModelKey key, std::unique_ptr<models::inkling2::Model> model) noexcept;
    void keep(ModelKey key, std::unique_ptr<models::qwen3_5::Model> model) noexcept;
    // Frees the kept Model (EngineHost::release; a start of another architecture).
    void release() noexcept;
    // The kept Model's device weight bytes (0 when none).
    [[nodiscard]] std::uint64_t kept_device_bytes() const noexcept;

private:
    void release_locked() noexcept;

    mutable std::mutex mutex_;
    std::optional<ModelKey> key_;
    std::unique_ptr<models::inkling2::Model> inkling2_;
    std::unique_ptr<models::qwen3_5::Model> qwen3_5_;
};

} // namespace infernix::runtime
