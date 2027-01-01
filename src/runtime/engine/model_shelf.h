#pragma once

// What an EngineHost keeps of a model between the Engines started on it (EngineHost, include/infernix/engine.h): the
// last Inkling 2, Qwen3.5-family, Qwen4 or Mistral 5 Model on the host, its weights in device memory, for the next
// start whose weights would be the same (ModelKey). That start takes the Model instead of reading and uploading the
// artifact again; it builds its own Parameters, Program and frontend as without the host. Inkling 2 and Qwen3.5 starts
// bind their own --lora and --ablate (host data read at load: the device weights are the same for every adapter); a
// Qwen4 Model holds its sidecar, so its key keeps --ablate. A Model is kept by one start at a time: a start takes it,
// and its Engine gives it back when it ends, after its Program. A start whose key differs frees the kept Model before
// it reads the device's free memory (VRAM holds one model), as every start on the host of another architecture does.
// Qwen4 and Nano decide the experts' placement (models::LoadOptions::stream_experts) from free memory. The start plans
// with the matching kept Model's memory counted as free and takes the Model only if the plan chose the same placement
// (take_qwen4 or take_mistral5). Its expert cache and RAM tier are a fresh start's. A lease backs the credit
// from the first reading to the take. The Model stays allocated meanwhile, so no live reading counts
// it twice, and a release (EngineHost::release) or another start's key that would free it waits for the lease's end.

#include "artifact/peft_lora.h"
#include "artifact/reader.h"
#include "core/vram_budget.h"
#include "infernix/types/choices.h"
#include "infernix/types/options.h"
#include "models/ablate/binding.h"
#include "models/registry.h"
#include "models/load_options.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace infernix::models::mistral5 {
struct TextTrunk;
}
namespace infernix::models::inkling2 {
class Model;
}
namespace infernix::models::qwen3_5 {
class Model;
}
namespace infernix::models::qwen4 {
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

// The weights a start loads: the architecture, the device, the artifact's files (each part of a split artifact) and its
// companions', the artifacts' IDs (a rewrite that keeps every file's size and time is still another artifact:
// candidates RX-294), and the load options that change the device weights (models::LoadOptions with --lora and --ablate
// left out where a start binds its own: Inkling 2 and Qwen3.5).
struct ModelKey {
    models::Architecture architecture = models::Architecture::Qwen3_5;
    int device                        = 0;
    std::vector<FileStamp> files;
    std::vector<artifact::ArtifactId> artifacts;
    // A Qwen4 or Mistral 5 --lora adapter's configuration by content. An edit that keeps
    // the file's size and time is still another adapter (candidates RX-314).
    std::string lora_config_sha256;
    std::string ablate_sha256;
    models::LoadOptions load;
    DenseWeights nano_weights = DenseWeights::Automatic;
    std::optional<Mistral5ReferenceExperts> nano_experts;
    LogitsDtype nano_logits = LogitsDtype::FP32;
    bool nano_a8 = false;
    bool operator==(const ModelKey&) const = default;
};
// A kept key moves into the shelf without allocating (ShelfGiveBack).
static_assert(std::is_nothrow_move_constructible_v<ModelKey>);

// The SHA-256 of a small file's content (a LoRA or loop adapter's configuration); empty when it cannot be read (the
// loader refuses such an adapter before a key or fingerprint matters).
[[nodiscard]] std::string content_sha256(const std::filesystem::path& path);

// The files of --lora's and --dynamic-lora's adapters as the loader resolved them (artifact::PeftLoraAdapter::weights_path and config_path,
// whether the option named the folder or the weights file); empty for none.
struct LoraFiles {
    LoraFiles() = default;
    explicit LoraFiles(const artifact::PeftLoraAdapter& adapter); // of a joined adapter both's
    std::vector<std::filesystem::path> files;
    // The configurations' bytes as the binding parsed them (PeftLoraAdapter::config_text), which the key's digest is
    // taken of (RX-1234).
    std::string config_text;
};

// The SHA-256 of `text`, in hex.
[[nodiscard]] std::string ablation_identity(const models::AblateSidecarBinding* binding);

[[nodiscard]] std::string text_sha256(std::string_view text);

// The key of a start of `architecture` with `options` whose loader takes `load` from the artifact `reader` opened
// (Inkling 2: a start without a drafter loads the same weights for generation and scoring, so the purpose is left out
// there). A --draft-model companion is opened as the loader opens it: its ID and every file it declares (candidates
// RX-295), so a refreshed continuation volume is another model. Qwen4 and Nano stamp both `lora` files and digest the
// configuration for either form of --lora. Other files in the folder do not affect the key.
[[nodiscard]] ModelKey model_key(models::Architecture architecture, const EngineOptions& options,
                                 const models::LoadOptions& load, const artifact::Reader& reader,
                                 const LoraFiles& lora = {});

// What a kept Model holds, which a start that may take it counts as free before it decides its plan.
struct KeptMemory {
    std::uint64_t device_bytes = 0; // its weights' device memory
    std::uint64_t host_bytes   = 0; // its host objects (pinned and retained)
    std::uint64_t pinned_bytes = 0; // of host_bytes, page-locked

    [[nodiscard]] VramSnapshot credit(VramSnapshot reading) const noexcept;
};

// Who holds the kept Model for a plan (ModelShelf::lease_offloaded). Called under the shelf's mutex.
class LeaseGate {
public:
    // A new lease's id, or 0 when one is held.
    [[nodiscard]] std::uint64_t begin() noexcept {
        if (current_ != 0) { return 0; }
        current_ = ++issued_;
        return current_;
    }
    // Ends lease `id` (nothing for 0 or another id); true when a release asked for meanwhile is due now.
    [[nodiscard]] bool end(std::uint64_t id) noexcept {
        if (id == 0 || id != current_) { return false; }
        current_ = 0;
        return std::exchange(pending_, false);
    }
    [[nodiscard]] bool held() const noexcept { return current_ != 0; }
    // A request to free the kept Model: true when it may be freed now; false when a lease holds it and it is freed at
    // the lease's end.
    [[nodiscard]] bool request_release() noexcept {
        if (current_ == 0) { return true; }
        pending_ = true;
        return false;
    }

private:
    std::uint64_t issued_  = 0;
    std::uint64_t current_ = 0;
    bool pending_          = false;
};

class ModelShelf {
public:
    // An offloaded start's hold on the kept Model before its first memory reading until it takes the Model (or ends):
    // the Model stays allocated, so the memory `memory()` credits is in every reading the start takes, once. Empty
    // (memory() zero) when no Model matched or another start holds the shelf.
    class Lease {
    public:
        Lease() = default;
        ~Lease() { end(); }
        Lease(const Lease&)            = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other) noexcept
            : shelf_(std::exchange(other.shelf_, nullptr)), id_(std::exchange(other.id_, 0)), memory_(other.memory_) {}
        Lease& operator=(Lease&& other) noexcept {
            if (this != &other) {
                end();
                shelf_  = std::exchange(other.shelf_, nullptr);
                id_     = std::exchange(other.id_, 0);
                memory_ = other.memory_;
            }
            return *this;
        }
        [[nodiscard]] const KeptMemory& memory() const noexcept { return memory_; }

    private:
        friend class ModelShelf;
        void end() noexcept;
        ModelShelf* shelf_ = nullptr;
        std::uint64_t id_  = 0;
        KeptMemory memory_;
    };

    explicit ModelShelf() = default;
    ~ModelShelf();
    ModelShelf(const ModelShelf&)            = delete;
    ModelShelf& operator=(const ModelShelf&) = delete;

    // The kept Model when its key is `key` (the shelf is empty after); otherwise null, and a kept Model of another key
    // is freed first (when a lease holds it, at the lease's end).
    [[nodiscard]] std::unique_ptr<models::inkling2::Model> take_inkling2(const ModelKey& key);
    [[nodiscard]] std::unique_ptr<models::qwen3_5::Model> take_qwen3_5(const ModelKey& key);
    // Before reading free memory take a lease on the kept Qwen4 or Nano Model when its key is `key` but for the
    // experts' placement, which the start decides after (the Model stays kept); otherwise an empty lease, and a kept
    // Model of another key is freed first. The lease must outlive the start's measurements and end in the take.
    [[nodiscard]] Lease lease_offloaded(const ModelKey& key);
    // The kept Model when its key is `key`, placement included (the shelf is empty after), and ends `lease`;
    // otherwise null, and a kept Model is freed first (a release asked for during the lease is honored too). An empty
    // lease takes only when no other start holds the shelf.
    [[nodiscard]] std::unique_ptr<models::qwen4::Model> take_qwen4(Lease& lease, const ModelKey& key);
    [[nodiscard]] std::unique_ptr<models::mistral5::TextTrunk> take_mistral5(Lease& lease, const ModelKey& key);
    // Keeps `model` (an Engine's, after its Program ended), freeing what the shelf kept before (the new Model itself
    // when a lease holds the shelf).
    void keep(ModelKey key, std::unique_ptr<models::inkling2::Model> model) noexcept;
    void keep(ModelKey key, std::unique_ptr<models::qwen3_5::Model> model) noexcept;
    void keep(ModelKey key, std::unique_ptr<models::qwen4::Model> model) noexcept;
    void keep(ModelKey key, std::unique_ptr<models::mistral5::TextTrunk> model) noexcept;
    // Frees the kept Model (EngineHost::release; a start of another architecture), at the lease's end when one holds it.
    void release() noexcept;
    // The kept Model's device weight bytes (0 when none).
    [[nodiscard]] std::uint64_t kept_device_bytes() const noexcept;
    // The kept Model's page-locked host bytes (0 when none), which a release gives back (EngineHost::kept_bytes).
    [[nodiscard]] std::uint64_t kept_pinned_bytes() const noexcept;

private:
    void release_locked() noexcept;
    void drop_locked() noexcept;
    void end_lease(std::uint64_t id) noexcept;
    template<class Model>
    std::unique_ptr<Model> take_leased(Lease& lease, const ModelKey& key, std::unique_ptr<Model>& kept);

    mutable std::mutex mutex_;
    LeaseGate gate_;
    std::optional<ModelKey> key_;
    std::unique_ptr<models::inkling2::Model> inkling2_;
    std::unique_ptr<models::qwen3_5::Model> qwen3_5_;
    std::unique_ptr<models::qwen4::Model> qwen4_;
    std::unique_ptr<models::mistral5::TextTrunk> mistral5_;
};

// A start's guard over a Model it may give back to the EngineHost's shelf: if the start fails while `model` still
// holds it (the instance did not take it) and `give_back` is set, the Model goes back to the shelf under `key`, which
// the guard moves out (the return never allocates, so a failing start's error is not replaced by a termination: a
// destructor's keep is noexcept). Every family keeps a Model taken from the shelf. The Qwen3.5 family, Inkling 2
// and Nano keep a newly loaded Model too. `Shelf` is ModelShelf (a parameter for tests).
template <class Model, class Shelf = ModelShelf>
struct ShelfGiveBack {
    const std::shared_ptr<Shelf>& shelf;
    std::optional<ModelKey>& key;
    std::unique_ptr<Model>& model;
    bool give_back = true;
    ~ShelfGiveBack() {
        if (give_back && model && shelf && key) {
            shelf->keep(std::move(*key), std::move(model));
            key.reset();
        }
    }
};

} // namespace infernix::runtime
