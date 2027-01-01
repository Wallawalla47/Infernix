#pragma once

// Muse Glimmer 1.5's vision tower as a Program runs it: the weights, one encoded run and its scratch. The tower never
// attends across an item's frame groups (an image is one, a video one every two frames), so an item is encoded in runs of
// as many whole groups as the buffers hold, when a prompt call first needs their rows, and overlaid on the text embeddings.
// models/encoded_runs.h says how long a run stays, and how prepare() encodes one in steps while other requests write.
//
// The weights lie on the device, or (--vision-offload on) in pinned RAM: an encode then copies each block into one of two
// device slots while the block before it runs.

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "models/encoded_runs.h"
#include "models/muse_glimmer/vision/cuda_stage.h"
#include "models/muse_glimmer/vision/prompt_media.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace infernix::models::muse_glimmer {

// The largest image's patch rows, four a token; a full-size video group has 4,096.
inline constexpr std::uint32_t kVisionPatchRows = 4 * vision::kMaxImageTokens;
// A step of a run beside writing requests: four blocks of the largest image, some 60 ms, less than a prompt call takes.
inline constexpr std::size_t kVisionStepRows = 4 * std::size_t{kVisionPatchRows};

class VisionTower {
public:
    // Runs of up to `max_patch_rows` patch rows, at least one frame group's.
    // `transfer`: the stream the blocks of a tower bound HostPinned are copied on.
    VisionTower(const vision::TowerBindings& tower, const artifact::MaterializedArtifact& store, std::uint32_t max_patch_rows,
                cudaStream_t transfer = nullptr);
    ~VisionTower();

    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return buffer_.bytes; }
    [[nodiscard]] std::size_t staging_bytes() const noexcept;
    [[nodiscard]] static std::size_t device_bytes(std::uint32_t max_patch_rows);
    // What a tower bound HostPinned needs besides: its slots, and the weights outside the blocks.
    [[nodiscard]] static std::size_t streamed_bytes(const vision::TowerBindings& tower, const artifact::Reader& reader);

    // Writes the projected rows of the prompt's `media` that lie in [first, first + count) over `embeddings`, the BF16
    // [6656, count] text embeddings of those positions.
    void overlay(const std::shared_ptr<const std::vector<PromptMedia>>& media, std::uint32_t first, std::uint32_t count,
                 std::uint16_t* embeddings, cudaStream_t stream);
    // Whether every run that overlay() would read for the same call is encoded. If not, enqueues one step towards it: blocks of
    // at most `step_rows` patch rows in all, at least one.
    [[nodiscard]] bool prepare(const std::shared_ptr<const std::vector<PromptMedia>>& media, std::uint32_t first,
                               std::uint32_t count, std::size_t step_rows, cudaStream_t stream);
    [[nodiscard]] std::uint64_t encoded_runs() const noexcept { return encoded_; }
    // The GPU time of the steps that ended since the last call of this. Never waits: a caller that synchronized gets all.
    [[nodiscard]] double take_encode_seconds();

private:
    class Stream;
    using Runs = EncodedRuns<PromptMedia>;
    struct Encoder; // what runs_ takes of the tower
    // Uploads an item's groups and their geometry: the run's stages follow (advance).
    void begin(const PromptMedia& item, std::uint32_t first_group, std::uint32_t groups, cudaStream_t stream);
    // Enqueues the run's next stages, up to `end`.
    void advance(std::size_t end, cudaStream_t stream);
    // The runs of a call, on a fixed grid of groups whatever the calls that read them.
    [[nodiscard]] std::vector<Runs::Slice> slices(const std::vector<PromptMedia>& media, std::uint32_t first, std::uint32_t count) const;
    [[nodiscard]] std::uint32_t run_groups(const vision::Layout& layout) const noexcept;
    // Runs `step`, which enqueues work of the tower on the stream, between two GPU timestamps.
    template <class Step>
    void timed(cudaStream_t stream, Step&& step);
    void read_timers();

    std::unique_ptr<Stream> streamed_; // null: the weights lie on the device
    vision::CudaTowerWeights weights_;
    std::uint32_t max_rows_;
    DeviceBuffer buffer_;
    // Parts of buffer_.
    std::uint8_t* patches_           = nullptr;
    std::uint16_t* residual_         = nullptr;
    std::uint16_t* projected_        = nullptr;
    std::uint32_t* positions_        = nullptr;
    vision::CudaEmbedRow* embed_     = nullptr;
    std::int32_t* wide_              = nullptr; // the attention's segment bounds: whole frame groups, and windows
    std::int32_t* local_             = nullptr;
    std::uint16_t* cosine_           = nullptr;
    std::uint16_t* sine_             = nullptr;
    vision::CudaPoolTaps* merge_     = nullptr;
    std::span<std::uint16_t> scratch_;
    std::span<std::byte> codec_, tiles_;
    Runs runs_;
    // The run begun last, and how many of its kTowerStages are enqueued.
    vision::CudaVisionGeometry geometry_{};
    std::size_t stage_     = 0;
    std::uint64_t encoded_ = 0;
    std::vector<CudaEventTimer> timing_, timers_; // of the steps whose end was not seen yet; not in use
    double encode_seconds_ = 0.0;
};

} // namespace infernix::models::muse_glimmer
