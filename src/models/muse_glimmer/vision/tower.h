#pragma once

// Muse Glimmer 1.5's vision tower as a Program runs it: the weights, one encoded run and its scratch. The tower never
// attends across an item's frame groups (an image is one, a video one every two frames), so an item is encoded in runs of
// as many whole groups as the buffers hold, when a prompt call first needs their rows, and overlaid on the text embeddings.
// A run stays encoded until another one is: a prompt call that continues it only copies. Where another lane's prompt needs the
// buffer before a run was read to its end, the rows left wait in host memory and come back by a copy.
//
// The weights lie on the device, or (--vision-offload on) in pinned RAM: an encode then copies each block into one of two
// device slots while the block before it runs.

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/arena.h"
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

class VisionTower {
public:
    // Runs of up to `max_patch_rows` patch rows, at least one frame group's.
    // `transfer`: the stream the blocks of a tower bound HostPinned are copied on.
    VisionTower(const vision::TowerBindings& tower, const artifact::MaterializedArtifact& store, std::uint32_t max_patch_rows,
                cudaStream_t transfer = nullptr);
    ~VisionTower();

    [[nodiscard]] static std::size_t device_bytes(std::uint32_t max_patch_rows);
    // What a tower bound HostPinned needs besides: its slots, and the weights outside the blocks.
    [[nodiscard]] static std::size_t streamed_bytes(const vision::TowerBindings& tower, const artifact::Reader& reader);

    // Writes the projected rows of the prompt's `media` that lie in [first, first + count) over `embeddings`, the BF16
    // [6656, count] text embeddings of those positions.
    void overlay(const std::shared_ptr<const std::vector<PromptMedia>>& media, std::uint32_t first, std::uint32_t count,
                 std::uint16_t* embeddings, cudaStream_t stream);
    [[nodiscard]] std::uint64_t encoded_runs() const noexcept { return encoded_; }

private:
    class Stream;
    void encode(const PromptMedia& item, std::uint32_t first_group, std::uint32_t groups, cudaStream_t stream);
    // A run by its media, item and first group, and its projected rows not read yet: [next, rows).
    struct Run {
        std::weak_ptr<const std::vector<PromptMedia>> media;
        std::size_t index   = 0;
        std::uint32_t group = 0;
        std::size_t next = 0, rows = 0;
        std::size_t from = 0; // the first row the device holds: a parked run comes back without the rows read before
    };
    struct ParkedRun {
        Run run;
        PinnedHostBuffer rows; // from run.next on
    };
    void park(cudaStream_t stream);
    [[nodiscard]] bool unpark(const std::shared_ptr<const std::vector<PromptMedia>>& media, std::size_t index, std::uint32_t group,
                              std::size_t row, cudaStream_t stream);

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
    Run held_; // the encoded run
    std::vector<ParkedRun> parked_;
    std::uint64_t encoded_ = 0;
};

} // namespace infernix::models::muse_glimmer
