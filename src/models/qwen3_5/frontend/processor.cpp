#include "models/qwen3_5/frontend/processor.h"

#include "core/content_hash.h"
#include "core/scoped_threads.h"
#include "media/decode/decode.h"
#include "media/decode/resize.h"
#include "models/digest.h"
#include "models/qwen3_5/frontend/media_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <locale>
#include <iterator>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::frontend {
namespace {

[[noreturn]] void throw_decode_error(const media::decode::Error& error) {
    switch (error.kind()) {
    case media::decode::ErrorKind::BudgetExceeded:
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded, error.what());
    case media::decode::ErrorKind::InvalidInput:
        throw ProcessorError(ProcessorErrorKind::InvalidMedia, error.what());
    }
    throw std::logic_error("unknown media decode error kind");
}

using Clock = std::chrono::steady_clock;

constexpr int kPatch                              = 16;
constexpr int kTemporal                           = 2;
constexpr int kMerge                              = 2;
constexpr int kFactor                             = kPatch * kMerge;
constexpr int kPatchFeatures                      = 3 * kTemporal * kPatch * kPatch;
constexpr std::uint64_t kMinimumRawPatchesPerItem = kMerge * kMerge;
constexpr std::string_view kImagePad              = "<|image_pad|>";
constexpr std::string_view kVideoPad              = "<|video_pad|>";
constexpr std::string_view kVisionStart           = "<|vision_start|>";
constexpr std::string_view kVisionEnd             = "<|vision_end|>";

struct Size {
    int h = 0;
    int w = 0;
};

struct Prepared {
    VisionItem item;
    std::shared_ptr<qwen3_5::PreparedMediaPayload> payload;
};

static_assert(kPatchFeatures == static_cast<int>(kPreparedVisionPatchFeatures));

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::invalid_argument(std::string(label) + " overflow");
    }
    return a * b;
}

int round_even(double value) { return static_cast<int>(std::nearbyint(value)); }

// The smart resize floors each side to whole cells of the factor but keeps at least one, so an item thin enough that
// its short side saturates at one cell gets the long side the whole pixel budget gives on top of it (candidates
// RX-84: at a 64-token limit a 6,400 x 32 image took 113 tokens and a 64-frame 64 x 640 video 128). Bounded here: the
// shorter side keeps its cells and the longer side takes what max_cells leaves it, at least one; an item the bound
// cannot bring within the limit is refused by enforce_media_item_resource_limits.
Size bound_cells(Size size, std::uint64_t max_cells) {
    std::uint64_t cells_h = static_cast<std::uint64_t>(size.h / kFactor);
    std::uint64_t cells_w = static_cast<std::uint64_t>(size.w / kFactor);
    if (cells_h * cells_w <= max_cells) { return size; }
    if (cells_h <= cells_w) {
        cells_w = std::max<std::uint64_t>(1, max_cells / std::max<std::uint64_t>(cells_h, 1));
    } else {
        cells_h = std::max<std::uint64_t>(1, max_cells / std::max<std::uint64_t>(cells_w, 1));
    }
    return {static_cast<int>(cells_h) * kFactor, static_cast<int>(cells_w) * kFactor};
}

Size smart_resize_image(int height, int width, std::uint64_t min_pixels, std::uint64_t max_pixels,
                        std::uint64_t max_cells) {
    if (height <= 0 || width <= 0 || min_pixels == 0 || max_pixels < min_pixels) {
        throw std::invalid_argument("invalid image resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("image aspect ratio must be at most 200");
    }
    int h                    = round_even(static_cast<double>(height) / kFactor) * kFactor;
    int w                    = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const std::uint64_t area = checked_mul(std::max(h, 0), std::max(w, 0), "image area");
    if (area > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        h = std::max(kFactor, static_cast<int>(std::floor(height / beta / kFactor)) * kFactor);
        w = std::max(kFactor, static_cast<int>(std::floor(width / beta / kFactor)) * kFactor);
    } else if (area < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h = static_cast<int>(std::ceil(height * beta / kFactor)) * kFactor;
        w = static_cast<int>(std::ceil(width * beta / kFactor)) * kFactor;
    }
    return bound_cells({h, w}, max_cells);
}

// An image whose longest side is over max_long_side (OpenAI's detail 'low' = 512; 0 = no cap) is read as
// if it were that size, aspect kept: the capped area becomes the smart resize's maximum, so the canvas's
// sides stay at or under the cap on the model's own grid, and the image takes fewer vision tokens. The cap
// bounds the canvas itself: a thin image whose short side rounds to nothing is scaled up to the minimum area
// by the smart resize (an image shorter than the cap among them), and a canvas that comes out past the cap
// takes the cap's long side (its largest multiple of the grid) and the short side the source aspect gives on
// the grid, at least one cell: the cap wins over the minimum area (candidates RX-82: 1,000 x 10 at 512 was
// 928 x 32, now 512 x 32).
Size image_canvas(int height, int width, const ProcessorOptions& options, std::uint32_t max_long_side) {
    // The canvas is whole grid cells, at least one: a cap below one cell cannot be met and is refused rather than
    // read as a larger canvas (RX-906).
    if (max_long_side != 0 && max_long_side < static_cast<std::uint32_t>(kFactor)) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                             "the image long-side cap of " + std::to_string(max_long_side) +
                                 " pixels is below one vision grid cell (" + std::to_string(kFactor) + " pixels)");
    }
    std::uint64_t max_pixels = options.image_max_pixels;
    const int long_side      = std::max(height, width);
    if (max_long_side != 0 && height > 0 && width > 0 &&
        static_cast<std::uint64_t>(long_side) > max_long_side) {
        const double scale = static_cast<double>(max_long_side) / long_side;
        const std::uint64_t capped =
            static_cast<std::uint64_t>(std::floor(height * scale)) *
            static_cast<std::uint64_t>(std::floor(width * scale));
        max_pixels = std::clamp(capped, options.image_min_pixels, max_pixels);
    }
    Size size = smart_resize_image(height, width, options.image_min_pixels, max_pixels, options.max_item_tokens);
    if (max_long_side >= static_cast<std::uint32_t>(kFactor) &&
        static_cast<std::uint32_t>(std::max(size.h, size.w)) > max_long_side) {
        const int cap = static_cast<int>(max_long_side / kFactor) * kFactor;
        const auto short_side = [cap](int along, int across) {
            const double side = static_cast<double>(cap) * across / along;
            return std::max(kFactor, static_cast<int>(std::floor(side / kFactor)) * kFactor);
        };
        size = height >= width ? Size{cap, short_side(height, width)} : Size{short_side(width, height), cap};
    }
    return size;
}

// The media and prefix caches know an item by its digest: a capped image is another canvas, so the cap
// is part of its identity.
Sha256Digest media_digest(const ChatPart& part, Sha256Digest digest) {
    if (part.kind == ChatPartKind::Image && part.media.image_max_long_side != 0) {
        std::string keyed(reinterpret_cast<const char*>(digest.data()), digest.size());
        keyed += "|image_max_long_side=" + std::to_string(part.media.image_max_long_side);
        digest = sha256(std::string_view(keyed));
    }
    return digest;
}

// transformers' Qwen3VLVideoProcessor smart_resize (5.27, the release's video processor): a frame side below the
// factor scales the frame up first (truncated, as int() does); the volume and both scale factors count the frames
// padded to the temporal factor.
Size smart_resize_video(int frames, int height, int width, std::uint64_t min_pixels,
                        std::uint64_t max_pixels, std::uint64_t max_tokens) {
    if (frames <= 0 || height <= 0 || width <= 0 || min_pixels == 0 || max_pixels < min_pixels) {
        throw std::invalid_argument("invalid video resize configuration");
    }
    // Each temporal group takes at least one token: a video of more groups than the limit cannot fit at any size
    // (fewer sampled frames would, which is a sampling policy of its own).
    const std::uint64_t groups = static_cast<std::uint64_t>((frames + kTemporal - 1) / kTemporal);
    if (groups > max_tokens) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "a video of " + std::to_string(frames) + " sampled frames (" + std::to_string(groups) +
                                 " temporal groups) needs at least " + std::to_string(groups) +
                                 " vision tokens, over the item limit of " + std::to_string(max_tokens));
    }
    if (height < kFactor || width < kFactor) {
        const double scale = std::max(static_cast<double>(kFactor) / height, static_cast<double>(kFactor) / width);
        height             = static_cast<int>(height * scale);
        width              = static_cast<int>(width * scale);
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("video aspect ratio must be at most 200");
    }
    int h                      = round_even(static_cast<double>(height) / kFactor) * kFactor;
    int w                      = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const int padded_frames    = ((frames + kTemporal - 1) / kTemporal) * kTemporal;
    const std::uint64_t volume = checked_mul(
        static_cast<std::uint64_t>(padded_frames),
        checked_mul(static_cast<std::uint64_t>(h), static_cast<std::uint64_t>(w), "video area"),
        "video pixels");
    if (volume > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(padded_frames) * height * width / max_pixels);
        h = std::max(kFactor, static_cast<int>(std::floor(height / beta / kFactor)) * kFactor);
        w = std::max(kFactor, static_cast<int>(std::floor(width / beta / kFactor)) * kFactor);
    } else if (volume < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(padded_frames) * height * width));
        h                 = static_cast<int>(std::ceil(height * beta / kFactor)) * kFactor;
        w                 = static_cast<int>(std::ceil(width * beta / kFactor)) * kFactor;
    }
    return bound_cells({h, w}, max_tokens / groups);
}

void resize_bicubic(media::decode::Image& input, Size size, const PreparationControl& control) {
    if (input.width == size.w && input.height == size.h) { return; }
    input = media::decode::resize_bicubic(input, size.w, size.h, [&] { check_preparation_control(control); });
}

std::uint16_t to_bf16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

const std::array<std::uint16_t, 256>& normalization_lut() {
    static const std::array<std::uint16_t, 256> values = [] {
        std::array<std::uint16_t, 256> out{};
        for (std::size_t value = 0; value < out.size(); ++value) {
            out[value] = to_bf16(static_cast<float>(value) / 127.5f - 1.0f);
        }
        return out;
    }();
    return values;
}

void append_patch(const std::vector<const media::decode::Image*>& frames, int grid_y, int grid_x,
                  std::span<std::uint16_t> out, std::size_t& cursor) {
    if (cursor > out.size() || out.size() - cursor < kPatchFeatures) {
        throw std::logic_error("Vision patch writer exceeded its allocation");
    }
    const auto& lut            = normalization_lut();
    std::uint16_t* destination = out.data() + cursor;
    std::size_t local          = 0;
    for (int channel = 0; channel < 3; ++channel) {
        for (int temporal = 0; temporal < kTemporal; ++temporal) {
            const media::decode::Image& frame = *frames[static_cast<std::size_t>(temporal)];
            for (int y = 0; y < kPatch; ++y) {
                const std::uint8_t* source =
                    frame.rgb.data() +
                    (static_cast<std::size_t>(grid_y * kPatch + y) * frame.width +
                     grid_x * kPatch) *
                        3 +
                    channel;
                for (int x = 0; x < kPatch; ++x) {
                    destination[local++] = lut[source[static_cast<std::size_t>(x) * 3]];
                }
            }
        }
    }
    cursor += local;
}

// A still's patch as its samples (VisionPatchData): each channel's 16 x 16 rows, in order; the device expands them
// to append_patch's words for two copies of the image (ops::vision_expand_still_patches).
void append_still_patch(const media::decode::Image& image, int grid_y, int grid_x, std::span<std::uint8_t> out,
                        std::size_t& cursor) {
    if (cursor > out.size() || out.size() - cursor < kPreparedStillPatchSamples) {
        throw std::logic_error("Vision still patch writer exceeded its allocation");
    }
    std::uint8_t* destination = out.data() + cursor;
    for (int channel = 0; channel < 3; ++channel) {
        for (int y = 0; y < kPatch; ++y) {
            const std::uint8_t* source =
                image.rgb.data() +
                (static_cast<std::size_t>(grid_y * kPatch + y) * image.width + grid_x * kPatch) * 3 + channel;
            for (int x = 0; x < kPatch; ++x) { *destination++ = source[static_cast<std::size_t>(x) * 3]; }
        }
    }
    cursor += kPreparedStillPatchSamples;
}

void add_budget(PreprocessStats& stats, const VisionItem& item);
void enforce_media_item_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options);
void enforce_media_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options);

// Miss builders run concurrently. Claim their aggregate extent, with the cache hits the request
// already holds, before allocating the retained patch payload so an invalid prompt cannot fill the
// live-byte account and leave another worker waiting for memory that this same request will never
// release.
class ConcurrentMediaBudget {
public:
    explicit ConcurrentMediaBudget(const ProcessorOptions& options) : options_(options) {}

    void claim(const VisionItem& item) {
        std::lock_guard lock(mutex_);
        add_budget(stats_, item);
        enforce_media_resource_limits(stats_, options_);
    }

private:
    const ProcessorOptions& options_;
    std::mutex mutex_;
    PreprocessStats stats_;
};

Prepared prepare_image(std::span<const std::uint8_t> bytes, std::uint32_t max_long_side,
                       const ProcessorOptions& options, const media::decode::Policy& policy,
                       MediaPreprocessCache& cache, ConcurrentMediaBudget& request_budget,
                       const PreparationControl& control) {
    media::decode::Image image = media::decode::decode_image(bytes, policy);
    const Size size            = image_canvas(image.height, image.width, options, max_long_side);
    const int gh    = size.h / kPatch;
    const int gw    = size.w / kPatch;
    Prepared out;
    out.item.modality = Modality::Image;
    out.item.grid     = {1, gh, gw};
    out.item.source = {image.width, image.height};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item);
    enforce_media_item_resource_limits(item_stats, options);
    request_budget.claim(out.item);
    // A still keeps its samples, a quarter of the BF16 words (candidates RX-87).
    const std::size_t samples = static_cast<std::size_t>(gh) * gw * kPreparedStillPatchSamples;
    out.payload               = cache.allocate_still_payload(samples, control);
    resize_bicubic(image, size, control);
    std::size_t cursor = 0;
    for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
        check_preparation_control(control);
        for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
            for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                    append_still_patch(image, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                       out.payload->mutable_samples(), cursor);
                }
            }
        }
    }
    if (cursor != samples) { throw std::logic_error("Vision patch writer left a short payload"); }
    return out;
}

// The prompt's per-group times: the mean of the two sampled frames' presentation times (the decoder's own, so a
// variable-rate clip keeps its gaps; the last frame stands for a missing partner).
std::vector<double> video_timestamps(std::span<const double> times, int temporal_groups) {
    std::vector<double> padded(times.begin(), times.end());
    if (padded.size() % kTemporal != 0) { padded.push_back(padded.back()); }
    if (temporal_groups < 0 ||
        static_cast<std::size_t>(temporal_groups) > padded.size() / kTemporal) {
        throw std::logic_error("sampled video timestamps do not cover the temporal grid");
    }
    std::vector<double> timestamps;
    timestamps.reserve(static_cast<std::size_t>(temporal_groups));
    for (int t = 0; t < temporal_groups; ++t) {
        timestamps.push_back((padded[2 * t] + padded[2 * t + 1]) / 2.0);
    }
    return timestamps;
}

// The frames' size under the release's rule, applied as they are decoded.
media::decode::VideoFit video_fit(const ProcessorOptions& options, const PreparationControl* control) {
    media::decode::VideoFit fit;
    fit.size = [&options](int frames, const media::decode::ImageInfo& first) {
        const Size size = smart_resize_video(frames, first.height, first.width, options.video_min_pixels,
                                             options.video_max_pixels, options.max_item_tokens);
        return media::decode::ImageInfo{.width = size.w, .height = size.h};
    };
    if (control != nullptr) {
        fit.resize = [control](media::decode::Image& frame, const media::decode::ImageInfo& size) {
            resize_bicubic(frame, {size.height, size.width}, *control);
        };
    }
    return fit;
}

Prepared prepare_video(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                       const media::decode::Policy& policy, MediaPreprocessCache& cache,
                       ConcurrentMediaBudget& request_budget, const PreparationControl& control) {
    const media::decode::VideoFit fit = video_fit(options, &control);
    media::decode::Video video        = media::decode::decode_video(
        bytes, policy, options.video_fps, options.video_min_frames, options.video_max_frames, &fit);
    const Size size =
        smart_resize_video(static_cast<int>(video.frames.size()), video.height, video.width,
                           options.video_min_pixels, options.video_max_pixels, options.max_item_tokens);
    const bool pad_temporal = video.frames.size() % kTemporal != 0;
    const int gt            = static_cast<int>((video.frames.size() + kTemporal - 1) / kTemporal);
    const int gh            = size.h / kPatch;
    const int gw            = size.w / kPatch;
    Prepared out;
    out.item.modality = Modality::Video;
    out.item.grid     = {gt, gh, gw};
    out.item.source = {video.width, video.height};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item);
    enforce_media_item_resource_limits(item_stats, options);
    request_budget.claim(out.item);
    const std::size_t elements = static_cast<std::size_t>(gt) * gh * gw * kPatchFeatures;
    out.payload                = cache.allocate_payload(elements, control);
    if (std::any_of(video.frames.begin(), video.frames.end(),
                    [&](const media::decode::Image& frame) { return frame.width != size.w || frame.height != size.h; })) {
        throw std::logic_error("a video's frames do not have the size its patches are cut from");
    }
    if (pad_temporal) { video.frames.push_back(video.frames.back()); }
    out.item.timestamps = video_timestamps(video.timestamps, gt);
    // Each pair of frames writes its own part of the payload.
    const std::size_t group = elements / static_cast<std::size_t>(gt);
    std::vector<std::uint64_t> keys(static_cast<std::size_t>(gt));
    for_each_index(static_cast<std::size_t>(gt), cpu_share(4, 1, 8), [&](std::size_t t) {
        check_preparation_control(control);
        const std::vector<const media::decode::Image*> frames{&video.frames[2 * t], &video.frames[2 * t + 1]};
        std::size_t cursor = t * group;
        for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
            for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
                for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                    for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                        append_patch(frames, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                     out.payload->mutable_span(), cursor);
                    }
                }
            }
        }
        if (cursor != (t + 1) * group) { throw std::logic_error("Vision patch writer left a short payload"); }
        keys[t] = content_hash(std::as_bytes(out.payload->span().subspan(t * group, group)).data(), group * sizeof(std::uint16_t));
    });
    out.payload->equal_groups = equal_groups(out.payload->span(), keys);
    return out;
}

std::vector<ChatPart*> media_parts(std::vector<ChatMessage>& messages) {
    std::vector<ChatPart*> out;
    for (ChatMessage& message : messages) {
        if (message.role == ChatRole::System || message.role == ChatRole::Developer) {
            if (message.has_media()) {
                throw std::invalid_argument(
                    "system and developer messages cannot contain images or videos");
            }
            continue;
        }
        if (message.role != ChatRole::User && message.role != ChatRole::Assistant &&
            message.role != ChatRole::Tool) {
            throw std::invalid_argument("unsupported chat role value");
        }
        for (ChatPart& part : message.parts) {
            if (part.kind != ChatPartKind::Text) { out.push_back(&part); }
        }
    }
    return out;
}

std::size_t validate_media_inputs(std::span<ChatPart* const> parts,
                                  const ProcessorOptions& options) {
    const std::uint64_t maximum_items_from_extents =
        std::min(options.max_raw_patches / kMinimumRawPatchesPerItem, options.max_vision_tokens);
    if (std::cmp_greater(parts.size(), maximum_items_from_extents)) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "minimum Vision grids exceed processor extent budget");
    }
    std::size_t remaining = options.max_encoded_media_bytes;
    for (const ChatPart* part : parts) {
        if (part->media.bytes.size() > remaining) {
            throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                                 "request media bytes exceed processor budget");
        }
        remaining -= part->media.bytes.size();
    }
    return options.max_encoded_media_bytes - remaining;
}

VisionItem inspect_image_item(std::span<const std::uint8_t> bytes, std::uint32_t max_long_side,
                              const ProcessorOptions& options, const media::decode::Policy& policy) {
    const media::decode::ImageInfo image = media::decode::inspect_image(bytes, policy);
    const Size size = image_canvas(image.height, image.width, options, max_long_side);
    VisionItem item;
    item.modality = Modality::Image;
    item.grid     = {1, size.h / kPatch, size.w / kPatch};
    item.source   = {image.width, image.height};
    return item;
}

void enforce_image_resize_policy(const ChatPart& part, const ProcessorOptions& options,
                                 const media::decode::Policy& policy) {
    if (part.kind != ChatPartKind::Image ||
        part.media.image_resize_policy != ImageResizePolicy::RejectOversized) {
        return;
    }
    // From the headers: the picture is decoded, inspected whole or taken from the cache behind this.
    const media::decode::ImageInfo image = media::decode::size_before_decode(part.media.bytes, policy);
    // The requested low-detail cap is applied first, as the canvas is (DR-283): an image the cap shrinks is judged at
    // its capped size, not its source's.
    int height = image.height;
    int width  = image.width;
    // Compared unsigned: a cap above int range is no reduction (a signed narrowing made it one that scaled the image up).
    if (const std::uint32_t cap = part.media.image_max_long_side;
        cap != 0 && static_cast<std::uint64_t>(std::max(height, width)) > cap) {
        const double scale = static_cast<double>(cap) / std::max(height, width);
        height             = std::max(1, static_cast<int>(std::floor(height * scale)));
        width              = std::max(1, static_cast<int>(std::floor(width * scale)));
    }
    const int aligned_h = round_even(static_cast<double>(height) / kFactor) * kFactor;
    const int aligned_w = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const std::uint64_t area =
        checked_mul(std::max(aligned_h, 0), std::max(aligned_w, 0), "image area");
    if (area > options.image_max_pixels) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "image exceeds the native Vision geometry and oversized_image is "
                             "set to 'error'");
    }
}

VisionItem inspect_video_item(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                              const media::decode::Policy& policy) {
    const media::decode::VideoFit fit    = video_fit(options, nullptr);
    const media::decode::VideoInfo video = media::decode::inspect_video(
        bytes, policy, options.video_fps, options.video_min_frames, options.video_max_frames, &fit);
    const Size size = smart_resize_video(video.sampled_frames, video.height, video.width,
                                         options.video_min_pixels, options.video_max_pixels, options.max_item_tokens);
    const int gt    = (video.sampled_frames + kTemporal - 1) / kTemporal;
    VisionItem item;
    item.modality   = Modality::Video;
    item.grid       = {gt, size.h / kPatch, size.w / kPatch};
    item.source     = {video.width, video.height};
    item.timestamps = video_timestamps(video.timestamps, gt);
    return item;
}

void append_repeated(std::string& out, std::string_view value, std::uint64_t count) {
    if (count > (std::numeric_limits<std::size_t>::max() - out.size()) / value.size()) {
        throw std::invalid_argument("vision placeholder expansion is too large");
    }
    for (std::uint64_t i = 0; i < count; ++i) { out += value; }
}

void append_media_token_run(std::string& out, std::string_view pad, std::uint64_t count,
                            Modality modality, std::size_t item_index, std::size_t frame_index,
                            std::vector<MediaTokenRunByteSpec>& runs) {
    const std::size_t begin = out.size();
    append_repeated(out, pad, count);
    runs.push_back(MediaTokenRunByteSpec{
        .bytes       = text::ByteSpan{begin, out.size()},
        .modality    = modality,
        .item_index  = item_index,
        .frame_index = frame_index,
    });
}

void append_placeholder(std::string& out, const VisionItem& item, std::size_t item_index,
                        std::vector<MediaTokenRunByteSpec>& runs) {
    const std::uint64_t frame_tokens =
        static_cast<std::uint64_t>(item.grid.h / kMerge) * (item.grid.w / kMerge);
    if (item.modality == Modality::Image) {
        append_media_token_run(out, kImagePad, frame_tokens, Modality::Image, item_index, 0, runs);
        return;
    }
    if (item.timestamps.size() != static_cast<std::size_t>(item.grid.t)) {
        throw std::logic_error("video timestamp count does not match grid");
    }
    for (std::size_t frame = 0; frame < item.timestamps.size(); ++frame) {
        std::ostringstream time;
        time.imbue(std::locale::classic()); // a protocol literal: never the host's decimal separator (DR-093)
        time << '<' << std::fixed << std::setprecision(1) << item.timestamps[frame] << " seconds>";
        out += time.str();
        out += kVisionStart;
        append_media_token_run(out, kVideoPad, frame_tokens, Modality::Video, item_index, frame,
                               runs);
        out += kVisionEnd;
    }
}

struct PlaceholderExpansion {
    std::size_t source_begin = 0;
    std::size_t source_end   = 0;
    std::size_t rendered_end = 0;
};

std::size_t map_expanded_boundary(std::size_t boundary, std::size_t source_size,
                                  std::span<const PlaceholderExpansion> expansions,
                                  std::string_view kind) {
    if (boundary > source_size) {
        throw std::logic_error(std::string(kind) + " byte offset exceeds rendered chat");
    }
    const auto first_incomplete =
        std::upper_bound(expansions.begin(), expansions.end(), boundary,
                         [](std::size_t value, const PlaceholderExpansion& expansion) {
                             return value < expansion.source_end;
                         });
    if (first_incomplete != expansions.end() && first_incomplete->source_begin < boundary) {
        throw std::logic_error(std::string(kind) + " intersects a media placeholder");
    }
    if (first_incomplete == expansions.begin()) { return boundary; }
    const PlaceholderExpansion& completed = *std::prev(first_incomplete);
    return completed.rendered_end + boundary - completed.source_end;
}

RenderedChat expand_placeholders(RenderedChat rendered, const std::vector<VisionItem>& items,
                                 bool video_keeps_wrapper) {
    if (!rendered.media_token_runs.empty()) {
        throw std::logic_error("rendered chat media placeholders were already expanded");
    }
    if (rendered.media_placeholders.size() != items.size()) {
        throw std::invalid_argument("chat media count does not match rendered placeholders");
    }
    std::string source = std::move(rendered.text);
    std::string expanded;
    expanded.reserve(source.size());
    std::vector<PlaceholderExpansion> expansions;
    expansions.reserve(items.size());
    std::size_t source_cursor = 0;
    for (std::size_t index = 0; index < items.size(); ++index) {
        const VisionItem& item                     = items[index];
        const MediaPlaceholderByteSpec placeholder = rendered.media_placeholders[index];
        if (placeholder.item_index != index || placeholder.modality != item.modality) {
            throw std::invalid_argument("chat media order does not match rendered placeholders");
        }
        const std::string_view needle = item.modality == Modality::Image ? kImagePad : kVideoPad;
        if (placeholder.bytes.begin < source_cursor || placeholder.bytes.end > source.size() ||
            placeholder.bytes.end - placeholder.bytes.begin != needle.size() ||
            source.compare(placeholder.bytes.begin, needle.size(), needle) != 0) {
            throw std::logic_error("rendered media placeholder metadata does not match its text");
        }
        // An image's pad is replaced by its pads. A video's per-frame groups replace the template's whole
        // <|vision_start|><|video_pad|><|vision_end|>, each group carrying its own pair, as the Qwen3.5 family's
        // reference processor (Qwen3VLProcessor) expands it; replacing the pad alone would leave an outer pair (two
        // more tokens a video, and every position after them moved). Qwen4's processor (Qwen4VLProcessor) splices the
        // pad alone and keeps that pair (video_keeps_wrapper). The layout guarantees the wrapper (prompt_layout.cpp).
        std::size_t replace_begin = placeholder.bytes.begin;
        std::size_t replace_end   = placeholder.bytes.end;
        if (item.modality == Modality::Video && !video_keeps_wrapper) {
            if (replace_begin < source_cursor + kVisionStart.size() ||
                source.compare(replace_begin - kVisionStart.size(), kVisionStart.size(), kVisionStart) != 0 ||
                source.compare(replace_end, kVisionEnd.size(), kVisionEnd) != 0) {
                throw std::logic_error("rendered video placeholder lacks its vision wrapper");
            }
            replace_begin -= kVisionStart.size();
            replace_end += kVisionEnd.size();
        }
        expanded.append(source, source_cursor, replace_begin - source_cursor);
        append_placeholder(expanded, item, index, rendered.media_token_runs);
        expansions.push_back(PlaceholderExpansion{.source_begin = replace_begin,
                                                  .source_end   = replace_end,
                                                  .rendered_end = expanded.size()});
        source_cursor = replace_end;
    }
    expanded.append(source, source_cursor, source.size() - source_cursor);

    const auto map_boundary = [&](std::size_t boundary, std::string_view kind) {
        return map_expanded_boundary(boundary, source.size(), expansions, kind);
    };
    // A literal span edge inside a replaced video wrapper (a template that writes its pieces apart) moves to the
    // wrapper's edge, so the span covers the whole expansion, which the template's markers alone produce.
    const auto outside_expansion = [&](std::size_t boundary, bool begin) {
        for (const PlaceholderExpansion& expansion : expansions) {
            if (expansion.source_begin < boundary && boundary < expansion.source_end) {
                return begin ? expansion.source_begin : expansion.source_end;
            }
        }
        return boundary;
    };
    for (auto& span : rendered.literal_spans) {
        span.begin = map_boundary(outside_expansion(span.begin, true), "literal span");
        span.end   = map_boundary(outside_expansion(span.end, false), "literal span");
    }
    if (rendered.rewrite_checkpoint) {
        rendered.rewrite_checkpoint->offset =
            map_boundary(rendered.rewrite_checkpoint->offset, "rewrite checkpoint");
        rendered.rewrite_checkpoint->recovery_offset =
            map_boundary(rendered.rewrite_checkpoint->recovery_offset, "input recovery");
    }
    for (std::size_t& boundary : rendered.rewrite_execution_boundaries) {
        boundary = map_boundary(boundary, "rewrite execution boundary");
    }
    for (std::optional<std::size_t>& boundary : rendered.message_boundaries) {
        if (boundary) { *boundary = map_boundary(*boundary, "message boundary"); }
    }
    for (std::optional<std::size_t>& boundary : rendered.cache_boundaries) {
        if (boundary) { *boundary = map_boundary(*boundary, "cache boundary"); }
    }
    for (std::size_t& start : rendered.reply_starts) { start = map_boundary(start, "reply start"); }
    rendered.media_placeholders.clear();
    rendered.text = std::move(expanded);
    return rendered;
}

void add_budget(PreprocessStats& stats, const VisionItem& item) {
    const std::uint64_t spatial =
        checked_mul(static_cast<std::uint64_t>(item.grid.h), item.grid.w, "vision spatial grid");
    const std::uint64_t patches =
        checked_mul(static_cast<std::uint64_t>(item.grid.t), spatial, "vision raw patches");
    stats.raw_patches += patches;
    stats.vision_tokens += patches / (kMerge * kMerge);
    stats.attention_pairs += checked_mul(static_cast<std::uint64_t>(item.grid.t),
                                         checked_mul(spatial, spatial, "vision attention pairs"),
                                         "vision attention pairs");
}

// The item's own limits, after its geometry is known and before its patches are allocated (inspection, preparation
// and a media-cache hit alike).
void enforce_media_item_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options) {
    if (stats.raw_patches > kMaximumVisionItemRawPatches) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "single media item raw patches exceed Vision execution capacity");
    }
    if (stats.vision_tokens > kMaximumVisionItemTokens) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "single media item tokens exceed Vision execution capacity");
    }
    if (stats.vision_tokens > options.max_item_tokens) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "single media item takes " + std::to_string(stats.vision_tokens) +
                                 " vision tokens, over the item limit of " + std::to_string(options.max_item_tokens));
    }
}

// The prompt's images and videos together over the budget: a context overflow of the vision budget
// (ContextLengthDetails::vision), which agent clients recover from by compacting, unlike one item
// over Vision execution capacity (enforce_media_item_resource_limits). The check runs as items are
// added, so the prompt has at least the counted tokens (more than one fewer); raw patches count in
// vision tokens.
void enforce_media_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options) {
    constexpr std::uint64_t kPatchesPerToken = kMerge * kMerge;
    const auto overflow = [](std::uint64_t counted, std::uint64_t allowed) {
        throw ProcessorError(ContextLengthDetails{.prompt_tokens = counted - 1,
                                                  .max_context   = static_cast<std::uint32_t>(allowed),
                                                  .exact         = false,
                                                  .vision        = true});
    };
    if (stats.raw_patches > options.max_raw_patches) {
        overflow((stats.raw_patches + kPatchesPerToken - 1) / kPatchesPerToken,
                 options.max_raw_patches / kPatchesPerToken);
    }
    if (stats.vision_tokens > options.max_vision_tokens) { overflow(stats.vision_tokens, options.max_vision_tokens); }
}

void assign_positions(ProcessedInput& output,
                      std::span<const EncodedChat::MediaTokenRun> media_runs) {
    const std::size_t length = output.input_ids.size();
    output.positions.assign(length * 3, 0);
    output.token_types.assign(length, 0);
    auto set = [&](int axis, std::size_t index, std::int32_t value) {
        output.positions[static_cast<std::size_t>(axis) * length + index] = value;
    };
    std::vector<std::size_t> next_frame(output.vision_items.size(), 0);
    std::int32_t current   = 0;
    std::int32_t maximum   = 0;
    std::size_t cursor     = 0;
    const auto assign_text = [&](std::size_t begin, std::size_t end) {
        for (std::size_t index = begin; index < end; ++index) {
            const std::int32_t position = current + static_cast<std::int32_t>(index - begin);
            for (int axis = 0; axis < 3; ++axis) { set(axis, index, position); }
            maximum = std::max(maximum, position);
        }
        current += static_cast<std::int32_t>(end - begin);
    };

    for (const EncodedChat::MediaTokenRun& run : media_runs) {
        if (run.tokens.begin < cursor || run.tokens.begin > length || run.tokens.count == 0 ||
            run.tokens.count > length - run.tokens.begin) {
            throw std::logic_error("encoded media token runs are not ordered disjoint spans");
        }
        assign_text(cursor, run.tokens.begin);
        if (run.item_index >= output.vision_items.size()) {
            throw std::logic_error("encoded media token run references no Vision item");
        }
        VisionItem& item = output.vision_items[run.item_index];
        if (item.modality != run.modality || run.frame_index != next_frame[run.item_index]) {
            throw std::logic_error("encoded media token run identity is inconsistent");
        }
        const std::size_t expected_frames = item.modality == Modality::Image ? 1 : item.grid.t;
        if (run.frame_index >= expected_frames) {
            throw std::logic_error("encoded media token run exceeds its temporal grid");
        }
        ++next_frame[run.item_index];

        const int gh               = item.grid.h / kMerge;
        const int gw               = item.grid.w / kMerge;
        const std::size_t expected = static_cast<std::size_t>(gh) * gw;
        if (run.tokens.count != expected) {
            throw std::invalid_argument("vision placeholder run does not match media grid");
        }
        item.token_spans.push_back(run.tokens);
        const std::size_t end = run.tokens.begin + run.tokens.count;
        std::fill(output.token_types.begin() + static_cast<std::ptrdiff_t>(run.tokens.begin),
                  output.token_types.begin() + static_cast<std::ptrdiff_t>(end),
                  static_cast<std::uint8_t>(run.modality));
        std::size_t index = run.tokens.begin;
        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x, ++index) {
                set(0, index, current);
                set(1, index, current + y);
                set(2, index, current + x);
                maximum = std::max({maximum, current, current + y, current + x});
            }
        }
        current += std::max(gh, gw);
        cursor = end;
    }
    assign_text(cursor, length);

    for (std::size_t index = 0; index < output.vision_items.size(); ++index) {
        const VisionItem& item     = output.vision_items[index];
        const std::size_t expected = item.modality == Modality::Image ? 1 : item.grid.t;
        if (next_frame[index] != expected || item.token_spans.size() != expected) {
            throw std::invalid_argument("media grid count does not match placeholder runs");
        }
    }
    output.rope_delta = maximum + 1 - static_cast<std::int32_t>(length);
}

int media_token_id(const text::Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() != 1) {
        throw std::invalid_argument("Vision placeholder must encode to one tokenizer token: " +
                                    std::string(text));
    }
    return ids.front();
}

} // namespace

std::vector<std::int32_t> equal_groups(std::span<const std::uint16_t> words, std::span<const std::uint64_t> keys) {
    std::vector<std::int32_t> first(keys.size());
    if (keys.empty() || words.size() % keys.size() != 0) { throw std::invalid_argument("video groups of different sizes"); }
    const std::size_t group = words.size() / keys.size();
    std::unordered_multimap<std::uint64_t, std::int32_t> distinct;
    for (std::size_t g = 0; g < keys.size(); ++g) {
        const auto [begin, end] = distinct.equal_range(keys[g]);
        const auto same = std::find_if(begin, end, [&](const auto& other) {
            return std::memcmp(words.data() + static_cast<std::size_t>(other.second) * group, words.data() + g * group, group * sizeof(std::uint16_t)) == 0;
        });
        first[g] = same != end ? same->second : static_cast<std::int32_t>(g);
        if (same == end) { distinct.emplace(keys[g], first[g]); }
    }
    if (distinct.size() == keys.size()) { first.clear(); }
    return first;
}

std::pair<int, int> video_resize_target(int frames, int height, int width, std::uint64_t min_pixels,
                                        std::uint64_t max_pixels, std::uint64_t max_tokens) {
    const Size size = smart_resize_video(frames, height, width, min_pixels, max_pixels, max_tokens);
    return {size.h, size.w};
}

std::uint64_t image_vision_tokens(int height, int width, const ProcessorOptions& options, std::uint32_t max_long_side) {
    const Size size = image_canvas(height, width, options, max_long_side);
    return static_cast<std::uint64_t>(size.h / kFactor) * static_cast<std::uint64_t>(size.w / kFactor);
}

std::uint64_t merged_token_image_pixels() {
    return static_cast<std::uint64_t>(kFactor) * kFactor;
}

std::uint32_t merged_token_image_edge() { return static_cast<std::uint32_t>(kFactor); }

std::uint64_t merged_token_video_pixels() {
    return static_cast<std::uint64_t>(kTemporal) * kFactor * kFactor;
}

std::string PreprocessStats::summary() const {
    std::ostringstream out;
    out << "media=" << media_items << " media_bytes=" << media_bytes << " patches=" << raw_patches
        << " vision_tokens=" << vision_tokens << " attention_pairs=" << attention_pairs
        << " prompt_tokens=" << prompt_tokens << " patch_bytes=" << patch_bytes;
    return out.str();
}

std::span<const std::int32_t> ProcessedInput::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != input_ids.size() * 3) {
        throw std::out_of_range("invalid processed position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * input_ids.size(), input_ids.size());
}

std::size_t count_rendered_chat(const text::Tokenizer& tokenizer, const RenderedChat& rendered, std::size_t maximum_tokens) {
    if (!rendered.media_placeholders.empty()) { throw std::logic_error("rendered chat contains unexpanded media placeholders"); }
    return tokenizer.encode_with_boundaries(rendered.text, {}, text::EncodeOptions{.max_tokens = maximum_tokens}, rendered.literal_spans)
        .input_ids.size();
}

EncodedChat encode_rendered_chat(const text::Tokenizer& tokenizer, const RenderedChat& rendered,
                                 std::size_t maximum_tokens) {
    if (!rendered.media_placeholders.empty()) {
        throw std::logic_error("rendered chat contains unexpanded media placeholders");
    }
    EncodedChat encoded;
    std::vector<std::size_t> byte_boundaries;
    byte_boundaries.reserve((rendered.rewrite_checkpoint ? 2U : 0U) +
                            rendered.rewrite_execution_boundaries.size() +
                            rendered.message_boundaries.size() + rendered.cache_boundaries.size() +
                            rendered.media_token_runs.size() * 2U + rendered.reply_starts.size());
    if (rendered.rewrite_checkpoint) {
        byte_boundaries.push_back(rendered.rewrite_checkpoint->offset);
        byte_boundaries.push_back(rendered.rewrite_checkpoint->recovery_offset);
    }
    byte_boundaries.insert(byte_boundaries.end(), rendered.rewrite_execution_boundaries.begin(),
                           rendered.rewrite_execution_boundaries.end());
    for (const std::optional<std::size_t> boundary : rendered.message_boundaries) {
        if (boundary) { byte_boundaries.push_back(*boundary); }
    }
    for (const std::optional<std::size_t> boundary : rendered.cache_boundaries) {
        if (boundary) { byte_boundaries.push_back(*boundary); }
    }
    for (const MediaTokenRunByteSpec& run : rendered.media_token_runs) {
        byte_boundaries.push_back(run.bytes.begin);
        byte_boundaries.push_back(run.bytes.end);
    }
    byte_boundaries.insert(byte_boundaries.end(), rendered.reply_starts.begin(), rendered.reply_starts.end());

    text::BoundaryEncodedText tokenized = tokenizer.encode_with_boundaries(
        rendered.text, byte_boundaries, text::EncodeOptions{.max_tokens = maximum_tokens},
        rendered.literal_spans);
    encoded.input_ids = std::move(tokenized.input_ids);
    if (encoded.input_ids.size() == maximum_tokens) { return encoded; }
    std::size_t boundary_index = 0;
    const auto to_frontier     = [](std::size_t frontier, std::string_view kind) {
        if (frontier > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error(std::string(kind) + " token frontier exceeds uint32");
        }
        return static_cast<std::uint32_t>(frontier);
    };
    if (rendered.rewrite_checkpoint) {
        const text::TokenBoundaryResult& boundary = tokenized.boundaries.at(boundary_index++);
        const text::TokenBoundaryResult& recovery = tokenized.boundaries.at(boundary_index++);
        if (boundary.exact_frontier && *boundary.exact_frontier > 0) {
            const auto frontier = to_frontier(*boundary.exact_frontier, "rewrite checkpoint");
            encoded.rewrite_checkpoint = RewriteCheckpointSpec{
                .kind              = rendered.rewrite_checkpoint->kind,
                .frontier          = frontier,
                .recovery_frontier = recovery.exact_frontier && *recovery.exact_frontier > 0 &&
                                             *recovery.exact_frontier <= frontier
                                         ? to_frontier(*recovery.exact_frontier, "input recovery")
                                         : frontier};
        }
    }
    encoded.rewrite_execution_frontiers.reserve(rendered.rewrite_execution_boundaries.size());
    for (std::size_t remaining = rendered.rewrite_execution_boundaries.size(); remaining != 0;
         --remaining) {
        const text::TokenBoundaryResult& result = tokenized.boundaries.at(boundary_index++);
        const std::optional<std::uint32_t> frontier =
            result.exact_frontier ? std::optional<std::uint32_t>(to_frontier(
                                        *result.exact_frontier, "rewrite execution boundary"))
                                  : std::nullopt;
        if (frontier && *frontier != 0 &&
            (encoded.rewrite_execution_frontiers.empty() ||
             encoded.rewrite_execution_frontiers.back() != *frontier)) {
            encoded.rewrite_execution_frontiers.push_back(*frontier);
        }
    }
    encoded.message_boundaries.resize(rendered.message_boundaries.size());
    for (std::size_t index = 0; index < rendered.message_boundaries.size(); ++index) {
        if (rendered.message_boundaries[index]) {
            const text::TokenBoundaryResult& boundary = tokenized.boundaries.at(boundary_index++);
            if (boundary.exact_frontier) {
                encoded.message_boundaries[index] =
                    to_frontier(*boundary.exact_frontier, "message boundary");
            }
        }
    }
    encoded.cache_boundaries.resize(rendered.cache_boundaries.size());
    for (std::size_t index = 0; index < rendered.cache_boundaries.size(); ++index) {
        if (rendered.cache_boundaries[index]) {
            const text::TokenBoundaryResult& boundary = tokenized.boundaries.at(boundary_index++);
            if (boundary.exact_frontier)
                encoded.cache_boundaries[index] =
                    to_frontier(*boundary.exact_frontier, "cache boundary");
        }
    }
    encoded.media_token_runs.reserve(rendered.media_token_runs.size());
    for (const MediaTokenRunByteSpec& run : rendered.media_token_runs) {
        const text::TokenBoundaryResult& begin = tokenized.boundaries.at(boundary_index++);
        const text::TokenBoundaryResult& end   = tokenized.boundaries.at(boundary_index++);
        if (!begin.exact_frontier || !end.exact_frontier ||
            *begin.exact_frontier >= *end.exact_frontier) {
            throw std::logic_error("media token run is not an exact nonempty token span");
        }
        const std::size_t token_begin = *begin.exact_frontier;
        const std::size_t token_end   = *end.exact_frontier;
        const int expected_token =
            media_token_id(tokenizer, run.modality == Modality::Image ? kImagePad : kVideoPad);
        if (!std::all_of(encoded.input_ids.begin() + static_cast<std::ptrdiff_t>(token_begin),
                         encoded.input_ids.begin() + static_cast<std::ptrdiff_t>(token_end),
                         [expected_token](int token) { return token == expected_token; })) {
            throw std::logic_error("media token run contains a non-media token");
        }
        encoded.media_token_runs.push_back(EncodedChat::MediaTokenRun{
            .tokens      = TokenSpan{.begin = token_begin, .count = token_end - token_begin},
            .modality    = run.modality,
            .item_index  = run.item_index,
            .frame_index = run.frame_index,
        });
    }
    // One entry a reply. A reply whose first bytes merge with its opener's last (an empty reasoning) has no
    // token boundary at its start: its frontier is the first one past it, which only a history that holds that
    // rendering reaches, so a resume below it never proves the reply came back as generated.
    encoded.reply_frontiers.reserve(rendered.reply_starts.size());
    for (std::size_t remaining = rendered.reply_starts.size(); remaining != 0; --remaining) {
        const text::TokenBoundaryResult& result = tokenized.boundaries.at(boundary_index++);
        const std::size_t frontier = result.exact_frontier ? *result.exact_frontier : result.stable_frontier + 1U;
        encoded.reply_frontiers.push_back(to_frontier(frontier, "reply frontier"));
    }
    if (boundary_index != tokenized.boundaries.size()) {
        throw std::logic_error("rendered token boundary result count changed during encoding");
    }
    return encoded;
}

Processor::Processor(const text::Tokenizer& tokenizer, const CompiledChatTemplate& chat_template,
                     ProcessorOptions options, std::shared_ptr<MediaPreprocessCache> media_cache)
    : tokenizer_(tokenizer), chat_template_(chat_template), options_(std::move(options)),
      media_cache_(std::move(media_cache)) {
    if (options_.max_encoded_media_bytes == 0 || options_.max_decoded_pixels == 0 ||
        options_.max_decoded_video_pixels == 0 || options_.max_raw_patches == 0 ||
        options_.max_vision_tokens == 0 || options_.image_min_pixels == 0 ||
        options_.image_max_pixels < options_.image_min_pixels || options_.video_min_pixels == 0 ||
        options_.video_max_pixels < options_.video_min_pixels || !(options_.video_fps > 0.0) ||
        options_.video_min_frames <= 0 || options_.video_max_frames < options_.video_min_frames ||
        options_.max_video_source_frames < options_.video_max_frames ||
        !(options_.max_video_duration_seconds > 0.0)) {
        throw std::invalid_argument("processor budgets must be positive");
    }
    if (!media_cache_) { throw std::invalid_argument("processor media cache must not be null"); }
    (void)media_token_id(tokenizer_, kImagePad);
    (void)media_token_id(tokenizer_, kVideoPad);
}

std::size_t Processor::count_tokens(std::vector<ChatMessage> messages,
                                    ChatRenderOptions render_options,
                                    const PreparationControl& control) const {
    check_preparation_control(control);
    const std::vector<ChatPart*> parts = media_parts(messages);
    (void)validate_media_inputs(parts, options_);
    RenderedChat rendered = chat_template_.render(messages, std::move(render_options), control);
    MediaPreparationPermit request_permit = media_cache_->acquire_request(control);
    const media::decode::Policy policy{
        .max_bytes                  = options_.max_encoded_media_bytes,
        .max_decoded_pixels         = options_.max_decoded_pixels,
        .max_decoded_video_pixels   = options_.max_decoded_video_pixels,
        .max_video_source_frames    = options_.max_video_source_frames,
        .max_video_duration_seconds = options_.max_video_duration_seconds,
        .checkpoint                 = [&control] { check_preparation_control(control); },
    };
    std::vector<VisionItem> items;
    items.reserve(parts.size());
    PreprocessStats stats;
    try {
        for (const ChatPart* part : parts) {
            check_preparation_control(control);
            enforce_image_resize_policy(*part, options_, policy);
            VisionItem item = part->kind == ChatPartKind::Image
                                  ? inspect_image_item(part->media.bytes,
                                                       part->media.image_max_long_side, options_,
                                                       policy)
                                  : inspect_video_item(part->media.bytes, options_, policy);
            PreprocessStats item_stats;
            add_budget(item_stats, item);
            enforce_media_item_resource_limits(item_stats, options_);
            add_budget(stats, item);
            enforce_media_resource_limits(stats, options_);
            items.push_back(std::move(item));
        }
    } catch (const media::decode::Error& error) { throw_decode_error(error); }
    rendered                = expand_placeholders(std::move(rendered), items, options_.video_keeps_wrapper);
    const std::size_t count = count_rendered_chat(tokenizer_, rendered);
    check_preparation_control(control, "tokenization");
    return count;
}

ProcessedInput Processor::process(std::vector<ChatMessage> messages,
                                  ChatRenderOptions render_options,
                                  const PreparationControl& control,
                                  std::size_t maximum_prompt_tokens) const {
    check_preparation_control(control);
    const std::vector<ChatPart*> parts = media_parts(messages);
    const std::size_t media_bytes      = validate_media_inputs(parts, options_);
    RenderedChat rendered = chat_template_.render(messages, std::move(render_options), control);
    const std::size_t encode_limit =
        maximum_prompt_tokens == std::numeric_limits<std::size_t>::max()
            ? maximum_prompt_tokens
            : maximum_prompt_tokens + 1U;
    double preliminary_tokenize_seconds = 0.0;
    if (maximum_prompt_tokens != std::numeric_limits<std::size_t>::max()) {
        const auto preliminary_started = Clock::now();
        const std::size_t preliminary_tokens =
            tokenizer_
                .encode_with_boundaries(rendered.text, {},
                                        text::EncodeOptions{.max_tokens = encode_limit},
                                        rendered.literal_spans)
                .input_ids.size();
        preliminary_tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - preliminary_started).count();
        check_preparation_control(control, "tokenization");
        if (preliminary_tokens > maximum_prompt_tokens) {
            const std::size_t counted =
                tokenizer_
                    .encode_with_boundaries(
                        rendered.text, {},
                        text::EncodeOptions{.max_tokens = context_recount_limit(maximum_prompt_tokens)},
                        rendered.literal_spans)
                    .input_ids.size();
            check_preparation_control(control, "tokenization"); // a deadline reached during the recount wins
            throw ProcessorError(context_length_details(counted, maximum_prompt_tokens));
        }
    }
    MediaPreparationPermit request_permit = media_cache_->acquire_request(control);
    std::atomic<bool> stop_preparation{false};
    const PreparationControl worker_control{
        .deadline     = control.deadline,
        .cancellation = CancellationView(
            [&stop_preparation] { return stop_preparation.load(std::memory_order_relaxed); }),
    };
    const media::decode::Policy policy{
        .max_bytes                  = options_.max_encoded_media_bytes,
        .max_decoded_pixels         = options_.max_decoded_pixels,
        .max_decoded_video_pixels   = options_.max_decoded_video_pixels,
        .max_video_source_frames    = options_.max_video_source_frames,
        .max_video_duration_seconds = options_.max_video_duration_seconds,
        .checkpoint = [&worker_control] { check_preparation_control(worker_control); },
    };
    try {
        // The synchronous probe answers to the caller's own control; the worker-local stop flag is only for owned workers (DR-508).
        media::decode::Policy caller_policy = policy;
        caller_policy.checkpoint            = [&control] { check_preparation_control(control); };
        for (const ChatPart* part : parts) { enforce_image_resize_policy(*part, options_, caller_policy); }
    } catch (const media::decode::Error& error) { throw_decode_error(error); }
    ProcessedInput output;
    std::vector<VisionItem> items;
    items.reserve(parts.size());
    output.media_payloads.reserve(parts.size());
    PreprocessStats stats;
    stats.media_items      = parts.size();
    stats.media_bytes      = media_bytes;
    stats.tokenize_seconds = preliminary_tokenize_seconds;

    std::vector<PendingMedia> pending_items;
    pending_items.reserve(parts.size());
    // Each pending item's source, to prepare it again when the flight it waited on was abandoned.
    struct MediaSource {
        ChatPart* part = nullptr;
        ChatPartKind kind{};
        MediaCacheKey key;
    };
    std::vector<MediaSource> sources;
    sources.reserve(parts.size());
    ConcurrentMediaBudget request_budget(options_);
    // Every flight this request produced closes over its stack (policy, budget, worker control) and reads `parts`'
    // media bytes: on every exit, a throw anywhere below included, those builds finish before this frame goes. A
    // single-flight waiter's flight is another request's, and this request leaves it running (RX-28). Declared after
    // what the builders reference, so it is destroyed first.
    struct OwnedFlights {
        const MediaPreprocessCache& cache;
        std::atomic<bool>& stop;
        const std::vector<PendingMedia>& pending;
        ~OwnedFlights() {
            stop.store(true, std::memory_order_relaxed);
            for (const PendingMedia& item : pending) { cache.settle(item); }
        }
    } owned_flights{*media_cache_, stop_preparation, pending_items};
    std::exception_ptr preparation_error;
    // The builder closes over this request's stack (its policy, budget and worker control): every flight it starts is
    // awaited below before this function returns, on every path.
    const auto builder_for = [this, &policy, &request_budget, &worker_control](const MediaSource& source) {
        return [this, part = source.part, kind = source.kind, digest = source.key.digest, &policy, &request_budget,
                &worker_control]() {
            Prepared built = kind == ChatPartKind::Image
                                 ? prepare_image(part->media.bytes, part->media.image_max_long_side, options_, policy,
                                                 *media_cache_, request_budget, worker_control)
                                 : prepare_video(part->media.bytes, options_, policy, *media_cache_, request_budget,
                                                 worker_control);
            built.item.content_digest = digest;
            return PreparedMedia{std::move(built.item), std::move(built.payload)};
        };
    };
    const auto media_phase_started = Clock::now();
    // Per item: its geometry is in request_budget (a hit's at once, a build's by its builder, any other once it lands).
    std::vector<bool> claimed;
    claimed.reserve(parts.size()); // never fails beside pending_items' push
    std::vector<Sha256Digest> digests; // of the parts' bytes
    try {
        std::vector<std::span<const std::uint8_t>> bytes;
        for (const ChatPart* part : parts) { bytes.emplace_back(part->media.bytes); }
        digests = sha256_each(bytes, [&control] { check_preparation_control(control); });
    } catch (...) {
        preparation_error = std::current_exception();
        stop_preparation.store(true, std::memory_order_relaxed);
    }
    for (std::size_t at = 0; at < parts.size() && !preparation_error; ++at) {
        ChatPart* const part = parts[at];
        try {
            check_preparation_control(control);
            const auto digest       = media_digest(*part, digests[at]);
            const ChatPartKind kind = part->kind;
            const MediaSource source{
                .part = part,
                .kind = kind,
                .key  = MediaCacheKey{.digest   = digest,
                                      .modality = kind == ChatPartKind::Image ? Modality::Image : Modality::Video},
            };
            pending_items.push_back(media_cache_->begin_prepare(source.key, worker_control, builder_for(source)));
            sources.push_back(source);
            // A hit's payload is held by this request from here on, so it counts against the request's budget before
            // any miss allocates (RX-975): a miss could otherwise wait for live bytes its own request's hits hold.
            claimed.push_back(false);
            if (const PendingMedia& added = pending_items.back();
                added.disposition == MediaCacheDisposition::Hit && added.ready.payload) {
                request_budget.claim(added.ready.item);
                claimed.back() = true;
            }
        } catch (...) {
            preparation_error = std::current_exception();
            stop_preparation.store(true, std::memory_order_relaxed);
            break;
        }
    }
    MediaCacheRequestStats cache_stats;
    std::size_t patch_cursor = 0;
    for (std::size_t index = 0; index < pending_items.size(); ++index) {
        // A failed request waits for nothing more here: its own flights are settled below, before `parts`' bytes go.
        if (preparation_error) { break; }
        PendingMedia& pending = pending_items[index];
        PreparedMedia media;
        try {
            for (;;) {
                try {
                    media = media_cache_->await(pending, control, cache_stats);
                    break;
                } catch (const MediaFlightAbandoned&) {
                    // Another request's flight failed for that request's own reasons: prepare it under this one's,
                    // in place, so this request now owns the new flight and its drain waits for it.
                    pending = media_cache_->begin_prepare(sources[index].key, worker_control,
                                                          builder_for(sources[index]));
                }
            }
            // Another request's build (a single-flight wait), or a hit found after an abandoned flight: held by this
            // request from here on, so counted before later items wait for live bytes.
            if (!claimed[index] && pending.disposition != MediaCacheDisposition::Producer && media.payload) {
                request_budget.claim(media.item);
            }
            claimed[index] = true;
        } catch (...) {
            preparation_error = std::current_exception();
            stop_preparation.store(true, std::memory_order_relaxed);
            continue;
        }
        if (!media.payload || media.payload->patch_count() == 0) {
            preparation_error = std::make_exception_ptr(
                std::logic_error("preprocessed patch buffer is not row aligned"));
            stop_preparation.store(true, std::memory_order_relaxed);
            continue;
        }
        VisionItem item  = std::move(media.item);
        item.patch_begin = patch_cursor;
        item.patch_count = media.payload->patch_count();
        patch_cursor += item.patch_count;
        try {
            PreprocessStats item_stats;
            add_budget(item_stats, item);
            enforce_media_item_resource_limits(item_stats, options_);
            add_budget(stats, item);
            enforce_media_resource_limits(stats, options_);
        } catch (...) {
            preparation_error = std::current_exception();
            stop_preparation.store(true, std::memory_order_relaxed);
            continue;
        }
        stats.patch_bytes += media.payload->data().bytes();
        items.push_back(std::move(item));
        output.media_payloads.push_back(std::move(media.payload));
    }
    // This request's own builds read `parts`' bytes: they finish (a failed request stopped them) before those go.
    for (const PendingMedia& pending : pending_items) { media_cache_->settle(pending); }
    for (ChatPart* part : parts) { std::vector<std::uint8_t>().swap(part->media.bytes); }
    if (preparation_error) {
        try {
            std::rethrow_exception(preparation_error);
        } catch (const media::decode::Error& error) { throw_decode_error(error); }
    }
    if (patch_cursor != stats.raw_patches || output.media_payloads.size() != items.size()) {
        throw std::logic_error("preprocessed patch count does not match processor budget");
    }
    const double media_preprocess_seconds =
        std::chrono::duration<double>(Clock::now() - media_phase_started).count();
    request_permit.reset();

    check_preparation_control(control);
    rendered                    = expand_placeholders(std::move(rendered), items, options_.video_keeps_wrapper);
    const auto tokenize_started = Clock::now();
    EncodedChat encoded         = encode_rendered_chat(tokenizer_, rendered, encode_limit);
    stats.tokenize_seconds +=
        std::chrono::duration<double>(Clock::now() - tokenize_started).count();
    check_preparation_control(control, "tokenization");
    if (encoded.input_ids.size() > maximum_prompt_tokens) {
        const std::size_t counted =
            encode_rendered_chat(tokenizer_, rendered, context_recount_limit(maximum_prompt_tokens))
                .input_ids.size();
        check_preparation_control(control, "tokenization"); // a deadline reached during the recount wins
        throw ProcessorError(context_length_details(counted, maximum_prompt_tokens));
    }
    output.starts_in_reasoning        = rendered.starts_in_reasoning;
    output.continuation_content        = rendered.continuation_content;
    output.input_ids                   = std::move(encoded.input_ids);
    output.rewrite_checkpoint          = encoded.rewrite_checkpoint;
    output.rewrite_execution_frontiers = std::move(encoded.rewrite_execution_frontiers);
    output.message_boundaries          = std::move(encoded.message_boundaries);
    output.cache_boundaries            = std::move(encoded.cache_boundaries);
    output.reply_frontiers             = std::move(encoded.reply_frontiers);
    stats.prompt_tokens                = output.input_ids.size();
    enforce_media_resource_limits(stats, options_);

    stats.media_cache_hits              = cache_stats.hits;
    stats.media_cache_misses            = cache_stats.misses;
    stats.media_singleflight_waits      = cache_stats.singleflight_waits;
    stats.built_patch_bytes             = cache_stats.built_patch_bytes;
    stats.reused_patch_bytes            = cache_stats.reused_patch_bytes;
    stats.media_preprocess_seconds      = media_preprocess_seconds;
    stats.media_preprocess_work_seconds = cache_stats.build_seconds;
    output.vision_items                 = std::move(items);
    assign_positions(output, encoded.media_token_runs);
    check_preparation_control(control);
    output.stats = stats;
    return output;
}

} // namespace infernix::models::qwen3_5::frontend
