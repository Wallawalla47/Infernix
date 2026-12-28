#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::media::decode {

enum class ErrorKind {
    BudgetExceeded,
    InvalidInput,
};

class Error final : public std::runtime_error {
public:
    Error(ErrorKind kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    [[nodiscard]] ErrorKind kind() const noexcept { return kind_; }

private:
    ErrorKind kind_;
};

struct Policy {
    std::size_t max_bytes                  = 256ULL << 20;
    std::uint64_t max_decoded_pixels       = 64ULL * 1024ULL * 1024ULL;
    std::uint64_t max_decoded_video_pixels = 128ULL * 1024ULL * 1024ULL; // of a video's kept frames, each at the smaller of its own size and its VideoFit's
    int max_video_source_frames            = 100'000;
    double max_video_duration_seconds      = 600.0;
    // decode_image: also return the alpha plane of an image that carries transparency (an alpha channel, or PNG
    // tRNS), for a processor that composites it itself (Inkling 2's checkerboard). Without it alpha is dropped and
    // the colour samples stay as stored (Pillow's convert("RGB")).
    bool keep_alpha = false;
    std::function<void()> checkpoint;
};

struct Image {
    int width  = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb;
    // Policy::keep_alpha and a source with transparency: [height][width] alpha (255 opaque); otherwise empty.
    std::vector<std::uint8_t> alpha;
};

struct ImageInfo {
    int width  = 0;
    int height = 0;
};

struct Video {
    int width        = 0;
    int height       = 0;
    int total_frames = 0;
    double fps       = 0.0;
    double duration  = 0.0;
    std::vector<int> indices;
    // Presentation time in seconds of each sampled frame, counted from the first decoded frame (the stream's own
    // times, so a variable-rate clip's gaps are kept); index / fps where the container has no usable times.
    std::vector<double> timestamps;
    std::vector<Image> frames;
};

struct VideoInfo {
    int width          = 0;
    int height         = 0;
    int total_frames   = 0;
    int sampled_frames = 0;
    double fps         = 0.0;
    double duration    = 0.0;
    std::vector<int> indices;
    std::vector<double> timestamps;
};

// The size a processor gives a video's sampled frames: from how many are kept and the first one's displayed size. With one,
// each frame is resized as it is decoded, so a clip's length is bounded by the frames the caller keeps, not by their source
// size. A clip that ends before its planned frames is read again when the smaller number changes the size.
struct VideoFit {
    std::function<ImageInfo(int frames, const ImageInfo& first)> size;
    std::function<void(Image& frame, const ImageInfo& size)> resize; // the probe needs none
};

// Exact display geometry without RGB conversion; width and height are the displayed size: oriented by the stream's
// display matrix (rotation and reflection) and stretched by its sample aspect ratio. Image probing decodes the first displayed frame
// so codec crop and orientation match decode_image(). Video probing walks the selected frame
// sequence so frame-count, truncation, pixel-budget, crop, and sampling semantics match
// decode_video(), but it does not materialize RGB frames.
ImageInfo inspect_image(std::span<const std::uint8_t> bytes, const Policy& policy);
VideoInfo inspect_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                        double target_fps, int min_frames, int max_frames, const VideoFit* fit = nullptr);

Image decode_image(std::span<const std::uint8_t> bytes, const Policy& policy);

// A picture stored as tiles (HEIC from a phone, AVIF): where each goes on a canvas and which part of the canvas is shown.
struct TilePlacement {
    std::size_t tile = 0; // one tile may be placed many times
    int x            = 0; // of its top left corner on the canvas; it may reach past the right and bottom edges
    int y            = 0;
};
struct TileGrid {
    int canvas_width  = 0;
    int canvas_height = 0;
    int left          = 0; // the shown area
    int top           = 0;
    int width         = 0;
    int height        = 0;
    std::array<std::uint8_t, 3> background{}; // where no tile lies
    int orientation = 1;                      // EXIF 1-8, applied to the shown area
    std::vector<TilePlacement> places;
};
// The shown, oriented picture. Refuses (InvalidInput) a shown area or a tile's corner outside the canvas and a missing
// tile; holds the shown area, and the sum of the placed tiles' areas, to Policy::max_decoded_pixels (BudgetExceeded).
[[nodiscard]] Image join_tiles(const TileGrid& grid, std::span<const Image> tiles, const Policy& policy);
// Whether this build's FFmpeg gives a tile grid's layout (FFmpeg 8+), so that inspect_image and decode_image join it;
// without it they refuse such a picture. The tiles' codec needs a decoder too (AV1: libdav1d or libaom).
[[nodiscard]] bool tiled_pictures_supported() noexcept;

// The displayed size of a PNG or JPEG from its headers alone, nothing decoded or validated: inspect_image's for every
// image that one accepts. nullopt for another format or a header that gives no size.
[[nodiscard]] std::optional<ImageInfo> read_image_size(std::span<const std::uint8_t> bytes);
// The displayed size of a picture that is decoded next, or was before: from the headers where they give it, else as inspect_image
// finds it, which reads the whole picture. Damage behind the headers is the decoder's to refuse.
[[nodiscard]] ImageInfo size_before_decode(std::span<const std::uint8_t> bytes, const Policy& policy);

// Uncompressed RGB in Infernix's own container, for an image a caller renders itself (a PDF page): the 8 bytes
// "IFXRGB24", the width and the height (32-bit little-endian), then width * height * 3 bytes, row-major.
// inspect_image and decode_image read it as they read PNG or JPEG, without a codec.
inline constexpr std::size_t kRawRgbHeaderBytes = 16;
[[nodiscard]] std::vector<std::uint8_t> encode_raw_rgb(int width, int height, std::span<const std::uint8_t> rgb);
// Whether this build's FFmpeg decodes animated WebP (FFmpeg 8: libavcodec 62+). Without it inspect_image and
// decode_image refuse an animated WebP as InvalidInput with a message naming the version it needs.
[[nodiscard]] bool animated_webp_supported() noexcept;
namespace testing {
// The video packets given to a decoder since the program began.
[[nodiscard]] std::uint64_t video_packets_decoded() noexcept;
} // namespace testing

// With a fit the frames have its size; width and height stay the first frame's own. Of a video whose sampled frames lie far apart only
// what they need is decoded.
Video decode_video(std::span<const std::uint8_t> bytes, const Policy& policy, double target_fps,
                   int min_frames, int max_frames, const VideoFit* fit = nullptr);


// A model-specific ordinal picker. The decoder still owns size, duration, timestamp,
// frame count and pixel budget validation. A picker returns sorted, distinct valid
// ordinals; it can be called again if the source's count initially had to be estimated, or includes frames the
// container hides.
// Exact ordinal routes do not accept truncation that loses one of the selected frames.
using VideoFrameSelection = std::function<std::vector<int>(int total_frames, double nominal_fps)>;
Video decode_selected_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                            const VideoFrameSelection& select, int max_frames, const VideoFit* fit = nullptr);

enum class LibraryLogSeverity {
    Error,
    Warning,
    Info,
};

// One complete FFmpeg diagnostic line. `source` names the FFmpeg component that reported it, such
// as "swscaler" or "mjpeg", and is empty when none did; `message` carries no line break.
struct LibraryLogLine {
    LibraryLogSeverity severity = LibraryLogSeverity::Info;
    std::string_view source;
    std::string_view message;
};

using LibraryLogHandler = std::function<void(const LibraryLogLine& line)>;

// FFmpeg reports through one process-wide callback whose default writes straight to stderr, past
// whatever owns it. An installed handler receives instead each line that FFmpeg's own threshold
// admits (info and more severe), on the decoding thread; an empty handler restores FFmpeg's stderr
// output. Returns the handler it replaces, so a scoped owner can restore it.
LibraryLogHandler set_library_log_handler(LibraryLogHandler handler);

} // namespace infernix::media::decode
