#include "media/decode/decode.h"
#include "media/decode/jpeg_decode.h"
#include "media/decode/png_decode.h"
#include "media/decode/round_even.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

// A tile grid can be joined where libavformat gives its layout and its display matrix (lavf 61.9, first released in FFmpeg 8.0).
#define INFERNIX_MEDIA_TILE_GRID (LIBAVFORMAT_VERSION_INT >= AV_VERSION_INT(61, 9, 100))

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace infernix::media::decode {
namespace {

std::string av_error(int code) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    av_strerror(code, text.data(), text.size());
    return text.data();
}

[[noreturn]] void throw_invalid_media(std::string message) {
    throw Error(ErrorKind::InvalidInput, std::move(message));
}

// Animated WebP's codec id (AV_CODEC_ID_WEBP_ANIM, FFmpeg 8: libavcodec 62+), looked up by its descriptor's name:
// the libavcodec 60 the build accepts (Ubuntu 24.04's FFmpeg 6.1) has no such id. AV_CODEC_ID_NONE there.
AVCodecID webp_anim_id() {
    static const AVCodecID id = [] {
        const AVCodecDescriptor* descriptor = avcodec_descriptor_get_by_name("webp_anim");
        return descriptor != nullptr ? descriptor->id : AV_CODEC_ID_NONE;
    }();
    return id;
}

// Whether `id` is WebP's, still or animated.
bool webp_codec(AVCodecID id) { return id == AV_CODEC_ID_WEBP || (webp_anim_id() != AV_CODEC_ID_NONE && id == webp_anim_id()); }

// An extended WebP whose VP8X header sets the animation flag (RIFF, size, "WEBP", "VP8X", size, flags).
bool is_animated_webp(std::span<const std::uint8_t> bytes) {
    return bytes.size() >= 21 && std::memcmp(bytes.data(), "RIFF", 4) == 0 && std::memcmp(bytes.data() + 8, "WEBPVP8X", 8) == 0 &&
           (bytes[20] & 0x02) != 0;
}

// FFmpeg before 8 skips an animated WebP's frames and reports invalid data: say what it lacks instead.
void refuse_unsupported_animated_webp(std::span<const std::uint8_t> bytes) {
    if (!is_animated_webp(bytes) || animated_webp_supported()) { return; }
    const unsigned version = avcodec_version();
    throw_invalid_media("animated WebP needs FFmpeg 8 (libavcodec 62 or newer) to decode; this build has libavcodec " +
                        std::to_string(version >> 16) + "." + std::to_string((version >> 8) & 0xffU) +
                        " (a still WebP, PNG, JPEG or GIF works)");
}

void validate_input(std::span<const std::uint8_t> bytes, const Policy& policy) {
    if (policy.max_bytes == 0) { throw std::invalid_argument("media byte limit must be positive"); }
    if (bytes.empty()) { throw_invalid_media("media bytes are empty"); }
    if (bytes.size() > policy.max_bytes) {
        throw Error(ErrorKind::BudgetExceeded, "media bytes exceed byte limit");
    }
}

constexpr std::string_view kRawRgbMagic = "IFXRGB24";
// The longest side the reader accepts, so the writer must refuse more (RX-624).
constexpr std::uint32_t kRawRgbMaxSide = 65'536;

bool is_raw_rgb(std::span<const std::uint8_t> bytes) noexcept {
    return bytes.size() >= kRawRgbHeaderBytes &&
           std::equal(kRawRgbMagic.begin(), kRawRgbMagic.end(), bytes.begin(),
                      [](char expected, std::uint8_t actual) { return static_cast<std::uint8_t>(expected) == actual; });
}

std::uint32_t read_le32(std::span<const std::uint8_t> bytes, std::size_t offset) noexcept {
    return static_cast<std::uint32_t>(bytes[offset]) | static_cast<std::uint32_t>(bytes[offset + 1]) << 8U |
           static_cast<std::uint32_t>(bytes[offset + 2]) << 16U | static_cast<std::uint32_t>(bytes[offset + 3]) << 24U;
}

ImageInfo raw_rgb_info(std::span<const std::uint8_t> bytes, std::uint64_t max_decoded_pixels) {
    const std::uint32_t width  = read_le32(bytes, 8);
    const std::uint32_t height = read_le32(bytes, 12);
    if (width == 0 || height == 0 || width > kRawRgbMaxSide || height > kRawRgbMaxSide) {
        throw_invalid_media("raw RGB image has invalid dimensions");
    }
    const std::uint64_t pixels = std::uint64_t{width} * height;
    if (pixels > max_decoded_pixels) { throw Error(ErrorKind::BudgetExceeded, "raw RGB image exceeds pixel limit"); }
    if (bytes.size() != kRawRgbHeaderBytes + pixels * 3U) { throw_invalid_media("raw RGB image has the wrong size"); }
    return ImageInfo{.width = static_cast<int>(width), .height = static_cast<int>(height)};
}

// The Orientation (1..8, 1 when absent or invalid) of IFD0 in a TIFF stream (the payload of a JPEG's Exif APP1 after
// "Exif\0\0", or of a PNG's eXIf chunk).
int tiff_orientation(std::span<const std::uint8_t> tiff) {
    if (tiff.size() < 8) { return 1; }
    const bool little = tiff[0] == 'I' && tiff[1] == 'I';
    const bool big    = tiff[0] == 'M' && tiff[1] == 'M';
    if (!little && !big) { return 1; }
    auto u16 = [&](std::size_t offset) -> std::uint16_t {
        if (offset + 2 > tiff.size()) { return 0; }
        return little ? static_cast<std::uint16_t>(tiff[offset] | tiff[offset + 1] << 8U)
                      : static_cast<std::uint16_t>(tiff[offset] << 8U | tiff[offset + 1]);
    };
    auto u32 = [&](std::size_t offset) -> std::uint32_t {
        if (offset + 4 > tiff.size()) { return 0; }
        if (little) {
            return static_cast<std::uint32_t>(tiff[offset]) | static_cast<std::uint32_t>(tiff[offset + 1]) << 8U |
                   static_cast<std::uint32_t>(tiff[offset + 2]) << 16U |
                   static_cast<std::uint32_t>(tiff[offset + 3]) << 24U;
        }
        return static_cast<std::uint32_t>(tiff[offset]) << 24U | static_cast<std::uint32_t>(tiff[offset + 1]) << 16U |
               static_cast<std::uint32_t>(tiff[offset + 2]) << 8U | static_cast<std::uint32_t>(tiff[offset + 3]);
    };
    if (u16(2) != 42) { return 1; }
    const std::size_t ifd = u32(4);
    if (ifd + 2 > tiff.size()) { return 1; }
    const std::uint16_t count = u16(ifd);
    for (std::uint16_t i = 0; i < count; ++i) {
        const std::size_t entry = ifd + 2 + static_cast<std::size_t>(i) * 12;
        if (entry + 12 > tiff.size()) { return 1; }
        if (u16(entry) == 0x0112 && u16(entry + 2) == 3 && u32(entry + 4) == 1) {
            const int orientation = u16(entry + 8);
            return orientation >= 1 && orientation <= 8 ? orientation : 1;
        }
    }
    return 1;
}

// The payload of the first EXIF chunk of a RIFF WebP (an "Exif\0\0" prefix some writers add is skipped), empty when the
// file has none or its chunk list is malformed. FFmpeg's WebP decoder attaches it to a frame, after the geometry is
// needed, so it is read from the container (DR-193).
std::span<const std::uint8_t> webp_exif_payload(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WEBP", 4) != 0) {
        return {};
    }
    std::size_t offset = 12;
    while (offset + 8 <= bytes.size()) {
        const std::size_t length = read_le32(bytes, offset + 4);
        if (length > bytes.size() - offset - 8) { return {}; }
        if (std::memcmp(bytes.data() + offset, "EXIF", 4) == 0) {
            auto payload = bytes.subspan(offset + 8, length);
            if (payload.size() >= 6 && std::memcmp(payload.data(), "Exif\0\0", 6) == 0) { payload = payload.subspan(6); }
            return payload;
        }
        offset += 8 + length + (length & 1U);
    }
    return {};
}

// The EXIF orientation of a still JPEG, PNG or WebP, 1 for other input or none.
int exif_orientation(std::span<const std::uint8_t> bytes, const std::function<void()>& checkpoint = {}) {
    if (is_png(bytes)) { return tiff_orientation(png_exif_payload(bytes)); }
    if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0) { return tiff_orientation(webp_exif_payload(bytes)); }
    // The header segments are skipped by their lengths, however many bytes the earlier ones hold (DR-976); the marker
    // count bounds the walk and the checkpoint is polled along it.
    constexpr std::size_t kMaxMarkers = 1U << 16U;
    std::size_t markers               = 0;
    if (bytes.size() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8) { return 1; }
    std::size_t position = 2;
    while (position < bytes.size()) {
        if (++markers > kMaxMarkers) { break; }
        if (checkpoint && (markers & 1023U) == 0) { checkpoint(); }
        if (bytes[position] != 0xff) { break; }
        // Any number of 0xff fill bytes may precede a marker's kind byte.
        while (position < bytes.size() && bytes[position] == 0xff) { ++position; }
        if (position >= bytes.size()) { break; }
        const std::uint8_t kind = bytes[position++];
        if (kind == 0xda || kind == 0xd9) { break; }
        if (kind == 0x01 || (kind >= 0xd0 && kind <= 0xd7)) { continue; } // markers without a length
        if (position + 2 > bytes.size()) { break; }
        const std::size_t length = static_cast<std::size_t>(bytes[position] << 8U | bytes[position + 1]);
        if (length < 2 || position + length > bytes.size()) { break; }
        const auto payload = bytes.subspan(position + 2, length - 2);
        if (kind == 0xe1 && payload.size() >= 6 && std::memcmp(payload.data(), "Exif\0\0", 6) == 0) {
            return tiff_orientation(payload.subspan(6));
        }
        position += length;
    }
    return 1;
}

Image apply_orientation(Image image, int orientation, const std::function<void()>& checkpoint = {}) {
    if (orientation == 1) { return image; }
    const int width  = image.width;
    const int height = image.height;
    const bool swap  = orientation >= 5;
    Image rotated;
    rotated.width  = swap ? height : width;
    rotated.height = swap ? width : height;
    rotated.rgb.resize(image.rgb.size());
    rotated.alpha.resize(image.alpha.size());
    const bool alpha = !image.alpha.empty();
    for (int y = 0; y < height; ++y) {
        if (checkpoint && (y & 15) == 0) { checkpoint(); }
        for (int x = 0; x < width; ++x) {
            int rx = 0;
            int ry = 0;
            if (orientation == 2) {
                rx = width - 1 - x;
                ry = y;
            } else if (orientation == 3) {
                rx = width - 1 - x;
                ry = height - 1 - y;
            } else if (orientation == 4) {
                rx = x;
                ry = height - 1 - y;
            } else if (orientation == 5) {
                rx = y;
                ry = x;
            } else if (orientation == 6) {
                rx = height - 1 - y;
                ry = x;
            } else if (orientation == 7) {
                rx = height - 1 - y;
                ry = width - 1 - x;
            } else { // orientation 8
                rx = y;
                ry = width - 1 - x;
            }
            const std::size_t src = static_cast<std::size_t>(y) * width + x;
            const std::size_t dst = static_cast<std::size_t>(ry) * rotated.width + rx;
            std::copy_n(image.rgb.data() + 3 * src, 3, rotated.rgb.data() + 3 * dst);
            if (alpha) { rotated.alpha[dst] = image.alpha[src]; }
        }
    }
    return rotated;
}

// libwebp's RGB output, which Pillow's WebP decoder returns, from a lossy WebP frame's 4:2:0 planes. VP8 decoding
// is bit-exact, so FFmpeg's planes are libwebp's; libwebp then interpolates chroma with its fancy upsampler (chroma
// centred between luma pairs, 9/3/3/1 weights in its own integer rounding, edges repeated) and converts with 14-bit
// BT.601 limited-range arithmetic. Repeating both gives Pillow's pixels, as the JPEG path does through libjpeg; swscale
// differed by up to 82 per channel on a textured image (candidates MJ-01).
int webp_clip8(int value) {
    constexpr int kMask = (256 << 6) - 1;
    return (value & ~kMask) == 0 ? value >> 6 : (value < 0 ? 0 : 255);
}

int webp_mult_hi(int value, int coefficient) { return (value * coefficient) >> 8; }

void webp_yuv_to_rgb(int y, int u, int v, std::uint8_t* rgb) {
    const int luma = webp_mult_hi(y, 19077);
    rgb[0] = static_cast<std::uint8_t>(webp_clip8(luma + webp_mult_hi(v, 26149) - 14234));
    rgb[1] = static_cast<std::uint8_t>(
        webp_clip8(luma - webp_mult_hi(u, 6419) - webp_mult_hi(v, 13320) + 8708));
    rgb[2] = static_cast<std::uint8_t>(webp_clip8(luma + webp_mult_hi(u, 33050) - 17685));
}

// One output row. near_* is the chroma row nearer this luma row (weight 3/4 vertically), far_* the other one (the
// same row at the top and bottom edges).
void webp_upsample_row(const std::uint8_t* y, const std::uint8_t* near_u, const std::uint8_t* near_v,
                       const std::uint8_t* far_u, const std::uint8_t* far_v, int width, std::uint8_t* rgb) {
    webp_yuv_to_rgb(y[0], (3 * near_u[0] + far_u[0] + 2) >> 2, (3 * near_v[0] + far_v[0] + 2) >> 2, rgb);
    const int pairs = (width - 1) >> 1;
    for (int x = 1; x <= pairs; ++x) {
        const int au = near_u[x - 1], bu = near_u[x], cu = far_u[x - 1], du = far_u[x];
        const int av = near_v[x - 1], bv = near_v[x], cv = far_v[x - 1], dv = far_v[x];
        const int sum_u = au + bu + cu + du + 8;
        const int sum_v = av + bv + cv + dv + 8;
        webp_yuv_to_rgb(y[2 * x - 1], (((sum_u + 2 * (bu + cu)) >> 3) + au) >> 1,
                        (((sum_v + 2 * (bv + cv)) >> 3) + av) >> 1, rgb + 3 * (2 * x - 1));
        webp_yuv_to_rgb(y[2 * x], (((sum_u + 2 * (au + du)) >> 3) + bu) >> 1,
                        (((sum_v + 2 * (av + dv)) >> 3) + bv) >> 1, rgb + 3 * (2 * x));
    }
    if ((width & 1) == 0) {
        const int last = pairs;
        webp_yuv_to_rgb(y[width - 1], (3 * near_u[last] + far_u[last] + 2) >> 2,
                        (3 * near_v[last] + far_v[last] + 2) >> 2, rgb + 3 * (width - 1));
    }
}

void webp_rgb(const AVFrame* frame, std::uint8_t* rgb) {
    const int width         = frame->width;
    const int height        = frame->height;
    const int chroma_rows   = (height + 1) / 2;
    const auto plane_row    = [&](int plane, int row) {
        return frame->data[plane] + static_cast<std::ptrdiff_t>(row) * frame->linesize[plane];
    };
    for (int row = 0; row < height; ++row) {
        const int near = row / 2;
        const int far  = (row & 1) != 0 ? std::min(near + 1, chroma_rows - 1) : std::max(near - 1, 0);
        webp_upsample_row(plane_row(0, row), plane_row(1, near), plane_row(2, near), plane_row(1, far),
                          plane_row(2, far), width, rgb + static_cast<std::size_t>(row) * width * 3);
    }
}

struct BufferCursor {
    const std::uint8_t* data = nullptr;
    std::size_t size         = 0;
    std::size_t offset       = 0;
};

int read_packet(void* opaque, std::uint8_t* output, int size) {
    auto& cursor = *static_cast<BufferCursor*>(opaque);
    if (cursor.offset == cursor.size) { return AVERROR_EOF; }
    const std::size_t amount =
        std::min<std::size_t>(static_cast<std::size_t>(size), cursor.size - cursor.offset);
    std::memcpy(output, cursor.data + cursor.offset, amount);
    cursor.offset += amount;
    return static_cast<int>(amount);
}

class AvImageBuffer {
public:
    AvImageBuffer(int width, int height, AVPixelFormat format) {
        constexpr int alignment = 64;
        const int rc =
            av_image_alloc(data_.data(), linesize_.data(), width, height, format, alignment);
        if (rc == AVERROR(ENOMEM)) { throw std::bad_alloc(); }
        if (rc < 0) {
            throw std::runtime_error("failed to allocate media conversion buffer: " + av_error(rc));
        }
    }

    ~AvImageBuffer() { av_freep(data_.data()); }

    AvImageBuffer(const AvImageBuffer&)            = delete;
    AvImageBuffer& operator=(const AvImageBuffer&) = delete;

    [[nodiscard]] std::uint8_t* const* data() const noexcept { return data_.data(); }

    [[nodiscard]] const int* linesize() const noexcept { return linesize_.data(); }

private:
    std::array<std::uint8_t*, 4> data_{};
    std::array<int, 4> linesize_{};
};

std::int64_t seek_packet(void* opaque, std::int64_t offset, int whence) {
    auto& cursor = *static_cast<BufferCursor*>(opaque);
    if (whence == AVSEEK_SIZE) { return static_cast<std::int64_t>(cursor.size); }
    const int base_kind = whence & ~AVSEEK_FORCE;
    std::int64_t base   = 0;
    if (base_kind == SEEK_CUR) {
        base = static_cast<std::int64_t>(cursor.offset);
    } else if (base_kind == SEEK_END) {
        base = static_cast<std::int64_t>(cursor.size);
    } else if (base_kind != SEEK_SET) {
        return AVERROR(EINVAL);
    }
    if (offset < -base || base + offset < 0 ||
        static_cast<std::uint64_t>(base + offset) > cursor.size) {
        return AVERROR(EINVAL);
    }
    cursor.offset = static_cast<std::size_t>(base + offset);
    return static_cast<std::int64_t>(cursor.offset);
}

// A named matrix the converter has no coefficients for (constant luminance, YCgCo, ICtCp, derived): its samples
// converted as BT.601 would be the wrong colors, so the media is refused (DR-285). Any other tag passes.
void refuse_unsupported_matrix(AVColorSpace space) {
    switch (space) {
        case AVCOL_SPC_BT2020_CL:
        case AVCOL_SPC_SMPTE2085:
        case AVCOL_SPC_CHROMA_DERIVED_NCL:
        case AVCOL_SPC_CHROMA_DERIVED_CL:
        case AVCOL_SPC_ICTCP:
        case AVCOL_SPC_YCGCO:
            throw Error(ErrorKind::InvalidInput, std::string("media color matrix ") +
                                                     (av_color_space_name(space) != nullptr ? av_color_space_name(space)
                                                                                            : "unknown") +
                                                     " is not supported");
        default: break;
    }
}

// The formats a request's bytes may be in: those that hold their own pixels. FFmpeg also reads texts that name other files or
// addresses (concat, hls, dash, sdp, rtsp, image2, imf and more), and would open them for whoever sent the request. A name this
// build lacks is ignored.
constexpr const char* kSelfContainedFormats =
    // pictures
    "apng,bmp_pipe,dds_pipe,exr_pipe,gif,gif_pipe,hdr_pipe,ico,j2k_pipe,jpeg_pipe,jpegls_pipe,jpegxl_anim,jpegxl_pipe,mjpeg,"
    "pam_pipe,pbm_pipe,pcx_pipe,pfm_pipe,pgm_pipe,pgmyuv_pipe,phm_pipe,png_pipe,ppm_pipe,psd_pipe,qoi_pipe,sgi_pipe,sunrast_pipe,"
    "tiff_pipe,webp_anim,webp_pipe,"
    // videos (mov also reads HEIC and AVIF)
    "asf,asf_o,av1,avi,dirac,dv,flic,flv,gxf,h261,h263,h264,hevc,ivf,live_flv,m4v,matroska,mov,mpeg,mpegts,mpegvideo,mxf,nut,obu,ogg,"
    "rm,vc1,vvc,webm,wtv,yuv4mpegpipe";

// A picture stored as tiles and a grid that joins them, as phones write HEIC: the reader gives each tile as a stream of its
// own and leaves the joining to the program, so any one stream is a corner of the picture (IC-D344). Refused where it is not
// joined: as a video, and on an FFmpeg that does not give the whole layout. FFmpeg before 7 refuses such files itself.
void refuse_tiles([[maybe_unused]] const AVFormatContext& format) {
#if LIBAVFORMAT_VERSION_MAJOR >= 61
    for (unsigned i = 0; i < format.nb_stream_groups; ++i) {
        const AVStreamGroup* const group = format.stream_groups[i];
        if (group != nullptr && group->type == AV_STREAM_GROUP_PARAMS_TILE_GRID && group->nb_streams > 1) {
            throw_invalid_media("the picture is stored in tiles (HEIC from a phone, or AVIF), which is not supported here: "
                                "convert it to JPEG or PNG");
        }
    }
#endif
}

#if INFERNIX_MEDIA_TILE_GRID
// The tile grid that is the file's primary picture, or null when a single stream is. Thumbnails and the alpha, depth and
// gain-map items are other streams or grids, which the file does not mark as its default.
const AVStreamGroup* primary_grid(const AVFormatContext& format) {
    const AVStreamGroup* only = nullptr;
    unsigned grids            = 0;
    for (unsigned i = 0; i < format.nb_stream_groups; ++i) {
        const AVStreamGroup* const group = format.stream_groups[i];
        if (group == nullptr || group->type != AV_STREAM_GROUP_PARAMS_TILE_GRID) { continue; }
        if ((group->disposition & AV_DISPOSITION_DEFAULT) != 0) { return group; }
        only = group;
        ++grids;
    }
    if (grids == 0) { return nullptr; }
    for (unsigned i = 0; i < format.nb_streams; ++i) {
        const int disposition = format.streams[i]->disposition;
        if ((disposition & AV_DISPOSITION_DEFAULT) != 0 && (disposition & AV_DISPOSITION_DEPENDENT) == 0) { return nullptr; }
    }
    if (grids != 1) { throw_invalid_media("the picture's tile grids name no primary one"); }
    return only;
}
#endif

// The decoder for a codec. FFmpeg's own AV1 decoder drives a GPU's and decodes nothing by itself, so AV1 takes one of the
// libraries that do, where the build has one.
const AVCodec* software_decoder(AVCodecID id) {
    if (id == AV_CODEC_ID_AV1) {
        for (const char* name : {"libdav1d", "libaom-av1"}) {
            if (const AVCodec* codec = avcodec_find_decoder_by_name(name)) { return codec; }
        }
        throw_invalid_media("AV1 is not supported by this build's FFmpeg, which has no software decoder for it: convert the "
                            "file (a video to H.264, HEVC or VP9, a picture to JPEG or PNG)");
    }
    const AVCodec* codec = avcodec_find_decoder(id);
    if (codec == nullptr) { throw_invalid_media("media codec is not supported"); }
    return codec;
}

// Refuses a grid that cannot be joined, before a tile is decoded or a pixel allocated. `sizes` holds each tile's width and
// height, zeros for one that is not there.
void require_tile_grid(const TileGrid& grid, std::span<const ImageInfo> sizes, std::uint64_t max_decoded_pixels) {
    if (grid.width <= 0 || grid.height <= 0 || grid.left < 0 || grid.top < 0 ||
        std::int64_t{grid.left} + grid.width > grid.canvas_width || std::int64_t{grid.top} + grid.height > grid.canvas_height) {
        throw_invalid_media("the picture's tile grid shows an area outside its canvas");
    }
    if (grid.orientation < 1 || grid.orientation > 8 || grid.places.empty()) {
        throw_invalid_media("the picture's tile grid is invalid");
    }
    const auto over_budget = [] { throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit"); };
    if (static_cast<std::uint64_t>(grid.width) * static_cast<std::uint64_t>(grid.height) > max_decoded_pixels) { over_budget(); }
    // What the grid places is bounded too: it bounds the tiles decoded, and the copies of one tile named many times.
    std::uint64_t placed = 0;
    for (const TilePlacement& place : grid.places) {
        if (place.tile >= sizes.size() || sizes[place.tile].width <= 0 || sizes[place.tile].height <= 0) {
            throw_invalid_media("the picture's tile grid names a tile that is missing");
        }
        if (place.x < 0 || place.y < 0 || place.x >= grid.canvas_width || place.y >= grid.canvas_height) {
            throw_invalid_media("the picture's tile grid places a tile outside its canvas");
        }
        const auto area = static_cast<std::uint64_t>(sizes[place.tile].width) * static_cast<std::uint64_t>(sizes[place.tile].height);
        if (area > max_decoded_pixels - placed) { over_budget(); }
        placed += area;
    }
}

// A grid and its tiles, in the grid's order of streams; without pixels the tiles carry their sizes alone.
struct GridPicture {
    TileGrid layout;
    std::vector<Image> tiles;
};

// Decoded frames to RGB. It holds the library's conversion context and nothing of the decoder, so that several of them convert a
// video's frames on their own threads.
class FrameConverter {
public:
    // A decoded frame and what its decoder knows of it.
    struct Picture {
        const AVFrame* frame = nullptr;
        ImageInfo display; // Decoder::display_size
        bool webp  = false;
        bool still = false;
    };

    FrameConverter() = default;
    ~FrameConverter() { sws_freeContext(sws_); }
    FrameConverter(const FrameConverter&)            = delete;
    FrameConverter& operator=(const FrameConverter&) = delete;

    // composite_alpha (video): alpha over white. keep_alpha (an image for a processor that composites it): the colour
    // samples as stored and the alpha plane beside them. stored_transparent (a GIF still): the colour the file stores for
    // its transparent index, which the decoder replaces with white; transparent pixels take it back, as Pillow's and the
    // native PNG path's stored colour (RX-1414). Only the colour changes: opaque pixels convert as before.
    Image rgb(const Picture& picture, int orientation, bool composite_alpha = false, bool keep_alpha = false,
              const std::function<void()>& checkpoint = {},
              const std::array<std::uint8_t, 3>* stored_transparent = nullptr) {
        const AVFrame* const frame = picture.frame;
        const int width            = picture.display.width;
        const int height           = picture.display.height;
        Image out;
        out.width  = width;
        out.height = height;
        const AVPixFmtDescriptor* descriptor =
            av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
        const bool has_alpha = descriptor != nullptr && (descriptor->flags & AV_PIX_FMT_FLAG_ALPHA) != 0;
        const bool alpha     = composite_alpha && has_alpha;
        const bool keep      = keep_alpha && has_alpha && !composite_alpha;
        // The converted frame carries its alpha plane when the caller keeps it or a stored colour is put back.
        const bool restore   = stored_transparent != nullptr && has_alpha && !composite_alpha;
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        const bool lossy_webp =
            picture.webp && width == frame->width && height == frame->height &&
            (frame->format == AV_PIX_FMT_YUV420P || frame->format == AV_PIX_FMT_YUVA420P);
        // The request's checkpoint is polled between the library's indivisible calls and along the rows this code owns,
        // so a cancelled image or frame stops before its conversion finishes (RX-1171).
        const auto poll = [&checkpoint](int row) {
            if (checkpoint && (row & 15) == 0) { checkpoint(); }
        };
        if (checkpoint) { checkpoint(); }
        if (lossy_webp) {
            out.rgb.resize(pixels * 3);
            webp_rgb(frame, out.rgb.data());
            if (checkpoint) { checkpoint(); }
            if (keep && frame->format == AV_PIX_FMT_YUVA420P) {
                out.alpha.resize(pixels);
                for (int y = 0; y < height; ++y) {
                    poll(y);
                    std::memcpy(out.alpha.data() + static_cast<std::size_t>(y) * width,
                                frame->data[3] + static_cast<std::ptrdiff_t>(y) * frame->linesize[3],
                                static_cast<std::size_t>(width));
                }
            }
            if (alpha) {
                for (int y = 0; y < height; ++y) {
                    poll(y);
                    const std::uint8_t* a_row =
                        frame->data[3] + static_cast<std::ptrdiff_t>(y) * frame->linesize[3];
                    std::uint8_t* row = out.rgb.data() + static_cast<std::size_t>(y) * width * 3;
                    for (int x = 0; x < width; ++x) {
                        const int a = a_row[x];
                        for (int c = 0; c < 3; ++c) {
                            row[3 * x + c] =
                                static_cast<std::uint8_t>(((255 - a) * 255 + a * row[3 * x + c] + 127) / 255);
                        }
                    }
                }
            }
            if (checkpoint) { checkpoint(); }
            return apply_orientation(std::move(out), orientation, checkpoint);
        }
        // A still image's 16-bit samples keep their high byte (the native PNG decoder's and Pillow's reduction), where
        // swscale would round them (RX-1416). Alpha is dropped unless the caller keeps it, as everywhere else.
        const bool rgb16_big    = frame->format == AV_PIX_FMT_RGB48BE || frame->format == AV_PIX_FMT_RGBA64BE;
        const bool rgb16_alpha  = frame->format == AV_PIX_FMT_RGBA64LE || frame->format == AV_PIX_FMT_RGBA64BE;
        if (picture.still && !alpha && width == frame->width && height == frame->height &&
            (rgb16_alpha || frame->format == AV_PIX_FMT_RGB48LE || frame->format == AV_PIX_FMT_RGB48BE)) {
            const std::size_t high   = rgb16_big ? 0 : 1; // the high byte of a sample
            const std::size_t stride = rgb16_alpha ? 8 : 6;
            out.rgb.resize(pixels * 3);
            if (keep) { out.alpha.resize(pixels); }
            for (int y = 0; y < height; ++y) {
                poll(y);
                const std::uint8_t* source = frame->data[0] + static_cast<std::ptrdiff_t>(y) * frame->linesize[0];
                std::uint8_t* destination  = out.rgb.data() + static_cast<std::size_t>(y) * width * 3;
                for (int x = 0; x < width; ++x) {
                    const std::uint8_t* pixel = source + stride * static_cast<std::size_t>(x);
                    destination[3 * x]     = pixel[high];
                    destination[3 * x + 1] = pixel[2 + high];
                    destination[3 * x + 2] = pixel[4 + high];
                    if (keep) { out.alpha[static_cast<std::size_t>(y) * width + x] = pixel[6 + high]; }
                }
            }
            if (checkpoint) { checkpoint(); }
            return apply_orientation(std::move(out), orientation, checkpoint);
        }
        const AVPixelFormat destination_format = alpha || keep || restore ? AV_PIX_FMT_RGBA : AV_PIX_FMT_RGB24;
        AvImageBuffer converted(width, height, destination_format);
        // Subsampled chroma is interpolated to every pixel and rounded accurately, as libjpeg's
        // fancy upsampling does for JPEG images, instead of repeating the nearest chroma sample.
        // A sample aspect ratio other than 1 resamples the picture to its display size.
        const bool resample = width != frame->width || height != frame->height;
        const int conversion_flags =
            (resample ? SWS_BICUBIC : SWS_BILINEAR) | SWS_FULL_CHR_H_INT | SWS_ACCURATE_RND;
        sws_ = sws_getCachedContext(sws_, frame->width, frame->height, static_cast<AVPixelFormat>(frame->format),
                                    width, height, destination_format, conversion_flags, nullptr,
                                    nullptr, nullptr);
        if (sws_ == nullptr) { throw std::runtime_error("failed to create media color converter"); }
        set_yuv_colorspace(frame, descriptor,
                           {frame->width, frame->height, frame->format, width, height, static_cast<int>(destination_format),
                            conversion_flags});
        const int rows = sws_scale(sws_, frame->data, frame->linesize, 0, frame->height, converted.data(),
                                   converted.linesize());
        if (rows != height) { throw std::runtime_error("failed to convert media frame to RGB"); }
        if (checkpoint) { checkpoint(); }
        out.rgb.resize(pixels * 3);
        if (restore) {
            // A still GIF: the transparent pixels carry the stored palette colour, the alpha plane stays only when kept.
            if (keep) { out.alpha.resize(pixels); }
            for (int y = 0; y < height; ++y) {
                poll(y);
                const std::uint8_t* source =
                    converted.data()[0] + static_cast<std::size_t>(y) * converted.linesize()[0];
                std::uint8_t* destination = out.rgb.data() + static_cast<std::size_t>(y) * width * 3;
                for (int x = 0; x < width; ++x) {
                    const bool transparent = source[4 * x + 3] == 0;
                    for (std::size_t c = 0; c < 3; ++c) {
                        destination[3 * x + c] = transparent ? (*stored_transparent)[c] : source[4 * x + c];
                    }
                    if (keep) { out.alpha[static_cast<std::size_t>(y) * width + x] = source[4 * x + 3]; }
                }
            }
        } else if (keep) {
            out.alpha.resize(pixels);
            for (int y = 0; y < height; ++y) {
                poll(y);
                const std::uint8_t* source =
                    converted.data()[0] + static_cast<std::size_t>(y) * converted.linesize()[0];
                std::uint8_t* destination = out.rgb.data() + static_cast<std::size_t>(y) * width * 3;
                std::uint8_t* a           = out.alpha.data() + static_cast<std::size_t>(y) * width;
                for (int x = 0; x < width; ++x) {
                    destination[3 * x]     = source[4 * x];
                    destination[3 * x + 1] = source[4 * x + 1];
                    destination[3 * x + 2] = source[4 * x + 2];
                    a[x]                   = source[4 * x + 3];
                }
            }
        } else if (!alpha) {
            const std::size_t row_bytes = static_cast<std::size_t>(width) * 3;
            for (int y = 0; y < height; ++y) {
                poll(y);
                std::memcpy(out.rgb.data() + static_cast<std::size_t>(y) * row_bytes,
                            converted.data()[0] +
                                static_cast<std::size_t>(y) * converted.linesize()[0],
                            row_bytes);
            }
        } else {
            for (int y = 0; y < height; ++y) {
                poll(y);
                const std::uint8_t* source =
                    converted.data()[0] + static_cast<std::size_t>(y) * converted.linesize()[0];
                std::uint8_t* destination =
                    out.rgb.data() + static_cast<std::size_t>(y) * width * 3;
                for (int x = 0; x < width; ++x) {
                    const int a = source[4 * x + 3];
                    for (int c = 0; c < 3; ++c) {
                        destination[3 * x + c] = static_cast<std::uint8_t>(
                            ((255 - a) * 255 + a * source[4 * x + c] + 127) / 255);
                    }
                }
            }
        }
        if (checkpoint) { checkpoint(); }
        return apply_orientation(std::move(out), orientation, checkpoint);
    }

private:
    // A YUV frame converts with the matrix and range it is tagged with (BT.709 and SMPTE 170M pictures of the same
    // samples differ); swscale's default (BT.601) and the pixel format's range stay where the frame carries no tag, as
    // FFmpeg's own converter does (candidates RX-287).
    void set_yuv_colorspace(const AVFrame* frame, const AVPixFmtDescriptor* descriptor, const std::array<int, 7>& key) {
        if (descriptor == nullptr || (descriptor->flags & AV_PIX_FMT_FLAG_RGB) != 0 ||
            (descriptor->flags & AV_PIX_FMT_FLAG_PAL) != 0) {
            return;
        }
        int matrix = -1;
        switch (frame->colorspace) {
            case AVCOL_SPC_BT709: matrix = SWS_CS_ITU709; break;
            case AVCOL_SPC_FCC: matrix = SWS_CS_FCC; break;
            case AVCOL_SPC_BT470BG:
            case AVCOL_SPC_SMPTE170M: matrix = SWS_CS_ITU601; break;
            case AVCOL_SPC_SMPTE240M: matrix = SWS_CS_SMPTE240M; break;
            case AVCOL_SPC_BT2020_NCL: matrix = SWS_CS_BT2020; break;
            default: refuse_unsupported_matrix(frame->colorspace); break;
        }
        // The cached context keeps what the previous frame set, so every frame starts from the defaults of a fresh
        // context (captured once per context): an untagged frame after a tagged one must not inherit its tags (RX-606).
        if (key != sws_key_) {
            sws_key_ = key;
            int* inverse = nullptr;
            int* forward = nullptr;
            sws_defaults_valid_ =
                sws_getColorspaceDetails(sws_, &inverse, &sws_default_.source_range, &forward,
                                         &sws_default_.destination_range, &sws_default_.brightness,
                                         &sws_default_.contrast, &sws_default_.saturation) >= 0;
            if (sws_defaults_valid_) {
                std::copy_n(inverse, 4, sws_default_.inverse_table.begin());
                std::copy_n(forward, 4, sws_default_.table.begin());
            }
        }
        if (!sws_defaults_valid_) { return; }
        int* inverse_table = sws_default_.inverse_table.data();
        int* table         = sws_default_.table.data();
        int source_range = sws_default_.source_range, destination_range = sws_default_.destination_range;
        const int brightness = sws_default_.brightness, contrast = sws_default_.contrast,
                  saturation = sws_default_.saturation;
        if (matrix >= 0) { inverse_table = const_cast<int*>(sws_getCoefficients(matrix)); }
        if (frame->color_range == AVCOL_RANGE_JPEG) { source_range = 1; }
        if (frame->color_range == AVCOL_RANGE_MPEG) { source_range = 0; }
        const bool tagged = matrix >= 0 || frame->color_range == AVCOL_RANGE_JPEG || frame->color_range == AVCOL_RANGE_MPEG;
        // A frame's tags the converter refused would convert it with the defaults instead (DR-285); an untagged frame
        // keeps the defaults it had either way.
        if (sws_setColorspaceDetails(sws_, inverse_table, source_range, table, destination_range, brightness, contrast,
                                     saturation) < 0 &&
            tagged) {
            throw std::runtime_error("failed to set the media frame's color matrix and range");
        }
    }

    SwsContext* sws_ = nullptr;
    // The colourspace details a fresh conversion context starts with, and the conversion they belong to.
    struct SwsDefaults {
        std::array<int, 4> inverse_table{};
        std::array<int, 4> table{};
        int source_range      = 0;
        int destination_range = 0;
        int brightness        = 0;
        int contrast          = 0;
        int saturation        = 0;
    };
    SwsDefaults sws_default_;
    std::array<int, 7> sws_key_{};
    bool sws_defaults_valid_ = false;
};

// Cores one video is decoded on. A minute of 1080p H.264 at 6 Mbit/s took 5.0 s on one core and 1.9 s on four (2026-12-27), so
// ten minutes of it ran past the 30 s that a request's preparation may take. The frames are the same.
int video_threads() noexcept { return static_cast<int>(std::clamp(std::thread::hardware_concurrency() / 2U, 1U, 4U)); }

class Decoder {
public:
    // `threads`: 1 for a still, whose one frame gains nothing.
    // `still`: the input is one picture: its frame keeps the coded geometry and takes the high byte of a 16-bit RGB sample,
    // as the native PNG path and Pillow do (RX-1426, RX-1416), and it may be a grid of tiles.
    Decoder(std::span<const std::uint8_t> input, std::uint64_t max_decoded_pixels,
            const std::function<void()>* checkpoint = nullptr, int threads = 1, bool still = false)
        : still_(still), max_decoded_pixels_(max_decoded_pixels), checkpoint_(checkpoint) {
        try {
            format_ = avformat_alloc_context();
            if (format_ == nullptr) { throw std::bad_alloc(); }
            cursor_              = BufferCursor{input.data(), input.size(), 0};
            std::uint8_t* buffer = static_cast<std::uint8_t*>(av_malloc(32'768));
            if (buffer == nullptr) { throw std::bad_alloc(); }
            io_ =
                avio_alloc_context(buffer, 32'768, 0, &cursor_, read_packet, nullptr, seek_packet);
            if (io_ == nullptr) {
                av_free(buffer);
                throw std::bad_alloc();
            }
            format_->pb = io_;
            format_->flags |= AVFMT_FLAG_CUSTOM_IO;
            // Probing and demuxing poll the request checkpoint too (DR-258); what it throws is kept, FFmpeg abandons the
            // call, and the exception is rethrown here, never through FFmpeg's frames.
            format_->interrupt_callback = AVIOInterruptCB{&Decoder::interrupt, this};
            // The bytes come through io_ alone: no other format, and no protocol at all for what a format would open itself.
            int rc = av_opt_set(format_, "format_whitelist", kSelfContainedFormats, 0);
            if (rc >= 0) { rc = av_opt_set(format_, "protocol_whitelist", "none", 0); }
            if (rc < 0) { throw std::runtime_error("failed to limit the media formats: " + av_error(rc)); }
            AVFormatContext* raw = format_;
            rc                   = avformat_open_input(&raw, nullptr, nullptr, nullptr);
            format_              = raw;
            throw_if_interrupted();
            if (rc < 0) { throw_invalid_media("failed to open media: " + av_error(rc)); }
            rc = avformat_find_stream_info(format_, nullptr);
            throw_if_interrupted();
            if (rc < 0) {
                throw_invalid_media("failed to inspect media: " + av_error(rc));
            }
            packet_ = av_packet_alloc();
            frame_  = av_frame_alloc();
            if (packet_ == nullptr || frame_ == nullptr) { throw std::bad_alloc(); }
#if INFERNIX_MEDIA_TILE_GRID
            if (still_) {
                grid_ = primary_grid(*format_);
                if (grid_ != nullptr) { return; } // read_grid opens a decoder for each tile
            } else {
                refuse_tiles(*format_);
            }
#else
            refuse_tiles(*format_);
#endif
            // The best video stream that has a decoder here: a preferred stream this build cannot decode must not
            // hide a decodable one (DR-284).
            const AVCodec* codec = nullptr;
            stream_index_ = av_find_best_stream(format_, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
            if (stream_index_ == AVERROR_DECODER_NOT_FOUND) {
                for (unsigned i = 0; i < format_->nb_streams; ++i) {
                    // Throws, naming AV1, when that is what the build lacks.
                    if (format_->streams[i]->codecpar->codec_id == AV_CODEC_ID_AV1) { (void)software_decoder(AV_CODEC_ID_AV1); }
                }
                throw_invalid_media("media codec is not supported");
            }
            if (stream_index_ < 0 || codec == nullptr) { throw_invalid_media("media has no decodable video stream"); }
            stream_ = format_->streams[stream_index_];
            if (codec->id == AV_CODEC_ID_AV1) { codec = software_decoder(AV_CODEC_ID_AV1); }
            open_codec(stream_->codecpar, codec, threads);
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Decoder() { cleanup(); }

    // FFmpeg's interrupt callback: polls the request checkpoint (throttled), keeps what it throws, and asks FFmpeg to stop.
    static int interrupt(void* opaque) {
        auto* self = static_cast<Decoder*>(opaque);
        if (self->interrupted_) { return 1; }
        if (self->checkpoint_ == nullptr || !*self->checkpoint_ || (++self->interrupt_polls_ & 63U) != 0) { return 0; }
        try {
            (*self->checkpoint_)();
        } catch (...) {
            self->interrupted_ = std::current_exception();
            return 1;
        }
        return 0;
    }

    void throw_if_interrupted() {
        if (interrupted_) { std::rethrow_exception(std::exchange(interrupted_, nullptr)); }
    }

    Decoder(const Decoder&)            = delete;
    Decoder& operator=(const Decoder&) = delete;

    [[nodiscard]] AVStream* stream() const noexcept { return stream_; }
    // The stream's packets read so far that the container hides from the presentation (an MP4 edit list): the decoder reads
    // them and delivers no frame for them.
    [[nodiscard]] int hidden_packets() const noexcept { return hidden_packets_; }

    // Whether the picture is a grid of tiles: read_grid reads it, and stream() is null.
    [[nodiscard]] bool tiled() const noexcept {
#if INFERNIX_MEDIA_TILE_GRID
        return grid_ != nullptr;
#else
        return false;
#endif
    }

    // The grid's display matrix, or null.
    [[nodiscard]] const std::int32_t* grid_matrix() const noexcept {
#if INFERNIX_MEDIA_TILE_GRID
        if (grid_ != nullptr) {
            const AVStreamGroupTileGrid* const tiles = grid_->params.tile_grid;
            const AVPacketSideData* side =
                av_packet_side_data_get(tiles->coded_side_data, tiles->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
            if (side != nullptr && side->size >= 9 * sizeof(std::int32_t)) {
                return reinterpret_cast<const std::int32_t*>(side->data);
            }
        }
#endif
        return nullptr;
    }

    // Decodes every tile the grid names, once each. With `pixels` they are converted to RGB as any still is; without,
    // only what the conversion would refuse is checked, as inspect_image does for other pictures.
    [[nodiscard]] GridPicture read_grid(int orientation, bool pixels) {
        GridPicture out;
#if INFERNIX_MEDIA_TILE_GRID
        const AVStreamGroupTileGrid& tiles = *grid_->params.tile_grid;
        TileGrid& layout                   = out.layout;
        layout.canvas_width                = tiles.coded_width;
        layout.canvas_height               = tiles.coded_height;
        layout.left                        = tiles.horizontal_offset;
        layout.top                         = tiles.vertical_offset;
        layout.width                       = tiles.width;
        layout.height                      = tiles.height;
        layout.background                  = {tiles.background[0], tiles.background[1], tiles.background[2]};
        layout.orientation                 = orientation;
        const std::size_t count            = grid_->nb_streams;
        std::vector<ImageInfo> sizes(count);
        for (std::size_t i = 0; i < count; ++i) {
            sizes[i] = {.width = grid_->streams[i]->codecpar->width, .height = grid_->streams[i]->codecpar->height};
        }
        std::vector<bool> wanted(count, false);
        std::size_t remaining = 0;
        layout.places.reserve(tiles.nb_tiles);
        for (unsigned i = 0; i < tiles.nb_tiles; ++i) {
            const std::size_t tile = tiles.offsets[i].idx;
            layout.places.push_back({.tile = tile, .x = tiles.offsets[i].horizontal, .y = tiles.offsets[i].vertical});
            if (tile < count && !wanted[tile]) {
                wanted[tile] = true;
                ++remaining;
            }
        }
        require_tile_grid(layout, sizes, max_decoded_pixels_);
        out.tiles.resize(count);
        while (remaining > 0) {
            if (checkpoint_ && *checkpoint_) { (*checkpoint_)(); }
            const int rc = av_read_frame(format_, packet_);
            throw_if_interrupted();
            if (rc == AVERROR_EOF) { throw_invalid_media("the picture's tile grid names a tile that is missing"); }
            if (rc < 0) { throw_invalid_media("failed while reading media: " + av_error(rc)); }
            for (std::size_t i = 0; i < count; ++i) {
                if (wanted[i] && grid_->streams[i]->index == packet_->stream_index) {
                    out.tiles[i] = read_tile(grid_->streams[i]->codecpar, pixels);
                    wanted[i]    = false;
                    --remaining;
                    break;
                }
            }
            av_packet_unref(packet_);
        }
#else
        (void)orientation;
        (void)pixels;
#endif
        return out;
    }

    // The color matrix a YUV frame is tagged with must be one the conversion has coefficients for: the refusal
    // conversion makes, without converting a pixel (so the SDK's count refuses what generation would; RX-1371).
    static void require_supported_colorspace(const AVFrame* frame) {
        const AVPixFmtDescriptor* descriptor = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
        if (descriptor == nullptr || (descriptor->flags & AV_PIX_FMT_FLAG_RGB) != 0 ||
            (descriptor->flags & AV_PIX_FMT_FLAG_PAL) != 0) {
            return;
        }
        refuse_unsupported_matrix(frame->colorspace);
    }

    [[nodiscard]] double duration_seconds() const noexcept {
        if (stream_->duration > 0) {
            return static_cast<double>(stream_->duration) * av_q2d(stream_->time_base);
        }
        // The container's duration is evidence for the video only when no other stream (a longer audio track, or a longer
        // alternate video track) can have set it (DR-473, RX-827). A cover picture attached to the file has no timeline.
        std::size_t tracks = 0;
        bool only_video    = true;
        for (unsigned i = 0; i < format_->nb_streams; ++i) {
            const AVStream* s = format_->streams[i];
            if ((s->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0) { continue; }
            if (s->codecpar->codec_type != AVMEDIA_TYPE_VIDEO) { only_video = false; }
            ++tracks;
        }
        if (only_video && tracks == 1 && format_->duration > 0) {
            return static_cast<double>(format_->duration) / AV_TIME_BASE;
        }
        return 0.0;
    }

    // Reads the file to its end and counts the stream's packets that the container does not hide.
    [[nodiscard]] int shown_packets() {
        int count = 0;
        for (;;) {
            if (checkpoint_ && *checkpoint_) { (*checkpoint_)(); }
            const int rc = av_read_frame(format_, packet_);
            throw_if_interrupted();
            if (rc < 0) { return count; } // the end, or damage that the decoding pass reports
            if (packet_->stream_index == stream_index_ && (packet_->flags & AV_PKT_FLAG_DISCARD) == 0 &&
                count < std::numeric_limits<int>::max()) {
                ++count;
            }
            av_packet_unref(packet_);
        }
    }

    // A video packet as reading it shows, without decoding. `clean`: decoding can begin here, and every frame shown after it is exact.
    struct PacketMark {
        std::int64_t time = AV_NOPTS_VALUE;
        bool clean        = false;
    };
    // The stream's packets in their stored order; empty where they do not say reliably which frame each one holds: only MP4 and Matroska
    // files of the codecs below, whose every packet is one shown frame with a time of its own.
    [[nodiscard]] std::vector<PacketMark> packet_marks() {
        const std::string_view container(format_->iformat->name);
        const AVCodecParameters& codec = *stream_->codecpar;
        const bool known = container.find("mp4") != std::string_view::npos || container.find("matroska") != std::string_view::npos;
        // H.264 and HEVC in their length-prefixed form, where a unit's type tells a real restart from a mere entry point.
        const std::uint8_t* const setup = codec.extradata;
        std::size_t prefix              = 0;
        if (codec.codec_id == AV_CODEC_ID_H264 && codec.extradata_size > 6 && setup[0] == 1) { prefix = (setup[4] & 3U) + 1U; }
        if (codec.codec_id == AV_CODEC_ID_HEVC && codec.extradata_size > 22 && setup[0] == 1) { prefix = (setup[21] & 3U) + 1U; }
        const bool flagged = codec.codec_id == AV_CODEC_ID_VP8 || codec.codec_id == AV_CODEC_ID_VP9 || codec.codec_id == AV_CODEC_ID_AV1;
        if (!known || (prefix == 0 && !flagged)) { return {}; }
        const auto restarts = [&](const AVPacket& packet) {
            if ((packet.flags & AV_PKT_FLAG_KEY) == 0) { return false; }
            const std::span<const std::uint8_t> bytes(packet.data, static_cast<std::size_t>(packet.size));
            for (std::size_t at = 0; prefix != 0 && at + prefix < bytes.size();) {
                std::size_t length = 0;
                for (std::size_t i = 0; i < prefix; ++i) { length = length << 8U | bytes[at + i]; }
                at += prefix;
                const unsigned kind = codec.codec_id == AV_CODEC_ID_H264 ? bytes[at] & 0x1FU : (bytes[at] >> 1U) & 0x3FU;
                if (codec.codec_id == AV_CODEC_ID_H264 ? kind == 5 : kind >= 16 && kind <= 21) { return true; }
                if (length > bytes.size() - at) { return false; }
                at += length;
            }
            return prefix == 0;
        };
        std::vector<PacketMark> marks;
        for (;;) {
            if (checkpoint_ && *checkpoint_) { (*checkpoint_)(); }
            const int rc = av_read_frame(format_, packet_);
            throw_if_interrupted();
            if (rc < 0) { return rc == AVERROR_EOF ? marks : std::vector<PacketMark>{}; }
            const bool ours   = packet_->stream_index == stream_index_;
            const bool usable = packet_->pts != AV_NOPTS_VALUE && (packet_->flags & (AV_PKT_FLAG_DISCARD | AV_PKT_FLAG_CORRUPT)) == 0 &&
                                av_packet_get_side_data(packet_, AV_PKT_DATA_NEW_EXTRADATA, nullptr) == nullptr;
            if (ours && usable) { marks.push_back({packet_->pts, restarts(*packet_)}); }
            av_packet_unref(packet_);
            if (ours && !usable) { return {}; }
        }
    }

    enum class Need : std::uint8_t { No, Reference, Shown };
    // The frames of the packets that `needs` names, in runs: what lies between two runs is not decoded, and a frame that nothing refers to
    // is left out of a run. The callback takes each frame and returns whether to go on.
    template <typename Callback>
    void frames_of(std::span<const Need> needs, Callback&& callback) {
        const auto receive = [&] {
            while (true) {
                const int rc = avcodec_receive_frame(codec_, frame_);
                if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) { return true; }
                if (rc < 0) { throw_invalid_media("failed to decode media frame: " + av_error(rc)); }
                apply_crop();
                const bool go_on = callback(frame_);
                av_frame_unref(frame_);
                if (!go_on) { return false; }
            }
        };
        const auto submit = [&](const AVPacket* packet) {
            const int rc = avcodec_send_packet(codec_, packet);
            if (rc < 0) {
                av_packet_unref(packet_);
                throw_invalid_media("failed to submit media packet: " + av_error(rc));
            }
        };
        std::size_t left = static_cast<std::size_t>(std::ranges::count_if(needs, [](Need n) { return n != Need::No; }));
        bool open        = false;
        for (std::size_t at = 0; at < needs.size() && left != 0;) {
            if (checkpoint_ && *checkpoint_) { (*checkpoint_)(); }
            const int rc = av_read_frame(format_, packet_);
            throw_if_interrupted();
            if (rc < 0) { throw_invalid_media("failed while reading media: " + av_error(rc)); }
            if (packet_->stream_index != stream_index_) {
                av_packet_unref(packet_);
                continue;
            }
            const Need need = needs[at++];
            if (need != Need::No) {
                codec_->skip_frame = need == Need::Shown ? AVDISCARD_DEFAULT : AVDISCARD_NONREF;
                submit(packet_);
                open = true;
                --left;
                ++decoded_packets();
            }
            av_packet_unref(packet_);
            if (need != Need::No && !receive()) { return; }
            if (open && (left == 0 || at == needs.size() || needs[at] == Need::No)) { // the run's end: what the decoder still holds
                submit(nullptr);
                if (!receive()) { return; }
                avcodec_flush_buffers(codec_);
                open = false;
            }
        }
    }
    static std::atomic<std::uint64_t>& decoded_packets() noexcept {
        static std::atomic<std::uint64_t> count{0};
        return count;
    }

    template <typename Callback>
    void frames(Callback&& callback) {
        int index    = 0;
        // A transport stream cut from a broadcast or a recorder begins anywhere: until its first key frame the decoder has no
        // parameters and refuses every packet. Players skip them; so does this, for at most ten seconds' worth.
        const bool cut_anywhere = std::string_view(format_->iformat->name) == "mpegts";
        int skipped             = 0;
        const auto before_start = [&](int rc) { return cut_anywhere && index == 0 && rc == AVERROR_INVALIDDATA && ++skipped <= 600; };
        auto receive = [&] {
            while (true) {
                const int rc = avcodec_receive_frame(codec_, frame_);
                if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) { return true; }
                if (before_start(rc)) { continue; }
                if (rc < 0) {
                    throw_invalid_media("failed to decode media frame: " + av_error(rc));
                }
                apply_crop();
                const bool keep_decoding = callback(index++, frame_);
                av_frame_unref(frame_);
                if (!keep_decoding) { return false; }
            }
        };
        while (true) {
            if (checkpoint_ && *checkpoint_) { (*checkpoint_)(); } // every packet, selected or not
            const int rc = av_read_frame(format_, packet_);
            throw_if_interrupted();
            if (rc == AVERROR_EOF) { break; }
            if (rc < 0) { throw_invalid_media("failed while reading media: " + av_error(rc)); }
            if (packet_->stream_index == stream_index_) {
                if ((packet_->flags & AV_PKT_FLAG_DISCARD) != 0) { ++hidden_packets_; }
                const int send = avcodec_send_packet(codec_, packet_);
                ++decoded_packets();
                if (send < 0 && send != AVERROR(EAGAIN) && !before_start(send)) {
                    av_packet_unref(packet_);
                    throw_invalid_media("failed to submit media packet: " + av_error(send));
                }
                if (!receive()) {
                    av_packet_unref(packet_);
                    return;
                }
            }
            av_packet_unref(packet_);
        }
        const int flush = avcodec_send_packet(codec_, nullptr);
        if (flush < 0 && flush != AVERROR_EOF) {
            throw_invalid_media("failed to flush media decoder: " + av_error(flush));
        }
        (void)receive();
    }

    // The geometry a viewer shows: the decoded size widened (or heightened) by the sample aspect ratio, the stream's or
    // the frame's (an anamorphic video stores 32 x 32 coded pixels that display 2:1; candidates RX-269). Checked
    // against the pixel budget, before orientation.
    ImageInfo display_size(const AVFrame* frame) const {
        const int width  = frame->width;
        const int height = frame->height;
        if (width <= 0 || height <= 0) { throw_invalid_media("decoded media dimensions are invalid"); }
        ImageInfo info{.width = width, .height = height};
        // A still image keeps its coded geometry (the native PNG path ignores pHYs as well; RX-1426): only a video's
        // sample aspect ratio is part of what a viewer shows.
        const AVRational sar = still_ ? AVRational{0, 1}
                                      : av_guess_sample_aspect_ratio(format_, stream_, const_cast<AVFrame*>(frame));
        if (sar.num > 0 && sar.den > 0 && sar.num != sar.den) {
            constexpr double kMaxSide = static_cast<double>(std::numeric_limits<int>::max());
            if (sar.num > sar.den) {
                const double scaled = round_half_even(static_cast<double>(width) * sar.num / sar.den);
                if (scaled > kMaxSide) { throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit"); }
                info.width = static_cast<int>(scaled);
            } else {
                const double scaled = round_half_even(static_cast<double>(height) * sar.den / sar.num);
                if (scaled > kMaxSide) { throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit"); }
                info.height = static_cast<int>(scaled);
            }
        }
        if (static_cast<std::uint64_t>(info.width) * static_cast<std::uint64_t>(info.height) > max_decoded_pixels_) {
            throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
        }
        return info;
    }

    // The display geometry after the stream's orientation.
    ImageInfo oriented_size(const AVFrame* frame, int orientation) const {
        const ImageInfo info = display_size(frame);
        return orientation >= 5 ? ImageInfo{.width = info.height, .height = info.width} : info;
    }

    // Presentation time of a decoded frame in the stream's time base (AV_NOPTS_VALUE when the container has none).
    static std::int64_t presentation_time(const AVFrame* frame) { return frame->best_effort_timestamp; }

    double time_base_seconds() const { return av_q2d(stream_->time_base); }

    // What a FrameConverter needs of a decoded frame.
    [[nodiscard]] FrameConverter::Picture picture(const AVFrame* frame) const {
        return {.frame = frame, .display = display_size(frame), .webp = webp_codec(codec_->codec_id), .still = still_};
    }

    // On the decoder's own thread (FrameConverter::rgb).
    Image rgb(const AVFrame* frame, int orientation, bool composite_alpha = false, bool keep_alpha = false,
              const std::function<void()>& checkpoint = {},
              const std::array<std::uint8_t, 3>* stored_transparent = nullptr) {
        return converter_.rgb(picture(frame), orientation, composite_alpha, keep_alpha, checkpoint, stored_transparent);
    }

private:
    void open_codec(const AVCodecParameters* parameters, const AVCodec* codec, int threads) {
        // The pixel budget before the decoder allocates a frame: the declared size here, and the decoder's own
        // limit for a frame larger than declared (a 16383 x 16383 WebP would otherwise be allocated first).
        if (parameters->width > 0 && parameters->height > 0 &&
            static_cast<std::uint64_t>(parameters->width) * static_cast<std::uint64_t>(parameters->height) > max_decoded_pixels_) {
            throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
        }
        codec_ = avcodec_alloc_context3(codec);
        if (codec_ == nullptr) { throw std::bad_alloc(); }
        int rc = avcodec_parameters_to_context(codec_, parameters);
        if (rc < 0) { throw_invalid_media("failed to open media codec: " + av_error(rc)); }
        codec_->max_pixels = static_cast<std::int64_t>(std::min<std::uint64_t>(
            max_decoded_pixels_, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())));
        codec_->thread_count = threads;
        if ((rc = avcodec_open2(codec_, codec, nullptr)) < 0) {
            throw_invalid_media("failed to open media codec: " + av_error(rc));
        }
    }

    void apply_crop() {
        if (frame_->crop_top == 0 && frame_->crop_bottom == 0 && frame_->crop_left == 0 && frame_->crop_right == 0) { return; }
        const int crop = av_frame_apply_cropping(frame_, AV_FRAME_CROP_UNALIGNED); // exact rectangle, never widened for alignment
        if (crop < 0) { throw_invalid_media("failed to apply media display crop: " + av_error(crop)); }
    }

    // The tile in packet_: one picture, from a decoder of its own (each tile stream has its own parameters).
    Image read_tile(const AVCodecParameters* parameters, bool pixels) {
        avcodec_free_context(&codec_);
        open_codec(parameters, software_decoder(parameters->codec_id), 1);
        int rc = avcodec_send_packet(codec_, packet_);
        if (rc >= 0) { rc = avcodec_send_packet(codec_, nullptr); }
        if (rc >= 0) { rc = avcodec_receive_frame(codec_, frame_); }
        if (rc < 0) { throw_invalid_media("failed to decode a tile of the picture: " + av_error(rc)); }
        apply_crop();
        // The grid was checked and budgeted on the declared sizes, which are all inspect_image has when it lays out the
        // picture: a tile that decodes to another size would make decode_image disagree, and hold more than was allowed.
        if (frame_->width != parameters->width || frame_->height != parameters->height) {
            throw_invalid_media("a tile of the picture does not have the size the file declares");
        }
        require_supported_colorspace(frame_);
        Image tile;
        if (pixels) {
            tile = rgb(frame_, 1, false, false, checkpoint_ != nullptr ? *checkpoint_ : std::function<void()>{});
        } else {
            const ImageInfo size = display_size(frame_);
            tile.width           = size.width;
            tile.height          = size.height;
        }
        av_frame_unref(frame_);
        return tile;
    }

    // Every constructor failure and the destructor end here. A custom AVIOContext's buffer stays
    // the caller's: neither avformat_close_input (AVFMT_FLAG_CUSTOM_IO) nor avio_context_free
    // frees it, and FFmpeg may have replaced the one passed in, so the context's current buffer is
    // freed.
    void cleanup() noexcept {
        av_frame_free(&frame_);
        av_packet_free(&packet_);
        avcodec_free_context(&codec_);
        if (format_ != nullptr) { avformat_close_input(&format_); }
        if (io_ != nullptr) {
            av_freep(&io_->buffer);
            avio_context_free(&io_);
        }
    }

    AVFormatContext* format_ = nullptr;
    AVIOContext* io_         = nullptr;
    AVCodecContext* codec_   = nullptr;
    AVPacket* packet_        = nullptr;
    int hidden_packets_      = 0;
    AVFrame* frame_          = nullptr;
    AVStream* stream_        = nullptr;
    FrameConverter converter_;
    bool still_              = false;
#if INFERNIX_MEDIA_TILE_GRID
    const AVStreamGroup* grid_ = nullptr; // the primary picture's tiles; format_ owns it
#endif
    BufferCursor cursor_;
    int stream_index_                 = -1;
    std::uint64_t max_decoded_pixels_ = 0;
    const std::function<void()>* checkpoint_ = nullptr;
    std::exception_ptr interrupted_;
    unsigned interrupt_polls_ = 0;
};

// The stream's orientation as an EXIF value (1-8): the display matrix's rotation and reflection (an MP4 flip is a
// matrix with a negative determinant, not a rotation; candidates RX-288), else the legacy "rotate" tag.
// A display matrix's orientation as an EXIF value, or `fallback` for a degenerate matrix. A rotation that is not a
// quarter turn (within 2 degrees) cannot be shown by a right-angle transform: the media is refused rather than shown
// in its stored orientation (DR-700).
int matrix_orientation(const std::int32_t* matrix, int fallback) {
    // The matrix maps a stored point (x, y) to a = m[0], b = m[1], c = m[3], d = m[4]: x' = a x + c y, y' = b x + d y
    // (y down). A negative determinant is a reflection: the horizontal flip is undone first, and the rest is the
    // clockwise rotation theta.
    const double a = matrix[0], b = matrix[1], c = matrix[3], d = matrix[4];
    const double determinant = a * d - b * c;
    if (determinant == 0.0 || !std::isfinite(determinant)) { return fallback; }
    // Only a rotation or reflection (a turn, with any uniform scale) maps onto an EXIF orientation: the images of the
    // two axes must be perpendicular and of one length. A shear or a non-uniform scale would be shown as a plain
    // rotation, so it is refused (RX-883). The tolerance covers a rotation stored in 16.16 fixed point.
    const double x_length = std::hypot(a, b), y_length = std::hypot(c, d);
    constexpr double kTolerance = 1.0 / 128.0;
    if (std::fabs(a * c + b * d) > kTolerance * x_length * y_length ||
        std::fabs(x_length - y_length) > kTolerance * std::max(x_length, y_length)) {
        throw Error(ErrorKind::InvalidInput,
                    "media display matrix is not a rotation or reflection (a shear or non-uniform scale is not supported)");
    }
    const bool reflected = determinant < 0.0;
    const double theta   = reflected ? std::atan2(-b, -a) : std::atan2(b, a);
    double degrees       = theta * 180.0 / 3.14159265358979323846;
    if (degrees < 0.0) { degrees += 360.0; }
    const int quarter = static_cast<int>(round_half_even(degrees / 90.0)) % 4;
    if (std::fabs(degrees - 90.0 * round_half_even(degrees / 90.0)) > 2.0) {
        throw Error(ErrorKind::InvalidInput, "media display rotation of " + std::to_string(std::lround(degrees)) +
                                                 " degrees is not supported (only quarter turns)");
    }
    //                          theta: 0  90  180 270
    constexpr int kRotation[4]   = {1, 6, 3, 8};
    constexpr int kReflection[4] = {2, 7, 4, 5};
    return reflected ? kReflection[quarter] : kRotation[quarter];
}

// A stream's legacy "rotate" tag as an EXIF orientation (1 when it has none).
int legacy_rotate_orientation(const AVStream* stream) {
    int orientation              = 1;
    const AVDictionaryEntry* tag = av_dict_get(stream->metadata, "rotate", nullptr, 0);
    if (tag != nullptr) {
        char* end = nullptr;
        const auto degrees = std::strtod(tag->value, &end);
        if (end == tag->value || !std::isfinite(degrees)) { throw Error(ErrorKind::InvalidInput, "invalid media rotation"); }
        while (std::isspace(static_cast<unsigned char>(*end))) { ++end; }
        if (*end) { throw Error(ErrorKind::InvalidInput, "invalid media rotation"); }
        int rotation = static_cast<int>(round_half_even(std::fmod(degrees, 360.0))) % 360;
        if (rotation < 0) { rotation += 360; }
        if (rotation == 89 || rotation == 91) { rotation = 90; }
        if (rotation == 179 || rotation == 181) { rotation = 180; }
        if (rotation == 269 || rotation == 271) { rotation = 270; }
        if (rotation % 90 != 0 && rotation != 1 && rotation != 359) {
            throw Error(ErrorKind::InvalidInput, "media display rotation of " + std::to_string(rotation) +
                                                     " degrees is not supported (only quarter turns)");
        }
        orientation = rotation == 90 ? 6 : rotation == 180 ? 3 : rotation == 270 ? 8 : 1;
    }
    return orientation;
}

// The stream's display matrix when it has a usable one: a remuxed file whose matrix was corrected may keep an obsolete
// "rotate" tag, which then decides nothing and is not even read (RX-882).
int orientation_of(const AVStream* stream) {
    const AVPacketSideData* side =
        av_packet_side_data_get(stream->codecpar->coded_side_data,
                                stream->codecpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
    if (side != nullptr && side->size >= 9 * sizeof(std::int32_t)) {
        const auto* matrix       = reinterpret_cast<const std::int32_t*>(side->data);
        const double determinant = static_cast<double>(matrix[0]) * matrix[4] - static_cast<double>(matrix[1]) * matrix[3];
        if (determinant != 0.0 && std::isfinite(determinant)) { return matrix_orientation(matrix, 1); }
    }
    return legacy_rotate_orientation(stream);
}

// A decoded frame's orientation: its own display matrix (an H.264 display-orientation SEI, exported on the frame and
// not the stream, DR-834) where it has one, else the stream's.
int frame_orientation(const AVFrame* frame, int stream_orientation) {
    const AVFrameSideData* side = av_frame_get_side_data(frame, AV_FRAME_DATA_DISPLAYMATRIX);
    if (side == nullptr || side->size < 9 * sizeof(std::int32_t)) { return stream_orientation; }
    return matrix_orientation(reinterpret_cast<const std::int32_t*>(side->data), stream_orientation);
}

// A still image's orientation on the FFmpeg path: a PNG's from its eXIf chunk (FFmpeg reports it on the decoded frame,
// not the stream, or not at all in older releases; candidates RX-371), any other format's from its stream.
int still_orientation(std::span<const std::uint8_t> bytes, const Decoder& decoder) {
    if (is_png(bytes)) { return tiff_orientation(png_exif_payload(bytes)); }
    if (const auto webp = webp_exif_payload(bytes); !webp.empty()) { return tiff_orientation(webp); }
    if (decoder.tiled()) {
        const std::int32_t* const matrix = decoder.grid_matrix();
        return matrix != nullptr ? matrix_orientation(matrix, 1) : 1;
    }
    return orientation_of(decoder.stream());
}

// The colour a GIF stores for its first image's transparent index: the first image's graphic control extension names
// the index, its local colour table (else the global one) holds the colour. FFmpeg's GIF decoder replaces that colour
// with white before the frame reaches this file, while Pillow, which the processors' pixels follow, keeps it and drops
// the alpha (RX-1414). Empty when the input is no GIF, has no transparent index, or is malformed (the decoder then
// reports it).
std::optional<std::array<std::uint8_t, 3>> gif_transparent_colour(std::span<const std::uint8_t> bytes) {
    constexpr std::size_t kHeader = 13; // signature, version and the logical screen descriptor
    if (bytes.size() < kHeader || std::memcmp(bytes.data(), "GIF8", 4) != 0 ||
        (bytes[4] != '7' && bytes[4] != '9') || bytes[5] != 'a') {
        return std::nullopt;
    }
    const auto table_bytes = [](std::uint8_t packed) -> std::size_t {
        return (packed & 0x80U) != 0 ? std::size_t{3} << ((packed & 7U) + 1U) : 0;
    };
    const std::size_t global_bytes = table_bytes(bytes[10]);
    const std::size_t global_at    = kHeader;
    std::size_t at                 = global_at + global_bytes;
    int transparent                = -1;
    while (at < bytes.size()) {
        const std::uint8_t introducer = bytes[at++];
        if (introducer == 0x21) { // an extension: a label, then data sub-blocks
            if (at >= bytes.size()) { return std::nullopt; }
            const std::uint8_t label = bytes[at++];
            bool first_block         = true;
            while (at < bytes.size() && bytes[at] != 0) {
                const std::size_t size = bytes[at];
                if (at + 1 + size > bytes.size()) { return std::nullopt; }
                if (first_block && label == 0xF9 && size >= 4) {
                    transparent = (bytes[at + 1] & 1U) != 0 ? static_cast<int>(bytes[at + 4]) : -1;
                }
                first_block = false;
                at += 1 + size;
            }
            ++at; // the block terminator
        } else if (introducer == 0x2C) { // the first image's descriptor
            if (transparent < 0 || at + 9 > bytes.size()) { return std::nullopt; }
            const std::uint8_t packed = bytes[at + 8];
            const std::size_t local   = table_bytes(packed);
            const std::size_t palette = local != 0 ? at + 9 : global_at;
            const std::size_t length  = local != 0 ? local : global_bytes;
            const std::size_t entry   = palette + 3 * static_cast<std::size_t>(transparent);
            if (3 * static_cast<std::size_t>(transparent) + 3 > length || entry + 3 > bytes.size()) {
                return std::nullopt;
            }
            return std::array<std::uint8_t, 3>{bytes[entry], bytes[entry + 1], bytes[entry + 2]};
        } else {
            return std::nullopt; // the trailer or garbage: no image
        }
    }
    return std::nullopt;
}

double fps_of(const AVStream* stream) {
    double fps = av_q2d(stream->avg_frame_rate);
    if (!(fps > 0.0) || !std::isfinite(fps)) { fps = av_q2d(stream->r_frame_rate); }
    return fps > 0.0 && std::isfinite(fps) ? fps : 24.0;
}

// The video packets that a container shows, read without decoding any: nearly always the number of frames (Matroska stores
// none, and with a sound track beside it no duration that is the video's alone). An estimate, which the scan checks.
int count_frames(std::span<const std::uint8_t> input, const Policy& policy) {
    Decoder decoder(input, policy.max_decoded_pixels, &policy.checkpoint, video_threads());
    int count = 0;
    decoder.frames([&](int index, const AVFrame*) {
        if (policy.checkpoint) { policy.checkpoint(); }
        count = index + 1;
        if (count > policy.max_video_source_frames) {
            throw Error(ErrorKind::BudgetExceeded,
                        "video source frame count exceeds processor limit");
        }
        return true;
    });
    return count;
}

std::vector<int> sample_indices(int total, double source_fps, double target_fps, int min_frames,
                                int max_frames) {
    if (total <= 0 || source_fps <= 0.0 || target_fps <= 0.0 || min_frames <= 0 ||
        max_frames < min_frames) {
        throw std::invalid_argument("invalid video sampling configuration");
    }
    // Clamped before the cast (a tiny source rate makes the quotient exceed int).
    const double wanted = static_cast<double>(total) / source_fps * target_fps;
    int count = wanted < static_cast<double>(max_frames) ? static_cast<int>(wanted) : max_frames;
    count     = std::min({std::max(count, min_frames), max_frames, total});
    std::vector<int> indices(static_cast<std::size_t>(count));
    if (count == 1) {
        indices[0] = 0;
        return indices;
    }
    for (int i = 0; i < count; ++i) {
        const double value                   = static_cast<double>(i) * (total - 1) / (count - 1);
        indices[static_cast<std::size_t>(i)] = static_cast<int>(round_half_even(value));
    }
    return indices;
}

struct VideoPlan {
    int total_frames = 0;
    // total_frames came from the container's duration and nominal frame rate, not from a stored or counted number of
    // frames: provisional until the decoder has reached the end (candidates RX-267).
    bool estimated             = false;
    bool hidden_removed        = false; // total_frames leaves out the frames the container hides
    int minimum_frames         = 0;
    double fps                 = 0.0;
    double duration            = 0.0;
    int orientation            = 1;
    double target_fps          = 0.0;
    int min_frames             = 0;
    int max_frames             = 0;
    const VideoFrameSelection* exact_selection = nullptr;
    const VideoFit* fit                        = nullptr;
    std::vector<int> indices;
    // Presentation time in seconds of each retained frame, from the first decoded one; filled by the scan.
    std::vector<double> timestamps;
};

void plan_indices(VideoPlan& plan) {
    if (plan.exact_selection != nullptr) {
        plan.indices = (*plan.exact_selection)(plan.total_frames, plan.fps);
        if (plan.indices.empty() || plan.indices.size() > static_cast<std::size_t>(plan.max_frames) ||
                plan.indices.front() < 0 || plan.indices.back() >= plan.total_frames ||
                !std::is_sorted(plan.indices.begin(), plan.indices.end()) ||
                std::adjacent_find(plan.indices.begin(), plan.indices.end()) != plan.indices.end()) {
            throw std::invalid_argument("invalid custom video frame selection");
        }
    } else {
        plan.indices = sample_indices(plan.total_frames, plan.fps, plan.target_fps, plan.min_frames, plan.max_frames);
    }
    // The scan holds the frames it retains to the pixel limit by their own displayed size: a stream whose size changes
    // has no coded-area lower bound to refuse on before decoding (DR-598; candidates RX-422).
    plan.minimum_frames = plan.exact_selection == nullptr ? std::min(plan.min_frames, plan.total_frames)
                                                          : static_cast<int>(plan.indices.size());
}

VideoPlan make_video_plan(std::span<const std::uint8_t> bytes, const Policy& policy,
                          double target_fps, int min_frames, int max_frames,
                          const VideoFrameSelection* exact_selection = nullptr) {
    Decoder probe(bytes, policy.max_decoded_pixels, &policy.checkpoint);
    VideoPlan plan;
    plan.fps          = fps_of(probe.stream());
    plan.total_frames = probe.stream()->nb_frames > 0 &&
                                probe.stream()->nb_frames <= std::numeric_limits<int>::max()
                            ? static_cast<int>(probe.stream()->nb_frames)
                            : 0;
    plan.duration     = probe.duration_seconds();
    plan.orientation  = orientation_of(probe.stream());
    // The duration limit first, and a frame estimate the int holds: a container's huge duration or frame rate made
    // the cast undefined.
    if (plan.duration > policy.max_video_duration_seconds) {
        throw Error(ErrorKind::BudgetExceeded, "video duration exceeds processor limit");
    }
    if (plan.total_frames == 0) {
        plan.total_frames = probe.shown_packets(); // reads the probe to its end: nothing below reads on from it
        plan.estimated    = plan.total_frames > 0;
    }
    if (plan.total_frames == 0 && plan.duration > 0.0) {
        const double frames = round_half_even(plan.duration * plan.fps);
        plan.total_frames   = frames < static_cast<double>(std::numeric_limits<int>::max()) ? static_cast<int>(frames)
                                                                                           : std::numeric_limits<int>::max();
        plan.estimated      = plan.total_frames > 0;
    }
    if (plan.total_frames == 0) { plan.total_frames = count_frames(bytes, policy); }
    if (plan.total_frames == 0) { throw_invalid_media("video contains no decoded frame"); }
    // A stored or counted number is held to the frame limit now. An estimate is not (a variable-rate clip's exceeds
    // its real count); the scan holds the frames it decodes to the limit.
    if (!plan.estimated && plan.total_frames > policy.max_video_source_frames) {
        throw Error(ErrorKind::BudgetExceeded, "video source frame count exceeds processor limit");
    }
    plan.target_fps   = target_fps;
    plan.min_frames   = min_frames;
    plan.max_frames   = max_frames;
    plan.exact_selection = exact_selection;
    plan_indices(plan);
    return plan;
}

struct VideoScan {
    ImageInfo first_frame;
    ImageInfo fitted; // the kept frames' size under the plan's fit
    int sampled_frames = 0;
    int decoded_frames = 0;
    // Frames the stream holds and the container hides (an MP4 trimmed by a stream copy keeps them behind its edit list);
    // whole once the scan reached the end.
    int hidden_frames = 0;
    // The decoder ran to the end of the stream (the scan did not stop on its last wanted index).
    bool reached_end = false;
};

// Whether the scan showed the planned frame count to be wrong for a reason that is no damage: an estimate the stream does
// not have, or a stored count that includes the frames the container hides. A stream cut short is neither.
bool replans(const VideoPlan& plan, const VideoScan& scan) {
    if (!scan.reached_end || scan.decoded_frames == plan.total_frames) { return false; }
    return plan.estimated || (!plan.hidden_removed && scan.hidden_frames > 0 && scan.hidden_frames < plan.total_frames);
}

// What a scan decodes of a video whose planned frames lie far apart.
struct SparseScan {
    std::vector<std::int64_t> times; // every frame's presentation time, in the order they are shown
    std::vector<Decoder::Need> needs; // by packet
};

// Nothing where the packets do not tell, or where decoding everything costs about the same: a planned frame needs the packets from the last
// clean start before it up to its own.
std::optional<SparseScan> sparse_scan(std::span<const std::uint8_t> bytes, const Policy& policy, const VideoPlan& plan) {
    constexpr int kFewest = 32; // a short clip is decoded sooner than read twice
    if (plan.hidden_removed || plan.total_frames < kFewest || plan.total_frames > policy.max_video_source_frames || plan.indices.empty() ||
        2 * plan.indices.size() > static_cast<std::size_t>(plan.indices.back()) + 1U) {
        return std::nullopt;
    }
    const std::vector<Decoder::PacketMark> marks = Decoder(bytes, policy.max_decoded_pixels, &policy.checkpoint).packet_marks();
    if (marks.size() != static_cast<std::size_t>(plan.total_frames) || !marks.front().clean) { return std::nullopt; }
    std::vector<std::size_t> shown(marks.size()); // the packets in the order their frames are shown
    std::iota(shown.begin(), shown.end(), std::size_t{0});
    std::ranges::sort(shown, {}, [&](std::size_t p) { return marks[p].time; });
    SparseScan out{.needs = std::vector<Decoder::Need>(marks.size(), Decoder::Need::No)};
    out.times.reserve(marks.size());
    for (const std::size_t p : shown) {
        if (!out.times.empty() && out.times.back() == marks[p].time) { return std::nullopt; }
        out.times.push_back(marks[p].time);
    }
    for (const int index : plan.indices) {
        const std::size_t own = shown[static_cast<std::size_t>(index)];
        std::size_t from      = own;
        while (!marks[from].clean || marks[from].time > marks[own].time) {
            if (from-- == 0) { return std::nullopt; }
        }
        for (std::size_t p = from; p < own; ++p) {
            if (out.needs[p] == Decoder::Need::No) { out.needs[p] = Decoder::Need::Reference; }
        }
        out.needs[own] = Decoder::Need::Shown;
    }
    return out;
}

// One pass over the decoder's frames, retaining the planned ones. A suffix it never reaches is accepted once the
// minimum is kept (a container longer than its video, as with a longer audio track). With `sparse` only what the planned frames need is
// decoded; nothing is returned then where the frames are not those that the packets promised.
template <typename Retain>
std::optional<VideoScan> scan_once(std::span<const std::uint8_t> bytes, const Policy& policy, VideoPlan& plan, Retain& retain,
                                   const SparseScan* sparse = nullptr) {
    Decoder decoder(bytes, policy.max_decoded_pixels, &policy.checkpoint, video_threads());
    VideoScan scan;
    std::size_t wanted            = 0;
    std::uint64_t retained_pixels = 0;
    std::int64_t origin           = AV_NOPTS_VALUE;
    bool real_times               = true;
    bool over_budget              = false;
    std::exception_ptr unfit; // the fit refused an estimated number of frames
    std::vector<double> times;
    if (sparse != nullptr) { origin = sparse->times.front(); }
    const auto take = [&](int index, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        scan.decoded_frames = index + 1;
        if (scan.decoded_frames > policy.max_video_source_frames) {
            throw Error(ErrorKind::BudgetExceeded, "video source frame count exceeds processor limit");
        }
        const std::int64_t pts = Decoder::presentation_time(frame);
        if (index == 0) { origin = pts; }
        // The stamped span is evidence of the duration when the container declared none (DR-090).
        if (pts != AV_NOPTS_VALUE && origin != AV_NOPTS_VALUE &&
            static_cast<double>(pts - origin) * decoder.time_base_seconds() > policy.max_video_duration_seconds) {
            throw Error(ErrorKind::BudgetExceeded, "video duration exceeds processor limit");
        }
        if (wanted < plan.indices.size() && index == plan.indices[wanted]) {
            // The frame's own display matrix where it has one (DR-834): its size, budget and pixels all follow it.
            const int orientation = frame_orientation(frame, plan.orientation);
            const ImageInfo info  = decoder.oriented_size(frame, orientation);
            if (plan.fit != nullptr && wanted == 0) {
                try {
                    scan.fitted = plan.fit->size(static_cast<int>(plan.indices.size()), info);
                } catch (...) {
                    if (!plan.estimated) { throw; }
                    unfit = std::current_exception(); // as over_budget: the replan on the real count decides
                    return true;
                }
            }
            const ImageInfo& kept = plan.fit != nullptr ? scan.fitted : info;
            // A fit that rounds a small frame up costs it no more of the budget than the frame itself.
            const auto area = [](const ImageInfo& size) { return static_cast<std::uint64_t>(size.width) * static_cast<std::uint64_t>(size.height); };
            const std::uint64_t pixels = std::min(area(info), area(kept));
            if (retained_pixels > policy.max_decoded_video_pixels ||
                pixels > policy.max_decoded_video_pixels - retained_pixels) {
                if (!plan.estimated) {
                    throw Error(ErrorKind::BudgetExceeded,
                                "sampled source video pixels exceed processor limit");
                }
                // An estimated plan may sample more frames than the stream has: stop retaining and count on, so the
                // replan on the real count decides (candidates RX-422).
                over_budget = true;
                return true;
            }
            retained_pixels += pixels;
            if (wanted == 0) { scan.first_frame = info; }
            // Real presentation times need every retained frame stamped and in order; one without keeps the whole
            // clip on the frame-rate fallback (a mixed list would place frames inconsistently).
            const bool stamped   = pts != AV_NOPTS_VALUE && origin != AV_NOPTS_VALUE;
            const double seconds = stamped ? static_cast<double>(pts - origin) * decoder.time_base_seconds() : 0.0;
            if (!stamped || (!times.empty() && seconds < times.back())) { real_times = false; }
            times.push_back(seconds);
            retain(decoder, frame, orientation, kept);
            ++wanted;
        }
        // An estimated count is verified against the real one: the scan continues past the last wanted frame to the end
        // (RX-588), so an estimate below the real count is replanned too.
        return plan.estimated || wanted != plan.indices.size();
    };
    if (sparse != nullptr) {
        decoder.frames_of(sparse->needs, [&](const AVFrame* frame) {
            const auto at   = std::ranges::lower_bound(sparse->times, Decoder::presentation_time(frame));
            const int index = static_cast<int>(at - sparse->times.begin());
            // A frame with another time, or behind the one that is due: the caller decodes the whole stream.
            if (at == sparse->times.end() || *at != Decoder::presentation_time(frame) || index > plan.indices[wanted]) { return false; }
            return index < plan.indices[wanted] || take(index, frame);
        });
        if (wanted != plan.indices.size()) { return std::nullopt; }
    } else {
        decoder.frames(take);
    }
    scan.reached_end = plan.estimated || wanted != plan.indices.size();
    scan.hidden_frames = decoder.hidden_packets();
    // An estimated count the stream fell short of, or a stored one that counts hidden frames, is replanned by scan_video,
    // not judged here.
    if (replans(plan, scan)) { return scan; }
    if (unfit) { std::rethrow_exception(unfit); }
    if (over_budget) {
        throw Error(ErrorKind::BudgetExceeded, "sampled source video pixels exceed processor limit");
    }
    if (wanted < static_cast<std::size_t>(plan.minimum_frames)) {
        throw_invalid_media("video decoder produced fewer than the minimum sampled frames");
    }
    for (std::size_t index = wanted; index < plan.indices.size(); ++index) {
        if (plan.indices[index] < scan.decoded_frames) {
            throw_invalid_media("video decoder skipped a requested internal frame");
        }
    }
    scan.sampled_frames = static_cast<int>(wanted);
    // Cut to the frames kept, so every caller's timestamps describe the pictures actually sampled (candidates RX-81:
    // a five-frame clip with a 3.5 s audio track kept 5 of 7 planned indices).
    plan.indices.resize(wanted);
    if (real_times) {
        plan.timestamps = std::move(times);
    } else {
        // No usable presentation times: the frame's index over the nominal rate.
        plan.timestamps.clear();
        for (const int index : plan.indices) { plan.timestamps.push_back(static_cast<double>(index) / plan.fps); }
    }
    return scan;
}

// Scans the stream for the planned frames. A frame count that was only estimated (the container stores none) is
// replaced by the decoder's own once the stream ends short of it, and the sampling is planned again on the real count
// (candidates RX-267: a five-frame variable-rate clip estimated at 91 frames kept one of its seven planned targets). A
// stored count that includes hidden frames is planned again without them; what is then missing is damage.
// `reset` discards what `retain` collected before the second pass.
template <typename Retain, typename Reset>
VideoScan scan_video(std::span<const std::uint8_t> bytes, const Policy& policy, VideoPlan& plan, Retain&& retain,
                     Reset&& reset) {
    if (const auto sparse = sparse_scan(bytes, policy, plan)) {
        // Every packet is one shown frame with a time of its own, so a counted number of frames is the real one.
        const bool estimated = std::exchange(plan.estimated, false);
        try {
            if (const auto scan = scan_once(bytes, policy, plan, retain, &*sparse)) { return *scan; }
        } catch (const Error& error) {
            if (error.kind() != ErrorKind::InvalidInput) { throw; } // damage: the whole stream decides what it is
        }
        plan.estimated = estimated;
        reset();
    }
    VideoScan scan = scan_once(bytes, policy, plan, retain).value();
    if (replans(plan, scan)) {
        if (scan.decoded_frames == 0) { throw_invalid_media("video contains no decoded frame"); }
        plan.total_frames   = plan.estimated ? scan.decoded_frames : plan.total_frames - scan.hidden_frames;
        plan.estimated      = false;
        plan.hidden_removed = true;
        plan_indices(plan);
        reset();
        scan = scan_once(bytes, policy, plan, retain).value();
    }
    // The stream ended before the planned frames, and fewer of them have another size: once more, for the kept ones.
    if (plan.fit != nullptr && scan.sampled_frames != 0) {
        const ImageInfo size = plan.fit->size(scan.sampled_frames, scan.first_frame);
        if (size.width != scan.fitted.width || size.height != scan.fitted.height) {
            plan.minimum_frames = scan.sampled_frames;
            reset();
            scan = scan_once(bytes, policy, plan, retain).value();
        }
    }
    return scan;
}

// Threads that convert and resize a video's kept frames beside its decoder's. A minute of 1080p at two frames a second keeps 120, and one
// thread took about as long for them as four decoding threads for all 1,800.
int frame_threads() noexcept { return static_cast<int>(std::clamp(std::thread::hardware_concurrency() / 4U, 1U, 8U)); }

// The kept frames of one scan. Each is converted and resized by one thread, so its pixels do not depend on how many there are, and the
// frames leave in the order they came. What a frame's conversion throws is thrown to the caller, the first frame's first.
class FrameQueue {
public:
    FrameQueue(const Policy& policy, const VideoFit* fit) : policy_(policy), fit_(fit) {}
    ~FrameQueue() {
        {
            const std::lock_guard lock(mutex_);
            closed_ = true;
        }
        changed_.notify_all();
        for (std::thread& thread : threads_) { thread.join(); }
    }
    FrameQueue(const FrameQueue&)            = delete;
    FrameQueue& operator=(const FrameQueue&) = delete;

    // Takes a reference to the decoder's frame. Waits while two frames a thread are pending: each holds a picture of the source's size.
    void add(const FrameConverter::Picture& picture, int orientation, const ImageInfo& size) {
        Job job{.frame = FramePtr(av_frame_clone(picture.frame)), .picture = picture, .orientation = orientation, .size = size};
        if (job.frame == nullptr) { throw std::bad_alloc(); }
        job.picture.frame = job.frame.get();
        const auto most   = static_cast<std::size_t>(frame_threads());
        {
            std::unique_lock lock(mutex_);
            changed_.wait(lock, [&] { return pending_ < 2 * most || failed_ != kNone; });
            if (failed_ != kNone) { rethrow(lock); }
            job.index = images_.size();
            images_.emplace_back();
            jobs_.push_back(std::move(job));
            ++pending_;
        }
        changed_.notify_all();
        if (threads_.size() < most) {
            threads_.reserve(most);
            try {
                threads_.emplace_back([this] { work(); });
            } catch (const std::system_error&) {
                if (threads_.empty()) { throw; } // else those that run do its share
            }
        }
    }

    // Waits for the frames so far.
    void settle() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return pending_ == 0 || failed_ != kNone; });
        if (failed_ != kNone) { rethrow(lock); }
    }

    // Forgets them: the clip is read again.
    void reset() {
        settle();
        images_.clear(); // no thread has a frame
    }

    [[nodiscard]] std::vector<Image> take() {
        settle();
        std::vector<Image> out(std::make_move_iterator(images_.begin()), std::make_move_iterator(images_.end()));
        images_.clear();
        return out;
    }

private:
    struct FreeFrame {
        void operator()(AVFrame* frame) const noexcept { av_frame_free(&frame); }
    };
    using FramePtr = std::unique_ptr<AVFrame, FreeFrame>;
    struct Job {
        FramePtr frame;
        FrameConverter::Picture picture;
        int orientation = 1;
        ImageInfo size;
        std::size_t index = 0;
    };
    static constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

    // The error of the first frame that failed, once those before it are done.
    [[noreturn]] void rethrow(std::unique_lock<std::mutex>& lock) {
        jobs_.clear();
        pending_ = working_;
        changed_.wait(lock, [&] { return working_ == 0; });
        std::rethrow_exception(error_);
    }

    void work() {
        FrameConverter converter;
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock, [&] { return closed_ || !jobs_.empty(); });
            if (closed_) { return; }
            Job job = std::move(jobs_.front());
            jobs_.pop_front();
            ++working_;
            Image& to = images_[job.index]; // a deque: it stays where it is while others are added
            lock.unlock();
            std::exception_ptr error;
            try {
                Image image = converter.rgb(job.picture, job.orientation, true, false, policy_.checkpoint);
                if (fit_ != nullptr) { fit_->resize(image, job.size); }
                to = std::move(image);
            } catch (...) { error = std::current_exception(); }
            job.frame.reset();
            lock.lock();
            --working_;
            --pending_;
            if (error != nullptr && job.index < failed_) {
                failed_ = job.index;
                error_  = error;
            }
            changed_.notify_all();
        }
    }

    const Policy& policy_;
    const VideoFit* fit_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Job> jobs_;
    std::deque<Image> images_;
    std::size_t pending_ = 0, working_ = 0; // frames not done, and of them those a thread has
    std::size_t failed_  = kNone;
    std::exception_ptr error_;
    bool closed_ = false;
    std::vector<std::thread> threads_;
};

// The duration a video reports: the container's, else the frame count over the nominal rate, and never less than the
// presentation time of a frame the scan selected (a sparse variable-rate clip's nominal-rate estimate can fall short of
// it; RX-921). Call after the scan, which fills the timestamps.
double reported_duration(const VideoPlan& plan) {
    const double stated = plan.duration > 0.0 ? plan.duration : static_cast<double>(plan.total_frames) / plan.fps;
    return plan.timestamps.empty() ? stated : std::max(stated, plan.timestamps.back());
}

std::mutex library_log_mutex;
std::shared_ptr<const LibraryLogHandler> library_log_handler;

std::shared_ptr<const LibraryLogHandler> current_library_log_handler() {
    std::lock_guard lock(library_log_mutex);
    return library_log_handler;
}

std::string_view library_log_source(void* context) noexcept {
    if (context == nullptr) { return {}; }
    const AVClass* av_class = *static_cast<const AVClass* const*>(context);
    if (av_class == nullptr || av_class->item_name == nullptr) { return {}; }
    const char* name = av_class->item_name(context);
    return name == nullptr ? std::string_view{} : std::string_view(name);
}

LibraryLogSeverity library_log_severity(int level) noexcept {
    if (level <= AV_LOG_ERROR) { return LibraryLogSeverity::Error; }
    if (level <= AV_LOG_WARNING) { return LibraryLogSeverity::Warning; }
    return LibraryLogSeverity::Info;
}

// FFmpeg may build one line from several calls, so each decoding thread assembles its own; the
// line keeps the source of its first part and the most severe level of any part.
struct PendingLibraryLine {
    std::string text;
    std::string source;
    int level = AV_LOG_QUIET;
};

void forward_library_log(void* context, int level, const char* format, std::va_list args) {
    const std::shared_ptr<const LibraryLogHandler> handler = current_library_log_handler();
    if (!handler) {
        // The default was restored between FFmpeg reading its callback and calling it.
        av_log_default_callback(context, level, format, args);
        return;
    }
    // The high byte carries FFmpeg's colour hint.
    const int severity_level = level & 0xff;
    if (severity_level > av_log_get_level()) { return; }
    thread_local PendingLibraryLine pending;
    try {
        std::array<char, 1024> buffer;
        std::va_list measured;
        va_copy(measured, args);
        const int length = std::vsnprintf(buffer.data(), buffer.size(), format, measured);
        va_end(measured);
        if (length < 0) { return; }
        // The callback's own source and level. A fragment started by an earlier callback keeps its source and the more
        // severe level for the line it completes; the lines that follow in this callback are this callback's (RX-611).
        const std::string current_source(library_log_source(context));
        if (pending.text.empty()) {
            pending.source = current_source;
            pending.level  = severity_level;
        } else {
            pending.level = std::min(pending.level, severity_level);
        }
        if (static_cast<std::size_t>(length) < buffer.size()) {
            pending.text.append(buffer.data(), static_cast<std::size_t>(length));
        } else {
            const std::size_t offset = pending.text.size();
            pending.text.resize(offset + static_cast<std::size_t>(length));
            std::vsnprintf(pending.text.data() + offset, static_cast<std::size_t>(length) + 1,
                           format, args);
        }
        std::size_t start = 0;
        for (std::size_t end = pending.text.find('\n'); end != std::string::npos;
             start = end + 1, end = pending.text.find('\n', start)) {
            std::string_view message(pending.text.data() + start, end - start);
            if (message.ends_with('\r')) { message.remove_suffix(1); }
            const bool first = start == 0;
            if (message.empty()) { continue; }
            (*handler)(LibraryLogLine{.severity = library_log_severity(first ? pending.level : severity_level),
                                      .source   = first ? std::string_view(pending.source) : std::string_view(current_source),
                                      .message  = message});
        }
        if (start != 0) {
            // What remains began in this callback.
            pending.source = current_source;
            pending.level  = severity_level;
        }
        pending.text.erase(0, start);
    } catch (...) {
        // An exception must not unwind through FFmpeg; the line is dropped.
        pending.text.clear();
    }
}

} // namespace

bool tiled_pictures_supported() noexcept { return INFERNIX_MEDIA_TILE_GRID != 0; }

Image join_tiles(const TileGrid& grid, std::span<const Image> tiles, const Policy& policy) {
    std::vector<ImageInfo> sizes(tiles.size());
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        const Image& tile = tiles[i];
        if (tile.width > 0 && tile.height > 0 &&
            tile.rgb.size() == static_cast<std::size_t>(tile.width) * static_cast<std::size_t>(tile.height) * 3U) {
            sizes[i] = {.width = tile.width, .height = tile.height};
        }
    }
    require_tile_grid(grid, sizes, policy.max_decoded_pixels);
    // Only the shown area is built: each tile's part of it is copied to its place, over the background.
    Image out;
    out.width  = grid.width;
    out.height = grid.height;
    const auto width = static_cast<std::size_t>(grid.width);
    out.rgb.resize(width * static_cast<std::size_t>(grid.height) * 3U);
    for (std::size_t i = 0; i < out.rgb.size(); ++i) { out.rgb[i] = grid.background[i % 3]; }
    for (const TilePlacement& place : grid.places) {
        if (policy.checkpoint) { policy.checkpoint(); }
        const Image& tile = tiles[place.tile];
        const std::int64_t x0 = std::max<std::int64_t>(place.x, grid.left);
        const std::int64_t y0 = std::max<std::int64_t>(place.y, grid.top);
        const std::int64_t x1 = std::min(std::int64_t{place.x} + tile.width, std::int64_t{grid.left} + grid.width);
        const std::int64_t y1 = std::min(std::int64_t{place.y} + tile.height, std::int64_t{grid.top} + grid.height);
        if (x1 <= x0) { continue; }
        for (std::int64_t y = y0; y < y1; ++y) {
            if (policy.checkpoint && (y & 15) == 0) { policy.checkpoint(); }
            const auto from = static_cast<std::size_t>((y - place.y) * tile.width + (x0 - place.x));
            const auto to   = static_cast<std::size_t>((y - grid.top) * grid.width + (x0 - grid.left));
            std::copy_n(tile.rgb.data() + 3 * from, 3 * static_cast<std::size_t>(x1 - x0), out.rgb.data() + 3 * to);
        }
    }
    return apply_orientation(std::move(out), grid.orientation, policy.checkpoint);
}

bool animated_webp_supported() noexcept {
    const AVCodecID id = webp_anim_id();
    return id != AV_CODEC_ID_NONE && avcodec_find_decoder(id) != nullptr;
}

ImageInfo inspect_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    if (is_raw_rgb(bytes)) { return raw_rgb_info(bytes, policy.max_decoded_pixels); }
    refuse_unsupported_animated_webp(bytes);
#ifdef INFERNIX_MEDIA_NATIVE_PNG
    if (is_png(bytes)) {
        ImageInfo result = png_image_info(bytes, policy.max_decoded_pixels, policy.checkpoint);
        if (exif_orientation(bytes, policy.checkpoint) >= 5) { std::swap(result.width, result.height); }
        return result;
    }
#endif
    if (is_jpeg(bytes)) {
        ImageInfo result = inspect_jpeg(bytes, policy);
        if (exif_orientation(bytes, policy.checkpoint) >= 5) { std::swap(result.width, result.height); }
        return result;
    }
    const std::vector<std::uint8_t> poster = png_poster_without_animation(bytes);
    if (!poster.empty()) { bytes = poster; }
    Decoder decoder(bytes, policy.max_decoded_pixels, &policy.checkpoint, 1, true);
    const int orientation = still_orientation(bytes, decoder);
    if (decoder.tiled()) {
        const TileGrid grid = decoder.read_grid(orientation, false).layout;
        return orientation >= 5 ? ImageInfo{.width = grid.height, .height = grid.width}
                                : ImageInfo{.width = grid.width, .height = grid.height};
    }
    ImageInfo result;
    decoder.frames([&](int index, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        if (index == 0) {
            result = decoder.oriented_size(frame, orientation);
            return false;
        }
        return true;
    });
    if (result.width == 0 || result.height == 0) {
        throw_invalid_media("image contains no decoded frame");
    }
    return result;
}

std::optional<ImageInfo> read_image_size(std::span<const std::uint8_t> bytes) {
    std::uint32_t width = 0, height = 0;
    if (is_png(bytes)) {
        // The IHDR chunk comes first: its length and type, then the width and the height, big-endian.
        constexpr std::size_t kSize = 16;
        if (bytes.size() < kSize + 8 || std::memcmp(bytes.data() + 12, "IHDR", 4) != 0) { return std::nullopt; }
        const auto be32 = [&](std::size_t at) {
            return std::uint32_t{bytes[at]} << 24U | std::uint32_t{bytes[at + 1]} << 16U |
                   std::uint32_t{bytes[at + 2]} << 8U | std::uint32_t{bytes[at + 3]};
        };
        width  = be32(kSize);
        height = be32(kSize + 4);
    } else if (is_jpeg(bytes)) {
        // The first frame header (SOFn), past the segments before it by their lengths.
        for (std::size_t position = 2; position + 1 < bytes.size() && bytes[position] == 0xff;) {
            const std::uint8_t kind = bytes[position + 1];
            if (kind == 0xff) { // a fill byte before the marker
                ++position;
                continue;
            }
            position += 2;
            if (kind == 0x01 || (kind >= 0xd0 && kind <= 0xd7)) { continue; } // markers without a length
            if (kind == 0xd9 || kind == 0xda || position + 2 > bytes.size()) { break; }
            const std::size_t length = std::size_t{bytes[position]} << 8U | bytes[position + 1];
            if (length < 2 || length > bytes.size() - position) { break; }
            const bool frame = kind >= 0xc0 && kind <= 0xcf && kind != 0xc4 && kind != 0xc8 && kind != 0xcc;
            if (frame) {
                if (length < 7) { break; }
                height = std::uint32_t{bytes[position + 3]} << 8U | bytes[position + 4];
                width  = std::uint32_t{bytes[position + 5]} << 8U | bytes[position + 6];
                break;
            }
            position += length;
        }
    }
    constexpr auto kLargest = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    if (width == 0 || height == 0 || width > kLargest || height > kLargest) { return std::nullopt; }
    if (exif_orientation(bytes) >= 5) { std::swap(width, height); }
    return ImageInfo{.width = static_cast<int>(width), .height = static_cast<int>(height)};
}

ImageInfo size_before_decode(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    const std::optional<ImageInfo> size = read_image_size(bytes);
    if (!size) { return inspect_image(bytes, policy); }
    if (static_cast<std::uint64_t>(size->width) * static_cast<std::uint64_t>(size->height) > policy.max_decoded_pixels) {
        throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
    }
    return *size;
}

VideoInfo inspect_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                        double target_fps, int min_frames, int max_frames, const VideoFit* fit) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    VideoPlan plan       = make_video_plan(bytes, policy, target_fps, min_frames, max_frames);
    plan.fit             = fit;
    const VideoScan scan = scan_video(
        bytes, policy, plan,
        [](Decoder&, const AVFrame* frame, int, const ImageInfo&) { Decoder::require_supported_colorspace(frame); }, [] {});
    VideoInfo out;
    out.width          = scan.first_frame.width;
    out.height         = scan.first_frame.height;
    out.total_frames   = plan.total_frames;
    out.sampled_frames = scan.sampled_frames;
    out.fps            = plan.fps;
    out.duration       = reported_duration(plan);
    out.indices    = std::move(plan.indices);
    out.timestamps = std::move(plan.timestamps);
    return out;
}

Image decode_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    if (is_raw_rgb(bytes)) {
        const ImageInfo info = raw_rgb_info(bytes, policy.max_decoded_pixels);
        return Image{.width = info.width,
                     .height = info.height,
                     .rgb    = std::vector<std::uint8_t>(bytes.begin() + kRawRgbHeaderBytes, bytes.end())};
    }
    refuse_unsupported_animated_webp(bytes);
    // Some FFmpeg builds (the Windows vcpkg tree) ship without the png decoder; the
    // native path decodes png directly so those builds accept png images too.
#ifdef INFERNIX_MEDIA_NATIVE_PNG
    if (is_png(bytes)) {
        return apply_orientation(decode_png(bytes, policy.max_decoded_pixels, policy.keep_alpha, policy.checkpoint),
                                 exif_orientation(bytes, policy.checkpoint), policy.checkpoint);
    }
#endif
    // JPEG through libjpeg with Pillow's settings, so the pixels equal the reference processors';
    // other formats through FFmpeg.
    if (is_jpeg(bytes)) {
        return apply_orientation(decode_jpeg(bytes, policy), exif_orientation(bytes, policy.checkpoint), policy.checkpoint);
    }
    const std::vector<std::uint8_t> poster = png_poster_without_animation(bytes);
    if (!poster.empty()) { bytes = poster; }
    Decoder decoder(bytes, policy.max_decoded_pixels, &policy.checkpoint, 1, true);
    const int orientation = still_orientation(bytes, decoder);
    if (decoder.tiled()) {
        const GridPicture grid = decoder.read_grid(orientation, true);
        return join_tiles(grid.layout, grid.tiles, policy);
    }
    Image result;
    const auto gif_transparent = gif_transparent_colour(bytes);
    decoder.frames([&](int index, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        if (index == 0) {
            result = decoder.rgb(frame, orientation, false, policy.keep_alpha, policy.checkpoint,
                                 gif_transparent ? &*gif_transparent : nullptr);
            return false;
        }
        return true;
    });
    if (result.rgb.empty()) { throw_invalid_media("image contains no decoded frame"); }
    return result;
}

namespace {

Video decode_video_with_plan(std::span<const std::uint8_t> bytes, const Policy& policy, double target_fps,
                             int min_frames, int max_frames, const VideoFrameSelection* exact_selection,
                             const VideoFit* fit) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    VideoPlan plan = make_video_plan(bytes, policy, target_fps, min_frames, max_frames, exact_selection);
    Video out;
    FrameQueue frames(policy, fit);
    // A processor's size rule may keep what its resize reads (Muse's layout): it never runs beside one.
    VideoFit alone;
    if (fit != nullptr) {
        alone.size = [&](int count, const ImageInfo& first) {
            frames.settle();
            return fit->size(count, first);
        };
        plan.fit = &alone;
    }
    const VideoScan scan = scan_video(
        bytes, policy, plan,
        [&](Decoder& decoder, const AVFrame* frame, int orientation, const ImageInfo& size) {
            frames.add(decoder.picture(frame), orientation, size);
        },
        [&] { frames.reset(); });
    out.frames       = frames.take();
    out.total_frames = plan.total_frames;
    out.fps          = plan.fps;
    out.duration     = reported_duration(plan);
    out.width      = scan.first_frame.width;
    out.height     = scan.first_frame.height;
    out.indices    = std::move(plan.indices);
    out.timestamps = std::move(plan.timestamps);
    return out;
}

} // namespace

std::uint64_t testing::video_packets_decoded() noexcept { return Decoder::decoded_packets(); }

Video decode_video(std::span<const std::uint8_t> bytes, const Policy& policy, double target_fps,
                   int min_frames, int max_frames, const VideoFit* fit) {
    return decode_video_with_plan(bytes, policy, target_fps, min_frames, max_frames, nullptr, fit);
}

Video decode_selected_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                            const VideoFrameSelection& select, int max_frames, const VideoFit* fit) {
    if (!select || max_frames < 1 || max_frames > policy.max_video_source_frames) {
        throw std::invalid_argument("invalid custom video frame-selection budget");
    }
    return decode_video_with_plan(bytes, policy, 0.0, 1, max_frames, &select, fit);
}

std::vector<std::uint8_t> encode_raw_rgb(int width, int height, std::span<const std::uint8_t> rgb) {
    if (width <= 0 || height <= 0 || static_cast<std::uint32_t>(width) > kRawRgbMaxSide ||
        static_cast<std::uint32_t>(height) > kRawRgbMaxSide ||
        rgb.size() != static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3U) {
        throw std::invalid_argument("raw RGB pixels do not match their dimensions");
    }
    std::vector<std::uint8_t> bytes(kRawRgbHeaderBytes + rgb.size());
    std::copy(kRawRgbMagic.begin(), kRawRgbMagic.end(), bytes.begin());
    for (int i = 0; i < 4; ++i) {
        bytes[8 + i]  = static_cast<std::uint8_t>(static_cast<std::uint32_t>(width) >> (8 * i));
        bytes[12 + i] = static_cast<std::uint8_t>(static_cast<std::uint32_t>(height) >> (8 * i));
    }
    std::copy(rgb.begin(), rgb.end(), bytes.begin() + kRawRgbHeaderBytes);
    return bytes;
}

LibraryLogHandler set_library_log_handler(LibraryLogHandler handler) {
    std::shared_ptr<const LibraryLogHandler> installed;
    if (handler) { installed = std::make_shared<const LibraryLogHandler>(std::move(handler)); }
    std::shared_ptr<const LibraryLogHandler> previous;
    {
        // FFmpeg's callback changes under the same lock, so concurrent owners cannot leave it
        // disagreeing with the installed handler.
        std::lock_guard lock(library_log_mutex);
        previous = std::exchange(library_log_handler, installed);
        av_log_set_callback(installed ? forward_library_log : av_log_default_callback);
    }
    return previous ? *previous : LibraryLogHandler{};
}

} // namespace infernix::media::decode
