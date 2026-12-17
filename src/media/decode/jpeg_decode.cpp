#include "media/decode/jpeg_decode.h"

// jpeglib.h needs size_t and FILE declared before it.
#include <cstddef>
#include <cstdio>

extern "C" {
#include <jpeglib.h>
#include <jerror.h>
}

#include <array>
#include <csetjmp>
#include <exception>
#include <functional>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace infernix::media::decode {
namespace {

struct JpegError {
    jpeg_error_mgr manager{};
    std::jmp_buf jump;
    std::array<char, JMSG_LENGTH_MAX> message{};
    // The request checkpoint, polled by libjpeg's progress monitor while it consumes the scans of a progressive image
    // (DR-265); what it threw, kept until the longjmp has returned to the C++ frame that rethrows it.
    const std::function<void()>* checkpoint = nullptr;
    std::exception_ptr cancelled;
};

void jpeg_failure(j_common_ptr decoder) {
    auto& error = *reinterpret_cast<JpegError*>(decoder->err);
    error.manager.format_message(decoder, error.message.data());
    std::longjmp(error.jump, 1);
}

// libjpeg's warnings are recoverable corrupt-data notices, which Pillow ignores too, except a
// premature end of data: libjpeg would pad the image with grey rows, while Pillow rejects a
// truncated image.
void jpeg_message(j_common_ptr decoder, int level) {
    if (level < 0 && decoder->err->msg_code == JWRN_JPEG_EOF) { jpeg_failure(decoder); }
}

// Called by libjpeg between the input rows of a multi-scan (progressive) image, inside jpeg_start_decompress. An
// exception must not unwind through libjpeg's C frames: it is kept and the call is abandoned the way an error is.
void jpeg_progress(j_common_ptr decoder) {
    auto& error = *reinterpret_cast<JpegError*>(decoder->err);
    if (error.checkpoint == nullptr || !*error.checkpoint) { return; }
    bool cancelled = false;
    try {
        (*error.checkpoint)();
    } catch (...) {
        error.cancelled = std::current_exception();
        cancelled       = true;
    }
    if (cancelled) { std::longjmp(error.jump, 1); }
}

struct JpegState {
    jpeg_decompress_struct decoder{};
    jpeg_progress_mgr progress{};
    JpegError error;

    ~JpegState() { jpeg_destroy_decompress(&decoder); }
};

class JpegDecoder {
public:
    JpegDecoder(std::span<const std::uint8_t> bytes, const Policy& policy)
        : state_(std::make_unique<JpegState>()), policy_(policy) {
        auto& decoder             = state_->decoder;
        decoder.err               = jpeg_std_error(&state_->error.manager);
        decoder.err->error_exit   = jpeg_failure;
        decoder.err->emit_message = jpeg_message;
        state_->error.checkpoint     = &policy.checkpoint;
        state_->progress.progress_monitor = jpeg_progress;
        // libjpeg takes the size as unsigned long, 32 bits on Windows.
        if (bytes.size() > std::numeric_limits<unsigned long>::max()) {
            throw Error(ErrorKind::BudgetExceeded, "media bytes exceed byte limit");
        }
        call([&] { jpeg_create_decompress(&decoder); });
        decoder.progress = &state_->progress; // set after creation: jpeg_create_decompress clears the structure
        call([&] { jpeg_mem_src(&decoder, bytes.data(), static_cast<unsigned long>(bytes.size())); });
        if (call([&] { return jpeg_read_header(&decoder, TRUE); }) != JPEG_HEADER_OK) {
            throw Error(ErrorKind::InvalidInput, "JPEG contains no image");
        }
        if (decoder.image_width == 0 || decoder.image_height == 0 ||
            decoder.image_width > static_cast<JDIMENSION>(std::numeric_limits<int>::max()) ||
            decoder.image_height > static_cast<JDIMENSION>(std::numeric_limits<int>::max())) {
            throw Error(ErrorKind::InvalidInput, "decoded JPEG dimensions are invalid");
        }
        const auto pixels =
            static_cast<std::uint64_t>(decoder.image_width) * decoder.image_height;
        if (pixels > policy.max_decoded_pixels ||
            pixels > std::numeric_limits<std::size_t>::max() / 4) {
            throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
        }
        geometry_ = {.width  = static_cast<int>(decoder.image_width),
                     .height = static_cast<int>(decoder.image_height)};
        switch (decoder.jpeg_color_space) {
        case JCS_GRAYSCALE:
        case JCS_RGB:
        case JCS_YCbCr:
            break;
        case JCS_CMYK:
        case JCS_YCCK:
            cmyk_ = true;
            break;
        default:
            throw Error(ErrorKind::InvalidInput, "unsupported JPEG color space");
        }
        // Pillow's JpegDecode settings at draft-free full size.
        decoder.scale_num           = 1;
        decoder.scale_denom         = 1;
        decoder.dct_method          = JDCT_ISLOW;
        decoder.do_fancy_upsampling = TRUE;
        decoder.quantize_colors     = FALSE;
    }

    ImageInfo inspect() {
        start(cmyk_ ? JCS_CMYK : JCS_GRAYSCALE);
        const auto& decoder = state_->decoder;
        std::vector<std::uint8_t> row(static_cast<std::size_t>(geometry_.width) *
                                      static_cast<std::size_t>(decoder.output_components));
        while (decoder.output_scanline < decoder.output_height) { read_row(row.data()); }
        finish();
        return geometry_;
    }

    Image decode() {
        start(cmyk_ ? JCS_CMYK : JCS_RGB);
        const auto& decoder = state_->decoder;
        Image image{.width = geometry_.width, .height = geometry_.height, .rgb = {}};
        const auto stride = static_cast<std::size_t>(geometry_.width) * 3;
        image.rgb.resize(stride * static_cast<std::size_t>(geometry_.height));
        std::vector<std::uint8_t> cmyk_row;
        if (cmyk_) { cmyk_row.resize(static_cast<std::size_t>(geometry_.width) * 4); }
        while (decoder.output_scanline < decoder.output_height) {
            std::uint8_t* destination =
                image.rgb.data() + static_cast<std::size_t>(decoder.output_scanline) * stride;
            read_row(cmyk_ ? cmyk_row.data() : destination);
            if (cmyk_) {
                // Pillow decodes JPEG CMYK as inverted (CMYK;I) samples and converts them to RGB
                // as c * k / 255 per channel, rounded.
                for (int x = 0; x < geometry_.width; ++x) {
                    const std::uint8_t* source = cmyk_row.data() + static_cast<std::size_t>(x) * 4;
                    for (int c = 0; c < 3; ++c) {
                        destination[static_cast<std::size_t>(x) * 3 + c] =
                            static_cast<std::uint8_t>((source[c] * source[3] + 127) / 255);
                    }
                }
            }
        }
        finish();
        return image;
    }

private:
    // Runs one libjpeg call. Only that call can longjmp back into this frame, and no C++ object
    // with a destructor lives between setjmp and the call; the error becomes an exception here.
    template <typename Function>
    std::invoke_result_t<Function> call(Function&& function) {
        if (setjmp(state_->error.jump) != 0) {
            if (state_->error.cancelled) { std::rethrow_exception(std::exchange(state_->error.cancelled, nullptr)); }
            if (state_->error.manager.msg_code == JERR_OUT_OF_MEMORY) { throw std::bad_alloc(); }
            throw Error(ErrorKind::InvalidInput,
                        std::string("failed to decode JPEG: ") + state_->error.message.data());
        }
        return function();
    }

    void checkpoint() const {
        if (policy_.checkpoint) { policy_.checkpoint(); }
    }

    void start(J_COLOR_SPACE color_space) {
        checkpoint();
        state_->decoder.out_color_space = color_space;
        if (!call([&] { return jpeg_start_decompress(&state_->decoder); })) {
            throw Error(ErrorKind::InvalidInput, "incomplete JPEG image");
        }
    }

    void read_row(std::uint8_t* row) {
        checkpoint();
        JSAMPROW rows[1] = {row};
        if (call([&] { return jpeg_read_scanlines(&state_->decoder, rows, 1); }) != 1) {
            throw Error(ErrorKind::InvalidInput, "incomplete JPEG scanline");
        }
    }

    void finish() {
        checkpoint();
        if (!call([&] { return jpeg_finish_decompress(&state_->decoder); })) {
            throw Error(ErrorKind::InvalidInput, "incomplete JPEG image");
        }
    }

    std::unique_ptr<JpegState> state_;
    const Policy& policy_;
    ImageInfo geometry_;
    bool cmyk_ = false;
};

} // namespace

bool is_jpeg(std::span<const std::uint8_t> bytes) {
    return bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8;
}

ImageInfo inspect_jpeg(std::span<const std::uint8_t> bytes, const Policy& policy) {
    return JpegDecoder(bytes, policy).inspect();
}

Image decode_jpeg(std::span<const std::uint8_t> bytes, const Policy& policy) {
    return JpegDecoder(bytes, policy).decode();
}

} // namespace infernix::media::decode
