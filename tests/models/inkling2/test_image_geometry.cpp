// Inkling 2's image geometry probe (frontend/image.h): its checkpoint runs through the decoder's JPEG scanline and
// native PNG chunk walks, so a cancellation after the caller's own per-image check stops the probe (candidates RX-423),
// and an unthrowing checkpoint leaves the geometry as the uncontrolled call's (CPU only).

#include "models/inkling2/frontend/image.h"

#include "fixtures/media/jpeg.h"

#include <cstdint>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "png_fixtures_generated.h"

namespace {

namespace ink = infernix::models::inkling2;

struct Cancelled {};

std::vector<std::uint8_t> decode_base64(std::string_view text) {
    static const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<std::uint8_t> out;
    std::uint32_t buffer = 0;
    int bits             = 0;
    for (const char c : text) {
        const auto at = alphabet.find(c);
        if (at == std::string::npos) { continue; }
        buffer = (buffer << 6) | static_cast<std::uint32_t>(at);
        if ((bits += 6) >= 8) { out.push_back(static_cast<std::uint8_t>((buffer >> (bits -= 8)) & 0xFF)); }
    }
    return out;
}

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

infernix::OwnedMedia image_of(std::vector<std::uint8_t> bytes) {
    infernix::OwnedMedia media;
    media.kind  = infernix::MediaKind::Image;
    media.bytes = std::move(bytes);
    return media;
}

void check_probe(const char* name, const infernix::OwnedMedia& media, int width, int height) {
    // The uncontrolled call and a counting checkpoint give the same geometry; the probe reads the checkpoint more than
    // once (the entry's, then the walk's).
    const infernix::MediaGeometry plain = ink::image_geometry(media);
    require(plain.width == width && plain.height == height, std::string(name) + ": geometry");
    int reads = 0;
    const infernix::MediaGeometry counted = ink::image_geometry(media, [&] { ++reads; });
    require(counted.width == width && counted.height == height, std::string(name) + ": geometry under a checkpoint");
    require(reads >= 3, std::string(name) + ": the probe walk reads the checkpoint (" + std::to_string(reads) + ")");

    // A cancellation raised after the entry's check (the second read) ends the probe.
    int seen = 0;
    try {
        (void)ink::image_geometry(media, [&] {
            if (++seen == 2) { throw Cancelled{}; }
        });
        throw std::runtime_error(std::string(name) + ": a cancellation inside the probe was ignored");
    } catch (const Cancelled&) {}
    require(seen == 2, std::string(name) + ": the probe stopped at the cancelling read");
}

} // namespace

// DR-007: the low-detail long-side cap bounds the aligned canvas: a 512-pixel source of 40-pixel cells is 13 cells wide
// unscaled (520 pixels), so it is downscaled to 12 (480), as 481 and 513 are; 480 fits and is left alone.
void check_long_side_cap() {
    ink::VisionConfig config;
    config.patch_size = 20;
    config.merge      = 2;
    for (const std::int32_t width : {480, 481, 512, 513}) {
        const auto cells = ink::image_cells(width, width, config, 100000, 512);
        require(cells.cols == 12 && cells.rows == 12, "a " + std::to_string(width) + "-pixel image under the 512 cap was " +
                                                              std::to_string(cells.cols) + " x " + std::to_string(cells.rows) + " cells");
        require(cells.resized == (width != 480), "resize flag at width " + std::to_string(width));
    }
}

// IC-D365: a picture whose side is past what the resize takes is refused as a request's error, as every other picture is.
void check_an_endless_picture_is_refused() {
    ink::VisionConfig config;
    config.patch_size = 20;
    config.merge      = 2;
    constexpr int kSide = 300000;
    const std::string head = "P6\n" + std::to_string(kSide) + " 1\n255\n";
    std::vector<std::uint8_t> bytes(head.begin(), head.end());
    bytes.resize(bytes.size() + 3U * kSide, 128);
    infernix::OwnedMedia media = image_of(std::move(bytes));
    media.image_max_long_side  = 512;
    try {
        (void)ink::process_image(media, config, 32768);
        throw std::runtime_error("a picture of 300,000 pixels in a row was resized");
    } catch (const infernix::RequestError& error) {
        require(error.kind() == infernix::RequestErrorKind::MediaBudgetExceeded, "an endless picture has another error");
    }
}

int main() {
    try {
        check_long_side_cap();
        check_an_endless_picture_is_refused();
        const auto& jpeg = jpeg_fixtures::cases[0];
        check_probe("jpeg", image_of(decode_base64(jpeg.encoded)), jpeg.width, jpeg.height);
#ifdef INFERNIX_MEDIA_NATIVE_PNG
        check_probe("png", image_of({std::begin(png_rgb8), std::end(png_rgb8)}), 4, 2);
#endif
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
