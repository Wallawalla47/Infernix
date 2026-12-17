#include "media/pdf/pdf.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {
namespace pdf = infernix::media::pdf;

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// RX-567: the scale cap holds on both sides, against the minimum area too; a page that cannot satisfy both renders none.
void test_render_size_scale_cap() {
    pdf::RenderPolicy policy;
    policy.max_pixels      = 4'000'000;
    policy.min_pixels      = 1024;
    policy.edge_multiple   = 1;
    policy.max_points_scale = 2.0;
    expect(pdf::render_size(10.0, 10.0, policy) == pdf::RenderSize{}, "a 10 x 10 point page reached 1,024 pixels past the scale cap");
    policy.min_pixels = 30'000; // 100 x 100 points: 1.74 pixels per point is within the cap of 2
    const pdf::RenderSize fits = pdf::render_size(100.0, 100.0, policy);
    expect(fits.width > 0 && fits.width <= 200 && fits.height > 0 && fits.height <= 200 &&
               static_cast<long long>(fits.width) * fits.height >= 30'000,
           "a page whose minimum area fits under the cap lost it");
    policy.min_pixels = 62'500; // would need 2.5 pixels per point
    expect(pdf::render_size(100.0, 100.0, policy) == pdf::RenderSize{}, "the minimum area was met past the scale cap");
    // An ordinary page is unchanged: the pixel budget, not the cap, limits it.
    pdf::RenderPolicy ordinary;
    ordinary.max_pixels    = 1'000'000;
    ordinary.edge_multiple = 28;
    const pdf::RenderSize page = pdf::render_size(612.0, 792.0, ordinary);
    expect(page.width == 868 && page.height == 1120, "an ordinary page changed size");
}

// RX-586: the page-text policy removes C0, DEL and C1 controls and the noncharacters of every plane.
void test_page_text_controls() {
    const std::vector<std::uint16_t> units = {
        'a', 0x0085, 0x009B, 'b', 0x007F, 0x0001, '\t', 'c', '\r', '\n', 'd', '\r', 'e',
        0xFDD0, 0xFDEF, 0xFFFE, 0xFFFF, 0xFEFF, 0xD83F, 0xDFFE, 0xDBFF, 0xDFFF, // U+1FFFE, U+10FFFF
        'f', 0xD800, 'g',   // an unpaired surrogate
        0x00E9, 0xD83D, 0xDE00 // e acute and U+1F600
    };
    const std::string expected = std::string("ab\tc\nd\nef") + "\xEF\xBF\xBD" + "g" + "\xC3\xA9" + "\xF0\x9F\x98\x80";
    expect(pdf::page_text_from_utf16(units) == expected, "page text kept a C1 control or a noncharacter, or changed other text");
}

} // namespace

int main() {
    try {
        test_render_size_scale_cap();
        test_page_text_controls();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
