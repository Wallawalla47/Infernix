#include "media/pdf/pdf.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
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

// A PDF of `objects` (each the body of object 1, 2, ...) with a correct cross-reference table.
std::vector<std::uint8_t> make_pdf(const std::vector<std::string>& objects) {
    std::string out = "%PDF-1.7\n";
    std::vector<std::size_t> offsets;
    for (std::size_t index = 0; index < objects.size(); ++index) {
        offsets.push_back(out.size());
        out += std::to_string(index + 1) + " 0 obj\n" + objects[index] + "\nendobj\n";
    }
    const std::size_t xref = out.size();
    out += "xref\n0 " + std::to_string(objects.size() + 1) + "\n0000000000 65535 f \n";
    for (const std::size_t offset : offsets) {
        std::string number = std::to_string(offset);
        out += std::string(10 - number.size(), '0') + number + " 00000 n \n";
    }
    out += "trailer\n<< /Size " + std::to_string(objects.size() + 1) + " /Root 1 0 R >>\nstartxref\n" +
           std::to_string(xref) + "\n%%EOF\n";
    return {out.begin(), out.end()};
}

// DR-571: a filled text field with no stored appearance (NeedAppearances) shows in the page text and the render.
void test_filled_form_field() {
    if (!pdf::available()) { return; }
    const std::vector<std::uint8_t> bytes = make_pdf({
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /NeedAppearances true "
        "/DA (/Helv 24 Tf 0 g) /DR << /Font << /Helv 5 0 R >> >> >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Annots [4 0 R] /Contents 6 0 R /Resources << >> >>",
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (Ada Lovelace) /Rect [10 30 190 70] /P 3 0 R /F 4 "
        "/DA (/Helv 24 Tf 0 g) >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        "<< /Length 0 >>\nstream\n\nendstream",
    });
    const std::vector<pdf::PageText> pages = pdf::read_text(bytes, 4);
    expect(pages.size() == 1 && pages[0].text.find("Ada Lovelace") != std::string::npos,
           "a filled form field's value is missing from the page text");
    const std::array<pdf::RenderRequest, 1> request{pdf::RenderRequest{.number = 1, .size = {200, 100}}};
    const std::vector<pdf::RenderedPage> rendered = pdf::render(bytes, request);
    std::size_t dark = 0;
    if (rendered.size() == 1) {
        for (std::size_t index = 0; index + 2 < rendered[0].rgb.size(); index += 3) {
            if (rendered[0].rgb[index] < 128 && rendered[0].rgb[index + 1] < 128 && rendered[0].rgb[index + 2] < 128) {
                ++dark;
            }
        }
    }
    expect(dark > 50, "a filled form field's value is not drawn in the rendered page (" + std::to_string(dark) +
                          " dark pixels)");
}

// One slow page of another document does not hold a request past its deadline: it looks at its checkpoint while it waits for PDFium.
void test_waiting_behind_a_slow_page() {
    if (!pdf::available()) { return; }
    std::string text = "BT /F 1 Tf ";
    for (int line = 0; line < 240'000; ++line) { text += "1 0 0 1 " + std::to_string(line % 600) + " " + std::to_string(line % 790) + " Tm (word) Tj "; }
    text += "ET";
    const std::vector<std::uint8_t> slow = make_pdf({
        "<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F 5 0 R >> >> >>",
        "<< /Length " + std::to_string(text.size()) + " >>\nstream\n" + text + "\nendstream", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"});
    using Clock = std::chrono::steady_clock;
    std::atomic<bool> reading{false}, read{false};
    Clock::duration page{};
    bool refused = false;
    std::thread first([&] {
        const auto begin = Clock::now();
        try { (void)pdf::read_text(slow, 4, [&] { reading = true; }); }
        catch (const pdf::Error& e) { refused = e.kind() == pdf::ErrorKind::TextLimit; }
        page = Clock::now() - begin;
        read = true;
    });
    while (!reading) { std::this_thread::yield(); }
    std::this_thread::sleep_for(std::chrono::milliseconds(5)); // it is in its page now
    bool gave_up = false, before_the_page_ended = false;
    try {
        (void)pdf::read_text(slow, 4, [] { throw std::runtime_error("the deadline has passed"); });
    } catch (const std::runtime_error&) {
        gave_up               = true;
        before_the_page_ended = !read;
    }
    first.join();
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(page).count();
    std::cout << "the slow page took " << took << " ms\n";
    expect(gave_up, "a request past its deadline read its document");
    if (took > 200) { expect(before_the_page_ended, "a request past its deadline waited for another document's page"); }
    expect(refused, "excessive page text was accepted");
    // The following form test must acquire the same lock and extract text normally.
}

} // namespace

int main() {
    try {
        test_waiting_behind_a_slow_page();
        test_render_size_scale_cap();
        test_page_text_controls();
        test_filled_form_field();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
