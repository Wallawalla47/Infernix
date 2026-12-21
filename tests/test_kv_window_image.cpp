// The rows of an exact recent-key window a snapshot keeps (core/kv_window_image.h): copied out by its runs and back into
// a window of another history, every row a query resumed at the frontier reads exactly is the source's, and no other row
// changes. The Device copies of the same runs are the state-image tests'.
#include "core/kv_window_image.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix;

namespace {

constexpr int kSlots = 1088, kSinks = 64, kRing = 1024, kRecent = 768; // the window's documented geometry
constexpr std::array<int, 5> kRowBytes{256, 256, 8, 8, 8};             // K codes, V codes, K and V scales, tags

int slot_of(int position) { return position < kSinks ? position : kSinks + position % kRing; }

struct Window {
    Window(int heads, std::uint32_t seed) : heads(heads) {
        std::mt19937 rng(seed);
        for (std::size_t p = 0; p < 5; ++p) {
            planes[p].resize(static_cast<std::size_t>(kRowBytes[p]) * kSlots * heads);
            for (auto& b : planes[p]) { b = static_cast<std::uint8_t>(rng()); }
        }
    }
    PagedKVWindowView view() {
        return {.k_codes  = Tensor(planes[0].data(), DType::I8, {256, kSlots, heads, 1}),
                .v_codes  = Tensor(planes[1].data(), DType::I8, {256, kSlots, heads, 1}),
                .k_scales = Tensor(planes[2].data(), DType::FP16, {4, kSlots, heads, 1}),
                .v_scales = Tensor(planes[3].data(), DType::FP16, {4, kSlots, heads, 1}),
                .tags     = Tensor(planes[4].data(), DType::I32, {2, kSlots, heads, 1}),
                .slots    = {}};
    }
    int heads;
    std::array<std::vector<std::uint8_t>, 5> planes;
};

int run_case(int heads, int frontier) {
    Window source(heads, 100U + static_cast<std::uint32_t>(frontier)), target(heads, 900U);
    const Window before = target;
    std::vector<std::uint8_t> image(kv_window_image_bytes(heads)), written(image.size(), 0);
    const auto fail = [&](const char* what) {
        std::cerr << "heads " << heads << " frontier " << frontier << ": " << what << '\n';
        return 1;
    };
    for (const KVWindowImageRun& run : kv_window_image_runs(source.view(), static_cast<std::uint32_t>(frontier))) {
        if (run.bytes == 0 || run.offset + run.bytes > image.size()) { return fail("a run is outside the image"); }
        std::memcpy(image.data() + run.offset, run.window, run.bytes);
        for (std::size_t b = run.offset; b < run.offset + run.bytes; ++b) {
            if (written[b]++ != 0) { return fail("two runs share image bytes"); } // a batch's copies run in any order
        }
    }
    for (const KVWindowImageRun& run : kv_window_image_runs(target.view(), static_cast<std::uint32_t>(frontier))) {
        std::memcpy(run.window, image.data() + run.offset, run.bytes);
    }

    // Keys a query at F - 1 (MTP) or later reads exactly, and the rows the image holds: the sinks and the 769 before F.
    std::vector<bool> needed(kSlots, false), kept(kSlots, false);
    for (int query = std::max(0, frontier - 1); query <= frontier + 300; ++query) {
        for (int key = 0; key < std::min(query, frontier); ++key) {
            if (key < kSinks || key >= query - kRecent) { needed[static_cast<std::size_t>(slot_of(key))] = true; }
        }
    }
    for (int s = 0; s < kSinks; ++s) { kept[static_cast<std::size_t>(s)] = true; }
    for (int position = frontier - kRecent - 1; position < frontier; ++position) {
        kept[static_cast<std::size_t>(kSinks + ((position % kRing) + kRing) % kRing)] = true;
    }
    for (std::size_t p = 0; p < 5; ++p) {
        for (int row = 0; row < heads * kSlots; ++row) {
            const auto slot   = static_cast<std::size_t>(row % kSlots);
            const auto at     = static_cast<std::ptrdiff_t>(row) * kRowBytes[p];
            const auto& want  = kept[slot] ? source.planes[p] : before.planes[p];
            const auto& after = target.planes[p];
            if (needed[slot] && !kept[slot]) { return fail("a readable row is not in the image"); }
            if (!std::equal(after.begin() + at, after.begin() + at + kRowBytes[p], want.begin() + at)) {
                return fail("a row differs after the restore");
            }
        }
    }
    return 0;
}

int rejects(const char* what, PagedKVWindowView view) {
    try {
        (void)kv_window_image_runs(view, 5);
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << "accepted " << what << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    for (const int heads : {1, 2, 4}) { // Nano, Qwen4, Qwen3.8-27B
        // Below the sinks' end, below the window's reach, around the ring's wrap, and the last position.
        for (const int frontier : {0, 1, 64, 65, 768, 769, 833, 1023, 1024, 1025, 1792, 1793, 5500, 262143}) {
            failures += run_case(heads, frontier);
        }
    }
    Window window(2, 1U);
    PagedKVWindowView no_tags = window.view();
    no_tags.tags              = {};
    failures += rejects("a window without tags", no_tags);
    PagedKVWindowView two_rows = window.view(); // both heads' bytes read as two execution rows
    for (Tensor* plane : {&two_rows.k_codes, &two_rows.v_codes, &two_rows.k_scales, &two_rows.v_scales, &two_rows.tags}) {
        *plane = plane->view({plane->ne[0], kSlots, 1, 2});
    }
    failures += rejects("a window of two rows", two_rows);
    if (failures == 0) { std::cout << "KV window image checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
