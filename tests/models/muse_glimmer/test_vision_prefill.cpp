#include "models/muse_glimmer/geometry.h"
#include "models/muse_glimmer/vision/media_tokens.h"
#include "models/muse_glimmer/vision/vision_prefill.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace infernix;
using namespace infernix::models::muse_glimmer;
using namespace infernix::models::muse_glimmer::vision;

namespace {

void expect(bool condition, std::string_view what) {
    if (!condition) { throw std::runtime_error(std::string(what)); }
}

template<class F>
void rejects(F&& callback, std::string_view what) {
    try { callback(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(std::string(what));
}

constexpr std::size_t row_bytes = kTargetHiddenSize * sizeof(std::uint16_t);
constexpr Layout image{Kind::Image, 28, 56, 1, 1, 2, 4, 2};
constexpr Layout video{Kind::Video, 56, 56, 3, 2, 4, 4, 1};
constexpr std::array<TokenId, 4> image_tokens{kImageStart, kImagePatch, kImagePatch, kImageEnd};
constexpr std::array<TokenId, 8> video_tokens{kVideoStart, 11, kVideoPatch, kVideoSeparator,
                                             12, 13, kVideoPatch, kVideoEnd};

AssociatedMediaPrompt make_prompt() {
    std::vector<TokenId> ids(kTargetWindow + 13);
    for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<TokenId>(300 + i); }
    ids[kTargetWindow - 2] = kImagePatch;
    ids[kTargetWindow + 4] = kVideoPatch;
    const std::array slots{
        MediaTokenSlot{kTargetWindow - 2, image, image_tokens},
        MediaTokenSlot{kTargetWindow + 4, video, video_tokens},
    };
    return associate_media_tokens(ids, slots, kTargetMaxContext);
}

} // namespace

int main() {
    static constexpr std::array sizes{2U, 2U};
    auto prompt = make_prompt();
    const std::span<const TokenId> ids(prompt.ids);
    const std::array expected{kTargetWindow - 1, kTargetWindow, kTargetWindow + 9, kTargetWindow + 13};
    expect(prompt.projected.size() == expected.size(), "mixed prompt projector rows");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expect(prompt.projected[i].token_position == expected[i], "absolute route from typed association");
    }
    alignas(256) std::array<std::byte, row_bytes * 4 + 256> projector;
    alignas(256) std::array<std::byte, 256> workspace;
    const DeviceSpan projection{projector.data(), row_bytes * 4};
    const DeviceSpan scratch{workspace.data(), workspace.size()};
    const VisionPrefill plan(prompt, sizes, static_cast<std::uint32_t>(ids.size()), projection, nullptr);

    // Vary the exact partition, including both sides of the 2048 absolute-text boundary,
    // a split inside each image and video expansion, and a chunk without projection rows.
    for (const auto width : {1U, 2U, 3U, 127U, 1024U, 2047U, kTargetWindow}) {
        std::vector<std::uint32_t> all;
        std::size_t source = 0;
        for (std::uint32_t first = 0; first < ids.size(); first += width) {
            const auto count = std::min<std::size_t>(width, ids.size() - first);
            const auto chunk = plan.chunk(ids.subspan(first, count), first, scratch, {}, {}, nullptr);
            expect(chunk.first_position == first, "chunk absolute position");
            if (chunk.positions.empty()) {
                expect(!chunk.projector.data && !chunk.projector.bytes, "text-only chunk has no read");
            } else {
                expect(chunk.projector.data == projector.data() + source * row_bytes &&
                       chunk.projector.bytes == chunk.positions.size() * row_bytes, "contiguous exact source slice");
                for (auto absolute : chunk.positions) {
                    expect(absolute >= first && absolute - first < count, "unique partition destination");
                }
                source += chunk.positions.size();
            }
            all.insert(all.end(), chunk.positions.begin(), chunk.positions.end());
        }
        expect(std::ranges::equal(all, expected), "every projected row once, unchanged ordering");
    }

    rejects([&] { (void)plan.chunk(ids.first(1), 1, scratch, {}, {}, nullptr); }, "absolute token mismatch accepted");
    rejects([&] { (void)plan.chunk(ids.first(1), std::numeric_limits<std::uint32_t>::max(), scratch, {}, {}, nullptr); },
            "out-of-range first accepted");
    rejects([&] { (void)plan.chunk(ids.first(kTargetWindow + 1), 0, scratch, {}, {}, nullptr); },
            "out-of-range trial width accepted");
    rejects([&] { (void)plan.chunk({}, 0, scratch, {}, {}, nullptr); }, "empty trial accepted");
    rejects([&] { (void)plan.chunk(ids.last(2), static_cast<std::uint32_t>(ids.size() - 1), scratch, {}, {}, nullptr); },
            "decode tail overran admitted prompt");
    rejects([&] { (void)plan.chunk(ids.first(1), 0, scratch, {}, {}, reinterpret_cast<cudaStream_t>(1)); },
            "cross-stream projection read accepted");
    rejects([&] { (void)plan.chunk(ids.first(1), 0, {projector.data() + row_bytes * 3, 4}, {}, {}, nullptr); },
            "text-only chunk could overwrite later projection");
    rejects([&] { (void)plan.chunk(ids.first(1), 0, scratch, {projector.data() + row_bytes - 1, 5}, {}, nullptr); },
            "logits alias accepted");
    rejects([&] { (void)plan.chunk(ids.first(1), 0, scratch, {}, {projector.data(), 16}, nullptr); },
            "tap alias accepted");
    rejects([&] { (void)plan.chunk(ids.first(1), 0, scratch, {}, {nullptr, 16}, nullptr); },
            "invalid buffer span accepted");
    (void)plan.chunk(ids.first(1), 0, scratch, {projector.data() + row_bytes * 4, 16}, {}, nullptr);
    rejects([&] { VisionPrefill v(prompt, sizes, kTargetWindow, projection, nullptr); }, "context overflow accepted");
    rejects([&] { VisionPrefill v(prompt, sizes, kTargetMaxContext, {projector.data(), projection.bytes - 2}, nullptr); },
            "short projection accepted");
    rejects([&] { VisionPrefill v(prompt, sizes, kTargetMaxContext, {projector.data() + 2, projection.bytes}, nullptr); },
            "unaligned projection accepted");
    rejects([&] { VisionPrefill v(prompt, std::array{1U, 3U}, kTargetMaxContext, projection, nullptr); },
            "wrong per-item counts with correct total accepted");
    const AssociatedMediaPrompt text_only{{42, 41}, {}};
    rejects([&] { VisionPrefill v(text_only, {}, kTargetMaxContext, {}, nullptr); }, "text entered the media-only seam");

    // The plan owns the canonical IDs/positions. Mutating the originating object cannot
    // change a later chunk's admission or accidentally replace the changed token.
    prompt.ids[0] = 14;
    prompt.projected.clear();
    const std::array<TokenId, 1> original{300};
    auto untouched = plan.chunk(original, 0, scratch, {}, {}, nullptr);
    expect(untouched.positions.empty(), "owned prompt view unexpectedly replaced ordinary text");
    rejects([&] { (void)plan.chunk(ids.first(1), 0, scratch, {}, {}, nullptr); }, "mutated prompt accepted");

    std::cout << "Muse vision prefill span/scatter/abort checks passed\n";
}
