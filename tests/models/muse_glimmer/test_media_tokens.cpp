#include "infernix/types/prompt.h"
#include "models/muse_glimmer/vision/media_tokens.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace v = infernix::models::muse_glimmer::vision;
using infernix::TokenId;

void require(bool good, const char* why) {
    if (!good) { throw std::runtime_error(why); }
}

template<class E = std::invalid_argument, class F>
void rejects(F action, const char* why) {
    try { action(); } catch (const E&) { return; }
    throw std::runtime_error(why);
}

int main() {
    try {
        const auto image = v::plan(v::Kind::Image, 28, 28);
        const auto video = v::plan(v::Kind::Video, 56, 56, 3);
        const std::array<TokenId, 7> unexpanded{200000, 35, v::kImagePatch, 101, v::kVideoPatch, 200022, 270};
        const std::array i_tokens{v::kImageStart, v::kImagePatch, v::kImageEnd};
        const std::array b_tokens{v::kVideoStart, 50, 123, v::kVideoPatch, v::kVideoSeparator,
                                  50, 127, v::kVideoPatch, v::kVideoEnd};
        const std::array slots{v::MediaTokenSlot{2, image, i_tokens}, v::MediaTokenSlot{4, video, b_tokens}};
        const auto joined = v::associate_media_tokens(unexpanded, slots, 128);
        require(joined.ids == std::vector<TokenId>{200000, 35, v::kImageStart, v::kImagePatch, v::kImageEnd, 101,
            v::kVideoStart, 50, 123, v::kVideoPatch, v::kVideoSeparator, 50, 127, v::kVideoPatch, v::kVideoEnd, 200022, 270},
            "media rearranged origin, timestamp text or assistant suffix");
        require(joined.projected.size() == 3 && joined.projected[0].token_position == 3 &&
                joined.projected[0].input_media == 0 && joined.projected[0].projector_row == 0 &&
                joined.projected[1].token_position == 9 && joined.projected[1].input_media == 1 &&
                joined.projected[1].projector_row == 0 && joined.projected[2].token_position == 13 &&
                joined.projected[2].input_media == 1 && joined.projected[2].projector_row == 1,
                "projector rows do not line up with exact patch-token positions");
        const std::array<std::uint16_t, 3> pi{50, 51, 52};
        const std::array<std::uint16_t, 6> pv{90, 91, 92, 130, 131, 132};
        const std::array<std::span<const std::uint16_t>, 2> all{pi, pv};
        std::vector<std::uint16_t> embeddings(joined.ids.size() * 3, 0x7923);
        v::scatter_projected_bf16(joined, all, embeddings, 3);
        for (std::size_t r = 0; r < joined.ids.size(); ++r) {
            const auto expected = r == 3 ? 50 : (r == 9 ? 90 : (r == 13 ? 130 : 0));
            for (std::uint16_t k = 0; k < 3; ++k) {
                require(embeddings[r*3 + k] == (expected ? expected + k : 0x7923),
                        "scatter overwrote text or misplaced projector embeddings");
            }
        }
        auto spurious = unexpanded;
        spurious[1] = v::kVideoSeparator;
        rejects([&] { (void)v::associate_media_tokens(spurious, slots, 128); }, "injected frame marker accepted");
        const std::array reversed{slots[1],slots[0]};
        rejects([&] { (void)v::associate_media_tokens(unexpanded, reversed, 128); }, "out-of-order media slots accepted");
        auto injected_time = b_tokens;
        injected_time[1] = 200007;
        auto malformed = slots; malformed[1].expansion = injected_time;
        rejects([&] { (void)v::associate_media_tokens(unexpanded, malformed, 128); }, "special token masquerades as a timestamp");
        rejects<infernix::RequestError>([&] { (void)v::associate_media_tokens(unexpanded, slots, 16); },
                                       "expanded media silently exceeds text context budget");
        auto hole = joined;
        hole.projected.erase(hole.projected.begin() + 1);
        const auto original = embeddings;
        rejects([&] { v::scatter_projected_bf16(hole, all, embeddings, 3); }, "scatter accepted missing projector association");
        require(original == embeddings, "bad media input mutated part of the prompt state");
        std::cout << "Muse typed media token association, row scatter and fail-closed cases passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
