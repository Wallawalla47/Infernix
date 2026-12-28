#pragma once

// Images through the public Engine, on the reproducible route, at two lanes. The reference is the tower resident and no
// drafter; the family's drafter, --vision-offload on and both must give its tokens, greedy:
//
//   images   two requests with pictures of one size and different content, submitted together on a cold cache, give the
//            tokens each gives alone; a second turn resumes from the prefix cache past the first turn's image and gives
//            its cache-off tokens, and so do two second turns at once, each behind its own picture.
//
// Skips without the family's vision artifact (FamilyRecord::vision_variable).

#include "media/decode/decode.h"
#include "models/conformance/family_record.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace infernix::test::conformance {

// A 448 x 448 picture of two coloured rectangles on a ground; the variants differ in every colour and place, not in size.
inline MessagePart picture(int variant) {
    constexpr int kEdge = 448;
    std::vector<std::uint8_t> rgb(std::size_t{3} * kEdge * kEdge);
    for (int y = 0; y < kEdge; ++y) {
        for (int x = 0; x < kEdge; ++x) {
            const bool first  = x >= 40 && x < 200 && y >= 60 && y < 220;
            const bool second = x >= 240 && x < 400 && y >= 250 && y < 390;
            std::array<std::uint8_t, 3> colour{235, 235, 235};
            if (first) { colour = {220, 30, 30}; }
            if (second) { colour = {30, 60, 200}; }
            if (variant != 0) {
                colour = {40, 40, 40};
                if (second) { colour = {40, 180, 60}; }
                if (x >= 60 && x < 180 && y >= 260 && y < 420) { colour = {240, 210, 30}; }
            }
            const std::size_t at = std::size_t{3} * (static_cast<std::size_t>(y) * kEdge + x);
            rgb[at] = colour[0], rgb[at + 1] = colour[1], rgb[at + 2] = colour[2];
        }
    }
    MessagePart part{.kind = MessagePartKind::Media};
    part.media.kind  = MediaKind::Image;
    part.media.bytes = media::decode::encode_raw_rgb(kEdge, kEdge, rgb);
    return part;
}

// The picture first, then over 1,000 tokens of text: a chunk-grid point lies past the image, where the reproducible route
// can resume. With `second_turn`, a reply written here (the same whatever an Engine drew) and another question follow.
inline PromptInput picture_chat(const FamilyRecord& family, int variant, bool second_turn,
                                const char* question = "Which rectangle is further left, and what is its colour?") {
    std::string text = "Below is a log. Then say which colours the rectangles in the picture have.\n";
    for (int i = 0; i < 70; ++i) {
        text += "Entry " + std::to_string(i) + " records the " + std::to_string(i * 37 % 101) + "th reading of gauge " +
                std::to_string(i % 17) + " at " + std::to_string(i % 24) + ":00.\n";
    }
    ChatMessage user{.role = ChatRole::User};
    user.parts.push_back(picture(variant));
    user.parts.push_back({.text = std::move(text)});
    PromptInput input;
    input.messages.push_back(std::move(user));
    if (second_turn) {
        input.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = "I have read the log and looked at the picture."}}});
        input.messages.push_back({.role = ChatRole::User, .parts = {{.text = question}}});
    }
    if (family.always_reasons) {
        input.options.reasoning_effort = ReasoningEffort::Low;
    } else {
        input.options.enable_thinking = false;
    }
    return input;
}

inline int images(const FamilyRecord& family, const char*) {
    if (family.vision_variable == nullptr) { return kSkipped; }
    const char* artifact = real_test_artifact(family.vision_variable);
    if (artifact == nullptr) { return kSkipped; }
    static constexpr std::uint32_t kOutputs = 48;
    std::array<Tokens, 2> reference;
    Tokens reference_turn;
    int failures = 0;
    for (const VisionOffload offload : {VisionOffload::Off, VisionOffload::On}) {
        for (const bool drafted : {false, true}) {
            const bool is_reference = offload == VisionOffload::Off && !drafted;
            std::printf("== vision offload %s, %s\n", offload == VisionOffload::On ? "on" : "off", drafted ? "drafted" : "plain");
            EngineOptions options  = drafted ? drafted_options(family, artifact, 2) : start_options(family, artifact, 2);
            options.fast_path_candidates.clear(); // Qwen4's FreeCacheResume: resumed rows may differ in rounding
            options.enable_vision  = true;
            options.vision_offload = offload;
            Engine engine          = start_engine(std::move(options));
            std::uint64_t rounds   = 0;
            const auto request     = [](bool reuse) {
                RequestOptions r              = greedy(kOutputs, reuse);
                r.stop.include_model_defaults = true;
                return r;
            };
            const auto run = [&](const PromptInput& input, bool reuse) {
                GenerationResult result = engine.generate(engine.prepare(input), request(reuse));
                rounds += result.speculative.rounds;
                return result;
            };

            // Together first, while the cache holds nothing of either.
            std::array<Tokens, 2> together;
            {
                PreparedPrompt a = engine.prepare(picture_chat(family, 0, false));
                PreparedPrompt b = engine.prepare(picture_chat(family, 1, false));
                const auto ma = a.media_items(), mb = b.media_items();
                failures += check(ma.size() == 1 && mb.size() == 1 && ma[0].content != mb[0].content, "the two pictures have their own identities");
                GenerationHandle first  = engine.submit(std::move(a), request(true));
                GenerationHandle second = engine.submit(std::move(b), request(true));
                const GenerationResult x = first.wait(), y = second.wait();
                rounds += x.speculative.rounds + y.speculative.rounds;
                together = {x.generated_token_ids, y.generated_token_ids};
            }
            std::array<Tokens, 2> alone;
            for (int i = 0; i < 2; ++i) { alone[i] = run(picture_chat(family, i, false), false).generated_token_ids; }
            failures += check(!alone[0].empty() && together == alone, "two pictures side by side give the tokens each gives alone");

            const PromptInput turn = picture_chat(family, 0, true);
            std::uint32_t past_image = 0;
            {
                const PreparedPrompt prepared = engine.prepare(turn);
                const auto items              = prepared.media_items();
                if (!items.empty()) {
                    past_image = items[0].first_token + static_cast<std::uint32_t>(prepared.preparation_stats().vision_tokens);
                }
            }
            const GenerationResult warm = run(turn, true);
            const GenerationResult cold = run(turn, false);
            failures += check(past_image != 0 && warm.reused_prompt_tokens >= past_image,
                              "the second turn resumes past the first turn's image (reused " + std::to_string(warm.reused_prompt_tokens) +
                                  ", the image ends at " + std::to_string(past_image) + ", " + std::to_string(warm.timings.vision_seconds) +
                                  " s of vision)");
            failures += check(!cold.generated_token_ids.empty() && warm.generated_token_ids == cold.generated_token_ids,
                              "it equals its cache-off run");

            // Two of them at once, each past its own picture, whether or not a Program lets them share a prompt call.
            {
                static constexpr const char* kQuestion = "What colour is the ground behind the rectangles?";
                const PromptInput a = picture_chat(family, 0, true, kQuestion), b = picture_chat(family, 1, true, kQuestion);
                PreparedPrompt pa = engine.prepare(a), pb = engine.prepare(b);
                const std::uint64_t before = engine.runtime_stats().host_work.prefill_shared_units;
                GenerationHandle first     = engine.submit(std::move(pa), request(true));
                GenerationHandle second    = engine.submit(std::move(pb), request(true));
                const GenerationResult x = first.wait(), y = second.wait();
                const std::uint64_t shared = engine.runtime_stats().host_work.prefill_shared_units - before;
                rounds += x.speculative.rounds + y.speculative.rounds;
                failures += check(x.reused_prompt_tokens >= past_image && y.reused_prompt_tokens >= past_image, "two second turns at once resume past their pictures");
                failures += check(x.generated_token_ids == run(a, false).generated_token_ids && y.generated_token_ids == run(b, false).generated_token_ids,
                                  "and equal their cache-off runs (" + std::to_string(shared) + " prompt units shared)");
            }

            if (drafted) { failures += check(rounds != 0, "the drafter ran (" + std::to_string(rounds) + " rounds)"); }
            if (is_reference) {
                reference      = alone;
                reference_turn = cold.generated_token_ids;
            } else {
                failures += check(alone == reference && cold.generated_token_ids == reference_turn,
                                  "the tokens of the resident tower without a drafter");
            }
        }
    }
    return failures;
}

} // namespace infernix::test::conformance
