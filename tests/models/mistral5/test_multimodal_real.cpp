// Exercise real Pixtral prompts through the public Engine, including
// a token-identical, pixel-distinct prefix and an MTP page successor.
#include "infernix/engine.h"
#include "media/decode/decode.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infernix;

void check(bool okay, const char* why) {
    if (!okay) { throw std::runtime_error(why); }
}

MessagePart image(int cols, int rows, unsigned seed) {
    const int w = cols * 28, h = rows * 28;
    std::vector<std::uint8_t> rgb(3 * w * h);
    for (int i = 0; i < w * h; ++i) {
        const auto shade = static_cast<std::uint8_t>((i % w) * 128 / w + (i / w) * 127 / h);
        rgb[3 * i + seed % 3] = shade;
        rgb[3 * i + (seed + 1) % 3] = 255 - shade;
    }
    MessagePart part{.kind = MessagePartKind::Media};
    part.media.kind = MediaKind::Image;
    part.media.bytes = media::decode::encode_raw_rgb(w, h, rgb);
    return part;
}

PromptInput input(int padding, unsigned variant) {
    ChatMessage user{.role = ChatRole::User};
    std::string text = "Compare";
    for (int i = 0; i < padding; ++i) { text += " a"; }
    user.parts.push_back(MessagePart{.text = std::move(text)});
    user.parts.push_back(image(7, 3, variant));
    user.parts.push_back(MessagePart{.text = " with "});
    user.parts.push_back(image(2, 5, 2));
    std::string tail = " Describe the colors in the two images.";
    for (int i = 0; i < 16; ++i) { tail += " Be specific."; }
    user.parts.push_back(MessagePart{.text = std::move(tail)});
    return {.messages = {std::move(user)}};
}

struct Capture {
    std::vector<std::uint32_t> logits;
    unsigned restored;
    GenerationTimings times;
};

Capture capture(Engine& engine, PreparedPrompt prompt, bool reuse) {
    RequestOptions r;
    r.execution.requested_output_tokens = 3;
    r.execution.sampling.temperature = 0.0F;
    r.execution.allow_prefix_reuse = reuse;
    r.execution.constraint.steps = {{407}, {601}, {1039}};
    r.execution.constraint.capture_logits = true;
    r.stop.include_model_defaults = false;
    r.output.raw = true;
    auto result = engine.generate(std::move(prompt), r);
    check(result.constrained_draws.size() == 3, "missing generated rows");
    Capture out{{}, result.reused_prompt_tokens, result.timings};
    for (const auto& row : result.constrained_draws) {
        check(row.logits.size() == 262144, "partial vocabulary");
        for (const float value : row.logits) {
            check(std::isfinite(value), "nonfinite image logits");
            out.logits.push_back(std::bit_cast<std::uint32_t>(value));
        }
    }
    return out;
}

void run(const char* file) {
    EngineOptions o;
    o.artifact_path = file;
    o.enable_vision = true;
    o.max_context = 512;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.fast_paths = std::getenv("INFERNIX_TEST_MISTRAL5_FAST") != nullptr;
    o.use_cuda_graph = true;
    o.context_cache.enabled = true;
    o.context_cache.host_capacity_bytes = 384ULL << 20;
    o.expert_state_off = true;
    int pad = 0;
    std::vector<TokenId> greedy;
    std::vector<std::uint32_t> baseline[2];
    // The last pass borrows the expert cache twice, for the tower's
    // window and for prompt calls wider than the resident scratch.
    for (int pass = 0; pass < 3; ++pass) {
        o.prefill_chunk = pass == 1 ? 13 : 512;
        o.vision_offload = pass ? VisionOffload::Auto : VisionOffload::Off;
        if (pass) {
            o.speculative.backend = SpeculativeBackend::Mtp;
            o.speculative.draft_tokens = pass == 1 ? 1 : 3;
        }
        const auto plan = Engine::plan(o);
        check(plan.fits, "Pixtral plan");
        Engine engine(o);
        const auto budget = engine.vision_image_budget();
        check(budget.token_edge == 28 && budget.max_pixels == 1540 * 1540 &&
              engine.options().vision_offload == (pass ? VisionOffload::On : VisionOffload::Off),
              "vision options");
        if (!pass) {
            for (; pad < 128; ++pad) {
                const auto items = engine.prepare(input(pad, 0)).media_items();
                check(items.size() == 2, "prompt media enumeration");
                if (items.front().first_token % 64 == 0) { break; }
            }
            check(pad < 128, "could not place first cell at page successor");
        }
        auto a = engine.prepare(input(pad, 0));
        auto b = engine.prepare(input(pad, 1));
        const auto ma = a.media_items(), mb = b.media_items();
        check(ma.size() == 2 && mb.size() == 2 && ma[0].content != mb[0].content && ma[1].content != mb[1].content &&
              ma[0].first_token == mb[0].first_token && a.preparation_stats().vision_tokens == 31 &&
              a.summary().has_media && std::ranges::equal(a.token_ids(), b.token_ids()), "image key or grid");
        const auto after = ma[1].first_token + 15;
        const std::vector<TokenId> tokens(a.token_ids().begin(), a.token_ids().end());
        check(engine.count_tokens(input(pad, 0)) == tokens.size(), "image token count");
        // Same IDs without pixels must never restore a media tail or supply one.
        const auto text = capture(engine, engine.prepare_tokens(tokens), true);
        const auto cold = capture(engine, std::move(a), true);
        const auto warm = capture(engine, engine.prepare(input(pad, 0)), true);
        const auto changed = capture(engine, std::move(b), true);
        const auto root = capture(engine, engine.prepare(input(pad, 1)), false);
        std::printf("Pixtral pass %d cells %u,%u prompt %zu restored %u/%u/%u cold %.4f s encode %.4f s warm %.4f s\n",
                    pass, ma[0].first_token, ma[1].first_token, tokens.size(), cold.restored, warm.restored,
                    changed.restored, cold.times.first_token_seconds, cold.times.vision_seconds, warm.times.first_token_seconds);
        check(cold.restored <= ma[0].first_token && changed.restored <= ma[0].first_token &&
              warm.restored >= after && !root.restored && cold.logits == warm.logits &&
              changed.logits == root.logits && changed.logits != cold.logits && cold.logits != text.logits,
              "image cache isolation");
        check(cold.times.vision_seconds > 0 && warm.times.vision_seconds == 0 &&
              cold.times.vision_offload_staged_bytes == (pass ? 2ULL * 3339231232 : 0),
              "unnecessary or missing tower invocation");
        const auto m = engine.memory_summary().vision_workspace;
        check(m && m->encode_peak_bytes && m->encode_peak_bytes <= m->general_capacity_bytes &&
              m->handoff_peak_bytes == 21 * 3072 * 2 && !m->handoff_active_bytes, "vision workspace accounting");
        RequestOptions r;
        r.execution.requested_output_tokens = 16;
        r.execution.sampling.temperature = 0.0F;
        r.execution.allow_prefix_reuse = false;
        r.stop.include_model_defaults = false;
        r.output.raw = true;
        const auto answer = engine.generate(engine.prepare(input(pad, 0)), r);
        if (pass) {
            check(cold.logits == baseline[0] && changed.logits == baseline[1] && answer.generated_token_ids == greedy &&
                  answer.speculative.rounds, "chunked streamed MTP vs resident plain");
        } else {
            baseline[0] = cold.logits;
            baseline[1] = changed.logits;
            greedy = answer.generated_token_ids;
            check(greedy.size() == 16, "plain continuation");
        }
    }
    std::puts("PASS images, media prefix isolation, full logits, split handoff and MTP");
}
} // namespace

int main() {
    const auto* file = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
    if (!file || !*file) { return 77; }
    try { run(file); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
