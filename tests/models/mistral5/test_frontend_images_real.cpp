// Mistral 5's frontend with images (models/mistral5/frontend/frontend.h, FrontendOptions::vision) on the checkpoint's
// tekken.json (CPU only): skips without INFERNIX_TEST_MISTRAL5_TEKKEN. Images are raw RGB in Infernix's own container,
// so no codec is involved. The encoding's placement of images is checked against mistral-common by the chat golden test;
// this one checks what prepare adds: each image's span, grid and pixels in encoded order (a turn's tool results reordered
// by its calls), the geometry-only paths (encode, count_tokens, tokenize_chat) agreeing with prepare, prefix keys that
// tell same-grid images apart, the long-side cap, the image budget, next-turn history, the refusals, and the image
// cache: shared pixels, its limits, cancellation and concurrent requests.

#include "models/mistral5/frontend/frontend.h"

#include "media/decode/decode.h"
#include "real_test_env.h"
#include "runtime/prefix_cache/block_hash.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace m5 = infernix::models::mistral5;
using infernix::ChatMessage;
using infernix::ChatRole;
using infernix::PromptInput;
using infernix::TokenId;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

// The summary once its live bytes are `held` and no build runs, or after a second: a worker may let go of an image just
// after its request has it.
template <class Frontend, class Held>
auto settled(const Frontend& frontend, Held held) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    for (;;) {
        const auto now = frontend.media_cache_summary();
        if ((now.live_bytes == held(now) && now.inflight == 0) || std::chrono::steady_clock::now() >= end) { return now; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

ChatMessage msg(ChatRole role, std::string text) {
    ChatMessage m{.role = role};
    if (!text.empty()) { m.parts.push_back(infernix::MessagePart{.text = std::move(text)}); }
    return m;
}

// Deterministic pixels: every byte depends on its position and the seed.
std::vector<std::uint8_t> pattern(int width, int height, int seed) {
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = static_cast<std::uint8_t>((i * 2654435761U + static_cast<unsigned>(seed) * 40503U) >> 13U);
    }
    return rgb;
}

infernix::MessagePart image_part(int width, int height, int seed, std::uint32_t cap = 0,
                                 infernix::ImageResizePolicy policy = infernix::ImageResizePolicy::Downsize) {
    infernix::MessagePart part{.kind = infernix::MessagePartKind::Media};
    part.media.kind                = infernix::MediaKind::Image;
    part.media.bytes               = infernix::media::decode::encode_raw_rgb(width, height, pattern(width, height, seed));
    part.media.image_max_long_side = cap;
    part.media.image_resize_policy = policy;
    return part;
}

// The refusal's kind, or nullopt when the call does not throw a RequestError.
template <class F>
std::optional<infernix::RequestErrorKind> refusal(F&& f) {
    try {
        f();
    } catch (const infernix::RequestError& error) {
        return error.kind();
    }
    return std::nullopt;
}

const std::string kWeather =
    R"({"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object"}}})";

// The image cache (models/media_cache.h), against a frontend that keeps nothing.
void test_image_cache(const std::shared_ptr<const infernix::text::Tokenizer>& tokenizer, const m5::VisionConfig& vision) {
    const auto with = [&](std::size_t cache, std::size_t live, std::uint32_t threads = 4) {
        return m5::Frontend({.tokenizer = tokenizer}, {.max_context              = 16384,
                                                       .vision                   = vision,
                                                       .media_cache_bytes        = cache,
                                                       .media_live_bytes         = live,
                                                       .media_preprocess_threads = threads});
    };
    const auto prompt_of = [](std::vector<infernix::MessagePart> images) {
        ChatMessage user = msg(ChatRole::User, "look");
        for (auto& image : images) { user.parts.push_back(std::move(image)); }
        return PromptInput{.messages = {user}};
    };
    constexpr std::size_t kMiB = std::size_t{1} << 20;
    const auto plain  = with(0, 128 * kMiB, 1);
    const auto cached = with(64 * kMiB, 128 * kMiB);
    const auto same   = [](const m5::PreparedPrompt& a, const m5::PreparedPrompt& b) {
        const auto& x = a.data();
        const auto& y = b.data();
        if (x.images.size() != y.images.size() || x.token_ids != y.token_ids || x.block_extras != y.block_extras) {
            return false;
        }
        for (std::size_t i = 0; i < x.images.size(); ++i) {
            if (!(x.images[i].image->grid == y.images[i].image->grid) || x.images[i].image->pixels != y.images[i].image->pixels ||
                x.images[i].cumulative_key != y.images[i].cumulative_key || x.images[i].first_token != y.images[i].first_token) {
                return false;
            }
        }
        return true;
    };
    // Order under parallel completion (a slow image first), then the same request again from the cache.
    {
        const auto input  = prompt_of({image_part(1500, 1100, 1), image_part(40, 40, 2), image_part(400, 300, 3)});
        const auto want   = plain.prepare(input);
        const auto first  = cached.prepare(input);
        const auto second = cached.prepare(input);
        check(same(want, first) && same(want, second), "cached images equal uncached ones, in prompt order");
        const auto a = first.preparation_stats(), b = second.preparation_stats();
        check(a.media_cache_misses == 3 && a.media_cache_hits == 0 && b.media_cache_hits == 3 && b.media_cache_misses == 0 &&
                  b.reused_patch_bytes == b.patch_bytes && b.built_patch_bytes == 0 && a.built_patch_bytes == a.patch_bytes,
              "a repeated request takes its images from the cache");
        check(first.data().images[0].image == second.data().images[0].image, "a hit shares the pixels");
        // The grid is part of the key; the file's bytes are too.
        const auto capped = cached.prepare(prompt_of({image_part(1500, 1100, 1, 300)}));
        const auto other  = cached.prepare(prompt_of({image_part(1500, 1100, 4)}));
        check(capped.preparation_stats().media_cache_misses == 1 && other.preparation_stats().media_cache_misses == 1 &&
                  !(capped.data().images[0].image->grid == want.data().images[0].image->grid),
              "another size or another image is another entry");
    }
    // One image twice in a request is built once.
    {
        const auto fresh  = with(64 * kMiB, 128 * kMiB);
        const auto prompt = fresh.prepare(prompt_of({image_part(600, 500, 5), image_part(600, 500, 5)}));
        const auto stats  = prompt.preparation_stats();
        check(stats.media_cache_misses == 1 && stats.media_cache_hits + stats.media_singleflight_waits == 1 &&
                  prompt.data().images[0].image == prompt.data().images[1].image &&
                  prompt.data().images[0].cumulative_key != prompt.data().images[1].cumulative_key,
              "a duplicate part shares one build and keeps its own placement");
    }
    // Without retention nothing stays; the live bytes follow the prompts.
    {
        const auto input = prompt_of({image_part(600, 500, 6)});
        {
            const auto a = plain.prepare(input);
            const auto b = plain.prepare(input);
            check(b.preparation_stats().media_cache_hits == 0 && a.data().images[0].image != b.data().images[0].image &&
                      settled(plain, [&](const auto&) { return 2 * a.preparation_stats().patch_bytes; }).live_bytes ==
                          2 * a.preparation_stats().patch_bytes,
                  "a disabled cache builds each time and counts both");
        }
        const auto idle = settled(plain, [](const auto&) { return std::size_t{0}; });
        check(idle.live_bytes == 0 && idle.retained_bytes == 0 && idle.entries == 0, "released images return their bytes");
    }
    // The live budget: one request over it is refused at once; the repeated image counts once.
    {
        const std::size_t one = cached.prepare(prompt_of({image_part(616, 616, 7)})).preparation_stats().patch_bytes;
        const auto tight      = with(0, one + one / 2);
        check(refusal([&] { (void)tight.prepare(prompt_of({image_part(616, 616, 7), image_part(616, 616, 8)})); }) ==
                      infernix::RequestErrorKind::MediaBudgetExceeded &&
                  !refusal([&] { (void)tight.prepare(prompt_of({image_part(616, 616, 7)})); }),
              "images over the live budget are refused");
        // One that comes again needs no room of its own, though nothing is kept: the request would wait for itself.
        const auto full = with(0, one, 1);
        infernix::PreparationControl soon;
        soon.deadline      = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        const auto again   = prompt_of(std::vector<infernix::MessagePart>(12, image_part(616, 616, 7)));
        const auto prompt  = full.prepare(again, soon);
        const auto counted = prompt.preparation_stats();
        check(same(cached.prepare(again), prompt) && counted.media_cache_misses == 1 && counted.media_cache_hits == 11 &&
                  counted.built_patch_bytes == one && counted.reused_patch_bytes == 11 * one,
              "an image twelve times in a prompt is built once and held once");
        check(settled(tight, [](const auto&) { return std::size_t{0}; }).live_bytes == 0, "a refused request holds nothing");
        // Retained images give way to a request that needs their bytes.
        const auto turn = with(2 * one, 2 * one);
        for (int seed = 10; seed < 16; ++seed) { (void)turn.prepare(prompt_of({image_part(616, 616, seed)})); }
        check(turn.media_cache_summary().evictions >= 4 && turn.media_cache_summary().live_bytes <= 2 * one,
              "the cache evicts to stay within its bytes");
    }
    // A cancelled request stops its builds and leaves nothing in flight; a broken image fails its request alone.
    {
        const auto fresh = with(64 * kMiB, 128 * kMiB, 2);
        std::atomic<int> asked{0};
        infernix::PreparationControl control;
        control.cancellation = infernix::CancellationView([&] { return asked.fetch_add(1) > 40; });
        auto input           = prompt_of({image_part(1500, 1500, 20), image_part(1500, 1500, 21), image_part(1500, 1500, 22)});
        const auto outcome   = refusal([&] { (void)fresh.prepare(input, control); });
        check(outcome == infernix::RequestErrorKind::Cancelled && fresh.media_cache_summary().inflight == 0,
              "a cancelled request leaves no build behind");
        check(same(plain.prepare(input), fresh.prepare(input)), "the images of a cancelled request prepare again");
    }
    // Concurrent requests over shared and own images with room for few of them at once.
    {
        const std::size_t one = cached.prepare(prompt_of({image_part(616, 616, 30)})).preparation_stats().patch_bytes;
        const auto busy       = with(2 * one, 4 * one, 3);
        std::atomic<int> wrong{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&, t] {
                try {
                    for (int i = 0; i < 6; ++i) {
                        const auto input = prompt_of({image_part(616, 616, 30 + i % 2), image_part(616, 616, 40 + t)});
                        if (!same(plain.prepare(input), busy.prepare(input))) { ++wrong; }
                    }
                } catch (const std::exception& error) {
                    ++wrong;
                    std::cerr << error.what() << '\n';
                }
            });
        }
        for (auto& thread : threads) { thread.join(); }
        const auto end = settled(busy, [](const auto& s) { return s.retained_bytes; });
        check(wrong == 0 && end.inflight == 0 && end.live_bytes == end.retained_bytes && end.live_bytes <= 4 * one,
              "concurrent requests get their own images within the live bytes");
    }
}

} // namespace

int main() {
    const char* tekken_path = ::infernix::test::test_env("INFERNIX_TEST_MISTRAL5_TEKKEN");
    if (tekken_path == nullptr || *tekken_path == '\0') {
        std::cout << "skip: INFERNIX_TEST_MISTRAL5_TEKKEN is not set\n";
        return 77;
    }
    try {
        const std::string tekken_json = read_file(tekken_path);
        const auto tokenizer          = std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
            .tokenizer_json = tekken_json, .pipeline = infernix::text::TokenizerPipeline::Tekken});
        const m5::ChatTokens t        = m5::ChatTokens::of(*tokenizer);
        m5::VisionConfig vision;
        vision.patch             = 14;
        vision.max_image_size    = 1540;
        vision.merge             = 2;
        vision.channels          = 3;
        vision.image_token       = t.img;
        vision.image_break_token = t.img_break;
        vision.image_end_token   = t.img_end;
        const m5::Frontend frontend({.tokenizer = tokenizer}, {.max_context = 16384, .vision = vision});
        const auto ids_of = [](const m5::PreparedPrompt& p) {
            return std::vector<TokenId>(p.token_ids().begin(), p.token_ids().end());
        };
        // An image's ids at its span: rows of [IMG] ending [IMG_BREAK], the last [IMG_END].
        const auto image_ids_at = [&](const m5::PreparedPrompt& p, const m5::PromptImage& image) {
            std::vector<TokenId> want;
            m5::append_image_tokens(image.image->grid, m5::ImageTokens::of(vision), want);
            return image.first_token + want.size() <= p.token_ids().size() &&
                   std::equal(want.begin(), want.end(), p.token_ids().begin() + image.first_token);
        };

        // Text then an image: the encoding's ids and span, the image's grid, ids and pixels.
        {
            ChatMessage user = msg(ChatRole::User, "what is this?");
            user.parts.push_back(image_part(300, 200, 1));
            const PromptInput input{.messages = {user}};
            const m5::PreparedPrompt prompt = frontend.prepare(input);
            const m5::Frontend::Encoded encoded = frontend.encode(input);
            const auto& images = prompt.data().images;
            check(ids_of(prompt) == encoded.ids && images.size() == 1 && encoded.images.size() == 1,
                  "an image: prepare's ids and image are the encoding's");
            if (images.size() == 1 && encoded.images.size() == 1) {
                const m5::PromptImage& image = images[0];
                check(image.first_token == encoded.images[0].begin && image.tokens == encoded.images[0].length &&
                          image.image->grid == m5::image_grid(300, 200, vision) && image.tokens == 8 * 12,
                      "an image: its span and its 11 x 8 grid");
                check(image_ids_at(prompt, image), "an image: its ids");
                check(image.image->pixels == m5::process_pixels(pattern(300, 200, 1), {}, 300, 200, vision).pixels,
                      "an image: its pixels are the image encoder's");
            }
            check(frontend.count_tokens(input) == prompt.token_ids().size(), "count_tokens counts the image's tokens");
            check(frontend.tokenize_chat(input).ids == encoded.ids, "tokenize_chat places the image");
            const infernix::PromptSummary summary = prompt.summary();
            check(summary.has_media && summary.media.size() == 1 && summary.media[0].width == 300 &&
                      summary.media[0].height == 200,
                  "the summary reports the image's size");
            const infernix::PromptPreparationStats stats = prompt.preparation_stats();
            check(stats.media_items == 1 && stats.vision_tokens == 88 && stats.raw_patches == 88 * 4,
                  "the preparation stats count the image's cells and patches");
        }

        // A turn's tool results reordered by its calls: the images take the encoding's order, not the request's.
        {
            ChatMessage calls = msg(ChatRole::Assistant, "");
            calls.reasoning_content = "look";
            calls.tool_calls        = {{.id = "a", .name = "get_weather", .arguments_json = R"({"city": "Paris"})"},
                                       {.id = "b", .name = "get_weather", .arguments_json = R"({"city": "Rome"})"}};
            ChatMessage result_b = msg(ChatRole::Tool, "B");
            result_b.tool_call_id = "b";
            result_b.parts.push_back(image_part(100, 60, 2));
            ChatMessage result_a = msg(ChatRole::Tool, "A");
            result_a.tool_call_id = "a";
            result_a.parts.push_back(image_part(500, 90, 3));
            const PromptInput input{.messages = {msg(ChatRole::User, "weather?"), calls, result_b, result_a},
                                    .options  = {.tool_jsons = {kWeather}}};
            const m5::PreparedPrompt prompt = frontend.prepare(input);
            const m5::Frontend::Encoded encoded = frontend.encode(input);
            const auto& images = prompt.data().images;
            check(encoded.images.size() == 2 && encoded.images[0].source == 1 && encoded.images[1].source == 0,
                  "reordered results: the encoding puts a's image (the request's second) first");
            check(images.size() == 2 && images[0].image->grid == m5::image_grid(500, 90, vision) &&
                      images[1].image->grid == m5::image_grid(100, 60, vision) &&
                      images[0].image->pixels == m5::process_pixels(pattern(500, 90, 3), {}, 500, 90, vision).pixels &&
                      images[1].image->pixels == m5::process_pixels(pattern(100, 60, 2), {}, 100, 60, vision).pixels,
                  "reordered results: each span holds its own image's grid and pixels");
            check(images.size() == 2 && image_ids_at(prompt, images[0]) && image_ids_at(prompt, images[1]) &&
                      images[0].first_token + images[0].tokens <= images[1].first_token,
                  "reordered results: the images' ids, in order");
            check(frontend.count_tokens(input) == prompt.token_ids().size(), "reordered results: count_tokens");
        }

        // RX-1057, --chat-template: each [IMG] must be shown to be its own image's. A template that writes a message's
        // images newest first is refused for two of them, whether or not it does so for a message with text alone.
        {
            const auto custom = [&](const std::string& items) {
                return m5::Frontend({.tokenizer = tokenizer},
                                    {.max_context   = 16384,
                                     .chat_template = "{{ bos_token }}{% for m in messages %}[INST]{% if m.content is string %}{{ m.content }}"
                                                      "{% else %}{% for c in " + items +
                                                      " %}{% if c.type == 'image' %}[IMG]{% else %}{{ c.text }}{% endif %}{% endfor %}"
                                                      "{% endif %}[/INST]{% endfor %}",
                                     .vision        = vision});
            };
            ChatMessage images = msg(ChatRole::User, "");
            images.parts.push_back(image_part(300, 200, 1));
            images.parts.push_back(image_part(100, 60, 2));
            ChatMessage mixed = msg(ChatRole::User, "compare");
            for (const auto& part : images.parts) { mixed.parts.push_back(part); }
            ChatMessage one = msg(ChatRole::User, "describe");
            one.parts.push_back(images.parts.front());
            const auto refused = [](const m5::Frontend& f, const ChatMessage& message) {
                try {
                    (void)f.encode(PromptInput{.messages = {message}});
                } catch (const std::exception&) { return true; }
                return false;
            };
            const auto ordered  = custom("m.content");
            const auto reversed = custom("m.content | reverse");
            const auto branches = custom("(m.content if m.content | selectattr('type', 'equalto', 'text') | list else m.content | reverse)");
            check(!refused(ordered, images) && !refused(ordered, mixed), "a template: two images in order are accepted");
            check(refused(reversed, images) && refused(reversed, mixed) && !refused(reversed, one),
                  "a template: two images in reverse order are refused, one is accepted");
            check(refused(branches, images) && !refused(branches, mixed),
                  "a template: the order is judged by the request's own render");
        }

        // Same grid, other pixels: the same ids, and the prefix keys differ from the image's block on.
        {
            std::string system;
            for (int i = 0; i < 60; ++i) {
                system += "The quick brown fox jumps over the lazy dog " + std::to_string(i) + ". ";
            }
            const auto with = [&](int seed) {
                ChatMessage user = msg(ChatRole::User, "and this?");
                user.parts.push_back(image_part(300, 200, seed));
                return frontend.prepare(PromptInput{.messages = {msg(ChatRole::System, system), user}});
            };
            const m5::PreparedPrompt one = with(1), two = with(9);
            const auto& a = one.data();
            const auto& b = two.data();
            check(ids_of(one) == ids_of(two) && a.images.size() == 1, "same-grid images: the same ids");
            const std::size_t blocks = a.block_hashes.size();
            const std::size_t first  = a.images.empty() ? 0 : a.images[0].first_token;
            std::size_t before = 0, after = 0; // blocks before the image whose keys agree; from it on, that differ
            for (std::size_t block = 0; block < blocks; ++block) {
                const bool same = a.block_hashes[block] == b.block_hashes[block];
                if ((block + 1) * infernix::runtime::prefix_cache::kBlockTokens <= first) {
                    before += same ? 1 : 0;
                } else {
                    after += same ? 0 : 1;
                }
            }
            const std::size_t image_blocks =
                blocks - std::min(blocks, first / infernix::runtime::prefix_cache::kBlockTokens);
            check(first >= 64 && image_blocks > 0 && before == blocks - image_blocks && after == image_blocks,
                  "same-grid images: equal keys before the image's block, different from it on (" +
                      std::to_string(before) + " equal, " + std::to_string(after) + " different of " +
                      std::to_string(blocks) + ")");
            check(a.block_extras.size() == blocks && a.block_extras.front() == 0 && a.block_extras.back() != 0,
                  "same-grid images: no extra key before the image, one after");
        }

        // The request's long-side cap: 3080 x 1009 capped at 512 takes 19 x 6 cells.
        {
            ChatMessage user = msg(ChatRole::User, "wide");
            user.parts.push_back(image_part(3080, 1009, 4, 512));
            const m5::PreparedPrompt prompt = frontend.prepare(PromptInput{.messages = {user}});
            const auto& images = prompt.data().images;
            check(images.size() == 1 && images[0].image->grid.cols == 19 && images[0].image->grid.rows == 6 &&
                      images[0].image->pixels.size() == std::size_t{3} * 532 * 168 && image_ids_at(prompt, images[0]),
                  "a capped image takes the cap's grid");
        }

        // The image budget: downsized, or refused when the request refuses downsizing.
        {
            const m5::Frontend budget({.tokenizer = tokenizer},
                                      {.max_context = 16384, .vision = vision, .vision_max_cells = 20});
            ChatMessage user = msg(ChatRole::User, "small");
            user.parts.push_back(image_part(300, 200, 5));
            const m5::PreparedPrompt prompt = budget.prepare(PromptInput{.messages = {user}});
            check(prompt.data().images.size() == 1 &&
                      prompt.data().images[0].image->grid == m5::fit_image(300, 200, vision, 0, 20).grid &&
                      prompt.data().images[0].image->grid.cells() <= 20,
                  "an over-budget image is downsized to the budget");
            user.parts.back() = image_part(300, 200, 5, 0, infernix::ImageResizePolicy::RejectOversized);
            check(refusal([&] { (void)budget.prepare(PromptInput{.messages = {user}}); }) ==
                      infernix::RequestErrorKind::MediaBudgetExceeded,
                  "an over-budget image whose request refuses downsizing is refused");
            const infernix::VisionImageBudget b = budget.vision_image_budget();
            const infernix::VisionImageBudget f = frontend.vision_image_budget();
            check(b.token_edge == 28 && b.min_pixels == 784 && b.max_pixels == 20 * 784 && b.prompt_tokens == 16384 &&
                      f.max_pixels == std::uint64_t{55} * 55 * 784,
                  "the vision image budget: 28-pixel cells, the budget or the max side squared");
        }

        // Next-turn history holding an image: every image lies before the next turn's opener.
        {
            ChatMessage user = msg(ChatRole::User, "describe");
            user.parts.push_back(image_part(120, 80, 6));
            const PromptInput input{.messages = {user, msg(ChatRole::Assistant, "a pattern")},
                                    .options  = {.continuation = infernix::PromptContinuationMode::NextTurnHistory}};
            const m5::PreparedPrompt prompt = frontend.prepare(input);
            check(prompt.data().images.size() == 1 && prompt.token_ids().back() == t.inst &&
                      image_ids_at(prompt, prompt.data().images[0]),
                  "next-turn history keeps its image");
        }

        // Refusals: no --vision, video, a broken image.
        {
            ChatMessage user = msg(ChatRole::User, "see");
            user.parts.push_back(image_part(64, 64, 7));
            const m5::Frontend text_only({.tokenizer = tokenizer}, {.max_context = 4096});
            check(refusal([&] { (void)text_only.prepare(PromptInput{.messages = {user}}); }) ==
                      infernix::RequestErrorKind::InvalidMedia,
                  "without --vision an image is refused");
            check(refusal([&] { (void)text_only.count_tokens(PromptInput{.messages = {user}}); }) ==
                      infernix::RequestErrorKind::InvalidMedia,
                  "without --vision count_tokens refuses an image too");
            user.parts.back().media.kind = infernix::MediaKind::Video;
            check(refusal([&] { (void)frontend.prepare(PromptInput{.messages = {user}}); }) ==
                      infernix::RequestErrorKind::InvalidMedia,
                  "a video is refused");
            user.parts.back().media.kind  = infernix::MediaKind::Image;
            user.parts.back().media.bytes = {1, 2, 3, 4};
            check(refusal([&] { (void)frontend.prepare(PromptInput{.messages = {user}}); }) ==
                      infernix::RequestErrorKind::InvalidMedia,
                  "a broken image is refused");
        }
        test_image_cache(tokenizer, vision);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " Mistral 5 frontend image checks failed\n";
        return 1;
    }
    std::cout << "Mistral 5 frontend images: spans and pixels in encoded order, geometry-only counts, prefix keys, "
                 "cap, budget, history, refusals, the image cache\n";
    return 0;
}
