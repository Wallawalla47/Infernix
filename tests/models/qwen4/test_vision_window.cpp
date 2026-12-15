// The Vision encode window's planning and visual columns (program/vision_window.h; design §19.3.2,
// test VT3's visual cases), host only. The oracle is direct enumeration over the token positions.
// Checks: a chunk's handoff slice and call-local columns, an image starting exactly at a chunk
// boundary, a chunk with no image token, the MTP cell mapping (cell c takes token c + 1, so a
// chunk's last cell can take the next chunk's first image token); placement W (one step, the
// handoff only lent) against L (handoff and window lent, several layers per step); items inside the
// reused prefix are not encoded, and a reused prefix ending inside an item is refused.

#include "models/qwen4/program/vision_window.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4   = infernix::models::qwen4;
namespace qwen = infernix::models::qwen3_5;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The oracle: handoff columns of tokens in [a, b) and their positions relative to `base`.
std::pair<std::uint32_t, std::vector<std::int32_t>> enumerate(const std::vector<std::uint32_t>& visual, std::uint32_t a,
                                                               std::uint32_t b, std::uint32_t base) {
    std::uint32_t first = static_cast<std::uint32_t>(visual.size());
    std::vector<std::int32_t> columns;
    for (std::uint32_t i = 0; i < visual.size(); ++i) {
        if (visual[i] >= a && visual[i] < b) {
            if (columns.empty()) { first = i; }
            columns.push_back(static_cast<std::int32_t>(visual[i] - base));
        }
    }
    return {columns.empty() ? 0 : first, columns};
}

void check_slice(const std::vector<std::uint32_t>& visual, std::uint32_t a, std::uint32_t b, std::uint32_t base,
                 const std::string& what) {
    std::vector<std::int32_t> words(b - a + 1, -1);
    const q4::VisualSlice got = q4::visual_slice(visual, a, b, base, words);
    const auto [first, columns] = enumerate(visual, a, b, base);
    bool ok = got.count == columns.size() && (columns.empty() || got.first == first);
    for (std::size_t i = 0; ok && i < columns.size(); ++i) { ok = words[i] == columns[i]; }
    check(ok, what);
}

// RX-85: the tower attends within each temporal group, so a video of G groups of S patches costs G * S^2 pairs. The
// oracle is the closed form of the planner's time model for the review's case: 12,288 patches, 27 layers, hidden 1,152,
// a 200 MiB pass in a 512 MiB workspace, no staging.
void check_attention_pricing() {
    constexpr std::uint64_t kFrame = 256;
    constexpr std::uint32_t kPatches = 12288, kOut = 2048, kHidden = 1152, kDepth = 27;
    const auto seconds_for = [&](std::uint64_t pairs) {
        return q4::kVisionGemmFlopsPerPatch * kPatches / q4::kVisionGemmFlops +
               27.0 * 4.0 * static_cast<double>(pairs) * kHidden / q4::kVisionAttentionFlops;
    };
    const auto plan_for = [&](std::uint64_t groups) {
        const std::uint64_t spatial = kPatches / groups;
        const std::vector<q4::VisionWindowItem> item{{10, 10 + kPatches / 4, kPatches, kPatches / 4,
                                                      q4::vision_attention_pairs(groups, spatial)}};
        return q4::plan_vision_window(item, 0, 200ULL << 20, 0, 512ULL << 20, kFrame, kOut, kHidden, kDepth);
    };
    // A still (one group) is priced on P^2, as before: 416.6 ms, two steps, the pass leased with its handoff.
    const q4::VisionWindowPlan still = plan_for(1);
    check(std::abs(still.seconds - seconds_for(std::uint64_t{kPatches} * kPatches)) < 1e-12 && still.lease && still.steps == 2,
          "a still keeps its P^2 attention pricing: 2 steps");
    // 12 groups (24 frames at 512 x 512): 129.6 ms, one step from the workspace, only the 12 MiB handoff lent.
    const q4::VisionWindowPlan video = plan_for(12);
    check(std::abs(video.seconds - seconds_for(12ULL * 1024 * 1024)) < 1e-12 && std::abs(video.seconds - 0.1296) < 1e-4,
          "a 12-group video is priced on G * S^2 pairs (129.6 ms)");
    check(!video.lease && video.steps == 1 && video.lease_bytes == 2ULL * kOut * (kPatches / 4),
          "a 12-group video runs in one step and lends only its handoff");
    // The old pricing of the same item (every patch in one segment) took two steps and leased 212 MiB.
    const std::vector<q4::VisionWindowItem> as_one{{10, 10 + kPatches / 4, kPatches, kPatches / 4,
                                                    std::uint64_t{kPatches} * kPatches}};
    const q4::VisionWindowPlan old_pricing =
        q4::plan_vision_window(as_one, 0, 200ULL << 20, 0, 512ULL << 20, kFrame, kOut, kHidden, kDepth);
    check(old_pricing.steps == 2 && old_pricing.lease && video.steps < old_pricing.steps &&
              video.lease_bytes < old_pricing.lease_bytes,
          "grouped pricing takes fewer steps and a smaller lease than P^2 pricing of the same video");
    const q4::VisionWindowPlan two_groups = plan_for(2);
    check(std::abs(two_groups.seconds - 0.2600) < 1e-3 && two_groups.steps == 2,
          "two groups: 260.0 ms, still two steps");
    // Pairs add across the encoded items only: a video inside the reused prefix is not priced.
    const std::vector<q4::VisionWindowItem> mixed{
        {10, 74, 3072, 768, q4::vision_attention_pairs(12, 256)},
        {100, 164, 256, 64, 256ULL * 256}};
    const q4::VisionWindowPlan suffix = q4::plan_vision_window(mixed, 80, 1 << 20, 0, 512ULL << 20, kFrame, kOut, kHidden, kDepth);
    const double expected = q4::kVisionGemmFlopsPerPatch * 256 / q4::kVisionGemmFlops +
                            27.0 * 4.0 * 256.0 * 256.0 * kHidden / q4::kVisionAttentionFlops;
    check(suffix.items.size() == 1 && std::abs(suffix.seconds - expected) < 1e-12,
          "the suffix's time sums only the encoded items' pairs");
    // The layer count is the tower's: a 12-layer tower's attention costs 12/27 of a 27-layer one.
    check(std::abs(q4::vision_seconds(0, 1ULL << 24, kHidden, 12) * 27.0 / 12.0 - q4::vision_seconds(0, 1ULL << 24, kHidden, 27)) <
              1e-12,
          "attention time scales with the actual layer count");
}

// The Qwen4-35B-A3B tower's linears at their BF16 geometry (hidden 1,152, MLP 4,304, 27 layers, output 2,048).
qwen::VisionConfig tower_config() {
    qwen::VisionConfig config;
    config.depth                   = 27;
    config.hidden_size             = 1152;
    config.intermediate_size       = 4304;
    config.num_heads               = 16;
    config.patch_size              = 16;
    config.temporal_patch_size     = 2;
    config.spatial_merge_size      = 2;
    config.num_position_embeddings = 2304;
    config.position_grid_side      = 48;
    return config;
}

qwen::execution::VisionPassGeometry tower_geometry() {
    const auto linear = [](std::int32_t n, std::int32_t k) {
        return qwen::execution::VisionLinearGeometry{.qtype = infernix::QType::BF16, .n = n, .k = k,
                                                     .policy = infernix::ops::LinearPolicy::A16Only};
    };
    qwen::execution::VisionPassGeometry geometry{.patch_embedding = linear(1152, 1536),
                                                 .merger_fc1      = linear(4608, 4608),
                                                 .merger_fc2      = linear(2048, 4608),
                                                 .layers          = {}};
    geometry.layers.assign(27, {linear(3456, 1152), linear(1152, 1152), linear(4304, 1152), linear(1152, 4304)});
    return geometry;
}

// RX-86: the resident window follows what an admissible mix can need. The oracle is the planner itself: the lease
// plan_vision_window asks for the mix's actual pass layout (plan_vision_pass of its items).
void check_resident_window() {
    const qwen::VisionConfig config                 = tower_config();
    const qwen::execution::VisionPassGeometry geometry = tower_geometry();
    constexpr std::uint32_t kOut = 2048, kAggregate = 32768;
    constexpr std::uint64_t kStaging = 136'000'000; // an offloaded tower's staging, so the arena term is exercised too
    const auto mib = [](std::uint64_t bytes) { return static_cast<double>(bytes) / (1 << 20); };
    const auto lease_of = [&](std::uint32_t count, std::uint32_t tokens, std::uint64_t staging) {
        std::vector<q4::VisionWindowItem> items;
        std::vector<std::size_t> patches;
        std::uint32_t at = 10;
        for (std::uint32_t i = 0; i < count; ++i) {
            items.push_back({at, at + tokens, tokens * 4, tokens, std::uint64_t{tokens} * 4 * tokens * 4});
            patches.push_back(std::size_t{tokens} * 4);
            at += tokens + 2;
        }
        const std::size_t pass = qwen::execution::plan_vision_pass(config, geometry, patches).bytes;
        return q4::plan_vision_window(items, 0, pass, staging, 512ULL << 20, 256, kOut, config.hidden_size, config.depth)
            .lease_bytes;
    };
    // Today's reservation: the aggregate handoff and the pass of one compiled-limit item.
    const auto before = [&](std::uint64_t staging) {
        const std::size_t largest[] = {16384 * 4};
        return (2ULL * kOut * kAggregate + 255) / 256 * 256 + staging +
               qwen::execution::plan_vision_pass(config, geometry, largest).bytes;
    };
    struct Mix {
        std::uint32_t count, tokens;
    };
    const Mix mixes[] = {{1, 16384}, {2, 16384}, {2, 12288}, {4, 8192}, {8, 4096}, {32, 1024}, {32768, 1}};
    for (const std::uint64_t staging : {std::uint64_t{0}, kStaging}) {
        const std::uint64_t bound = q4::resident_vision_window_bound(config, geometry, kOut, staging, 16384, kAggregate);
        for (const Mix mix : mixes) {
            const std::uint64_t lease = lease_of(mix.count, mix.tokens, staging);
            std::printf("  window mix %5u x %5u tokens, staging %3.0f MiB: planned lease %8.2f MiB, bound %8.2f MiB, before %8.2f MiB\n",
                        mix.count, mix.tokens, mib(staging), mib(lease), mib(bound), mib(before(staging)));
            check(lease <= bound, "the resident window covers " + std::to_string(mix.count) + " x " + std::to_string(mix.tokens) +
                                      " tokens (staging " + std::to_string(staging) + ")");
        }
        // The defect: today's reservation refuses two 16,384-token items although each is within the limits.
        check(lease_of(2, 16384, staging) > before(staging), "the old reservation was short of two 16,384-token items");
        // A smaller item cap needs less than today's reservation, and still covers every mix under it.
        const std::uint64_t capped = q4::resident_vision_window_bound(config, geometry, kOut, staging, 4096, kAggregate);
        check(capped < before(staging), "a 4,096-token item cap reserves less than the uncapped start did");
        for (const Mix mix : {Mix{1, 4096}, Mix{8, 4096}, Mix{32, 1024}, Mix{32768, 1}}) {
            check(lease_of(mix.count, mix.tokens, staging) <= capped,
                  "the 4,096-cap window covers " + std::to_string(mix.count) + " x " + std::to_string(mix.tokens));
        }
        std::printf("  staging %3.0f MiB: bound 16,384 cap %.2f MiB, 4,096 cap %.2f MiB, before %.2f MiB\n", mib(staging), mib(bound),
                    mib(capped), mib(before(staging)));
    }
    // A context shorter than the limits bounds both: no prompt holds more visual tokens than it has.
    check(q4::resident_vision_window_bound(config, geometry, kOut, 0, 2048, 2048) < q4::resident_vision_window_bound(config, geometry, kOut, 0, 4096, 4096),
          "the bound grows with the context below the limits");
}

} // namespace

int main() {
    try {
        // Two images: tokens [10, 64) and [100, 130) of a 160-token prompt.
        std::vector<std::uint32_t> visual;
        for (std::uint32_t t = 10; t < 64; ++t) { visual.push_back(t); }
        for (std::uint32_t t = 100; t < 130; ++t) { visual.push_back(t); }
        // Prefill chunks of 32 and of 10 (the second image starts at a chunk boundary).
        for (const std::uint32_t chunk : {32U, 10U, 7U}) {
            for (std::uint32_t begin = 0; begin < 160; begin += chunk) {
                check_slice(visual, begin, std::min(begin + chunk, 160U), begin,
                            "chunk [" + std::to_string(begin) + ", +" + std::to_string(chunk) + ")");
            }
        }
        std::vector<std::int32_t> words(16, -1);
        check(q4::visual_slice(visual, 70, 86, 70, words).count == 0, "a chunk without image tokens has no columns");
        const q4::VisualSlice at_boundary = q4::visual_slice(visual, 100, 110, 100, words);
        check(at_boundary.first == 54 && at_boundary.count == 10 && words[0] == 0,
              "an image starting at the chunk boundary takes handoff column 54 at call column 0");
        // MTP cells of chunk [0, 10): cell c takes token c + 1; cell 9 takes token 10, the first image
        // token, which the next chunk holds.
        const q4::VisualSlice cells = q4::visual_slice(visual, 1, 11, 1, words);
        check(cells.first == 0 && cells.count == 1 && words[0] == 9,
              "the last MTP cell of a chunk takes the next chunk's first image token");

        // Placement. Frames of 2,764,800 bytes; the handoff is 2 * 2560 bytes per token.
        constexpr std::uint64_t kFrame = 2'764'800;
        const std::vector<q4::VisionWindowItem> small{{10, 74, 256, 64, 256ULL * 256}};
        const q4::VisionWindowPlan w = q4::plan_vision_window(small, 0, 3'500'000, 136'000'000, 512ULL << 20, kFrame,
                                                              2560, 1152, 27);
        check(!w.lease && w.steps == 1 && w.frames == 1 && w.handoff_bytes == 2ULL * 2560 * 64,
              "a small image runs from the workspace in one step, lending one frame for its handoff");
        const std::vector<q4::VisionWindowItem> large{{10, 16394, 65536, 16384, 65536ULL * 65536}};
        const q4::VisionWindowPlan l = q4::plan_vision_window(large, 0, 900'000'000, 136'000'000, 512ULL << 20, kFrame,
                                                              2560, 1152, 27);
        check(l.lease && l.steps > 1 && l.layers_per_step >= 1 && l.layers_per_step < 27, "the largest item leases a run in steps");
        check(l.frames == (((2ULL * 2560 * 16384 + 255) / 256 * 256) + l.window_bytes + kFrame - 1) / kFrame,
              "the lease covers the handoff then the window");

        // Reuse: items inside the reused prefix are skipped; a prefix ending inside an item is refused.
        const std::vector<q4::VisionWindowItem> two{{10, 74, 256, 64, 256ULL * 256}, {100, 164, 256, 64, 256ULL * 256}};
        const q4::VisionWindowPlan reused = q4::plan_vision_window(two, 80, 3'500'000, 0, 512ULL << 20, kFrame, 2560, 1152, 27);
        check(reused.items.size() == 1 && reused.items[0] == 1 && reused.encoded_tokens == 64,
              "an item inside the reused prefix is not encoded");
        check(q4::plan_vision_window(two, 200, 1, 0, 512ULL << 20, kFrame, 2560, 1152, 27).items.empty(),
              "every item reused: nothing to encode");
        bool threw = false;
        try {
            (void)q4::plan_vision_window(two, 40, 1, 0, 512ULL << 20, kFrame, 2560, 1152, 27);
        } catch (const std::logic_error&) { threw = true; }
        check(threw, "a reused prefix ending inside an item is refused");

        check_attention_pricing();
        check_resident_window();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        ++failures;
    }
    std::printf(failures == 0 ? "qwen4 vision window checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
