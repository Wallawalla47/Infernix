#include "models/muse_glimmer/vision/media_preparation.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace infernix::models::muse_glimmer::vision {
namespace {

struct Grid {
    std::uint32_t h = 0, w = 0;
    bool operator==(const Grid&) const = default;
};

// The pinned Python reference chooses its first minimum from a set of <=4 tuples.
// Preserve CPython x64's stable tuple placement here: otherwise equal-scoring square
// grids can differ by an entire row/column between count and the reference processor.
std::uint64_t tuple_hash(Grid grid) noexcept {
    constexpr std::uint64_t p1 = 11400714785074694791ULL;
    constexpr std::uint64_t p2 = 14029467366897019727ULL;
    constexpr std::uint64_t p5 = 2870177450012600261ULL;
    auto hash = p5;
    for (const auto n : {grid.h, grid.w}) { hash = std::rotl(hash + n * p2, 31) * p1; }
    hash += 2ULL ^ (p5 ^ 3527539ULL);
    return hash == std::numeric_limits<std::uint64_t>::max() ? 1546275796ULL : hash;
}

std::uint32_t round_even(double x) {
    const auto whole = static_cast<std::uint32_t>(x);
    const auto frac = x - whole;
    return whole + unsigned(frac > 0.5 || (frac == 0.5 && whole % 2 != 0));
}

Grid resize_grid(std::uint32_t height, std::uint32_t width, std::uint32_t edge, std::uint32_t cap) {
    double h = double(height) / edge;
    double w = double(width) / edge;
    const double ratio = w / h;
    if (h * w > cap) {
        h = std::pow(cap / ratio, 0.5);
        w = h * ratio;
    }
    const std::array rows{static_cast<std::uint32_t>(std::floor(h)), static_cast<std::uint32_t>(std::ceil(h))};
    const std::array cols{static_cast<std::uint32_t>(std::floor(w)), static_cast<std::uint32_t>(std::ceil(w))};
    std::array<Grid, 8> slots{};
    std::array<bool, 8> occupied{};
    for (const auto y : rows) {
        for (const auto x : cols) {
            const Grid g{y, x};
            auto perturb = tuple_hash(g);
            auto ix = static_cast<unsigned>(perturb & 7);
            while (occupied[ix] && slots[ix] != g) {
                perturb >>= 5;
                ix = static_cast<unsigned>((ix * 5 + 1 + perturb) & 7);
            }
            slots[ix] = g;
            occupied[ix] = true;
        }
    }
    Grid chosen;
    const double aspect = double(height) / width;
    double error = std::numeric_limits<double>::infinity();
    for (const auto g : slots) {
        if (g.h == 0 || g.w == 0 || std::uint64_t(g.h) * g.w > cap) { continue; }
        const auto d = std::abs(double(g.h) / g.w - aspect);
        if (d < error) { chosen = g; error = d; }
    }
    if (chosen.h == 0) {
        chosen = {std::max(1U, round_even(h)), std::max(1U, round_even(w))};
    }
    if (std::uint64_t(chosen.h) * chosen.w > cap) {
        throw std::invalid_argument("Muse media aspect ratio has no grid within the processor token cap");
    }
    return chosen;
}

void validate(const Layout& l, Kind expected) {
    const bool video = expected == Kind::Video;
    const auto grid_edge = kMerge * (video ? kVideoPoolEdge : 1U);
    if ((expected != Kind::Image && expected != Kind::Video) || l.kind != expected || l.grid_t == 0 || l.grid_h == 0 || l.grid_w == 0 ||
            l.grid_h % grid_edge != 0 || l.grid_w % grid_edge != 0 ||
            l.sampled_frames == 0 || l.sampled_frames > (video ? kMaxSampledVideoFrames : 1U) ||
            l.grid_t != (l.sampled_frames + kTemporalPatch - 1) / kTemporalPatch ||
            l.target_height != std::uint64_t(l.grid_h) * kPatchEdge ||
            l.target_width != std::uint64_t(l.grid_w) * kPatchEdge ||
            l.tokens_per_group == 0 ||
            l.tokens_per_group != std::uint64_t(l.grid_h) * l.grid_w / (grid_edge * grid_edge) ||
            l.tokens_per_group > (video ? kMaxVideoTokensPerGroup : kMaxImageTokens)) {
        throw std::invalid_argument("invalid Muse media layout");
    }
}

void append_repeat(std::string& text, std::string_view token, std::uint32_t count) {
    for (std::uint32_t i = 0; i < count; ++i) { text += token; }
}

} // namespace

std::size_t Layout::patch_rows() const noexcept { return std::size_t(grid_t) * grid_h * grid_w; }
std::size_t Layout::projected_tokens() const noexcept { return std::size_t(grid_t) * tokens_per_group; }

Layout plan(Kind kind, std::uint32_t height, std::uint32_t width, std::uint32_t frames) {
    if (height == 0 || width == 0 || (kind != Kind::Image && kind != Kind::Video) ||
            frames == 0 || (kind == Kind::Image ? frames != 1 : frames > kMaxSampledVideoFrames)) {
        throw std::invalid_argument("invalid Muse source media geometry or frame count");
    }
    const bool video = kind == Kind::Video;
    const auto edge = kMerge * (video ? kVideoPoolEdge : 1U);
    const auto merged = resize_grid(height, width, kPatchEdge * edge, video ? kMaxVideoTokensPerGroup : kMaxImageTokens);
    return {kind, merged.h * kPatchEdge * edge, merged.w * kPatchEdge * edge, frames,
            (frames + kTemporalPatch - 1) / kTemporalPatch, merged.h * edge, merged.w * edge, merged.h * merged.w};
}

void pack_resized_rgb24(const Layout& layout, std::span<const std::span<const std::uint8_t>> frames,
                        std::span<std::uint8_t> output, const std::function<void()>& checkpoint) {
    validate(layout, layout.kind);
    const std::size_t frame_elements = std::size_t(layout.target_height) * layout.target_width * 3;
    if (frames.size() != layout.sampled_frames || output.size() != layout.packed_bytes() ||
            !std::all_of(frames.begin(), frames.end(), [&](auto frame) { return frame.size() == frame_elements; })) {
        throw std::invalid_argument("Muse RGB storage does not match its media layout");
    }
    auto* dst        = output.data();
    const auto times = layout.patch_bytes() / kFrameElements;
    for (std::uint32_t t = 0; t < layout.grid_t; ++t) {
        std::array<const std::uint8_t*, kTemporalPatch> source{};
        for (std::uint32_t dt = 0; dt < kTemporalPatch; ++dt) {
            source[dt] = frames[std::min(t * kTemporalPatch + dt, layout.sampled_frames - 1)].data();
        }
        for (std::uint32_t row = 0; row < layout.grid_h; ++row) {
            if (checkpoint) { checkpoint(); }
            for (std::uint32_t col = 0; col < layout.grid_w; ++col) {
                for (const auto* frame : std::span(source).first(times)) {
                    const auto* top = frame + (std::size_t(row * kPatchEdge) * layout.target_width + col * kPatchEdge) * 3;
                    for (std::uint32_t c = 0; c < 3; ++c) {
                        const auto stride = std::size_t(layout.target_width) * 3;
                        for (std::uint32_t y = 0; y < kPatchEdge; ++y) {
                            const auto* pixels = top + c + y * stride;
                            for (std::uint32_t x = 0; x < kPatchEdge; ++x) { *dst++ = pixels[x * 3]; }
                        }
                    }
                }
            }
        }
    }
}

std::string image_expansion(const Layout& layout) {
    validate(layout, Kind::Image);
    constexpr std::string_view start = "<|image_start|>", end = "<|image_end|>", patch = "<|patch|>";
    std::string out;
    out.reserve(start.size() + end.size() + patch.size() * layout.projected_tokens());
    out += start;
    append_repeat(out, patch, layout.tokens_per_group);
    out += end;
    return out;
}

std::string video_expansion(const Layout& layout, std::span<const double> timestamps) {
    validate(layout, Kind::Video);
    if (timestamps.size() != layout.sampled_frames ||
            !std::all_of(timestamps.begin(), timestamps.end(), [](double t) { return std::isfinite(t) && t >= 0; }) ||
            !std::is_sorted(timestamps.begin(), timestamps.end())) {
        throw std::invalid_argument("Muse video requires one monotonic timestamp per sampled frame");
    }
    constexpr std::string_view start = "<|vid_start|>", end = "<|vid_end|>";
    constexpr std::string_view separator = "<|vid_frame_separator|>", patch = "<|video|>";
    std::string out;
    out.reserve(start.size() + end.size() + layout.grid_t * (32 + separator.size()) +
                patch.size() * layout.projected_tokens());
    out += start;
    for (std::uint32_t t = 0; t < layout.grid_t; ++t) {
        std::array<char, 325> seconds{};
        const auto ts = timestamps[t * kTemporalPatch];
        const auto converted = std::to_chars(seconds.data(), seconds.data() + seconds.size(),
                                             ts == 0 ? 0.0 : ts, std::chars_format::fixed, 1);
        if (converted.ec != std::errc{}) { throw std::invalid_argument("Muse video timestamp is too large"); }
        out += "Time: ";
        out.append(seconds.data(), converted.ptr);
        out += 's';
        append_repeat(out, patch, layout.tokens_per_group);
        out += t + 1 < layout.grid_t ? separator : end;
    }
    return out;
}

} // namespace infernix::models::muse_glimmer::vision
