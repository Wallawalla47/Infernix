#include "models/muse_glimmer/vision/lanczos_rgb24.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace infernix::models::muse_glimmer::vision {
namespace {

constexpr std::uint32_t kChannels = 3;
constexpr std::uint32_t kMaxExtent = 1U << 18;

struct NearestRounding {
    int saved = std::fegetround();
    NearestRounding() { std::fesetround(FE_TONEAREST); }
    ~NearestRounding() { if (saved != -1) { std::fesetround(saved); } }
    NearestRounding(const NearestRounding&) = delete;
    NearestRounding& operator=(const NearestRounding&) = delete;
};

double sinc(double x) {
    if (x == 0) { return 1; }
    const double a = x * std::numbers::pi_v<double>;
    return std::sin(a) / a;
}

double lanczos(double x) {
    x = std::abs(x);
    return x < 3 ? sinc(x) * sinc(x / 3.0) : 0.0;
}

struct Run {
    std::uint32_t first;
    std::uint32_t count;
    std::size_t offset;
};

struct Axis {
    std::vector<Run> runs;
    std::vector<std::int16_t> weights;
    std::uint32_t longest = 0;
    unsigned precision = 0;

    std::span<const std::int16_t> coefficients(Run run) const noexcept {
        return std::span(weights).subspan(run.offset, run.count);
    }
    std::int32_t bias() const noexcept { return std::int32_t{1} << (precision - 1); }
    std::uint8_t publish(std::int32_t accumulator) const noexcept {
        return static_cast<std::uint8_t>(std::clamp(accumulator >> precision, 0, 255));
    }

    std::size_t resident_bytes() const noexcept {
        return runs.capacity() * sizeof(Run) + weights.capacity() * sizeof(std::int16_t);
    }
};

void work_check(const std::function<void()>& checkpoint) {
    if (checkpoint) { checkpoint(); }
}

Axis build_axis(std::uint32_t from, std::uint32_t to, std::size_t max_bytes,
                const std::function<void()>& checkpoint) {
    Axis axis;
    if (from == to) { return axis; }
    const double step = double(from) / double(to);
    const double width = 3 * std::max(1.0, step);
    const double inverse = 1.0 / std::max(1.0, step);
    const auto max_taps = 2 * static_cast<std::uint32_t>(std::ceil(width)) + 1;
    if (std::uint64_t(to) * sizeof(Run) > max_bytes) {
        throw std::length_error("Lanczos coefficient ranges exceed scratch limit");
    }
    axis.runs.reserve(to);
    std::size_t count = 0;
    for (std::uint32_t j = 0; j < to; ++j) {
        const double center = step * (j + 0.5);
        const auto begin = std::max(0, static_cast<int>(center - width + 0.5));
        const auto end = std::min(static_cast<int>(from), static_cast<int>(center + width + 0.5));
        const auto taps = static_cast<std::uint32_t>(std::clamp(end - begin, 0, static_cast<int>(max_taps)));
        if (taps == 0) { throw std::runtime_error("Lanczos resize generated an empty filter"); }
        axis.runs.push_back({static_cast<std::uint32_t>(begin), taps, count});
        axis.longest = std::max(axis.longest, taps);
        count += taps;
    }
    if (axis.runs.capacity() * sizeof(Run) + count * (sizeof(double) + sizeof(std::int16_t)) > max_bytes) {
        throw std::length_error("Lanczos coefficient scratch exceeds limit");
    }

    std::vector<double> coeffs(count);
    double maximum = 0;
    for (std::uint32_t j = 0; j < to; ++j) {
        if (j % 64 == 0) { work_check(checkpoint); }
        const auto run = axis.runs[j];
        const double center = step * (j + 0.5);
        auto row = std::span(coeffs).subspan(run.offset, run.count);
        double total = 0;
        for (std::uint32_t tap = 0; tap < run.count; ++tap) {
            row[tap] = lanczos((double(run.first + tap) - center + 0.5) * inverse);
            total += row[tap];
        }
        if (total == 0) { throw std::runtime_error("Lanczos resize generated a zero-sum filter"); }
        for (auto& weight : row) {
            weight /= total;
            maximum = std::max(maximum, weight);
        }
    }
    // Match ATen's uint8 INT16 tap quantization (v2.12.0/aten/src/ATen/native/cpu/UpSampleKernel.cpp),
    // not Pillow's different 22-bit coefficients.
    while (axis.precision < 22 && std::int32_t(0.5 + maximum * (std::int32_t{1} << (axis.precision + 1))) < 32768) {
        ++axis.precision;
    }
    if (axis.precision == 0) { throw std::runtime_error("Lanczos coefficient precision is unsupported"); }
    const auto scale = std::int32_t{1} << axis.precision;
    axis.weights.resize(count);
    for (const auto run : axis.runs) {
        std::uint64_t bound = static_cast<std::uint64_t>(axis.bias());
        for (std::size_t k = run.offset; k < run.offset + run.count; ++k) {
            const double x = coeffs[k] * scale;
            const auto q = static_cast<std::int32_t>(x + (x < 0 ? -0.5 : 0.5));
            if (q < std::numeric_limits<std::int16_t>::min() || q > std::numeric_limits<std::int16_t>::max()) {
                throw std::runtime_error("Lanczos fixed-point coefficient overflow");
            }
            axis.weights[k] = static_cast<std::int16_t>(q);
            bound += static_cast<std::uint64_t>(std::abs(q)) * 255;
        }
        if (bound > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
            throw std::runtime_error("Lanczos fixed-point accumulator overflow");
        }
    }
    return axis;
}

void horizontal(const Axis& axis, const std::uint8_t* input, std::uint8_t* output) {
    for (const auto run : axis.runs) {
        std::array<std::int32_t, kChannels> accumulators{axis.bias(), axis.bias(), axis.bias()};
        const auto* rgb = input + std::size_t(run.first) * kChannels;
        for (const auto c : axis.coefficients(run)) {
            accumulators[0] += c * rgb[0];
            accumulators[1] += c * rgb[1];
            accumulators[2] += c * rgb[2];
            rgb += kChannels;
        }
        for (const auto value : accumulators) { *output++ = axis.publish(value); }
    }
}

} // namespace

std::vector<std::uint8_t> resize_lanczos_rgb24(std::span<const std::uint8_t> rgb,
    std::uint32_t h, std::uint32_t w, std::uint32_t oh, std::uint32_t ow, Rgb24LanczosLimits limits,
    const std::function<void()>& checkpoint) {
    if (std::min({w, h, ow, oh}) == 0 || std::max({w, h, ow, oh}) > kMaxExtent) {
        throw std::invalid_argument("Lanczos RGB24 dimensions are invalid");
    }
    const std::size_t source_stride = std::size_t(w) * kChannels;
    const std::size_t target_stride = std::size_t(ow) * kChannels;
    if (rgb.size() != std::uint64_t(h) * source_stride) {
        throw std::invalid_argument("Lanczos RGB24 source size does not match its dimensions");
    }
    const auto result_size = std::uint64_t(oh) * target_stride;
    if (result_size > limits.max_output_bytes) { throw std::length_error("Lanczos RGB24 output exceeds limit"); }
    work_check(checkpoint);
    if (h == oh && w == ow) { return {rgb.begin(), rgb.end()}; }

    const NearestRounding rounding;
    const auto x = build_axis(w, ow, limits.max_scratch_bytes, checkpoint);
    const auto y = build_axis(h, oh, limits.max_scratch_bytes - x.resident_bytes(), checkpoint);
    const auto intermediate_rows = w == ow ? 0U : y.longest;
    const auto buffered_pixels = std::uint64_t(intermediate_rows) * target_stride;
    const auto scratch_size = x.resident_bytes() + y.resident_bytes() + buffered_pixels +
                              (h == oh ? 0 : target_stride * sizeof(std::int32_t));
    if (scratch_size > limits.max_scratch_bytes) { throw std::length_error("Lanczos RGB24 scratch exceeds limit"); }
    std::vector<std::uint8_t> result(static_cast<std::size_t>(result_size));
    if (h == oh) {
        for (std::size_t j = 0; j < h; ++j) {
            if (j % 16 == 0) { work_check(checkpoint); }
            horizontal(x, rgb.data() + j * source_stride, result.data() + j * target_stride);
        }
        return result;
    }

    // Every vertical support is monotonic. Cache only its live horizontal rows, not an
    // input-height by output-width intermediate; this bounds memory for extreme downscales.
    std::vector<std::uint8_t> ring(static_cast<std::size_t>(buffered_pixels));
    std::vector<std::int32_t> accumulators(target_stride);
    std::uint32_t first_not_generated = 0;
    for (std::uint32_t j = 0; j < oh; ++j) {
        if (j % 16 == 0) { work_check(checkpoint); }
        const auto run = y.runs[j];
        if (intermediate_rows) {
            first_not_generated = std::max(first_not_generated, run.first);
            while (first_not_generated < run.first + run.count) {
                if (first_not_generated % 16 == 0) { work_check(checkpoint); }
                const auto offset = std::size_t(first_not_generated % intermediate_rows) * target_stride;
                horizontal(x, rgb.data() + std::size_t(first_not_generated) * source_stride, ring.data() + offset);
                ++first_not_generated;
            }
        }
        std::fill(accumulators.begin(), accumulators.end(), y.bias());
        auto row = run.first;
        for (const auto c : y.coefficients(run)) {
            const auto* input = intermediate_rows ? ring.data() + std::size_t(row % intermediate_rows) * target_stride
                                                   : rgb.data() + std::size_t(row) * source_stride;
            for (std::size_t k = 0; k < target_stride; ++k) { accumulators[k] += c * input[k]; }
            ++row;
        }
        auto* dst = result.data() + std::size_t(j) * target_stride;
        for (std::size_t k = 0; k < target_stride; ++k) { dst[k] = y.publish(accumulators[k]); }
    }
    return result;
}

} // namespace infernix::models::muse_glimmer::vision
