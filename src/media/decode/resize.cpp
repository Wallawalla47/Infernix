#include "media/decode/resize.h"
#include "media/decode/round_even.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define INFERNIX_RESIZE_SSE2 1
#else
#define INFERNIX_RESIZE_SSE2 0
#endif

namespace infernix::media::decode {
namespace {

int round_even(double value) { return static_cast<int>(round_half_even(value)); }

double cubic(double x) {
    // Torchvision's antialiased bicubic path uses the Keys/Pillow coefficient.
    constexpr double a = -0.5;
    x                  = std::abs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a); }
    return 0.0;
}

struct Coefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<float> weights;
};

Coefficients coefficients(int input, int output) {
    Coefficients out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output + 1));
    const double scale    = static_cast<double>(input) / output;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = 2.0 * (scale >= 1.0 ? scale : 1.0);
    for (int dst = 0; dst < output; ++dst) {
        const double center = scale * (dst + 0.5);
        const int begin     = std::max(static_cast<int>(center - support + 0.5), 0);
        const int size      = std::min(static_cast<int>(center + support + 0.5), input) - begin;
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        double sum                                 = 0.0;
        for (int j = 0; j < size; ++j) {
            const double weight = cubic((j + begin - center + 0.5) * invscale);
            out.weights.push_back(static_cast<float>(weight));
            sum += weight;
        }
        if (sum == 0.0) { throw std::runtime_error("bicubic resize produced zero weights"); }
        const int first = out.offsets[static_cast<std::size_t>(dst)];
        for (std::size_t i = static_cast<std::size_t>(first); i < out.weights.size(); ++i) {
            out.weights[i] = static_cast<float>(out.weights[i] / sum);
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

// The resampling is defined for round-to-nearest-even; a caller that changed the thread's mode must not change pixels.
struct NearestRoundingScope {
    int saved = std::fegetround();
    NearestRoundingScope() { std::fesetround(FE_TONEAREST); }
    ~NearestRoundingScope() { std::fesetround(saved); }
    NearestRoundingScope(const NearestRoundingScope&) = delete;
    NearestRoundingScope& operator=(const NearestRoundingScope&) = delete;
};

// Every sum as a byte: to the nearest integer, ties to even (round_even), then to 0..255.
void store_bytes(const float* sums, std::size_t count, std::uint8_t* out) {
    std::size_t x = 0;
#if INFERNIX_RESIZE_SSE2
    for (; x + 16 <= count; x += 16) {
        const auto four = [&](std::size_t at) { return _mm_cvtps_epi32(_mm_loadu_ps(sums + x + at)); }; // the thread rounds to nearest here
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + x), _mm_packus_epi16(_mm_packs_epi32(four(0), four(4)), _mm_packs_epi32(four(8), four(12))));
    }
#endif
    for (; x < count; ++x) { out[x] = static_cast<std::uint8_t>(std::clamp(round_even(sums[x]), 0, 255)); }
}

} // namespace

Image resize_bicubic(const Image& input, int width, int height, const std::function<void()>& checkpoint) {
    if (width <= 0 || height <= 0 || input.width <= 0 || input.height <= 0) {
        throw std::invalid_argument("bicubic resize needs positive sizes");
    }
    if (std::max(input.width, input.height) > kMaxResizeSide) {
        throw Error(ErrorKind::BudgetExceeded, "a picture " + std::to_string(input.width) + " x " + std::to_string(input.height) +
                                                   " pixels in size is not resized: a side may have " + std::to_string(kMaxResizeSide));
    }
    const NearestRoundingScope rounding;
    const auto check = [&] {
        if (checkpoint) { checkpoint(); }
    };
    // A video's frames have one size: each thread keeps the last weights of each direction.
    struct Kept {
        int from = 0, to = 0;
        Coefficients weights;
        const Coefficients& of(int input, int output) {
            if (from != input || to != output) {
                from    = 0; // should this throw
                weights = coefficients(input, output);
                from = input, to = output;
            }
            return weights;
        }
    };
    static thread_local Kept across_kept, down_kept;
    const Coefficients& horizontal = across_kept.of(input.width, width);
    const Coefficients& vertical   = down_kept.of(input.height, height);
    // The rows an output row reads, resized across, in a ring: input height x output width x 3 bytes, all of them at once, were 8 GB
    // for a picture of one column (IC-D276).
    const std::size_t row = static_cast<std::size_t>(width) * 3;
    int live              = 1;
    for (int y = 0; y < height; ++y) {
        live = std::max(live, vertical.offsets[static_cast<std::size_t>(y + 1)] - vertical.offsets[static_cast<std::size_t>(y)]);
    }
    std::vector<std::uint8_t> ring(static_cast<std::size_t>(live) * row);
    std::vector<float> across(row);
    const auto resize_across = [&](int y) {
        std::uint8_t* destination = ring.data() + static_cast<std::size_t>(y % live) * row;
        const std::uint8_t* line  = input.rgb.data() + static_cast<std::size_t>(y) * input.width * 3;
#if INFERNIX_RESIZE_SSE2
        // A pixel's three channels in one register, multiplied and added one tap after another as below. Four bytes are read: not
        // for the line's last pixel.
        const std::uint8_t* const last_pixel = line + (static_cast<std::size_t>(input.width) - 1) * 3;
        const __m128i zero                   = _mm_setzero_si128();
        for (int x = 0; x < width; ++x) {
            const int first = horizontal.offsets[static_cast<std::size_t>(x)], last = horizontal.offsets[static_cast<std::size_t>(x + 1)];
            __m128 value               = _mm_setzero_ps();
            const std::uint8_t* source = line + static_cast<std::size_t>(horizontal.starts[static_cast<std::size_t>(x)]) * 3;
            for (int i = first; i < last; ++i, source += 3) {
                std::uint32_t pixel = 0;
                std::memcpy(&pixel, source, source == last_pixel ? 3 : 4);
                const __m128i wide = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(static_cast<int>(pixel)), zero), zero);
                value = _mm_add_ps(value, _mm_mul_ps(_mm_set1_ps(horizontal.weights[static_cast<std::size_t>(i)]), _mm_cvtepi32_ps(wide)));
            }
            alignas(16) std::array<float, 4> channels;
            _mm_store_ps(channels.data(), value);
            std::copy_n(channels.begin(), 3, across.begin() + static_cast<std::ptrdiff_t>(x) * 3);
        }
        store_bytes(across.data(), row, destination);
#else
        for (int x = 0; x < width; ++x, destination += 3) {
            const int first = horizontal.offsets[static_cast<std::size_t>(x)];
            const int last  = horizontal.offsets[static_cast<std::size_t>(x + 1)];
            std::array<float, 3> value{};
            const std::uint8_t* source = line + static_cast<std::size_t>(horizontal.starts[static_cast<std::size_t>(x)]) * 3;
            for (int i = first; i < last; ++i, source += 3) {
                const float weight = horizontal.weights[static_cast<std::size_t>(i)];
                value[0] += weight * source[0];
                value[1] += weight * source[1];
                value[2] += weight * source[2];
            }
            for (int c = 0; c < 3; ++c) { destination[c] = static_cast<std::uint8_t>(std::clamp(round_even(value[c]), 0, 255)); }
        }
#endif
    };

    Image out;
    out.width  = width;
    out.height = height;
    out.rgb.resize(static_cast<std::size_t>(height) * row);
    std::vector<float> sums(row);
    int next = 0; // the first input row not resized yet
    for (int y = 0; y < height; ++y) {
        if (y % 16 == 0) { check(); }
        const int first = vertical.offsets[static_cast<std::size_t>(y)];
        const int count = vertical.offsets[static_cast<std::size_t>(y + 1)] - first;
        const int begin = vertical.starts[static_cast<std::size_t>(y)];
        for (; next < begin + count; ++next) {
            if (next % 16 == 0) { check(); }
            if (next >= begin) { resize_across(next); }
        }
        std::fill(sums.begin(), sums.end(), 0.0F);
        for (int i = 0; i < count; ++i) {
            const float weight         = vertical.weights[static_cast<std::size_t>(first + i)];
            const std::uint8_t* source = ring.data() + static_cast<std::size_t>((begin + i) % live) * row;
            for (std::size_t x = 0; x < row; ++x) { sums[x] += weight * source[x]; }
        }
        store_bytes(sums.data(), row, out.rgb.data() + static_cast<std::size_t>(y) * row);
    }
    return out;
}

} // namespace infernix::media::decode
