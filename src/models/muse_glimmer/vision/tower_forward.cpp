#include "models/muse_glimmer/vision/tower_forward.h"

#include "ops/common/canonical_math.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>

namespace infernix::models::muse_glimmer::vision {
namespace {

namespace canon = ops::canon;

float bf(float x) { return canon::bf16_to_f32(canon::f32_to_bf16_rn(x)); }

std::uint8_t word(const std::byte* p) { return std::to_integer<std::uint8_t>(*p); }

float bfword(const std::byte* p) {
    return canon::bf16_to_f32(static_cast<std::uint16_t>(word(p) | (std::uint16_t(word(p + 1)) << 8)));
}

float e4m3(std::uint8_t code) {
    if ((code & 127) == 127) { throw std::invalid_argument("non-finite Muse packed E4M3 value"); }
    const auto value = canon::e4m3_value(code & 127);
    return code & 128 ? -value : value;
}

float exponent_scale(std::uint8_t exp) {
    if (exp == 255) { throw std::invalid_argument("non-finite Muse packed UE8M0 scale"); }
    return exp == 0 ? 0x1p-127F : canon::f32_from_bits(std::uint32_t(exp) << 23);
}

class Matrix {
public:
    explicit Matrix(const WeightView& view) : r_(contiguous_weight_region(view)), g_(r_.parent->geometry) {
        if (view.shape.empty() || view.shape.size() > 2 || !r_.parent->data) {
            throw std::invalid_argument("Muse CPU reference requires resident linear weights");
        }
        rows = static_cast<std::size_t>(view.shape[0]);
        cols = view.shape.size() == 1 ? 1 : static_cast<std::size_t>(view.shape[1]);
        if (!rows || !cols || r_.end - r_.begin != rows * cols || r_.begin % cols != 0 ||
                r_.end > g_.elements || (view.shape.size() == 2 &&
                (g_.shape.size() != 2 || g_.shape[1] != cols))) {
            throw std::invalid_argument("invalid Muse CPU weight region");
        }
        switch (g_.format) {
        case QType::BF16:
            if (g_.layout != QuantLayout::Contiguous) { throw std::invalid_argument("invalid Muse BF16 layout"); }
            break;
        case QType::FP8_E4M3FN_G32_E8M0:
            if (g_.layout != QuantLayout::G32ScaleRows16 || g_.group_size != 32 || cols % 32) {
                throw std::invalid_argument("invalid Muse MXFP8 layout");
            }
            break;
        case QType::NVFP4_MUL:
            if (g_.layout != QuantLayout::BlockScaleK16M128x4 || g_.group_size != 16 || cols % 16 ||
                    !std::isfinite(r_.parent->weight_multiplier) || r_.parent->weight_multiplier <= 0) {
                throw std::invalid_argument("invalid Muse W4A16 NVFP4 multiplier/planes");
            }
            break;
        default: throw std::invalid_argument("unexpected Muse vision weight format");
        }
    }

    [[nodiscard]] QType type() const noexcept { return g_.format; }

    float at(std::size_t row, std::size_t col) const {
        const auto* data = r_.parent->data;
        if (g_.format == QType::BF16) { return bfword(data + (r_.begin + row * cols + col) * 2); }
        const auto phys = r_.begin / cols + row;
        const auto* codes = data + phys * g_.code_bytes_per_row;
        if (g_.format == QType::FP8_E4M3FN_G32_E8M0) {
            const auto group = col / 32;
            const auto m = g_.scale_offset + ((phys / 16) * (cols / 32) + group) * 16 + phys % 16;
            return e4m3(word(codes + col)) * exponent_scale(word(data + m));
        }
        const auto swizzle = weight_scale_offset(g_, phys, col / 16);
        const auto scale = e4m3(word(data + swizzle));
        const auto byte = word(codes + col / 2);
        const auto fp4 = (byte >> ((col % 2) * 4)) & 15;
        return (0.5F * float(canon::e2m1_x2(fp4)) * scale) * r_.parent->weight_multiplier;
    }

    std::size_t rows = 0, cols = 0;

private:
    WeightRegion r_;
    const WeightGeometry& g_;
};

void gelu(std::span<float> values) {
    for (auto& x : values) { x = bf(x * 0.5F * (1.0F + std::erf(x * 0.7071067811865475F))); }
}

std::vector<float> norm(const HostAffine& params, std::span<const float> input, std::size_t n) {
    const Matrix a(params.weight), b(params.bias);
    if (a.type() != QType::BF16 || b.type() != QType::BF16 ||
            a.cols != 1 || b.cols != 1 || a.rows != n || b.rows != n || !n || input.size() % n) {
        throw std::invalid_argument("invalid Muse LayerNorm shape");
    }
    std::vector<float> out(input.size());
    for (std::size_t start = 0; start < input.size(); start += n) {
        float mean = 0.0F, variance = 0.0F;
        for (std::size_t k = 0; k < n; ++k) { mean += input[start + k]; }
        mean /= float(n);
        for (std::size_t k = 0; k < n; ++k) {
            const auto t = input[start + k] - mean;
            variance += t * t;
        }
        const auto inv_std = 1.0F / std::sqrt(variance / float(n) + 1e-5F);
        for (std::size_t k = 0; k < n; ++k) {
            out[start + k] = bf((input[start + k] - mean) * inv_std * a.at(k, 0) + b.at(k, 0));
        }
    }
    return out;
}

void residual(std::span<float> dst, std::span<const float> src) {
    if (dst.size() != src.size()) { throw std::invalid_argument("invalid Muse vision residual shape"); }
    for (std::size_t i = 0; i < dst.size(); ++i) { dst[i] = bf(dst[i] + src[i]); }
}

void rotate_qk(std::span<float> qkv, const TowerPlan& p, std::size_t hidden, std::uint32_t heads, float theta) {
    const std::size_t width = hidden / heads, half = width / 2, quarter = width / 4;
    std::vector<float> inv(quarter), c(half), s(half);
    for (std::size_t j = 0; j < quarter; ++j) { inv[j] = 1.0F / std::pow(theta, float(j) / float(quarter)); }
    for (std::size_t t = 0; t < p.rotary_wh1.size(); ++t) {
        for (std::size_t j = 0; j < half; ++j) {
            const auto angle = float(p.rotary_wh1[t][j / quarter]) * inv[j % quarter];
            c[j] = bf(std::cos(angle));
            s[j] = bf(std::sin(angle));
        }
        auto* token = qkv.data() + t * 3 * hidden;
        for (std::size_t lead = 0; lead < 2 * hidden; lead += width) {
            for (std::size_t j = 0; j < half; ++j) {
                const auto a = token[lead + j], b = token[lead + j + half];
                token[lead + j] = bf(a * c[j] - b * s[j]);
                token[lead + j + half] = bf(b * c[j] + a * s[j]);
            }
        }
    }
}

std::vector<float> eager_attention(std::span<const float> qkv, std::span<const std::uint32_t> ends,
                                   std::size_t hidden, std::uint32_t heads) {
    const auto rows = qkv.size() / (3 * hidden);
    const auto dim = hidden / heads;
    const auto scale = 1.0F / std::sqrt(float(dim));
    if (ends.empty() || ends.front() != 0 || ends.back() != rows ||
            !std::is_sorted(ends.begin(), ends.end())) {
        throw std::invalid_argument("invalid Muse attention segment boundaries");
    }
    std::vector<float> output(rows * hidden), scores;
    for (std::size_t segment = 1; segment < ends.size(); ++segment) {
        const auto first = ends[segment - 1], last = ends[segment];
        scores.resize(last - first);
        for (auto q = first; q < last; ++q) {
            for (std::size_t h = 0; h < hidden; h += dim) {
                const float* query = qkv.data() + std::size_t(q) * 3 * hidden + h;
                float max = -std::numeric_limits<float>::infinity();
                for (auto k = first; k < last; ++k) {
                    const auto* key = qkv.data() + std::size_t(k) * 3 * hidden + hidden + h;
                    float dot = 0;
                    for (std::size_t j = 0; j < dim; ++j) { dot += query[j] * key[j]; }
                    const auto logit = bf(bf(dot) * scale);
                    scores[k - first] = logit;
                    max = std::max(max, logit);
                }
                float v = 0;
                for (auto& z : scores) { z = std::exp(z - max); v += z; }
                for (auto& z : scores) { z = bf(z / v); }
                for (std::size_t j = 0; j < dim; ++j) {
                    float sum = 0;
                    for (auto k = first; k < last; ++k) {
                        sum += qkv[std::size_t(k) * 3 * hidden + 2 * hidden + h + j] * scores[k - first];
                    }
                    output[std::size_t(q) * hidden + h + j] = bf(sum);
                }
            }
        }
    }
    return output;
}

} // namespace

float read_weight_value(const WeightView& view, std::size_t row, std::size_t col) {
    const Matrix w(view);
    if (row >= w.rows || col >= w.cols) { throw std::out_of_range("Muse CPU weight coordinate"); }
    return w.at(row, col);
}

std::vector<float> project_host(const HostAffine& weights, std::span<const float> input, MxActivation mx) {
    const Matrix w(weights.weight);
    if (weights.weight.shape.size() != 2 || input.size() % w.cols ||
            (mx != MxActivation::A16Reference && mx != MxActivation::DynamicE4M3)) {
        throw std::invalid_argument("invalid Muse CPU matmul shape");
    }
    const auto tokens = input.size() / w.cols;
    if (tokens && w.rows > std::vector<float>().max_size() / tokens) {
        throw std::length_error("Muse CPU projection output size overflow");
    }
    std::vector<float> values(input.size()), result(tokens * w.rows), bias;
    std::transform(input.begin(), input.end(), values.begin(), bf);
    if (!weights.bias.parts.empty()) {
        const Matrix b(weights.bias);
        if (b.rows != w.rows || b.cols != 1 || b.type() != QType::BF16) {
            throw std::invalid_argument("invalid Muse CPU bias shape or format");
        }
        bias.reserve(w.rows);
        for (std::size_t n = 0; n < w.rows; ++n) { bias.push_back(b.at(n, 0)); }
    }
    if (w.type() == QType::FP8_E4M3FN_G32_E8M0 && mx == MxActivation::DynamicE4M3) {
        for (std::size_t i = 0; i < values.size(); i += 32) {
            float block[32];
            std::copy_n(values.data() + i, 32, block);
            const auto q = canon::mxfp8_group(block);
            const auto scale = exponent_scale(q.exponent);
            for (std::size_t j = 0; j < 32; ++j) { values[i + j] = e4m3(q.code[j]) * scale; }
        }
    }
    // Output channels are independent: threads share them, and an error of one reaches the caller.
    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    std::mutex guard;
    const auto work = [&] {
        try {
            std::vector<float> one_weight_row(w.cols);
            for (std::size_t n = next++; n < w.rows; n = next++) {
                for (std::size_t k = 0; k < w.cols; ++k) { one_weight_row[k] = w.at(n, k); }
                for (std::size_t t = 0; t < tokens; ++t) {
                    float sum = 0;
                    const auto* a = values.data() + t * w.cols;
                    for (std::size_t k = 0; k < w.cols; ++k) { sum += a[k] * one_weight_row[k]; }
                    result[t * w.rows + n] = bf(sum + (bias.empty() ? 0.0F : bias[n]));
                }
            }
        } catch (...) {
            const std::scoped_lock lock(guard);
            if (!error) { error = std::current_exception(); }
        }
    };
    {
        const auto threads = w.rows * w.cols < 65536 ? 1U : std::clamp(std::thread::hardware_concurrency() / 2, 1U, 16U);
        std::vector<std::jthread> pool;
        for (unsigned i = 1; i < threads; ++i) { pool.emplace_back(work); }
        work();
    }
    if (error) { std::rethrow_exception(error); }
    return result;
}

std::vector<float> embed_host(const HostPatchEmbed& params, const TowerPlan& p, std::span<const float> patches) {
    const Matrix table(params.positions);
    if (table.type() != QType::BF16 || Matrix(params.patch.weight).type() != QType::BF16) {
        throw std::invalid_argument("Muse patch embedding and learned position table must be BF16");
    }
    auto values = project_host(params.patch, patches, MxActivation::A16Reference);
    const auto hidden = table.cols;
    const auto n = p.learned_position.size();
    if (!hidden || values.size() != n * hidden || p.raster.size() != n) {
        throw std::invalid_argument("invalid Muse patch/learned position tensor shape");
    }
    for (std::size_t row = 0; row < n; ++row) {
        const auto& pos = p.learned_position[row];
        for (std::size_t ch = 0; ch < hidden; ++ch) {
            float sum = 0;
            for (std::size_t k = 0; k < pos.index.size(); ++k) {
                if (pos.index[k] >= table.rows) { throw std::invalid_argument("invalid Muse learned position table index"); }
                sum += table.at(pos.index[k], ch) * pos.coefficient[k];
            }
            values[row * hidden + ch] = bf(values[row * hidden + ch] + bf(sum));
        }
    }
    const auto normed = norm(params.pre_norm, values, hidden);
    for (std::size_t row = 0; row < n; ++row) {
        if (p.raster[row] >= n) { throw std::invalid_argument("invalid Muse patch window permutation"); }
        std::copy_n(normed.data() + p.raster[row] * hidden, hidden, values.data() + row * hidden);
    }
    return values;
}

void layer_host(const HostVisionLayer& params, const TowerPlan& plan, std::span<float> residual_stream,
                std::uint32_t heads, bool global, MxActivation mx, float theta) {
    const auto rows = plan.raster.size();
    if (!rows || residual_stream.size() % rows || plan.rotary_wh1.size() != rows || heads == 0 || !std::isfinite(theta) || theta <= 0) {
        throw std::invalid_argument("invalid Muse CPU vision layer input");
    }
    const auto hidden = residual_stream.size() / rows;
    if (hidden == 0 || hidden % heads || (hidden / heads) % 4) {
        throw std::invalid_argument("Muse vision head channels must support axial 2D RoPE");
    }
    if (Matrix(params.qkv.weight).type() != QType::FP8_E4M3FN_G32_E8M0 ||
            Matrix(params.attention_out.weight).type() != QType::FP8_E4M3FN_G32_E8M0 ||
            Matrix(params.fc1.weight).type() != QType::NVFP4_MUL ||
            Matrix(params.fc2.weight).type() != QType::FP8_E4M3FN_G32_E8M0) {
        throw std::invalid_argument("Muse vision partial layer requires MXFP8 QKV/O/FC2 and W4A16 NVFP4 FC1");
    }
    auto qkv = project_host(params.qkv, norm(params.norm1, residual_stream, hidden), mx);
    if (qkv.size() != 3 * residual_stream.size()) { throw std::invalid_argument("Muse QKV width must be 3H"); }
    rotate_qk(qkv, plan, hidden, heads, theta);
    const auto attn = eager_attention(qkv, global ? plan.global_end : plan.window_end, hidden, heads);
    residual(residual_stream, project_host(params.attention_out, attn, mx));
    auto inter = project_host(params.fc1, norm(params.norm2, residual_stream, hidden), MxActivation::A16Reference);
    gelu(inter);
    residual(residual_stream, project_host(params.fc2, inter, mx));
}

std::vector<float> project_media_host(const HostVisionProjector& params, const TowerPlan& p,
    std::span<const TowerGrid> grids, std::span<const std::uint32_t> pool,
    std::span<const float> window_order, float eps) {
    const auto n = p.raster.size();
    if (n == 0 || window_order.empty() || window_order.size() % n || p.exec_at.size() != n ||
            grids.size() != pool.size() || !std::isfinite(eps) || eps <= 0) {
        throw std::invalid_argument("invalid Muse vision output projection input");
    }
    if (Matrix(params.adapter_fc1.weight).type() != QType::BF16 || Matrix(params.adapter_fc2.weight).type() != QType::BF16 ||
            Matrix(params.output.weight).type() != QType::BF16) {
        throw std::invalid_argument("Muse vision adapter and projection weights must be BF16");
    }
    const auto hidden = window_order.size() / n;
    std::vector<float> raster(window_order.size());
    for (std::size_t row = 0; row < n; ++row) {
        if (p.exec_at[row] >= n) { throw std::invalid_argument("invalid Muse inverse window permutation"); }
        std::copy_n(window_order.data() + p.exec_at[row] * hidden, hidden, raster.data() + row * hidden);
    }
    raster = norm(params.post_norm, raster, hidden);
    std::vector<float> merged;
    std::size_t at = 0;
    for (std::size_t i = 0; i < grids.size(); ++i) {
        const auto g = grids[i];
        const auto area = std::uint64_t(g.height) * g.width;
        if (!g.time || !area || area > (raster.size() - at) / hidden / g.time) {
            throw std::invalid_argument("Muse merge grids exceed raster rows");
        }
        const auto total = area * g.time;
        const auto size = static_cast<std::size_t>(total) * hidden;
        auto joined = pool_merge_raster(std::span(raster).subspan(at, size), g, static_cast<std::uint32_t>(hidden), pool[i]);
        merged.insert(merged.end(), joined.begin(), joined.end());
        at += size;
    }
    if (at != raster.size()) { throw std::invalid_argument("Muse merge grids omit raster rows"); }
    auto x = project_host(params.adapter_fc1, merged, MxActivation::A16Reference);
    gelu(x);
    x = project_host(params.adapter_fc2, x, MxActivation::A16Reference);
    gelu(x);
    x = project_host(params.output, x, MxActivation::A16Reference);
    const auto width = Matrix(params.output.weight).rows;
    // Perception RMS is scaleless, after the output projection, not its input LayerNorm.
    for (std::size_t r = 0; r < x.size(); r += width) {
        float sum = 0;
        for (std::size_t j = 0; j < width; ++j) { sum += x[r + j] * x[r + j]; }
        const auto scale = std::pow(sum / float(width) + eps, -0.5F);
        for (std::size_t j = 0; j < width; ++j) { x[r + j] = bf(x[r + j] * scale); }
    }
    return x;
}

} // namespace infernix::models::muse_glimmer::vision
