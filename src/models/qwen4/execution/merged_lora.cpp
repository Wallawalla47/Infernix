#include "models/qwen4/execution/merged_lora.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/q8_g32.h"
#include "models/token_lora.h"
#include "ops/common/canonical_math.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace infernix::models::qwen4::execution {
namespace {

bool plain(const Weight& w) { return w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous; }
bool q8(const Weight& w) { return w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit; }

// An FP16 scale's value.
float half_value(std::uint16_t h) {
    const std::uint32_t sign = (h & 0x8000U) << 16U, exponent = (h >> 10U) & 0x1FU, mantissa = h & 0x3FFU;
    if (exponent == 0) { return (sign != 0 ? -1.0F : 1.0F) * static_cast<float>(mantissa) * 0x1p-24F; }
    const std::uint32_t bits = sign | (exponent + 112U) << 23U | mantissa << 13U;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Every value of the matrix, row by row.
std::vector<float> rows_of(const Weight& w) {
    const auto n = static_cast<std::size_t>(w.n), k = static_cast<std::size_t>(w.k);
    std::vector<float> out(n * k);
    if (q8(w)) {
        const auto padded = static_cast<std::size_t>(w.padded_shape[1]);
        std::vector<std::int8_t> codes(n * padded);
        std::vector<std::uint16_t> scales(n * padded / 32);
        CUDA_CHECK(cudaMemcpy(codes.data(), w.qdata, codes.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(scales.data(), w.scales, scales.size() * 2, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < k; ++j) { out[i * k + j] = static_cast<float>(codes[i * padded + j]) * half_value(scales[(i * padded + j) / 32]); }
        }
        return out;
    }
    std::vector<std::uint16_t> bits(n * k);
    if (plain(w)) {
        CUDA_CHECK(cudaMemcpy(bits.data(), w.qdata, bits.size() * 2, cudaMemcpyDeviceToHost));
    } else {
        const DeviceBuffer decoded(bits.size() * 2);
        Tensor rows(decoded.p, DType::BF16, {w.k, w.n});
        ops::bf16_p12_decode(w, rows, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemcpy(bits.data(), decoded.p, bits.size() * 2, cudaMemcpyDeviceToHost));
    }
    std::transform(bits.begin(), bits.end(), out.begin(), ops::canon::bf16_to_f32);
    return out;
}

} // namespace

std::size_t merged_weight_bytes(const Weight& base) {
    if (q8(base)) { return ops::q8_g32_bytes(base.n, base.k); }
    if (!plain(base) && base.qtype != QType::BF16_P12) {
        throw std::invalid_argument("--lora: the adapter changes a hyper-connection matrix, which this artifact stores in a form Infernix does not merge an adapter into");
    }
    return static_cast<std::size_t>(base.n) * static_cast<std::size_t>(base.k) * sizeof(std::uint16_t);
}

Weight merge_lora(const Weight& base, const artifact::PeftLoraAdapter& adapter, std::span<const MergedModule> modules, void* device) {
    const std::size_t bytes = merged_weight_bytes(base), k = static_cast<std::size_t>(base.k);
    std::vector<float> values = rows_of(base);
    for (const MergedModule& part : modules) {
        const artifact::PeftLoraModule& m = *part.module;
        if (m.in != k || part.first_row < 0 || static_cast<std::uint64_t>(part.first_row) + m.out > static_cast<std::uint64_t>(base.n)) {
            throw std::logic_error("--lora: module " + m.module + " is no row range of its matrix");
        }
        const std::vector<float> a = adapter.file().read_f32(m.a_tensor), b = adapter.file().read_f32(m.b_tensor);
        // W's rows over the host's cores, each its own.
        const std::size_t workers = std::clamp<std::size_t>(std::thread::hardware_concurrency() / 2, 1, 16), rows = m.out, share = (rows + workers - 1) / workers;
        std::vector<std::jthread> team;
        for (std::size_t from = 0; from < rows; from += share) {
            team.emplace_back([&, from] {
                for (std::size_t row = from; row < std::min(rows, from + share); ++row) {
                    float* const out = values.data() + (static_cast<std::size_t>(part.first_row) + row) * k;
                    for (std::size_t j = 0; j < m.rank; ++j) {
                        const float factor     = m.scale * b[row * m.rank + j];
                        const float* const own = a.data() + j * k;
                        for (std::size_t i = 0; i < k; ++i) { out[i] += factor * own[i]; }
                    }
                }
            });
        }
    }
    std::vector<std::uint16_t> bits(values.size());
    std::transform(values.begin(), values.end(), bits.begin(), ops::canon::f32_to_bf16_rn);
    if (!q8(base)) {
        CUDA_CHECK(cudaMemcpy(device, bits.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        return bf16_table(static_cast<const std::uint16_t*>(device), base.n, base.k);
    }
    // The converter's and the repack's quantization, from the merged values.
    DeviceBuffer scratch(bits.size() * 2);
    scratch.copy_from_host(bits.data(), bits.size() * 2, 0);
    auto* const scales = static_cast<std::uint8_t*>(device) + static_cast<std::size_t>(base.n) * static_cast<std::size_t>(ops::q8_g32_padded_columns(base.k));
    const Weight out   = ops::quantize_bf16_q8_g32(bf16_table(static_cast<const std::uint16_t*>(scratch.p), base.n, base.k), device, scales, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return out;
}

} // namespace infernix::models::qwen4::execution
