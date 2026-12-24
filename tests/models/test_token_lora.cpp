// --lora on the output head and the token embedding (models/token_lora.h): an adapter file's factors, packed, uploaded and applied on the device, against
// FP64 products of the factors' represented BF16 values.
//
// 1. The head: logits' = y + s B bf16(A x), for FP32 logits (every family's) and BF16 ones, at one column and more, over every vocabulary row the model keeps;
//    an adapter whose checkpoint pads the vocabulary gives the kept rows alone.
// 2. The embedding: row' = bf16(row + s B A[:, token]), the token's own column of A.
// 3. Under a lane mask only the columns of an enabled lane change, a lane holding `width` columns; the others keep their bits.
// 4. Another model's head or embedding is refused, naming the module.
// 5. Two adapters joined (models/lora_pair.h): a column of an enabled lane has the terms of both, within the same bounds, and every other column the always-on
//    adapter's, bit for bit those of a call with that adapter alone.
//
// Criterion: the term's error is that of U's rounding to BF16 (2^-8 of each |A x|, the head's only) and of the FP32 sums; the output adds its own rounding.

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "core/device.h"
#include "models/lora_pair.h"
#include "models/token_lora.h"
#include "ops/common/canonical_math.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
namespace sw = infernix::test::safetensors_writer;
using Json   = nlohmann::json;

constexpr std::uint64_t kVocabulary = 5003, kPadded = 5120, kWidth = 2304; // neither a multiple of 16 nor of the tiles
constexpr std::uint32_t kHeadRank = 24, kEmbeddingRank = 8, kAlpha = 12;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

double value(std::uint16_t v) { return static_cast<double>(ops::canon::bf16_to_f32(v)); }
double rounded(float v) { return value(ops::canon::f32_to_bf16_rn(v)); }

std::vector<float> random_values(std::mt19937& rng, std::size_t n, float deviation) {
    std::normal_distribution<float> normal(0.0F, deviation);
    std::vector<float> out(n);
    for (float& v : out) { v = normal(rng); }
    return out;
}

struct Adapter {
    std::vector<float> head_a, head_b, embedding_a, embedding_b;
};

Adapter write_adapter(const std::filesystem::path& dir, std::mt19937& rng, std::uint64_t vocabulary) {
    Adapter out{random_values(rng, kHeadRank * kWidth, 0.02F), random_values(rng, vocabulary * kHeadRank, 0.05F), random_values(rng, kEmbeddingRank * vocabulary, 0.5F),
                random_values(rng, kWidth * kEmbeddingRank, 0.05F)};
    sw::write(dir / "adapter_model.safetensors", {{"base_model.model.lm_head.lora_A.weight", "F32", {kHeadRank, kWidth}, out.head_a},
                                                  {"base_model.model.lm_head.lora_B.weight", "F32", {vocabulary, kHeadRank}, out.head_b},
                                                  {"base_model.model.model.embed_tokens.lora_embedding_A", "F32", {kEmbeddingRank, vocabulary}, out.embedding_a},
                                                  {"base_model.model.model.embed_tokens.lora_embedding_B", "F32", {kWidth, kEmbeddingRank}, out.embedding_b}});
    sw::write_json(dir / "adapter_config.json",
                   {{"peft_type", "LORA"}, {"r", kHeadRank}, {"lora_alpha", kAlpha}, {"rank_pattern", {{"embed_tokens", kEmbeddingRank}}}, {"bias", "none"}});
    return out;
}

// Slots name a lane for every `width` columns; lane 1 alone is enabled, and -1 is a padding column.
struct Lanes {
    std::vector<std::int32_t> slots;
    DeviceBuffer flags, map;
    ops::LoraLaneMask mask;

    Lanes(int columns, int width) : slots(static_cast<std::size_t>(columns / width)), flags(2), map(slots.size() * 4) {
        for (std::size_t i = 0; i < slots.size(); ++i) { slots[i] = 1 - static_cast<std::int32_t>(i % 3); }
        const std::uint8_t on[2] = {0, 1};
        flags.copy_from_host(on, 2, 0);
        map.copy_from_host(slots.data(), map.bytes, 0);
        mask = {static_cast<const std::uint8_t*>(flags.p), static_cast<const std::int32_t*>(map.p), width};
    }
    [[nodiscard]] bool on(int column) const { return slots[static_cast<std::size_t>(column / mask.width)] == 1; }
};

template <class T>
std::vector<T> read(const DeviceBuffer& buffer, std::size_t count) {
    std::vector<T> out(count);
    CUDA_CHECK(cudaMemcpy(out.data(), buffer.p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

void head(const models::HeadLora& terms, const Adapter& adapter, std::mt19937& rng, int columns, bool fp32, int width) {
    const std::string label = "the head over " + std::to_string(columns) + (fp32 ? " FP32" : " BF16") + " columns" + (width != 0 ? ", gated" : "") + ": ";
    const std::size_t rows  = kVocabulary, total = rows * static_cast<std::size_t>(columns);
    std::vector<std::uint16_t> x(kWidth * static_cast<std::size_t>(columns)), y16(total);
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = ops::canon::f32_to_bf16_rn(std::normal_distribution<float>()(rng)); }
    const std::vector<float> y = random_values(rng, total, 3.0F);
    for (std::size_t i = 0; i < total; ++i) { y16[i] = ops::canon::f32_to_bf16_rn(y[i]); }
    DeviceBuffer dx(x.size() * 2), dy(total * (fp32 ? 4 : 2)), scratch(models::token_lora_workspace_bytes(terms.rank, columns));
    dx.copy_from_host(x.data(), dx.bytes, 0);
    fp32 ? dy.copy_from_host(y.data(), dy.bytes, 0) : dy.copy_from_host(y16.data(), dy.bytes, 0);
    WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});
    Tensor logits(dy.p, fp32 ? DType::FP32 : DType::BF16, {static_cast<std::int32_t>(rows), columns});
    const Lanes lanes(columns, std::max(width, 1));
    models::add_head_lora(terms, Tensor(dx.p, DType::BF16, {static_cast<std::int32_t>(kWidth), columns}), logits, arena, nullptr, width != 0 ? lanes.mask : ops::LoraLaneMask{});
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got32 = fp32 ? read<float>(dy, total) : std::vector<float>{};
    const auto got16 = fp32 ? std::vector<std::uint16_t>{} : read<std::uint16_t>(dy, total);
    const double scale = static_cast<double>(kAlpha) / kHeadRank;
    for (int c = 0; c < columns; ++c) {
        std::vector<double> u(kHeadRank), size(kHeadRank);
        for (std::uint32_t j = 0; j < kHeadRank; ++j) {
            for (std::size_t k = 0; k < kWidth; ++k) {
                const double p = rounded(adapter.head_a[j * kWidth + k]) * value(x[static_cast<std::size_t>(c) * kWidth + k]);
                u[j] += p, size[j] += std::abs(p);
            }
        }
        for (std::size_t n = 0; n < rows; ++n) {
            const std::size_t at = static_cast<std::size_t>(c) * rows + n;
            if (width != 0 && !lanes.on(c)) {
                require(fp32 ? std::memcmp(&got32[at], &y[at], 4) == 0 : got16[at] == y16[at], label + "a column without the adapter changed");
                continue;
            }
            const double before = fp32 ? static_cast<double>(y[at]) : value(y16[at]);
            double want = 0, error = 0;
            for (std::uint32_t j = 0; j < kHeadRank; ++j) {
                const double b = rounded(adapter.head_b[n * kHeadRank + j]);
                want += b * u[j];
                error += std::abs(b) * (std::ldexp(std::abs(u[j]), -8) + std::ldexp(size[j], -20));
            }
            want  = before + scale * want;
            error = scale * error + std::ldexp(std::abs(before), -22);
            error += (std::abs(want) + error) * std::ldexp(1.0, fp32 ? -23 : -8);
            const double got = fp32 ? static_cast<double>(got32[at]) : value(got16[at]);
            require(std::abs(got - want) <= error, label + "row " + std::to_string(n) + " of column " + std::to_string(c) + " is " + std::to_string(got) + ", not " + std::to_string(want));
        }
    }
}

void embedding(const models::EmbeddingLora& terms, const Adapter& adapter, std::mt19937& rng, std::uint64_t vocabulary, int columns, int width) {
    const std::string label = "the embedding over " + std::to_string(columns) + " columns" + (width != 0 ? ", gated: " : ": ");
    std::vector<std::int32_t> ids(static_cast<std::size_t>(columns));
    for (auto& id : ids) { id = std::uniform_int_distribution<std::int32_t>(0, kVocabulary - 1)(rng); }
    ids[0] = kVocabulary - 1;
    std::vector<std::uint16_t> rows(kWidth * static_cast<std::size_t>(columns));
    for (auto& v : rows) { v = ops::canon::f32_to_bf16_rn(std::normal_distribution<float>()(rng)); }
    DeviceBuffer di(ids.size() * 4), dy(rows.size() * 2), scratch(models::token_lora_workspace_bytes(terms.rank, columns));
    di.copy_from_host(ids.data(), di.bytes, 0);
    dy.copy_from_host(rows.data(), dy.bytes, 0);
    WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});
    const Lanes lanes(columns, std::max(width, 1));
    models::EmbeddingLora call = terms;
    if (width != 0) { call.lanes = lanes.mask; }
    Tensor out(dy.p, DType::BF16, {static_cast<std::int32_t>(kWidth), columns});
    models::add_embedding_lora(call, Tensor(di.p, DType::I32, {columns}), out, arena, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got     = read<std::uint16_t>(dy, rows.size());
    const double scale = static_cast<double>(kAlpha) / kEmbeddingRank;
    for (int c = 0; c < columns; ++c) {
        for (std::size_t n = 0; n < kWidth; ++n) {
            const std::size_t at = static_cast<std::size_t>(c) * kWidth + n;
            if (width != 0 && !lanes.on(c)) {
                require(got[at] == rows[at], label + "a column without the adapter changed");
                continue;
            }
            double want = 0, size = 0;
            for (std::uint32_t j = 0; j < kEmbeddingRank; ++j) {
                const double p = rounded(adapter.embedding_b[n * kEmbeddingRank + j]) * rounded(adapter.embedding_a[j * vocabulary + static_cast<std::size_t>(ids[static_cast<std::size_t>(c)])]);
                want += p, size += std::abs(p);
            }
            want               = value(rows[at]) + scale * want;
            const double error = std::ldexp(scale * size + std::abs(value(rows[at])), -20);
            require(std::abs(value(got[at]) - want) <= error + std::ldexp(std::abs(want) + error, -8), label + "row " + std::to_string(n) + " of column " + std::to_string(c));
        }
    }
}

// Both parts of a call over `columns` columns on fixed inputs: FP32 logits, then embedding rows.
struct Outputs {
    std::vector<float> logits;
    std::vector<std::uint16_t> rows;
};

Outputs both_parts(const models::HeadLora& h, models::EmbeddingLora e, const std::vector<std::uint16_t>& x, const std::vector<float>& y, const std::vector<std::int32_t>& ids,
                   const std::vector<std::uint16_t>& rows, const ops::LoraLaneMask& lanes) {
    const auto columns = static_cast<std::int32_t>(ids.size());
    DeviceBuffer dx(x.size() * 2), dy(y.size() * 4), di(ids.size() * 4), dr(rows.size() * 2), scratch(models::token_lora_workspace_bytes(std::max({h.rank, e.rank, e.always.rank}), columns));
    dx.copy_from_host(x.data(), dx.bytes, 0), dy.copy_from_host(y.data(), dy.bytes, 0), di.copy_from_host(ids.data(), di.bytes, 0), dr.copy_from_host(rows.data(), dr.bytes, 0);
    WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});
    Tensor logits(dy.p, DType::FP32, {static_cast<std::int32_t>(kVocabulary), columns}), out(dr.p, DType::BF16, {static_cast<std::int32_t>(kWidth), columns});
    models::add_head_lora(h, Tensor(dx.p, DType::BF16, {static_cast<std::int32_t>(kWidth), columns}), logits, arena, nullptr, lanes);
    e.lanes = lanes;
    models::add_embedding_lora(e, Tensor(di.p, DType::I32, {columns}), out, arena, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    return {read<float>(dy, y.size()), read<std::uint16_t>(dr, rows.size())};
}

void pair(std::mt19937& rng) {
    constexpr int kColumns = 6;
    const sw::TempDir first("token_lora_always"), second("token_lora_gated");
    const Adapter factors[2] = {write_adapter(first.path, rng, kVocabulary), write_adapter(second.path, rng, kVocabulary)};
    const auto open   = [](const sw::TempDir& dir) { return std::make_shared<const artifact::PeftLoraAdapter>(dir.path, artifact::PeftParts{.embedding = true}); };
    const auto always = open(first);
    const auto joined = models::join_adapters(always, open(second), models::lora_module_key);
    const models::TokenLora one(*always, 0, kVocabulary, kWidth), two(*joined, 0, kVocabulary, kWidth);
    DeviceBuffer d1(one.bytes()), d2(two.bytes());
    one.upload([&](std::uint64_t at, const void* data, std::size_t bytes) { d1.copy_from_host(data, bytes, at); });
    two.upload([&](std::uint64_t at, const void* data, std::size_t bytes) { d2.copy_from_host(data, bytes, at); });
    std::vector<std::uint16_t> x(kWidth * kColumns), rows(kWidth * kColumns);
    for (auto* v : {&x, &rows}) {
        for (auto& h : *v) { h = ops::canon::f32_to_bf16_rn(std::normal_distribution<float>()(rng)); }
    }
    const std::vector<float> y = random_values(rng, kVocabulary * kColumns, 3.0F);
    std::vector<std::int32_t> ids(kColumns);
    for (auto& id : ids) { id = std::uniform_int_distribution<std::int32_t>(0, kVocabulary - 1)(rng); }
    const Lanes lanes(kColumns, 1);
    const Outputs alone = both_parts(one.head(d1.p), one.embedding(d1.p), x, y, ids, rows, {}), got = both_parts(two.head(d2.p), two.embedding(d2.p), x, y, ids, rows, lanes.mask);
    const double head_scale = static_cast<double>(kAlpha) / kHeadRank, embedding_scale = static_cast<double>(kAlpha) / kEmbeddingRank;
    for (int c = 0; c < kColumns; ++c) {
        const std::size_t at = static_cast<std::size_t>(c) * kVocabulary, row = static_cast<std::size_t>(c) * kWidth;
        if (!lanes.on(c)) {
            require(std::memcmp(&got.logits[at], &alone.logits[at], kVocabulary * 4) == 0, "the pair's head: a column left out lacks the always-on adapter's bits");
            require(std::memcmp(&got.rows[row], &alone.rows[row], kWidth * 2) == 0, "the pair's embedding: a column left out lacks the always-on adapter's bits");
            continue;
        }
        std::vector<double> want(kVocabulary, 0.0), error(kVocabulary, 0.0);
        for (const Adapter& f : factors) {
            for (std::uint32_t j = 0; j < kHeadRank; ++j) {
                double u = 0, size = 0;
                for (std::size_t k = 0; k < kWidth; ++k) {
                    const double p = rounded(f.head_a[j * kWidth + k]) * value(x[row + k]);
                    u += p, size += std::abs(p);
                }
                for (std::size_t n = 0; n < kVocabulary; ++n) {
                    const double b = rounded(f.head_b[n * kHeadRank + j]);
                    want[n] += b * u, error[n] += std::abs(b) * (std::ldexp(std::abs(u), -8) + std::ldexp(size, -20));
                }
            }
        }
        for (std::size_t n = 0; n < kVocabulary; ++n) {
            const double sum = static_cast<double>(y[at + n]) + head_scale * want[n], bound = head_scale * error[n] + std::ldexp(std::abs(sum) + std::abs(y[at + n]), -21);
            require(std::abs(static_cast<double>(got.logits[at + n]) - sum) <= bound, "the pair's head: row " + std::to_string(n) + " of a selected column");
        }
        for (std::size_t n = 0; n < kWidth; ++n) {
            double sum = 0, size = std::abs(value(rows[row + n]));
            for (const Adapter& f : factors) {
                for (std::uint32_t j = 0; j < kEmbeddingRank; ++j) {
                    const double p = embedding_scale * rounded(f.embedding_b[n * kEmbeddingRank + j]) * rounded(f.embedding_a[j * kVocabulary + static_cast<std::size_t>(ids[static_cast<std::size_t>(c)])]);
                    sum += p, size += std::abs(p);
                }
            }
            sum += value(rows[row + n]);
            require(std::abs(value(got.rows[row + n]) - sum) <= std::ldexp(size, -7), "the pair's embedding: row " + std::to_string(n) + " of a selected column"); // two roundings
        }
    }
}

void refuses(const std::string& needle, std::uint64_t vocabulary, std::uint64_t width, const artifact::PeftLoraAdapter& adapter, std::optional<std::size_t> head) {
    try {
        (void)models::TokenLora(adapter, head, vocabulary, width);
    } catch (const artifact::ArtifactError& error) {
        require(std::string(error.what()).find(needle) != std::string::npos, std::string("the refusal names its module: ") + error.what());
        return;
    }
    throw std::runtime_error("another model's " + needle + " was accepted");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    try {
        std::mt19937 rng(20261224);
        for (const std::uint64_t vocabulary : {kVocabulary, kPadded}) {
            sw::TempDir dir("token_lora");
            const Adapter factors = write_adapter(dir.path, rng, vocabulary);
            const artifact::PeftLoraAdapter adapter(dir.path, artifact::PeftParts{.embedding = true});
            require(adapter.modules().size() == 1 && models::TokenLora::names_head(adapter.modules()[0].module) && adapter.embedding().has_value(), "the adapter's parts");
            const models::TokenLora packed(adapter, 0, kVocabulary, kWidth);
            require(packed.describe() == "output head, rank 24; token embedding, rank 8", "the description: " + packed.describe());
            DeviceBuffer device(packed.bytes());
            packed.upload([&](std::uint64_t at, const void* data, std::size_t bytes) { device.copy_from_host(data, bytes, at); });
            const auto h = packed.head(device.p);
            const auto e = packed.embedding(device.p);
            require(h.rows == static_cast<std::int32_t>(kVocabulary) && h.rank == 32 && e.rank == 16, "the padded ranks and the kept rows");
            head(h, factors, rng, 1, true, 0), head(h, factors, rng, 6, true, 0), head(h, factors, rng, 1, false, 0), head(h, factors, rng, 12, true, 2);
            embedding(e, factors, rng, vocabulary, 1, 0), embedding(e, factors, rng, vocabulary, 40, 0), embedding(e, factors, rng, vocabulary, 12, 2);
            refuses("lm_head", kVocabulary, kWidth + 256, adapter, 0);
            refuses("embed_tokens", kVocabulary, kWidth + 256, adapter, std::nullopt);
            refuses("lm_head", kPadded + 1, kWidth, adapter, 0);
        }
        pair(rng);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "token lora: ok\n";
    return 0;
}
