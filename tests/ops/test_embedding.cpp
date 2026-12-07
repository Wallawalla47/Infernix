#include "ops/op_family.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/embedding.h"
#include "ops/op_tester.h"
#include "core/arena.h" // PinnedHostBuffer
#include "core/device.h"
#include "core/decode_graph.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr std::int32_t kVocab             = 248320;
constexpr std::int32_t kLastFrontendToken = 248076;
constexpr std::int32_t kMaskToken         = 248077; // existing DFlash
constexpr std::int32_t kDFlash2MaskToken  = 248070;
constexpr std::int32_t kQ6D               = 5120;
constexpr std::int32_t kQ8VisionD         = 2048;
constexpr std::int32_t kQ8TextD           = 5120;
constexpr std::int32_t kFp8D              = 5120;
constexpr std::int32_t kDenseRows         = 2304;
constexpr std::int32_t kDenseD            = 1152;
constexpr std::int32_t kQ6Group           = 64;
constexpr std::int32_t kQ8Group           = 32;

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

std::uint16_t f32_to_f16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));

    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    std::uint32_t mantissa   = bits & 0x007fffffu;
    int exponent             = static_cast<int>((bits >> 23) & 0xffu) - 127;
    if (((bits >> 23) & 0xffu) == 0xffu) {
        return static_cast<std::uint16_t>(sign | (mantissa == 0 ? 0x7c00u : 0x7e00u));
    }
    if (exponent > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exponent >= -14) {
        std::uint32_t half_exponent = static_cast<std::uint32_t>(exponent + 15);
        std::uint32_t rounded       = mantissa + 0x00000fffu + ((mantissa >> 13) & 1u);
        if ((rounded & 0x00800000u) != 0) {
            rounded = 0;
            if (++half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
        }
        return static_cast<std::uint16_t>(sign | (half_exponent << 10) | (rounded >> 13));
    }
    if (exponent < -24) return static_cast<std::uint16_t>(sign);

    mantissa |= 0x00800000u;
    const int shift             = -exponent - 14;
    std::uint32_t half_mantissa = mantissa >> (shift + 13);
    const std::uint32_t rem     = mantissa & ((1u << (shift + 13)) - 1u);
    const std::uint32_t halfway = 1u << (shift + 12);
    if (rem > halfway || (rem == halfway && (half_mantissa & 1u) != 0)) { ++half_mantissa; }
    return static_cast<std::uint16_t>(sign | half_mantissa);
}

float f16_to_f32(std::uint16_t value) {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
    const std::uint32_t exp  = (value >> 10) & 0x1fu;
    std::uint32_t mantissa   = value & 0x03ffu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --unbiased;
            }
            bits = sign | (static_cast<std::uint32_t>(unbiased + 127) << 23) |
                   ((mantissa & 0x03ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

double decode_e4m3fn(std::uint8_t word) {
    const bool negative   = (word & 0x80u) != 0;
    const std::uint32_t e = (word >> 3) & 0x0fu;
    const std::uint32_t m = word & 0x07u;
    if (e == 0x0fu && m == 0x07u) {
        throw std::invalid_argument("embedding test E4M3FN code is NaN");
    }
    const double magnitude =
        e == 0 ? static_cast<double>(m) * std::ldexp(1.0, -9)
               : (1.0 + static_cast<double>(m) / 8.0) * std::ldexp(1.0, static_cast<int>(e) - 7);
    return negative ? -magnitude : magnitude;
}

std::uint16_t load_u16_le(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    if (offset + 2 > bytes.size()) throw std::out_of_range("embedding test scale read");
    return static_cast<std::uint16_t>(bytes[offset]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(bytes[offset + 1]) << 8);
}

void store_u16_le(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint16_t value) {
    bytes[offset]     = static_cast<std::uint8_t>(value);
    bytes[offset + 1] = static_cast<std::uint8_t>(value >> 8);
}

std::vector<std::int32_t> repeated_ids(std::size_t count) {
    constexpr std::int32_t values[] = {
        0, 1, 42, 12345, kLastFrontendToken, kMaskToken, kVocab - 1, 42,
    };
    std::vector<std::int32_t> result(count);
    for (std::size_t i = 0; i < count; ++i) result[i] = values[i % std::size(values)];
    return result;
}

std::vector<std::int32_t> dflash2_ids(std::size_t count, bool masked = false) {
    std::vector<std::int32_t> ids(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (masked)
            ids[i] = i % 16 == 0 && count > 1 ? 12345 : kDFlash2MaskToken;
        else if (i % 31 == 30)
            ids[i] = kLastFrontendToken;
        else if (i % 32 == 31)
            ids[i] = kVocab - 1;
        else
            ids[i] = (static_cast<int>((i + (i / 128) * 17) % 128) * 9973 + 12345) %
                     (kLastFrontendToken + 1);
    }
    return ids;
}

std::vector<std::int32_t> dflash2_fixture_ids() {
    auto ids = dflash2_ids(128);
    for (int i = 0; i < 128; ++i) ids.push_back((i * 9973 + 12345) % (kLastFrontendToken + 1));
    const auto edges = repeated_ids(8);
    ids.insert(ids.end(), edges.begin(), edges.end());
    ids.push_back(kDFlash2MaskToken);
    return ids;
}

template <typename T>
std::vector<T> guarded_to_host(const GuardedDeviceBuffer& buffer, std::size_t count) {
    std::vector<T> result(count);
    buffer.copy_to_host(result.data(), count * sizeof(T));
    return result;
}

int verify_input(const char* label, const GuardedDeviceBuffer& ids,
                 const std::vector<std::int32_t>& expected) {
    int failures = ids.verify_guards(label);
    failures += verify_exact(label, guarded_to_host<std::int32_t>(ids, expected.size()), expected);
    return failures;
}

// No reduction or intermediate rounding is needed: represented code * scale is exact in FP32
// for these fixtures. BF16 final RNE has at most 1/256 relative error; 0x3c04 FP16 scale * code 1
// is a legal halfway case whose correct BF16 result exceeds the old 0.0038 bound. Half the
// minimum BF16 subnormal handles underflow. Compare the unrounded FP64 ideal at every element.
constexpr PointwiseCriterion kQuantizedOutputTolerance{
    /*absolute=*/0x1p-134,
    /*relative=*/0x1p-8,
};

int verify_quantized(const char* label, const GuardedDeviceBuffer& output,
                     const std::vector<double>& expected, std::size_t offset = 0) {
    std::vector<std::uint16_t> bits(expected.size());
    output.copy_to_host(bits.data(), bits.size() * 2, offset);
    std::vector<double> actual(bits.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        actual[i] = static_cast<double>(bf16_to_f32(bits[i]));
    }
    return verify_pointwise(label, actual, expected, kQuantizedOutputTolerance);
}

struct Q6Row {
    std::int32_t id;
    std::vector<std::uint8_t> low;
    std::vector<std::uint8_t> high;
    std::vector<std::uint8_t> scales;
};

class Q6Table {
public:
    Q6Table()
        : groups_(kQ6D / kQ6Group),
          low_plane_bytes_(static_cast<std::size_t>(kVocab) * groups_ * 32),
          high_offset_(align_up(low_plane_bytes_, 256)),
          high_plane_bytes_(static_cast<std::size_t>(kVocab) * groups_ * 16),
          scale_offset_(high_offset_ + align_up(high_plane_bytes_, 256)),
          payload_(scale_offset_ + static_cast<std::size_t>(kVocab) * groups_ * 2) {
        for (const std::int32_t row : repeated_ids(8)) {
            if (find(row) == nullptr) add_row(row);
        }
    }

    Weight weight() {
        auto* base = static_cast<std::uint8_t*>(payload_.data());
        Weight result{};
        result.qtype            = QType::Q6_G64_FP16;
        result.layout           = QuantLayout::RowSplit;
        result.scale_dtype      = DType::FP16;
        result.payload          = base;
        result.payload_bytes    = payload_.bytes();
        result.qdata            = base;
        result.qhigh            = base + high_offset_;
        result.scales           = base + scale_offset_;
        result.high_plane_bytes = high_plane_bytes_;
        result.group_size       = kQ6Group;
        result.group            = kQ6Group;
        result.ndim             = 2;
        result.shape[0]         = kVocab;
        result.shape[1]         = kQ6D;
        result.padded_shape[0]  = kVocab;
        result.padded_shape[1]  = kQ6D;
        result.n                = kVocab;
        result.k                = kQ6D;
        return result;
    }

    std::vector<double> oracle(const std::vector<std::int32_t>& ids) const {
        std::vector<double> result(static_cast<std::size_t>(kQ6D) * ids.size());
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const Q6Row* row = find(ids[t]);
            if (row == nullptr) throw std::out_of_range("Q6 oracle row was not materialized");
            for (std::int32_t d = 0; d < kQ6D; ++d) {
                const std::int32_t group = d / kQ6Group;
                const std::int32_t lane  = d % kQ6Group;
                const std::uint32_t low =
                    (row->low[static_cast<std::size_t>(group) * 32 + lane / 2] >>
                     ((lane & 1) * 4)) &
                    0x0fu;
                const std::int32_t bit = lane * 2;
                const std::uint32_t high =
                    (row->high[static_cast<std::size_t>(group) * 16 + bit / 8] >> (bit & 7)) &
                    0x03u;
                const std::uint32_t encoded = low | (high << 4);
                const int code = (encoded & 0x20u) != 0 ? static_cast<int>(encoded) - 64
                                                        : static_cast<int>(encoded);
                const double scale =
                    static_cast<double>(f16_to_f32(load_u16_le(row->scales, group * 2)));
                result[t * static_cast<std::size_t>(kQ6D) + d] = static_cast<double>(code) * scale;
            }
        }
        return result;
    }

    int verify_unchanged(const char* label) const {
        int failures = payload_.verify_guards(label);
        for (const Q6Row& row : rows_) {
            std::vector<std::uint8_t> got(row.low.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  static_cast<std::size_t>(row.id) * groups_ * 32);
            failures += verify_exact(label, got, row.low);
            got.resize(row.high.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  high_offset_ + static_cast<std::size_t>(row.id) * groups_ * 16);
            failures += verify_exact(label, got, row.high);
            got.resize(row.scales.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  scale_offset_ + static_cast<std::size_t>(row.id) * groups_ * 2);
            failures += verify_exact(label, got, row.scales);
        }
        return failures;
    }

private:
    const Q6Row* find(std::int32_t id) const {
        const auto it = std::find_if(rows_.begin(), rows_.end(),
                                     [id](const Q6Row& row) { return row.id == id; });
        return it == rows_.end() ? nullptr : &*it;
    }

    void add_row(std::int32_t id) {
        Q6Row row{id, std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 32),
                  std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 16),
                  std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 2)};
        for (std::int32_t group = 0; group < groups_; ++group) {
            const std::uint16_t scale =
                f32_to_f16(0.0013f + 0.00037f * static_cast<float>((id + group * 3) % 11));
            store_u16_le(row.scales, static_cast<std::size_t>(group) * 2, scale);
            for (std::int32_t lane = 0; lane < kQ6Group; ++lane) {
                int code = ((id % 61 + group * 17 + lane * 11) & 63) - 32;
                if (lane == 0) code = -32;
                if (lane == 1) code = 31;
                if (lane == 2) code = 0;
                const std::uint32_t encoded =
                    static_cast<std::uint32_t>(static_cast<std::uint8_t>(code)) & 0x3fu;
                auto& low = row.low[static_cast<std::size_t>(group) * 32 + lane / 2];
                low |= static_cast<std::uint8_t>((encoded & 0x0fu) << ((lane & 1) * 4));
                const std::int32_t bit = lane * 2;
                row.high[static_cast<std::size_t>(group) * 16 + bit / 8] |=
                    static_cast<std::uint8_t>(((encoded >> 4) & 0x03u) << (bit & 7));
            }
        }
        payload_.copy_from_host(row.low.data(), row.low.size(),
                                static_cast<std::size_t>(id) * groups_ * 32);
        payload_.copy_from_host(row.high.data(), row.high.size(),
                                high_offset_ + static_cast<std::size_t>(id) * groups_ * 16);
        payload_.copy_from_host(row.scales.data(), row.scales.size(),
                                scale_offset_ + static_cast<std::size_t>(id) * groups_ * 2);
        rows_.push_back(std::move(row));
    }

    std::int32_t groups_;
    std::size_t low_plane_bytes_;
    std::size_t high_offset_;
    std::size_t high_plane_bytes_;
    std::size_t scale_offset_;
    GuardedDeviceBuffer payload_;
    std::vector<Q6Row> rows_;
};

struct Q8Row {
    std::int32_t id;
    std::vector<std::uint8_t> codes;
    std::vector<std::uint8_t> scales;
};

class Q8Table {
public:
    // `code_offset`: the code plane starts that many bytes into the payload (a byte-addressed view).
    explicit Q8Table(std::int32_t d, std::size_t code_offset = 0)
        : d_(d), groups_(d / kQ8Group), code_offset_(code_offset),
          code_plane_bytes_(static_cast<std::size_t>(kVocab) * d),
          scale_offset_(align_up(code_offset + code_plane_bytes_, 256)),
          payload_(scale_offset_ + static_cast<std::size_t>(kVocab) * groups_ * 2) {
        for (const std::int32_t row : d == 5120 ? dflash2_fixture_ids() : repeated_ids(8)) {
            if (find(row) == nullptr) add_row(row);
        }
    }

    Weight weight() {
        auto* base = static_cast<std::uint8_t*>(payload_.data());
        Weight result{};
        result.qtype            = QType::Q8_G32_FP16;
        result.layout           = QuantLayout::RowSplit;
        result.scale_dtype      = DType::FP16;
        result.payload          = base;
        result.payload_bytes    = payload_.bytes();
        result.qdata            = base + code_offset_;
        result.qhigh            = nullptr;
        result.scales           = base + scale_offset_;
        result.high_plane_bytes = 0;
        result.group_size       = kQ8Group;
        result.group            = kQ8Group;
        result.ndim             = 2;
        result.shape[0]         = kVocab;
        result.shape[1]         = d_;
        result.padded_shape[0]  = kVocab;
        result.padded_shape[1]  = d_;
        result.n                = kVocab;
        result.k                = d_;
        return result;
    }

    std::vector<double> oracle(const std::vector<std::int32_t>& ids) const {
        std::vector<double> result(static_cast<std::size_t>(d_) * ids.size());
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const Q8Row* row = find(ids[t]);
            if (row == nullptr) throw std::out_of_range("Q8 oracle row was not materialized");
            for (std::int32_t d = 0; d < d_; ++d) {
                const std::uint8_t raw = row->codes[d];
                const int code = raw < 0x80u ? static_cast<int>(raw) : static_cast<int>(raw) - 256;
                const double scale     = static_cast<double>(f16_to_f32(
                    load_u16_le(row->scales, static_cast<std::size_t>(d / kQ8Group) * 2)));
                result[t * static_cast<std::size_t>(d_) + d] = static_cast<double>(code) * scale;
            }
        }
        return result;
    }

    int verify_unchanged(const char* label) const {
        int failures = payload_.verify_guards(label);
        for (const Q8Row& row : rows_) {
            std::vector<std::uint8_t> got(row.codes.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  code_offset_ + static_cast<std::size_t>(row.id) * d_);
            failures += verify_exact(label, got, row.codes);
            got.resize(row.scales.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  scale_offset_ + static_cast<std::size_t>(row.id) * groups_ * 2);
            failures += verify_exact(label, got, row.scales);
        }
        return failures;
    }

private:
    const Q8Row* find(std::int32_t id) const {
        const auto it = std::find_if(rows_.begin(), rows_.end(),
                                     [id](const Q8Row& row) { return row.id == id; });
        return it == rows_.end() ? nullptr : &*it;
    }

    void add_row(std::int32_t id) {
        Q8Row row{id, std::vector<std::uint8_t>(d_),
                  std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 2)};
        for (std::int32_t group = 0; group < groups_; ++group) {
            const std::uint16_t scale =
                id == kDFlash2MaskToken && group == 0 ? std::uint16_t{0x3c04}
                : id == kDFlash2MaskToken && group == 1
                    ? std::uint16_t{1}
                    : f32_to_f16(0.00091f + 0.00023f * static_cast<float>((id + group * 5) % 13));
            store_u16_le(row.scales, static_cast<std::size_t>(group) * 2, scale);
            for (std::int32_t lane = 0; lane < kQ8Group; ++lane) {
                int code = ((id % 251 + group * 29 + lane * 17) % 255) - 127;
                if (lane == 0) code = -127;
                if (lane == 1) code = 127;
                if (lane == 2) code = 0;
                if (lane == 3) code = -1;
                if (lane == 4) code = 1;
                row.codes[static_cast<std::size_t>(group) * kQ8Group + lane] =
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
            }
        }
        payload_.copy_from_host(row.codes.data(), row.codes.size(),
                                code_offset_ + static_cast<std::size_t>(id) * d_);
        payload_.copy_from_host(row.scales.data(), row.scales.size(),
                                scale_offset_ + static_cast<std::size_t>(id) * groups_ * 2);
        rows_.push_back(std::move(row));
    }

    std::int32_t d_;
    std::int32_t groups_;
    std::size_t code_offset_;
    std::size_t code_plane_bytes_;
    std::size_t scale_offset_;
    GuardedDeviceBuffer payload_;
    std::vector<Q8Row> rows_;
};

struct Fp8Row {
    std::int32_t id;
    std::vector<std::uint8_t> codes;
    std::uint16_t scale;
};

class Fp8Table {
public:
    Fp8Table()
        : code_plane_bytes_(static_cast<std::size_t>(kVocab) * kFp8D),
          scale_offset_(align_up(code_plane_bytes_, 256)),
          payload_(scale_offset_ + static_cast<std::size_t>(kVocab) * 2) {
        for (const std::int32_t row : dflash2_fixture_ids()) {
            if (find(row) == nullptr) add_row(row);
        }
    }

    Weight weight() {
        auto* base = static_cast<std::uint8_t*>(payload_.data());
        Weight result{};
        result.qtype            = QType::FP8_E4M3FN_ROW_BF16;
        result.layout           = QuantLayout::RowScale;
        result.scale_dtype      = DType::BF16;
        result.payload          = base;
        result.payload_bytes    = payload_.bytes();
        result.qdata            = base;
        result.qhigh            = nullptr;
        result.scales           = base + scale_offset_;
        result.high_plane_bytes = 0;
        result.group_size       = kFp8D;
        result.group            = kFp8D;
        result.ndim             = 2;
        result.shape[0]         = kVocab;
        result.shape[1]         = kFp8D;
        result.padded_shape[0]  = kVocab;
        result.padded_shape[1]  = kFp8D;
        result.n                = kVocab;
        result.k                = kFp8D;
        result.scale_ne[0]      = kVocab;
        result.scale_nb[0]      = 2;
        result.scale_nb[1]      = static_cast<std::int64_t>(kVocab) * 2;
        result.scale_nb[2]      = result.scale_nb[1];
        result.scale_nb[3]      = result.scale_nb[1];
        return result;
    }

    std::vector<double> oracle(const std::vector<std::int32_t>& ids) const {
        std::vector<double> result(static_cast<std::size_t>(kFp8D) * ids.size());
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const Fp8Row* row = find(ids[t]);
            if (row == nullptr) throw std::out_of_range("FP8 oracle row was not materialized");
            const double scale = static_cast<double>(bf16_to_f32(row->scale));
            for (std::int32_t d = 0; d < kFp8D; ++d) {
                result[t * static_cast<std::size_t>(kFp8D) + d] =
                    decode_e4m3fn(row->codes[static_cast<std::size_t>(d)]) * scale;
            }
        }
        return result;
    }

    int verify_unchanged(const char* label) const {
        int failures = payload_.verify_guards(label);
        for (const Fp8Row& row : rows_) {
            std::vector<std::uint8_t> got(row.codes.size());
            payload_.copy_to_host(got.data(), got.size(), static_cast<std::size_t>(row.id) * kFp8D);
            failures += verify_exact(label, got, row.codes);
            std::uint8_t scale_bytes[2]{};
            payload_.copy_to_host(scale_bytes, sizeof(scale_bytes),
                                  scale_offset_ + static_cast<std::size_t>(row.id) * 2);
            const std::uint16_t scale = static_cast<std::uint16_t>(scale_bytes[0]) |
                                        static_cast<std::uint16_t>(scale_bytes[1] << 8);
            if (scale != row.scale) {
                std::cerr << label << " scale changed for row " << row.id << '\n';
                ++failures;
            }
        }
        return failures;
    }

private:
    const Fp8Row* find(std::int32_t id) const {
        const auto it = std::find_if(rows_.begin(), rows_.end(),
                                     [id](const Fp8Row& row) { return row.id == id; });
        return it == rows_.end() ? nullptr : &*it;
    }

    void add_row(std::int32_t id) {
        Fp8Row row{id, std::vector<std::uint8_t>(kFp8D),
                   id == 0    ? std::uint16_t{0}
                   : id == 1  ? std::uint16_t{1}
                   : id == 42 ? std::uint16_t{0x0080}
                   : id == kDFlash2MaskToken
                       ? f32_to_bf16(1.15625f)
                       : f32_to_bf16(0.0017f + 0.00031f * static_cast<float>(id % 13))};
        for (std::int32_t d = 0; d < kFp8D; ++d) {
            auto code = static_cast<std::uint8_t>(d + id * 37);
            if ((code & 0x7fu) == 0x7fu) --code;
            row.codes[d] = id == 0 ? 0 : code;
        }
        payload_.copy_from_host(row.codes.data(), row.codes.size(),
                                static_cast<std::size_t>(id) * kFp8D);
        const std::uint8_t scale_bytes[]{static_cast<std::uint8_t>(row.scale),
                                         static_cast<std::uint8_t>(row.scale >> 8)};
        payload_.copy_from_host(scale_bytes, sizeof(scale_bytes),
                                scale_offset_ + static_cast<std::size_t>(id) * 2);
        rows_.push_back(std::move(row));
    }

    std::size_t code_plane_bytes_;
    std::size_t scale_offset_;
    GuardedDeviceBuffer payload_;
    std::vector<Fp8Row> rows_;
};

// `output_bits`: receives the first (unreplayed) call's output bits.
template <typename Table>
int run_quantized_case(const char* label, Table& table, const std::vector<std::int32_t>& ids,
                       std::int32_t d, bool replay = false, std::size_t output_offset = 0,
                       std::vector<std::uint16_t>* output_bits = nullptr) {
    GuardedDeviceBuffer device_ids(ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer output(static_cast<std::size_t>(d) * ids.size() * 2 + output_offset);
    Tensor input(device_ids.data(), DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor result(static_cast<std::uint8_t*>(output.data()) + output_offset, DType::BF16,
                  {d, static_cast<std::int32_t>(ids.size())});
    Weight weight = table.weight();
    DeviceContext device;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    const auto launch = [&] { ops::embedding(input, weight, result, device.stream); };
    int failures      = 0;
    for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
        const auto selected = phase == 0 ? ids : dflash2_ids(ids.size(), true);
        device_ids.copy_from_host(selected.data(), selected.size() * 4);
        output.fill(0x7d);
        cuda_synchronize();
        if (replay && phase == 0) {
            definition.capture(device.stream, launch);
            graph.instantiate(definition);
        }
        if (replay)
            graph.launch(device.stream);
        else
            launch();
        cuda_synchronize(device.stream);
        if (output_bits != nullptr && phase == 0) {
            output_bits->resize(static_cast<std::size_t>(d) * ids.size());
            output.copy_to_host(output_bits->data(), output_bits->size() * 2, output_offset);
        }
        failures += verify_quantized(label, output, table.oracle(selected), output_offset);
        failures += output.verify_guards(label) + verify_input(label, device_ids, selected);
        failures += table.verify_unchanged(label);
        if (output_offset) {
            std::vector<std::uint8_t> prefix(output_offset);
            output.copy_to_host(prefix.data(), prefix.size());
            failures += verify_exact(label, prefix, std::vector<std::uint8_t>(output_offset, 0x7d));
        }
    }
    return failures;
}

// Ids outside [0, vocab) (vocab, -1 and INT32_MAX, inside the call) embed zeros in their columns and
// report the fault word instead of reading outside the table; every other column keeps the bits it
// gets in an all-valid call, which reports nothing.
int check_out_of_range_ids(const std::string& label, const Weight& weight, std::int32_t d,
                           const std::vector<std::int32_t>& valid) {
    constexpr std::uint32_t kFault = 0xFF11;
    const std::size_t columns      = valid.size(); // at least five: valid ids at both ends
    std::vector<std::int32_t> ids  = valid;
    const std::int32_t outside[]   = {weight.shape[0], -1, std::numeric_limits<std::int32_t>::max()};
    for (std::size_t i = 0; i < std::size(outside); ++i) ids[1 + i * (columns - 3) / 2] = outside[i];
    PinnedHostBuffer fault(64);
    auto* word     = static_cast<std::uint32_t*>(fault.data());
    const auto run = [&](const std::vector<std::int32_t>& selected) {
        *reinterpret_cast<volatile std::uint32_t*>(word) = 0;
        GuardedDeviceBuffer device_ids(selected.size() * sizeof(std::int32_t));
        device_ids.copy_from_host(selected.data(), selected.size() * sizeof(std::int32_t));
        GuardedDeviceBuffer output(static_cast<std::size_t>(d) * selected.size() * 2);
        output.fill(0x7d);
        Tensor input(device_ids.data(), DType::I32, {static_cast<std::int32_t>(selected.size())});
        Tensor result(output.data(), DType::BF16, {d, static_cast<std::int32_t>(selected.size())});
        ops::embedding(input, weight, result, nullptr, DeviceFault{.word = word, .value = kFault});
        cuda_synchronize();
        return std::pair(guarded_to_host<std::uint16_t>(output, static_cast<std::size_t>(d) * selected.size()),
                         *reinterpret_cast<volatile std::uint32_t*>(word));
    };
    const auto [reference, quiet] = run(valid);
    const auto [got, reported]    = run(ids);
    std::vector<std::uint16_t> expected = reference;
    for (std::size_t t = 0; t < columns; ++t) {
        if (ids[t] != valid[t]) std::fill_n(expected.begin() + static_cast<std::ptrdiff_t>(t * d), d, std::uint16_t{0});
    }
    int failures = verify_exact((label + " out-of-range ids").c_str(), got, expected);
    if (quiet != 0 || reported != kFault) {
        std::cerr << label << ": fault word " << quiet << " for valid ids and " << reported
                  << " with ids outside the table (expected 0 and " << kFault << ")\n";
        ++failures;
    }
    return failures;
}

template <typename Table>
int qualify_dflash2(const char* format, Table& table, std::size_t aligned_offset) {
    int failures = 0;
    for (int t = 1; t <= 128; ++t) {
        const std::string label = std::string("embedding ") + format + " T=" + std::to_string(t);
        failures += run_quantized_case(label.c_str(), table, dflash2_ids(t), 5120);
    }
    for (int t :
         {1, 2, 7, 8, 15, 16, 63, 64, 65, 96, 127, 128, 129, 175, 176, 177, 256, 1024, 2048}) {
        const std::string label =
            std::string("embedding ") + format + " Graph T=" + std::to_string(t);
        failures += run_quantized_case(label.c_str(), table, dflash2_ids(t), 5120, true);
    }
    failures += run_quantized_case(format, table, dflash2_ids(1, true), 5120);
    for (int t : {3, 257})
        failures += run_quantized_case(format, table, dflash2_ids(t), 5120, true, aligned_offset);
    return failures;
}

int test_q6() {
    Q6Table table;
    int failures = 0;
    failures += run_quantized_case("embedding Q6 [248320,5120] T=1", table, repeated_ids(1), kQ6D);
    failures += run_quantized_case("embedding Q6 [248320,5120] T=7", table, repeated_ids(7), kQ6D);
    failures +=
        run_quantized_case("embedding Q6 [248320,5120] T=128", table, repeated_ids(128), kQ6D);
    failures += check_out_of_range_ids("embedding Q6 [248320,5120] T=5", table.weight(), kQ6D, repeated_ids(5));
    return failures;
}

int test_q8() {
    int failures = 0;
    for (const std::int32_t d : {kQ8VisionD, kQ8TextD}) {
        Q8Table table(d);
        // Each kernel route: D 2048 grouped (T <= 6) and row (T > 6), D 5120 packed by 10 and by 5.
        for (const std::size_t t : {5u, d == 5120 ? 129u : 7u}) {
            failures += check_out_of_range_ids("embedding Q8 [248320," + std::to_string(d) + "] T=" + std::to_string(t),
                                               table.weight(), d, repeated_ids(t));
        }
        if (d == 5120) {
            failures += qualify_dflash2("Q8 [248320,5120]", table, 2);
            continue;
        }
        for (const std::size_t t : {1u, 6u, 16u, 1024u}) {
            const std::string label = "embedding Q8 [248320," + std::to_string(d) +
                                      "] T=" + std::to_string(static_cast<unsigned long long>(t));
            failures += run_quantized_case(label.c_str(), table, repeated_ids(t), d);
        }
    }
    {
        // A code plane off a 4-byte boundary takes the scalar kernel.
        Q8Table table(kQ8TextD, 2);
        failures += check_out_of_range_ids("embedding Q8 [248320,5120] codes+2 T=5", table.weight(), kQ8TextD,
                                           repeated_ids(5));
    }
    return failures;
}

// The D=2048 row kernel (T > 6) loads eight codes as one 8-byte word and stores BF16 pairs. A code
// plane 4 bytes off an 8-byte boundary, an output 2 bytes off a 4-byte one, and both, at a row-route
// extent (T=7) and an interior one (T=64): each matches the oracle and the aligned call's bits.
int test_q8_2048_alignment() {
    constexpr std::int32_t kExtents[] = {7, 64};
    constexpr std::size_t kCodeOffset = 4, kOutputOffset = 2;
    const auto label = [](const char* view, std::int32_t t) {
        return std::string("embedding Q8 [248320,2048] ") + view + " T=" + std::to_string(t);
    };
    int failures = 0;
    std::vector<std::vector<std::uint16_t>> aligned(std::size(kExtents));
    {
        Q8Table table(kQ8VisionD);
        for (std::size_t i = 0; i < std::size(kExtents); ++i) {
            const auto ids = repeated_ids(static_cast<std::size_t>(kExtents[i]));
            failures += run_quantized_case(label("aligned", kExtents[i]).c_str(), table, ids,
                                           kQ8VisionD, false, 0, &aligned[i]);
            std::vector<std::uint16_t> bits;
            const std::string name = label("output+2", kExtents[i]);
            failures += run_quantized_case(name.c_str(), table, ids, kQ8VisionD, false,
                                           kOutputOffset, &bits);
            failures += verify_exact((name + " bits").c_str(), bits, aligned[i]);
        }
    }
    Q8Table shifted(kQ8VisionD, kCodeOffset);
    for (std::size_t i = 0; i < std::size(kExtents); ++i) {
        const auto ids = repeated_ids(static_cast<std::size_t>(kExtents[i]));
        for (const std::size_t output_offset : {std::size_t{0}, kOutputOffset}) {
            std::vector<std::uint16_t> bits;
            const std::string name =
                label(output_offset == 0 ? "codes+4" : "codes+4 output+2", kExtents[i]);
            failures += run_quantized_case(name.c_str(), shifted, ids, kQ8VisionD, false,
                                           output_offset, &bits);
            failures += verify_exact((name + " bits").c_str(), bits, aligned[i]);
        }
    }
    return failures;
}

int test_fp8() {
    Fp8Table table;
    int failures = 0;
    failures += qualify_dflash2("FP8 [248320,5120]", table, 4);
    for (const std::size_t t : {5u, 177u}) { // ten and five blocks a token
        failures += check_out_of_range_ids("embedding FP8 [248320,5120] T=" + std::to_string(t), table.weight(), kFp8D,
                                           dflash2_ids(t));
    }
    const std::vector<std::int32_t> ids = {0};
    GuardedDeviceBuffer device_ids(sizeof(std::int32_t));
    device_ids.copy_from_host(ids.data(), sizeof(std::int32_t));
    GuardedDeviceBuffer output(static_cast<std::size_t>(kFp8D) * sizeof(std::uint16_t));
    Tensor input(device_ids.data(), DType::I32, {1});
    Tensor result(output.data(), DType::BF16, {kFp8D, 1});
    Weight invalid      = table.weight();
    invalid.scale_dtype = DType::FP16;
    try {
        ops::embedding(input, invalid, result, nullptr);
        std::cerr << "embedding FP8 accepted malformed row-scale metadata\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

int test_dense() {
    std::vector<std::uint16_t> table(static_cast<std::size_t>(kDenseRows) * kDenseD);
    for (std::int32_t row = 0; row < kDenseRows; ++row) {
        for (std::int32_t d = 0; d < kDenseD; ++d) {
            const float value = std::sin(static_cast<float>(row * 17 + d) * 0.03125f) +
                                static_cast<float>((row + d) % 13 - 6) * 0.125f;
            table[static_cast<std::size_t>(row) * kDenseD + d] = f32_to_bf16(value);
        }
    }
    const std::vector<std::int32_t> ids = {0, kDenseRows - 1, 17, 17, 1024, 1, 2299};
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(kDenseD) * ids.size());
    for (std::size_t t = 0; t < ids.size(); ++t) {
        std::copy_n(table.data() + static_cast<std::size_t>(ids[t]) * kDenseD, kDenseD,
                    expected.data() + t * kDenseD);
    }

    GuardedDeviceBuffer device_table(table.size() * sizeof(std::uint16_t));
    device_table.copy_from_host(table.data(), table.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_ids(ids.size() * sizeof(std::int32_t));
    device_ids.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer output(expected.size() * sizeof(std::uint16_t));
    output.fill(0x7d);

    Weight weight{};
    weight.qtype           = QType::BF16;
    weight.layout          = QuantLayout::Contiguous;
    weight.payload         = device_table.data();
    weight.payload_bytes   = device_table.bytes();
    weight.qdata           = device_table.data();
    weight.ndim            = 2;
    weight.shape[0]        = kDenseRows;
    weight.shape[1]        = kDenseD;
    weight.padded_shape[0] = kDenseRows;
    weight.padded_shape[1] = kDenseD;
    weight.n               = kDenseRows;
    weight.k               = kDenseD;

    Tensor input(device_ids.data(), DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor result(output.data(), DType::BF16, {kDenseD, static_cast<std::int32_t>(ids.size())});
    ops::embedding(input, weight, result, nullptr);
    cuda_synchronize();

    int failures = verify_exact("embedding BF16 [2304,1152]",
                                guarded_to_host<std::uint16_t>(output, expected.size()), expected);
    failures += output.verify_guards("embedding BF16 output");
    failures += verify_input("embedding BF16 ids", device_ids, ids);
    failures += device_table.verify_guards("embedding BF16 table");
    failures += verify_exact("embedding BF16 table",
                             guarded_to_host<std::uint16_t>(device_table, table.size()), table);
    failures += check_out_of_range_ids("embedding BF16 [2304,1152]", weight, kDenseD, ids);
    return failures;
}

// bf16_p12 (BF16 packed at load) at Flash-Next's D: a table holding escapes (zeros, tiny and large weights outside a
// row's exponent window) gives the BF16 rows bit for bit, read from device memory and from mapped pinned host memory
// (where the Qwen4Exp embedding lives), into aligned and two-byte-aligned outputs; out-of-range ids embed zeros.
int test_p12() {
    constexpr std::int32_t kRows = 4096, kD = 2560;
    std::vector<std::uint16_t> table(static_cast<std::size_t>(kRows) * kD);
    for (std::size_t i = 0; i < table.size(); ++i) {
        float value = std::sin(static_cast<float>(i % 7919) * 0.37f) * 0.02f;
        if (i % 1009 == 0) value = 0.0f;
        if (i % 1013 == 0) value *= 0x1p-30f;
        if (i % 1019 == 0) value *= 4096.0f;
        table[i] = f32_to_bf16(value);
    }
    const std::vector<std::int32_t> ids = {0, kRows - 1, 17, 17, 1009, 1, 2048, 4000};

    DeviceBuffer source(table.size() * 2), scratch(ops::bf16_p12_pack_scratch_bytes(kRows)), count(4);
    source.copy_from_host(table.data(), table.size() * 2);
    ops::bf16_p12_count(source.p, kRows, kD, scratch.p, static_cast<std::uint32_t*>(count.p), nullptr);
    std::uint32_t escapes = 0;
    count.copy_to_host(&escapes, 4);
    const WeightGeometry g = bf16_p12_geometry(kRows, kD, escapes);
    DeviceBuffer packed(g.bytes);
    ops::bf16_p12_pack(source.p, kRows, kD, escapes, scratch.p, packed.p, nullptr);
    cuda_synchronize();
    int failures = 0;
    if (escapes == 0) {
        std::cerr << "embedding bf16_p12: the table holds no escapes\n";
        ++failures;
    }

    // The same planes in mapped pinned host memory.
    PinnedHostBuffer host(g.bytes);
    packed.copy_to_host(host.data(), g.bytes);
    void* mapped = nullptr;
    cuda_check(cudaHostGetDevicePointer(&mapped, host.data(), 0), "mapped table");

    for (const bool pinned : {false, true}) {
        WeightParent parent;
        parent.geometry = g;
        parent.data = parent.device = static_cast<const std::byte*>(pinned ? mapped : packed.p);
        const Weight weight = native_weight(
            WeightView{{kRows, kD}, {{&parent, 0, static_cast<std::uint64_t>(kRows) * kD}}});
        const std::string label = std::string("embedding bf16_p12 [4096,2560] ") + (pinned ? "pinned" : "device");
        for (const std::size_t shift : {std::size_t{0}, std::size_t{2}}) {
            std::vector<std::uint16_t> expected(static_cast<std::size_t>(kD) * ids.size());
            for (std::size_t t = 0; t < ids.size(); ++t) {
                std::copy_n(table.data() + static_cast<std::size_t>(ids[t]) * kD, kD, expected.data() + t * kD);
            }
            GuardedDeviceBuffer device_ids(ids.size() * sizeof(std::int32_t));
            device_ids.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
            GuardedDeviceBuffer output(expected.size() * 2 + shift);
            output.fill(0x7d);
            Tensor input(device_ids.data(), DType::I32, {static_cast<std::int32_t>(ids.size())});
            Tensor result(static_cast<std::byte*>(output.data()) + shift, DType::BF16,
                          {kD, static_cast<std::int32_t>(ids.size())});
            ops::embedding(input, weight, result, nullptr);
            cuda_synchronize();
            std::vector<std::uint16_t> got(expected.size());
            cuda_check(cudaMemcpy(got.data(), result.data, got.size() * 2, cudaMemcpyDeviceToHost), "read");
            failures += verify_exact((label + (shift ? " shifted output" : "")).c_str(), got, expected);
            failures += output.verify_guards((label + " output").c_str());
            // embedding_beside: fewer CTAs than tokens (each looping over them), the ids in mapped pinned host memory
            // (a prompt call's gather beside the call before it): the same rows.
            PinnedHostBuffer host_ids(ids.size() * sizeof(std::int32_t));
            std::copy_n(ids.data(), ids.size(), static_cast<std::int32_t*>(host_ids.data()));
            void* mapped_ids = nullptr;
            cuda_check(cudaHostGetDevicePointer(&mapped_ids, host_ids.data(), 0), "mapped ids");
            for (const std::int32_t ctas : {1, 3}) {
                output.fill(0x7d);
                const Tensor beside_ids(mapped_ids, DType::I32, {static_cast<std::int32_t>(ids.size())});
                ops::embedding_beside(beside_ids, weight, result, nullptr, ctas);
                cuda_synchronize();
                cuda_check(cudaMemcpy(got.data(), result.data, got.size() * 2, cudaMemcpyDeviceToHost), "read");
                const std::string beside = label + " beside on " + std::to_string(ctas) + " CTAs" +
                                           (shift ? " shifted output" : "");
                failures += verify_exact(beside.c_str(), got, expected);
                failures += output.verify_guards((beside + " output").c_str());
            }
        }
        failures += check_out_of_range_ids(label, weight, kD, ids);
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(embedding) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    try {
        failures += test_dense();
        failures += test_q6();
        failures += test_q8();
        failures += test_q8_2048_alignment();
        failures += test_fp8();
        failures += test_p12();
    } catch (const std::exception& error) {
        std::cerr << "embedding test exception: " << error.what() << '\n';
        return 1;
    }

    std::cout << (failures == 0 ? "OK" : "FAIL") << " embedding correctness\n";
    return failures == 0 ? 0 : 1;
}
