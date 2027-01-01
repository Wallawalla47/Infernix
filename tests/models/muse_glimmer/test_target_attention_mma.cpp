// Muse Glimmer 1.5's target attention (execution/target_attention_mma.h): the tensor-core kernel at its production
// geometry (32 query heads over 2 KV heads of 128), over the 2,048-position ring with separate trial rows and over the
// global layers' positions.
//
// FP64 oracle: naive scores q.k / sqrt(128), a stable softmax over exactly the visible positions and the value
// reduction, from the represented BF16 q and k and FP16 v. Criterion: the shared causal attention Op's for BF16 keys
// and FP16 values (relative L2 2.8e-3; pointwise 1.0e-3 + 2.7e-3 of the largest reference).
//
// Queries and keys have the norms the model's RMS normalization gives them. Each query points at one key of its own,
// in turn the newest and the oldest visible position, one in the middle, and the two positions just outside the range
// (p + 1 and p - 2048), which would take nearly all the weight if a mask let them in; the same outputs must miss the
// criterion against an oracle whose window is one position longer or shorter.
//
// A position's output is the same bits in every call that computes it: one column, verification widths, prompt chunks,
// calls whose segments run on one CTA or on many, and repeated calls over scratch another call left. That covers calls of
// several lanes: each lane at its own position, its keys in its own ring of 2,112 slots (the call's rows written in place,
// every slot outside the window NaN) or in scattered pages found through its table. And it covers node calls: a column of a tree has
// the bits of a one-row call on the history its path makes.
//
// The other KV codecs run on what the rows' encoder (kernels::coded_rows) stores, decoded here from the formats' definitions: bf16p's
// rows are the BF16 route's words, the others within a distortion of them, the query's bits the plain route's (a rotated codec's
// within a BF16 step of bf16(2^-4 H128 q) in FP64), and the attention against the same oracle over the decoded values.

#include "core/arena.h"
#include "core/device.h"
#include "models/muse_glimmer/execution/target_attention_mma.h"
#include "models/muse_glimmer/execution/text_kernels.h"
#include "ops/host_parallel.h"

#include "ops/op_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::muse_glimmer;
using Word = std::uint16_t;
using ops::inkling2::KvCodec;

constexpr std::int8_t kVq2Codebook[512 * 8] = {
#include "ops/kv_cache/vq2_codebook.inc"
};

constexpr int kD = 128, kQ = 32, kKv = 2, kWindow = 2048;
constexpr test::ReductionCriterion kCriterion{2.8e-3, 1.0e-3, 2.7e-3};
// Over a codec's values, which reach past 8: one BF16 rounding of the largest output is up to 2^-8 of it, more than the limit above
// allows where that output lies just past a power of two.
constexpr test::ReductionCriterion kCodedCriterion{2.8e-3, 1.0e-3, 0x1.05p-8};
// Of 8-bit value products. The repository's criterion for integer attention over an INT8 history is {2.0e-2, 1.1e-3, 4.0e-2}
// (tests/ops/softmax_attention/causal_cache.cpp); a fifth of its L2 and a quarter of its gross limit still tell defects from rounding.
constexpr test::ReductionCriterion kPv8Criterion{4.0e-3, 1.1e-3, 1.0e-2};

int failures = 0;
int encoded_calls = 0; // whose output the combine launch wrote as terms

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

Word bf16(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    return static_cast<Word>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
double from_bf16(Word x) { return std::bit_cast<float>(static_cast<std::uint32_t>(x) << 16); }

// FP16 of a value k / 64 with |k| < 1024, exact.
Word fp16_64th(int k) {
    if (k == 0) { return 0; }
    const unsigned sign = k < 0 ? 0x8000U : 0U, magnitude = static_cast<unsigned>(std::abs(k));
    const int top = std::bit_width(magnitude) - 1;
    return static_cast<Word>(sign | static_cast<unsigned>(top - 6 + 15) << 10 | (magnitude << (10 - top) & 0x3FFU));
}
double from_fp16(Word x) {
    const int exponent = x >> 10 & 31, mantissa = x & 0x3FF;
    const double v = exponent == 0 ? std::ldexp(mantissa, -24) : std::ldexp(1024 + mantissa, exponent - 25);
    return x & 0x8000 ? -v : v;
}

// FP16_RNE of a finite value below 65,504.
Word to_fp16(double x) {
    const double magnitude = std::abs(x);
    const int exponent     = magnitude == 0 ? -14 : std::max(std::ilogb(magnitude), -14);
    const auto units       = static_cast<unsigned>(std::nearbyint(std::ldexp(magnitude, 10 - exponent))); // up to 2,048: carries
    return static_cast<Word>((std::signbit(x) ? 0x8000U : 0U) | (units < 1024 ? units : (static_cast<unsigned>(exponent + 14) << 10) + units));
}

std::uint32_t mix(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    std::uint32_t h = a * 0x9E3779B1U ^ b * 0x85EBCA77U ^ c * 0xC2B2AE3DU;
    h = (h ^ h >> 15) * 0x2C1B3C6DU;
    h = (h ^ h >> 12) * 0x297A2D39U;
    return h ^ h >> 15;
}
float unit_value(std::uint32_t h) { return (static_cast<float>(h >> 8) / 8388608.F - 1.F) * 1.7320508F; } // unit RMS

template <class F>
void for_each_index(std::int64_t count, const F& body) {
    test::parallel_ranges(count, test::host_thread_count(), [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) { body(i); }
    });
}

// 2^-4 H128 x, its own inverse times 2: the H128 of +-1 entries (-1)^popcount(i & j).
void hadamard(const double* x, double* out, double scale) {
    std::array<double, kD> v;
    std::copy_n(x, kD, v.begin());
    for (int span = 1; span < kD; span *= 2) {
        for (int i = 0; i < kD; ++i) {
            if ((i & span) != 0) { continue; }
            const double a = v[static_cast<std::size_t>(i)], b = v[static_cast<std::size_t>(i + span)];
            v[static_cast<std::size_t>(i)] = a + b, v[static_cast<std::size_t>(i + span)] = a - b;
        }
    }
    for (int i = 0; i < kD; ++i) { out[i] = scale * v[static_cast<std::size_t>(i)]; }
}

enum class Form { Fp8, Nvfp4, Bf16p, Vq2, Q4 };
Form form_of(KvCodec c, bool value) {
    switch (c) {
    case KvCodec::Fp8Row: return Form::Fp8;
    case KvCodec::Nvfp4G16: return Form::Nvfp4;
    case KvCodec::Fp8KeyNvfp4V: return value ? Form::Nvfp4 : Form::Fp8;
    case KvCodec::Bf16Packed: return Form::Bf16p;
    case KvCodec::Q4KeyVq2V: return value ? Form::Vq2 : Form::Q4;
    default: throw std::logic_error("not a coded format");
    }
}
bool rotated(KvCodec c) { return c == KvCodec::Q4KeyVq2V; }

// Value d of a head's row from its stored codes and side record, exactly; for a rotated form, of the rotated row.
double decoded(Form form, const std::uint8_t* codes, const Word* side, int d) {
    const auto* bytes  = reinterpret_cast<const std::uint8_t*>(side);
    const auto minifloat = [](int code, int mantissa_bits, int bias, int bits) {
        const int sign = code >> (bits - 1) & 1, mantissa = code & ((1 << mantissa_bits) - 1), exponent = code >> mantissa_bits & ((1 << (bits - 1 - mantissa_bits)) - 1);
        const double v = exponent == 0 ? std::ldexp(mantissa, 1 - bias - mantissa_bits) : std::ldexp((1 << mantissa_bits) + mantissa, exponent - bias - mantissa_bits);
        return sign != 0 ? -v : v;
    };
    const int nibble = (form == Form::Bf16p ? codes[128 + d / 2] : codes[d / 2]) >> (4 * (d % 2)) & 15;
    switch (form) {
    case Form::Fp8: return minifloat(codes[d], 3, 7, 8) * from_fp16(side[0]);
    case Form::Nvfp4: return minifloat(nibble, 1, 1, 4) * minifloat(bytes[d / 16], 3, 7, 8);
    case Form::Bf16p: {
        int escapes = 0;
        for (int i = 0; i < d; ++i) { escapes += (codes[128 + i / 2] >> (4 * (i % 2)) & 15) == 15; }
        const int exponent = nibble == 14 ? 0 : nibble == 15 ? bytes[2 + escapes] : bytes[0] + nibble;
        return from_bf16(static_cast<Word>((codes[d] & 0x80) << 8 | exponent << 7 | (codes[d] & 0x7F)));
    }
    case Form::Vq2: {
        const unsigned code = codes[d / 8 * 2] | static_cast<unsigned>(codes[d / 8 * 2 + 1]) << 8, signs = code >> 9;
        const bool negative = d % 8 < 7 ? (signs >> (d % 8) & 1) != 0 : (std::popcount(signs) & 1) != 0; // the eighth makes their count even
        const double v      = kVq2Codebook[8 * (code & 511) + static_cast<unsigned>(d % 8)];
        return (negative ? -v : v) * from_fp16(side[0]);
    }
    case Form::Q4: {
        constexpr std::array<double, 8> kLevels{4, 12, 21, 30, 40, 52, 66, 87};
        return (nibble >= 8 ? kLevels[static_cast<std::size_t>(nibble - 8)] : -kLevels[static_cast<std::size_t>(7 - nibble)]) * from_fp16(side[0]);
    }
    }
    return 0;
}

// Host positions [0, context) of every plane.
// A call's output as the activations of the projection behind it: where the call wrote them, the bytes the projection's own encoder
// writes for the same output. 4-bit terms under one scale in the row-major and in the tiled layout, or an 8-bit matrix's fixed-point
// inputs of 16 and of 8 bits.
struct EncodedOutput {
    static constexpr int kWidth   = 4096;
    static constexpr float kScale = 0x1p5F;
    enum class Kind { Rows, Tiles, Fixed16, Fixed8, FineRows, FineTiles };
    int rows;
    Kind kind;
    bool tiled, fixed;
    int count; // of terms
    infernix::ops::Q8G128Input input;
    DeviceBuffer written, expected;

    // `choice`: any number not below zero, whose remainder picks the kind.
    EncodedOutput(int columns, int choice)
        : rows(columns), kind(static_cast<Kind>(choice % 6)), tiled(kind == Kind::Tiles || kind == Kind::FineTiles), fixed(kind == Kind::Fixed16 || kind == Kind::Fixed8),
          count(kind == Kind::FineRows || kind == Kind::FineTiles ? infernix::ops::detail::kNvfp4FineTerms : infernix::ops::detail::kNvfp4ColumnTerms),
          input(kind == Kind::Fixed8 ? infernix::ops::Q8G128Input::Bits8 : infernix::ops::Q8G128Input::Bits16),
          written(std::max(infernix::ops::detail::nvfp4_column_terms_bytes(columns, kWidth, count), infernix::ops::q8_g128_planes_bytes(kWidth, columns, input))),
          expected(written.bytes) {
        CUDA_CHECK(cudaMemset(written.p, 0, written.bytes));
        CUDA_CHECK(cudaMemset(expected.p, 0, expected.bytes));
    }
    [[nodiscard]] infernix::ops::detail::Nvfp4ColumnTerms planes(const DeviceBuffer& in) const {
        infernix::WorkspaceArena arena(infernix::DeviceSpan{in.p, in.bytes});
        return infernix::ops::detail::allocate_nvfp4_column_terms(arena, rows, kWidth, count);
    }
    [[nodiscard]] infernix::ops::Q8G128Planes fixed_planes(const DeviceBuffer& in) const {
        infernix::WorkspaceArena arena(infernix::DeviceSpan{in.p, in.bytes});
        return infernix::ops::q8_g128_planes(arena, kWidth, rows, input);
    }
    void ask(TargetAttentionCall& call) const {
        if (fixed) {
            call.terms = {}, call.terms_scale = 0.F, call.fixed = fixed_planes(written), call.fixed_input = input;
        } else {
            call.fixed = {}, call.terms = planes(written), call.terms_tiled = tiled, call.terms_scale = kScale;
        }
    }
    void compare(bool wrote, const DeviceBuffer& out, const std::string& where) const {
        if (!wrote) { return; }
        ++encoded_calls;
        using infernix::ops::detail::Nvfp4ScaleLayout;
        const infernix::Tensor values(out.p, infernix::DType::BF16, {kWidth, rows});
        if (fixed) {
            infernix::ops::q8_g128_encode(values, fixed_planes(expected), input, nullptr);
        } else {
            infernix::ops::detail::encode_nvfp4_column_terms(values, planes(expected), tiled ? infernix::ops::detail::kNvfp4ColumnTermsTiled : Nvfp4ScaleLayout::RowMajor,
                                                             kScale, nullptr);
        }
        std::vector<std::uint8_t> a(written.bytes), b(expected.bytes);
        CUDA_CHECK(cudaMemcpy(a.data(), written.p, a.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), expected.p, b.size(), cudaMemcpyDeviceToHost));
        check(a == b, where + ": the encoded output is the projection's own encoder's");
        check(std::ranges::any_of(a, [](std::uint8_t v) { return v != 0; }), where + ": the encoded output is not all zero");
    }
};

struct World {
    int context;
    bool window;
    std::vector<Word> q, k, v; // [context][heads][128]
    // Another codec's history: the codes and side records, whose represented values k and v then hold.
    KvCodec codec;
    std::vector<std::int8_t> kc, vc;
    std::vector<Word> ks, vs;
    std::size_t kcr, vcr, ksr, vsr; // elements of those a position
    [[nodiscard]] bool coded() const { return codec != KvCodec::Bf16; }

    World(int n, bool w, KvCodec c = KvCodec::Bf16) : context(n), window(w), q(at(n, kQ)), k(at(n, kKv)), v(at(n, kKv)), codec(c) {
        const auto row = ops::inkling2::kv_row_bytes(c);
        kcr = kKv * static_cast<std::size_t>(row.key_code), vcr = kKv * static_cast<std::size_t>(row.value_code);
        ksr = static_cast<std::size_t>(row.key_side), vsr = static_cast<std::size_t>(row.value_side); // two heads of so many bytes
        for_each_index(n, [&](std::int64_t i) {
            const int p = static_cast<int>(i);
            for (int h = 0; h < kKv; ++h) {
                for (int d = 0; d < kD; ++d) {
                    const auto a = at(p, kKv) + static_cast<std::size_t>(h * kD + d);
                    k[a] = bf16(unit_value(mix(static_cast<std::uint32_t>(p), static_cast<std::uint32_t>(h * kD + d), 1)));
                    v[a] = fp16_64th(static_cast<int>(mix(static_cast<std::uint32_t>(p), static_cast<std::uint32_t>(h * kD + d), 2) % 1001) - 500);
                }
            }
        });
        if (c == KvCodec::Int8G64) {
            kc.resize(k.size());
            vc.resize(v.size());
            ks.resize(k.size() / 64);
            vs.resize(v.size() / 64);
            for_each_index(static_cast<std::int64_t>(ks.size()), [&](std::int64_t g) {
                const auto quantize = [&](std::vector<Word>& plane, std::vector<std::int8_t>& to, std::vector<Word>& scales, bool key) {
                    Word* const x = &plane[static_cast<std::size_t>(g) * 64];
                    const auto at = [&](int i) { return key ? from_bf16(x[i]) : from_fp16(x[i]); };
                    double top    = 0;
                    for (int i = 0; i < 64; ++i) { top = std::max(top, std::abs(at(i))); }
                    const Word scale                    = to_fp16(top / 127);
                    scales[static_cast<std::size_t>(g)] = scale;
                    for (int i = 0; i < 64; ++i) {
                        const double code = std::clamp(std::nearbyint(at(i) / from_fp16(scale)), -127.0, 127.0);
                        to[static_cast<std::size_t>(g) * 64 + static_cast<std::size_t>(i)] = static_cast<std::int8_t>(code);
                        const double value = code * from_fp16(scale); // exact, and in FP32 too
                        x[i]               = key ? bf16(static_cast<float>(value)) : to_fp16(value);
                    }
                };
                quantize(k, kc, ks, true);
                quantize(v, vc, vs, false);
            });
        }
        for_each_index(n, [&](std::int64_t i) {
            const int p = static_cast<int>(i);
            for (int h = 0; h < kQ; ++h) {
                const int oldest = w ? std::max(0, p + 1 - kWindow) : 0;
                int target = -1;
                switch ((h + p) % 6) {
                case 0: target = p; break;
                case 1: target = oldest; break;
                case 2: target = oldest + (p - oldest) / 3; break;
                case 3: target = p + 1; break;       // the future
                case 4: target = w ? p - kWindow : -1; break; // just expired
                default: break;                      // a flat query
                }
                const bool aimed = target >= 0 && target < n;
                for (int d = 0; d < kD; ++d) {
                    const float noise = unit_value(mix(static_cast<std::uint32_t>(p), static_cast<std::uint32_t>(h * kD + d), 3));
                    const float key = aimed ? static_cast<float>(from_bf16(k[at(target, kKv) + static_cast<std::size_t>(h / 16 * kD + d)])) : 0.F;
                    q[at(p, kQ) + static_cast<std::size_t>(h * kD + d)] = bf16(aimed ? 0.9F * key + 0.4F * noise : noise);
                }
            }
        });
        if (coded() && c != KvCodec::Int8G64) { encode(); }
    }
    static std::size_t at(int p, int heads) { return static_cast<std::size_t>(p) * static_cast<std::size_t>(heads * kD); }

    // Passes q, k and v through the rows' encoder and keeps what it stores, decoded.
    void encode() {
        constexpr int kChunk = 2048, kPacked = 2 * kQ * kD + 2 * kKv * kD;
        const auto n = static_cast<std::size_t>(context);
        kc.resize(n * kcr), vc.resize(n * vcr), ks.resize(n * ksr), vs.resize(n * vsr);
        DeviceBuffer packed(sizeof(Word) * kPacked * kChunk), rope(sizeof(Word) * kD * kChunk), qo(sizeof(Word) * at(kChunk, kQ)), qp(qo.bytes),
            dk(kc.size()), dv(vc.size()), dks(ks.size() * 2), dvs(vs.size() * 2), pk(k.size() * 2), pv(v.size() * 2), rows(sizeof(int) * kChunk),
            flags(4), lane(4);
        CUDA_CHECK(cudaMemset(flags.p, 0xFF, 4));
        CUDA_CHECK(cudaMemset(lane.p, 0, 4));
        const auto words = [](const DeviceBuffer& b) { return static_cast<Word*>(b.p); };
        std::vector<Word> plain_q(q.size()), plain_k(k.size()), plain_v(v.size()), stage(static_cast<std::size_t>(kPacked) * kChunk);
        for (int from = 0; from < context; from += kChunk) {
            const int count = std::min(kChunk, context - from);
            for_each_index(count, [&](std::int64_t i) {
                Word* to    = &stage[static_cast<std::size_t>(i) * kPacked];
                const int p = from + static_cast<int>(i);
                to          = std::copy_n(&q[at(p, kQ)], kQ * kD, to);
                to          = std::copy_n(&k[at(p, kKv)], kKv * kD, to);
                for (int d = 0; d < kKv * kD; ++d) { *to++ = bf16(static_cast<float>(from_fp16(v[at(p, kKv) + static_cast<std::size_t>(d)]))); }
                std::fill_n(to, kQ * kD, Word{0});
            });
            std::vector<int> slots(static_cast<std::size_t>(count));
            for (int i = 0; i < count; ++i) { slots[static_cast<std::size_t>(i)] = from + i; }
            CUDA_CHECK(cudaMemcpy(packed.p, stage.data(), sizeof(Word) * kPacked * static_cast<std::size_t>(count), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(rows.p, slots.data(), sizeof(int) * slots.size(), cudaMemcpyHostToDevice));
            const Tensor in(packed.p, DType::BF16, {kPacked, count}), trig(rope.p, DType::BF16, {kD, count});
            Tensor out(qo.p, DType::BF16, {kQ * kD, count}), plain(qp.p, DType::BF16, {kQ * kD, count});
            const auto* slot = static_cast<const int*>(rows.p);
            kernels::coded_rows(codec, in, out, {words(dk), words(dv), slot, words(dks), words(dvs)}, 1e-5F, 1.F,
                                {static_cast<std::uint32_t*>(flags.p), static_cast<const int*>(lane.p), slot, count}, nullptr);
            kernels::qkv_rows(in, trig, plain, {words(pk), words(pv), slot}, 1e-5F, 1.F, false, nullptr);
            CUDA_CHECK(cudaMemcpy(&q[at(from, kQ)], qo.p, out.bytes(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&plain_q[at(from, kQ)], qp.p, plain.bytes(), cudaMemcpyDeviceToHost));
        }
        const auto read = [](const DeviceBuffer& from, auto& to) { CUDA_CHECK(cudaMemcpy(to.data(), from.p, from.bytes, cudaMemcpyDeviceToHost)); };
        read(dk, kc), read(dv, vc), read(dks, ks), read(dvs, vs), read(pk, plain_k), read(pv, plain_v);
        std::uint32_t unpackable = 0;
        CUDA_CHECK(cudaMemcpy(&unpackable, flags.p, 4, cudaMemcpyDeviceToHost));
        check(unpackable == ~0U, "every row of the test has a packed form");

        const std::string name = "codec " + std::to_string(static_cast<int>(codec));
        for (const bool value : {false, true}) {
            const Form form    = form_of(codec, value);
            auto& plane        = value ? v : k;
            const auto& before = value ? plain_v : plain_k;
            const auto& codes  = value ? vc : kc;
            const auto& sides  = value ? vs : ks;
            const std::size_t code_row = (value ? vcr : kcr) / kKv, side_row = (value ? vsr : ksr) / kKv;
            std::vector<double> off(plane.size() / kD), size(off.size());
            for_each_index(static_cast<std::int64_t>(off.size()), [&](std::int64_t i) {
                const auto r = static_cast<std::size_t>(i);
                std::array<double, kD> want;
                for (std::size_t d = 0; d < kD; ++d) { want[d] = value ? from_fp16(before[r * kD + d]) : from_bf16(before[r * kD + d]); }
                if (rotated(codec)) { hadamard(want.data(), want.data(), 0x1p-3); }
                for (std::size_t d = 0; d < kD; ++d) {
                    const double x = decoded(form, reinterpret_cast<const std::uint8_t*>(&codes[r * code_row]), &sides[r * side_row], static_cast<int>(d));
                    plane[r * kD + d] = value ? to_fp16(x) : bf16(static_cast<float>(x));
                    off[r] += (x - want[d]) * (x - want[d]);
                    size[r] += want[d] * want[d];
                }
            });
            double worst = 0;
            for (std::size_t r = 0; r < off.size(); ++r) { worst = std::max(worst, std::sqrt(off[r] / size[r])); }
            // Gross limits. test_text_kernels.cu compares a rotated row's codes and scale with the host encoder's, bit for bit.
            std::printf("%s %s: worst row's relative distance %.3f\n", name.c_str(), value ? "values" : "keys", worst);
            check(form == Form::Bf16p ? plane == before : worst <= (form == Form::Fp8 ? 0.05 : rotated(codec) ? 0.5 : 0.2), name + ": the stored rows are the plain route's");
        }
        if (!rotated(codec)) {
            check(q == plain_q, name + ": the queries are the plain route's");
        } else {
            std::vector<char> bad(q.size() / kD);
            for_each_index(static_cast<std::int64_t>(bad.size()), [&](std::int64_t i) {
                const auto r = static_cast<std::size_t>(i);
                std::array<double, kD> want;
                for (std::size_t d = 0; d < kD; ++d) { want[d] = from_bf16(plain_q[r * kD + d]); }
                hadamard(want.data(), want.data(), 0x1p-4);
                for (std::size_t d = 0; d < kD; ++d) {
                    bad[r] = bad[r] != 0 || std::abs(from_bf16(q[r * kD + d]) - want[d]) > std::abs(want[d]) * 0x1.02p-8 + 1e-5;
                }
            });
            check(std::ranges::count(bad, 0) == static_cast<std::ptrdiff_t>(bad.size()), name + ": the queries are the rotated plain ones");
        }
    }

    // The represented values: an INT8-G64 history's codes times their scales, which the BF16 and
    // FP16 planes hold rounded.
    [[nodiscard]] double key_value(int p, int head, int d) const {
        const std::size_t at_ = at(p, kKv) + static_cast<std::size_t>(head * kD + d);
        return codec == KvCodec::Int8G64 ? kc[at_] * from_fp16(ks[at_ / 64]) : from_bf16(k[at_]);
    }

    [[nodiscard]] double value_value(int p, int head, int d) const {
        const std::size_t at_ = at(p, kKv) + static_cast<std::size_t>(head * kD + d);
        return codec == KvCodec::Int8G64 ? vc[at_] * from_fp16(vs[at_ / 64]) : from_fp16(v[at_]);
    }

    // Position p's 32 heads; `extra` positions more (fewer) than the window's. int8_scores: of the query's int8 codes and the key codes.
    std::vector<double> oracle(int p, int extra = 0, bool int8_scores = false) const {
        const int first = window ? std::max(0, p + 1 - kWindow - extra) : 0;
        std::vector<double> out(kQ * kD), score(static_cast<std::size_t>(p - first + 1));
        for (int h = 0; h < kQ; ++h) {
            const Word* query = &q[at(p, kQ) + static_cast<std::size_t>(h * kD)];
            std::array<double, kD> coded{}; // the query's codes times their scale
            for (int g = 0; g < kD; g += 64) {
                double largest = 0;
                for (int d = g; d < g + 64; ++d) { largest = std::max(largest, std::abs(from_bf16(query[d]))); }
                for (int d = g; d < g + 64; ++d) { coded[static_cast<std::size_t>(d)] = largest > 0 ? std::nearbyint(from_bf16(query[d]) * 127 / largest) * largest / 127 : 0; }
            }
            double top = -std::numeric_limits<double>::infinity();
            for (int j = first; j <= p; ++j) {
                double s = 0;
                for (int d = 0; d < kD; ++d) {
                    s += (int8_scores ? coded[static_cast<std::size_t>(d)] : from_bf16(query[d])) *
                         key_value(j, h / 16, d);
                }
                score[static_cast<std::size_t>(j - first)] = s / std::sqrt(128.0);
                top = std::max(top, score[static_cast<std::size_t>(j - first)]);
            }
            double total = 0;
            double* y = &out[static_cast<std::size_t>(h * kD)];
            for (int j = first; j <= p; ++j) {
                const double weight = std::exp(score[static_cast<std::size_t>(j - first)] - top);
                total += weight;
                for (int d = 0; d < kD; ++d) { y[d] += weight * value_value(j, h / 16, d); }
            }
            for (int d = 0; d < kD; ++d) { y[d] /= total; }
            if (rotated(codec)) { hadamard(y, y, 0x1p-4); }
        }
        return out;
    }
};

// What the scratch holds before a call: floats of about 3, as another call's sums are, so that one read as this call's shows.
constexpr int kStale = 0x40;

class Runner {
public:
    Runner(const World& world, int max_rows)
        : world_(world), max_rows_(max_rows), slots_(world.window ? kWindow : world.context), k_(plane(slots_, kKv)),
          v_(plane(slots_, kKv)), tk_(plane(max_rows, kKv)), tv_(plane(max_rows, kKv)), q_(plane(max_rows, kQ)),
          out_(plane(max_rows, kQ)),
          scratch_(target_attention_scratch_bytes(static_cast<std::uint32_t>(max_rows))) {
        CUDA_CHECK(cudaMemset(scratch_.p, kStale, scratch_.bytes));
        if (world.coded()) {
            // Whole units of 64 rows, as pages and rings hold them: the kernel reads a unit's side records at once. Those behind the
            // context are 0xFF: they must not count.
            const auto upload = [&](const auto& host) {
                const std::size_t row = host.size() * sizeof(host[0]) / static_cast<std::size_t>(world.context);
                DeviceBuffer out(static_cast<std::size_t>((world.context + 63) / 64 * 64) * row);
                CUDA_CHECK(cudaMemset(out.p, 0xFF, out.bytes));
                CUDA_CHECK(cudaMemcpy(out.p, host.data(), host.size() * sizeof(host[0]), cudaMemcpyHostToDevice));
                return out;
            };
            k_  = upload(world.kc);
            v_  = upload(world.vc);
            ks_ = upload(world.ks);
            vs_ = upload(world.vs);
        } else if (!world.window) {
            put(k_, 0, &world.k[0], world.context, kKv);
            put(v_, 0, &world.v[0], world.context, kKv);
        }
    }

    bool cut = false; // whether the last call's blocks published partial sums

    std::vector<Word> run(int first, int rows, bool whole = false, bool int8_scores = false, bool pv8 = false) {
        if (world_.window) {
            // The ring holds [first - 2048, first); slots never written hold NaNs.
            CUDA_CHECK(cudaMemset(k_.p, 0xFF, k_.bytes));
            CUDA_CHECK(cudaMemset(v_.p, 0xFF, v_.bytes));
            for (int p = std::max(0, first - kWindow); p < first;) {
                const int n = std::min(kWindow - p % kWindow, first - p);
                put(k_, p % kWindow, &world_.k[World::at(p, kKv)], n, kKv);
                put(v_, p % kWindow, &world_.v[World::at(p, kKv)], n, kKv);
                p += n;
            }
            put(tk_, 0, &world_.k[World::at(first, kKv)], rows, kKv);
            put(tv_, 0, &world_.v[World::at(first, kKv)], rows, kKv);
        }
        put(q_, 0, &world_.q[World::at(first, kQ)], rows, kQ);
        CUDA_CHECK(cudaMemset(out_.p, 0xFF, out_.bytes));
        const auto word = [](const DeviceBuffer& b) { return static_cast<const Word*>(b.p); };
        CUDA_CHECK(cudaMemcpy(position_.p, &first, sizeof(first), cudaMemcpyHostToDevice));
        TargetAttentionCall call{word(q_), static_cast<Word*>(out_.p), nullptr, 0, word(k_), word(v_),
                                       world_.window ? word(tk_) : nullptr, world_.window ? word(tv_) : nullptr,
                                       static_cast<const int*>(position_.p), static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(rows), world_.window,
                                       world_.window};
        call.codec      = world_.codec;
        call.history_ks = word(ks_);
        call.history_vs = word(vs_);
        call.whole      = whole;
        call.int8_scores = int8_scores;
        call.pv8         = pv8;
        constexpr std::uint32_t kUntouched = 0xA5A5A5A5U;
        CUDA_CHECK(cudaMemset(scratch_.p, 0xA5, sizeof(kUntouched)));
        const EncodedOutput terms(rows, first + rows);
        terms.ask(call);
        terms.compare(target_attention(prepare_target_attention(), call, scratch_.p, scratch_.bytes, nullptr), out_, "position " + std::to_string(first) + ", rows " + std::to_string(rows));
        std::uint32_t record = 0; // the first partial sum's maximum, if any block ran cut
        CUDA_CHECK(cudaMemcpy(&record, scratch_.p, sizeof(record), cudaMemcpyDeviceToHost));
        cut = record != kUntouched;
        std::vector<Word> got(World::at(max_rows_, kQ));
        CUDA_CHECK(cudaMemcpy(got.data(), out_.p, got.size() * sizeof(Word), cudaMemcpyDeviceToHost));
        check(std::all_of(got.begin() + static_cast<std::ptrdiff_t>(World::at(rows, kQ)), got.end(),
                          [](Word w) { return w == 0xFFFF; }), "rows past the call are untouched");
        got.resize(World::at(rows, kQ));
        return got;
    }

private:
    static std::size_t plane(int rows, int heads) { return World::at(rows, heads) * sizeof(Word); }
    static void put(DeviceBuffer& to, int row, const Word* from, int rows, int heads) {
        if (rows == 0) { return; }
        CUDA_CHECK(cudaMemcpy(static_cast<Word*>(to.p) + World::at(row, heads), from, plane(rows, heads), cudaMemcpyHostToDevice));
    }
    const World& world_;
    int max_rows_, slots_;
    DeviceBuffer k_, v_, tk_, tv_, q_, out_, scratch_, position_{sizeof(int)}, ks_, vs_;
};

// Up to 24 positions of a call against the oracle.
void against_oracle(const World& world, const std::vector<Word>& got, int first, int rows, const std::string& where,
                    bool mutants, bool int8_scores = false, bool pv8 = false) {
    std::vector<int> picked;
    for (int i = 0; i < std::min(rows, 24); ++i) { picked.push_back(first + static_cast<int>(static_cast<std::int64_t>(i) * (rows - 1) / std::max(std::min(rows, 24) - 1, 1))); }
    const auto compare = [&](int extra) {
        std::vector<double> want(picked.size() * kQ * kD), actual(want.size());
        for_each_index(static_cast<std::int64_t>(picked.size()), [&](std::int64_t i) {
            const int p = picked[static_cast<std::size_t>(i)];
            const auto y = world.oracle(p, extra, int8_scores);
            const auto base = static_cast<std::size_t>(i) * kQ * kD;
            std::copy(y.begin(), y.end(), want.begin() + static_cast<std::ptrdiff_t>(base));
            for (std::size_t e = 0; e < y.size(); ++e) { actual[base + e] = from_bf16(got[World::at(p - first, kQ) + e]); }
        });
        const auto stats = test::compute_reduction_stats(actual.data(), want.data(), static_cast<std::int64_t>(want.size()));
        if (extra == 0) { std::printf("%s: relative L2 %.3e, max error %.3e\n", where.c_str(), stats.relative_l2, stats.maximum_absolute_error); }
        return test::reduction_passes(stats, static_cast<std::int64_t>(want.size()), pv8 ? kPv8Criterion : world.coded() && world.codec != KvCodec::Int8G64 ? kCodedCriterion : kCriterion);
    };
    check(compare(0), where + " meets the FP64 criterion");
    if (mutants) {
        check(!compare(1), where + " misses it against a window of 2,049");
        check(!compare(-1), where + " misses it against a window of 2,047");
    }
}

void campaign(const World& world, const std::vector<std::pair<int, int>>& calls, int base, int span, const std::string& name) {
    Runner runner(world, 2048);
    for (const auto& [first, rows] : calls) {
        const auto got = runner.run(first, rows);
        against_oracle(world, got, first, rows, name + " first " + std::to_string(first) + " rows " + std::to_string(rows),
                       world.window && first > kWindow);
        // 100 rows after thousands leave most of a round empty, and 2,048 fill three but for four blocks.
        if (first >= 5000 && (rows == 99 || rows == 100 || rows == 2048)) {
            check(runner.cut, name + ": the call of " + std::to_string(rows) + " rows at " + std::to_string(first) + " runs blocks cut");
        }
        if (rows > 16) { // some of its blocks may run cut, in groups
            check(runner.run(first, rows, true) == got,
                  name + ": the call of " + std::to_string(rows) + " rows at " + std::to_string(first) + " has the bits of whole blocks");
        }
    }
    // One chunk against the same positions in other calls.
    const auto whole = runner.run(base, span, true);
    for (const int width : {1, 2, 3, 5, 8, 15, 16, 17, 64, 300}) {
        std::size_t differ = 0;
        const int limit = width < 5 ? std::min(span, 8 * width) : span;
        for (int at = 0; at < limit; at += width) {
            const int rows = std::min(width, span - at);
            const auto part = runner.run(base + at, rows);
            for (std::size_t i = 0; i < part.size(); ++i) { differ += part[i] != whole[World::at(at, kQ) + i]; }
        }
        check(differ == 0, name + ": " + std::to_string(differ) + " outputs of calls of " + std::to_string(width) +
                               " differ from the chunk's");
    }
}

// The integer modes of an INT8-G64 history: the criterion, and one row's bits at every width.
void integer_campaign(const World& world) {
    Runner runner(world, 2048);
    for (const auto& [scores, pv8] : {std::pair{true, false}, std::pair{false, true}, std::pair{true, true}}) {
        const std::string name = std::string("global") + (scores ? " int8-scores" : "") + (pv8 ? " pv8" : "");
        for (const auto& [first, rows] : {std::pair{0, 1}, std::pair{0, 2048}, std::pair{8190, 400}, std::pair{17000, 2048}, std::pair{19999, 1}}) {
            against_oracle(world, runner.run(first, rows, false, scores, pv8), first, rows,
                           name + " first " + std::to_string(first) + " rows " + std::to_string(rows), false, scores, pv8);
        }
        const auto whole = runner.run(8180, 320, true, scores, pv8);
        for (const int width : {1, 5, 16, 17, 64, 320}) {
            bool same = true;
            for (int at = 0; at < std::min(320, 8 * width); at += width) {
                const auto part = runner.run(8180 + at, std::min(width, 320 - at), false, scores, pv8);
                same = same && std::equal(part.begin(), part.end(), whole.begin() + static_cast<std::ptrdiff_t>(World::at(at, kQ)));
            }
            check(same, name + ": calls of " + std::to_string(width) + " have the chunk's bits");
        }
    }
}

// `firsts.size()` lanes of `rows` rows, lane i at firsts[i] in physical lane slot (3 i + 1) mod lanes, against each lane's
// own one-lane call.
void lanes_campaign(const World& world, const std::vector<int>& firsts, int rows, const std::string& name) {
    const int batch = static_cast<int>(firsts.size()), lanes = 8;
    const int pages = (world.context + 63) / 64;
    constexpr int kLaneRows = static_cast<int>(kTargetRingSlots) + 3 * 64; // another plane's rows between two lanes' rings
    const int slots = world.window ? lanes * kLaneRows : lanes * pages * 64;
    std::vector<Word> k(World::at(slots, kKv), 0xFFFF), v(k.size(), 0xFFFF), q(World::at(batch * rows, kQ));
    const auto coded_rows = world.coded() ? static_cast<std::size_t>(slots) : 0;
    std::vector<std::int8_t> kc(coded_rows * world.kcr, 127), vc(coded_rows * world.vcr, 127);
    std::vector<Word> ks(coded_rows * world.ksr, 0xFFFF), vs(coded_rows * world.vsr, 0xFFFF);
    std::vector<int> slot(firsts.size()), tables(static_cast<std::size_t>(lanes * pages), 0x7FFFFF00); // unmapped: a fault
    for (int i = 0; i < batch; ++i) {
        const int first = firsts[static_cast<std::size_t>(i)], lane = (3 * i + 1) % lanes;
        slot[static_cast<std::size_t>(i)] = lane;
        const auto put = [&](int position, int row) {
            std::copy_n(&world.k[World::at(position, kKv)], kKv * kD, &k[World::at(row, kKv)]);
            std::copy_n(&world.v[World::at(position, kKv)], kKv * kD, &v[World::at(row, kKv)]);
            if (!world.coded()) { return; }
            const auto copy = [&](const auto& plane, auto& to, std::size_t width) {
                std::copy_n(&plane[static_cast<std::size_t>(position) * width], width, &to[static_cast<std::size_t>(row) * width]);
            };
            copy(world.kc, kc, world.kcr), copy(world.vc, vc, world.vcr), copy(world.ks, ks, world.ksr), copy(world.vs, vs, world.vsr);
        };
        if (world.window) {
            constexpr int kRing = static_cast<int>(kTargetRingSlots);
            for (int p = std::max(0, first + 1 - kWindow); p < first + rows; ++p) { put(p, lane * kLaneRows + p % kRing); }
        } else {
            for (int page = 0; page <= (first + rows - 1) / 64; ++page) {
                // Physical pages interleave the lanes and run backwards.
                const int physical = (pages - 1 - page) * lanes + (lane * 5 + page) % lanes;
                tables[static_cast<std::size_t>(lane * pages + page)] = physical;
                for (int p = page * 64; p < std::min((page + 1) * 64, first + rows); ++p) { put(p, physical * 64 + p % 64); }
            }
        }
        std::copy_n(&world.q[World::at(first, kQ)], World::at(rows, kQ), &q[World::at(i * rows, kQ)]);
    }
    const auto device = [](const auto& host) {
        DeviceBuffer out(host.size() * sizeof(host[0]));
        CUDA_CHECK(cudaMemcpy(out.p, host.data(), out.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize()); // the copy returns once staged
        return out;
    };
    const auto dk = world.coded() ? device(kc) : device(k), dv = world.coded() ? device(vc) : device(v), dq = device(q), dposition = device(firsts), dslot = device(slot),
               dtables = device(tables);
    const auto dks = world.coded() ? device(ks) : DeviceBuffer(), dvs = world.coded() ? device(vs) : DeviceBuffer();
    DeviceBuffer out(q.size() * sizeof(Word));
    DeviceBuffer scratch(target_attention_scratch_bytes(static_cast<std::uint32_t>(batch * rows)));
    CUDA_CHECK(cudaMemset(scratch.p, kStale, scratch.bytes));
    const auto word = [](const DeviceBuffer& b) { return static_cast<const Word*>(b.p); };
    TargetAttentionCall call{word(dq), static_cast<Word*>(out.p), nullptr, 0, word(dk), word(dv), nullptr, nullptr,
                             static_cast<const int*>(dposition.p),
                             static_cast<std::uint32_t>(*std::max_element(firsts.begin(), firsts.end())),
                             static_cast<std::uint32_t>(rows), world.window, world.window, true};
    call.batch          = static_cast<std::uint32_t>(batch);
    call.lanes          = static_cast<const int*>(dslot.p);
    call.tables         = world.window ? nullptr : static_cast<const int*>(dtables.p);
    call.pages_per_lane = static_cast<std::uint32_t>(pages);
    call.ring_slots     = kTargetRingSlots;
    call.lane_rows      = static_cast<std::uint32_t>(kLaneRows);
    call.codec          = world.codec;
    call.history_ks     = word(dks);
    call.history_vs     = word(dvs);
    for (const bool replayed : {true, false}) {
        call.replayed = replayed;
        CUDA_CHECK(cudaMemset(out.p, 0xFF, out.bytes));
        const EncodedOutput terms(batch * rows, (replayed ? 1 : 0) + 2 * (batch % 3));
        terms.ask(call);
        terms.compare(target_attention(prepare_target_attention(), call, scratch.p, scratch.bytes, nullptr), out, name);
        std::vector<Word> got(q.size());
        CUDA_CHECK(cudaMemcpy(got.data(), out.p, out.bytes, cudaMemcpyDeviceToHost));
        Runner runner(world, rows);
        for (int i = 0; i < batch; ++i) {
            const auto alone = runner.run(firsts[static_cast<std::size_t>(i)], rows);
            check(std::equal(alone.begin(), alone.end(), got.begin() + static_cast<std::ptrdiff_t>(World::at(i * rows, kQ))),
                  name + ": lane " + std::to_string(i) + " of " + std::to_string(batch) + " at " +
                      std::to_string(firsts[static_cast<std::size_t>(i)]) + ", rows " + std::to_string(rows) +
                      (replayed ? ", replayed" : "") + " differs from its own call");
        }
    }
}

// A node call: trees of columns that go on from the lanes' frontiers, their keys and values in the slots right behind them. Every column has
// the bits of its own one-row call on a history that went on along its path.
// `chain`: each tree is one path, as a long copy's.
void nodes_campaign(const World& world, const std::vector<std::pair<int, int>>& trees, std::uint32_t seed, const std::string& name, bool chain = false) { // (frontier, columns)
    constexpr int kLanes = 8, kRing = static_cast<int>(kTargetRingSlots), kDepth = static_cast<int>(kTargetNodeDepth), kBlock = 4;
    const int pages = (world.context + 127) / 64, slots = world.window ? kLanes * kRing : kLanes * pages * 64;
    struct Node {
        int parent, depth, from; // `from`: the position of the test's world whose rows it takes
    };
    std::vector<Word> k(World::at(slots, kKv), 0xFFFF), v(k.size(), 0xFFFF), q;
    const auto coded_rows = world.coded() ? static_cast<std::size_t>(slots) : 0;
    std::vector<std::int8_t> kc(coded_rows * world.kcr, 127), vc(coded_rows * world.vcr, 127);
    std::vector<Word> ks(coded_rows * world.ksr, 0xFFFF), vs(coded_rows * world.vsr, 0xFFFF);
    std::vector<int> position, lanes, lasts, nodes, tables(static_cast<std::size_t>(kLanes * pages), 0x7FFFFF00);
    std::vector<std::uint8_t> ancestors;
    std::vector<std::vector<Node>> made;
    const auto copy = [](const auto& plane, auto& to, std::size_t width, int from, int row) {
        std::copy_n(&plane[static_cast<std::size_t>(from) * width], width, &to[static_cast<std::size_t>(row) * width]);
    };
    for (std::size_t t = 0; t < trees.size(); ++t) {
        const auto [first, columns] = trees[t];
        const int lane = (3 * static_cast<int>(t) + 1) % kLanes, most = std::min(kDepth - 1, static_cast<int>(target_segment_end(static_cast<std::uint32_t>(first))) - 1 - first);
        const auto put = [&](int from, int p) {
            int row = lane * kRing + p % kRing;
            if (!world.window) {
                const int physical = (pages - 1 - p / 64) * kLanes + (lane * 5 + p / 64) % kLanes;
                tables[static_cast<std::size_t>(lane * pages + p / 64)] = physical;
                row = physical * 64 + p % 64;
            }
            copy(world.k, k, kKv * kD, from, row), copy(world.v, v, kKv * kD, from, row);
            if (world.coded()) { copy(world.kc, kc, world.kcr, from, row), copy(world.vc, vc, world.vcr, from, row), copy(world.ks, ks, world.ksr, from, row), copy(world.vs, vs, world.vsr, from, row); }
        };
        for (int p = world.window ? std::max(0, first + 1 - kWindow) : 0; p < first; ++p) { put(p, p); }
        check(most > 0 || columns == 1, "a tree goes on only where its lane's segment length does");
        std::vector<Node>& tree = made.emplace_back();
        int deepest = 0;
        for (int c = 0; c < columns; ++c) { // mostly one after another, so that some paths are long
            const std::uint32_t h = mix(static_cast<std::uint32_t>(c), static_cast<std::uint32_t>(t), seed);
            int parent            = c == 0 ? -1 : chain || h % 4 != 0 ? c - 1 : static_cast<int>(h / 4 % static_cast<std::uint32_t>(c));
            if (c != 0 && tree[static_cast<std::size_t>(parent)].depth >= most) { parent = 0; }
            tree.push_back({parent, c == 0 ? 0 : tree[static_cast<std::size_t>(parent)].depth + 1, static_cast<int>(mix(h, 7, seed) % static_cast<std::uint32_t>(world.context))});
            deepest = std::max(deepest, tree.back().depth);
        }
        for (int c = 0; c < (columns + kBlock - 1) / kBlock * kBlock; ++c) {
            const bool own = c < columns;
            const Node node = own ? tree[static_cast<std::size_t>(c)] : Node{-1, 0, 0};
            if (own) { put(node.from, first + c); }
            nodes.push_back(first + node.depth);
            q.insert(q.end(), world.q.begin() + static_cast<std::ptrdiff_t>(World::at(node.from, kQ)), world.q.begin() + static_cast<std::ptrdiff_t>(World::at(node.from + 1, kQ)));
            std::array<std::uint8_t, kTargetNodeDepth> path{};
            for (int at = c, d = node.depth; own && d >= 0; at = tree[static_cast<std::size_t>(at)].parent, --d) { path[static_cast<std::size_t>(d)] = static_cast<std::uint8_t>(at); }
            ancestors.insert(ancestors.end(), path.begin(), path.end());
            if (c % kBlock == 0) { position.push_back(first), lanes.push_back(lane), lasts.push_back(first + deepest); }
        }
    }
    const auto device = [](const auto& host) {
        DeviceBuffer out(host.size() * sizeof(host[0]));
        CUDA_CHECK(cudaMemcpy(out.p, host.data(), out.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize()); // the copy returns once staged
        return out;
    };
    const auto dk = world.coded() ? device(kc) : device(k), dv = world.coded() ? device(vc) : device(v), dq = device(q), dposition = device(position), dlanes = device(lanes),
               dtables = device(tables), dnodes = device(nodes), dlasts = device(lasts), dancestors = device(ancestors);
    const auto dks = world.coded() ? device(ks) : DeviceBuffer(), dvs = world.coded() ? device(vs) : DeviceBuffer();
    DeviceBuffer out(q.size() * sizeof(Word)), scratch(target_attention_scratch_bytes(static_cast<std::uint32_t>(nodes.size())));
    CUDA_CHECK(cudaMemset(scratch.p, kStale, scratch.bytes));
    const auto word = [](const DeviceBuffer& b) { return static_cast<const Word*>(b.p); };
    const auto ints = [](const DeviceBuffer& b) { return static_cast<const int*>(b.p); };
    TargetAttentionCall call{word(dq), static_cast<Word*>(out.p), nullptr, 0, word(dk), word(dv), nullptr, nullptr, ints(dposition),
                             static_cast<std::uint32_t>(*std::ranges::max_element(position)), kBlock, world.window, world.window, true};
    call.batch          = static_cast<std::uint32_t>(position.size());
    call.lanes          = ints(dlanes);
    call.tables         = world.window ? nullptr : ints(dtables);
    call.pages_per_lane = static_cast<std::uint32_t>(pages);
    call.ring_slots = call.lane_rows = kTargetRingSlots;
    call.codec                       = world.codec;
    call.history_ks = word(dks), call.history_vs = word(dvs);
    call.nodes = ints(dnodes), call.lasts = ints(dlasts), call.ancestors = static_cast<const std::uint8_t*>(dancestors.p);
    CUDA_CHECK(cudaMemset(out.p, 0xFF, out.bytes));
    const EncodedOutput terms(static_cast<int>(call.batch) * kBlock, static_cast<int>(seed % 6));
    terms.ask(call);
    const bool wrote = target_attention(prepare_target_attention(), call, scratch.p, scratch.bytes, nullptr);
    check(wrote, name + ": a node call's output is encoded");
    terms.compare(wrote, out, name);
    std::vector<Word> got(q.size());
    CUDA_CHECK(cudaMemcpy(got.data(), out.p, out.bytes, cudaMemcpyDeviceToHost));

    World path = world; // follows one node's path at a time
    const auto lay = [&](int from, int to) {
        copy(world.k, path.k, kKv * kD, from, to), copy(world.v, path.v, kKv * kD, from, to), copy(world.q, path.q, kQ * kD, from, to);
        if (world.coded()) { copy(world.kc, path.kc, world.kcr, from, to), copy(world.vc, path.vc, world.vcr, from, to), copy(world.ks, path.ks, world.ksr, from, to), copy(world.vs, path.vs, world.vsr, from, to); }
    };
    int column = 0, wrong = 0, deepest = 0;
    for (std::size_t t = 0; t < trees.size(); ++t) {
        const auto [first, columns] = trees[t];
        int reached = 0;
        for (int c = 0; c < columns; ++c) {
            const int depth = made[t][static_cast<std::size_t>(c)].depth;
            for (int at = c, d = depth; d >= 0; at = made[t][static_cast<std::size_t>(at)].parent, --d) { lay(made[t][static_cast<std::size_t>(at)].from, first + d); }
            Runner runner(path, 1);
            const auto alone = runner.run(first + depth, 1);
            wrong += std::equal(alone.begin(), alone.end(), got.begin() + static_cast<std::ptrdiff_t>(World::at(column + c, kQ))) ? 0 : 1;
            reached = std::max(reached, depth);
        }
        for (int d = 0; d <= reached; ++d) { lay(first + d, first + d); } // the next tree's history
        deepest = std::max(deepest, reached);
        column += (columns + kBlock - 1) / kBlock * kBlock;
    }
    std::printf("%s nodes: %d columns, paths of up to %d, %d wrong\n", name.c_str(), column, deepest, wrong);
    check(wrong == 0, name + ": a node differs from its own call on its path");
}

// A key row whose exponents bf16p cannot hold names its lane's position, and no other lane's.
void unpackable_row() {
    constexpr int kPacked = 2 * kQ * kD + 2 * kKv * kD;
    std::vector<Word> packed(3 * kPacked, bf16(1.F));
    for (int d = 0; d < 20; ++d) { packed[static_cast<std::size_t>(kPacked + (kQ + 1) * kD + d)] = bf16(std::ldexp(1.F, -20 - d % 3)); } // column 1, key head 1
    const std::vector<int> rows{0, 1, 2}, lanes{5, 2, 7}, positions{40, 41, 42};
    const std::vector<std::uint32_t> clear(8, ~0U);
    const auto device = [](const auto& host) {
        DeviceBuffer out(host.size() * sizeof(host[0]));
        CUDA_CHECK(cudaMemcpy(out.p, host.data(), out.bytes, cudaMemcpyHostToDevice));
        return out;
    };
    const auto in = device(packed), slots = device(rows), lane = device(lanes), at = device(positions), flags = device(clear);
    DeviceBuffer q(3 * kQ * kD * 2), k(3 * 2 * 192), v(3 * 2 * 192), ks(3 * 2 * 16), vs(3 * 2 * 16);
    Tensor out(q.p, DType::BF16, {kQ * kD, 3});
    const auto word = [](const DeviceBuffer& b) { return static_cast<Word*>(b.p); };
    kernels::coded_rows(KvCodec::Bf16Packed, Tensor(in.p, DType::BF16, {kPacked, 3}), out, {word(k), word(v), static_cast<const int*>(slots.p), word(ks), word(vs)},
                        1e-5F, 1.F, {static_cast<std::uint32_t*>(flags.p), static_cast<const int*>(lane.p), static_cast<const int*>(at.p), 1}, nullptr);
    std::vector<std::uint32_t> got(8);
    CUDA_CHECK(cudaMemcpy(got.data(), flags.p, flags.bytes, cudaMemcpyDeviceToHost));
    auto want = clear;
    want[2]   = 41;
    check(got == want, "the row without a packed form names its lane and position alone");
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return 77; }
        {
            const World world(7200, true);
            campaign(world, {{0, 1}, {0, 3}, {0, 2048}, {1, 5}, {63, 2}, {2045, 7}, {2047, 1}, {2048, 1}, {2049, 16}, {5000, 1},
                             {5001, 4}, {5003, 16}, {5003, 17}, {5003, 100}, {5003, 1023}, {5003, 2048}},
                     5003, 400, "window");
            nodes_campaign(world, {{5003, 64}}, 1, "window");
            for (const int first : {0, 1025, 2049, 2175, 2176, 4225, 5003}) { // the deepest paths a lane verifies, over the ring's end too
                nodes_campaign(world, {{first, 128}}, 11, "window, a path of 128 from " + std::to_string(first), true);
            }
            nodes_campaign(world, {{2100, 100}, {4300, 28}}, 12, "window, two long paths", true);
            nodes_campaign(world, {{0, 9}, {59, 24}, {2047, 33}, {2105, 8}, {5003, 40}}, 2, "window");
            nodes_campaign(world, {{2168, 40}, {6265, 20}}, 7, "window"); // whose deep blocks' window begins a segment after the frontier's
            for (const int first : {2174, 2175, 2176, 3066, 3071, 3140, 4215, 4223, 4224, 4343, 4351, 4352}) { // a lane alone: every segment on a CTA of its own
                nodes_campaign(world, {{first, 8}}, 9, "window, " + std::to_string(first));
                nodes_campaign(world, {{first, 20}}, 10, "window, " + std::to_string(first));
            }
            nodes_campaign(world, {{2048, 5}, {2111, 5}, {2175, 7}, {4200, 4}, {63, 6}, {64, 1}, {6999, 8}, {1, 3}}, 3, "window");
            lanes_campaign(world, {5003}, 1, "window lanes");
            lanes_campaign(world, {5003}, 64, "window lanes");
            lanes_campaign(world, {0, 7001, 2175, 2176, 63, 4352, 2047, 3000}, 1, "window lanes");
            lanes_campaign(world, {6000, 5, 2100}, 16, "window lanes");
            lanes_campaign(world, {2105, 0, 4220, 63, 2048, 6999, 2047, 1}, 16, "window lanes");
        }
        {
            // Segments of two units to 8,192 positions, then four, then eight.
            for (const bool int8 : {false, true}) { // BF16 and FP16 rows, then INT8-G64 codes
                const World world(20000, false, int8 ? KvCodec::Int8G64 : KvCodec::Bf16);
                const std::string name = int8 ? "global int8" : "global";
                campaign(world, {{0, 1}, {0, 2048}, {100, 16}, {8190, 4}, {8191, 1}, {16380, 8}, {19999, 1}, {17000, 2048}, {16383, 17}, {19901, 99}, {8190, 400}, {17001, 1025}}, 8180, 320,
                         name);
                if (int8) { integer_campaign(world); }
                lanes_campaign(world, {19999}, 1, name + " lanes");
                lanes_campaign(world, {0, 19999, 8191, 8192, 63, 64, 16383, 12000}, 1, name + " lanes");
                lanes_campaign(world, {19980, 5, 8185}, 16, name + " lanes");
                lanes_campaign(world, {120, 0, 8190, 63, 16380, 19984, 2047, 1}, 16, name + " lanes");
                nodes_campaign(world, {{17001, 64}, {8100, 60}}, 4, name);
                nodes_campaign(world, {{17001, 128}}, 13, name + ", a path of 128", true);
                nodes_campaign(world, {{0, 9}, {8188, 12}, {8192, 24}, {16381, 7}, {63, 30}, {12345, 12}, {19900, 16}, {16383, 1}}, 5, name);
                nodes_campaign(world, {{8191, 1}, {1, 3}}, 8, name);
            }
        }
        unpackable_row();
        for (const KvCodec codec : {KvCodec::Bf16Packed, KvCodec::Fp8Row, KvCodec::Nvfp4G16, KvCodec::Fp8KeyNvfp4V, KvCodec::Q4KeyVq2V}) {
            const World world(9000, false, codec);
            const std::string name = "global codec " + std::to_string(static_cast<int>(codec));
            campaign(world, {{0, 1}, {0, 2048}, {100, 16}, {8190, 4}, {8191, 1}, {8901, 99}, {6900, 2048}}, 8180, 320, name);
            lanes_campaign(world, {0, 8999, 8191, 63}, 1, name + " lanes");
            lanes_campaign(world, {8980, 5, 8185}, 16, name + " lanes");
            nodes_campaign(world, {{8900, 40}, {0, 5}, {8189, 6}, {120, 21}}, 6, name);
        }
        check(encoded_calls > 100, "calls whose segments are combined write their output as terms");
        if (failures) {
            std::fprintf(stderr, "%d failure(s)\n", failures);
            return 1;
        }
        std::printf("Muse target attention: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
