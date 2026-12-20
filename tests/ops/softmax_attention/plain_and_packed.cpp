#include "infernix/ops/softmax_attention.h"

#include "core/arena.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int kHeads = 16;

// The registered head widths: Qwen3.5 Vision's D72, Inkling 2 Vision's D64, Muse Glimmer 1.5 Vision's D96 and Pixtral's
// D128, each at scale 1/sqrt(D).
struct Profile {
    int dim;
    float scale;
    [[nodiscard]] ops::AttentionHeadGeometry geometry() const { return {dim, kHeads, kHeads}; }
};
constexpr Profile kD72{72, 0.11785113019775792073F};
constexpr Profile kD64{64, 0.125F};
constexpr Profile kD96{96, 0.10206207261596575409F};
constexpr Profile kD128{128, 0.08838834764831844F};
constexpr ops::AttentionHeadGeometry kGeometry{72, kHeads, kHeads};

constexpr ReductionCriterion kPackedAttentionBf16Criterion{
    .relative_l2                     = 2.5e-3,
    .gross_absolute                  = 1e-3,
    .gross_relative_to_max_reference = 2.8e-3,
};

// A segment of a few keys weighs each V value, at most 2 here, by a probability rounded to BF16 (up to 2^-9 of it), and an
// output in [1, 2) is stored to within 2^-8: 2^-7 in all. Those two roundings alone, without a kernel, exceed the gross limit
// above in some four-key segments at D64, D72 and D96 alike. The L2 limit stays.
constexpr int kFewKeys = 16;
constexpr ReductionCriterion kFewKeysBf16Criterion{
    .relative_l2                     = 2.5e-3,
    .gross_absolute                  = 0x1p-7,
    .gross_relative_to_max_reference = 0.0,
};

std::size_t index_of(int dim, int token, int head, int d) {
    return (static_cast<std::size_t>(token) * kHeads + static_cast<std::size_t>(head)) * dim +
           static_cast<std::size_t>(d);
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

void packed_attention_oracle(int dim, const std::vector<float>& q, const std::vector<float>& k,
                             const std::vector<float>& v, const std::vector<int>& cu_seqlens,
                             std::vector<double>& out, int workers = 1) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    out.assign(q.size(), 0.0);
    const ops::AttentionHeadGeometry geometry{dim, kHeads, kHeads};

    for (std::size_t segment = 0; segment + 1 < cu_seqlens.size(); ++segment) {
        const int begin = cu_seqlens[segment];
        const int end   = cu_seqlens[segment + 1];
        naive_dense_softmax_attention(
            geometry, end - begin, end - begin, scale,
            [&](int d, int head, int token) {
                return static_cast<double>(q[index_of(dim, begin + token, head, d)]);
            },
            [&](int d, int head, int token) {
                return static_cast<double>(k[index_of(dim, begin + token, head, d)]);
            },
            [&](int d, int head, int token) {
                return static_cast<double>(v[index_of(dim, begin + token, head, d)]);
            },
            [](int, int) { return true; },
            [&](int d, int head, int token, double value) {
                out[index_of(dim, begin + token, head, d)] = value;
            },
            workers);
    }
}

enum class StorageProfile {
    Contiguous,
    InterleavedQkv,
};

enum class PublicEntry {
    Plain,
    CuSeqlensArena,
    UniformSegments,
};

enum class InputProfile {
    Random,
    SegmentIsolation,
    FlatScores,
};

// Flat scores (candidates WF-02, ninferpro 8f3d92c41d): Q and every key hold this amplitude, so every key scores
// 72 * 108^2 = 839,808 (D64: 746,496) exactly (BF16-exact, its partial sums exact in FP32) and the row maximum holds from the first
// key tile on. The scaled maximum rounds with a residual of about -4e-3, so the history factor before UV-01,
// exp2(fma(previous, scale, -rn(maximum * scale))), sat 2^e off 1 at each of a 4,096-token segment's 64 key tiles and
// tilted the first and last tiles' weights ~19 % apart; V halved at the segment's midpoint (2 then 1, both
// BF16-exact) turns that tilt into an output error far past the criterion. causal_rescale's factor is exactly 1.
constexpr float kFlatScoreAmplitude = 108.0f;

const char* storage_name(StorageProfile profile) {
    return profile == StorageProfile::Contiguous ? "contiguous" : "interleaved-qkv";
}

const char* entry_name(PublicEntry entry) {
    switch (entry) {
    case PublicEntry::Plain:
        return "plain";
    case PublicEntry::CuSeqlensArena:
        return "cu-arena";
    case PublicEntry::UniformSegments:
        return "uniform";
    }
    return "unknown";
}

int run_case(const std::vector<int>& cu_seqlens, std::uint32_t seed, StorageProfile storage_profile,
             PublicEntry entry, InputProfile input_profile = InputProfile::Random, int oracle_workers = 1,
             Profile profile = kD72) {
    const int kDim                         = profile.dim;
    const float kScale                     = profile.scale;
    const ops::AttentionHeadGeometry kGeometry = profile.geometry();
    const int tokens              = cu_seqlens.back();
    const std::size_t token_plane = static_cast<std::size_t>(kHeads) * kDim;
    const std::size_t value_count = static_cast<std::size_t>(tokens) * token_plane;
    std::vector<float> q(value_count);
    std::vector<float> k(value_count);
    std::vector<float> v(value_count);
    fill_uniform(q, seed, -1.0f, 1.0f);
    fill_uniform(k, seed + 1, -1.0f, 1.0f);
    fill_uniform(v, seed + 2, -2.0f, 2.0f);
    if (input_profile == InputProfile::SegmentIsolation) {
        std::fill(q.begin(), q.end(), 0.0f);
        std::fill(k.begin(), k.end(), 0.0f);
        for (std::size_t segment = 0; segment + 1 < cu_seqlens.size(); ++segment) {
            const float segment_value = (segment & 1u) == 0 ? 4.0f : -3.0f;
            for (int token = cu_seqlens[segment]; token < cu_seqlens[segment + 1]; ++token) {
                std::fill_n(v.data() + static_cast<std::size_t>(token) * token_plane, token_plane,
                            segment_value);
            }
        }
    }
    if (input_profile == InputProfile::FlatScores) {
        std::fill(q.begin(), q.end(), kFlatScoreAmplitude);
        std::fill(k.begin(), k.end(), kFlatScoreAmplitude);
        for (int token = 0; token < tokens; ++token) {
            std::fill_n(v.data() + static_cast<std::size_t>(token) * token_plane, token_plane,
                        token < tokens / 2 ? 2.0f : 1.0f);
        }
    }
    round_to_bf16(q);
    round_to_bf16(k);
    round_to_bf16(v);

    std::vector<double> reference;
    packed_attention_oracle(kDim, q, k, v, cu_seqlens, reference, oracle_workers);

    const auto q_expected = bf16_bits(q);
    const auto k_expected = bf16_bits(k);
    const auto v_expected = bf16_bits(v);

    DeviceBuffer q_storage;
    DeviceBuffer k_storage;
    DeviceBuffer v_storage;
    DeviceBuffer interleaved_storage;
    Tensor q_tensor;
    Tensor k_tensor;
    Tensor v_tensor;
    std::vector<std::uint16_t> interleaved_expected;

    if (storage_profile == StorageProfile::Contiguous) {
        q_storage = to_device(q_expected);
        k_storage = to_device(k_expected);
        v_storage = to_device(v_expected);
        q_tensor  = Tensor(q_storage.p, DType::BF16, {kDim, kHeads, tokens});
        k_tensor  = Tensor(k_storage.p, DType::BF16, {kDim, kHeads, tokens});
        v_tensor  = Tensor(v_storage.p, DType::BF16, {kDim, kHeads, tokens});
    } else {
        interleaved_expected.resize(value_count * 3);
        for (int token = 0; token < tokens; ++token) {
            const std::size_t source = static_cast<std::size_t>(token) * token_plane;
            const std::size_t target = static_cast<std::size_t>(token) * token_plane * 3;
            std::copy_n(q_expected.data() + source, token_plane,
                        interleaved_expected.data() + target);
            std::copy_n(k_expected.data() + source, token_plane,
                        interleaved_expected.data() + target + token_plane);
            std::copy_n(v_expected.data() + source, token_plane,
                        interleaved_expected.data() + target + token_plane * 2);
        }
        interleaved_storage = to_device(interleaved_expected);
        q_tensor            = Tensor(interleaved_storage.p, DType::BF16, {kDim, kHeads, tokens});
        q_tensor.nb[2]      = static_cast<std::int64_t>(token_plane * 3 * sizeof(std::uint16_t));
        k_tensor            = q_tensor;
        v_tensor            = q_tensor;
        k_tensor.data =
            static_cast<std::uint8_t*>(interleaved_storage.p) + token_plane * sizeof(std::uint16_t);
        v_tensor.data = static_cast<std::uint8_t*>(interleaved_storage.p) +
                        token_plane * 2 * sizeof(std::uint16_t);
    }

    DeviceBuffer d_cu_seqlens = to_device_i32(cu_seqlens);
    Tensor cu_tensor(d_cu_seqlens.p, DType::I32, {static_cast<std::int32_t>(cu_seqlens.size())});
    GuardedDeviceBuffer d_out(value_count * sizeof(std::uint16_t));
    d_out.fill(0x7f);
    Tensor out_tensor(d_out.data(), DType::BF16, {kDim, kHeads, tokens});

    const std::int32_t segments       = static_cast<std::int32_t>(cu_seqlens.size()) - 1;
    const std::size_t workspace_bytes = ops::packed_softmax_attention_workspace_capacity_bytes(
        kGeometry, tokens, tokens, segments, segments);
    DeviceArena workspace(std::max<std::size_t>(256, workspace_bytes));

    if (entry == PublicEntry::Plain && segments != 1) {
        throw std::logic_error("plain case requires exactly one segment");
    }
    const int segment_length = cu_seqlens[1] - cu_seqlens[0];
    if (entry == PublicEntry::UniformSegments) {
        for (std::size_t segment = 1; segment + 1 < cu_seqlens.size(); ++segment) {
            if (cu_seqlens[segment + 1] - cu_seqlens[segment] != segment_length) {
                throw std::logic_error("uniform case requires equal segments");
            }
        }
    }
    const auto launch = [&] {
        if (entry == PublicEntry::Plain) {
            ops::softmax_attention(q_tensor, k_tensor, v_tensor, kGeometry, kScale, workspace,
                                   out_tensor, nullptr);
        } else if (entry == PublicEntry::CuSeqlensArena) {
            ops::packed_softmax_attention(q_tensor, k_tensor, v_tensor, kGeometry, kScale, cu_tensor,
                                          workspace, out_tensor, nullptr);
        } else {
            ops::packed_softmax_attention(q_tensor, k_tensor, v_tensor, kGeometry, kScale,
                                          segment_length, out_tensor, nullptr);
        }
    };
    launch();
    cuda_synchronize();

    const std::string label = "packed_softmax_attention D=" + std::to_string(kDim) + " T=" + std::to_string(tokens) +
                              " S=" + std::to_string(cu_seqlens.size() - 1) + " " +
                              storage_name(storage_profile) + " " + entry_name(entry);
    const std::string qualified_label =
        input_profile == InputProfile::SegmentIsolation ? label + " segment-isolation"
        : input_profile == InputProfile::FlatScores     ? label + " flat-scores"
                                                        : label;
    int shortest = tokens;
    for (std::size_t s = 0; s + 1 < cu_seqlens.size(); ++s) { shortest = std::min(shortest, cu_seqlens[s + 1] - cu_seqlens[s]); }
    const bool few = kDim == kD96.dim && shortest < kFewKeys; // the D72 and D64 cases keep the limit they have met
    int failures =
        verify_reduction(qualified_label.c_str(), from_device_bf16(d_out.data(), value_count),
                         reference, few ? kFewKeysBf16Criterion : kPackedAttentionBf16Criterion);
    if (kDim == 128) {
        failures += verify_repeatable(qualified_label, 2, nullptr, launch,
                                      {{d_out.data(), d_out.bytes()}}, true, std::size_t{8} << 20);
        if (tokens == 1) {
            // Neither D72's old default scale nor a stride that misaligns
            // the next cp.async source is a valid D128 input.
            Tensor misaligned = q_tensor;
            misaligned.nb[2] += 2;
            for (const auto* input : {&q_tensor, &misaligned}) {
                try {
                    ops::softmax_attention(*input, k_tensor, v_tensor, kGeometry,
                                           input == &q_tensor ? kD72.scale : kScale,
                                           workspace, out_tensor, nullptr);
                    std::cerr << "D128 accepted invalid scale or token pitch\n";
                    ++failures;
                } catch (const std::invalid_argument&) {}
            }
        }
    }
    failures += d_out.verify_guards((qualified_label + " output guards").c_str());
    if (storage_profile == StorageProfile::Contiguous) {
        failures += verify_exact((qualified_label + " q unchanged").c_str(),
                                 from_device<std::uint16_t>(q_storage, value_count), q_expected);
        failures += verify_exact((qualified_label + " k unchanged").c_str(),
                                 from_device<std::uint16_t>(k_storage, value_count), k_expected);
        failures += verify_exact((qualified_label + " v unchanged").c_str(),
                                 from_device<std::uint16_t>(v_storage, value_count), v_expected);
    } else {
        failures += verify_exact(
            (qualified_label + " qkv storage unchanged").c_str(),
            from_device<std::uint16_t>(interleaved_storage, interleaved_expected.size()),
            interleaved_expected);
    }
    if (entry != PublicEntry::UniformSegments) {
        failures += verify_exact((qualified_label + " cu_seqlens unchanged").c_str(),
                                 from_device<int>(d_cu_seqlens, cu_seqlens.size()), cu_seqlens);
        if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
            std::cerr << qualified_label << ": workspace query/execution high-water mismatch\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

int run_softmax_attention_plain_and_packed_tests() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }

    int failures = 0;
    if (ops::packed_softmax_attention_workspace_capacity_bytes(kGeometry, 4, 194, 1, 1) != 0 ||
        ops::packed_softmax_attention_workspace_capacity_bytes(kGeometry, 4, 194, 1, 3) !=
            ops::packed_softmax_attention_workspace_capacity_bytes(kGeometry, 194, 194, 3, 3)) {
        std::cerr
            << "packed_softmax_attention rectangular capacity missed its maximal legal pair\n";
        ++failures;
    }
    try {
        (void)ops::packed_softmax_attention_workspace_capacity_bytes(kGeometry, 1, 2, 3, 4);
        std::cerr << "packed_softmax_attention accepted an envelope without a legal segment pair\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += run_case({0, 4}, 11u, StorageProfile::Contiguous, PublicEntry::Plain);
    failures += run_case({0, 4}, 1u, StorageProfile::Contiguous, PublicEntry::CuSeqlensArena);
    failures += run_case({0, 4, 11}, 7u, StorageProfile::InterleavedQkv,
                         PublicEntry::CuSeqlensArena, InputProfile::SegmentIsolation);
    failures += run_case({0, 64, 129, 194}, 31u, StorageProfile::InterleavedQkv,
                         PublicEntry::CuSeqlensArena);
    failures +=
        run_case({0, 68, 136}, 101u, StorageProfile::InterleavedQkv, PublicEntry::UniformSegments);
    failures +=
        run_case({0, 256}, 2026u, StorageProfile::InterleavedQkv, PublicEntry::CuSeqlensArena);
    // The vision tower's call form (interleaved QKV, uniform segments) with every key scoring alike over 4,096 tokens
    // (a 64 x 64 patch grid): holds the packed kernel's history rescale to exactly 1.
    failures += run_case({0, 4096}, 2027u, StorageProfile::InterleavedQkv, PublicEntry::UniformSegments,
                         InputProfile::FlatScores, 16);
    // D64 (Inkling 2 Vision): one image a call, a class token before its patches (1 + 4 * cells keys, odd), the
    // fused QKV GEMM's interleaved rows; packed segments and isolation as for D72.
    failures += run_case({0, 21}, 41u, StorageProfile::InterleavedQkv, PublicEntry::Plain, InputProfile::Random, 1,
                         kD64);
    failures += run_case({0, 49}, 43u, StorageProfile::InterleavedQkv, PublicEntry::UniformSegments,
                         InputProfile::Random, 1, kD64);
    failures += run_case({0, 4, 11}, 47u, StorageProfile::InterleavedQkv, PublicEntry::CuSeqlensArena,
                         InputProfile::SegmentIsolation, 1, kD64);
    failures += run_case({0, 21, 70, 111}, 53u, StorageProfile::Contiguous, PublicEntry::CuSeqlensArena,
                         InputProfile::Random, 1, kD64);
    failures += run_case({0, 257}, 59u, StorageProfile::InterleavedQkv, PublicEntry::Plain, InputProfile::Random, 1,
                         kD64);
    // A 32 x 32-cell image (4,097 keys) with every key scoring alike.
    failures += run_case({0, 4097}, 61u, StorageProfile::InterleavedQkv, PublicEntry::UniformSegments,
                         InputProfile::FlatScores, 16, kD64);

    // D96 (Muse Glimmer 1.5 Vision): windows of up to 32 x 32 patches cut short at an image's edges, whole frame groups,
    // the fused QKV projection's interleaved rows; isolation and equal scores as above.
    failures += run_case({0, 4}, 67u, StorageProfile::InterleavedQkv, PublicEntry::CuSeqlensArena, InputProfile::Random, 1,
                         kD96);
    failures += run_case({0, 4, 11}, 71u, StorageProfile::InterleavedQkv, PublicEntry::CuSeqlensArena,
                         InputProfile::SegmentIsolation, 1, kD96);
    failures += run_case({0, 64, 68, 197, 1221}, 73u, StorageProfile::InterleavedQkv, PublicEntry::CuSeqlensArena,
                         InputProfile::Random, 16, kD96);
    failures += run_case({0, 2, 34, 68}, 79u, StorageProfile::Contiguous, PublicEntry::CuSeqlensArena, InputProfile::Random,
                         1, kD96);
    failures += run_case({0, 68, 136}, 83u, StorageProfile::InterleavedQkv, PublicEntry::UniformSegments, InputProfile::Random,
                         1, kD96);
    failures += run_case({0, 4096}, 89u, StorageProfile::InterleavedQkv, PublicEntry::CuSeqlensArena, InputProfile::FlatScores,
                         16, kD96);
    // Pixtral. Hit all three uniform schedules, a full 24x24 grid and the
    // descriptor path with tails on both sides of the 64-query tile boundary.
    failures += run_case({0, 1}, 67u, StorageProfile::Contiguous, PublicEntry::Plain,
                         InputProfile::Random, 1, kD128);
    failures += run_case({0, 16, 32}, 71u, StorageProfile::InterleavedQkv, PublicEntry::UniformSegments,
                         InputProfile::Random, 1, kD128);
    failures += run_case({0, 24, 48}, 73u, StorageProfile::Contiguous, PublicEntry::UniformSegments,
                         InputProfile::Random, 1, kD128);
    failures += run_case({0, 576}, 79u, StorageProfile::InterleavedQkv, PublicEntry::Plain,
                         InputProfile::Random, 8, kD128);
    failures += run_case({0, 65}, 83u, StorageProfile::Contiguous, PublicEntry::CuSeqlensArena,
                         InputProfile::Random, 1, kD128);
    failures += run_case({0, 63, 127, 192}, 89u, StorageProfile::InterleavedQkv, PublicEntry::CuSeqlensArena,
                         InputProfile::Random, 1, kD128);
    failures += run_case({0, 4, 100}, 97u, StorageProfile::InterleavedQkv, PublicEntry::CuSeqlensArena,
                         InputProfile::SegmentIsolation, 1, kD128);
    failures += run_case({0, 512}, 101u, StorageProfile::InterleavedQkv, PublicEntry::UniformSegments,
                         InputProfile::FlatScores, 8, kD128);

    if (failures != 0) {
        std::cerr << "packed_softmax_attention failures=" << failures << '\n';
        return 1;
    }
    std::cout << "packed_softmax_attention: PASS\n";
    return 0;
}
