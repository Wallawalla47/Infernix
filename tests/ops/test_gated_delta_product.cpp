// Two cases. gated_delta_product: the recurrence's forms, as follows. gated_delta_product_replay: the ReplaySSM forms
// (gated_delta_product_replay_record, its tree walk and gdn_replay_fold's GDP geometry), each against the direct form
// bit for bit, which is what replaying a verification needs, and the outputs against the oracle.
//
// gated_delta_product and gated_delta_product_batch_update (Mistral 5's Gated DeltaProduct, design §9.2) against the
// FP64 oracle gdn_ref.h at the model's shape: 24 heads, keys 128, values 64, three steps a token. The kernels read the
// checkpoint's head-major rows (a head's three keys, values and betas together); the oracle takes step-major arrays,
// so the inputs are translated here, every (head, step) with its own values and every step its own beta, which a
// transposed or reordered index cannot match. The gates come from the gating projection's raw rows (decay, then a
// head's three beta logits): gdp_gating prepares them for the direct form, the batch update evaluates them in place,
// and the oracle evaluates them in FP64. Also: gdp_gating against its own oracle at both column strides, a token's
// bits do not depend on how calls split the tokens or on the form, the batch rows leave other slots alone, repeat
// runs are bit-identical, and the refusals.
//
// The output criterion is the gated delta rule's recurrent profile (test_gated_delta_net.cpp): the same FP32 SIMT
// arithmetic, BF16 output. The layout is the checkpoint's as the reference model reads it (the fork's
// mistral_large5/nvidia/gdp.py `_split_qkv` and `_beta_logits`); these kernels and this test are written from the same
// reading, so the real layer comparison (§14) is what confirms it.

#include "infernix/ops/gated_delta_product.h"
#include "infernix/ops/gdn_replay.h"
#include "infernix/ops/speculative_tree.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "ops/op_family.h"

#include "ops/gdn_ref.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int kHeads = 24;
constexpr int kKey   = ops::kGdpKeyDim;
constexpr int kValue = ops::kGdpValueDim;
constexpr int kSteps = ops::kGdpSteps;
const float kScale   = 1.0f / std::sqrt(static_cast<float>(kKey));

// The output keeps the recurrent profile's limit (its error is the BF16 output rounding: measured 2026-12-18 at most
// 2.12e-3 over every case here). The state is FP32 only (the profile's 2.7e-3 also covers FP16 states): measured at
// most 7.5e-7 (weak decay, T = 33), so its limit is 1e-5.
constexpr ReductionCriterion kOutCriterion{4.1e-3, 5.0e-6, 5.5e-3};
constexpr ReductionCriterion kStateCriterion{1.0e-5, 1.0e-5, 3.9e-3};
// GdpArithmetic::Chunked is the gated delta rule's chunked arithmetic, under its criterion (test_gated_delta_net.cpp's
// chunked-normalized profile).
constexpr ReductionCriterion kChunkedOutCriterion{3.5e-3, 5.0e-6, 8.0e-3};
constexpr ReductionCriterion kChunkedStateCriterion{1.2e-4, 1.0e-5, 9.0e-3};
// gdp_gating's FP32 gates: gdn_gating's criterion, the same arithmetic (test_gdn_gating.cpp).
constexpr PointwiseCriterion kGateCriterion{/*absolute=*/1.0e-7, /*relative=*/2.2e-7};
// The gating projection's rows a column: 24 decay rows, then 72 beta logits (rows h*3 + j).
constexpr int kGatingRows = kHeads + kSteps * kHeads;

enum class Pattern { Ordinary, StrongDecay, WeakDecay, UnitBeta, NearCollinearKeys, ZeroState, LargeState };

const char* name(Pattern pattern) {
    switch (pattern) {
    case Pattern::Ordinary: return "ordinary";
    case Pattern::StrongDecay: return "strong-decay";
    case Pattern::WeakDecay: return "weak-decay";
    case Pattern::UnitBeta: return "unit-beta";
    case Pattern::NearCollinearKeys: return "near-collinear-keys";
    case Pattern::ZeroState: return "zero-state";
    case Pattern::LargeState: return "large-state";
    }
    return "?";
}

// Inputs in the kernels' layouts (innermost first): q [128,H,C], k [384,H,C], v [192,H,C] and the gating rows [96,C]
// over C columns (tokens or batch rows), A_log and dt_bias [H]; state [128,64,H] a sequence.
struct Inputs {
    int columns = 0;
    std::vector<float> q, k, v, gating, a_log, dt_bias;
};

float uniform(std::mt19937& rng, float low, float high) {
    return std::uniform_real_distribution<float>(low, high)(rng);
}

Inputs make_inputs(int columns, Pattern pattern, std::uint32_t seed) {
    std::mt19937 rng(seed);
    Inputs in;
    in.columns = columns;
    in.q.resize(static_cast<std::size_t>(kKey) * kHeads * columns);
    in.k.resize(static_cast<std::size_t>(kSteps) * kKey * kHeads * columns);
    in.v.resize(static_cast<std::size_t>(kSteps) * kValue * kHeads * columns);
    in.gating.resize(static_cast<std::size_t>(kGatingRows) * columns);
    in.a_log.resize(kHeads);
    in.dt_bias.resize(kHeads);
    for (float& x : in.q) { x = uniform(rng, -1.0f, 1.0f); }
    for (float& x : in.v) { x = uniform(rng, -1.0f, 1.0f); }
    for (std::size_t row = 0; row < in.k.size() / kKey; ++row) {
        const std::size_t step = row % kSteps;
        for (int d = 0; d < kKey; ++d) {
            float& x = in.k[row * kKey + d];
            // Near-collinear: a head's later keys repeat its first up to a small perturbation.
            x = pattern == Pattern::NearCollinearKeys && step > 0
                    ? in.k[(row - step) * kKey + d] + uniform(rng, -0.02f, 0.02f)
                    : uniform(rng, -1.0f, 1.0f);
        }
    }
    // g = -exp(A_log) softplus(decay + dt_bias): about -0.02 .. -4 ordinarily, -2 .. -10 strong, under 1e-3 weak. The
    // unit-beta logits round to sigmoid 1 in FP32.
    for (float& x : in.a_log) { x = uniform(rng, -0.4f, 0.4f); }
    for (float& x : in.dt_bias) { x = uniform(rng, -0.5f, 0.5f); }
    for (std::size_t row = 0; row < in.gating.size(); ++row) {
        float& x = in.gating[row];
        if (row % kGatingRows < static_cast<std::size_t>(kHeads)) {
            x = pattern == Pattern::StrongDecay ? uniform(rng, 3.0f, 6.0f)
                : pattern == Pattern::WeakDecay ? uniform(rng, -12.0f, -8.0f)
                                                : uniform(rng, -3.0f, 2.0f);
        } else {
            x = pattern == Pattern::UnitBeta ? 40.0f : uniform(rng, -3.0f, 3.0f);
        }
    }
    round_to_bf16(in.gating);
    round_to_bf16(in.q);
    round_to_bf16(in.k);
    round_to_bf16(in.v);
    return in;
}

std::vector<float> make_state(int heads_slots, Pattern pattern, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> state(static_cast<std::size_t>(kKey) * kValue * heads_slots);
    const float range = pattern == Pattern::LargeState ? 64.0f : 0.5f;
    for (float& x : state) { x = pattern == Pattern::ZeroState ? 0.0f : uniform(rng, -range, range); }
    return state;
}

double softplus(double value) { return std::max(value, 0.0) + std::log1p(std::exp(-std::abs(value))); }

// The gates in FP64 from the represented inputs.
double log_decay(const Inputs& in, int column, int head) {
    const double decay = in.gating[static_cast<std::size_t>(column) * kGatingRows + head];
    return -std::exp(static_cast<double>(in.a_log[head])) * softplus(decay + in.dt_bias[head]);
}

double beta_of(const Inputs& in, int column, int head, int step) {
    const double logit = in.gating[static_cast<std::size_t>(column) * kGatingRows + kHeads + head * kSteps + step];
    return 1.0 / (1.0 + std::exp(-logit));
}

// The oracle over columns [first, first + count) of `in` as one sequence from `state`: the gates evaluated, and the
// kernels' head-major rows translated to gdn_ref's step-major arrays.
gdn_ref::Result oracle(const Inputs& in, int first, int count, const std::vector<float>& state) {
    gdn_ref::Inputs ref;
    ref.key_dim = kKey;
    ref.value_dim = kValue;
    ref.steps = kSteps;
    ref.qk_heads = kHeads;
    ref.value_heads = kHeads;
    ref.tokens = count;
    ref.state = state;
    for (int t = 0; t < count; ++t) {
        const int c = first + t;
        for (int h = 0; h < kHeads; ++h) {
            const std::size_t head = static_cast<std::size_t>(c) * kHeads + h;
            ref.g.push_back(log_decay(in, c, h));
            for (int d = 0; d < kKey; ++d) { ref.q.push_back(in.q[head * kKey + d]); }
        }
        for (int j = 0; j < kSteps; ++j) {
            for (int h = 0; h < kHeads; ++h) {
                const std::size_t row = (static_cast<std::size_t>(c) * kHeads + h) * kSteps + j;
                ref.beta.push_back(beta_of(in, c, h, j));
                for (int d = 0; d < kKey; ++d) { ref.k.push_back(in.k[row * kKey + d]); }
            }
            for (int h = 0; h < kHeads; ++h) {
                const std::size_t row = (static_cast<std::size_t>(c) * kHeads + h) * kSteps + j;
                for (int d = 0; d < kValue; ++d) { ref.v.push_back(in.v[row * kValue + d]); }
            }
        }
    }
    return gdn_ref::evaluate(ref, kScale, true);
}

// Per head, so one wrong head is not averaged away: out [64,H,C] columns [first, first + count) of `got` against the
// oracle's [64,H,count], and a state [128,64,H] against the oracle's final state.
int compare_out(const std::string& label, const std::vector<double>& got, int first, int count,
                const std::vector<double>& want, const ReductionCriterion& criterion = kOutCriterion) {
    int failures = 0;
    for (int h = 0; h < kHeads; ++h) {
        std::vector<double> a, b;
        for (int t = 0; t < count; ++t) {
            const std::size_t from = (static_cast<std::size_t>(first + t) * kHeads + h) * kValue;
            const std::size_t to   = (static_cast<std::size_t>(t) * kHeads + h) * kValue;
            a.insert(a.end(), got.begin() + from, got.begin() + from + kValue);
            b.insert(b.end(), want.begin() + to, want.begin() + to + kValue);
        }
        failures += verify_reduction(label + " out head " + std::to_string(h), a, b, criterion);
    }
    return failures;
}

int compare_state(const std::string& label, const std::vector<double>& got, const std::vector<double>& want,
                  const ReductionCriterion& criterion = kStateCriterion) {
    int failures = 0;
    constexpr std::size_t kHead = static_cast<std::size_t>(kKey) * kValue;
    for (int h = 0; h < kHeads; ++h) {
        const std::vector<double> a(got.begin() + h * kHead, got.begin() + (h + 1) * kHead);
        const std::vector<double> b(want.begin() + h * kHead, want.begin() + (h + 1) * kHead);
        failures += verify_reduction(label + " state head " + std::to_string(h), a, b, criterion);
    }
    return failures;
}

// Rows [first, first + count) of every gating column, as one contiguous [count,C] block.
std::vector<float> gating_rows(const Inputs& in, int first, int count) {
    std::vector<float> rows;
    for (int c = 0; c < in.columns; ++c) {
        const auto base = in.gating.begin() + static_cast<std::ptrdiff_t>(c) * kGatingRows;
        rows.insert(rows.end(), base + first, base + first + count);
    }
    return rows;
}

// The device inputs: the gating rows as the projection writes them ([96,C], decay first) and as two contiguous
// tensors (decay [24,C], beta logits [72,C]); g and beta are gdp_gating's from the projection's rows.
struct Device {
    DeviceBuffer q, k, v, gating, decay, beta_logits, a_log, dt_bias, g, beta;
    explicit Device(const Inputs& in)
        : q(to_device_bf16(in.q)), k(to_device_bf16(in.k)), v(to_device_bf16(in.v)),
          gating(to_device_bf16(in.gating)), decay(to_device_bf16(gating_rows(in, 0, kHeads))),
          beta_logits(to_device_bf16(gating_rows(in, kHeads, kSteps * kHeads))), a_log(to_device_f32(in.a_log)),
          dt_bias(to_device_f32(in.dt_bias)), g(static_cast<std::size_t>(kHeads) * in.columns * 4),
          beta(static_cast<std::size_t>(kSteps) * kHeads * in.columns * 4) {
        const Views views(*this, 0, in.columns, false);
        Tensor gt(g.p, DType::FP32, {kHeads, in.columns});
        Tensor bt(beta.p, DType::FP32, {kSteps, kHeads, in.columns});
        ops::gdp_gating(views.gating(), gt, bt, nullptr);
    }

    // The gating rows of columns [first, first + count): row slices of the projection output (column stride 96), or with
    // `separate` the two contiguous tensors (strides 24 and 72).
    struct Views {
        Tensor all, decay, beta_logits, a_log, dt_bias;
        Views(const Device& device, int first, int count, bool separate)
            : all(static_cast<char*>(device.gating.p) + static_cast<std::size_t>(first) * kGatingRows * 2, DType::BF16,
                  {kGatingRows, count}),
              decay(separate ? Tensor(static_cast<char*>(device.decay.p) + static_cast<std::size_t>(first) * kHeads * 2,
                                      DType::BF16, {kHeads, count})
                             : all.slice(0, 0, kHeads)),
              beta_logits(separate ? Tensor(static_cast<char*>(device.beta_logits.p) +
                                                static_cast<std::size_t>(first) * kSteps * kHeads * 2,
                                            DType::BF16, {kSteps * kHeads, count})
                                   : all.slice(0, kHeads, kSteps * kHeads)),
              a_log(device.a_log.p, DType::FP32, {kHeads}), dt_bias(device.dt_bias.p, DType::FP32, {kHeads}) {}
        ops::GdpGating gating() const { return {decay, beta_logits, a_log, dt_bias}; }
    };
};

// The direct form over columns [first, first + count) of `device` (C columns in all), state_in -> state_out, out
// columns written in place.
void run_direct(const Device& device, int first, int count, void* state_in, void* state_out, void* out,
                ops::GdpArithmetic arithmetic = ops::GdpArithmetic::Direct) {
    const auto at = [](const DeviceBuffer& b, std::size_t elements, std::size_t bytes) {
        return static_cast<char*>(b.p) + elements * bytes;
    };
    const std::size_t c = static_cast<std::size_t>(first) * kHeads;
    Tensor q(at(device.q, c * kKey, 2), DType::BF16, {kKey, kHeads, count});
    Tensor k(at(device.k, c * kSteps * kKey, 2), DType::BF16, {kSteps * kKey, kHeads, count});
    Tensor v(at(device.v, c * kSteps * kValue, 2), DType::BF16, {kSteps * kValue, kHeads, count});
    Tensor g(at(device.g, c, 4), DType::FP32, {kHeads, count});
    Tensor beta(at(device.beta, c * kSteps, 4), DType::FP32, {kSteps, kHeads, count});
    Tensor o(static_cast<char*>(out) + c * kValue * 2, DType::BF16, {kValue, kHeads, count});
    Tensor s_in(state_in, DType::FP32, {kKey, kValue, kHeads});
    Tensor s_out(state_out, DType::FP32, {kKey, kValue, kHeads});
    ops::gated_delta_product(q, k, v, g, beta, kScale, s_in, s_out, o, nullptr, arithmetic);
}

std::vector<double> to_double(const std::vector<float>& x) { return {x.begin(), x.end()}; }

std::vector<std::uint32_t> bits(const std::vector<float>& x) {
    std::vector<std::uint32_t> out(x.size());
    std::memcpy(out.data(), x.data(), x.size() * sizeof(float));
    return out;
}

std::size_t state_bytes(int sequences) { return static_cast<std::size_t>(kKey) * kValue * kHeads * sequences * 4; }

// The direct form over T tokens from a state, against the oracle; with `in_place` state_in is state_out.
int check_direct(int tokens, Pattern pattern, bool in_place, std::uint32_t seed,
                 ops::GdpArithmetic arithmetic = ops::GdpArithmetic::Direct) {
    const bool chunked      = arithmetic == ops::GdpArithmetic::Chunked;
    const std::string label = (chunked ? "chunked T=" : "direct T=") + std::to_string(tokens) + " " + name(pattern) +
                              (in_place ? " in-place" : "");
    const Inputs in = make_inputs(tokens, pattern, seed);
    const std::vector<float> state = make_state(kHeads, pattern, seed + 1);
    const Device device(in);
    DeviceBuffer state_in = to_device_f32(state);
    DeviceBuffer state_out(state_bytes(1));
    DeviceBuffer out(static_cast<std::size_t>(kValue) * kHeads * tokens * 2);
    run_direct(device, 0, tokens, state_in.p, in_place ? state_in.p : state_out.p, out.p, arithmetic);
    cuda_synchronize();
    const gdn_ref::Result want = oracle(in, 0, tokens, state);
    int failures = compare_out(label, from_device_bf16(out, static_cast<std::size_t>(kValue) * kHeads * tokens), 0,
                               tokens, want.out, chunked ? kChunkedOutCriterion : kOutCriterion);
    failures += compare_state(label, from_device_f32(in_place ? state_in : state_out, state.size()),
                              want.final_state, chunked ? kChunkedStateCriterion : kStateCriterion);
    return failures;
}

// The chunked arithmetic: a sequence cut at multiples of 16 tokens gives one call's bits (a chunk is 16 steps, so 16 tokens are
// three whole chunks), and one of fewer than kGdpChunkedMinTokens tokens gives the direct form's.
int check_chunked_cuts(std::uint32_t seed) {
    constexpr int kTokens = 229;
    const Inputs in = make_inputs(kTokens, Pattern::Ordinary, seed);
    const std::vector<float> state = make_state(kHeads, Pattern::Ordinary, seed + 1);
    const Device device(in);
    const std::size_t out_elements = static_cast<std::size_t>(kValue) * kHeads * kTokens;
    const auto run = [&](const std::vector<int>& calls, ops::GdpArithmetic arithmetic) {
        DeviceBuffer s = to_device_f32(state);
        DeviceBuffer o(out_elements * 2);
        int first = 0;
        for (const int count : calls) {
            run_direct(device, first, count, s.p, s.p, o.p, arithmetic);
            first += count;
        }
        cuda_synchronize();
        return std::pair{from_device<std::uint16_t>(o, static_cast<std::size_t>(kValue) * kHeads * first),
                         from_device<std::uint32_t>(s, state.size())};
    };
    using enum ops::GdpArithmetic;
    const auto whole = run({kTokens}, Chunked);
    const auto cut   = run({32, 48, 64, 85}, Chunked);
    int failures     = verify_exact("chunked cuts out", cut.first, whole.first);
    failures += verify_exact("chunked cuts state", cut.second, whole.second);
    const auto again = run({kTokens}, Chunked);
    failures += verify_exact("chunked repeat out", again.first, whole.first);
    failures += verify_exact("chunked repeat state", again.second, whole.second);
    const auto short_direct = run({ops::kGdpChunkedMinTokens - 1}, Direct);
    const auto short_call   = run({ops::kGdpChunkedMinTokens - 1}, Chunked);
    failures += verify_exact("short chunked call out", short_call.first, short_direct.first);
    failures += verify_exact("short chunked call state", short_call.second, short_direct.second);
    if (run({kTokens}, Direct).second == whole.second) {
        std::cerr << "chunked cuts: the chunked route gave the direct form's state, so it did not run\n";
        ++failures;
    }
    return failures;
}

// A token's bits do not depend on how calls split the tokens, or on the form: the whole sequence in one call against
// calls of 1, 5, 16 and the rest, and against one batch update a token (B = 1). Out and final state bit for bit.
int check_split_and_form_invariance(std::uint32_t seed) {
    constexpr int kTokens = 37;
    const Inputs in = make_inputs(kTokens, Pattern::Ordinary, seed);
    const std::vector<float> state = make_state(kHeads, Pattern::Ordinary, seed + 1);
    const Device device(in);
    const std::size_t out_elements = static_cast<std::size_t>(kValue) * kHeads * kTokens;

    DeviceBuffer whole_state = to_device_f32(state);
    DeviceBuffer whole_out(out_elements * 2);
    run_direct(device, 0, kTokens, whole_state.p, whole_state.p, whole_out.p);

    DeviceBuffer split_state = to_device_f32(state);
    DeviceBuffer split_out(out_elements * 2);
    int first = 0;
    for (const int count : {1, 7, 8, 9, kTokens - 25}) {
        run_direct(device, first, count, split_state.p, split_state.p, split_out.p);
        first += count;
    }

    DeviceBuffer batch_states = to_device_f32(state); // one slot
    DeviceBuffer batch_out(out_elements * 2);
    const DeviceBuffer slot = to_device_i32({0});
    for (int t = 0; t < kTokens; ++t) {
        const std::size_t c = static_cast<std::size_t>(t) * kHeads;
        Tensor q(static_cast<char*>(device.q.p) + c * kKey * 2, DType::BF16, {kKey, kHeads, 1, 1});
        Tensor k(static_cast<char*>(device.k.p) + c * kSteps * kKey * 2, DType::BF16, {kSteps * kKey, kHeads, 1, 1});
        Tensor v(static_cast<char*>(device.v.p) + c * kSteps * kValue * 2, DType::BF16,
                 {kSteps * kValue, kHeads, 1, 1});
        const Device::Views gates(device, t, 1, false);
        Tensor o(static_cast<char*>(batch_out.p) + c * kValue * 2, DType::BF16, {kValue, kHeads, 1, 1});
        Tensor states(batch_states.p, DType::FP32, {kKey, kValue, kHeads, 1});
        Tensor slots(slot.p, DType::I32, {1});
        ops::gated_delta_product_batch_update(q, k, v, gates.gating(), kScale, states, slots, slots, o, nullptr);
    }
    cuda_synchronize();

    const auto whole_bits = from_device<std::uint16_t>(whole_out, out_elements);
    const auto whole_s    = from_device<std::uint32_t>(whole_state, state.size());
    int failures          = 0;
    failures += verify_exact("split out", from_device<std::uint16_t>(split_out, out_elements), whole_bits);
    failures += verify_exact("split state", from_device<std::uint32_t>(split_state, state.size()), whole_s);
    failures += verify_exact("batch-update out", from_device<std::uint16_t>(batch_out, out_elements), whole_bits);
    failures += verify_exact("batch-update state", from_device<std::uint32_t>(batch_states, state.size()), whole_s);
    // The fixture must exercise the arithmetic: the state moved.
    if (whole_s == bits(state)) {
        std::cerr << "split invariance: the state did not change\n";
        ++failures;
    }
    return failures;
}

// B rows over a pool of 20 slots: rows 0 and 3 in place, the others from one slot to another; no destination is
// another row's source. Each row's out and destination state against the oracle from its source, every other slot
// unchanged bit for bit, and each row's bits equal to the direct form's for that token. `separate`: the gating rows as
// two contiguous tensors rather than the projection's row slices.
int check_batch_update(int batch, Pattern pattern, bool separate, std::uint32_t seed) {
    constexpr int kSlots = 20;
    const std::string label =
        "batch B=" + std::to_string(batch) + " " + name(pattern) + (separate ? " separate gating rows" : "");
    const Inputs in = make_inputs(batch, pattern, seed);
    const std::vector<float> pool = make_state(kHeads * kSlots, pattern, seed + 1);
    std::vector<int> sources, destinations;
    for (int b = 0; b < batch; ++b) {
        const int source = (7 * b + 2) % kSlots; // 2, 9, 16, 3, 10, 17, 4, 11: distinct
        sources.push_back(source);
        destinations.push_back(b == 0 || b == 3 ? source : -1);
    }
    for (int b = 0, next = 0; b < batch; ++b) {
        while (destinations[b] < 0) {
            const int candidate = next++;
            const bool taken = std::count(sources.begin(), sources.end(), candidate) > 0 ||
                               std::count(destinations.begin(), destinations.end(), candidate) > 0;
            if (!taken) { destinations[b] = candidate; }
        }
        if (destinations[b] >= kSlots) { throw std::logic_error("batch update test: the pool has too few slots"); }
    }
    const Device device(in);
    DeviceBuffer states = to_device_f32(pool);
    DeviceBuffer out(static_cast<std::size_t>(kValue) * kHeads * batch * 2);
    const DeviceBuffer source_slots = to_device_i32(sources), destination_slots = to_device_i32(destinations);
    Tensor q(device.q.p, DType::BF16, {kKey, kHeads, 1, batch});
    Tensor k(device.k.p, DType::BF16, {kSteps * kKey, kHeads, 1, batch});
    Tensor v(device.v.p, DType::BF16, {kSteps * kValue, kHeads, 1, batch});
    const Device::Views gates(device, 0, batch, separate);
    Tensor o(out.p, DType::BF16, {kValue, kHeads, 1, batch});
    Tensor pool_tensor(states.p, DType::FP32, {kKey, kValue, kHeads, kSlots});
    Tensor src(source_slots.p, DType::I32, {batch}), dst(destination_slots.p, DType::I32, {batch});
    const auto launch = [&] {
        ops::gated_delta_product_batch_update(q, k, v, gates.gating(), kScale, pool_tensor, src, dst, o, nullptr);
    };
    launch();
    cuda_synchronize();

    const std::size_t head_slot = static_cast<std::size_t>(kKey) * kValue * kHeads;
    const std::vector<float> after = from_device<float>(states, pool.size());
    const std::vector<double> got_out = from_device_bf16(out, static_cast<std::size_t>(kValue) * kHeads * batch);
    const std::vector<std::uint16_t> out_bits = from_device<std::uint16_t>(out, got_out.size());
    int failures = 0;
    for (int b = 0; b < batch; ++b) {
        const std::vector<float> source(pool.begin() + sources[b] * head_slot,
                                        pool.begin() + (sources[b] + 1) * head_slot);
        const gdn_ref::Result want = oracle(in, b, 1, source);
        const std::string row = label + " row " + std::to_string(b);
        failures += compare_out(row, got_out, b, 1, want.out);
        const std::vector<float> destination(after.begin() + destinations[b] * head_slot,
                                             after.begin() + (destinations[b] + 1) * head_slot);
        failures += compare_state(row, to_double(destination), want.final_state);

        // The same token through the direct form: the same bits.
        DeviceBuffer direct_in = to_device_f32(source), direct_out(state_bytes(1));
        DeviceBuffer direct_o(static_cast<std::size_t>(kValue) * kHeads * batch * 2);
        run_direct(device, b, 1, direct_in.p, direct_out.p, direct_o.p);
        cuda_synchronize();
        const std::vector<std::uint16_t> direct_bits = from_device<std::uint16_t>(direct_o, out_bits.size());
        const std::size_t from = static_cast<std::size_t>(b) * kHeads * kValue;
        failures += verify_exact((row + " out = direct").c_str(),
                                 std::vector<std::uint16_t>(out_bits.begin() + from, out_bits.begin() + from + kHeads * kValue),
                                 std::vector<std::uint16_t>(direct_bits.begin() + from,
                                                            direct_bits.begin() + from + kHeads * kValue));
        failures += verify_exact((row + " state = direct").c_str(), bits(destination),
                                 from_device<std::uint32_t>(direct_out, head_slot));
    }
    for (int slot = 0; slot < kSlots; ++slot) {
        if (std::count(destinations.begin(), destinations.end(), slot) > 0) { continue; }
        if (!std::equal(after.begin() + slot * head_slot, after.begin() + (slot + 1) * head_slot,
                        pool.begin() + slot * head_slot)) {
            std::cerr << label << ": slot " << slot << " is no destination but changed\n";
            ++failures;
        }
    }
    // Repeat runs from the same pool give the same bits (the in-place rows make each run start from the pool).
    failures += verify_repeatable(label, 3, nullptr, [&] {
        cuda_check(cudaMemcpy(states.p, pool.data(), pool.size() * 4, cudaMemcpyHostToDevice), "reset pool");
        launch();
    }, {{out.p, out.bytes}, {states.p, states.bytes}}, true);
    return failures;
}

// gdp_gating over C columns against the FP64 gates, from the projection's row slices and from the two contiguous
// tensors (the same bits), its inputs unchanged.
int check_gating(int columns, Pattern pattern, std::uint32_t seed) {
    const std::string label = "gdp_gating C=" + std::to_string(columns) + " " + name(pattern);
    const Inputs in = make_inputs(columns, pattern, seed);
    const Device device(in);
    DeviceBuffer g2(device.g.bytes), beta2(device.beta.bytes);
    {
        const Device::Views views(device, 0, columns, true);
        Tensor gt(g2.p, DType::FP32, {kHeads, columns});
        Tensor bt(beta2.p, DType::FP32, {kSteps, kHeads, columns});
        ops::gdp_gating(views.gating(), gt, bt, nullptr);
    }
    cuda_synchronize();
    std::vector<double> want_g, want_beta;
    for (int c = 0; c < columns; ++c) {
        for (int h = 0; h < kHeads; ++h) {
            want_g.push_back(log_decay(in, c, h));
            for (int j = 0; j < kSteps; ++j) { want_beta.push_back(beta_of(in, c, h, j)); }
        }
    }
    int failures = 0;
    failures += verify_pointwise(label + " g", from_device_f32(device.g, want_g.size()), want_g, kGateCriterion);
    failures += verify_pointwise(label + " beta", from_device_f32(device.beta, want_beta.size()), want_beta,
                                 kGateCriterion);
    failures += verify_exact((label + " g, separate rows").c_str(), from_device<std::uint32_t>(g2, want_g.size()),
                             from_device<std::uint32_t>(device.g, want_g.size()));
    failures += verify_exact((label + " beta, separate rows").c_str(),
                             from_device<std::uint32_t>(beta2, want_beta.size()),
                             from_device<std::uint32_t>(device.beta, want_beta.size()));
    const std::vector<double> gating = from_device_bf16(device.gating, in.gating.size());
    if (gating != to_double(in.gating)) {
        std::cerr << label << ": the gating rows changed\n";
        ++failures;
    }
    return failures;
}

int expect_refusal(const char* label, const std::function<void()>& call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << label << ": accepted\n";
    return 1;
}

int check_refusals() {
    constexpr int kTokens = 2;
    DeviceBuffer buffer(std::size_t{1} << 22);
    void* p = buffer.p;
    Tensor q(p, DType::BF16, {kKey, kHeads, kTokens}), k(p, DType::BF16, {kSteps * kKey, kHeads, kTokens});
    Tensor v(p, DType::BF16, {kSteps * kValue, kHeads, kTokens}), g(p, DType::FP32, {kHeads, kTokens});
    Tensor beta(p, DType::FP32, {kSteps, kHeads, kTokens}), out(p, DType::BF16, {kValue, kHeads, kTokens});
    Tensor state(p, DType::FP32, {kKey, kValue, kHeads});
    Tensor gdn_k(p, DType::BF16, {kKey, kHeads, kTokens});             // one key a token: the gated delta rule's
    Tensor wide_v(p, DType::BF16, {kSteps * kKey, kHeads, kTokens});   // 128-wide values
    Tensor square(p, DType::FP32, {kKey, kKey, kHeads});               // GDN's state
    Tensor slots(p, DType::I32, {9});
    Tensor q9(p, DType::BF16, {kKey, kHeads, 1, 9});
    // Gating rows in a buffer of their own (gdp_gating refuses outputs that overlap them).
    DeviceBuffer rows_buffer(std::size_t{1} << 16);
    Tensor rows(rows_buffer.p, DType::BF16, {kGatingRows, kTokens}), parameters(rows_buffer.p, DType::FP32, {kHeads});
    Tensor decay = rows.slice(0, 0, kHeads), logits = rows.slice(0, kHeads, kSteps * kHeads);
    Tensor one_beta = rows.slice(0, kHeads, kHeads); // one beta a head: the gated delta rule's
    const ops::GdpGating gating{decay, logits, parameters, parameters};
    const ops::GdpGating gdn_gating{decay, one_beta, parameters, parameters};
    Tensor rows48(rows_buffer.p, DType::BF16, {2 * kGatingRows, kTokens});
    Tensor decay48 = rows48.slice(0, 0, 2 * kHeads), logits48 = rows48.slice(0, 2 * kHeads, 2 * kSteps * kHeads);
    Tensor parameters48(rows_buffer.p, DType::FP32, {2 * kHeads});
    const ops::GdpGating gating48{decay48, logits48, parameters48, parameters48};
    Tensor g48(p, DType::FP32, {2 * kHeads, kTokens}), beta48(p, DType::FP32, {kSteps, 2 * kHeads, kTokens});
    int failures = 0;
    failures += expect_refusal("gdp_gating: one beta a head", [&] { ops::gdp_gating(gdn_gating, g, beta, nullptr); });
    failures += expect_refusal("gdp_gating: 48 heads", [&] { ops::gdp_gating(gating48, g48, beta48, nullptr); });
    failures += expect_refusal("gdp_gating: g over its rows", [&] {
        Tensor over(rows_buffer.p, DType::FP32, {kHeads, kTokens});
        ops::gdp_gating(gating, over, beta, nullptr);
    });
    failures += expect_refusal("gdp_gating: rows at a stride under their count", [&] {
        Tensor packed = rows.view({kHeads, 4 * kTokens}).slice(1, 0, kTokens); // decay rows only: no room for betas
        const ops::GdpGating short_stride{packed, logits, parameters, parameters};
        ops::gdp_gating(short_stride, g, beta, nullptr);
    });
    failures += expect_refusal("batch update: one beta a head", [&] {
        Tensor states(p, DType::FP32, {kKey, kValue, kHeads, 1});
        Tensor one(p, DType::I32, {1});
        Tensor q1(p, DType::BF16, {kKey, kHeads, 1, 1}), k1(p, DType::BF16, {kSteps * kKey, kHeads, 1, 1});
        Tensor v1(p, DType::BF16, {kSteps * kValue, kHeads, 1, 1}), o1(p, DType::BF16, {kValue, kHeads, 1, 1});
        Tensor d1 = rows.slice(0, 0, kHeads).slice(1, 0, 1), b1 = rows.slice(0, kHeads, kHeads).slice(1, 0, 1);
        const ops::GdpGating gdn1{d1, b1, parameters, parameters};
        ops::gated_delta_product_batch_update(q1, k1, v1, gdn1, kScale, states, one, one, o1, nullptr);
    });
    failures += expect_refusal("one key a token", [&] {
        ops::gated_delta_product(q, gdn_k, v, g, beta, kScale, state, state, out, nullptr);
    });
    failures += expect_refusal("128-wide values", [&] {
        ops::gated_delta_product(q, k, wide_v, g, beta, kScale, state, state, out, nullptr);
    });
    failures += expect_refusal("square state", [&] {
        ops::gated_delta_product(q, k, v, g, beta, kScale, square, square, out, nullptr);
    });
    failures += expect_refusal("scale 1/sqrt(64)", [&] {
        ops::gated_delta_product(q, k, v, g, beta, 0.125f, state, state, out, nullptr);
    });
    failures += expect_refusal("batch update over two tokens", [&] {
        Tensor states(p, DType::FP32, {kKey, kValue, kHeads, 1});
        Tensor one(p, DType::I32, {1});
        ops::gated_delta_product_batch_update(q, k, v, gating, kScale, states, one, one, out, nullptr);
    });
    failures += expect_refusal("batch of nine", [&] {
        Tensor states(p, DType::FP32, {kKey, kValue, kHeads, 1});
        ops::gated_delta_product_batch_update(q9, k, v, gating, kScale, states, slots, slots, out, nullptr);
    });
    return failures;
}

// ------------------------------------------------------------------------------------------------ replay forms

constexpr std::size_t kKeyRow   = static_cast<std::size_t>(kSteps) * kKey * kHeads;   // a column's key record
constexpr std::size_t kValueRow = static_cast<std::size_t>(kSteps) * kValue * kHeads; // its value record
constexpr std::size_t kGateRow  = static_cast<std::size_t>(1 + kSteps) * kHeads;      // its gate record
constexpr std::size_t kOutRow   = static_cast<std::size_t>(kValue) * kHeads;          // its output
constexpr std::size_t kHeadSlot = static_cast<std::size_t>(kKey) * kValue * kHeads;   // a slot's state

// Columns `columns` of `in` (in that order) as inputs of their own.
Inputs gather(const Inputs& in, const std::vector<int>& columns) {
    Inputs out;
    out.columns = static_cast<int>(columns.size());
    out.a_log   = in.a_log;
    out.dt_bias = in.dt_bias;
    const auto copy = [](const std::vector<float>& from, std::vector<float>& to, std::size_t row, int c) {
        to.insert(to.end(), from.begin() + static_cast<std::ptrdiff_t>(row * c),
                  from.begin() + static_cast<std::ptrdiff_t>(row * (c + 1)));
    };
    for (const int c : columns) {
        copy(in.q, out.q, static_cast<std::size_t>(kKey) * kHeads, c);
        copy(in.k, out.k, kKeyRow, c);
        copy(in.v, out.v, kValueRow, c);
        copy(in.gating, out.gating, kGatingRows, c);
    }
    return out;
}

// The direct form over all columns of `in` from `state` (one slot's [128,64,H]): out bits [64,H,C] and the final state.
struct DirectResult {
    std::vector<std::uint16_t> out;
    std::vector<std::uint32_t> state;
};

DirectResult direct(const Inputs& in, const std::vector<float>& state) {
    const Device device(in);
    DeviceBuffer s = to_device_f32(state);
    DeviceBuffer o(kOutRow * in.columns * 2);
    run_direct(device, 0, in.columns, s.p, s.p, o.p);
    cuda_synchronize();
    return {from_device<std::uint16_t>(o, kOutRow * in.columns), from_device<std::uint32_t>(s, state.size())};
}

std::vector<float> slot_of(const std::vector<float>& pool, int slot) {
    return {pool.begin() + static_cast<std::ptrdiff_t>(slot * kHeadSlot),
            pool.begin() + static_cast<std::ptrdiff_t>((slot + 1) * kHeadSlot)};
}

template <class T>
std::vector<T> part(const std::vector<T>& data, std::size_t row, std::size_t first, std::size_t count) {
    return {data.begin() + static_cast<std::ptrdiff_t>(row * first),
            data.begin() + static_cast<std::ptrdiff_t>(row * (first + count))};
}

// A record call's outputs, each set to 0xFF bytes first: out [64,H,W,B], key [384,H,W,B], value [192,H,W,B], gate
// [4,H,W,B]; the tensors may be a layer of GdnReplayRecords instead.
struct RecordOutputs {
    DeviceBuffer out, key, value, gate;
    RecordOutputs(int width, int rows)
        : out(kOutRow * width * rows * 2), key(kKeyRow * width * rows * 2), value(kValueRow * width * rows * 2),
          gate(kGateRow * width * rows * 4) {
        for (DeviceBuffer* b : {&out, &key, &value, &gate}) { b->fill(0xff); }
    }
};

// One record call over device inputs of W B columns: q, k, v contiguous [.., H, W, B], the gating rows as the
// projection's row slices; `valid` and `trees` may be null.
void run_record(const Device& device, int width, int rows, Tensor& pool, const DeviceBuffer* valid,
                const DeviceBuffer& initial, const DeviceBuffer* trees, Tensor& key, Tensor& value, Tensor& gate,
                Tensor& out) {
    Tensor q(device.q.p, DType::BF16, {kKey, kHeads, width, rows});
    Tensor k(device.k.p, DType::BF16, {kSteps * kKey, kHeads, width, rows});
    Tensor v(device.v.p, DType::BF16, {kSteps * kValue, kHeads, width, rows});
    const Device::Views gates(device, 0, width * rows, false);
    Tensor valid_t = valid ? Tensor(valid->p, DType::I32, {rows}) : Tensor{};
    Tensor initial_t(initial.p, DType::I32, {rows});
    if (trees != nullptr) {
        Tensor tree_t(trees->p, DType::I32, {ops::kSpeculativeTreeRowWords, rows});
        ops::gated_delta_product_replay_record(q, k, v, gates.gating(), kScale, pool, valid_t, initial_t, tree_t, key,
                                               value, gate, out, nullptr);
    } else {
        ops::gated_delta_product_replay_record(q, k, v, gates.gating(), kScale, pool, valid_t, initial_t, key, value,
                                               gate, out, nullptr);
    }
}

// A live column's records hold its inputs' bits: keys and values as given, gates as gdp_gating's.
int compare_records(const std::string& label, const Device& device, int columns, int column,
                    const std::vector<std::uint16_t>& key, const std::vector<std::uint16_t>& value,
                    const std::vector<std::uint32_t>& gate) {
    const auto k = from_device<std::uint16_t>(device.k, kKeyRow * columns);
    const auto v = from_device<std::uint16_t>(device.v, kValueRow * columns);
    const auto g = from_device<std::uint32_t>(device.g, static_cast<std::size_t>(kHeads) * columns);
    const auto b = from_device<std::uint32_t>(device.beta, static_cast<std::size_t>(kSteps) * kHeads * columns);
    std::vector<std::uint32_t> want_gate;
    for (int h = 0; h < kHeads; ++h) {
        want_gate.push_back(g[static_cast<std::size_t>(column) * kHeads + h]);
        for (int j = 0; j < kSteps; ++j) {
            want_gate.push_back(b[(static_cast<std::size_t>(column) * kHeads + h) * kSteps + j]);
        }
    }
    int failures = 0;
    failures += verify_exact((label + " key record").c_str(), part(key, kKeyRow, column, 1),
                             part(k, kKeyRow, column, 1));
    failures += verify_exact((label + " value record").c_str(), part(value, kValueRow, column, 1),
                             part(v, kValueRow, column, 1));
    failures += verify_exact((label + " gate record").c_str(), part(gate, kGateRow, column, 1), want_gate);
    return failures;
}

// The chain record over B rows of W columns from a pool of 6 slots: each row's valid columns (every column with
// `valid` empty; a count above W is W) give the direct form's bits from the row's initial slot, out from its count
// on is zero, its records hold its inputs, the pool is unchanged, and the outputs meet the oracle.
int check_record(int width, const std::vector<int>& valid, int rows, std::uint32_t seed) {
    constexpr int kSlots = 6;
    std::string label = "record W=" + std::to_string(width) + " B=" + std::to_string(rows) + " valid";
    for (const int v : valid) { label += " " + std::to_string(v); }
    const Inputs in = make_inputs(width * rows, Pattern::Ordinary, seed);
    const std::vector<float> pool = make_state(kHeads * kSlots, Pattern::Ordinary, seed + 1);
    std::vector<int> initial;
    for (int b = 0; b < rows; ++b) { initial.push_back((5 * b + 4) % kSlots); }
    const Device device(in);
    DeviceBuffer states = to_device_f32(pool);
    Tensor pool_t(states.p, DType::FP32, {kKey, kValue, kHeads, kSlots});
    const DeviceBuffer initial_d = to_device_i32(initial);
    std::unique_ptr<DeviceBuffer> valid_d;
    if (!valid.empty()) { valid_d = std::make_unique<DeviceBuffer>(to_device_i32(valid)); }
    RecordOutputs r(width, rows);
    Tensor key(r.key.p, DType::BF16, {kSteps * kKey, kHeads, width, rows});
    Tensor value(r.value.p, DType::BF16, {kSteps * kValue, kHeads, width, rows});
    Tensor gate(r.gate.p, DType::FP32, {1 + kSteps, kHeads, width, rows});
    Tensor out(r.out.p, DType::BF16, {kValue, kHeads, width, rows});
    run_record(device, width, rows, pool_t, valid_d.get(), initial_d, nullptr, key, value, gate, out);
    cuda_synchronize();

    const std::size_t columns = static_cast<std::size_t>(width) * rows;
    const auto out_bits = from_device<std::uint16_t>(r.out, kOutRow * columns);
    const auto out_values = from_device_bf16(r.out, kOutRow * columns);
    const auto key_bits = from_device<std::uint16_t>(r.key, kKeyRow * columns);
    const auto value_bits = from_device<std::uint16_t>(r.value, kValueRow * columns);
    const auto gate_bits = from_device<std::uint32_t>(r.gate, kGateRow * columns);
    int failures = 0;
    for (int b = 0; b < rows; ++b) {
        const int count = valid.empty() ? width : std::clamp(valid[static_cast<std::size_t>(b)], 0, width);
        const std::string row = label + " row " + std::to_string(b);
        if (count > 0) {
            std::vector<int> cols;
            for (int t = 0; t < count; ++t) { cols.push_back(b * width + t); }
            const Inputs prefix = gather(in, cols);
            const std::vector<float> source = slot_of(pool, initial[static_cast<std::size_t>(b)]);
            const DirectResult want = direct(prefix, source);
            failures += verify_exact((row + " out = direct").c_str(),
                                     part(out_bits, kOutRow, static_cast<std::size_t>(b) * width, count), want.out);
            failures += compare_out(row, out_values, b * width, count, oracle(in, b * width, count, source).out);
            for (const int c : cols) {
                failures += compare_records(row + " column " + std::to_string(c), device, static_cast<int>(columns),
                                            c, key_bits, value_bits, gate_bits);
            }
        }
        failures += verify_exact((row + " idle out").c_str(),
                                 part(out_bits, kOutRow, static_cast<std::size_t>(b) * width + count, width - count),
                                 std::vector<std::uint16_t>(kOutRow * (width - count), 0));
    }
    failures += verify_exact((label + " pool unchanged").c_str(), from_device<std::uint32_t>(states, pool.size()),
                             bits(pool));
    return failures;
}

// A tree row from its parent array (test_speculative_tree.cpp's host_row): depth, children in column order, and the
// root-to-leaf paths.
ops::SpeculativeTreeRow tree_row(const std::vector<int>& parent, int main_depth, bool tree) {
    ops::SpeculativeTreeRow row{};
    const int n    = static_cast<int>(parent.size());
    row.nodes      = n;
    row.main_depth = main_depth;
    row.tree       = tree ? 1 : 0;
    std::array<int, ops::kSpeculativeTreeMaxNodes> last{};
    for (int c = 0; c < ops::kSpeculativeTreeMaxNodes; ++c) {
        row.parent[c]      = static_cast<std::int8_t>(c < n ? parent[c] : -1);
        row.first_child[c] = row.next_sibling[c] = -1;
        last[c]            = -1;
    }
    for (int c = 1; c < n; ++c) {
        const int p  = parent[c];
        row.depth[c] = static_cast<std::int8_t>(row.depth[p] + 1);
        if (last[p] < 0) {
            row.first_child[p] = static_cast<std::int8_t>(c);
        } else {
            row.next_sibling[last[p]] = static_cast<std::int8_t>(c);
            row.sibling_index[c]      = static_cast<std::int8_t>(row.sibling_index[last[p]] + 1);
        }
        last[p] = c;
    }
    std::uint32_t covered = 0;
    for (int c = 0; c < n; ++c) {
        if (row.first_child[c] >= 0) { continue; }
        const int path   = row.paths++;
        const int length = row.depth[c] + 1;
        int owned_from   = 0;
        for (int at = c, i = length - 1; at >= 0; at = parent[at], --i) {
            row.path_columns[path][i] = static_cast<std::int8_t>(at);
            if (owned_from == 0 && ((covered >> at) & 1U) != 0U) { owned_from = i + 1; }
        }
        for (int at = c; at >= 0; at = parent[at]) { covered |= 1U << at; }
        row.path_length[path] = static_cast<std::int8_t>(length);
        row.owned_from[path]  = static_cast<std::int8_t>(owned_from);
    }
    return row;
}

std::vector<int> chain(int columns) {
    std::vector<int> parent;
    for (int c = 0; c < columns; ++c) { parent.push_back(c - 1); }
    return parent;
}

// The tree record over rows whose walks nest (test_speculative_tree.cpp's GDN rows): a two-level side branch with a
// four-child root, a three-level nesting beyond the walk's two state slots (its innermost branch state rebuilt from
// the initial state), a chain row (tree 0) and a 16-column tree with two nested side branches. Every path's columns
// give the direct form's bits along the path from the row's initial slot, the records hold the inputs, idle columns are
// zero and the pool is unchanged.
int check_tree_record(std::uint32_t seed) {
    constexpr int kSlots = 6, kWidth = 16;
    const std::vector<ops::SpeculativeTreeRow> trees{
        tree_row({-1, 0, 1, 2, 3, 0, 0, 0, 2, 8, 8}, 4, true), tree_row({-1, 0, 1, 2, 3, 1, 5, 5, 7, 7}, 4, true),
        tree_row(chain(3), 4, false), tree_row({-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 8, 10, 10, 12, 5, 14}, 7, true)};
    const int rows = static_cast<int>(trees.size());
    const Inputs in = make_inputs(kWidth * rows, Pattern::Ordinary, seed);
    const std::vector<float> pool = make_state(kHeads * kSlots, Pattern::Ordinary, seed + 1);
    const std::vector<int> initial{3, 0, 5, 1};
    std::vector<int> valid;
    for (const auto& t : trees) { valid.push_back(t.nodes); }
    const Device device(in);
    DeviceBuffer states = to_device_f32(pool);
    Tensor pool_t(states.p, DType::FP32, {kKey, kValue, kHeads, kSlots});
    const DeviceBuffer initial_d = to_device_i32(initial), valid_d = to_device_i32(valid);
    const DeviceBuffer trees_d   = to_device(trees);
    RecordOutputs r(kWidth, rows);
    Tensor key(r.key.p, DType::BF16, {kSteps * kKey, kHeads, kWidth, rows});
    Tensor value(r.value.p, DType::BF16, {kSteps * kValue, kHeads, kWidth, rows});
    Tensor gate(r.gate.p, DType::FP32, {1 + kSteps, kHeads, kWidth, rows});
    Tensor out(r.out.p, DType::BF16, {kValue, kHeads, kWidth, rows});
    run_record(device, kWidth, rows, pool_t, &valid_d, initial_d, &trees_d, key, value, gate, out);
    cuda_synchronize();

    const std::size_t columns = static_cast<std::size_t>(kWidth) * rows;
    const auto out_bits   = from_device<std::uint16_t>(r.out, kOutRow * columns);
    const auto key_bits   = from_device<std::uint16_t>(r.key, kKeyRow * columns);
    const auto value_bits = from_device<std::uint16_t>(r.value, kValueRow * columns);
    const auto gate_bits  = from_device<std::uint32_t>(r.gate, kGateRow * columns);
    int failures = 0;
    for (int b = 0; b < rows; ++b) {
        const ops::SpeculativeTreeRow& t = trees[static_cast<std::size_t>(b)];
        const std::string row = "tree record row " + std::to_string(b);
        const std::vector<float> source = slot_of(pool, initial[static_cast<std::size_t>(b)]);
        for (int p = 0; p < t.paths; ++p) {
            std::vector<int> cols;
            for (int i = 0; i < t.path_length[p]; ++i) { cols.push_back(b * kWidth + t.path_columns[p][i]); }
            const DirectResult want = direct(gather(in, cols), source);
            for (std::size_t i = 0; i < cols.size(); ++i) {
                failures += verify_exact((row + " path " + std::to_string(p) + " column " + std::to_string(cols[i]))
                                             .c_str(),
                                         part(out_bits, kOutRow, static_cast<std::size_t>(cols[i]), 1),
                                         part(want.out, kOutRow, i, 1));
            }
        }
        for (int c = 0; c < t.nodes; ++c) {
            failures += compare_records(row + " column " + std::to_string(c), device, static_cast<int>(columns),
                                        b * kWidth + c, key_bits, value_bits, gate_bits);
        }
        failures += verify_exact((row + " idle out").c_str(),
                                 part(out_bits, kOutRow, static_cast<std::size_t>(b) * kWidth + t.nodes,
                                      kWidth - t.nodes),
                                 std::vector<std::uint16_t>(kOutRow * (kWidth - t.nodes), 0));
    }
    failures += verify_exact("tree record pool unchanged", from_device<std::uint32_t>(states, pool.size()), bits(pool));
    return failures;
}

// gdn_replay_fold over Mistral 5's 32 GDP layers: each layer's records from its own inputs (the chain record from the
// rows' source slots) and random convolution records; rows moving all W columns (0 -> 4), one in place (1), none
// (2 -> 5, a no-op) and two in place (3). Each destination's state equals the direct form's after the committed
// columns, bit for bit, its convolution history tail_3(source history || committed conv records), every other slot of
// every layer is unchanged; and the device-row form gives execute()'s bits.
int check_fold(std::uint32_t seed) {
    constexpr int kLayers = 32, kSlots = 6, kWidth = 6, kRows = 4, kChannels = 16896;
    const std::vector<ops::GdnReplayFoldRow> fold_rows{{0, 4, kWidth}, {1, 1, 1}, {2, 5, 0}, {3, 3, 2}};
    LayoutBuilder record_builder;
    const GdnReplayRecordLayout record_layout =
        plan_gdn_replay_records(record_builder, {.layers          = kLayers,
                                                 .record_capacity = kRows + 1, // a row more than the fold uses
                                                 .width           = kWidth,
                                                 .conv_channels   = kChannels,
                                                 .qk_heads        = kHeads,
                                                 .value_heads     = kHeads,
                                                 .key_dim         = kKey,
                                                 .value_dim       = kValue,
                                                 .steps           = kSteps});
    DeviceBuffer record_storage(record_builder.finish(256));
    record_storage.fill(0xff);
    GdnReplayRecords records({record_storage.p, record_storage.bytes}, record_layout);
    LayoutBuilder state_builder;
    const LinearAttentionStatePoolLayout state_layout = plan_linear_attention_state_pool(
        state_builder, {.layers         = static_cast<std::uint32_t>(kLayers),
                        .conv_channels  = kChannels,
                        .conv_width     = 3,
                        .value_heads    = kHeads,
                        .value_head_dim = kValue,
                        .key_head_dim   = kKey,
                        .slot_count     = kSlots,
                        .conv_dtype     = DType::BF16});
    DeviceBuffer state_storage(state_builder.finish(256));
    LinearAttentionStatePool state_pool({state_storage.p, state_storage.bytes}, state_layout);
    const ops::GdnReplayFoldPlan plan(records, state_pool.all_layers_view());

    // Per layer: the pool's states and histories, the inputs, and the records the chain record writes.
    std::vector<std::vector<float>> pools;
    std::vector<std::vector<std::uint16_t>> histories, conv_records;
    std::vector<Inputs> inputs;
    const DeviceBuffer initial_d = to_device_i32({0, 1, 2, 3});
    DeviceBuffer out_buffer(kOutRow * kWidth * kRows * 2); // the record's outputs, not read here
    Tensor out(out_buffer.p, DType::BF16, {kValue, kHeads, kWidth, kRows});
    std::mt19937 rng(seed);
    for (int layer = 0; layer < kLayers; ++layer) {
        pools.push_back(make_state(kHeads * kSlots, Pattern::Ordinary, seed + 100 + layer));
        std::vector<float> history(static_cast<std::size_t>(kChannels) * 3 * kSlots);
        std::vector<float> conv(static_cast<std::size_t>(kChannels) * kWidth * kRows);
        for (float& x : history) { x = uniform(rng, -2.0f, 2.0f); }
        for (float& x : conv) { x = uniform(rng, -2.0f, 2.0f); }
        DeviceBuffer h = to_device_bf16(history), cv = to_device_bf16(conv);
        histories.push_back(from_device<std::uint16_t>(h, history.size()));
        conv_records.push_back(from_device<std::uint16_t>(cv, conv.size()));
        const LinearAttentionStateLayerView view = state_pool.layer_view(static_cast<std::uint32_t>(layer));
        cuda_check(cudaMemcpy(view.recurrent.data, pools.back().data(), pools.back().size() * 4,
                              cudaMemcpyHostToDevice), "layer state");
        cuda_check(cudaMemcpy(view.conv.data, h.p, h.bytes, cudaMemcpyDeviceToDevice), "layer history");
        GdnReplayRecordLayer slice = records.layer(layer, kRows);
        cuda_check(cudaMemcpy(slice.conv.data, cv.p, cv.bytes, cudaMemcpyDeviceToDevice), "conv records");
        inputs.push_back(make_inputs(kWidth * kRows, Pattern::Ordinary, seed + 200 + layer));
        const Device device(inputs.back());
        Tensor recurrent = view.recurrent;
        run_record(device, kWidth, kRows, recurrent, nullptr, initial_d, nullptr, slice.key, slice.value, slice.gate,
                   out);
        cuda_synchronize();
    }
    const auto snapshot = from_device<std::uint8_t>(state_storage, state_storage.bytes);
    plan.execute(fold_rows, nullptr);
    cuda_synchronize();

    int failures = 0;
    for (int layer = 0; layer < kLayers; ++layer) {
        const LinearAttentionStateLayerView view = state_pool.layer_view(static_cast<std::uint32_t>(layer));
        const std::size_t l = static_cast<std::size_t>(layer);
        const auto after    = from_device<std::uint32_t>(view.recurrent.data, pools[l].size());
        const auto history  = from_device<std::uint16_t>(view.conv.data, histories[l].size());
        const std::string label = "fold layer " + std::to_string(layer);
        std::vector<bool> written(kSlots, false);
        for (std::size_t b = 0; b < fold_rows.size(); ++b) {
            const ops::GdnReplayFoldRow& row = fold_rows[b];
            if (row.commit_columns == 0) { continue; }
            written[static_cast<std::size_t>(row.destination_state_slot)] = true;
            std::vector<int> cols;
            for (int t = 0; t < row.commit_columns; ++t) { cols.push_back(static_cast<int>(b) * kWidth + t); }
            const DirectResult want = direct(gather(inputs[static_cast<std::size_t>(layer)], cols),
                                             slot_of(pools[static_cast<std::size_t>(layer)], row.source_state_slot));
            const std::string r = label + " row " + std::to_string(b);
            failures += verify_exact((r + " state = direct").c_str(),
                                     part(after, kHeadSlot, static_cast<std::size_t>(row.destination_state_slot), 1),
                                     want.state);
            // tail_3(source history || conv records 0 .. commit - 1), channel by channel.
            const auto& old = histories[static_cast<std::size_t>(layer)];
            const auto& rec = conv_records[static_cast<std::size_t>(layer)];
            std::vector<std::uint16_t> expected(static_cast<std::size_t>(kChannels) * 3);
            for (int c = 0; c < kChannels; ++c) {
                std::vector<std::uint16_t> run;
                for (int i = 0; i < 3; ++i) {
                    run.push_back(old[(static_cast<std::size_t>(row.source_state_slot) * 3 + i) * kChannels + c]);
                }
                for (int t = 0; t < row.commit_columns; ++t) {
                    run.push_back(rec[(b * kWidth + t) * static_cast<std::size_t>(kChannels) + c]);
                }
                for (int i = 0; i < 3; ++i) {
                    expected[static_cast<std::size_t>(i) * kChannels + c] = run[run.size() - 3 + i];
                }
            }
            failures += verify_exact((r + " conv history").c_str(),
                                     part(history, static_cast<std::size_t>(kChannels) * 3,
                                          static_cast<std::size_t>(row.destination_state_slot), 1),
                                     expected);
        }
        for (int slot = 0; slot < kSlots; ++slot) {
            if (written[static_cast<std::size_t>(slot)]) { continue; }
            failures += verify_exact((label + " slot " + std::to_string(slot) + " state unchanged").c_str(),
                                     part(after, kHeadSlot, static_cast<std::size_t>(slot), 1),
                                     part(bits(pools[static_cast<std::size_t>(layer)]), kHeadSlot,
                                          static_cast<std::size_t>(slot), 1));
            failures += verify_exact((label + " slot " + std::to_string(slot) + " history unchanged").c_str(),
                                     part(history, static_cast<std::size_t>(kChannels) * 3,
                                          static_cast<std::size_t>(slot), 1),
                                     part(histories[static_cast<std::size_t>(layer)],
                                          static_cast<std::size_t>(kChannels) * 3, static_cast<std::size_t>(slot), 1));
        }
    }

    // The device-row form: rows read on the device (in place), the same bits as execute().
    const std::vector<ops::GdnReplayFoldRow> in_place{{0, 0, 3}, {2, 2, kWidth}};
    const auto reset = [&] { state_storage.copy_from_host(snapshot.data(), snapshot.size()); };
    reset();
    plan.execute(in_place, nullptr);
    cuda_synchronize();
    const auto host_rows = from_device<std::uint8_t>(state_storage, state_storage.bytes);
    reset();
    const DeviceBuffer slots_d = to_device_i32({0, 2}), commits_d = to_device_i32({3, kWidth});
    plan.execute_device(Tensor(slots_d.p, DType::I32, {2}), Tensor(commits_d.p, DType::I32, {2}), 2, nullptr);
    cuda_synchronize();
    failures += verify_exact("fold device rows = execute",
                             from_device<std::uint8_t>(state_storage, state_storage.bytes), host_rows);
    if (host_rows == snapshot) {
        std::cerr << "fold device rows: nothing changed\n";
        ++failures;
    }
    return failures;
}

int check_replay_refusals() {
    constexpr int kWidth = 4;
    DeviceBuffer buffer(std::size_t{1} << 23), records(std::size_t{1} << 22), rows_buffer(std::size_t{1} << 16);
    void* p = buffer.p;
    Tensor q(p, DType::BF16, {kKey, kHeads, kWidth, 1}), k(p, DType::BF16, {kSteps * kKey, kHeads, kWidth, 1});
    Tensor v(p, DType::BF16, {kSteps * kValue, kHeads, kWidth, 1});
    Tensor states(p, DType::FP32, {kKey, kValue, kHeads, 2}), slots(p, DType::I32, {1});
    char* r = static_cast<char*>(records.p);
    Tensor key(r, DType::BF16, {kSteps * kKey, kHeads, kWidth, 1});
    Tensor value(r + (1 << 20), DType::BF16, {kSteps * kValue, kHeads, kWidth, 1});
    Tensor gate(r + (2 << 20), DType::FP32, {1 + kSteps, kHeads, kWidth, 1});
    Tensor out(r + (3 << 20), DType::BF16, {kValue, kHeads, kWidth, 1});
    Tensor gate2(r + (2 << 20), DType::FP32, {2, kHeads, kWidth, 1}); // GDN's {g, beta}
    Tensor rows(rows_buffer.p, DType::BF16, {kGatingRows, kWidth}), parameters(rows_buffer.p, DType::FP32, {kHeads});
    Tensor decay = rows.slice(0, 0, kHeads), logits = rows.slice(0, kHeads, kSteps * kHeads);
    const ops::GdpGating gating{decay, logits, parameters, parameters};
    Tensor none{};
    int failures = 0;
    failures += expect_refusal("record: GDN's gate record", [&] {
        ops::gated_delta_product_replay_record(q, k, v, gating, kScale, states, none, slots, key, value, gate2, out,
                                               nullptr);
    });
    failures += expect_refusal("record: out over the key record", [&] {
        Tensor over(r, DType::BF16, {kValue, kHeads, kWidth, 1});
        ops::gated_delta_product_replay_record(q, k, v, gating, kScale, states, none, slots, key, value, gate, over,
                                               nullptr);
    });
    failures += expect_refusal("record: a record over the inputs", [&] {
        Tensor over(p, DType::BF16, {kSteps * kKey, kHeads, kWidth, 1});
        ops::gated_delta_product_replay_record(q, k, v, gating, kScale, states, none, slots, over, value, gate, out,
                                               nullptr);
    });
    failures += expect_refusal("record: one column", [&] {
        Tensor q1(p, DType::BF16, {kKey, kHeads, 1, 1});
        ops::gated_delta_product_replay_record(q1, k, v, gating, kScale, states, none, slots, key, value, gate, out,
                                               nullptr);
    });
    failures += expect_refusal("tree record without valid columns", [&] {
        Tensor trees(rows_buffer.p, DType::I32, {ops::kSpeculativeTreeRowWords, 1});
        ops::gated_delta_product_replay_record(q, k, v, gating, kScale, states, none, slots, trees, key, value, gate,
                                               out, nullptr);
    });
    // The fold: GDP records over another layer count, and GDP records with a square (GDN) state pool.
    const auto fold_refusal = [&](const char* label, int layers, int value_head_dim) {
        LayoutBuilder record_builder;
        const GdnReplayRecordLayout layout = plan_gdn_replay_records(
            record_builder, {.layers = layers, .record_capacity = 1, .width = 2, .conv_channels = 16896,
                             .qk_heads = kHeads, .value_heads = kHeads, .key_dim = kKey, .value_dim = kValue,
                             .steps = kSteps});
        DeviceBuffer record_storage(record_builder.finish(256));
        GdnReplayRecords fold_records({record_storage.p, record_storage.bytes}, layout);
        LayoutBuilder state_builder;
        const LinearAttentionStatePoolLayout state_layout = plan_linear_attention_state_pool(
            state_builder, {.layers = static_cast<std::uint32_t>(layers), .conv_channels = 16896, .conv_width = 3,
                            .value_heads = kHeads, .value_head_dim = value_head_dim, .key_head_dim = kKey,
                            .slot_count = 1, .conv_dtype = DType::BF16});
        DeviceBuffer state_storage(state_builder.finish(256));
        LinearAttentionStatePool pool({state_storage.p, state_storage.bytes}, state_layout);
        return expect_refusal(label, [&] { ops::GdnReplayFoldPlan plan(fold_records, pool.all_layers_view()); });
    };
    failures += fold_refusal("fold: 31 GDP layers", 31, kValue);
    failures += fold_refusal("fold: a square state", 32, kKey);
    return failures;
}

} // namespace

INFERNIX_OP_TEST(gated_delta_product) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    std::uint32_t seed = 1000;
    for (const int tokens : {1, 2, 7, 8, 9, 15, 16, 17, 64, 257}) {
        failures += check_direct(tokens, Pattern::Ordinary, false, seed++);
    }
    for (const Pattern pattern : {Pattern::StrongDecay, Pattern::WeakDecay, Pattern::UnitBeta,
                                  Pattern::NearCollinearKeys, Pattern::ZeroState, Pattern::LargeState}) {
        failures += check_direct(33, pattern, false, seed++);
    }
    failures += check_direct(19, Pattern::Ordinary, true, seed++);
    failures += check_direct(4097, Pattern::Ordinary, true, seed++);
    // Chunked: every remainder of the 16-step chunks and of the three steps in them, whole and partial last chunks.
    for (const int tokens : {32, 33, 34, 47, 48, 53, 64, 257}) {
        failures += check_direct(tokens, Pattern::Ordinary, false, seed++, ops::GdpArithmetic::Chunked);
    }
    for (const Pattern pattern : {Pattern::StrongDecay, Pattern::WeakDecay, Pattern::UnitBeta,
                                  Pattern::NearCollinearKeys, Pattern::ZeroState, Pattern::LargeState}) {
        failures += check_direct(101, pattern, false, seed++, ops::GdpArithmetic::Chunked);
    }
    failures += check_direct(4097, Pattern::Ordinary, true, seed++, ops::GdpArithmetic::Chunked);
    failures += check_direct(4096, Pattern::WeakDecay, true, seed++, ops::GdpArithmetic::Chunked);
    failures += check_chunked_cuts(seed++);
    for (const int columns : {1, 8, 257}) { failures += check_gating(columns, Pattern::Ordinary, seed++); }
    for (const Pattern pattern : {Pattern::StrongDecay, Pattern::WeakDecay, Pattern::UnitBeta}) {
        failures += check_gating(33, pattern, seed++);
    }
    failures += check_split_and_form_invariance(seed++);
    for (const int batch : {1, 3, 8}) { failures += check_batch_update(batch, Pattern::Ordinary, false, seed++); }
    failures += check_batch_update(8, Pattern::NearCollinearKeys, false, seed++);
    failures += check_batch_update(5, Pattern::Ordinary, true, seed++);
    failures += check_refusals();
    if (failures == 0) { std::cout << "gated_delta_product: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}

INFERNIX_OP_TEST(gated_delta_product_replay) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    std::uint32_t seed = 3000;
    failures += check_record(4, {4, 2, 0}, 3, seed++);
    failures += check_record(16, {}, 1, seed++);
    failures += check_record(5, {5, 4, 3, 2, 1, 8, 0, 5}, 8, seed++); // 8 > W: the row's W columns
    failures += check_record(64, {64}, 1, seed++);
    failures += check_tree_record(seed++);
    failures += check_fold(seed++);
    failures += check_replay_refusals();
    if (failures == 0) { std::cout << "gated_delta_product_replay: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
