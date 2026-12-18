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
#include "ops/op_family.h"

#include "ops/gdn_ref.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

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
                const std::vector<double>& want) {
    int failures = 0;
    for (int h = 0; h < kHeads; ++h) {
        std::vector<double> a, b;
        for (int t = 0; t < count; ++t) {
            const std::size_t from = (static_cast<std::size_t>(first + t) * kHeads + h) * kValue;
            const std::size_t to   = (static_cast<std::size_t>(t) * kHeads + h) * kValue;
            a.insert(a.end(), got.begin() + from, got.begin() + from + kValue);
            b.insert(b.end(), want.begin() + to, want.begin() + to + kValue);
        }
        failures += verify_reduction(label + " out head " + std::to_string(h), a, b, kOutCriterion);
    }
    return failures;
}

int compare_state(const std::string& label, const std::vector<double>& got, const std::vector<double>& want) {
    int failures = 0;
    constexpr std::size_t kHead = static_cast<std::size_t>(kKey) * kValue;
    for (int h = 0; h < kHeads; ++h) {
        const std::vector<double> a(got.begin() + h * kHead, got.begin() + (h + 1) * kHead);
        const std::vector<double> b(want.begin() + h * kHead, want.begin() + (h + 1) * kHead);
        failures += verify_reduction(label + " state head " + std::to_string(h), a, b, kStateCriterion);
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
void run_direct(const Device& device, int first, int count, void* state_in, void* state_out, void* out) {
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
    ops::gated_delta_product(q, k, v, g, beta, kScale, s_in, s_out, o, nullptr);
}

std::vector<double> to_double(const std::vector<float>& x) { return {x.begin(), x.end()}; }

std::vector<std::uint32_t> bits(const std::vector<float>& x) {
    std::vector<std::uint32_t> out(x.size());
    std::memcpy(out.data(), x.data(), x.size() * sizeof(float));
    return out;
}

std::size_t state_bytes(int sequences) { return static_cast<std::size_t>(kKey) * kValue * kHeads * sequences * 4; }

// The direct form over T tokens from a state, against the oracle; with `in_place` state_in is state_out.
int check_direct(int tokens, Pattern pattern, bool in_place, std::uint32_t seed) {
    const std::string label = "direct T=" + std::to_string(tokens) + " " + name(pattern) + (in_place ? " in-place" : "");
    const Inputs in = make_inputs(tokens, pattern, seed);
    const std::vector<float> state = make_state(kHeads, pattern, seed + 1);
    const Device device(in);
    DeviceBuffer state_in = to_device_f32(state);
    DeviceBuffer state_out(state_bytes(1));
    DeviceBuffer out(static_cast<std::size_t>(kValue) * kHeads * tokens * 2);
    run_direct(device, 0, tokens, state_in.p, in_place ? state_in.p : state_out.p, out.p);
    cuda_synchronize();
    const gdn_ref::Result want = oracle(in, 0, tokens, state);
    int failures = compare_out(label, from_device_bf16(out, static_cast<std::size_t>(kValue) * kHeads * tokens), 0,
                               tokens, want.out);
    failures += compare_state(label, from_device_f32(in_place ? state_in : state_out, state.size()),
                              want.final_state);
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
    for (const int count : {1, 5, 16, kTokens - 22}) {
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

} // namespace

INFERNIX_OP_TEST(gated_delta_product) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    std::uint32_t seed = 1000;
    for (const int tokens : {1, 2, 7, 64, 257}) { failures += check_direct(tokens, Pattern::Ordinary, false, seed++); }
    for (const Pattern pattern : {Pattern::StrongDecay, Pattern::WeakDecay, Pattern::UnitBeta,
                                  Pattern::NearCollinearKeys, Pattern::ZeroState, Pattern::LargeState}) {
        failures += check_direct(33, pattern, false, seed++);
    }
    failures += check_direct(19, Pattern::Ordinary, true, seed++);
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
