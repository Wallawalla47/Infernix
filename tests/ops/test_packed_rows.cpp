// The Ops that take packed rows (infernix/ops/packed_rows.h): one call whose sequences hold different numbers of columns, one
// sequence's after another's. Each sequence must get the bits of a call of it alone, through the same Op's rectangular form, which the
// Op's own test holds to its oracle: the recurrence's record and fold, the n-gram convolution and its commit, QSA's prepare, selection,
// attention and tail commit, and the sparse draft acceptance. What belongs to no sequence stays as it was. Every call runs as a captured
// graph too, replayed with the other divisions of as many columns among as many sequences: the Ops read the division on the device.

#include "core/gdn_replay_records.h"
#include "core/kv_window_rows.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_storage.h"
#include "infernix/ops/gated_delta_net.h"
#include "infernix/ops/gdn_replay.h"
#include "infernix/ops/packed_rows.h"
#include "infernix/ops/ple.h"
#include "infernix/ops/qsa.h"
#include "infernix/ops/speculative_round.h"

#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

int g_failures = 0;

void expect(bool ok, const std::string& what) {
    if (ok) { return; }
    std::cerr << what << "\n";
    ++g_failures;
}

// How a call's columns divide among its sequences.
struct Division {
    std::vector<std::int32_t> counts, first, row;

    Division(std::initializer_list<std::int32_t> columns_of) : counts(columns_of) {
        first.push_back(0);
        for (std::size_t b = 0; b < counts.size(); ++b) {
            first.push_back(first.back() + counts[b]);
            row.insert(row.end(), static_cast<std::size_t>(counts[b]), static_cast<std::int32_t>(b));
        }
    }
    [[nodiscard]] std::int32_t rows() const { return static_cast<std::int32_t>(counts.size()); }
    [[nodiscard]] std::int32_t columns() const { return first.back(); }
    [[nodiscard]] std::string name() const {
        std::string out;
        for (const std::int32_t n : counts) { out += (out.empty() ? "" : "+") + std::to_string(n); }
        return out;
    }
};

// Divisions of one number of columns among one number of sequences: the first one's call is captured, the others replay its graph.
using Family = std::vector<Division>;

const std::vector<Family>& families() {
    static const std::vector<Family> all{
        {{3, 1}, {1, 3}, {2, 2}},
        {{5, 1, 2}, {1, 6, 1}, {2, 3, 3}},
        {{15, 1}, {1, 15}, {9, 7}},
        {{7, 4, 5}, {1, 1, 14}, {4, 11, 1}},
        {{1, 4, 2, 5}, {3, 3, 3, 3}, {9, 1, 1, 1}},
        {{4, 3, 2, 1, 1, 1, 3, 1}, {1, 1, 1, 1, 1, 1, 1, 9}, {2, 2, 2, 2, 2, 2, 2, 2}},
    };
    return all;
}

// The device's words of a division.
struct DeviceDivision {
    DeviceBuffer first, row;
    ops::PackedRows view;

    explicit DeviceDivision(const Division& d)
        : first(d.first.size() * 4), row(d.row.size() * 4),
          view{.first     = Tensor(first.p, DType::I32, {d.rows() + 1}),
               .row       = Tensor(row.p, DType::I32, {d.columns()}),
               .sequences = d.rows(),
               .columns   = d.columns()} {
        set(d);
    }
    void set(const Division& d) {
        first.copy_from_host(d.first.data(), first.bytes);
        row.copy_from_host(d.row.data(), row.bytes);
    }
};

std::vector<std::uint16_t> random_bf16(std::mt19937& rng, std::size_t n, float low, float high) {
    std::uniform_real_distribution<float> value(low, high);
    std::vector<std::uint16_t> out(n);
    for (auto& x : out) { x = f32_to_bf16(value(rng)); }
    return out;
}

std::vector<float> random_fp32(std::mt19937& rng, std::size_t n, float low, float high) {
    std::uniform_real_distribution<float> value(low, high);
    std::vector<float> out(n);
    for (auto& x : out) { x = value(rng); }
    return out;
}

std::vector<std::uint8_t> bytes_of(const DeviceBuffer& d) { return from_device<std::uint8_t>(d, d.bytes); }
std::vector<std::uint8_t> bytes_of(const Tensor& t) { return from_device<std::uint8_t>(t.data, t.bytes()); }

void copy_device(void* to, const void* from, std::size_t bytes) {
    cuda_check(cudaMemcpy(to, from, bytes, cudaMemcpyDeviceToDevice), "device copy");
    cuda_synchronize(); // it returns before a device-to-device copy completes
}

// A call captured once on a stream of its own and replayed: `launch` for the first division, the graph for the others.
class Replay {
public:
    Replay() { cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream"); }
    ~Replay() {
        if (exec_ != nullptr) { (void)cudaGraphExecDestroy(exec_); }
        (void)cudaStreamDestroy(stream_);
    }
    Replay(const Replay&)            = delete;
    Replay& operator=(const Replay&) = delete;

    void capture(const std::function<void(cudaStream_t)>& launch) {
        cudaGraph_t graph = nullptr;
        cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "capture");
        launch(stream_);
        cuda_check(cudaStreamEndCapture(stream_, &graph), "end capture");
        cuda_check(cudaGraphInstantiate(&exec_, graph, nullptr, nullptr, 0), "instantiate");
        cuda_check(cudaGraphDestroy(graph), "destroy graph");
    }
    void run() {
        cuda_synchronize();
        cuda_check(cudaGraphLaunch(exec_, stream_), "graph launch");
        cuda_synchronize(stream_);
    }

private:
    cudaStream_t stream_   = nullptr;
    cudaGraphExec_t exec_  = nullptr;
};

// Runs `check(division, launch-or-replay)` over every family: each division eagerly, then as a replay of the graph captured with the
// family's first one.
void over_divisions(const Family& family, DeviceDivision& device, const std::function<void(cudaStream_t)>& launch,
                    const std::function<void(const Division&, const std::function<void()>&, const std::string&)>& check) {
    for (const Division& d : family) {
        device.set(d);
        check(d, [&] { launch(nullptr); cuda_synchronize(); }, d.name() + " eager");
    }
    device.set(family.front());
    Replay graph;
    graph.capture(launch);
    for (const Division& d : family) {
        device.set(d);
        check(d, [&] { graph.run(); }, d.name() + " graph");
    }
}

// ------------------------------------------------------------------------------------- the recurrence

constexpr std::int32_t kDim = 128, kKeyHeads = 16;

// gated_delta_net_replay_record_conv: records, outputs and normalized heads. A sequence of one column has no call of its own (the
// rectangle starts at two), so it runs with the column behind it: the recurrence is causal.
void test_record(const Family& family, std::int32_t value_heads, bool fp16_state, bool a_direct, std::uint32_t seed) {
    const std::int32_t rows = family.front().rows(), S = family.front().columns(), slots = rows + 1;
    const std::int32_t channels = kDim * (2 * kKeyHeads + value_heads), given = S + 1;
    std::mt19937 rng(seed);
    DeviceBuffer qkv     = to_device(random_bf16(rng, static_cast<std::size_t>(channels) * given, -3.0F, 3.0F));
    DeviceBuffer weight  = to_device(random_bf16(rng, static_cast<std::size_t>(channels) * 4, -0.9F, 0.9F));
    DeviceBuffer history = to_device(random_bf16(rng, static_cast<std::size_t>(channels) * 3 * slots, -2.0F, 2.0F));
    DeviceBuffer control = to_device(random_bf16(rng, static_cast<std::size_t>(2 * value_heads) * given, -4.0F, 4.0F));
    DeviceBuffer a_log   = to_device(random_fp32(rng, static_cast<std::size_t>(value_heads), a_direct ? -6.0F : -1.5F, a_direct ? -0.05F : 1.5F));
    DeviceBuffer bias    = to_device(random_fp32(rng, static_cast<std::size_t>(value_heads), -1.0F, 1.0F));
    const std::vector<float> state_values =
        random_fp32(rng, static_cast<std::size_t>(kDim) * kDim * value_heads * slots, -0.05F, 0.05F);
    DeviceBuffer state = fp16_state ? to_device(fp16_saturated_bits(state_values)) : to_device(state_values);
    DeviceBuffer norm_weight = to_device(random_bf16(rng, kDim, 0.2F, 1.8F));
    DeviceBuffer gate        = to_device(random_bf16(rng, static_cast<std::size_t>(kDim) * value_heads * given, -6.0F, 6.0F));
    std::vector<std::int32_t> slot_of(static_cast<std::size_t>(rows));
    for (std::int32_t b = 0; b < rows; ++b) { slot_of[static_cast<std::size_t>(b)] = (b * 3 + 1) % slots; }
    if (slots % 3 == 0) { std::iota(slot_of.begin(), slot_of.end(), 1); } // 3 b + 1 would repeat
    DeviceBuffer slot_words = to_device(slot_of);
    DeviceBuffer arrivals(static_cast<std::size_t>(value_heads) * rows * 4);
    arrivals.fill(0);

    const float scale = 1.0F / std::sqrt(static_cast<float>(kDim));
    const Tensor t_qkv(qkv.p, DType::BF16, {channels, given}), t_control(control.p, DType::BF16, {2 * value_heads, given});
    const Tensor t_gate(gate.p, DType::BF16, {kDim, value_heads, given});
    const Tensor t_state(state.p, fp16_state ? DType::FP16 : DType::FP32, {kDim, kDim, value_heads, slots});
    struct Outputs {
        DeviceBuffer out, key, value, gate, normed;
        Outputs(std::int32_t heads, std::int32_t columns)
            : out(2ULL * kDim * heads * columns), key(2ULL * kDim * kKeyHeads * columns), value(2ULL * kDim * heads * columns),
              gate(8ULL * heads * columns), normed(2ULL * kDim * heads * columns) {}
        [[nodiscard]] std::vector<DeviceBuffer*> all() { return {&out, &key, &value, &gate, &normed}; }
    };
    Outputs got(value_heads, S), want(value_heads, S);
    // One call over columns [first, first + width), as `rows_of` sequences of one rectangle or as a packed call.
    const auto call = [&](Outputs& o, std::int32_t first, std::int32_t width, const Tensor& initial, const ops::PackedRows* packed,
                          cudaStream_t stream) {
        Tensor out(o.out.p, DType::BF16, {kDim, value_heads, width, 1}), key(o.key.p, DType::BF16, {kDim, kKeyHeads, width, 1});
        Tensor value(o.value.p, DType::BF16, {kDim, value_heads, width, 1}), gates(o.gate.p, DType::FP32, {2, value_heads, width, 1});
        const std::int32_t sequences = packed != nullptr ? packed->sequences : 1;
        const ops::GdnHeadNorm norm{Tensor(norm_weight.p, DType::BF16, {kDim}), t_gate.slice(2, first, width).view({kDim, value_heads * width}),
                                    Tensor(o.normed.p, DType::BF16, {kDim, value_heads * width}),
                                    Tensor(arrivals.p, DType::I32, {value_heads, sequences}),
                                    a_direct ? ops::RmsGate::Sigmoid : ops::RmsGate::Silu, 1e-6F};
        const Tensor ab = t_control.slice(1, first, width);
        ops::gated_delta_net_replay_record_conv(
            t_qkv.slice(1, first, width).view({channels, width, 1}), Tensor(weight.p, DType::BF16, {channels, 4}),
            Tensor(history.p, DType::BF16, {channels, 3, slots}), ab.slice(0, 0, value_heads), ab.slice(0, value_heads, value_heads),
            Tensor(a_log.p, DType::FP32, {value_heads}), Tensor(bias.p, DType::FP32, {value_heads}), a_direct, scale, t_state, initial, key,
            value, gates, out, stream, &norm, packed);
    };
    DeviceDivision device(family.front());
    const std::string label = "record Hv=" + std::to_string(value_heads) + (fp16_state ? " fp16" : "") + (a_direct ? " a-direct " : " ");
    over_divisions(family, device,
                   [&](cudaStream_t stream) { call(got, 0, S, Tensor(slot_words.p, DType::I32, {rows}), &device.view, stream); },
                   [&](const Division& d, const std::function<void()>& run, const std::string& name) {
                       for (std::int32_t b = 0; b < rows; ++b) {
                           const std::int32_t n = d.counts[static_cast<std::size_t>(b)], width = std::max(n, 2);
                           const std::int32_t first = d.first[static_cast<std::size_t>(b)];
                           Outputs alone(value_heads, width);
                           call(alone, first, width, Tensor(slot_words.p, DType::I32, {rows}).slice(0, b, 1), nullptr, nullptr);
                           cuda_synchronize();
                           const auto from = alone.all(), to = want.all();
                           for (std::size_t i = 0; i < from.size(); ++i) {
                               const std::size_t column = from[i]->bytes / static_cast<std::size_t>(width);
                               copy_device(static_cast<std::byte*>(to[i]->p) + column * static_cast<std::size_t>(first), from[i]->p,
                                           column * static_cast<std::size_t>(n));
                           }
                       }
                       for (DeviceBuffer* o : got.all()) { o->fill(0xff); }
                       run();
                       const char* const names[] = {"outputs", "key records", "value records", "gate records", "normalized heads"};
                       const auto a = got.all(), b = want.all();
                       for (std::size_t i = 0; i < a.size(); ++i) {
                           expect(bytes_of(*a[i]) == bytes_of(*b[i]), label + name + ": " + names[i] + " differ from the sequences' own calls");
                       }
                       const auto left = from_device<std::int32_t>(arrivals, static_cast<std::size_t>(value_heads) * rows);
                       expect(std::all_of(left.begin(), left.end(), [](std::int32_t v) { return v == 0; }),
                              label + name + ": the arrivals are not back at zero");
                   });
}

// GdnReplayFoldPlan::execute_device over the layers of Qwen4-35B-A3B: every state slot, the untouched one too.
void test_fold(const Family& family, std::uint32_t seed) {
    constexpr std::int32_t kLayers = 30, kValueHeads = 32, kChannels = 8192;
    const std::int32_t rows = family.front().rows(), S = family.front().columns(), slots = rows + 1;
    const auto plan_records = [&](std::int32_t width) {
        LayoutBuilder builder;
        const GdnReplayRecordLayout layout =
            plan_gdn_replay_records(builder, {.layers = kLayers, .record_capacity = 1, .width = width, .conv_channels = kChannels,
                                              .qk_heads = kKeyHeads, .value_heads = kValueHeads, .key_dim = kDim, .value_dim = kDim});
        return std::pair{layout, builder.finish(256)};
    };
    const auto [layout, bytes] = plan_records(S);
    DeviceBuffer storage(bytes);
    storage.fill(0xff);
    const GdnReplayRecords records({storage.p, bytes}, layout);
    std::mt19937 rng(seed);
    const auto upload = [&](const Tensor& t, const auto& values) {
        cuda_check(cudaMemcpy(t.data, values.data(), t.bytes(), cudaMemcpyHostToDevice), "upload records");
    };
    upload(records.conv, random_bf16(rng, static_cast<std::size_t>(records.conv.numel()), -2.0F, 2.0F));
    upload(records.key, random_bf16(rng, static_cast<std::size_t>(records.key.numel()), -0.1F, 0.1F));
    upload(records.value, random_bf16(rng, static_cast<std::size_t>(records.value.numel()), -0.1F, 0.1F));
    std::vector<float> gates = random_fp32(rng, static_cast<std::size_t>(records.gate.numel()), 0.05F, 0.9F);
    for (std::size_t i = 0; i < gates.size(); i += 2) { gates[i] = -gates[i]; } // {g, beta}
    upload(records.gate, gates);

    LayoutBuilder state_builder;
    const LinearAttentionStatePoolLayout state_layout = plan_linear_attention_state_pool(
        state_builder, {.layers = kLayers, .conv_channels = kChannels, .conv_width = 3, .value_heads = kValueHeads, .value_head_dim = kDim,
                        .key_head_dim = kDim, .slot_count = slots, .conv_dtype = DType::BF16});
    const std::size_t state_bytes = state_builder.finish(256);
    DeviceBuffer initial(state_bytes), got(state_bytes), want(state_bytes);
    {
        // Small values in both the recurrent (FP32) and the convolution (BF16) state.
        const std::vector<float> values = random_fp32(rng, std::size_t{1} << 20, 0.01F, 0.05F);
        for (std::size_t at = 0; at < state_bytes; at += values.size() * 4) {
            cuda_check(cudaMemcpy(static_cast<std::byte*>(initial.p) + at, values.data(), std::min(state_bytes - at, values.size() * 4),
                                  cudaMemcpyHostToDevice),
                       "upload states");
        }
    }
    LinearAttentionStatePool got_pool({got.p, state_bytes}, state_layout), want_pool({want.p, state_bytes}, state_layout);
    const ops::GdnReplayFoldPlan packed_plan(records, got_pool.all_layers_view());
    std::vector<std::int32_t> slot_of(static_cast<std::size_t>(rows));
    for (std::int32_t b = 0; b < rows; ++b) { slot_of[static_cast<std::size_t>(b)] = rows - b; } // slot 0 is nobody's
    DeviceBuffer slot_words = to_device(slot_of), count_words(static_cast<std::size_t>(rows) * 4);
    DeviceDivision device(family.front());
    std::uint32_t round = 0;
    over_divisions(
        family, device,
        [&](cudaStream_t stream) {
            packed_plan.execute_device(Tensor(slot_words.p, DType::I32, {rows}), Tensor(count_words.p, DType::I32, {rows}), rows, stream,
                                       &device.view);
        },
        [&](const Division& d, const std::function<void()>& run, const std::string& name) {
            std::vector<std::int32_t> commit(static_cast<std::size_t>(rows));
            for (std::size_t b = 0; b < commit.size(); ++b) { // none, one, all but one, all
                commit[b] = std::min<std::int32_t>(std::array{d.counts[b], 1, d.counts[b] - 1, 0}[(b + round) % 4], d.counts[b]);
            }
            ++round;
            copy_device(want.p, initial.p, state_bytes);
            for (std::int32_t b = 0; b < rows; ++b) {
                const std::int32_t n = d.counts[static_cast<std::size_t>(b)], width = std::max(n, 2);
                const auto [own_layout, own_bytes] = plan_records(width);
                DeviceBuffer own_storage(own_bytes);
                own_storage.fill(0);
                const GdnReplayRecords own({own_storage.p, own_bytes}, own_layout);
                const std::array<const Tensor*, 4> to{&own.conv, &own.key, &own.value, &own.gate};
                const std::array<const Tensor*, 4> from{&records.conv, &records.key, &records.value, &records.gate};
                for (std::size_t i = 0; i < to.size(); ++i) {
                    const std::size_t column = from[i]->bytes() / static_cast<std::size_t>(kLayers * S);
                    cuda_check(cudaMemcpy2D(to[i]->data, column * static_cast<std::size_t>(width),
                                            static_cast<const std::byte*>(from[i]->data) +
                                                column * static_cast<std::size_t>(d.first[static_cast<std::size_t>(b)]),
                                            column * static_cast<std::size_t>(S), column * static_cast<std::size_t>(n), kLayers,
                                            cudaMemcpyDeviceToDevice),
                               "a sequence's records");
                }
                cuda_synchronize();
                const std::int32_t slot = slot_of[static_cast<std::size_t>(b)];
                const ops::GdnReplayFoldRow row{slot, slot, commit[static_cast<std::size_t>(b)]};
                ops::GdnReplayFoldPlan(own, want_pool.all_layers_view()).execute({&row, 1}, nullptr);
                cuda_synchronize();
            }
            copy_device(got.p, initial.p, state_bytes);
            count_words.copy_from_host(commit.data(), count_words.bytes);
            run();
            expect(bytes_of(got) == bytes_of(want), "fold " + name + ": the states differ from the sequences' own folds");
            // A count past the sequence's columns folds nothing.
            for (std::size_t b = 0; b < commit.size(); ++b) { commit[b] = d.counts[b] + 1; }
            copy_device(got.p, initial.p, state_bytes);
            count_words.copy_from_host(commit.data(), count_words.bytes);
            run();
            expect(bytes_of(got) == bytes_of(initial), "fold " + name + ": counts past the sequences' columns changed the state");
        });
}

// ------------------------------------------------------------------------------- the n-gram convolution

void test_ple(const Family& family, std::uint32_t seed) {
    constexpr std::int32_t kChannels = 4096, kTaps = 3, kDilation = 2, kSpan = (kTaps - 1) * kDilation;
    const std::int32_t rows = family.front().rows(), S = family.front().columns(), slots = rows + 1;
    std::mt19937 rng(seed);
    const auto columns = [&](std::int32_t n) { return static_cast<std::size_t>(kChannels) * static_cast<std::size_t>(n); };
    DeviceBuffer gated      = to_device(random_bf16(rng, columns(S), -2.0F, 2.0F));
    DeviceBuffer normalized = to_device(random_bf16(rng, columns(S), -2.0F, 2.0F));
    DeviceBuffer weight     = to_device(random_bf16(rng, columns(kTaps), -1.0F, 1.0F));
    DeviceBuffer residual   = to_device(random_bf16(rng, columns(S), -4.0F, 4.0F));
    DeviceBuffer states     = to_device(random_bf16(rng, columns(kSpan * slots), -2.0F, 2.0F));
    DeviceBuffer got(residual.bytes), want(residual.bytes), got_states(states.bytes), want_states(states.bytes);
    std::vector<std::int32_t> slot_of(static_cast<std::size_t>(rows));
    for (std::int32_t b = 0; b < rows; ++b) { slot_of[static_cast<std::size_t>(b)] = rows - b; }
    DeviceBuffer slot_words = to_device(slot_of), count_words(static_cast<std::size_t>(rows) * 4);
    const Tensor t_gated(gated.p, DType::BF16, {kChannels, S}), t_normalized(normalized.p, DType::BF16, {kChannels, S});
    const Tensor t_weight(weight.p, DType::BF16, {kChannels, kTaps}), t_slots(slot_words.p, DType::I32, {rows});
    Tensor t_states(states.p, DType::BF16, {kChannels, kSpan, slots});
    Tensor t_got(got.p, DType::BF16, {kChannels, S}), t_want(want.p, DType::BF16, {kChannels, S});
    Tensor t_got_states(got_states.p, DType::BF16, {kChannels, kSpan, slots}), t_want_states(want_states.p, DType::BF16, {kChannels, kSpan, slots});
    DeviceDivision device(family.front());
    std::uint32_t round = 0;
    over_divisions(
        family, device,
        [&](cudaStream_t stream) {
            ops::ple_conv_inject(t_gated, t_normalized, t_weight, kDilation, t_states, t_slots, Tensor{}, t_got, stream, &device.view);
            ops::ple_conv_commit(t_normalized.view({kChannels, S, 1}), Tensor(count_words.p, DType::I32, {rows}), t_got_states, t_slots,
                                 stream, &device.view);
        },
        [&](const Division& d, const std::function<void()>& run, const std::string& name) {
            std::vector<std::int32_t> commit(static_cast<std::size_t>(rows));
            for (std::size_t b = 0; b < commit.size(); ++b) {
                commit[b] = std::min<std::int32_t>(std::array{d.counts[b], 1, d.counts[b] - 1, 0}[(b + round) % 4], d.counts[b]);
            }
            ++round;
            count_words.copy_from_host(commit.data(), count_words.bytes);
            copy_device(want.p, residual.p, residual.bytes);
            copy_device(want_states.p, states.p, states.bytes);
            for (std::int32_t b = 0; b < rows; ++b) {
                const std::int32_t first = d.first[static_cast<std::size_t>(b)], n = d.counts[static_cast<std::size_t>(b)];
                Tensor own = t_want.slice(1, first, n);
                ops::ple_conv_inject(t_gated.slice(1, first, n), t_normalized.slice(1, first, n), t_weight, kDilation, t_states,
                                     t_slots.slice(0, b, 1), Tensor{}, own, nullptr);
                ops::ple_conv_commit(t_normalized.slice(1, first, n).view({kChannels, n, 1}),
                                     Tensor(count_words.p, DType::I32, {rows}).slice(0, b, 1), t_want_states, t_slots.slice(0, b, 1), nullptr);
            }
            copy_device(got.p, residual.p, residual.bytes);
            copy_device(got_states.p, states.p, states.bytes);
            run();
            expect(bytes_of(got) == bytes_of(want), "n-gram convolution " + name + ": the residuals differ from the sequences' own calls");
            expect(bytes_of(got_states) == bytes_of(want_states), "n-gram commit " + name + ": the histories differ from the sequences' own");
        });
}

// ------------------------------------------------------------------------------------------------- QSA

// Qwen4-35B-A3B's attention: 16 query heads over 2 KV heads, a 4 x 128 indexer over blocks of 4, budget 2,048. Sequences stand on both
// sides of the budget and at every offset in a block, so blocks begin before the call, in it, and end in it.
void test_qsa(const Family& family, KvCacheStorage storage, std::uint32_t seed) {
    constexpr std::int32_t kHeads = 16, kKv = 2, kD = 256, kDi = 128, kIndexHeads = 4, kRatio = 4, kPages = 56;
    constexpr std::int32_t kContext = kPages * kPagedKVPageSize;
    const ops::QsaGeometry geometry{.heads = kHeads, .kv_heads = kKv, .head_dim = kD, .index_heads = kIndexHeads, .index_head_dim = kDi,
                                    .rotary_dim = 64, .budget = 2048, .ratio = kRatio, .theta = 1.0e7F, .eps = 1.0e-6F};
    const std::int32_t rows = family.front().rows(), S = family.front().columns(), pages = rows * kPages;
    std::mt19937 rng(seed);
    const auto random_bytes = [&](std::size_t n) {
        std::vector<std::uint32_t> words((n + 3) / 4);
        for (auto& w : words) { w = rng(); }
        std::vector<std::uint8_t> out(n);
        std::memcpy(out.data(), words.data(), n);
        return out;
    };
    // A plane of random stored rows that decode to moderate values: INT8 and E4M3 codes with scales near 2^-6, or BF16 / FP16 values.
    const PagedKVStorageLayout layout = paged_kv_storage_layout(storage, kD);
    const auto plane_bytes = [&](const PagedKVVectorLayout& v, bool scale) {
        const std::size_t row = scale ? static_cast<std::size_t>(v.scale_leading_extent) * dtype_size(v.scale_dtype)
                                      : static_cast<std::size_t>(v.data_leading_extent) * dtype_size(v.data_dtype);
        return v.has_scale() || !scale ? row * kPagedKVPageSize * kKv * static_cast<std::size_t>(pages) : std::size_t{0};
    };
    const auto codes = [&](const PagedKVVectorLayout& v) {
        std::vector<std::uint8_t> out = random_bytes(plane_bytes(v, false));
        if (v.data_dtype == DType::FP8_E4M3FN) {
            for (auto& x : out) { x &= 0xBFU; } // below 2: no NaN code
        }
        return out;
    };
    const auto scales = [&](const PagedKVVectorLayout& v) {
        const std::size_t n = plane_bytes(v, true);
        std::vector<std::uint8_t> out(n);
        if (v.scale_dtype == DType::FP16) {
            for (std::size_t i = 0; i + 1 < n; i += 2) {
                const auto bits = static_cast<std::uint16_t>(0x2400U + (rng() & 0x3FFU)); // [2^-6, 2^-5)
                std::memcpy(out.data() + i, &bits, 2);
            }
        } else {
            for (auto& x : out) { x = static_cast<std::uint8_t>(0x20U + (rng() & 0xFU)); } // small E4M3 scales
        }
        return out;
    };
    struct Cache {
        DeviceBuffer k, v, ks, vs, pooled, tails, window;
        [[nodiscard]] std::vector<DeviceBuffer*> all() { return {&k, &v, &ks, &vs, &pooled, &tails, &window}; }
    };
    const auto device_of = [](const std::vector<std::uint8_t>& h) { return h.empty() ? DeviceBuffer(16) : to_device(h); };
    const bool windowed = kv_storage_has_exact_window(storage);
    const std::vector<std::uint8_t> host[] = {codes(layout.key), codes(layout.value), scales(layout.key), scales(layout.value)};
    const std::vector<std::uint16_t> pooled_host = random_bf16(rng, static_cast<std::size_t>(kDi / kRatio) * kPagedKVPageSize * pages, -0.2F, 0.2F);
    const std::vector<std::uint16_t> tails_host  = random_bf16(rng, static_cast<std::size_t>(kDi) * (kRatio - 1) * rows, -1.0F, 1.0F);
    const std::size_t window_bytes = windowed ? kv_window_rows_bytes(kKVWindowSlots * rows, kKv) : 16;
    Cache got, want, wide;
    const auto reset = [&](Cache& c) {
        c.k = device_of(host[0]), c.v = device_of(host[1]), c.ks = device_of(host[2]), c.vs = device_of(host[3]);
        c.pooled = to_device(pooled_host), c.tails = to_device(tails_host);
        c.window = DeviceBuffer(window_bytes);
        c.window.fill(0); // no slot holds a position
    };
    reset(got), reset(want), reset(wide);
    std::vector<std::int32_t> table(static_cast<std::size_t>(pages));
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    DeviceBuffer tables = to_device(table);
    const auto kv_layer = [&](Cache& c, const Tensor& slots) {
        ops::QsaKVLayer out;
        const auto plane = [&](DeviceBuffer& b, const PagedKVVectorLayout& v, bool scale) {
            if (scale && !v.has_scale()) { return Tensor{}; }
            return Tensor(b.p, scale ? v.scale_dtype : v.data_dtype,
                          {scale ? v.scale_leading_extent : v.data_leading_extent, kPagedKVPageSize, kKv, pages});
        };
        out.kv = {.k_pages = plane(c.k, layout.key, false), .v_pages = plane(c.v, layout.value, false),
                  .k_scale_pages = plane(c.ks, layout.key, true), .v_scale_pages = plane(c.vs, layout.value, true),
                  .head_dim = kD, .num_kv_heads = kKv, .storage = storage};
        if (windowed) {
            out.kv.window       = kv_window_rows_view(c.window.p, kKVWindowSlots, kKv, rows);
            out.kv.window.slots = slots;
        }
        out.pooled_pages = Tensor(c.pooled.p, DType::BF16, {kDi / kRatio, kPagedKVPageSize, 1, pages});
        return out;
    };

    // The call's projections, and its columns' sequence, position and RoPE words, by column. The projections go on behind the call's
    // columns: a sequence's reference call as wide as the packed one starts at the sequence's first column.
    const std::int32_t given = 2 * S;
    const auto rows_of = [&](std::int32_t heads, std::int32_t dim) { return static_cast<std::size_t>(heads) * dim * given; };
    const std::vector<std::uint16_t> q_host = random_bf16(rng, rows_of(kHeads, kD), -1.0F, 1.0F), iq_host = random_bf16(rng, rows_of(kIndexHeads, kDi), -1.0F, 1.0F);
    DeviceBuffer q_in = to_device(q_host), k_in = to_device(random_bf16(rng, rows_of(kKv, kD), -1.0F, 1.0F)),
                 v_in = to_device(random_bf16(rng, rows_of(kKv, kD), -1.0F, 1.0F)), iq_in = to_device(iq_host),
                 ik_in = to_device(random_bf16(rng, rows_of(1, kDi), -1.0F, 1.0F));
    DeviceBuffer norms = to_device(random_bf16(rng, 2 * kD + 2 * kDi, -0.3F, 0.3F));
    const Tensor norm_words(norms.p, DType::BF16, {2 * kD + 2 * kDi});
    const ops::QsaPrepareNorms weights{norm_words.slice(0, 0, kD), norm_words.slice(0, kD, kD), norm_words.slice(0, 2 * kD, kDi),
                                       norm_words.slice(0, 2 * kD + kDi, kDi)};
    DeviceBuffer positions(4ULL * S), rope(12ULL * S), block_rope(12ULL * S), owner(4ULL * S), sequence_slots(4ULL * rows), counts(4ULL * rows);
    std::vector<std::int32_t> frontier(static_cast<std::size_t>(rows));
    for (std::int32_t b = 0; b < rows; ++b) { // dense and selected contexts, every offset in a block
        frontier[static_cast<std::size_t>(b)] = (b % 2 == 0 ? 2990 : 1003) + 61 * b + b % kRatio;
    }
    std::vector<std::int32_t> identity(static_cast<std::size_t>(rows));
    std::iota(identity.begin(), identity.end(), 0);
    std::reverse(identity.begin(), identity.end()); // sequence b's slot and table row
    sequence_slots.copy_from_host(identity.data(), sequence_slots.bytes);

    struct Outputs {
        DeviceBuffer q, iq, out;
        explicit Outputs(std::int32_t columns)
            : q(2ULL * kHeads * kD * columns), iq(2ULL * kIndexHeads * kDi * columns), out(2ULL * kHeads * kD * columns) {}
    };
    Outputs got_out(S), want_out(S), wide_out(S);
    DeviceBuffer workspace(ops::qsa_attention_workspace_bytes(geometry, S, kContext, storage));
    const float scale = 1.0F / 16.0F;
    // The words a call takes by column: position and RoPE axes, and each of its sequences' slot (and table row) and block start.
    struct Words { Tensor positions, slots, rope, block_rope; };
    // Prepare, attention and the tail commit of the projections' columns [first, first + n) as `batch` sequences of `width`; the
    // outputs stand from column `to` on.
    const auto call = [&](Cache& c, std::int32_t first, std::int32_t n, std::int32_t batch, std::int32_t width, Outputs& outputs, std::int32_t to,
                          const Words& words, const Tensor& commit, const Tensor& commit_slots, const ops::PackedRows* packed,
                          cudaStream_t stream) {
        const auto part = [&](const DeviceBuffer& b, std::int32_t dim, std::int32_t heads) {
            return Tensor(b.p, DType::BF16, {dim, heads, given}).slice(2, first, n);
        };
        const auto output = [&](const DeviceBuffer& b, std::int32_t dim, std::int32_t heads) {
            return Tensor(b.p, DType::BF16, {dim, heads, S}).slice(2, to, n);
        };
        const Tensor& slots   = words.slots;
        ops::QsaKVLayer layer = kv_layer(c, slots);
        const Tensor keys     = Tensor(ik_in.p, DType::BF16, {kDi, given}).slice(1, first, n);
        const ops::QsaPrepareInputs inputs{part(q_in, kD, kHeads), part(k_in, kD, kKv), part(v_in, kD, kKv), part(iq_in, kDi, kIndexHeads), keys};
        const Tensor& call_positions = words.positions;
        const ops::QsaBatch batch_view{.block_tables = Tensor(tables.p, DType::I32, {kPages, rows}), .table_rows = slots,
                                       .positions = call_positions, .tail_slots = slots, .rope_positions = words.rope,
                                       .block_start_rope = words.block_rope, .batch = batch, .width = width, .update_tails = false,
                                       .packed = packed};
        Tensor tails(c.tails.p, DType::BF16, {kDi, kRatio - 1, rows});
        Tensor q_view = output(outputs.q, kD, kHeads), iq_view = output(outputs.iq, kDi, kIndexHeads), out_view = output(outputs.out, kD, kHeads);
        ops::qsa_prepare(inputs, weights, tails, layer, batch_view, geometry, q_view, iq_view, stream, workspace.p, kContext);
        const ops::QsaAppend append{};
        ops::qsa_attention(q_view, iq_view, layer, batch_view, geometry, scale, kContext, workspace.p, workspace.bytes, out_view, stream,
                           windowed ? &append : nullptr);
        Tensor all_tails(c.tails.p, DType::BF16, {kDi, kRatio - 1, rows, 1});
        ops::qsa_commit_tails(keys.view({kDi, n, 1, 1}), call_positions, commit, all_tails, commit_slots, geometry, stream, packed);
    };
    const Tensor t_counts(counts.p, DType::I32, {rows}), t_sequence_slots(sequence_slots.p, DType::I32, {rows});
    DeviceDivision device(family.front());
    std::uint32_t round = 0;
    const std::string label = std::string("QSA storage ") + std::to_string(static_cast<int>(storage)) + " ";
    over_divisions(
        family, device,
        [&](cudaStream_t stream) {
            call(got, 0, S, S, 1, got_out, 0,
                 {Tensor(positions.p, DType::I32, {S}), Tensor(owner.p, DType::I32, {S}), Tensor(rope.p, DType::I32, {S, 3}),
                  Tensor(block_rope.p, DType::I32, {S, 3})},
                 t_counts, t_sequence_slots, &device.view, stream);
        },
        [&](const Division& d, const std::function<void()>& run, const std::string& name) {
            std::vector<std::int32_t> at(static_cast<std::size_t>(S)), axes(3ULL * S), starts(3ULL * S), owners(static_cast<std::size_t>(S)),
                commit(static_cast<std::size_t>(rows));
            for (std::int32_t b = 0; b < rows; ++b) {
                const std::int32_t p = frontier[static_cast<std::size_t>(b)];
                for (std::int32_t c = d.first[static_cast<std::size_t>(b)]; c < d.first[static_cast<std::size_t>(b) + 1]; ++c) {
                    const auto i = static_cast<std::size_t>(c);
                    at[i]        = p + c - d.first[static_cast<std::size_t>(b)];
                    owners[i]    = identity[static_cast<std::size_t>(b)];
                    for (std::size_t a = 0; a < 3; ++a) { // three axes that differ
                        axes[a * static_cast<std::size_t>(S) + i]   = at[i] + 7 * static_cast<std::int32_t>(a) * b;
                        starts[a * static_cast<std::size_t>(S) + i] = p / kRatio * kRatio + 7 * static_cast<std::int32_t>(a) * b;
                    }
                }
                commit[static_cast<std::size_t>(b)] = std::array{d.counts[static_cast<std::size_t>(b)], 1, 0}[(static_cast<std::size_t>(b) + round) % 3];
            }
            ++round;
            positions.copy_from_host(at.data(), positions.bytes);
            rope.copy_from_host(axes.data(), rope.bytes);
            block_rope.copy_from_host(starts.data(), block_rope.bytes);
            owner.copy_from_host(owners.data(), owner.bytes);
            counts.copy_from_host(commit.data(), counts.bytes);
            for (Cache* c : {&got, &want, &wide}) {
                const std::vector<std::uint8_t> parts[] = {host[0], host[1], host[2], host[3]};
                const auto buffers = c->all();
                for (std::size_t i = 0; i < 4; ++i) {
                    if (!parts[i].empty()) { buffers[i]->copy_from_host(parts[i].data(), parts[i].size()); }
                }
                c->pooled.copy_from_host(pooled_host.data(), c->pooled.bytes);
                c->tails.copy_from_host(tails_host.data(), c->tails.bytes);
                c->window.fill(0);
            }
            for (std::int32_t b = 0; b < rows; ++b) {
                const std::int32_t first = d.first[static_cast<std::size_t>(b)], n = d.counts[static_cast<std::size_t>(b)];
                // The sequence alone: its own columns, whose queries, cache rows and tails the packed call must give, and as many columns
                // as the packed call has, whose first ones give its outputs: past eight columns the order of a column's sum follows
                // the call's total, and a column sees none behind it.
                const auto alone = [&](Cache& c, std::int32_t width, Outputs& outputs, std::int32_t to) {
                    const std::int32_t p = frontier[static_cast<std::size_t>(b)];
                    std::vector<std::int32_t> own_at(static_cast<std::size_t>(width)), own_axes(3ULL * width), own_start(3);
                    std::iota(own_at.begin(), own_at.end(), p);
                    for (std::int32_t a = 0; a < 3; ++a) { // axis-major over the call's columns
                        for (std::int32_t j = 0; j < width; ++j) { own_axes[static_cast<std::size_t>(a * width + j)] = p + j + 7 * a * b; }
                        own_start[static_cast<std::size_t>(a)] = p / kRatio * kRatio + 7 * a * b;
                    }
                    DeviceBuffer own_positions = to_device(own_at), own_rope = to_device(own_axes), own_block = to_device(own_start);
                    const Tensor slot = t_sequence_slots.slice(0, b, 1);
                    call(c, first, width, 1, width, outputs, to,
                         {Tensor(own_positions.p, DType::I32, {width}), slot, Tensor(own_rope.p, DType::I32, {width, 3}),
                          Tensor(own_block.p, DType::I32, {1, 3})},
                         t_counts.slice(0, b, 1), slot, nullptr, nullptr);
                    cuda_synchronize();
                };
                alone(want, n, want_out, first);
                alone(wide, S, wide_out, 0);
                const std::size_t column = want_out.out.bytes / static_cast<std::size_t>(S);
                copy_device(static_cast<std::byte*>(want_out.out.p) + column * static_cast<std::size_t>(first), wide_out.out.p,
                            column * static_cast<std::size_t>(n));
            }
            for (DeviceBuffer* o : {&got_out.q, &got_out.iq, &got_out.out}) { o->fill(0xff); }
            run();
            expect(bytes_of(got_out.q) == bytes_of(want_out.q) && bytes_of(got_out.iq) == bytes_of(want_out.iq),
                   label + name + ": the prepared queries differ from the sequences' own");
            expect(bytes_of(got_out.out) == bytes_of(want_out.out), label + name + ": the outputs differ from the sequences' own");
            const char* const names[] = {"keys", "values", "key scales", "value scales", "pooled keys", "tails", "window"};
            const auto a = got.all(), b = want.all();
            for (std::size_t i = 0; i < a.size(); ++i) {
                expect(bytes_of(*a[i]) == bytes_of(*b[i]), label + name + ": the " + names[i] + " differ from the sequences' own");
            }
        });
}

// -------------------------------------------------------------------------------------- the acceptance

void test_acceptance(const Family& family, DType dtype, bool raw_greedy, std::uint32_t seed) {
    constexpr std::int32_t kDomain = 248077, kPhysical = 248320, kC = ops::kSparseSpeculativeCandidates;
    const std::int32_t rows = family.front().rows(), S = family.front().columns();
    const std::int32_t K = std::max(7, S - rows), W = K + 1;
    std::mt19937 rng(seed);
    const std::size_t element = dtype_size(dtype), column_bytes = element * kPhysical;
    // Logits with a few dozen likely tokens, so that drafts are taken and rejected; one column a sequence's reference call.
    std::vector<float> logits = random_fp32(rng, static_cast<std::size_t>(kPhysical) * S, -6.0F, 0.0F);
    std::vector<std::int32_t> best(static_cast<std::size_t>(S));
    for (std::int32_t c = 0; c < S; ++c) {
        float* column = logits.data() + static_cast<std::size_t>(c) * kPhysical;
        for (int i = 0; i < 24; ++i) { column[rng() % kDomain] = 8.0F + 0.25F * static_cast<float>(i); }
        best[static_cast<std::size_t>(c)] = static_cast<std::int32_t>(std::max_element(column, column + kDomain) - column);
    }
    DeviceBuffer d_logits = dtype == DType::FP32 ? to_device(logits) : to_device_bf16(logits);
    DeviceBuffer d_target = to_device(best);
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(rows));
    for (std::int32_t b = 0; b < rows; ++b) {
        ops::SamplingConfig& c = configs[static_cast<std::size_t>(b)];
        c.temperature = raw_greedy || b % 3 == 0 ? 0.0F : 0.9F;
        c.top_p       = 0.95F;
        c.seed        = 900 + static_cast<unsigned long long>(b) + seed;
        c.gumbel_max  = b % 3 == 2;
    }
    DeviceBuffer d_configs = to_device(configs);
    const std::size_t cells = static_cast<std::size_t>(K) * rows;
    DeviceBuffer drafts(4 * cells), candidates(4 * cells * kC), laws(4 * cells * kC), extents(4ULL * rows), target(4ULL * W);
    struct Outputs {
        DeviceBuffer lengths, anchors, licensed, counts, accepted;
        Outputs(std::int32_t r, std::int32_t w) : lengths(4ULL * r), anchors(4ULL * r), licensed(4ULL * r * w), counts(4ULL * r), accepted(4ULL * r) {}
        [[nodiscard]] std::vector<DeviceBuffer*> all() { return {&lengths, &anchors, &licensed, &counts, &accepted}; }
    };
    Outputs got(rows, W), want(rows, W);
    std::vector<std::int32_t> lengths(static_cast<std::size_t>(rows));
    for (std::int32_t b = 0; b < rows; ++b) { lengths[static_cast<std::size_t>(b)] = 100 + 17 * b; }
    const ops::SpeculativeAcceptExecutionEnvelope envelope{.all_rows_greedy_without_penalties = raw_greedy, .block_verification = seed % 2 == 0};
    DeviceBuffer scratch(std::max<std::size_t>(
        256, ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(kDomain, envelope, K, K, 1, rows)));
    // Rows [b, b + n) against `t` target columns.
    const auto call = [&](Outputs& o, std::int32_t b, std::int32_t n, const Tensor& t, const Tensor& l, const ops::PackedRows* packed,
                          cudaStream_t stream) {
        const auto words = [&](DeviceBuffer& w, std::int32_t each) {
            return Tensor(static_cast<std::int32_t*>(w.p) + static_cast<std::size_t>(b) * each, DType::I32, {n});
        };
        Tensor o_lengths = words(o.lengths, 1), o_anchors = words(o.anchors, 1), o_counts = words(o.counts, 1), o_accepted = words(o.accepted, 1);
        Tensor licensed(static_cast<std::int32_t*>(o.licensed.p) + static_cast<std::size_t>(b) * W, DType::I32, {W, n});
        const std::size_t at = static_cast<std::size_t>(b) * K;
        WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
        ops::speculative_accept_sparse_drafts(
            t, l, Tensor(static_cast<std::int32_t*>(drafts.p) + at, DType::I32, {K, n}),
            Tensor(static_cast<std::int32_t*>(candidates.p) + at * kC, DType::I32, {kC, K, n}),
            Tensor(static_cast<float*>(laws.p) + at * kC, DType::FP32, {kC, K, n}), words(extents, 1), o_lengths, o_anchors, licensed, o_counts,
            o_accepted, kDomain, static_cast<const ops::SamplingConfig*>(d_configs.p) + b, envelope, workspace, stream, packed);
    };
    const Tensor t_logits(d_logits.p, dtype, {kPhysical, S}), t_target(d_target.p, DType::I32, {S});
    DeviceDivision device(family.front());
    DeviceBuffer own_logits(column_bytes * static_cast<std::size_t>(W));
    std::int64_t taken = 0, offered = 0;
    const std::string label = std::string("acceptance ") + (dtype == DType::FP32 ? "FP32 " : "BF16 ") + (raw_greedy ? "raw greedy " : "");
    over_divisions(
        family, device, [&](cudaStream_t stream) { call(got, 0, rows, t_target, t_logits, &device.view, stream); },
        [&](const Division& d, const std::function<void()>& run, const std::string& name) {
            // Each draft its column's most likely token three times in four, else another candidate; its law gives it 0.6.
            std::vector<std::int32_t> h_drafts(cells), h_candidates(cells * kC), h_extents(static_cast<std::size_t>(rows));
            std::vector<float> h_laws(cells * kC, 0.0F);
            for (std::int32_t b = 0; b < rows; ++b) {
                const std::int32_t n = d.counts[static_cast<std::size_t>(b)] - 1;
                h_extents[static_cast<std::size_t>(b)] = std::max(0, n - (b % 2)); // a column of padding in every other
                for (std::int32_t j = 0; j < K; ++j) {
                    const std::size_t cell = static_cast<std::size_t>(b) * K + j;
                    const std::int32_t likely = j < n ? best[static_cast<std::size_t>(d.first[static_cast<std::size_t>(b)] + j)] : 11;
                    h_drafts[cell] = rng() % 4 != 0 ? likely : (likely + 5) % kDomain;
                    for (std::int32_t c = 0; c < kC; ++c) {
                        h_candidates[cell * kC + c] = (h_drafts[cell] + 97 * c) % kDomain;
                        h_laws[cell * kC + c]       = c == 0 ? 0.6F : 0.4F / static_cast<float>(kC - 1);
                    }
                }
                offered += h_extents[static_cast<std::size_t>(b)];
            }
            drafts.copy_from_host(h_drafts.data(), drafts.bytes);
            candidates.copy_from_host(h_candidates.data(), candidates.bytes);
            laws.copy_from_host(h_laws.data(), laws.bytes);
            extents.copy_from_host(h_extents.data(), extents.bytes);
            for (Outputs* o : {&got, &want}) {
                for (DeviceBuffer* buffer : o->all()) { buffer->fill(0xff); }
                o->lengths.copy_from_host(lengths.data(), o->lengths.bytes);
            }
            for (std::int32_t b = 0; b < rows; ++b) {
                const auto first = static_cast<std::size_t>(d.first[static_cast<std::size_t>(b)]);
                const auto n     = static_cast<std::size_t>(d.counts[static_cast<std::size_t>(b)]);
                own_logits.fill(0);
                target.fill(0);
                copy_device(own_logits.p, static_cast<const std::byte*>(d_logits.p) + first * column_bytes, n * column_bytes);
                copy_device(target.p, static_cast<const std::int32_t*>(d_target.p) + first, 4 * n);
                call(want, b, 1, Tensor(target.p, DType::I32, {W, 1}), Tensor(own_logits.p, dtype, {kPhysical, W, 1}), nullptr, nullptr);
                cuda_synchronize();
            }
            run();
            const char* const names[] = {"lengths", "anchors", "licensed tokens", "counts", "accepted drafts"};
            const auto a = got.all(), b = want.all();
            for (std::size_t i = 0; i < a.size(); ++i) {
                expect(bytes_of(*a[i]) == bytes_of(*b[i]), label + name + ": the " + names[i] + " differ from the sequences' own");
            }
            for (const std::int32_t n : from_device<std::int32_t>(got.accepted, static_cast<std::size_t>(rows))) { taken += n; }
        });
    // The comparison says something only if drafts were taken and rejected.
    expect(offered < 8 || (taken > 0 && taken < offered), label + "took " + std::to_string(taken) + " of " + std::to_string(offered) + " drafts");
}

// ---------------------------------------------------------------------------------------- the contract

void test_rejections() {
    const Division d{3, 1};
    DeviceDivision device(d);
    const auto refused = [](const std::string& what, const std::function<void()>& check) {
        try {
            check();
        } catch (const std::invalid_argument&) { return; }
        expect(false, what + " was accepted");
    };
    ops::require_packed_rows(device.view, 4, 8, "test");
    refused("a call of other columns", [&] { ops::require_packed_rows(device.view, 5, 8, "test"); });
    refused("more sequences than the Op takes", [&] { ops::require_packed_rows(device.view, 4, 1, "test"); });
    ops::PackedRows fewer = device.view;
    fewer.sequences       = 5;
    fewer.first           = Tensor(device.first.p, DType::I32, {6});
    refused("more sequences than columns", [&] { ops::require_packed_rows(fewer, 4, 8, "test"); });
    ops::PackedRows headless = device.view;
    headless.first           = Tensor{};
    refused("no first columns", [&] { ops::require_packed_rows(headless, 4, 8, "test"); });
}

} // namespace

INFERNIX_OP_TEST(packed_rows) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        test_rejections();
        std::uint32_t seed = 16210;
        for (const Family& family : families()) {
            test_record(family, 32, false, false, seed++);
            test_record(family, 48, true, true, seed++);
            test_fold(family, seed++);
            test_ple(family, seed++);
            for (const KvCacheStorage storage : {KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256, KvCacheStorage::Nvfp4Group16,
                                                 KvCacheStorage::Fp8KeyNvfp4Value}) {
                test_qsa(family, storage, seed++);
            }
            test_acceptance(family, DType::FP32, false, seed++);
            test_acceptance(family, DType::BF16, false, seed++);
            test_acceptance(family, DType::FP32, true, seed++);
        }
    } catch (const std::exception& error) {
        std::cerr << "packed_rows: " << error.what() << "\n";
        return 1;
    }
    std::cout << (g_failures == 0 ? "OK" : "FAIL") << " packed_rows\n";
    return g_failures == 0 ? 0 : 1;
}
