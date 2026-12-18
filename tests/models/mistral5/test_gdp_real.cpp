// INFERNIX_TEST_MISTRAL5_ARTIFACT selects the converted Nano checkpoint.
#include "models/mistral5/load/gdp.h"
#include "models/mistral5/config.h"
#include "models/mistral5/program/state.h"
#include "infernix/ops/gdn_replay.h"
#include "real_matrix.h"

#include <cstring>
#include <memory>

namespace {

constexpr int C = 16896, H = 3072, V = 1536, S = V * 128;
constexpr int steps = 4;
constexpr int basis[steps] = {37, 2981, 1024, 781};

float rounded(double v) { return t::bf16_to_f32(t::f32_to_bf16(static_cast<float>(v))); }
double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

std::vector<float> parameter(artifact::Binder& binder, const std::string& name, artifact::Shape shape) {
    const auto ref = binder.parameter("text/blocks/0/gdp/" + name, shape, artifact::Residency::Values);
    auto src = binder.values(ref.binding, QType::BF16);
    std::vector<float> out(src.elements);
    for (std::size_t i = 0; i < out.size(); ++i) {
        Word w;
        std::memcpy(&w, src.data.data() + 2 * i, 2);
        out[i] = t::bf16_to_f32(w);
    }
    return out;
}

struct Reference {
    std::vector<double> result, state;
    std::vector<Word> history;

    Reference(const m::GdpOperands& p, const artifact::Reader& reader, bool reversed = false)
        : result(H * steps), state(S), history(C * 3) {
        artifact::Binder binder(reader);
        const auto a = parameter(binder, "a_log", {24});
        const auto bias = parameter(binder, "dt_bias", {24});
        const auto weight = parameter(binder, "output_norm", {V});
        auto taps = parameter(binder, "query_conv", {3072, 4});
        const auto kt = parameter(binder, "key_conv", {9216, 4});
        const auto vt = parameter(binder, "value_conv", {4608, 4});
        taps.insert(taps.end(), kt.begin(), kt.end());
        taps.insert(taps.end(), vt.begin(), vt.end());
        const Matrix parent(p.input), gates(p.gates), output(p.output);
        std::vector<double> u(C), gated(V);
        for (int col = 0; col < steps; ++col) {
            const int x = basis[col];
            for (int c = 0; c < C; ++c) {
                double sum = 0;
                for (int t0 = 0; t0 < 4; ++t0) {
                    const int at = col + t0 - 3;
                    if (at >= 0) { sum += taps[4 * c + (reversed ? 3 - t0 : t0)] * rounded(parent(c, basis[at])); }
                }
                u[c] = rounded(sum * sigmoid(sum));
                if (col >= steps - 3) {
                    history[(col - (steps - 3)) * C + c] = t::f32_to_bf16(static_cast<float>(parent(c, x)));
                }
            }
            const auto normalize = [](double* row) {
                double ss = 1e-6;
                for (int i = 0; i < 128; ++i) { ss += row[i] * row[i]; }
                for (int i = 0; i < 128; ++i) { row[i] /= std::sqrt(ss); }
            };
            for (int h = 0; h < 24; ++h) {
                const double decay = std::exp(-std::exp(static_cast<double>(a[h])) *
                    std::log1p(std::exp(static_cast<double>(rounded(gates(h, x))) + bias[h])));
                double* q = u.data() + h * 128;
                normalize(q);
                for (int j = 0; j < 3; ++j) {
                    const int step = 3 * h + j;
                    const double beta = sigmoid(rounded(gates(24 + step, x)));
                    double* k = u.data() + 3072 + step * 128;
                    normalize(k);
                    for (int r = 0; r < 64; ++r) {
                        double* row = state.data() + (64 * h + r) * 128;
                        double dot = 0;
                        for (int d = 0; d < 128; ++d) {
                            if (!j) { row[d] *= decay; }
                            dot += row[d] * k[d];
                        }
                        const double delta = beta * (u[12288 + step * 64 + r] - dot);
                        for (int d = 0; d < 128; ++d) { row[d] += delta * k[d]; }
                    }
                }
                double ss = 0;
                for (int r = h * 64; r < (h + 1) * 64; ++r) {
                    double dot = 0;
                    for (int d = 0; d < 128; ++d) { dot += state[r * 128 + d] * q[d]; }
                    const double z = rounded(parent(C + r, x));
                    gated[r] = rounded(dot / std::sqrt(128.0)) * z * sigmoid(z);
                    ss += gated[r] * gated[r];
                }
                for (int r = h * 64; r < (h + 1) * 64; ++r) {
                    gated[r] = rounded(gated[r] * weight[r] / std::sqrt(ss / 64 + 1e-5));
                }
            }
            for (int r = 0; r < H; ++r) {
                double sum = 0;
                for (int d = 0; d < V; ++d) { sum += output(r, d) * gated[d]; }
                result[col * H + r] = sum;
            }
        }
    }
};

template <class T>
bool agrees(const std::vector<T>& actual, const std::vector<double>& ref, double limit) {
    double a = 0, b = 0, max_error = 0, peak = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        double x = actual[i];
        if constexpr (std::is_same_v<T, Word>) { x = t::bf16_to_f32(actual[i]); }
        const double e = x - ref[i];
        a += e * e;
        b += ref[i] * ref[i];
        max_error = std::max(max_error, std::abs(e));
        peak = std::max(peak, std::abs(ref[i]));
    }
    std::printf("L2=%.8g max=%.8g peak=%.8g\n", std::sqrt(a / b), max_error, peak);
    return b > 0 && std::sqrt(a / b) <= limit && max_error <= 0.001 + peak * 0.01;
}

void verify_prefixes(const m::GdpOperands& p, const m::TextConfig& cfg, const std::vector<Word>& input,
                     const std::vector<Word>& expected, DeviceContext& device) {
    constexpr int layers = 32;
    const auto layout = m::plan_state(cfg, {3, 2, 2, 0, KvCacheStorage::BFloat16});
    DeviceBuffer buffer(layout.bytes);
    buffer.fill();
    auto state = layout.bind({buffer.p, buffer.bytes});
    LayoutBuilder builder;
    const auto record_layout = plan_gdn_replay_records(builder, {layers, 2, steps, C, 24, 24, 128, 64, 3});
    DeviceBuffer data(builder.finish(256));
    data.fill();
    GdnReplayRecords records({data.p, data.bytes}, record_layout);
    ops::GdnReplayFoldPlan fold(records, state.all_layers);
    auto slots = t::to_device(std::vector<int>{0, 0});
    auto batch = input;
    batch.insert(batch.end(), input.begin(), input.end());
    auto x = t::to_device(batch);
    DeviceBuffer result(batch.size() * 2);
    Tensor out(result.p, DType::BF16, {H, 2 * steps});
    WorkspaceArena work(m::gdp_workspace_bytes(p, 2 * steps));
    for (int layer : {0, layers - 1}) {
        m::gdp_verify(p, Tensor(x.p, DType::BF16, {H, 2 * steps}), state.recurrent[layer],
                      Tensor(slots.p, DType::I32, {2}), records.layer(layer, 2), out, work, device.execution_view());
    }
    device.synchronize();
    const auto y = t::from_device<Word>(result, batch.size());
    for (std::size_t i = 0; i < y.size(); ++i) { check(y[i] == expected[i % expected.size()], "verify output"); }
    const auto zero = t::from_device<Byte>(buffer, buffer.bytes);
    check(std::all_of(zero.begin(), zero.end(), [](Byte value) { return !value; }), "verify changed state");
    DeviceBuffer history(C * 3 * 2), recurrent(S * 4);
    m::GdpState snapshot{Tensor(history.p, DType::BF16, {C, 3}), Tensor(recurrent.p, DType::FP32, {128, 64, 24})};
    for (int accepted = 0; accepted <= steps; ++accepted) {
        history.fill();
        recurrent.fill();
        if (accepted) {
            Tensor prefix(result.p, DType::BF16, {H, accepted});
            m::gdp_sequence(p, Tensor(x.p, DType::BF16, {H, accepted}), snapshot, snapshot, prefix, work,
                            device.execution_view());
        }
        const ops::GdnReplayFoldRow rows[] = {{0, 1, accepted}, {0, 2, 0}};
        fold.execute(rows, device.stream);
        device.synchronize();
        const auto h = t::from_device<Word>(history, 3 * C);
        const auto s = t::from_device<float>(recurrent, S);
        for (int layer : {0, layers - 1}) {
            const auto& v = state.recurrent[layer];
            const auto all_h = t::from_device<Word>(v.history.data, 9 * C);
            const auto all_s = t::from_device<float>(v.recurrent.data, 3 * S);
            for (int j = 0; j < 3 * C; ++j) {
                check(!all_h[j] && all_h[3 * C + j] == h[j] && !all_h[6 * C + j], "folded conv prefix");
            }
            for (int j = 0; j < S; ++j) {
                check(!all_s[j] && all_s[S + j] == s[j] && !all_s[2 * S + j], "folded state prefix");
            }
        }
    }
    std::puts("PASS verification read-only, 0..4 folded prefixes, zero sibling");
}

void exercise(const artifact::Reader& reader, m::WeightSet set, DeviceContext& device, bool lossless = false) {
    artifact::Binder binder(reader);
    models::LoadMatrixPlan plan;
    auto host = std::make_unique<m::GdpConstants>();
    const auto cfg = m::parse_text_config(reader.directory().components.at("text").config);
    const auto binding = m::bind_gdp(binder, plan, 0, set, cfg.norm_eps, *host);
    DeviceBuffer constants(sizeof(*host));
    constants.copy_from_host(host.get(), sizeof(*host));
    const auto backing = artifact::materialize(reader, std::move(binder).finish(), device);
    auto converted = models::load_matrices(reader, plan, &device);
    check(plan.matrices.size() == (set == m::WeightSet::Default ? 2 : 0), "GDP weight set");
    for (const auto& item : plan.matrices) { check_q8(reader, item, converted); }
    auto p = m::gdp_operands(binding, backing, converted, static_cast<m::GdpConstants*>(constants.p));
    p.policy = ops::LinearPolicy::A16ColumnInvariant;
    p.lossless = lossless;
    const Reference oracle(p, reader);
    std::vector<Word> input(H * steps);
    for (int i = 0; i < steps; ++i) { input[i * H + basis[i]] = t::f32_to_bf16(1); }
    auto x = t::to_device(input);
    DeviceBuffer history(3 * C * 2), state(S * 4), result(H * steps * 2);
    history.fill();
    state.fill();
    m::GdpState single{Tensor(history.p, DType::BF16, {C, 3}), Tensor(state.p, DType::FP32, {128, 64, 24})};
    Tensor out(result.p, DType::BF16, {H, steps});
    const auto bytes = m::gdp_workspace_bytes(p, steps);
    WorkspaceArena work(bytes);
    m::gdp_sequence(p, Tensor(x.p, DType::BF16, {H, steps}), single, single, out, work, device.execution_view());
    device.synchronize();
    const auto got = t::from_device<Word>(result, H * steps);
    const auto final_state = t::from_device<float>(state, S);
    std::printf("GDP %s conversion %llu peak %zu planned %zu\n", plan.bytes ? "Q8" : "BF16",
                static_cast<unsigned long long>(plan.bytes), work.peak_used(), bytes);
    check(t::from_device<Word>(history, 3 * C) == oracle.history, "conv history");
    check(agrees(final_state, oracle.state, 0.0028), "GDP state");
    check(agrees(got, oracle.result, 0.005), "GDP output");
    if (!lossless) {
        verify_prefixes(p, cfg, input, got, device);
    } else {
        // A one-slot sequence may read a different initial snapshot.
        // Leave it read-only and require every state and output bit.
        DeviceBuffer initial_h(history.bytes), initial_s(state.bytes);
        initial_h.fill();
        initial_s.fill();
        m::GdpState initial{Tensor(initial_h.p, DType::BF16, {C, 3}),
                            Tensor(initial_s.p, DType::FP32, {128, 64, 24})};
        state.fill(0xff);
        history.fill(0xff);
        m::gdp_sequence(p, Tensor(x.p, DType::BF16, {H, steps}), initial, single, out, work, device.execution_view());
        device.synchronize();
        check(t::from_device<Word>(result, H * steps) == got &&
              t::from_device<float>(state, S) == final_state &&
              t::from_device<Word>(history, 3 * C) == oracle.history, "GDP snapshot");
        check(t::from_device<Word>(initial_h, 3 * C) == std::vector<Word>(3 * C) &&
              t::from_device<float>(initial_s, S) == std::vector<float>(S), "GDP source mutated");
    }
    check(!agrees(got, Reference(p, reader, true).result, 0.005), "reversed taps escaped");

    // Fan out a zero slot, then update two rows in place. The source
    // must stay untouched and both rows must match the unsplit sequence.
    DeviceBuffer h(3 * history.bytes), s(3 * state.bytes), output(H * 4);
    h.fill();
    s.fill();
    auto source = t::to_device(std::vector<int>{0, 0});
    auto dest = t::to_device(std::vector<int>{2, 1});
    Tensor src(source.p, DType::I32, {2}), dst(dest.p, DType::I32, {2});
    m::GdpState pool{Tensor(h.p, DType::BF16, {C, 3, 3}), Tensor(s.p, DType::FP32, {128, 64, 24, 3})};
    WorkspaceArena decode(m::gdp_workspace_bytes(p, 2));
    for (int i = 0; i < steps; ++i) {
        std::vector<Word> batch(2 * H);
        batch[basis[i]] = batch[H + basis[i]] = t::f32_to_bf16(1);
        auto token = t::to_device(batch);
        Tensor row(output.p, DType::BF16, {H, 2});
        m::gdp_decode(p, Tensor(token.p, DType::BF16, {H, 2}), pool, i ? dst : src, dst, row, decode,
                      device.execution_view());
        device.synchronize();
        const auto y = t::from_device<Word>(output, 2 * H);
        for (int j = 0; j < 2 * H; ++j) { check(y[j] == got[H * i + j % H], "GDP split output"); }
    }
    const auto check_slots = [](const auto& slots, const auto& ref) {
        const auto size = ref.size();
        for (std::size_t j = 0; j < size; ++j) {
            check(slots[j] == 0 && slots[size + j] == ref[j] && slots[2 * size + j] == ref[j], "GDP slots");
        }
    };
    check_slots(t::from_device<Word>(h, 9 * C), oracle.history);
    check_slots(t::from_device<float>(s, 3 * S), final_state);
    std::puts("PASS GDP sequence, mutant and decode slots");
}

} // namespace

int main() {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_ARTIFACT");
        if (!path || !*path || t::cuda_unavailable()) { return 77; }
        artifact::Reader reader(path);
        DeviceContext device;
        exercise(reader, m::WeightSet::Default, device);
        exercise(reader, m::WeightSet::Served, device);
        std::puts("Lossless GDP projections and recurrence");
        exercise(reader, m::WeightSet::Exact, device, true);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
