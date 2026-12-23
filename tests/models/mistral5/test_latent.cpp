#include "infernix/ops/latent_moe.h"
#include "models/mistral5/load/latent.h"
#include "real_matrix.h"

#include <array>
#include <numeric>
#include <utility>

namespace {

// Returns the selected weights: the first columns' do not depend on the call's width, whose narrow and wide calls take
// different kernels.
std::vector<float> exercise(int n, DeviceContext& device) {
    constexpr int E = 512, K = 10, D = 768;
    constexpr float scale = 3.16F;
    std::vector<float> logits(E * n), bias(E);
    for (int i = 0; i < E; ++i) {
        // Offset one expert in each of the last six warps. All other
        // candidates tie in column zero, including across the cutoff.
        if (i >= 320 && i % 32 == 31) { bias[i] = 0.5F; }
        for (int col = 1; col < n; ++col) {
            logits[col * E + i] = static_cast<float>(((col * 317 + i * 103) % 521) - 260) / 64;
        }
    }
    auto x = t::to_device(logits), b = t::to_device(bias);
    DeviceBuffer ids(4 * K * n), weights(4 * K * n), gate(4 * n);
    auto valid = t::to_device(std::vector<int>{3, 1});
    ops::MoeRouting route{Tensor(ids.p, DType::I32, {K, n}), Tensor(weights.p, DType::FP32, {K, n}),
                          Tensor(gate.p, DType::FP32, {n}), {}};
    if (n == 8) { route.mask = {static_cast<int*>(valid.p), 4}; }
    ops::moe_route_sigmoid(Tensor(x.p, DType::FP32, {E, n}), Tensor(b.p, DType::FP32, {E}), scale,
                           route, device.stream);
    std::vector<Word> experts(D * K * n), norm(D);
    for (int d = 0; d < D; ++d) {
        norm[d] = t::f32_to_bf16(0.5F + (d % 17) / 16.0F);
        for (int j = 0; j < K * n; ++j) {
            experts[j * D + d] = t::f32_to_bf16(((j * 37 + d * 173) % 257 - 128) / 64.0F);
        }
    }
    auto e = t::to_device(experts), w = t::to_device(norm);
    DeviceBuffer result(2 * D * n);
    Tensor out(result.p, DType::BF16, {D, n});
    ops::latent_combine_norm(Tensor(e.p, DType::BF16, {D, K * n}), route, Tensor(w.p, DType::BF16, {D}),
                             out, device.stream);
    device.synchronize();
    const auto picked = t::from_device<int>(ids, K * n);
    const auto gamma = t::from_device<float>(weights, K * n);
    const auto shared = t::from_device<float>(gate, n);
    const auto got = t::from_device<Word>(result, D * n);
    double max_weight_error = 0, err = 0, ref_norm = 0, gross = 0, peak = 0;
    for (int col = 0; col < n; ++col) {
        std::array<double, E> scores;
        std::array<int, E> order;
        std::iota(order.begin(), order.end(), 0);
        for (int i = 0; i < E; ++i) {
            scores[i] = 1 / (1 + std::exp(-static_cast<double>(logits[col * E + i])));
        }
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) {
            return scores[i] + bias[i] > scores[j] + bias[j];
        });
        double sum = 0;
        for (int j = 0; j < K; ++j) { sum += scores[order[j]]; }
        for (int j = 0; j < K; ++j) {
            const int at = col * K + j;
            check(picked[at] == order[j], "wrong expert or tie order");
            const double error = std::abs(gamma[at] - scale * scores[order[j]] / sum);
            check(error < 3e-7, "selected weight");
            max_weight_error = std::max(max_weight_error, error);
        }
        check(shared[col] == 1, "unexpected shared gate");
        if (n == 8 && (col == 3 || col >= 5)) {
            for (int i = 0; i < D; ++i) { check(!got[col * D + i], "masked column"); }
            continue;
        }
        std::array<double, D> reduced{};
        double ss = 0;
        for (int d = 0; d < D; ++d) {
            double y = 0;
            for (int j = 0; j < K; ++j) {
                const int at = col * K + j;
                y += static_cast<double>(gamma[at]) * t::bf16_to_f32(experts[at * D + d]);
            }
            reduced[d] = t::bf16_to_f32(t::f32_to_bf16(static_cast<float>(y)));
            ss += reduced[d] * reduced[d];
        }
        for (int d = 0; d < D; ++d) {
            const float z = static_cast<float>(reduced[d] / std::sqrt(ss / D + 1e-5));
            const double ref = t::bf16_to_f32(t::f32_to_bf16(z)) * t::bf16_to_f32(norm[d]);
            const double diff = t::bf16_to_f32(got[col * D + d]) - ref;
            gross = std::max(gross, std::abs(diff));
            peak = std::max(peak, std::abs(ref));
            err += diff * diff;
            ref_norm += ref * ref;
        }
    }
    // Ignoring bias would select 0..9. Applying it to the weights
    // would give the first six selections twice the others' weight.
    check(picked[0] == 351 && picked[6] == 0 && picked[9] == 3 && gamma[0] == gamma[9], "bias mutant");
    std::printf("latent T=%d max weight error %.9g L2=%.9g max=%.9g peak=%.9g\n", n, max_weight_error,
                std::sqrt(err / ref_norm), gross, peak);
    check(ref_norm > 0 && std::sqrt(err / ref_norm) <= 0.0028 && gross <= 0.001 + 0.01 * peak, "latent combine");
    return gamma;
}

void artifact_case(const artifact::Reader& reader, DeviceContext& device, m::WeightSet set, bool draft) {
    artifact::Binder binder(reader);
    const auto cfg = m::parse_text_config(reader.directory().components.at("text").config);
    models::LoadMatrixPlan plan;
    const auto b = m::bind_latent(binder, plan, draft ? std::nullopt : std::optional<unsigned>(3), set, cfg);
    const auto direct = artifact::materialize(reader, std::move(binder).finish(), device);
    const auto converted = models::load_matrices(reader, plan, &device);
    auto p = m::latent_operands(b, direct, converted);
    p.policy = ops::LinearPolicy::A16ColumnInvariant;
    const bool mixed = !draft && set == m::WeightSet::Dense8;
    check(plan.matrices.size() == (mixed ? 2 : 0), "wrong latent load plan");
    for (const auto& item : plan.matrices) { check_q8(reader, item, converted); }
    constexpr int H = 3072, E = 512, K = 10, D = 768;
    std::vector<Word> router(H * E);
    const auto& part = b.router.binding.parts.front();
    reader.read_into(reader.directory().tensor(part.object).offset + 2 * part.begin,
                     std::as_writable_bytes(std::span(router)));
    check(t::from_device<Word>(p.router.qdata, H * E) == router, "router rows changed");
    const auto bias = t::from_device<float>(p.bias.data, E);
    const auto norm = t::from_device<Word>(p.norm.data, D);
    const Matrix down(p.down), up(p.up);
    std::vector<Word> col(H);
    col[73] = t::f32_to_bf16(1);
    auto shortcut = t::to_device(col);
    DeviceBuffer ids(4 * K), weights(4 * K), gate(4), input(2 * D), output(2 * H);
    ops::MoeRouting route{Tensor(ids.p, DType::I32, {K, 1}), Tensor(weights.p, DType::FP32, {K, 1}),
                          Tensor(gate.p, DType::FP32, {1}), {}};
    WorkspaceArena work(m::latent_workspace_bytes(p, 1));
    Tensor latent(input.p, DType::BF16, {D, 1}), out(output.p, DType::BF16, {H, 1});
    m::latent_route(p, Tensor(shortcut.p, DType::BF16, {H, 1}), route, latent, work, device.stream);
    // Supply the same nonconstant vector to every slot so one misplaced
    // feature changes the readout even for equal routing weights.
    std::vector<Word> results(D * K);
    for (int d = 0; d < D * K; ++d) { results[d] = t::f32_to_bf16(((d % D) % 23 - 11) * 0.0625F); }
    auto r = t::to_device(results);
    m::latent_output(p, Tensor(r.p, DType::BF16, {D, K}), route, out, work, device.stream);
    device.synchronize();
    const auto got = t::from_device<Word>(output, H);
    const auto x = t::from_device<Word>(input, D);
    const auto picked = t::from_device<int>(ids, K);
    const auto gamma = t::from_device<float>(weights, K);
    std::array<double, E> scores{};
    std::array<int, E> order{};
    std::iota(order.begin(), order.end(), 0);
    for (int i = 0; i < E; ++i) { scores[i] = 1 / (1 + std::exp(-double(t::bf16_to_f32(router[i * H + 73])))); }
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) {
        return scores[i] + bias[i] > scores[j] + bias[j];
    });
    double sum = 0;
    for (int i = 0; i < K; ++i) { sum += scores[order[i]]; }
    for (int i = 0; i < K; ++i) {
        check(picked[i] == order[i] && std::abs(gamma[i] - scores[order[i]] / sum * cfg.moe.routed_scale) < 3e-7,
              "checkpoint top-k or weights");
    }
    const auto round = [](double v) { return t::bf16_to_f32(t::f32_to_bf16(static_cast<float>(v))); };
    std::array<double, D> y{};
    double ss = 0;
    for (int d = 0; d < D; ++d) {
        check(x[d] == t::f32_to_bf16(static_cast<float>(down(d, 73))), "latent input");
        y[d] = round(double(cfg.moe.routed_scale) * t::bf16_to_f32(results[d]));
        ss += y[d] * y[d];
    }
    for (int d = 0; d < D; ++d) {
        y[d] = round(t::bf16_to_f32(norm[d]) * round(y[d] / std::sqrt(ss / D + 1e-5)));
    }
    double a = 0, ref_norm = 0, peak = 0, gross = 0;
    for (int i = 0; i < H; ++i) {
        double ref = 0;
        for (int d = 0; d < D; ++d) { ref += y[d] * up(i, d); }
        const double diff = t::bf16_to_f32(got[i]) - ref;
        a += diff * diff;
        ref_norm += ref * ref;
        gross = std::max(gross, std::abs(diff));
        peak = std::max(peak, std::abs(ref));
    }
    std::printf("latent draft=%d mixed=%d bytes=%llu L2=%.9g max=%.9g peak=%.9g\n", draft, mixed,
                static_cast<unsigned long long>(plan.bytes), std::sqrt(a / ref_norm), gross, peak);
    check(ref_norm > 0 && std::sqrt(a / ref_norm) <= 0.0028 && gross <= 0.001 + peak * 0.005, "latent output");
}

} // namespace

int main() {
    try {
        if (t::cuda_unavailable()) { return 77; }
        DeviceContext device;
        const auto wide = exercise(256, device);
        for (int n : {1, 2, 8, 17, 64, 65}) {
            const auto narrow = exercise(n, device);
            check(std::equal(narrow.begin(), narrow.end(), wide.begin()), "selected weights depend on the call's width");
        }
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_ARTIFACT");
        if (path && *path) {
            artifact::Reader reader(path);
            artifact_case(reader, device, m::WeightSet::Dense8, false);
            artifact_case(reader, device, m::WeightSet::Mixed8, false);
            artifact_case(reader, device, m::WeightSet::Dense8, true);
        } else {
            std::puts("SKIP real latent path (INFERNIX_TEST_MISTRAL5_ARTIFACT unset)");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
