// INFERNIX_TEST_MISTRAL5_ARTIFACT selects the converted Nano checkpoint.
#include "models/mistral5/load/ffn.h"
#include "infernix/ops/clamped_relu2.h"
#include "real_matrix.h"

#include <utility>

namespace {

Word activate(double input, bool routed = false) {
    double y = 16 * std::tanh(std::max(0.0, input) / 16);
    if (routed) { y = t::bf16_to_f32(t::f32_to_bf16(static_cast<float>(y))); }
    return t::f32_to_bf16(static_cast<float>(y * y));
}

void exhaustive(DeviceContext& device, int rows) {
    const int columns = (65536 + rows - 1) / rows;
    std::vector<Word> words(columns * rows);
    for (int i = 0; i < columns * rows; ++i) { words[i] = static_cast<Word>(i); }
    auto buffer = t::to_device(words);
    Tensor x(buffer.p, DType::BF16, {rows, columns});
    ops::clamped_relu2(x, device.stream);
    device.synchronize();
    const auto result = t::from_device<Word>(buffer, words.size());
    int wrong = 0, mutant = 0;
    double err = 0, norm = 0;
    for (int i = 0; i < columns * rows; ++i) {
        const double value = t::bf16_to_f32(words[i]);
        const double actual = t::bf16_to_f32(result[i]);
        if (std::isnan(value)) {
            check(std::isnan(actual), "lost NaN");
            continue;
        }
        const double y = 16 * std::tanh(std::max(0.0, value) / 16);
        const double diff = actual - y * y;
        err += diff * diff;
        norm += y * y * y * y;
        if (result[i] != activate(value)) {
            if (wrong < 4) { std::printf("word %04x expected %04x got %04x\n", words[i], activate(value), result[i]); }
            ++wrong;
        }
        if (i < 65536) { mutant += result[i] != activate(value, true); }
    }
    std::printf("ReLU2 rows=%d L2=%.9g wrong=%d routed differences=%d\n",
                rows, std::sqrt(err / norm), wrong, mutant);
    check(wrong == 0 && mutant > 0 && std::sqrt(err / norm) <= 0.0028, "ReLU2 oracle");
}

void exercise(const artifact::Reader& reader, const std::optional<m::Block>& block, m::WeightSet set,
              DeviceContext& device, bool lossless = false) {
    artifact::Binder binder(reader);
    models::LoadMatrixPlan plan;
    const auto cfg = m::parse_text_config(reader.directory().components.at("text").config);
    const auto binding = m::bind_ffn(binder, plan, block, set, cfg.relu2_clamp);
    auto backing = artifact::materialize(reader, std::move(binder).finish(), device);
    auto converted = models::load_matrices(reader, plan, &device);
    auto p = m::ffn_operands(binding, backing, converted);
    p.policy = ops::LinearPolicy::A16ColumnInvariant;
    p.lossless = lossless;
    const Matrix up(p.up), down(p.down);
    constexpr int H = 3072, N = 3;
    constexpr int basis[N] = {31, 1224, 3071};
    std::vector<Word> input(H * N);
    for (int i = 0; i < N; ++i) { input[i * H + basis[i]] = t::f32_to_bf16(1); }
    auto x = t::to_device(input);
    DeviceBuffer result(H * N * 2);
    Tensor out(result.p, DType::BF16, {H, N});
    const auto bytes = m::ffn_workspace_bytes(p, N);
    WorkspaceArena work(bytes);
    m::ffn(p, Tensor(x.p, DType::BF16, {H, N}), out, work, device.stream);
    device.synchronize();
    const auto got = t::from_device<Word>(result, H * N);
    if (lossless) {
        result.fill(0xff);
        for (int col = 0; col < N; ++col) {
            auto column = out.slice(1, col, 1);
            m::ffn(p, Tensor(x.p, DType::BF16, {H, N}).slice(1, col, 1), column, work, device.stream);
        }
        device.synchronize();
        check(t::from_device<Word>(result, H * N) == got, "lossless FFN split columns");
    }
    double error = 0, norm = 0, max_error = 0, peak = 0;
    for (int col = 0; col < N; ++col) {
        std::vector<double> h(p.up.n);
        for (int r = 0; r < p.up.n; ++r) {
            const float u = t::bf16_to_f32(t::f32_to_bf16(static_cast<float>(up(r, basis[col]))));
            h[r] = t::bf16_to_f32(activate(u));
        }
        for (int d = 0; d < H; ++d) {
            double ref = 0;
            for (int r = 0; r < p.up.n; ++r) { ref += h[r] * down(d, r); }
            const double diff = t::bf16_to_f32(got[col * H + d]) - ref;
            max_error = std::max(max_error, std::abs(diff));
            peak = std::max(peak, std::abs(ref));
            error += diff * diff;
            norm += ref * ref;
        }
    }
    std::printf("FFN block=%d width=%d converted=%zu peak=%zu planned=%zu L2=%.9g max=%.9g ref=%.9g\n",
                block ? static_cast<int>(block->index) : -1, p.up.n, plan.matrices.size(), work.peak_used(),
                bytes, std::sqrt(error / norm), max_error, peak);
    check(norm > 0 && std::sqrt(error / norm) <= 0.0028 && max_error <= 0.001 + 0.004 * peak, "FFN oracle");
}

} // namespace

int main() {
    try {
        if (t::cuda_unavailable()) { return 77; }
        DeviceContext device;
        exhaustive(device, 4096);
        exhaustive(device, 12288);
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_ARTIFACT");
        if (!path || !*path) {
            std::puts("SKIP real FFN projections (INFERNIX_TEST_MISTRAL5_ARTIFACT unset), activation passed");
            return 0;
        }
        artifact::Reader reader(path);
        const auto cfg = m::parse_text_config(reader.directory().components.at("text").config);
        for (auto ffn : {m::Ffn::Dense, m::Ffn::Moe}) {
            const auto it = std::find_if(cfg.blocks.begin(), cfg.blocks.end(),
                                         [&](const auto& block) { return block.ffn == ffn; });
            check(it != cfg.blocks.end(), "missing block");
            exercise(reader, *it, m::WeightSet::Exact, device);
            exercise(reader, *it, m::WeightSet::Mixed8, device);
            std::puts("Lossless FFN");
            exercise(reader, *it, m::WeightSet::Exact, device, true);
        }
        exercise(reader, std::nullopt, m::WeightSet::Dense8, device);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
