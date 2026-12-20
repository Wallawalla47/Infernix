// Static BF16 wide residual. FP64 oracle at the native cast boundaries, cross-checked
// on a fixed column against the PyTorch definitions in wide_residual.py and ir/ops/layernorm.py.
#include "ops/op_family.h"
#include "infernix/ops/wide_residual.h"
#include "infernix/ops/direction_cut.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace t   = infernix::test;
namespace ops = infernix::ops;
using infernix::DType;
using infernix::Tensor;
using Word  = std::uint16_t;
using Words = std::vector<Word>;
using t::bf16_to_f32;
using t::f32_to_bf16;

constexpr int H = 3072;
enum class Mode { Expand, Read, Update, AddUpdate };

void require(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

// All pre-norm products and three-term sums in these fixtures are exact in FP32
// (multiples of 2^-19, magnitude below 16), except one write whose FP32 sum lands on a
// BF16 midpoint (Input). Only the RMS reduction needs a bound.
const ops::WideResidualWrite write_coeff = {
    {f32_to_bf16(.9140625F), f32_to_bf16(.9765625F), f32_to_bf16(.94921875F)},
    {f32_to_bf16(.71875F), f32_to_bf16(1.34375F), f32_to_bf16(.40625F)}};
const Word mix[2][3] = {{f32_to_bf16(.3515625F), f32_to_bf16(.625F), f32_to_bf16(.1875F)},
                        {f32_to_bf16(.875F), f32_to_bf16(.2265625F), f32_to_bf16(.5F)}};

struct Input {
    Words x, u, extra;
    Words weight[2];

    explicit Input(int columns)
        : x(3 * H * columns), u(H * columns), extra(H * columns), weight{Words(H), Words(H)} {
        std::mt19937 rng(8161);
        for (auto* data : {&x, &u, &extra, &weight[0], &weight[1]}) {
            for (auto& w : *data) {
                w = f32_to_bf16((static_cast<int>(rng() % 401) - 200) / 128.0F);
            }
        }
        for (auto& v : x) {
            if (std::abs(bf16_to_f32(v)) < .0625F) { v = 0; }
        }
        if (columns == 1) {
            // Repeat one eight-feature tile. Skipping the retention, branch sum or
            // pre-weight cast changes respectively 4, 1 or 4 words per tile.
            constexpr float tile[6][8] = {
                {1.0625F, -1.25F, .59375F, 1, .5625F, -.9375F, 1.109375F, -.75F},
                {-1.25F, .5625F, .34375F, 1, -1.25F, .375F, .125F, 1},
                {.25F, 1.5F, .75F, -1, 1, -1, 1, .5F},
                {1.25F, .75F, -.59375F, 1.5F, .15625F, .75F, -.125F, .125F},
                {.0078125F, 1.5F, .59375F, 1.4921875F, 1.375F, -.15625F, .9375F, 1.25F},
                {1.375F, .4375F, 1.0625F, -.5F, .78125F, 1.625F, .375F, .75F}};
            for (int d = 0; d < H; ++d) {
                for (int s = 0; s < 3; ++s) { x[s * H + d] = f32_to_bf16(tile[s][d % 8]); }
                u[d]         = f32_to_bf16(tile[3][d % 8]);
                extra[d]     = f32_to_bf16(tile[4][d % 8]);
                weight[0][d] = weight[1][d] = f32_to_bf16(tile[5][d % 8]);
            }
        } else {
            // Zero and epsilon-dominated rows, then exact branch cancellation.
            std::fill_n(x.begin(), 6 * H, 0);
            std::fill_n(u.begin(), 2 * H, 0);
            std::fill_n(extra.begin(), 2 * H, 0);
            x[3 * H] = f32_to_bf16(.0625F);
            u[H]     = f32_to_bf16(1.0F / 128);
            for (int d = 2 * H; d < 3 * H; ++d) { extra[d] = u[d] ^ 0x8000U; }
            // Native addcmul's FP32 sum then BF16 cast against one BF16 rounding: on stream 1, u * scale =
            // .875 * 1.34375 = 150.5/128 is a BF16 midpoint and the retained 2^-40-scale term is below
            // FP32's ulp, so the native write ties to even (150/128) where a BF16 FMA rounds up (151/128).
            constexpr int column = 3, stream = 1, feature = 5;
            x[(3 * column + stream) * H + feature] = f32_to_bf16(0x1p-40F);
            u[column * H + feature]                = f32_to_bf16(.875F);
            extra[column * H + feature]            = 0;
        }
    }
};

double rounded(double v) { return bf16_to_f32(f32_to_bf16(static_cast<float>(v))); }

Words expected_streams(const Input& in, Mode mode, const std::vector<float>& direction = {},
                       const std::vector<bool>& enabled = {}) {
    Words result = in.x;
    std::vector<double> coefficients(in.u.size() / H);
    if (!direction.empty()) {
        for (std::size_t col = 0; col < coefficients.size(); ++col) {
            if (!enabled[col]) { continue; }
            for (int j = 0; j < H; ++j) {
                const auto i = col * H + j;
                double value = bf16_to_f32(in.u[i]);
                if (mode == Mode::AddUpdate) { value = rounded(value + bf16_to_f32(in.extra[i])); }
                coefficients[col] += .75 * direction[j] * value;
            }
        }
    }
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto s  = (i / H) % 3;
        const auto at = (i / (3 * H)) * H + i % H;
        if (mode == Mode::Expand) { result[i] = in.u[at]; }
        if (mode == Mode::Update || mode == Mode::AddUpdate) {
            double u = bf16_to_f32(in.u[at]);
            if (mode == Mode::AddUpdate) { u = rounded(u + bf16_to_f32(in.extra[at])); }
            if (!direction.empty()) { u -= coefficients[at / H] * direction[at % H]; }
            const double x        = bf16_to_f32(in.x[i]);
            const double retained = rounded(x * bf16_to_f32(write_coeff.retention[s]));
            result[i] =
                f32_to_bf16(static_cast<float>(retained + u * bf16_to_f32(write_coeff.scale[s])));
        }
    }
    return result;
}

// WideResidualNorm: each output must be one of the two rounded endpoint values
// for a +/- 2^-18 relative perturbation before the normalized BF16 cast. This
// covers 14 FP32 additions on the longest reduction path, division, epsilon,
// rsqrt and scale, including FP64 -> FP32 conversion. The per-column relative
// L2 cap of 0.2% also rejects systematic movement at rounding boundaries.
void check_norm(const Words& x, const Words& weight, int r, const Words& got,
                const std::string& label) {
    std::array<double, H> z;
    bool order_visible = false;
    for (std::size_t row = 0; row < got.size(); row += H) {
        double sum = 0;
        for (int d = 0; d < H; ++d) {
            double dot = 0;
            for (int s = 0; s < 3; ++s) {
                dot += static_cast<double>(bf16_to_f32(x[3 * row + s * H + d])) *
                       bf16_to_f32(mix[r][s]);
            }
            z[d] = rounded(dot);
            sum += z[d] * z[d];
        }
        if (!order_visible && got.size() > H) {
            std::array<float, H> squares;
            for (int d = 0; d < H; ++d) { squares[d] = static_cast<float>(z[d] * z[d]); }
            order_visible = t::summation_order_visible(squares, 1, H);
        }
        const double rms = std::sqrt(sum / H + 1e-5);
        double error2 = 0, norm2 = 0;
        for (int d = 0; d < H; ++d) {
            const double a = z[d] / rms, w = bf16_to_f32(weight[d]);
            const auto output = [w](double v) { return rounded(w * rounded(v)); };
            const double ref = output(a), value = bf16_to_f32(got[row + d]);
            const double delta = std::ldexp(a, -18);
            if (!std::isfinite(value) ||
                (value != output(a - delta) && value != output(a + delta))) {
                throw std::runtime_error(label + " read " + std::to_string(r) + " at " +
                                         std::to_string(row + d) + " got " + std::to_string(value) +
                                         " expected " + std::to_string(ref));
            }
            error2 += (value - ref) * (value - ref);
            norm2 += ref * ref;
        }
        require(error2 <= 4e-6 * norm2, label + " norm relative L2");
    }
    require(got.size() == H || order_visible, label + " reduction order invisible in fixture");
}

void check_host() {
    const Input in(1);
    const auto x = expected_streams(in, Mode::AddUpdate);
    // Raw BF16 words from CPU PyTorch addcmul(x*g,u+v,w), matmul and native RMSNorm.
    constexpr Word expected[5][8] = {{16368, 16116, 16139, 16452, 16335, 48860, 16333, 16026},
                                     {16113, 16485, 16044, 16544, 16215, 16277, 16283, 16437},
                                     {16192, 16406, 16182, 16010, 16329, 48949, 16292, 16260},
                                     {16180, 16150, 16008, 49023, 16130, 16045, 16012, 16185},
                                     {16295, 16114, 16092, 48994, 16214, 48813, 16070, 16116}};
    for (int i = 0; i < 3 * H; ++i) {
        require(x[i] == expected[i / H][i % 8], "PyTorch stream fixture");
    }
    for (int r = 0; r < 2; ++r) {
        Words y(H);
        for (int d = 0; d < H; ++d) { y[d] = expected[3 + r][d % 8]; }
        check_norm(x, in.weight[r], r, y, "PyTorch fixture");
    }

    alignas(16) Word storage[3 * H] = {};
    Tensor streams(storage, DType::BF16, {3 * H, 1});
    const Tensor row(storage, DType::BF16, {H, 1});
    const ops::WideResidualRead read{{}, row, row};
    for (const Tensor& bad :
         {Tensor(storage, DType::BF16, {H - 1}), Tensor(storage, DType::FP32, {H}),
          Tensor(storage + 1, DType::BF16, {H}), Tensor(storage, DType::BF16, {H, 2})}) {
        try {
            ops::wide_residual_boundary(streams, write_coeff, row, &bad, read, nullptr, nullptr);
        } catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("invalid second update accepted");
    }
    alignas(16) float direction[H]{};
    std::uint8_t flag = 1;
    int slot = 0;
    for (const auto& invalid : {ops::DirectionCut{direction, 5.F}, ops::DirectionCut{direction + 1, 1.F},
                                ops::DirectionCut{direction, 1.F, &flag, nullptr, 1},
                                ops::DirectionCut{direction, 1.F, &flag, &slot, 2}}) {
        try {
            ops::wide_residual_cut_boundary(streams, write_coeff, row, nullptr, read, nullptr, invalid, nullptr);
        } catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("invalid cut accepted");
    }
}

void run(int columns, Mode mode, bool dual, bool ablate = false) {
    Input in(columns);
    const bool graph        = columns == 16;
    const std::string label = "T=" + std::to_string(columns) +
                              " mode=" + std::to_string(static_cast<int>(mode)) +
                              (dual ? " dual" : " single");
    // At T=16 make the captured stream producer a real expand kernel.
    if (graph) {
        for (auto& v : in.extra) {
            if (std::abs(bf16_to_f32(v)) < .0625F) { v = 0; }
        }
        for (int c = 0; c < columns; ++c) {
            for (int s = 0; s < 3; ++s) {
                std::copy_n(in.extra.data() + c * H, H, in.x.data() + (3 * c + s) * H);
            }
        }
    }
    // A unit vector of 1024 signed 1/32 entries. The represented
    // fixture has exact FP32 projections, so require all stream bits.
    std::vector<float> direction(H);
    for (int j = 0; j < H; j += 3) {
        direction[j] = columns == 1 || (j / 9) % 2 == 0 ? .03125F : -.03125F;
    }
    const std::vector<int> slots{5, 2, 6, 7, 1, 0, 4, 3};
    const std::vector<std::uint8_t> active{0, 1, 0, 1, 0, 1, 1, 0};
    auto d = t::to_device(direction), ids = t::to_device(slots), flags = t::to_device(active);
    std::vector<bool> on(columns, true);
    if (graph) {
        for (int i = 0; i < columns; ++i) { on[i] = active[slots[i / 2]] != 0; }
    }
    const ops::DirectionCut cut{static_cast<const float*>(d.p), .75F,
                                graph ? static_cast<std::uint8_t*>(flags.p) : nullptr,
                                graph ? static_cast<int*>(ids.p) : nullptr, graph ? 2 : 1};
    const auto plain = expected_streams(in, mode);
    const auto ref = ablate ? expected_streams(in, mode, direction, on) : plain;
    if (ablate) { require(ref != plain, "direction cut not visible"); }
    auto u = t::to_device(in.u), v = t::to_device(in.extra);
    auto w0 = t::to_device(in.weight[0]), w1 = t::to_device(in.weight[1]);
    t::GuardedDeviceBuffer x(3 * u.bytes), a(u.bytes), b(u.bytes);
    const Tensor update(u.p, DType::BF16, {H, columns}), extra(v.p, DType::BF16, {H, columns});
    Tensor streams(x.data(), DType::BF16, {3 * H, columns});
    const auto make_read = [&](int r, void* weight, void* output) {
        return ops::WideResidualRead{{mix[r][0], mix[r][1], mix[r][2]},
                                     Tensor(weight, DType::BF16, {H}),
                                     Tensor(output, DType::BF16, {H, columns})};
    };
    const auto first = make_read(0, w0.p, a.data()), second = make_read(1, w1.p, b.data());
    const auto launch = [&](int start, int count, cudaStream_t stream) {
        auto state = streams.slice(1, start, count);
        auto f = first, g = second;
        f.output          = first.output.slice(1, start, count);
        g.output          = second.output.slice(1, start, count);
        const auto* other = dual ? &g : nullptr;
        const auto input = update.slice(1, start, count), add = extra.slice(1, start, count);
        if (mode == Mode::Expand) {
            ops::wide_residual_expand(input, state, f, other, stream);
        } else if (mode == Mode::Read) {
            ops::wide_residual_read(state, f, other, stream);
        } else if (ablate) {
            ops::wide_residual_cut_boundary(state, write_coeff, input, mode == Mode::AddUpdate ? &add : nullptr,
                                            f, other, cut, stream);
        } else {
            ops::wide_residual_boundary(state, write_coeff, input,
                                        mode == Mode::AddUpdate ? &add : nullptr, f, other, stream);
        }
    };
    const auto guards = [&] {
        require(x.verify_guards(label) + a.verify_guards(label) + b.verify_guards(label) == 0,
                label + " guard failure");
        require(t::from_device<Word>(x.data(), in.x.size()) == ref, label + " streams");
        require(t::from_device<Word>(u, in.u.size()) == in.u &&
                    t::from_device<Word>(v, in.extra.size()) == in.extra &&
                    t::from_device<Word>(w0, H) == in.weight[0] &&
                    t::from_device<Word>(w1, H) == in.weight[1],
                label + " modified operand");
    };
    x.copy_from_host(in.x.data(), x.bytes());
    launch(0, columns, nullptr);
    t::cuda_synchronize();
    guards();
    const auto y0 = t::from_device<Word>(a.data(), in.u.size());
    const auto y1 = t::from_device<Word>(b.data(), in.u.size());
    check_norm(ref, in.weight[0], 0, y0, label);
    if (dual) { check_norm(ref, in.weight[1], 1, y1, label); }

    if (columns == 226 || graph) {
        a.fill(0xff);
        b.fill(0xff);
        if (graph) {
            x.fill(0xff);
            cudaStream_t stream = nullptr;
            t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                          "stream create");
            {
                infernix::DecodeGraphDefinition graph_def;
                infernix::DecodeGraphExecutable executable;
                graph_def.capture(stream, [&] {
                    if (mode != Mode::Expand) {
                        ops::wide_residual_expand(extra, streams, second, nullptr, stream);
                    }
                    launch(0, columns, stream);
                });
                executable.instantiate(graph_def);
                if (ablate) {
                    flags.fill(0);
                    executable.launch(stream);
                    t::cuda_synchronize(stream);
                    require(t::from_device<Word>(x.data(), in.x.size()) == plain, label + " disabled replay");
                    flags.copy_from_host(active.data(), active.size());
                }
                executable.launch(stream);
                t::cuda_synchronize(stream);
            }
            t::cuda_check(cudaStreamDestroy(stream), "stream destroy");
        } else {
            x.copy_from_host(in.x.data(), x.bytes());
            launch(0, 97, nullptr);
            launch(97, 129, nullptr);
            t::cuda_synchronize();
        }
        guards();
        require(t::from_device<Word>(a.data(), in.u.size()) == y0 &&
                    (!dual || t::from_device<Word>(b.data(), in.u.size()) == y1),
                label + (graph ? " graph replay" : " split columns"));
    }
}

// mtp_add_normalize: the residual against FP64 sums rounded to BF16 at each addition, and the norm against
// mtp_normalize of that residual, which has the same reduction. Split columns and a disjoint tail stay the same.
void run_add_norm(int columns, bool dual) {
    const std::string label = "mtp_add_normalize T=" + std::to_string(columns) + (dual ? " two" : " one");
    const Input in(columns);
    const std::size_t count = static_cast<std::size_t>(H) * columns;
    const Words start(in.x.begin(), in.x.begin() + count);
    // FP64 holds the sum of two such BF16 values exactly, and FP32 holds it too.
    const auto sum = [](Word a, Word b) {
        return f32_to_bf16(static_cast<float>(static_cast<double>(bf16_to_f32(a)) + bf16_to_f32(b)));
    };
    Words want(count);
    for (std::size_t i = 0; i < count; ++i) {
        want[i] = sum(start[i], dual ? sum(in.extra[i], in.u[i]) : in.u[i]);
    }
    auto u = t::to_device(in.u), v = t::to_device(in.extra), w = t::to_device(in.weight[0]), ref = t::to_device(want);
    t::GuardedDeviceBuffer x(u.bytes), y(u.bytes), z(u.bytes);
    x.copy_from_host(start.data(), u.bytes);
    const Tensor gain(w.p, DType::BF16, {H});
    const auto at = [&](void* p, int first, int n) { return Tensor(static_cast<Word*>(p) + H * first, DType::BF16, {H, n}); };
    const int cut = columns > 2 ? columns / 3 : columns;
    for (const auto& [first, n] : {std::pair{0, cut}, std::pair{cut, columns - cut}}) {
        if (!n) { continue; }
        auto residual = at(x.data(), first, n), out = at(y.data(), first, n);
        const auto extra = at(v.p, first, n);
        ops::mtp_add_normalize(at(u.p, first, n), dual ? &extra : nullptr, residual, gain, out, nullptr);
    }
    auto plain = at(z.data(), 0, columns);
    ops::mtp_normalize(at(ref.p, 0, columns), gain, nullptr, nullptr, plain, nullptr);
    t::cuda_synchronize();
    require(x.verify_guards(label) + y.verify_guards(label) == 0, label + " guard failure");
    require(t::from_device<Word>(x.data(), count) == want, label + " residual");
    require(t::from_device<Word>(y.data(), count) == t::from_device<Word>(z.data(), count), label + " norm");
}

} // namespace

INFERNIX_OP_TEST(wide_residual) {
    check_host();
    std::puts("OK wide_residual PyTorch fixture and invalid operands");
    if (argc == 2 && std::string_view(argv[1]) == "--host-only") { return 0; }
    if (argc != 1) { return 2; }
    if (t::cuda_unavailable()) { return 77; }
    for (const int columns : {1, 16, 226}) {
        for (const auto mode : {Mode::Expand, Mode::Read, Mode::Update, Mode::AddUpdate}) {
            for (const bool dual : {false, true}) { run(columns, mode, dual); }
            if (mode == Mode::Update || mode == Mode::AddUpdate) {
                for (const bool dual : {false, true}) { run(columns, mode, dual, true); }
            }
        }
    }
    for (const int columns : {1, 4, 29}) {
        for (const bool dual : {false, true}) { run_add_norm(columns, dual); }
    }
    std::puts("OK wide_residual CUDA");
    return 0;
}
