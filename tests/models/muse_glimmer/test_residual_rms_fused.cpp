#include "models/muse_glimmer/execution/residual_rms_fused.h"

#include "core/device.h"
#include "infernix/ops/rmsnorm.h"
#include "models/muse_glimmer/execution/text_kernels.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace infernix;
namespace mr = infernix::models::muse_glimmer::residual_rms;
namespace tk = infernix::models::muse_glimmer::kernels;
constexpr auto h = static_cast<int>(infernix::models::muse_glimmer::kTargetHiddenSize);
constexpr std::uint16_t guard = 0x7f85; // unchanged canary bits
using Words = std::vector<std::uint16_t>;

void require(bool condition, const char* why) { if (!condition) { throw std::runtime_error(why); } }

std::uint16_t bf16(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
float fp32(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }

void host_contract() {
    require(mr::select(h, 1, 120) == mr::Route::Fused && mr::select(h, 32, 120) == mr::Route::Fused,
            "exact hidden and low-M ends eligible");
    require(mr::select(h, 0, 120) == mr::Route::ShapeFallback &&
            mr::select(h, mr::kMaxRows + 1, 120) == mr::Route::ShapeFallback &&
            mr::select(h - 256, 2, 120) == mr::Route::ShapeFallback, "unqualified shape falls back");
    require(mr::select(h, 1, 121) == mr::Route::DeviceFallback &&
            mr::select(h, 1, 90) == mr::Route::DeviceFallback, "fail closed outside the validated SM family");
    // The branch's first BF16 store is semantically material. This CPU witness
    // separates the required path from the common fused-but-wrong removal of that round.
    constexpr float post = 0.5048828125F;
    require(bf16(1.F + fp32(bf16(post))) == bf16(1.5F) && bf16(1.F + post) == bf16(1.5078125F),
            "decisive post-round witness");
}

class DeviceWords {
public:
    explicit DeviceWords(std::size_t words) : count_(words) {
        CUDA_CHECK(cudaMalloc(&p_, count_ * sizeof(std::uint16_t)));
    }
    ~DeviceWords() { report_cuda_cleanup_failure("Muse residual RMS fixture free", cudaFree(p_)); }
    DeviceWords(const DeviceWords&) = delete;
    DeviceWords& operator=(const DeviceWords&) = delete;
    Tensor view(int width, int rows, std::size_t skip = 0) const {
        return {static_cast<std::uint16_t*>(p_) + skip, DType::BF16, {width, rows}};
    }
    void set(const Words& x) {
        require(x.size() == count_, "fixture upload extent");
        CUDA_CHECK(cudaMemcpy(p_, x.data(), x.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
        // A copy from pageable memory returns once staged: without this its last bytes may land after the kernels
        // the test launches next on its own stream.
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    [[nodiscard]] Words read() const {
        Words x(count_);
        CUDA_CHECK(cudaMemcpy(x.data(), p_, x.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
        return x;
    }
private:
    std::size_t count_;
    void* p_ = nullptr;
};

std::uint32_t pseudo(std::uint32_t v) {
    v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; return v ^ (v >> 16);
}

struct Scenario {
    std::size_t n;
    DeviceWords branch, post_gain{h}, next_gain{h}, staged, warm_residual, warm_next, fused_residual, fused_next;
    Tensor input, post, gain, tmp, ref_r, ref_y, fast_r, fast_y;
    Words original, untouched;

    explicit Scenario(int rows)
        : n(static_cast<std::size_t>(rows) * h), branch(n), staged(n), warm_residual(n + 19), warm_next(n + 19),
          fused_residual(n + 19), fused_next(n + 19), input(branch.view(h, rows)), post(post_gain.view(h, 1)),
          gain(next_gain.view(h, 1)), tmp(staged.view(h, rows)), ref_r(warm_residual.view(h, rows)),
          ref_y(warm_next.view(h, rows)), fast_r(fused_residual.view(h, rows)), fast_y(fused_next.view(h, rows)),
          original(n + 19, guard), untouched(n + 19, guard) {
        Words values(n), w1(h), w2(h);
        const std::array<float, 6> col_scale{1.F, 0x1p-12F, 0x1p3F, 0x1p-4F, 0x1p6F, 0x1p-8F};
        for (std::size_t i = 0; i < n; ++i) {
            const auto x = static_cast<std::uint32_t>(i);
            const auto row = i / h;
            const auto sign = static_cast<int>(pseudo(x + 33u) % 511u) - 255;
            values[i] = bf16(col_scale[row % col_scale.size()] * static_cast<float>(sign) / 128.F);
            const auto r = static_cast<int>(pseudo(x + 19u) % 451u) - 225;
            original[i] = bf16(static_cast<float>(r) / 128.F);
            if (i % 131 == 0) { original[i] = 0x8000; values[i] = 0x8000; }
            if (i % 109 == 0) { values[i] = 0; }
        }
        for (std::uint32_t i = 0; i < h; ++i) {
            w1[i] = i % 31u ? bf16(static_cast<float>(static_cast<int>(i % 67u) - 32) / 32.F) : bf16(-1.F);
            w2[i] = i % 37u ? bf16(static_cast<float>(static_cast<int>(i % 41u) - 20) / 31.F) : bf16(-1.F);
        }
        branch.set(values);
        post_gain.set(w1);
        next_gain.set(w2);
        warm_next.set(untouched);
        fused_next.set(untouched);
        reset();
    }

    void reset() {
        warm_residual.set(original);
        fused_residual.set(original);
    }

    void baseline(cudaStream_t stream) {
        ops::rmsnorm(input, post, mr::kPostEps, true, tmp, stream);
        tk::add(ref_r, tmp, stream);
        ops::rmsnorm(ref_r, gain, mr::kNextEps, true, ref_y, stream);
    }

    void fused(cudaStream_t stream) {
        const auto r = mr::try_fused(input, post, fast_r, gain, fast_y, 120, stream);
        require(r.route == mr::Route::Fused && r.rows == static_cast<std::uint32_t>(input.ne[1]) && r.launches == 1,
                "real fused launch receipt");
    }

    void parity(DeviceContext& device) {
        // Rejected dispatch happens before eligibility checks or any kernel launch.
        const auto fallback = mr::try_fused(input, post, fast_r, gain, fast_y, 90, device.stream);
        require(fallback.route == mr::Route::DeviceFallback && fallback.launches == 0 &&
                fused_residual.read() == original && fused_next.read() == untouched, "fallback touched device storage");
        auto alias = fast_r;
        bool rejected = false;
        try { (void)mr::try_fused(input, post, fast_r, gain, alias, 120, device.stream); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "same residual and next output was not rejected");
        baseline(device.stream);
        fused(device.stream);
        device.synchronize();
        const auto a = warm_residual.read(), b = fused_residual.read();
        const auto u = warm_next.read(), v = fused_next.read();
        for (std::size_t i = 0; i < n; ++i) {
            if (a[i] != b[i] || u[i] != v[i]) {
                std::cerr << "row=" << i / h << " feature=" << i % h
                          << " residual ref=" << a[i] << " fused=" << b[i]
                          << " next ref=" << u[i] << " fused=" << v[i] << '\n';
                throw std::runtime_error("bit-exact residual or normalized next output differs from actual eager operators");
            }
        }
        for (std::size_t i = n; i < n + 19; ++i) {
            require(a[i] == guard && b[i] == guard && u[i] == guard && v[i] == guard, "kernel crossed live row extent");
        }
    }

    // --ablate against FP64: residual' = bf16(residual + y - alpha (d . y) d) over the represented y (the plain norm's BF16
    // output) and d. Criterion (pointwise): one BF16 rounding, 2^-8 |ref|, beside the FP32 dot's, product's and sum's
    // error, (n + 8) 2^-24 alpha |d| sum |d y| + 2^-22 (|residual| + |y|). `next` is the plain norm of the new residual.
    // With a lane switch, the rows of a lane that is off keep the plain instance's bits.
    void cut(DeviceContext& device) {
        const int rows = static_cast<int>(input.ne[1]);
        std::vector<float> direction(h);
        double norm = 0;
        for (std::uint32_t i = 0; i < h; ++i) {
            direction[i] = static_cast<float>(static_cast<int>(pseudo(i + 77u) % 201u) - 100);
            norm += static_cast<double>(direction[i]) * direction[i];
        }
        for (float& d : direction) { d = static_cast<float>(d / std::sqrt(norm)); }
        DeviceWords on_device(2 * h), switches(16);
        Words raw(2 * h);
        std::memcpy(raw.data(), direction.data(), raw.size() * sizeof(std::uint16_t));
        on_device.set(raw);
        // Lanes of `width` rows in slots 5 and 2; slot 5 is cut, slot 2 not. Bytes first, then the slots' words.
        const int lanes = rows % 2 == 0 ? 2 : 1, width = rows / lanes;
        Words packed(16, 0);
        auto* const bytes = reinterpret_cast<std::uint8_t*>(packed.data());
        bytes[5]          = 1;
        const std::array<std::int32_t, 2> slots{5, 2};
        std::memcpy(bytes + 8, slots.data(), sizeof(slots));
        switches.set(packed);
        ops::DirectionCut plan;
        plan.direction = static_cast<const float*>(on_device.view(h, 1).data);
        plan.alpha     = 1.375F;

        reset();
        baseline(device.stream);
        device.synchronize();
        const auto y = staged.read(), plain = warm_residual.read();
        DeviceWords again(n);
        Tensor expected_next = again.view(h, rows);
        for (const bool switched : {false, true}) {
            if (switched) {
                plan.lane_on = static_cast<const std::uint8_t*>(switches.view(16, 1).data);
                plan.slots   = reinterpret_cast<const std::int32_t*>(plan.lane_on + 8);
                plan.width   = width;
            }
            reset();
            const auto r = mr::try_fused(input, post, fast_r, gain, fast_y, 120, device.stream, plan);
            require(r.route == mr::Route::Fused && r.launches == 1, "cut launch receipt");
            ops::rmsnorm(fast_r, gain, mr::kNextEps, true, expected_next, device.stream);
            device.synchronize();
            const auto got = fused_residual.read(), next = fused_next.read(), reference = again.read();
            bool moved = false;
            for (int row = 0; row < rows; ++row) {
                const std::size_t base = static_cast<std::size_t>(row) * h;
                const bool active      = !switched || row / width == 0;
                double dot = 0, size = 0;
                for (int i = 0; i < h; ++i) {
                    const double product = static_cast<double>(direction[i]) * fp32(y[base + i]);
                    dot += product;
                    size += std::abs(product);
                }
                for (int i = 0; i < h; ++i) {
                    const std::size_t at = base + i;
                    require(next[at] == reference[at], "the cut instance's next norm differs from the plain norm of its residual");
                    if (!active) {
                        require(got[at] == plain[at], "a lane that is off was cut");
                        continue;
                    }
                    const double before = fp32(original[at]), add = fp32(y[at]);
                    const double want   = before + add - plan.alpha * dot * direction[i];
                    const double limit  = std::ldexp(std::abs(want), -8) +
                                         std::ldexp((h + 8) * plan.alpha * std::abs(direction[i]) * size, -24) +
                                         std::ldexp(std::abs(before) + std::abs(add), -22);
                    if (!(std::abs(fp32(got[at]) - want) <= limit)) {
                        std::cerr << "rows=" << rows << " switched=" << switched << " row=" << row << " feature=" << i
                                  << " residual=" << before << " y=" << add << " d=" << direction[i] << " dot=" << dot
                                  << " cut=" << fp32(got[at]) << " plain=" << fp32(plain[at]) << " reference=" << want
                                  << " limit=" << limit << '\n';
                        throw std::runtime_error("the cut residual misses its FP64 reference");
                    }
                    moved = moved || got[at] != plain[at];
                }
            }
            require(moved, "the cut changed nothing");
            for (std::size_t i = n; i < n + 19; ++i) { require(got[i] == guard && next[i] == guard, "the cut crossed its rows"); }
        }
        for (const float alpha : {-1.F, 4.5F}) {
            plan.alpha    = alpha;
            bool rejected = false;
            try { (void)mr::try_fused(input, post, fast_r, gain, fast_y, 120, device.stream, plan); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "an alpha outside (0, 4] was accepted");
        }
    }

    // `next` as the activations of the projection behind it, beside the same values: the bytes of that projection's own encoder.
    void encoded(DeviceContext& device) {
        namespace od    = infernix::ops::detail;
        using Form      = mr::NextPlanes::Form;
        const int rows  = static_cast<int>(input.ne[1]);
        const auto want = [&] {
            reset();
            fused(device.stream);
            device.synchronize();
            return std::pair{fused_residual.read(), fused_next.read()};
        }();
        Weight calibrated;
        calibrated.k                   = h;
        calibrated.input_scale_divisor = 5.25F;
        const std::size_t bytes = std::max({od::nvfp4_column_terms_bytes(rows, h, od::kNvfp4FineTerms), od::nvfp4_a4_workspace_capacity_bytes(rows, h),
                                            od::nvfp4_f16_columns_bytes(rows, h), od::nvfp4_term_records_bytes(rows, h),
                                            infernix::ops::q8_g128_planes_bytes(h, rows, infernix::ops::Q8G128Input::Bits16)});
        const DeviceBuffer fused_planes(bytes), own(bytes);
        for (const Form form : {Form::Terms, Form::TiledTerms, Form::Codes, Form::Fixed16, Form::Fixed8, Form::FineTerms, Form::TiledFineTerms, Form::F16, Form::Records}) {
            const bool fine  = form == Form::FineTerms || form == Form::TiledFineTerms;
            const bool fixed = form == Form::Fixed16 || form == Form::Fixed8;
            const auto input_bits = form == Form::Fixed16 ? infernix::ops::Q8G128Input::Bits16 : infernix::ops::Q8G128Input::Bits8;
            CUDA_CHECK(cudaMemset(fused_planes.p, 0, bytes));
            CUDA_CHECK(cudaMemset(own.p, 0, bytes));
            CUDA_CHECK(cudaDeviceSynchronize()); // the kernels run on another stream
            const auto planes = [&](const DeviceBuffer& in) {
                WorkspaceArena arena(DeviceSpan{in.p, in.bytes});
                mr::NextPlanes out;
                out.form = form;
                if (fixed) {
                    out.fixed = infernix::ops::q8_g128_planes(arena, h, rows, input_bits);
                } else if (form == Form::Codes) {
                    out.codes = od::allocate_nvfp4_a4_workspace(arena, rows, h), out.divisor = calibrated.input_scale_divisor;
                } else if (form == Form::F16) {
                    out.f16 = od::allocate_nvfp4_f16_columns(arena, rows, h, 0.25F);
                } else if (form == Form::Records) {
                    out.records = od::allocate_nvfp4_term_records(arena, rows, h);
                } else {
                    out.terms = od::allocate_nvfp4_column_terms(arena, rows, h, fine ? od::kNvfp4FineTerms : od::kNvfp4ColumnTerms);
                }
                return out;
            };
            reset();
            (void)mr::try_fused(input, post, fast_r, gain, fast_y, 120, device.stream, {}, planes(fused_planes));
            const auto other = planes(own);
            if (fixed) {
                infernix::ops::q8_g128_encode(fast_y, other.fixed, input_bits, device.stream);
            } else if (form == Form::Codes) {
                od::launch_nvfp4_a4_quantize(fast_y, calibrated, other.codes, od::Nvfp4ScaleLayout::RowMajor, device.stream, true);
            } else if (form == Form::F16) {
                od::encode_nvfp4_f16_columns(fast_y, other.f16, device.stream);
            } else if (form == Form::Records) {
                od::encode_nvfp4_term_records(fast_y, other.records, 0.F, device.stream);
            } else {
                od::encode_nvfp4_column_terms(fast_y, other.terms, form == Form::Terms || form == Form::FineTerms ? od::Nvfp4ScaleLayout::RowMajor : od::kNvfp4ColumnTermsTiled, 0.F, device.stream);
            }
            device.synchronize();
            require(fused_residual.read() == want.first && fused_next.read() == want.second, "the encoding instance changed the residual or the norm");
            std::vector<std::uint8_t> a(bytes), b(bytes);
            CUDA_CHECK(cudaMemcpy(a.data(), fused_planes.p, bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), own.p, bytes, cudaMemcpyDeviceToHost));
            require(a == b, "the residual kernel's planes differ from the projection's own encoder's");
            require(std::ranges::any_of(a, [](std::uint8_t v) { return v != 0; }), "the residual kernel wrote no planes");
        }
    }

    void bench(DeviceContext& device) {
        constexpr unsigned repeats = 96;
        CudaEventTimer clock(device);
        std::cout << "width=" << input.ne[1] << " CUDA us/boundary ABBA:";
        for (bool use_fast : std::array{false, true, true, false}) {
            reset();
            clock.start();
            for (unsigned i = 0; i < repeats; ++i) {
                if (use_fast) { fused(device.stream); }
                else { baseline(device.stream); }
            }
            const auto elapsed = clock.stop_ms();
            std::cout << ' ' << (use_fast ? "fused=" : "eager=") << 1000.F * elapsed / repeats;
        }
        std::cout << '\n';
    }
};

bool enabled(const char* name) {
    const char* s = std::getenv(name);
    return s && std::string_view(s) == "1";
}
} // namespace

int main() {
    try {
        host_contract();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) { return 77; }
        DeviceContext device;
        if (device.compute_capability() != 120) { return 77; }
        for (int rows : {1, 2, 4, 5, 8, 9, 16, 31, 32, 100, 128}) {
            Scenario s(rows);
            s.parity(device);
            s.cut(device);
            s.encoded(device);
            if (enabled("INFERNIX_BENCH_MUSE_RESIDUAL_RMS_FUSED")) { s.bench(device); }
        }
        std::cout << "PASS: Muse fused residual/next RMS bit-exact to three eager CUDA operators\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
