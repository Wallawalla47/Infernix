#include "models/muse_glimmer/vision/packed_linear.h"
#include "ops/common/canonical_math.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace infernix;
using namespace infernix::models::muse_glimmer::vision;
namespace canon = infernix::ops::canon;

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}
void require(bool value, const char* why) { if (!value) { throw std::runtime_error(why); } }
template<class T> struct Storage {
    T* p{};
    explicit Storage(std::size_t n) {
        void* dst = nullptr;
        check(cudaMalloc(&dst, n * sizeof(T)));
        p = static_cast<T*>(dst);
    }
    ~Storage() { (void)cudaFree(p); }
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
};
struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { (void)cudaStreamDestroy(s); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

void qualify_shape(int n, int k, cudaStream_t stream) {
    constexpr std::size_t max_t = 65;
    const auto G = k / 32;
    const std::size_t nw = n * std::size_t(k), ns = n * std::size_t(G);
    Storage<std::uint8_t> packed(nw + ns);
    Storage<std::uint16_t> x(k * max_t), bias(n), y(n * max_t + 17), fallback(n * max_t);
    std::vector<std::uint8_t> host(nw + ns);
    std::vector<std::uint16_t> in(k * max_t), beta(n), out(n * max_t + 17), ref(n * max_t);
    Weight w;
    w.payload = packed.p;
    w.payload_bytes = nw + ns;
    w.qdata = packed.p;
    w.scales = packed.p + nw;
    w.qtype = QType::FP8_E4M3FN_G32_E8M0;
    w.layout = QuantLayout::G32ScaleRows16;
    w.scale_dtype = DType::U8;
    w.group_size = w.group = 32;
    w.ndim = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.scale_ne[0] = 16; w.scale_ne[1] = G; w.scale_ne[2] = n / 16;
    w.scale_nb[0] = 1; w.scale_nb[1] = 16; w.scale_nb[2] = 16 * G;
    const auto work_bytes = packed_linear_cuda_workspace(w, max_t, MxActivation::DynamicE4M3);
    Storage<std::byte> work(work_bytes);
    const std::span scratch(work.p, work_bytes);

    const auto scale_at = [=](int r, int g) { return ((r / 16) * G + g) * 16 + r % 16; };
    const auto code = [](int r, int g, int j) {
        return static_cast<std::uint8_t>(0x30U + ((3 * r + 7 * g + j) & 7U) + (((r + 2 * g + j) & 1U) << 7));
    };
    const auto v = [](int t, int g, int j) {
        const int j0 = (t + g * 3) & 15, j1 = 16 + ((t * 7 + g) & 15);
        const auto val = std::ldexp(1.0F, (t + g) % 5 - 2);
        if (j == j0) { return val; }
        if (j == j1) { return -0.5F * val; }
        return 0.0F;
    };
    for (int r = 0; r < n; ++r) {
        beta[r] = canon::f32_to_bf16_rn(std::ldexp(float(r % 7 - 3), -6));
        for (int g = 0; g < G; ++g) {
            host[nw + scale_at(r,g)] = static_cast<std::uint8_t>(125 + (r + g) % 5);
            for (int j = 0; j < 32; ++j) { host[std::size_t(r) * k + 32*g + j] = code(r,g,j); }
        }
    }
    for (int t = 0; t < static_cast<int>(max_t); ++t) {
        for (int g = 0; g < G; ++g) {
            for (int j = 0; j < 32; ++j) { in[std::size_t(t) * k + 32*g + j] = canon::f32_to_bf16_rn(v(t,g,j)); }
        }
    }
    check(cudaMemcpyAsync(packed.p, host.data(), host.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(x.p, in.data(), in.size()*2, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(bias.p, beta.data(), beta.size()*2, cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));

    // Values occupy a short power-of-two lattice: CPU double products and the two
    // independently ordered FP32 reductions should all reach the same BF16 word.
    for (unsigned tokens : {1U,7U,8U,9U,16U,17U,31U,32U,33U,65U}) {
        const auto live = n * std::size_t(tokens);
        const auto* b = tokens % 2 ? bias.p : nullptr;
        check(cudaMemsetAsync(y.p, 0xA7, out.size()*2, stream));
        require(try_packed_vision_mxfp8_sm120a(w, x.p, b, y.p, tokens, MxActivation::DynamicE4M3, scratch, stream),
                "explicit SM120a candidate did not admit supported shape");
        packed_linear_cuda(w, x.p, b, fallback.p, tokens, MxActivation::DynamicE4M3, scratch, stream);
        check(cudaMemcpyAsync(out.data(), y.p, out.size()*2, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(ref.data(), fallback.p, live*2, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        require(std::ranges::all_of(std::span(out).subspan(live), [](auto xw){ return xw == 0xA7A7; }),
                "candidate wrote past token tail");
        require(std::ranges::equal(std::span(out).first(live), std::span(ref).first(live)), "Tensor Core differs from scalar lattice");
        for (unsigned t = 0; t < tokens; ++t) {
            for (int r : {0, 7, 8, 15, 16, 63, 64, n/3-1, n/3, n-1}) {
                double z = b ? canon::bf16_to_f32(beta[r]) : 0.0;
                for (int g = 0; g < G; ++g) {
                    for (int j : {(int(t)+g*3)&15, 16+((int(t)*7+g)&15)}) {
                        const auto c = code(r,g,j);
                        const int exponent = int(host[nw + scale_at(r,g)]) - 127;
                        const double q = std::ldexp(double(canon::e4m3_value(c & 127)) * ((c & 128) ? -1.0 : 1.0), exponent);
                        z += q * double(v(t,g,j));
                    }
                }
                require(out[std::size_t(t)*n + r] == canon::f32_to_bf16_rn(static_cast<float>(z)),
                        "sm120a output disagreeing with independent CPU lattice oracle");
            }
        }
    }
    std::cout << "native SM120a exact lattice [" << n << ',' << k << "] and tile tails passed\n";
}
} // namespace

int main() {
    Weight bogus;
    bogus.qtype = QType::NVFP4_MUL; bogus.n = 8960; bogus.k = 1536;
    require(!try_packed_vision_mxfp8_sm120a(bogus, nullptr, nullptr, nullptr, 1, MxActivation::A16Reference, {}, nullptr),
            "A16/W4A16 was eligible for dynamic MXFP8");
    bogus.qtype = QType::FP8_E4M3FN_G32_E8M0; bogus.n = 1536;
    bool rejected = false;
    try { (void)try_packed_vision_mxfp8_sm120a(bogus, nullptr, nullptr, nullptr, 1, MxActivation::DynamicE4M3, {}, nullptr); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "malformed official-shape weight was not rejected before CUDA");
    const auto* opted_in = std::getenv("INFERNIX_RUN_MUSE_VISION_MX_TC_DIAGNOSTIC");
    if (!opted_in || std::string_view(opted_in) != "1") {
        std::cout << "SKIP: private Muse MXFP8 Tensor Core device qualification has not been requested\n";
        return 77;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) { return 77; }
    int dev = 0, major = 0, minor = 0;
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    if (major != 12 || minor != 0) { return 77; }

    const Stream stream;
    qualify_shape(4608, 1536, stream.s);
    qualify_shape(1536, 1536, stream.s);
    qualify_shape(1536, 8960, stream.s);
}
