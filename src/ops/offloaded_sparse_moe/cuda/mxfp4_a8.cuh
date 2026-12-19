// Nano MXFP4 weight x MXFP8 activation. Included by nvfp4_pass.cu.
// The input plane comes from mxfp8_activation. Each warp owns a whole
// 32-channel h group and encodes it before publishing any of its codes.
// No precision choice depends on the length or placement of a job.
namespace nano_a8 {

constexpr int kWarpsPerBlock = 4;
constexpr int kH = 4096, kX = 768;
constexpr int kPitch = kH + kH / 32;

// E2M1 values are exact E4M3 values. Translate four low nibbles
// with one LUT permutation and restore the four sign bits.
__device__ __forceinline__ unsigned expand(unsigned v) {
    const unsigned indices = v & 0x07070707U;
    const unsigned pairs = (indices | (indices >> 4)) & 0x00ff00ffU;
    return __byte_perm(0x3c383000U, 0x4c484440U, pairs | (pairs >> 8)) | ((v & 0x08080808U) << 4);
}

struct Arguments {
    MoeDispatch dispatch;
    MoeExpertSource source;
    const std::uint8_t* const* job_records;
    const std::uint8_t* x;
    const std::uint8_t* x_scales;
    std::uint8_t* h;
    bf16* y;
    int base, top_k;
    PassPhase phase;
};

// The four values in a lane belong to rows i,i+8,i+16,i+24
// of one 32-channel block. Lanes 4 apart share the same token.
__device__ __forceinline__ void write_group(std::uint8_t* dst, int row, int i,
                                             const std::uint16_t* relu2, float a, float b, float c, float d) {
    const auto read = [=](float f) {
        return static_cast<unsigned>(__ldg(relu2 + __bfloat16_as_ushort(__float2bfloat16_rn(f))));
    };
    const unsigned x0 = read(a), x1 = read(b), x2 = read(c), x3 = read(d);
    unsigned peak = max(max(x0, x1), max(x2, x3));
#pragma unroll
    for (int mask = 4; mask <= 16; mask *= 2) {
        peak = max(peak, __shfl_xor_sync(0xffffffffU, peak, mask));
    }
    // Dynamic scale of the rounded, nonnegative activation. The
    // threshold is 448 = 1.75 * 2^8. Exponent zero flushes the group.
    const int e = max(0, static_cast<int>(peak >> 7) - 8 + ((peak & 127U) > 96));
    const float inv = __uint_as_float((254U - e) << 23);
    const auto encode = [=](unsigned u, unsigned v) {
        const float2 pair = make_float2(__uint_as_float(u << 16) * inv, __uint_as_float(v << 16) * inv);
        return e ? static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3)) : 0U;
    };
    const unsigned lo = encode(x0, x1), hi = encode(x2, x3);
    if (dst) {
        if (!i) { dst[kH + row / 32] = static_cast<std::uint8_t>(e); }
        dst[row + i]      = static_cast<std::uint8_t>(lo);
        dst[row + i + 8]  = static_cast<std::uint8_t>(lo >> 8);
        dst[row + i + 16] = static_cast<std::uint8_t>(hi);
        dst[row + i + 24] = static_cast<std::uint8_t>(hi >> 8);
    }
}

// A is the expert's 16-row group, B is eight entries. The record's
// packed words are already ordered as MMA quads, with the two row
// halves sharing a byte. K32 steps always accumulate in ascending K.
template <bool Up>
__global__ void __launch_bounds__(32 * kWarpsPerBlock) product(Arguments p) {
    constexpr int rows = Up ? 32 : 16;
    constexpr int groups = (Up ? kX : kH) / 32;
    const int job = p.base + blockIdx.y;
    if (job >= *p.dispatch.job_count) { return; }
    const int expert = p.dispatch.jobs[job];
    const auto* record = pass_record(p.phase, p.source, expert, p.job_records, job);
    if (!record) { return; }
    const int first = p.dispatch.offsets[expert];
    const int count = p.dispatch.offsets[expert + 1] - first;
    const int row = rows * (blockIdx.x * kWarpsPerBlock + threadIdx.x / 32);
    const auto* matrix = record + (Up ? 0 : Mxfp4Geometry::kUpBytes) + row / 16 * groups * 272;
    const int lane = threadIdx.x % 32;
    const int i = lane / 4, q = lane % 4;
    for (int c = blockIdx.z * 8; c < count; c += gridDim.z * 8) {
        // Supply a valid entry even to inactive tensor-core lanes.
        const int entry = first + min(c + i, count - 1);
        const int token = Up ? p.dispatch.entries[entry] / p.top_k : entry;
        const auto* input = Up ? p.x + static_cast<std::size_t>(token) * kX
                               : p.h + static_cast<std::size_t>(token) * kPitch;
        const auto* ex = Up ? p.x_scales + token * groups : input + kH;
        float acc[rows / 16][4]{};
#pragma unroll 4
        for (int g = 0; g < groups; ++g) {
            const auto* x = reinterpret_cast<const unsigned*>(input) + 8 * g + q;
            const unsigned x0 = x[0], x1 = x[4], sx = ex[g];
#pragma unroll
            for (int f = 0; f < rows / 16; ++f) {
                const auto* unit = matrix + (f * groups + g) * 272;
                const auto* pair = reinterpret_cast<const unsigned*>(unit) + 8 * q + i;
                const unsigned a = pair[0], b = pair[32];
                const unsigned sw = unit[256 + (lane & 1) * 8 + i];
                auto& v = acc[f];
                mma_fp8_e4m3_scaled(v[0], v[1], v[2], v[3], expand(a), expand(a >> 4),
                                    expand(b), expand(b >> 4), x0, x1, sw, sx);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = c + 2 * q + j;
            const int dst = first + col;
            if constexpr (Up) {
                // All lanes participate in the exponent reduction,
                // including columns whose stores are masked off.
                write_group(col < count ? p.h + static_cast<std::size_t>(dst) * kPitch : nullptr,
                            row, i, p.source.ggml.relu2, acc[0][j], acc[0][j + 2], acc[1][j], acc[1][j + 2]);
            } else if (col < count) {
                auto* out = p.y + static_cast<std::size_t>(p.dispatch.entries[dst]) * kX + row + i;
                out[0] = __float2bfloat16_rn(acc[0][j]);
                out[8] = __float2bfloat16_rn(acc[0][j + 2]);
            }
        }
    }
}

void launch(const Arguments& p, int jobs, int columns, cudaStream_t stream, PassPart part) {
    const int slices = std::min(16, 1 + (columns * p.top_k - 1) / (8 * 512));
    constexpr int threads = 32 * kWarpsPerBlock;
    if (part != PassPart::Down) {
        product<true><<<dim3(kH / (32 * kWarpsPerBlock), jobs, slices), threads, 0, stream>>>(p);
        check_launch("MXFP4 x MXFP8 up");
    }
    if (part != PassPart::GateUp) {
        product<false><<<dim3(kX / (16 * kWarpsPerBlock), jobs, slices), threads, 0, stream>>>(p);
        check_launch("MXFP4 x MXFP8 down");
    }
}

} // namespace nano_a8
