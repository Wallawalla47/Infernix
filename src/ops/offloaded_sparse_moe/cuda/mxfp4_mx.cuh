// Nano MXFP4 weight x MXFP8 or MXFP4 activation. Included by nvfp4_pass.cu.
// Each warp owns a whole 32-channel h group and encodes it before
// publishing any of its codes.
// No precision choice depends on the length or placement of a job.
namespace nano_mx {

constexpr int kWarpsPerBlock = 4;
constexpr int kH = 4096, kX = 768;
template <bool A4>
constexpr int kPitch = kH / (A4 ? 2 : 1) + kH / 32;

// One scale fits the whole block without clipping. Code zero
// flushes the group. 6 = 1.5 * 2^2, halfway ties round to even
// in the E2M1 converter. Pair channels 16 apart to match the
// identical K permutation applied to both operands of each MMA.
__device__ __forceinline__ int exponent4(unsigned peak) {
    return max(0, static_cast<int>(peak >> 7) - 2 + ((peak & 127U) > 64));
}

__device__ __forceinline__ std::uint8_t encode4(unsigned a, unsigned b, int e) {
    const float inv = __uint_as_float((254U - e) << 23);
    return e ? static_cast<std::uint8_t>(canon::e2m1_pair(__uint_as_float(a << 16) * inv,
                                                          __uint_as_float(b << 16) * inv)) : 0;
}

// Sixteen lanes encode one token group. No padded groups.
__global__ void encode_x4(const bf16* x, std::uint8_t* codes, std::uint8_t* scales) {
    const int group = blockIdx.x * 8 + threadIdx.x / 16;
    const int i = threadIdx.x % 16;
    const unsigned a = __bfloat16_as_ushort(x[group * 32 + i]);
    const unsigned b = __bfloat16_as_ushort(x[group * 32 + i + 16]);
    unsigned peak = max(a & 0x7fffU, b & 0x7fffU);
#pragma unroll
    for (int mask = 1; mask < 16; mask *= 2) {
        peak = max(peak, __shfl_xor_sync(0xffffffffU, peak, mask));
    }
    const int e = exponent4(peak);
    codes[group * 16 + i] = encode4(a, b, e);
    if (!i) { scales[group] = static_cast<std::uint8_t>(e); }
}

void prepare4(const Tensor& x, std::uint8_t* codes, cudaStream_t stream) {
    static_assert(kX % (8 * 32) == 0);
    const auto columns = static_cast<unsigned>(x.ne[1]);
    encode_x4<<<columns * (kX / 256), 128, 0, stream>>>(static_cast<const bf16*>(x.data), codes,
                                                         codes + columns * (kX / 2));
    check_launch("MXFP4 activation");
}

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
    const std::int32_t* flags; // the jobs the CPU takes (null: none): they have no record
    const std::uint8_t* x;
    const std::uint8_t* x_scales;
    std::uint8_t* h;
    bf16* y;
    int base, top_k;
    PassPhase phase;
};

// The four values in a lane belong to rows i,i+8,i+16,i+24
// of one 32-channel block. Lanes 4 apart share the same token.
template <bool A4, bool kLora>
__device__ __forceinline__ void write_group(std::uint8_t* dst, int row, int i, const ExpertLoraHook& lora, int entry,
                                             const std::uint16_t* relu2, float a, float b, float c, float d) {
    const auto read = [&](float f, int at) {
        const std::uint16_t up = __bfloat16_as_ushort(__float2bfloat16_rn(f));
        if constexpr (kLora) {
            if (dst == nullptr) { return 0U; } // no such entry; its lanes only take part in the reduction
        }
        return static_cast<unsigned>(expert_lora::table_activation<kLora>(lora, entry, at, up, relu2));
    };
    const unsigned x0 = read(a, row + i), x1 = read(b, row + i + 8), x2 = read(c, row + i + 16), x3 = read(d, row + i + 24);
    unsigned peak = max(max(x0, x1), max(x2, x3));
#pragma unroll
    for (int mask = 4; mask <= 16; mask *= 2) {
        peak = max(peak, __shfl_xor_sync(0xffffffffU, peak, mask));
    }
    if constexpr (A4) {
        const int e = exponent4(peak);
        if (dst) {
            if (!i) { dst[kH / 2 + row / 32] = static_cast<std::uint8_t>(e); }
            dst[row / 2 + i] = encode4(x0, x2, e);
            dst[row / 2 + i + 8] = encode4(x1, x3, e);
        }
        return;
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

// Unit words carry two rows in their low and high nibbles.
// Collect the two halves of K32 for one row into each word,
// keeping the matching input pair order (0,16,1,17,...).
template <bool A4>
__device__ __forceinline__ void dot(float (&v)[4], const std::uint8_t* unit, const unsigned* x,
                                    const std::uint8_t* sx, int i, int q) {
    const int scale = 256 + (q & 1) * 8 + i;
    const auto* pair = reinterpret_cast<const unsigned*>(unit) + 8 * q + i;
    const unsigned a = pair[0], b = pair[32];
    if constexpr (A4) {
        const unsigned c = pair[68], d = pair[100];
        constexpr unsigned lo = 0x0f0f0f0fU;
        const auto bottom = [](unsigned u, unsigned w) { return (u & lo) | ((w & lo) << 4); };
        const auto top = [](unsigned u, unsigned w) { return ((u >> 4) & lo) | (w & ~lo); };
        const unsigned sw = unit[scale] | (unit[272 + scale] << 8);
        mma_mxfp4_ue8m0(v[0], v[1], v[2], v[3], bottom(a, b), top(a, b), bottom(c, d), top(c, d),
                         x[0], x[4], sw, sx[0] | (sx[1] << 8));
    } else {
        mma_fp8_e4m3_scaled(v[0], v[1], v[2], v[3], expand(a), expand(a >> 4), expand(b), expand(b >> 4),
                            x[0], x[4], unit[scale], sx[0]);
    }
}

// A is the expert's 16-row group, B is eight entries. The record's
// packed words are already ordered as MMA quads, with the two row
// halves sharing a byte. K32 or K64 steps always accumulate in ascending K.
template <bool Up, bool A4, bool kLora = false>
__global__ void __launch_bounds__(32 * kWarpsPerBlock) product(Arguments p) {
    constexpr int rows = Up ? 32 : 16;
    constexpr int groups = (Up ? kX : kH) / 32;
    constexpr int divisor = A4 ? 2 : 1;
    const int job = p.base + blockIdx.y;
    if (job >= *p.dispatch.job_count || (p.flags != nullptr && p.flags[job] != 0)) { return; }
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
        const auto* input = Up ? p.x + static_cast<std::size_t>(token) * (kX / divisor)
                               : p.h + static_cast<std::size_t>(token) * kPitch<A4>;
        const auto* ex = Up ? p.x_scales + token * groups : input + kH / divisor;
        float acc[rows / 16][4]{};
#pragma unroll 4
        for (int g = 0; g < groups; g += divisor) {
            const auto* x = reinterpret_cast<const unsigned*>(input) + (8 / divisor) * g + q;
#pragma unroll
            for (int f = 0; f < rows / 16; ++f) {
                const auto* unit = matrix + (f * groups + g) * 272;
                dot<A4>(acc[f], unit, x, ex + g, i, q);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = c + 2 * q + j;
            const int dst = first + col;
            if constexpr (Up) {
                // All lanes participate in the exponent reduction,
                // including columns whose stores are masked off.
                write_group<A4, kLora>(col < count ? p.h + static_cast<std::size_t>(dst) * kPitch<A4> : nullptr,
                            row, i, p.source.lora, kLora && col < count ? p.dispatch.entries[dst] : 0, p.source.ggml.relu2, acc[0][j], acc[0][j + 2], acc[1][j], acc[1][j + 2]);
            } else if (col < count) {
                auto* out = p.y + static_cast<std::size_t>(p.dispatch.entries[dst]) * kX + row + i;
                out[0] = __float2bfloat16_rn(acc[0][j]);
                out[8] = __float2bfloat16_rn(acc[0][j + 2]);
            }
        }
    }
}

template <bool A4>
void launch(const Arguments& p, int jobs, int columns, cudaStream_t stream, PassPart part) {
    const int slices = std::min(16, 1 + (columns * p.top_k - 1) / (8 * 512));
    constexpr int threads = 32 * kWarpsPerBlock;
    if (part != PassPart::Down) {
        with_expert_lora(p.source, [&]<bool kLora>() { product<true, A4, kLora><<<dim3(kH / (32 * kWarpsPerBlock), jobs, slices), threads, 0, stream>>>(p); });
        check_launch("MXFP4 grouped up");
    }
    if (part != PassPart::GateUp) {
        product<false, A4><<<dim3(kX / (16 * kWarpsPerBlock), jobs, slices), threads, 0, stream>>>(p);
        check_launch("MXFP4 grouped down");
    }
}

} // namespace nano_mx
