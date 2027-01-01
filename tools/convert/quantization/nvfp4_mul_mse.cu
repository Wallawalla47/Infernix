// Offline BF16 -> nvfp4_mul. A warp scores two ranges of 32 scales for one K16 group.
// All decisions are against the stored FP32 multiplier, including rounding boundaries.
__device__ __forceinline__ double e4m3(int word) {
    int e = word >> 3;
    return e == 0 ? word * (1.0 / 512) : __uint_as_float(((e + 120) << 23) | ((word & 7) << 20));
}

extern "C" __global__ void nvfp4_mul_mse(const unsigned short* values, const float* multipliers,
                                         unsigned char* codes, unsigned char* scales,
                                         int groups_per_matrix, int groups) {
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (group >= groups) return;
    const int lane = threadIdx.x & 31;
    const int index = 16 * group + (lane & 15);
    const int raw = values[index];
    const float a = __uint_as_float((raw & 0x7fff) << 16);
    const double multiplier = multipliers[group / groups_per_matrix];
    float largest = a;
    #pragma unroll
    for (int mask = 8; mask; mask >>= 1)
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, mask));
    if (largest <= multiplier / 2048.0) {
        if (lane < 16) codes[index] = 0;
        if (lane == 0) scales[group] = largest == 0 ? 0 : 1;
        return;
    }

    // Let A = largest / multiplier. A scale >= 4A rounds everything to zero.
    // A scale <= A/30 incurs >= (4A/5)^2 on the largest value alone. When
    // such a scale exists, the first scale >= A/6 is < A/5 (adjacent positive
    // words there differ by at most 6/5), so its 16 squared errors sum to less.
    // Thus at most 8 binades, starting at exponent floor(log2 A) - 5, suffice.
    const int first = max(1, (ilogb(largest / multiplier) + 2) * 8);
    const double norm = ldexp(1.0, -ilogb((double)largest));
    const double m = multiplier * norm;
    const float x = (float)(a * norm);
    double best = 1e100;
    int winner = 0;
    #pragma unroll
    for (int offset = 0; offset < 64; offset += 32) {
        const int word = min(126, first + lane + offset);
        const double s = e4m3(word);
        const double step = m * s;
        // Directed FP32 thresholds give exact comparisons against the FP32 input.
        const float t0 = __double2float_rd(step * 0.25);
        const float t1 = __double2float_ru(step * 0.75);
        const float t2 = __double2float_rd(step * 1.25);
        const float t3 = __double2float_ru(step * 1.75);
        const float t4 = __double2float_rd(step * 2.5);
        const float t5 = __double2float_ru(step * 3.5);
        const float t6 = __double2float_rd(step * 5.0);
        float dot = 0;
        int squares = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = __shfl_sync(0xffffffff, x, j);
            const int l = (v > t0) + (v >= t1) + (v > t2) + (v >= t3)
                        + 2 * ((v > t4) + (v >= t5)) + 4 * (v > t6); // twice the E2M1 magnitude
            squares += l * l;
            dot += v * l;
        }
        // Drop sum(x^2), scale by 4/m. Nonzero contributions have v > step/4
        // and largest*norm < 64*step. Summing sixteen 8-bit significands times
        // 4-bit integers over that range is exact in FP32. m, s and squares have
        // <=24, 4 and 12 significant bits, leaving room for the final s in FP64.
        const double cost = s * (step * squares - 4.0 * dot);
        if (cost < best) {
            best = cost;
            winner = word;
        }
    }
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        const double other = __shfl_xor_sync(0xffffffff, best, mask);
        const int word = __shfl_xor_sync(0xffffffff, winner, mask);
        if (other < best || (other == best && word < winner)) {
            best = other;
            winner = word;
        }
    }
    if (lane == 0) scales[group] = winner;
    if (lane < 16) {
        const double step = m * e4m3(winner);
        int code = (x > step * 0.25) + (x >= step * 0.75) + (x > step * 1.25) + (x >= step * 1.75)
                 + (x > step * 2.5) + (x >= step * 3.5) + (x > step * 5);
        codes[index] = code | ((raw & 0x8000) && code ? 8 : 0);
    }
}
