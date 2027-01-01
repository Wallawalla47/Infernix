// Offline BF16 -> FP8. Score one stored scale per block without materializing
// 128 copies of a tile. Inputs and scales share a power-of-two normalization.
extern "C" __global__ void fp8_b128_errors(const float* tiles, const float* steps, double* errors) {
    const int tid = threadIdx.x;
    const float* tile = tiles + (blockIdx.x / 128) * 16384;
    const float step = steps[blockIdx.x];
    double cost = 0;
    #pragma unroll 4
    for (int i = tid; i < 16384; i += 256) {
        const float x = fabsf(tile[i]);
        const float v = fminf(448.0f, __fdiv_rn(x, step));
        // E4M3FN rounds to three fraction bits, with a fixed 2^-9
        // spacing below 2^-6. BF16 operands make every midpoint exact.
        const unsigned bits = __float_as_uint(v);
        const float q = v < 0x1p-6f ? rintf(v * 512) * (1.0f / 512)
            : __uint_as_float((bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u);
        const float delta = x - q * step;
        cost += double(delta * delta);
    }
    __shared__ double warps[8];
    for (int mask = 16; mask; mask >>= 1)
        cost += __shfl_down_sync(0xffffffff, cost, mask);
    if ((tid & 31) == 0) warps[tid >> 5] = cost;
    __syncthreads();
    if (tid == 0) {
        double sum = 0;
        for (int w = 0; w < 8; ++w) sum += warps[w];
        errors[blockIdx.x] = sum;
    }
}
