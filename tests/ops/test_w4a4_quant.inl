// four_over_six.cuh: the conversion-instruction quantizer against canonical_math.h's, included by test_w4a4_sparse_moe.cu.
//
// Criteria, fixed before the first run: for every binary32 that is not a NaN, cvt.rn.satfinite.e2m1x2.f32 gives canon's E2M1
// code (either operand of the pair), and for every non-negative finite binary32 the E4M3 conversion canon's word; for 4 M random
// blocks of 16 (rows of several magnitudes, zero blocks, one huge element) four_over_six_block_hw equals canon's block: codes, scale
// word and choice (four_over_six_half's error in particular).

// 2^30 patterns a call: bits lo + i for i in [0, 2^30), by a grid of 4,096 x 256 threads.
__global__ void quant_e2m1_all(std::uint32_t lo, int* differ) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t stride = gridDim.x * blockDim.x;
    int bad = 0;
    for (std::uint32_t k = i; k < (1U << 30); k += stride) {
        const std::uint32_t bits = lo + k;
        if ((bits & 0x7FFFFFFFU) > 0x7F800000U) { continue; }
        const float x    = canon::f32_from_bits(bits);
        const unsigned p = canon::e2m1_pair(x, canon::f32_from_bits(bits ^ 0x80000000U));
        bad += p != (static_cast<unsigned>(canon::e2m1_rn_satfinite(x)) |
                     (static_cast<unsigned>(canon::e2m1_rn_satfinite(canon::f32_from_bits(bits ^ 0x80000000U))) << 4))
                   ? 1
                   : 0;
    }
    if (bad != 0) { atomicAdd(differ, bad); }
}
__global__ void quant_e4m3_all(std::uint32_t lo, int* differ) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t stride = gridDim.x * blockDim.x;
    int bad = 0;
    for (std::uint32_t k = i; k < (1U << 30); k += stride) {
        const std::uint32_t bits = lo + k;
        if (bits > 0x7F7FFFFFU) { continue; } // non-negative finite
        const float x = canon::f32_from_bits(bits);
        bad += canon::e4m3_hw(x) != canon::e4m3_rn_satfinite(x) ? 1 : 0;
    }
    if (bad != 0) { atomicAdd(differ, bad); }
}

__global__ void quant_blocks(const float* xs, int blocks, int* differ) {
    int bad = 0;
    for (int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); b < blocks; b += static_cast<int>(gridDim.x * blockDim.x)) {
        float x[16];
        float amax = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            x[j] = xs[static_cast<std::size_t>(b) * 16 + j];
            amax = fmaxf(amax, fabsf(x[j]));
        }
        const canon::FourOverSixRow row = canon::four_over_six_row(amax * 4.0F + 1e-6F);
        const canon::FourOverSixBlock want = canon::four_over_six_block(x, row), got = canon::four_over_six_block_hw(x, row);
        bool same = want.scale_word == got.scale_word;
#pragma unroll
        for (int j = 0; j < 16; ++j) { same = same && want.code[j] == got.code[j]; }
        bad += same ? 0 : 1;
    }
    if (bad != 0) { atomicAdd(differ, bad); }
}

void quant_hw_case() {
    int* d_differ = upload(std::vector<int>{0});
    for (std::uint32_t quarter = 0; quarter < 4; ++quarter) {
        quant_e2m1_all<<<4096, 256>>>(quarter << 30, d_differ);
        cuda_check(cudaGetLastError(), "quant_e2m1_all");
        cuda_check(cudaDeviceSynchronize(), "quant_e2m1_all");
    }
    const int e2m1_bad = download(d_differ, 1)[0];
    cuda_check(cudaMemset(d_differ, 0, 4), "cudaMemset");
    for (std::uint32_t quarter = 0; quarter < 2; ++quarter) { // the non-negative patterns
        quant_e4m3_all<<<4096, 256>>>(quarter << 30, d_differ);
        cuda_check(cudaGetLastError(), "quant_e4m3_all");
        cuda_check(cudaDeviceSynchronize(), "quant_e4m3_all");
    }
    const int e4m3_bad = download(d_differ, 1)[0];
    cuda_check(cudaMemset(d_differ, 0, 4), "cudaMemset");
    std::printf("four_over_six.cuh: %d of 2^32 non-NaN E2M1 conversions (pairs, either operand) and %d of 2^31 non-negative E4M3 "
                "conversions differ from canon\n",
                e2m1_bad, e4m3_bad);
    check(e2m1_bad == 0, "the E2M1 conversion instruction differs from canon's encoder");
    check(e4m3_bad == 0, "the E4M3 conversion differs from canon's encoder");
    constexpr int kBlocks = 4 * 1024 * 1024;
    std::mt19937 rng(77);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> xs(std::size_t(kBlocks) * 16);
    for (int b = 0; b < kBlocks; ++b) {
        const int kind = b % 8;
        const float scale = kind == 0 ? 1.0F : kind == 1 ? 1e-3F : kind == 2 ? 1e3F : kind == 3 ? 1e-8F : 0.5F;
        for (int j = 0; j < 16; ++j) {
            float v = canon::bf16_to_f32(canon::f32_to_bf16_rn(normal(rng) * scale));
            if (kind == 5) { v = 0.0F; }
            if (kind == 6 && j == 3) { v *= 200.0F; }
            if (kind == 7) { v = std::exp(std::fabs(normal(rng)) * 2.0F - 4.0F) * (normal(rng) > 0 ? 1.0F : -1.0F); v = canon::bf16_to_f32(canon::f32_to_bf16_rn(v)); }
            xs[std::size_t(b) * 16 + j] = v;
        }
    }
    float* d_xs = upload(xs);
    quant_blocks<<<2048, 256>>>(d_xs, kBlocks, d_differ);
    cuda_check(cudaGetLastError(), "quant_blocks");
    cuda_check(cudaDeviceSynchronize(), "quant_blocks");
    const int block_bad = download(d_differ, 1)[0];
    std::printf("four_over_six.cuh: %d of %d blocks differ from canon::four_over_six_block\n", block_bad, kBlocks);
    check(block_bad == 0, "a four-over-six block differs from canon's");
    cuda_check(cudaFree(d_xs), "cudaFree");
    cuda_check(cudaFree(d_differ), "cudaFree");
}
