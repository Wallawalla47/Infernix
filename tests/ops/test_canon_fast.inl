// canonical_fast.cuh's straight-line functions against canonical_math.h's, included by test_w4a4_sparse_moe.cu.
//
// Criteria, fixed before the first run: for every non-NaN binary32 x of the domain, bit for bit: tanh_fast = tanh_c and
// sigmoid_fast = sigmoid_c (all x), exp_nonpos = exp_c (x <= 0), div_const(x, c, 1 / c) = div_rn(x, c) for c = fl32(sqrt 5) and 3.

__global__ void canon_fast_all(std::uint32_t lo, int which, int* differ) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t stride = gridDim.x * blockDim.x;
    int bad = 0;
    for (std::uint32_t k = i; k < (1U << 30); k += stride) {
        const std::uint32_t bits = lo + k;
        if ((bits & 0x7FFFFFFFU) > 0x7F800000U) { continue; }
        const float x = canon::f32_from_bits(bits);
        float a = 0.0F, b = 0.0F;
        if (which == 0) {
            a = canon::tanh_fast(x);
            b = canon::tanh_c(x);
        } else if (which == 1) {
            a = canon::sigmoid_fast(x);
            b = canon::sigmoid_c(x);
        } else if (which == 2) {
            if (!(x <= 0.0F)) { continue; } // negative, -0, and -inf
            a = canon::exp_nonpos(x);
            b = canon::exp_c(x);
        } else if (which == 3) {
            constexpr float kSqrt5 = 2.2360679774997896964F;
            a = canon::div_const(x, kSqrt5, 1.0F / kSqrt5);
            b = canon::div_rn(x, kSqrt5);
        } else {
            a = canon::div_const(x, 3.0F, 1.0F / 3.0F);
            b = canon::div_rn(x, 3.0F);
        }
        bad += canon::f32_bits(a) != canon::f32_bits(b) ? 1 : 0;
    }
    if (bad != 0) { atomicAdd(differ, bad); }
}

void canon_fast_case() {
    const char* names[5] = {"tanh_fast", "sigmoid_fast", "exp_nonpos", "div_const(x, sqrt 5)", "div_const(x, 3)"};
    for (int which = 0; which < 5; ++which) {
        int* d_differ = upload(std::vector<int>{0});
        for (std::uint32_t quarter = 0; quarter < 4; ++quarter) {
            canon_fast_all<<<4096, 256>>>(quarter << 30, which, d_differ);
            cuda_check(cudaGetLastError(), "canon_fast_all");
            cuda_check(cudaDeviceSynchronize(), "canon_fast_all");
        }
        const int bad = download(d_differ, 1)[0];
        std::printf("canonical_fast: %s: %d of 2^32 non-NaN inputs differ from the old form\n", names[which], bad);
        check(bad == 0, "a straight-line function differs from the old form");
        cuda_check(cudaFree(d_differ), "cudaFree");
    }
}
