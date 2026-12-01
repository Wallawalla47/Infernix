// swiglu_fast (swiglu_batch.cuh): the branch-free softcapped SwiGLU against expert_math.cuh's swiglu, included by
// test_w4a4_sparse_moe.cu inside its anonymous namespace.
//
// Criteria, fixed before the first run: for the bank's softcaps (4 and 25) every one of the 65,536 BF16 gates gives the same
// FP32 softcap(g) sigmoid(g) and every up the same FP32 softcap(u) (NaN matching any NaN), and 8 M random (gate, up, gamma)
// triples the same BF16 output as detail::swiglu, bit for bit.

__global__ void swiglu_probe(float gate_cap, float up_cap, std::uint32_t* out_old_g, std::uint32_t* out_new_g,
                             std::uint32_t* out_old_u, std::uint32_t* out_new_u) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= 65536) { return; }
    const float x = canon::bf16_to_f32(static_cast<std::uint16_t>(i));
    const infernix::ops::w4a4_moe::detail::SwigluCaps c = infernix::ops::w4a4_moe::detail::swiglu_caps(gate_cap, up_cap);
    out_old_g[i] = canon::f32_bits(canon::mul_rn(canon::softcap_c(x, gate_cap), canon::sigmoid_c(x)));
    out_new_g[i] = canon::f32_bits(infernix::ops::w4a4_moe::detail::swiglu_gate(x, c));
    out_old_u[i] = canon::f32_bits(canon::softcap_c(x, up_cap));
    out_new_u[i] = canon::f32_bits(infernix::ops::w4a4_moe::detail::swiglu_up(x, c));
}

__global__ void swiglu_triples(const std::uint32_t* gu, const float* gamma, float gate_cap, float up_cap, int n, int* differ) {
    int count = 0;
    const infernix::ops::w4a4_moe::detail::SwigluCaps c = infernix::ops::w4a4_moe::detail::swiglu_caps(gate_cap, up_cap);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += static_cast<int>(gridDim.x * blockDim.x)) {
        const auto g = static_cast<std::uint16_t>(gu[i] & 0xFFFFU), u = static_cast<std::uint16_t>(gu[i] >> 16);
        const std::uint16_t a = infernix::ops::w4a4_moe::detail::swiglu(g, u, gamma[i], gate_cap, up_cap);
        const std::uint16_t b = infernix::ops::w4a4_moe::detail::swiglu_fast(g, u, gamma[i], c);
        count += a != b ? 1 : 0;
    }
    if (count != 0) { atomicAdd(differ, count); }
}

void swiglu_fast_case() {
    const auto compare = [](float gate_cap, float up_cap, int& gate_bad, int& up_bad, bool verbose) {
        std::uint32_t *og, *ng, *ou, *nu;
        for (std::uint32_t** p : {&og, &ng, &ou, &nu}) { cuda_check(cudaMalloc(p, 65536 * 4), "cudaMalloc"); }
        swiglu_probe<<<256, 256>>>(gate_cap, up_cap, og, ng, ou, nu);
        cuda_check(cudaGetLastError(), "swiglu_probe");
        const auto vog = download(og, 65536), vng = download(ng, 65536), vou = download(ou, 65536), vnu = download(nu, 65536);
        const auto nan = [](std::uint32_t b) { return (b & 0x7FFFFFFFU) > 0x7F800000U; };
        gate_bad = up_bad = 0;
        for (int i = 0; i < 65536; ++i) {
            const bool g_same = vog[i] == vng[i] || (nan(vog[i]) && nan(vng[i]));
            const bool u_same = vou[i] == vnu[i] || (nan(vou[i]) && nan(vnu[i]));
            if (!g_same) {
                if (verbose && gate_bad < 4) { std::printf("  gate 0x%04X: old 0x%08X new 0x%08X\n", i, vog[i], vng[i]); }
                ++gate_bad;
            }
            if (!u_same) {
                if (verbose && up_bad < 4) { std::printf("  up   0x%04X: old 0x%08X new 0x%08X\n", i, vou[i], vnu[i]); }
                ++up_bad;
            }
        }
        for (std::uint32_t* p : {og, ng, ou, nu}) { cuda_check(cudaFree(p), "cudaFree"); }
    };
    int gate_bad = 0, up_bad = 0;
    compare(4.0F, 25.0F, gate_bad, up_bad, true);
    std::printf("swiglu_fast: softcaps 4 and 25: %d of 65536 gates and %d of 65536 ups differ from the old factors\n", gate_bad, up_bad);
    check(gate_bad == 0 && up_bad == 0, "the branch-free SwiGLU factors differ at the bank's softcaps");
    { // the tables of a filled workspace (the prompt epilogues read them): every entry the old form's factor, bit for bit
        void* workspace = nullptr;
        const std::size_t bytes = moe::workspace_bytes(E, I);
        cuda_check(cudaMalloc(&workspace, bytes), "cudaMalloc");
        cuda_check(cudaMemset(workspace, 0, bytes), "cudaMemset");
        moe::Workspace ws = moe::carve_workspace(workspace, E, I);
        moe::moe_fill_swiglu_tables(ws, nullptr);
        std::uint32_t *og, *ng, *ou, *nu;
        for (std::uint32_t** q : {&og, &ng, &ou, &nu}) { cuda_check(cudaMalloc(q, 65536 * 4), "cudaMalloc"); }
        swiglu_probe<<<256, 256>>>(4.0F, 25.0F, og, ng, ou, nu);
        cuda_check(cudaGetLastError(), "swiglu_probe");
        const auto vog = download(og, 65536), vou = download(ou, 65536);
        const auto table = download(reinterpret_cast<const std::uint32_t*>(ws.swiglu), 2 * 65536);
        const auto nan   = [](std::uint32_t b) { return (b & 0x7FFFFFFFU) > 0x7F800000U; };
        int bad = 0;
        for (int i = 0; i < 65536; ++i) {
            bad += (table[i] == vog[i] || (nan(table[i]) && nan(vog[i]))) ? 0 : 1;
            bad += (table[65536 + i] == vou[i] || (nan(table[65536 + i]) && nan(vou[i]))) ? 0 : 1;
        }
        std::printf("swiglu tables: %d of 131072 entries differ from the old factors\n", bad);
        check(bad == 0, "a SwiGLU table entry differs from the factor it stands for");
        for (std::uint32_t* q : {og, ng, ou, nu}) { cuda_check(cudaFree(q), "cudaFree"); }
        cuda_check(cudaFree(workspace), "cudaFree");
    }
    for (const auto& [g, u] : {std::pair<float, float>{1.0F, 25.0F}, {2.0F, 25.0F}, {7.5F, 30.0F}, {3.0F, 10.0F}, {5.5F, 12.25F}, {0.75F, 100.0F}}) {
        int gb = 0, ub = 0;
        compare(g, u, gb, ub, false);
        std::printf("swiglu_fast: softcaps %.2f and %.2f (reported): %d gates, %d ups differ\n", g, u, gb, ub);
    }
    // Full outputs on random triples: random BF16 bits for the gate and the up (values of every magnitude), gamma like the
    // model's (0.2-8) and a sprinkle of extremes.
    constexpr int kTriples = 8 * 1024 * 1024;
    std::mt19937 rng(1234);
    std::vector<std::uint32_t> gu(kTriples);
    std::vector<float> gamma(kTriples);
    std::uniform_real_distribution<float> g01(0.01F, 8.0F);
    std::normal_distribution<float> normal(0.0F, 3.0F);
    for (int i = 0; i < kTriples; ++i) {
        const bool typical = (i & 3) != 0; // three in four near the model's values
        const std::uint16_t a = typical ? canon::f32_to_bf16_rn(normal(rng)) : static_cast<std::uint16_t>(rng());
        const std::uint16_t b = typical ? canon::f32_to_bf16_rn(5.0F * normal(rng)) : static_cast<std::uint16_t>(rng());
        gu[i]    = a | (static_cast<std::uint32_t>(b) << 16);
        gamma[i] = g01(rng);
    }
    std::uint32_t* d_gu = upload(gu);
    float* d_gamma      = upload(gamma);
    int* d_differ       = upload(std::vector<int>{0});
    swiglu_triples<<<1024, 256>>>(d_gu, d_gamma, 4.0F, 25.0F, kTriples, d_differ);
    cuda_check(cudaGetLastError(), "swiglu_triples");
    const int differ = download(d_differ, 1)[0];
    std::printf("swiglu_fast: %d of %d random outputs differ from detail::swiglu\n", differ, kTriples);
    check(differ == 0, "the branch-free SwiGLU output differs");
    cuda_check(cudaFree(d_gu), "cudaFree");
    cuda_check(cudaFree(d_gamma), "cudaFree");
    cuda_check(cudaFree(d_differ), "cudaFree");
}
