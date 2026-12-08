// The prompt route's NVFP4 experts under A16 (moe_experts_prompt, b16.cu: BF16 activations on BF16 tensor cores), included by
// test_w4a4_sparse_moe.cu.
//
// Criteria, fixed before the first run:
//   - decode: 16 codes x 256 scale words, the device's packed BF16 weights equal canon's value c S 2^-10 (S of the E4M3
//     word, c the E2M1 value) bit for bit, for the 127 finite scale words (0x00-0x7E);
//   - h (the kernel's BF16 h by position) within 2^-6 of max |h| of the FP64 h from FP64 gate/up sums over the BF16 x;
//   - each output within half a BF16 ulp of FP64 over the kernel's own BF16 h plus (K/16 + 5) 2^-23 sum |w h| (the FP32
//     chain over the 16-element blocks; K = 1,152);
//   - a column alone gives the bits it gets in the 300-column call (jobs of 300 entries: several tiles, a partial last one)
//     and, for sampled columns, in a 4,096-column call; a repeated call the same; a non-finite column changes no other
//     column's output, and its own outputs are not finite;
//   - the root mean squared error of the outputs against the FP64 expert (FP64 gate/up, h and down from the BF16 x) is at
//     most 1.1 x that of the exact 21-bit W4A16 arithmetic (oracle_a16) on the same calls (1 to 128 columns). (Until
//     2026-12-06 the reference was the narrow route's limb kernels, which computed that arithmetic; they are gone.)

__global__ void b16_weights_probe(const std::uint32_t* codes, const std::uint32_t* words, std::uint32_t* out, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) { return; }
    // b16.cu pair_weights, the scale word's splat built as its table is.
    const unsigned bits  = canon::f32_bits(static_cast<float>(canon::e4m3_scaled(words[i])) * 0x1p107F) >> 16;
    const unsigned scale = bits | (bits << 16);
    const unsigned x     = (codes[i] * 0x1040U) & 0x81C081C0U;
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(x), "r"(scale));
    out[i] = d;
}

void b16_decode_case() {
    std::vector<std::uint32_t> codes, words;
    for (unsigned w = 0; w < 0x7F; ++w) {
        for (unsigned a = 0; a < 16; ++a) {
            for (unsigned b = 0; b < 16; ++b) { codes.push_back(a | (b << 16)), words.push_back(w); }
        }
    }
    std::uint32_t* d_codes = upload(codes);
    std::uint32_t* d_words = upload(words);
    std::uint32_t* d_out   = nullptr;
    cuda_check(cudaMalloc(&d_out, codes.size() * 4), "cudaMalloc");
    const int n = static_cast<int>(codes.size());
    b16_weights_probe<<<(n + 255) / 256, 256>>>(d_codes, d_words, d_out, n);
    cuda_check(cudaGetLastError(), "b16_weights_probe");
    const std::vector<std::uint32_t> got = download(d_out, codes.size());
    int differ = 0;
    for (int i = 0; i < n; ++i) {
        for (int half = 0; half < 2; ++half) {
            const unsigned code = (codes[i] >> (16 * half)) & 15U;
            const double value  = std::ldexp(canon::e2m1_x2(code) / 2.0 * canon::e4m3_value(words[i]), -10);
            const std::uint16_t want = canon::f32_to_bf16_rn(static_cast<float>(value));
            const auto have = static_cast<std::uint16_t>((got[i] >> (16 * half)) & 0xFFFFU);
            // A zero's sign may differ (-0 from the code's sign bit, either is exact).
            const bool zero = value == 0.0 && (have & 0x7FFFU) == 0;
            differ += (have != want && !zero) ? 1 : 0;
        }
    }
    std::printf("B16 weight decode: %d of %d pair halves differ from canon's value\n", differ, 2 * n);
    check(differ == 0, "B16's weight decode differs from canon's value");
    cuda_check(cudaFree(d_codes), "cudaFree");
    cuda_check(cudaFree(d_words), "cudaFree");
    cuda_check(cudaFree(d_out), "cudaFree");
}

struct B16Result {
    std::vector<std::uint16_t> out;     // [T * K][H]
    std::vector<std::uint16_t> h;       // [positions][I]
    std::vector<std::int32_t> entries;  // position -> entry
};

// One prompt call of the BF16-activation experts over `workspace` (carved for A16).
B16Result run_b16(const HostBank& b, const DeviceBank& db, const Call& call, void* workspace, int capacity) {
    std::vector<std::uint16_t> x16;
    for (const auto& x : call.x) {
        for (const float v : x) { x16.push_back(canon::f32_to_bf16_rn(v)); }
    }
    std::uint16_t* d_x16 = upload(x16);
    std::int32_t* d_exp  = upload(call.experts);
    float* d_gamma       = upload(call.gamma);
    const std::size_t entries = std::size_t(call.columns) * K;
    std::uint16_t* d_out      = nullptr;
    cuda_check(cudaMalloc(&d_out, entries * H * 2), "cudaMalloc");
    const moe::Workspace ws = moe::carve_workspace(workspace, E, I, capacity, moe::ExpertActivation::A16);
    moe::Bank bank;
    bank.records       = db.records;
    bank.record_stride = b.stride;
    bank.format        = moe::ExpertFormat::Nvfp4FourOverSix;
    bank.amax          = db.amax;
    bank.denominators  = db.den;
    bank.experts       = E;
    bank.hidden        = H;
    bank.intermediate  = I;
    bank.gate_softcap  = g_gate_cap;
    bank.up_softcap    = g_up_cap;
    const moe::Routing routing{d_exp, d_gamma};
    moe::Activations act{nullptr, nullptr, call.columns};
    act.activation = moe::ExpertActivation::A16;
    act.x16        = d_x16;
    moe::moe_dispatch(routing, call.columns, E, ws, nullptr);
    B16Result r;
    moe::moe_experts_prompt(act, routing, bank, ws, d_out, nullptr);
    cuda_check(cudaDeviceSynchronize(), "B16 prompt call");
    r.out     = download(d_out, entries * H);
    r.h       = download(ws.h, entries * I);
    r.entries = download(ws.entries, entries);
    for (void* p : {static_cast<void*>(d_x16), static_cast<void*>(d_exp), static_cast<void*>(d_gamma), static_cast<void*>(d_out)}) {
        cuda_check(cudaFree(p), "cudaFree");
    }
    return r;
}

void b16_case() {
    b16_decode_case();
    const HostBank b = make_bank(false, 43U);
    DeviceBank db{upload(b.records), upload(b.amax), upload(std::vector<float>{b.den[0], b.den[1]})};
    constexpr int kCapacity = 4096; // a 4,096-column call's alone checks
    const std::size_t bytes = moe::workspace_bytes(E, I, kCapacity, moe::ExpertActivation::A16);
    void* workspace = nullptr;
    cuda_check(cudaMalloc(&workspace, bytes), "cudaMalloc");
    cuda_check(cudaMemset(workspace, 0, bytes), "cudaMemset");
    std::vector<Matrix> cache_gu(E), cache_dn(E);
    std::vector<bool> decoded(E, false);
    const auto weight = [](const Matrix& m, int r, int k) {
        return canon::e2m1_x2(m.code[std::size_t(r) * m.k + k]) / 2.0 * canon::e4m3_value(m.scale[std::size_t(r) * (m.k / 16) + k / 16]);
    };
    double worst_h = 0, worst_y = 0;
    double err_b16 = 0, err_exact = 0, scale_y = 0;
    const auto columns_alone = [&](const Call& wide, const std::vector<std::uint16_t>& out, std::initializer_list<int> ts) {
        int differ = 0;
        for (const int t : ts) {
            Call one;
            one.columns = 1;
            one.x       = {wide.x[t]};
            one.experts.assign(wide.experts.begin() + t * K, wide.experts.begin() + (t + 1) * K);
            one.gamma.assign(wide.gamma.begin() + t * K, wide.gamma.begin() + (t + 1) * K);
            const B16Result alone = run_b16(b, db, one, workspace, kCapacity);
            for (int i = 0; i < K * H; ++i) { differ += alone.out[i] != out[std::size_t(t) * K * H + i] ? 1 : 0; }
        }
        return differ;
    };
    int alone_differ = 0, repeat_differ = 0, isolation_differ = 0;
    bool nonfinite_kept = true;
    for (const int columns : {1, 16, 31, 32, 128, 300}) {
        Call call             = make_call(columns, 971U + static_cast<std::uint32_t>(columns), 1.0F);
        const B16Result got   = run_b16(b, db, call, workspace, kCapacity);
        const B16Result again = run_b16(b, db, call, workspace, kCapacity);
        repeat_differ += got.out != again.out ? 1 : 0;
        const bool narrow = columns <= moe::kMaxColumns; // the widths of the error comparison
        const int entries = columns * K, step = columns >= 128 ? 16 : columns >= 32 ? 8 : 1;
        for (int p = 0; p < entries; p += step) {
            const int entry = got.entries[p], t = entry / K, e = call.experts[entry];
            if (!decoded[e]) {
                cache_gu[e] = decode(b, e, false);
                cache_dn[e] = decode(b, e, true);
                decoded[e]  = true;
            }
            const double mg = double(b.amax[2 * e]) / b.den[0], md = double(b.amax[2 * e + 1]) / b.den[1];
            std::vector<double> h64(I);
            double h_max = 0;
            for (int i = 0; i < I; ++i) {
                double gs = 0, us = 0;
                for (int k = 0; k < H; ++k) {
                    gs += weight(cache_gu[e], 2 * i, k) * call.x[t][k];
                    us += weight(cache_gu[e], 2 * i + 1, k) * call.x[t][k];
                }
                h64[i] = swiglu64(gs * mg, us * mg, call.gamma[entry]);
                h_max  = std::max(h_max, std::fabs(h64[i]));
            }
            const std::uint16_t* hk = got.h.data() + std::size_t(p) * I;
            for (int i = 0; i < I; ++i) { worst_h = std::max(worst_h, std::fabs(canon::bf16_to_f32(hk[i]) - h64[i]) / h_max); }
            const std::vector<std::uint16_t> exact =
                narrow ? oracle_a16(b, cache_gu[e], cache_dn[e], e, encode_a16(call.x[t]), call.gamma[entry]) : std::vector<std::uint16_t>{};
            for (int r = 0; r < H; ++r) {
                double y = 0, mag = 0, y_full = 0;
                for (int k = 0; k < I; ++k) {
                    const double w = weight(cache_dn[e], r, k) * md;
                    const double q = w * canon::bf16_to_f32(hk[k]);
                    y += q;
                    mag += std::fabs(q);
                    y_full += w * h64[k];
                }
                const double half_ulp = y == 0.0 ? 0.0 : std::ldexp(1.0, std::ilogb(y) - 8);
                const double bound    = half_ulp + (I / 16 + 5) * std::ldexp(mag, -23);
                const double out_b    = canon::bf16_to_f32(got.out[std::size_t(entry) * H + r]);
                worst_y = std::max(worst_y, bound == 0.0 ? (out_b == 0.0 ? 0.0 : 1e9) : std::fabs(out_b - y) / bound);
                if (narrow) {
                    const double out_e = canon::bf16_to_f32(exact[r]);
                    err_b16 += (out_b - y_full) * (out_b - y_full);
                    err_exact += (out_e - y_full) * (out_e - y_full);
                    scale_y += y_full * y_full;
                }
            }
        }
        if (columns == 300) {
            alone_differ += columns_alone(call, got.out, {0, 9, 63, 64, 150, 255, 256, 299});
            // A non-finite column elsewhere changes no other column.
            Call bad    = call;
            bad.x[3][100] = INFINITY;
            const B16Result withbad = run_b16(b, db, bad, workspace, kCapacity);
            for (int t = 0; t < columns; ++t) {
                if (t == 3) {
                    for (int i = 0; i < K * H; ++i) {
                        const unsigned v = withbad.out[std::size_t(t) * K * H + i] & 0x7FFFU;
                        nonfinite_kept   = nonfinite_kept && v >= 0x7F80U;
                    }
                    continue;
                }
                for (int i = 0; i < K * H; ++i) { isolation_differ += withbad.out[std::size_t(t) * K * H + i] != got.out[std::size_t(t) * K * H + i] ? 1 : 0; }
            }
        }
    }
    // A 4,096-column call (jobs of up to 4,096 columns: many tiles): sampled columns as alone.
    {
        const Call big = make_call(4096, 979U, 1.0F);
        const B16Result got   = run_b16(b, db, big, workspace, kCapacity);
        const B16Result again = run_b16(b, db, big, workspace, kCapacity);
        repeat_differ += got.out != again.out ? 1 : 0;
        alone_differ += columns_alone(big, got.out, {0, 1000, 2047, 4095});
    }
    const double rms_b16 = std::sqrt(err_b16 / std::max(scale_y, 1e-300)), rms_exact = std::sqrt(err_exact / std::max(scale_y, 1e-300));
    std::printf("B16 NVFP4: h vs FP64 worst %.3e (criterion 2^-6 = %.3e); outputs vs FP64 over the kernel's h worst %.3f of the "
                "bound (criterion 1); relative rms error of the outputs %.3e against the exact W4A16 arithmetic's %.3e (criterion 1.1x)\n",
                worst_h, std::ldexp(1.0, -6), worst_y, rms_b16, rms_exact);
    std::printf("B16 NVFP4: %d outputs of columns alone differ (300 and 4,096-column calls), %d repeated calls differ, %d outputs of "
                "other columns differ beside a non-finite one\n",
                alone_differ, repeat_differ, isolation_differ);
    check(worst_h <= std::ldexp(1.0, -6), "B16: h is further from FP64 than its criterion");
    check(worst_y <= 1.0, "B16: an output is outside its bound");
    check(rms_b16 <= 1.1 * rms_exact, "B16: the outputs' error exceeds the exact W4A16 arithmetic's");
    check(alone_differ == 0, "B16: a column alone differs from the column in a wider call");
    check(repeat_differ == 0, "B16: a repeated call differs");
    check(isolation_differ == 0, "B16: a non-finite column changes another column");
    check(nonfinite_kept, "B16: a non-finite column has a finite output");
    for (void* p : {static_cast<void*>(db.records), static_cast<void*>(db.amax), static_cast<void*>(db.den), workspace}) {
        cuda_check(cudaFree(p), "cudaFree");
    }
}
