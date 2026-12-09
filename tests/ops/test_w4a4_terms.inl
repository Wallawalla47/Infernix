// The prompt route's NVFP4 experts on FP4 terms (wide.cu block_terms): two under A8, three under A4R3 (the 16-bit-class fast
// path), included by test_w4a4_sparse_moe.cu.
//
// Criteria, fixed before the first run (two terms 2026-11; three terms 2026-12-08, from the design simulation
// .local/ink16/sim_terms.py: 0.077-0.079 % rms on normal, Laplace and Student-t rows, BF16 rounding's own 0.166 %):
//   - the x and h plane rows equal the encoder's definition (host arithmetic of wide.cu's term rule) bit for bit;
//   - h (the kernel's BF16 h) within 2^-6 of max |h| of the FP64 h from FP64 gate/up sums over the represented x (the terms'
//     sum);
//   - each output within half a BF16 ulp of FP64 over the kernel's own represented h plus (T K / 64 + 5) 2^-23 sum |w h_t| (the
//     FP32 chain over the T terms' K64 steps; K = 1,152) plus 2^-16 max |y| (the row scale's roundings);
//   - a column alone (16-column tiles) gives the bits it gets in the 300-column call and, for sampled columns, in calls of 700,
//     1,100, 3,076 and 4,096 columns (every wide schedule); a repeated call the same; a non-finite column changes no other column's output and
//     keeps no finite output of its own;
//   - the represented rows' relative rms error on random normal rows is below 1.2 % at two terms (0.85 % in the design's
//     simulation) and 0.12 % at three (0.079 %).

struct TermsRow {
    std::vector<std::uint8_t> code[3]; // per element
    std::vector<std::uint8_t> word[3]; // per 16-element block
    std::uint32_t amax = 0;            // binary32 bits of max |v|
};

// The encoder's definition on a row of BF16 values, `terms` terms.
TermsRow host_terms(const std::vector<float>& v, int terms) {
    const int n = static_cast<int>(v.size());
    TermsRow r;
    for (int t = 0; t < terms; ++t) { r.code[t].assign(n, 0), r.word[t].assign(n / 16, 0); }
    for (const float x : v) { r.amax = std::max(r.amax, canon::f32_bits(x) & 0x7FFFFFFFU); }
    float d = 0.0F;
    if (r.amax != 0U && r.amax < 0x7F800000U) {
        d = canon::div_rn(2688.0F, canon::f32_from_bits(r.amax));
        if (canon::f32_bits(d) >= 0x7F800000U) { d = 0.0F; }
    }
    for (int b = 0; b < n / 16; ++b) {
        float rem[16];
        for (int j = 0; j < 16; ++j) { rem[j] = canon::mul_rn(v[16 * b + j], d); }
        for (int t = 0; t < terms; ++t) {
            float m = 0.0F;
            for (int j = 0; j < 16; ++j) { m = std::fmax(m, std::fabs(rem[j])); }
            const std::uint8_t word = canon::e4m3_rn_satfinite(std::min(canon::mul_rn(m, 1.0F / 6.0F), 448.0F));
            const float s           = canon::e4m3_value(word);
            const float k           = word != 0 ? canon::div_rn(1.0F, s) : 0.0F;
            r.word[t][b]            = word;
            for (int j = 0; j < 16; ++j) {
                const std::uint8_t c    = static_cast<std::uint8_t>(canon::e2m1_rn_satfinite(canon::mul_rn(rem[j], k)));
                r.code[t][16 * b + j]   = c;
                const float value       = ((c & 8U) != 0 ? -0.5F : 0.5F) * static_cast<float>(canon::e2m1_x2(c & 7U));
                rem[j]                  = std::fma(-value, s, rem[j]);
            }
        }
    }
    return r;
}

// A term's represented values (signed) of a row.
std::vector<double> terms_values(const TermsRow& r, int t) {
    std::vector<double> out(r.code[t].size());
    for (std::size_t j = 0; j < out.size(); ++j) {
        out[j] = 0.5 * canon::e2m1_x2(r.code[t][j]) * canon::e4m3_value(r.word[t][j / 16]) * (double(canon::f32_from_bits(r.amax)) / 2688.0);
    }
    return out;
}

// A plane row (`codes` code bytes, then scales) as per-element codes and per-block words (wide.cu plane_codes, wide::plane_block).
void plane_row(const std::uint8_t* row, int elements, std::vector<std::uint8_t>& code, std::vector<std::uint8_t>& word) {
    code.assign(elements, 0), word.assign(elements / 16, 0);
    for (int b = 0; b < elements / 16; ++b) {
        const int pos = (b & ~3) | ((b & 1) << 1) | ((b & 2) >> 1);
        for (int j = 0; j < 4; ++j) {
            code[16 * b + j]      = row[8 * pos + j] & 0xF;
            code[16 * b + 4 + j]  = row[8 * pos + j] >> 4;
            code[16 * b + 8 + j]  = row[8 * pos + 4 + j] & 0xF;
            code[16 * b + 12 + j] = row[8 * pos + 4 + j] >> 4;
        }
        word[b] = row[elements / 2 + pos];
    }
}

// terms 2: A8; 3: A4R3.
void terms_case(int terms) {
    const char* name = terms == 2 ? "two-term NVFP4" : "three-term NVFP4 (A4R3)";
    const auto activation = terms == 2 ? moe::ExpertActivation::A8 : moe::ExpertActivation::A4R3;
    const HostBank b = make_bank(false, 43U);
    DeviceBank db{upload(b.records), upload(b.amax), upload(std::vector<float>{b.den[0], b.den[1]})};
    constexpr int kCapacity = 4096;
    const std::size_t bytes = moe::workspace_bytes(E, I, kCapacity, activation);
    void* workspace = nullptr;
    cuda_check(cudaMalloc(&workspace, bytes), "cudaMalloc");
    cuda_check(cudaMemset(workspace, 0, bytes), "cudaMemset");
    moe::Workspace ws = moe::carve_workspace(workspace, E, I, kCapacity, activation);
    moe::moe_fill_swiglu_tables(ws, nullptr);
    struct Out {
        std::vector<std::uint16_t> out, h;
        std::vector<std::uint8_t> x_plane, h_plane;
        std::vector<std::int32_t> entries;
    };
    const auto bf16_row = [](const std::vector<float>& x) {
        std::vector<float> v(x.size());
        for (std::size_t j = 0; j < x.size(); ++j) { v[j] = canon::bf16_to_f32(canon::f32_to_bf16_rn(x[j])); }
        return v;
    };
    const auto run_terms = [&](const Call& call, bool planes) {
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
        act.activation = activation;
        act.x16        = d_x16;
        moe::moe_dispatch(routing, call.columns, E, ws, nullptr);
        moe::moe_experts_prompt(act, routing, bank, ws, d_out, nullptr);
        cuda_check(cudaDeviceSynchronize(), "terms prompt call");
        Out o;
        o.out     = download(d_out, entries * H);
        o.h       = download(ws.h, entries * I);
        o.entries = download(ws.entries, entries);
        if (planes) {
            o.x_plane = download(ws.x_plane, entries * terms * moe::kPromptXRowBytes);
            o.h_plane = download(ws.h_plane, entries * terms * moe::kPromptHRowBytes);
        }
        for (void* p : {static_cast<void*>(d_x16), static_cast<void*>(d_exp), static_cast<void*>(d_gamma), static_cast<void*>(d_out)}) {
            cuda_check(cudaFree(p), "cudaFree");
        }
        return o;
    };
    std::vector<Matrix> cache_gu(E), cache_dn(E);
    std::vector<bool> decoded(E, false);
    const auto weight = [](const Matrix& m, int r, int k) {
        return canon::e2m1_x2(m.code[std::size_t(r) * m.k + k]) / 2.0 * canon::e4m3_value(m.scale[std::size_t(r) * (m.k / 16) + k / 16]);
    };
    double worst_h = 0, worst_y = 0, err2 = 0, ref2 = 0;
    long plane_differ = 0, plane_checked = 0;
    int alone_differ = 0, repeat_differ = 0, isolation_differ = 0;
    bool nonfinite_kept = true;
    const auto columns_alone = [&](const Call& wide, const std::vector<std::uint16_t>& out, std::initializer_list<int> ts) {
        int differ = 0;
        for (const int t : ts) {
            Call one;
            one.columns = 1;
            one.x       = {wide.x[t]};
            one.experts.assign(wide.experts.begin() + t * K, wide.experts.begin() + (t + 1) * K);
            one.gamma.assign(wide.gamma.begin() + t * K, wide.gamma.begin() + (t + 1) * K);
            const Out alone = run_terms(one, false);
            for (int i = 0; i < K * H; ++i) { differ += alone.out[i] != out[std::size_t(t) * K * H + i] ? 1 : 0; }
        }
        return differ;
    };
    for (const int columns : {1, 31, 300}) {
        const Call call = make_call(columns, 981U + static_cast<std::uint32_t>(columns), 1.0F);
        const Out got   = run_terms(call, true);
        const Out again = run_terms(call, false);
        repeat_differ += got.out != again.out ? 1 : 0;
        const int entries = columns * K, step = columns >= 128 ? 16 : columns >= 31 ? 8 : 1;
        for (int p = 0; p < entries; p += step) {
            const int entry = got.entries[p], t = entry / K, e = call.experts[entry];
            if (!decoded[e]) {
                cache_gu[e] = decode(b, e, false);
                cache_dn[e] = decode(b, e, true);
                decoded[e]  = true;
            }
            const std::vector<float> x = bf16_row(call.x[t]);
            const TermsRow xt          = host_terms(x, terms);
            std::vector<float> h(I);
            for (int i = 0; i < I; ++i) { h[i] = canon::bf16_to_f32(got.h[std::size_t(entry) * I + i]); }
            const TermsRow ht = host_terms(h, terms);
            for (int term = 0; term < terms; ++term) {
                std::vector<std::uint8_t> code, word;
                plane_row(got.x_plane.data() + (std::size_t(p) * terms + term) * moe::kPromptXRowBytes, H, code, word);
                plane_differ += (code != xt.code[term] ? 1 : 0) + (word != xt.word[term] ? 1 : 0);
                plane_row(got.h_plane.data() + (std::size_t(p) * terms + term) * moe::kPromptHRowBytes, I, code, word);
                plane_differ += (code != ht.code[term] ? 1 : 0) + (word != ht.word[term] ? 1 : 0);
                plane_checked += 4;
            }
            // The represented rows: the terms' sums (FP64).
            std::vector<double> xs(H, 0.0), hs(I, 0.0);
            for (int term = 0; term < terms; ++term) {
                const std::vector<double> xv = terms_values(xt, term), hv = terms_values(ht, term);
                for (int k = 0; k < H; ++k) { xs[k] += xv[k]; }
                for (int k = 0; k < I; ++k) { hs[k] += hv[k]; }
            }
            std::vector<double> habs(I, 0.0); // sum over the terms of |h_t|
            for (int term = 0; term < terms; ++term) {
                const std::vector<double> hv = terms_values(ht, term);
                for (int k = 0; k < I; ++k) { habs[k] += std::fabs(hv[k]); }
            }
            for (int k = 0; k < H; ++k) {
                err2 += (xs[k] - x[k]) * (xs[k] - x[k]);
                ref2 += double(x[k]) * x[k];
            }
            const double mg = double(b.amax[2 * e]) / b.den[0], md = double(b.amax[2 * e + 1]) / b.den[1];
            std::vector<double> h64(I);
            double h_max = 0;
            for (int i = 0; i < I; ++i) {
                double gs = 0, us = 0;
                for (int k = 0; k < H; ++k) {
                    const double v = xs[k];
                    gs += weight(cache_gu[e], 2 * i, k) * v;
                    us += weight(cache_gu[e], 2 * i + 1, k) * v;
                }
                h64[i] = swiglu64(gs * mg, us * mg, call.gamma[entry]);
                h_max  = std::max(h_max, std::fabs(h64[i]));
            }
            for (int i = 0; i < I; ++i) { worst_h = std::max(worst_h, std::fabs(h[i] - h64[i]) / h_max); }
            std::vector<double> y(H), mag(H);
            double y_max = 0;
            for (int r = 0; r < H; ++r) {
                for (int k = 0; k < I; ++k) {
                    const double w = weight(cache_dn[e], r, k) * md;
                    y[r] += w * hs[k];
                    mag[r] += std::fabs(w) * habs[k];
                }
                y_max = std::max(y_max, std::fabs(y[r]));
            }
            for (int r = 0; r < H; ++r) {
                const double half_ulp = y[r] == 0.0 ? 0.0 : std::ldexp(1.0, std::ilogb(y[r]) - 8);
                const double bound    = half_ulp + (terms * I / 64 + 5) * std::ldexp(mag[r], -23) + std::ldexp(y_max, -16);
                const double o        = canon::bf16_to_f32(got.out[std::size_t(entry) * H + r]);
                worst_y               = std::max(worst_y, bound == 0.0 ? (o == 0.0 ? 0.0 : 1e9) : std::fabs(o - y[r]) / bound);
            }
        }
        if (columns == 300) {
            alone_differ += columns_alone(call, got.out, {0, 9, 63, 64, 150, 255, 256, 299});
            Call bad          = call;
            bad.x[3][100]     = INFINITY;
            const Out withbad = run_terms(bad, false);
            for (int t = 0; t < columns; ++t) {
                for (int i = 0; i < K * H; ++i) {
                    const std::uint16_t v = withbad.out[std::size_t(t) * K * H + i];
                    if (t == 3) {
                        nonfinite_kept = nonfinite_kept && (v & 0x7FFFU) >= 0x7F80U;
                    } else {
                        isolation_differ += v != got.out[std::size_t(t) * K * H + i] ? 1 : 0;
                    }
                }
            }
        }
    }
    // Three terms: 700 columns run the 64-column warp tiles (512..1,023), 1,100 and more the tall tiles; 300 the residual one.
    for (const int width : {700, 1100, 3076, kCapacity}) {
        const Call big  = make_call(width, 991U + static_cast<std::uint32_t>(width), 1.0F);
        const Out got   = run_terms(big, false);
        const Out again = run_terms(big, false);
        repeat_differ += got.out != again.out ? 1 : 0;
        alone_differ += columns_alone(big, got.out, {0, width / 3, width / 2, width - 1});
    }
    const double rms = std::sqrt(err2 / std::max(ref2, 1e-300));
    const double rms_criterion = terms == 2 ? 0.012 : 0.0012;
    std::printf("%s: %ld of %ld plane rows differ from the encoder's definition; x's represented rms error %.4f %% (criterion %.2f); "
                "h vs FP64 worst %.3e (criterion 2^-6 = %.3e); outputs vs FP64 over the kernel's h worst %.3f of the bound (criterion 1)\n",
                name, plane_differ, plane_checked, 100 * rms, 100 * rms_criterion, worst_h, std::ldexp(1.0, -6), worst_y);
    std::printf("%s: %d outputs of columns alone differ (300- to 4,096-column calls), %d repeated calls differ, %d outputs of other "
                "columns differ beside a non-finite one\n",
                name, alone_differ, repeat_differ, isolation_differ);
    check(plane_differ == 0, "terms: a plane row differs from the encoder's definition");
    check(rms < rms_criterion, "terms: the represented rows are further from the rows than the criterion");
    check(worst_h <= std::ldexp(1.0, -6), "terms: h is further from FP64 than its criterion");
    check(worst_y <= 1.0, "terms: an output is outside its bound");
    check(alone_differ == 0, "terms: a column alone differs from the column in a wider call");
    check(repeat_differ == 0, "terms: a repeated call differs");
    check(isolation_differ == 0, "terms: a non-finite column changes another column");
    check(nonfinite_kept, "terms: a non-finite column has a finite output");
    for (void* p : {static_cast<void*>(db.records), static_cast<void*>(db.amax), static_cast<void*>(db.den), workspace}) {
        cuda_check(cudaFree(p), "cudaFree");
    }
}
