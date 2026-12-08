// The narrow route's NVFP4 experts on BF16 activations (moe_experts under A16: decode and verification calls;
// w4a4_sparse_moe.cu gate_up_b16_kernel / down_b16_kernel: x through L1 at every width, one- and two-tile passes),
// included by test_w4a4_sparse_moe.cu.
//
// Criteria, fixed before the first run:
//   - h (BF16, by entry) within 2^-6 of max |h| of the FP64 h from FP64 gate/up sums over the BF16 x;
//   - each output within half a BF16 ulp of FP64 over the kernel's own BF16 h plus (K/16 + 5) 2^-23 sum |w h| (one FP32
//     chain over the 16-element blocks; K = 1,152);
//   - request invariance: sampled columns of calls of 2 to 128 columns (jobs of up to 128 entries: passes of 8, a partial
//     last one) give the bits of the same column alone (a 1-column call), and of the same column in another call
//     beside other columns; a repeated call and its graph replays (run()) the same bits; a non-finite column changes no
//     other column's output, and its own outputs are not finite;
//   - the root mean squared error of the outputs against the FP64 expert (FP64 gate/up, h and down from the BF16 x) is at
//     most 1.1 x that of the exact 21-bit W4A16 arithmetic (oracle_a16) on the same calls.

Result run_b16_narrow(const HostBank& b, const DeviceBank& db, const Call& call, void* workspace) {
    return run(b, db, call, workspace, moe::kMaxColumns, true);
}

void b16_narrow_case() {
    const HostBank b = make_bank(false, 47U);
    DeviceBank db{upload(b.records), upload(b.amax), upload(std::vector<float>{b.den[0], b.den[1]})};
    const std::size_t bytes = moe::workspace_bytes(E, I, moe::kMaxColumns, moe::ExpertActivation::A16);
    void* workspace = nullptr;
    cuda_check(cudaMalloc(&workspace, bytes), "cudaMalloc");
    cuda_check(cudaMemset(workspace, 0, bytes), "cudaMemset");
    std::vector<Matrix> cache_gu(E), cache_dn(E);
    std::vector<bool> decoded(E, false);
    const auto weight = [](const Matrix& m, int r, int k) {
        return canon::e2m1_x2(m.code[std::size_t(r) * m.k + k]) / 2.0 * canon::e4m3_value(m.scale[std::size_t(r) * (m.k / 16) + k / 16]);
    };
    const auto column_call = [](const Call& wide, int t) {
        Call one;
        one.columns = 1;
        one.x       = {wide.x[t]};
        one.experts.assign(wide.experts.begin() + t * K, wide.experts.begin() + (t + 1) * K);
        one.gamma.assign(wide.gamma.begin() + t * K, wide.gamma.begin() + (t + 1) * K);
        return one;
    };
    const auto same_column = [](const Result& a, int ta, const Result& c, int tc) {
        int differ = 0;
        for (int i = 0; i < K * H; ++i) { differ += a.out[std::size_t(ta) * K * H + i] != c.out[std::size_t(tc) * K * H + i] ? 1 : 0; }
        return differ;
    };
    double worst_h = 0, worst_y = 0, err_b16 = 0, err_exact = 0, scale_y = 0;
    int alone_differ = 0, beside_differ = 0, repeat_differ = 0, isolation_differ = 0;
    bool nonfinite_kept = true;
    for (const int columns : {1, 2, 7, 8, 9, 16, 33, 64, 128}) {
        const Call call     = make_call(columns, 1201U + static_cast<std::uint32_t>(columns), 1.0F);
        const Result got    = run_b16_narrow(b, db, call, workspace);
        const Result again  = run_b16_narrow(b, db, call, workspace);
        repeat_differ += got.out != again.out ? 1 : 0;
        const int step      = columns >= 64 ? 8 : 1; // sampled columns
        for (int t = 0; t < columns; t += step) {
            for (int j = 0; j < K; ++j) {
                const int entry = t * K + j, e = call.experts[entry];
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
                const std::uint16_t* hk = got.h.data() + std::size_t(entry) * I;
                for (int i = 0; i < I; ++i) { worst_h = std::max(worst_h, std::fabs(canon::bf16_to_f32(hk[i]) - h64[i]) / h_max); }
                const std::vector<std::uint16_t> exact = oracle_a16(b, cache_gu[e], cache_dn[e], e, encode_a16(call.x[t]), call.gamma[entry]);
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
                    const double out_e    = canon::bf16_to_f32(exact[r]);
                    worst_y = std::max(worst_y, bound == 0.0 ? (out_b == 0.0 ? 0.0 : 1e9) : std::fabs(out_b - y) / bound);
                    err_b16 += (out_b - y_full) * (out_b - y_full);
                    err_exact += (out_e - y_full) * (out_e - y_full);
                    scale_y += y_full * y_full;
                }
            }
        }
        if (columns > 1) {
            // Sampled columns alone, and beside other columns in another call (the column moved to the front of a
            // narrower call: other jobs, other passes, other positions in its job).
            for (const int t : {0, columns / 2, columns - 1}) {
                alone_differ += same_column(run_b16_narrow(b, db, column_call(call, t), workspace), 0, got, t);
                Call other = column_call(call, t);
                const Call rest = make_call(std::min(columns, 5), 1301U + static_cast<std::uint32_t>(t), 1.0F);
                for (int u = 0; u < rest.columns; ++u) {
                    other.x.push_back(rest.x[u]);
                    other.experts.insert(other.experts.end(), rest.experts.begin() + u * K, rest.experts.begin() + (u + 1) * K);
                    other.gamma.insert(other.gamma.end(), rest.gamma.begin() + u * K, rest.gamma.begin() + (u + 1) * K);
                }
                other.columns = 1 + rest.columns;
                beside_differ += same_column(run_b16_narrow(b, db, other, workspace), 0, got, t);
            }
        }
        if (columns == 33) { // a non-finite column changes no other column
            Call bad      = call;
            bad.x[3][100] = INFINITY;
            const Result withbad = run_b16_narrow(b, db, bad, workspace);
            for (int t = 0; t < columns; ++t) {
                if (t == 3) {
                    for (int i = 0; i < K * H; ++i) { nonfinite_kept = nonfinite_kept && (withbad.out[std::size_t(t) * K * H + i] & 0x7FFFU) >= 0x7F80U; }
                    continue;
                }
                isolation_differ += same_column(withbad, t, got, t);
            }
        }
    }
    const double rms_b16 = std::sqrt(err_b16 / std::max(scale_y, 1e-300)), rms_exact = std::sqrt(err_exact / std::max(scale_y, 1e-300));
    std::printf("B16 narrow NVFP4: h vs FP64 worst %.3e (criterion 2^-6 = %.3e); outputs vs FP64 over the kernel's h worst %.3f of the "
                "bound (criterion 1); relative rms error of the outputs %.3e against the exact W4A16 arithmetic's %.3e (criterion 1.1x)\n",
                worst_h, std::ldexp(1.0, -6), worst_y, rms_b16, rms_exact);
    std::printf("B16 narrow NVFP4: %d outputs of columns alone differ, %d beside other columns, %d repeated calls differ, %d outputs of "
                "other columns differ beside a non-finite one\n",
                alone_differ, beside_differ, repeat_differ, isolation_differ);
    check(worst_h <= std::ldexp(1.0, -6), "B16 narrow: h is further from FP64 than its criterion");
    check(worst_y <= 1.0, "B16 narrow: an output is outside its bound");
    check(rms_b16 <= 1.1 * rms_exact, "B16 narrow: the outputs' error exceeds the exact W4A16 arithmetic's");
    check(alone_differ == 0, "B16 narrow: a column alone differs from the column in a wider call");
    check(beside_differ == 0, "B16 narrow: a column beside other columns differs");
    check(repeat_differ == 0, "B16 narrow: a repeated call differs");
    check(isolation_differ == 0, "B16 narrow: a non-finite column changes another column");
    check(nonfinite_kept, "B16 narrow: a non-finite column has a finite output");
    for (void* p : {static_cast<void*>(db.records), static_cast<void*>(db.amax), static_cast<void*>(db.den), workspace}) {
        cuda_check(cudaFree(p), "cudaFree");
    }
}
