// Expert adapters' gate and up terms (Workspace::lora, ops::ExpertLoraHook) in every route of Inkling 2's experts, included by
// test_w4a4_sparse_moe.cu; `lora` as its argument runs these alone.
//
// The terms are BF16 [entries][2 I], the gate's rows then the up rows, and join the BF16 gate and up outputs before the SwiGLU. Oracle: FP64 gate and up
// sums over the activation the route takes, plus the terms, through swiglu64. Criteria: the route's h is as close to it, relative to the call's largest |h|,
// as its h without terms is to the FP64 h without them (at most twice that plus 2^-6); h of a column without terms keeps its bits; h is read where the
// down term reads it (Workspace::h by entry where moe_h_by_entry, else ExpertLoraHook::h). Before that, on the host: the FP64 h with gate and up terms
// exchanged is further from the right one than twice the bound, so a kernel that exchanges them fails.

struct LoraRoute {
    const char* name;
    bool mx, prompt;
    moe::ExpertActivation activation;
};

// FP64 gate (2 i) and up (2 i + 1) sums of expert e over x.
std::vector<double> gate_up64(const HostBank& b, const Matrix& gu, int e, const std::vector<double>& x) {
    std::vector<double> out(2 * I);
    for (int r = 0; r < 2 * I; ++r) {
        double s = 0;
        for (int k = 0; k < H; ++k) {
            const std::uint8_t c = gu.code[std::size_t(r) * H + k];
            const double w       = b.a8 ? e4m3_signed(c) * ue8m0(gu.scale[std::size_t(r) * (H / 32) + k / 32])
                                        : 0.5 * canon::e2m1_x2(c) * canon::e4m3_value(gu.scale[std::size_t(r) * (H / 16) + k / 16]) *
                                        (double(b.amax[2 * e]) / b.den[0]);
            s += w * x[k];
        }
        out[r] = s;
    }
    return out;
}

// The values a quantized activation row holds.
std::vector<double> held(const QuantRow& q, bool mx) {
    std::vector<double> out(H);
    for (int k = 0; k < H; ++k) {
        if (mx) {
            out[k] = e4m3_signed(q.bytes[k]) * ue8m0(q.bytes[H + k / 32]);
        } else {
            const std::uint8_t byte = q.bytes[k / 2];
            out[k] = 0.5 * canon::e2m1_x2((k & 1) ? byte >> 4 : byte & 0xF) * canon::e4m3_value(q.bytes[H / 2 + k / 16]) * (double(q.amax) / 1536.0);
        }
    }
    return out;
}

void lora_route_case(const HostBank& b, const DeviceBank& db, const LoraRoute& route) {
    constexpr int kColumns = 5, kEntries = kColumns * K, kCapacity = 64;
    const bool checkpoint  = route.activation == moe::ExpertActivation::Checkpoint;
    const Call call        = make_call(kColumns, 311U, 1.0F);
    const bool by_entry    = moe::moe_h_by_entry(route.mx ? moe::ExpertFormat::Mxfp8 : moe::ExpertFormat::Nvfp4FourOverSix, route.activation, route.prompt);

    // The FP64 gate and up sums of every entry, over the activation the route takes.
    std::vector<std::vector<double>> sums(kEntries);
    std::vector<std::uint8_t> rows;
    std::vector<float> amax;
    std::vector<std::uint16_t> x16;
    std::vector<Matrix> cache(E);
    std::vector<bool> decoded(E, false);
    for (int t = 0; t < kColumns; ++t) {
        std::vector<double> x(call.x[t].begin(), call.x[t].end());
        if (checkpoint) {
            const QuantRow q = route.mx ? quantize_a8(call.x[t]) : quantize_a4(call.x[t]);
            rows.insert(rows.end(), q.bytes.begin(), q.bytes.end());
            amax.push_back(q.amax);
            x = held(q, route.mx);
        } else {
            for (const float v : call.x[t]) { x16.push_back(canon::f32_to_bf16_rn(v)); }
        }
        for (int j = 0; j < K; ++j) {
            const int e = call.experts[t * K + j];
            if (!decoded[e]) { cache[e] = decode(b, e, false), decoded[e] = true; }
            sums[t * K + j] = gate_up64(b, cache[e], e, x);
        }
    }
    // Terms of the sums' own size, independent for gate and up; column 1 has none.
    double square = 0;
    for (const auto& s : sums) {
        for (const double v : s) { square += v * v; }
    }
    const double size = std::sqrt(square / (double(kEntries) * 2 * I));
    std::mt19937 rng(719);
    std::normal_distribution<double> normal(0.0, size);
    std::vector<std::uint16_t> terms(std::size_t(kEntries) * 2 * I, 0);
    for (int entry = 0; entry < kEntries; ++entry) {
        if (entry / K == 1) { continue; }
        for (int i = 0; i < 2 * I; ++i) { terms[std::size_t(entry) * 2 * I + i] = canon::f32_to_bf16_rn(static_cast<float>(normal(rng))); }
    }
    // FP64 h: without terms, with them, and with gate and up terms exchanged.
    const auto h64 = [&](int with, int entry, int i) { // with: 0 none, 1 the terms, 2 exchanged
        const std::uint16_t* t = terms.data() + std::size_t(entry) * 2 * I;
        const double tg = with == 0 ? 0.0 : canon::bf16_to_f32(t[with == 1 ? i : I + i]);
        const double tu = with == 0 ? 0.0 : canon::bf16_to_f32(t[with == 1 ? I + i : i]);
        return swiglu64(sums[entry][2 * i] + tg, sums[entry][2 * i + 1] + tu, call.gamma[entry]);
    };

    void* workspace         = nullptr;
    const std::size_t bytes = moe::workspace_bytes(E, I, kCapacity, route.activation);
    cuda_check(cudaMalloc(&workspace, bytes), "cudaMalloc");
    cuda_check(cudaMemset(workspace, 0, bytes), "cudaMemset");
    moe::Workspace ws = moe::carve_workspace(workspace, E, I, kCapacity, route.activation);
    moe::moe_fill_swiglu_tables(ws, nullptr);
    moe::Bank bank;
    bank.records = db.records, bank.record_stride = b.stride;
    bank.format = route.mx ? moe::ExpertFormat::Mxfp8 : moe::ExpertFormat::Nvfp4FourOverSix;
    bank.amax = db.amax, bank.denominators = db.den, bank.experts = E, bank.hidden = H, bank.intermediate = I;
    bank.gate_softcap = g_gate_cap, bank.up_softcap = g_up_cap;
    std::uint8_t* d_rows   = checkpoint ? upload(rows) : nullptr;
    float* d_amax          = checkpoint ? upload(amax) : nullptr;
    std::uint16_t* d_x16   = checkpoint ? nullptr : upload(x16);
    std::int32_t* d_exp    = upload(call.experts);
    float* d_gamma         = upload(call.gamma);
    std::uint16_t* d_terms = upload(terms);
    std::uint16_t* d_h     = upload(std::vector<std::uint16_t>(std::size_t(kEntries) * I, 0x7FC3));
    std::uint16_t* d_out   = nullptr;
    cuda_check(cudaMalloc(&d_out, std::size_t(kEntries) * H * 2), "cudaMalloc");
    moe::Activations x{d_rows, d_amax, kColumns};
    x.activation = route.activation;
    x.x16        = d_x16;
    const moe::Routing routing{d_exp, d_gamma};
    const auto run_route = [&](bool adapted) { // h by entry
        ws.lora = {};
        if (adapted) {
            ws.lora.terms = d_terms, ws.lora.h = by_entry ? nullptr : d_h, ws.lora.entries = kEntries, ws.lora.inter = I;
        }
        cuda_check(cudaMemset(ws.h, 0xFF, std::size_t(kEntries) * I * 2), "clear");
        moe::moe_dispatch(routing, kColumns, E, ws, nullptr);
        if (route.prompt) {
            moe::moe_experts_prompt(x, routing, bank, ws, d_out, nullptr);
        } else {
            moe::moe_experts(x, routing, bank, ws, d_out, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "lora call");
        if (by_entry) { return download(ws.h, std::size_t(kEntries) * I); }
        if (adapted) { return download(d_h, std::size_t(kEntries) * I); }
        // Without a hook the route keeps h in dispatch order.
        const auto by_position = download(ws.h, std::size_t(kEntries) * I);
        const auto entries     = download(ws.entries, kEntries);
        std::vector<std::uint16_t> h(by_position.size());
        for (int p = 0; p < kEntries; ++p) { std::copy_n(by_position.begin() + std::ptrdiff_t(p) * I, I, h.begin() + std::ptrdiff_t(entries[p]) * I); }
        return h;
    };
    const auto plain = run_route(false), adapted = run_route(true);

    double error[2] = {0, 0}, exchanged = 0, peak = 0;
    int first_entry = 0, first_i = 0;
    for (int with = 0; with < 2; ++with) {
        double largest = 0, worst = 0;
        for (int entry = 0; entry < kEntries; ++entry) {
            for (int i = 0; i < I; ++i) { largest = std::max(largest, std::fabs(h64(with, entry, i))); }
        }
        const auto& got = with == 0 ? plain : adapted;
        for (int entry = 0; entry < kEntries; ++entry) {
            for (int i = 0; i < I; ++i) {
                const double d = std::fabs(canon::bf16_to_f32(got[std::size_t(entry) * I + i]) - h64(with, entry, i)) / largest;
                if (!(d <= worst)) { // a NaN is the worst
                    worst = d;
                    if (with == 1) { first_entry = entry, first_i = i; }
                }
            }
        }
        error[with] = worst;
        peak        = largest;
    }
    for (int entry = 0; entry < kEntries; ++entry) {
        for (int i = 0; i < I; ++i) { exchanged = std::max(exchanged, std::fabs(h64(2, entry, i) - h64(1, entry, i)) / peak); }
    }
    const double bound = 2 * error[0] + std::ldexp(1.0, -6);
    int moved = 0; // h values of the column without terms that changed
    for (std::size_t i = std::size_t(K) * I; i < std::size_t(2 * K) * I; ++i) { moved += plain[i] != adapted[i]; }
    std::printf("lora %-28s h vs FP64 %.3e without terms, %.3e with them (bound %.3e); exchanged terms are %.3e away; %d values of the "
                "column without terms changed\n",
                route.name, error[0], error[1], bound, exchanged, moved);
    const std::string label = std::string("lora ") + route.name;
    check(exchanged > 2 * bound, (label + ": the case is too weak to notice exchanged gate and up terms").c_str());
    if (!(error[1] <= bound)) {
        std::printf("  entry %d (column %d, expert %d), h[%d]: expected %.6g, got %.6g\n", first_entry, first_entry / K, call.experts[first_entry],
                    first_i, h64(1, first_entry, first_i), canon::bf16_to_f32(adapted[std::size_t(first_entry) * I + first_i]));
    }
    check(error[1] <= bound, (label + ": h with gate and up terms is further from FP64 than without them").c_str());
    check(moved == 0, (label + ": a column whose terms are zero changed").c_str());
    for (void* p : {static_cast<void*>(d_rows), static_cast<void*>(d_amax), static_cast<void*>(d_x16), static_cast<void*>(d_exp),
                    static_cast<void*>(d_gamma), static_cast<void*>(d_terms), static_cast<void*>(d_h), static_cast<void*>(d_out), workspace}) {
        cuda_check(cudaFree(p), "cudaFree");
    }
}

void lora_cases() {
    using Activation = moe::ExpertActivation;
    const HostBank nv = make_bank(false, 45U), mx = make_bank(true, 85U);
    const DeviceBank dnv{upload(nv.records), upload(nv.amax), upload(std::vector<float>{nv.den[0], nv.den[1]})};
    const DeviceBank dmx{upload(mx.records), upload(mx.amax), upload(std::vector<float>{mx.den[0], mx.den[1]})};
    const LoraRoute routes[] = {
        {"NVFP4 narrow A16", false, false, Activation::A16},     {"MXFP8 narrow A16", true, false, Activation::A16},
        {"NVFP4 prompt", false, true, Activation::Checkpoint},   {"MXFP8 prompt", true, true, Activation::Checkpoint},
        {"NVFP4 prompt A16", false, true, Activation::A16},      {"MXFP8 prompt A16", true, true, Activation::A16},
        {"NVFP4 prompt A8", false, true, Activation::A8},
        {"NVFP4 prompt A4R3", false, true, Activation::A4R3},    {"MXFP8 prompt A4R3", true, true, Activation::A4R3},
    };
    for (const LoraRoute& route : routes) { lora_route_case(route.mx ? mx : nv, route.mx ? dmx : dnv, route); }
    for (void* p : {static_cast<void*>(dnv.records), static_cast<void*>(dnv.amax), static_cast<void*>(dnv.den), static_cast<void*>(dmx.records),
                    static_cast<void*>(dmx.amax), static_cast<void*>(dmx.den)}) {
        cuda_check(cudaFree(p), "cudaFree");
    }
}
