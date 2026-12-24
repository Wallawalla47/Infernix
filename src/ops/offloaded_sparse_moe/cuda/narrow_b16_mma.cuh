#pragma once

// The 16-bit narrow passes on BF16 tensor cores: jobs of at most kMaxColumns columns, for banks whose experts all lie in VRAM
// (Qwen4-35B-A3B's 2048 / 512). Included by nvfp4_pass.cu after narrow_a16_mma.cuh, whose blocks, job lines and hand-over between the
// two passes these are.
//
// Why. The exact narrow pass computes in integers: a warp issues 509 instructions, 16 of them tensor-core products, for eight of its
// 144-byte units, and a layer's 24 experts take 26 us at four columns although their weights are there in 16 (RTX 5090, 22 December
// 2026). Here a unit is one product.
//
// Arithmetic (the prompt route's, wide_expert_b16.cu, but for the order of the sum): x and h are their BF16 rows, a weight is
// c * S * 2^-10 exactly in BF16 (nvfp4_bf16_weights.cuh), and an output's 16-element blocks b of K go to four FP32 chains of tensor-core
// products, by b's half of K and its parity:
//
//   acc = (c[0][even] + c[0][odd]) + (c[1][even] + c[1][odd]),  y = bf16(acc * 2^10 alpha), h = swiglu_bf16(gate, up),
//
// a sum that is not finite gives the canonical NaN. Within a block the elements 4 t .. 4 t + 3 take thread t's four K positions of the
// product. A column's bits depend on neither the job's other columns nor their number.

constexpr int kB16DownWarps  = 4; // of a down CTA, a row group (16 rows) each
constexpr int kB16DownThread = 32 * kB16DownWarps;
constexpr int kB16StageUnits = 8;
constexpr int kB16StageBytes = kB16StageUnits * static_cast<int>(moe::kUnitBytes);

// A gate/up CTA: Groups row groups, two warps each (a half of K) with a ring of Depth stages; the x of at most SharedX columns in shared
// memory (more are read through L1); PerSm of them an SM.
template <int Groups, int Depth, int SharedX, int PerSm>
struct B16Form {
    static constexpr int kGroups = Groups, kDepth = Depth, kSharedX = SharedX, kPerSm = PerSm, kSplit = 2;
    static constexpr int kWarps = Groups * kSplit, kThreads = 32 * kWarps;
};

struct B16Args {
    const std::uint16_t* x; // BF16 [T][hidden]
    MoeDispatch dispatch;
    MoeExpertSource source;
    int top_k;
    const std::uint8_t* const* job_records;
    const std::int32_t* cpu_flags;
    int job_base;
    std::uint16_t* h_rows;    // BF16 [entries][kHRowElements], the first kIntermediate of each
    std::uint32_t* job_ctas;  // [max_jobs]: gate/up CTAs whose h is stored
    bf16* outputs;            // [entries][hidden]
    PassPhase phase;
    int job_wait;
    int gate_up_ctas; // a job's
    // The down pass's kLora instance (MoeExpertLora::down_in_experts): the down rows' factors, the columns that take them, and where its B16DownTerms lie.
    ExpertLoraFactors factors{};
    LoraLaneMask lanes{};
    int terms_at = 0;
};

// One unit's product for thread (g, t) of a warp: rows g and g + 8 of the unit against the thread's column (g) of the tile. `x`: the
// column's elements 4 t .. 4 t + 3 of the unit's block. c: row g then g + 8, columns 2 t and 2 t + 1.
__device__ __forceinline__ void b16_unit(const std::uint8_t* unit, uint2 x, const std::uint32_t* splat, int g, int t, float (&c)[4]) {
    const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(unit + 32 * t + 4 * g);
    const std::uint32_t low = word & 0x0F0F0F0FU, high = (word >> 4) & 0x0F0F0F0FU; // rows g and g + 8
    const std::uint32_t s0 = splat[unit[128 + g]], s1 = splat[unit[136 + g]];
    // Bytes 0, 1 and 2, 3 to the low bytes of two halves.
    const auto first  = [](std::uint32_t v) { return __byte_perm(v, 0U, 0x4140U); };
    const auto second = [](std::uint32_t v) { return __byte_perm(v, 0U, 0x4342U); };
    mma_bf16(c[0], c[1], c[2], c[3], moe::bf16w::pair_weights(first(low), s0), moe::bf16w::pair_weights(first(high), s1),
             moe::bf16w::pair_weights(second(low), s0), moe::bf16w::pair_weights(second(high), s1), x.x, x.y);
}

__device__ __forceinline__ std::uint16_t b16_narrow_output(float acc, float rs) {
    return isfinite(acc) ? canon::f32_to_bf16_rn(canon::mul_rn(acc, rs)) : std::uint16_t{0x7FC0U};
}

__device__ __forceinline__ void b16_fill_splat(std::uint32_t* splat, int threads) {
    for (int i = static_cast<int>(threadIdx.x); i < 256; i += threads) { splat[i] = moe::bf16w::scale_splat(static_cast<unsigned>(i)); }
}

template <class G, class F>
struct B16GateUpShared {
    std::uint32_t splat[256];
    alignas(16) uint4 line[kScaledLineVectors];
    alignas(16) std::uint8_t x[F::kSharedX][kNmma16RowStride<2 * G::kHidden>];
    alignas(16) std::uint8_t ring[F::kWarps][F::kDepth][kB16StageBytes];
    static_assert(F::kGroups * 32 * 4 * sizeof(float) <= sizeof(ring), "the second half's sums fit the rings");
};

template <class G, class F, bool kLora>
__global__ void __launch_bounds__(F::kThreads, F::kPerSm) gate_up_b16_kernel(B16Args a) {
    constexpr int kB16Groups = F::kGroups, kB16Threads = F::kThreads, kB16Depth = F::kDepth, kB16SharedX = F::kSharedX;
    constexpr int kStages = G::kGateUpBlocks / kB16StageUnits / F::kSplit; // a warp's
    static_assert(G::kGateUpBlocks % (kB16StageUnits * F::kSplit) == 0 && kStages >= kB16Depth && G::kGateUpRowGroups % kB16Groups == 0);
    __shared__ B16GateUpShared<G, F> sm;
    pdl::trigger_dependents(); // the down pass may launch and copy its weights; it reads h after its job's count
    const int job      = a.job_base + static_cast<int>(blockIdx.y);
    const PassJob work = pass_job(a, job, sm.line);
    if (work.record == nullptr) { return; }
    const int first = work.first, count = work.count;
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32, g = lane / 4, t = lane % 4;
    const int rg = warp % kB16Groups, half = warp / kB16Groups;
    const int group = static_cast<int>(blockIdx.x) * kB16Groups + rg, b0 = half * kStages * kB16StageUnits;
    const auto row_of = [&](int c) {
        return a.x + static_cast<std::size_t>(moe::wide::entry_column(work.entry(c), a.top_k, a.dispatch.shared_first)) * G::kHidden;
    };
    const bool shared_x   = count <= kB16SharedX;
    constexpr int kChunks = 2 * G::kHidden / 16;
    if (shared_x) {
        for (int i = tid; i < count * kChunks; i += kB16Threads) {
            ggml::tile::cp_async16(sm.x[i / kChunks] + 16 * (i % kChunks), row_of(i / kChunks) + 8 * (i % kChunks), 16);
        }
    } else { // the lines into L1, before the K loop's loads wait for them one block after another
        for (int i = tid; i < count * kChunks / 8; i += kB16Threads) {
            asm volatile("prefetch.global.L1 [%0];" : : "l"(row_of(i / (kChunks / 8)) + 64 * (i % (kChunks / 8))));
        }
    }
    ggml::tile::cp_async_commit();
    const std::uint8_t* units =
        work.record + (static_cast<std::size_t>(group) * G::kGateUpBlocks + static_cast<std::size_t>(b0)) * moe::kUnitBytes;
    auto& ring                 = sm.ring[warp];
    const std::uint64_t policy = l2_weight_policy(kExpertsLeaveL2);
    const auto issue           = [&](int stage) {
        const std::uint8_t* src = units + static_cast<std::size_t>(stage) * kB16StageBytes;
        for (int i = lane; i < kB16StageBytes / 16; i += 32) { cp_async_hint<16, Cache::cg>(ring[stage % kB16Depth] + 16 * i, src + 16 * i, policy); }
    };
#pragma unroll
    for (int k = 0; k < kB16Depth - 1; ++k) {
        issue(k);
        ggml::tile::cp_async_commit();
    }
    b16_fill_splat(sm.splat, kB16Threads);
    ggml::tile::cp_async_wait<kB16Depth - 1>(); // x
    __syncthreads();                            // x and the table
    const int column  = min(g, count - 1);      // a thread past the job's columns reads its last one; its sums are not used
    float even[4] = {}, odd[4] = {};
    const auto k_loop = [&](auto global_x, const std::uint16_t* x) {
        for (int st = 0; st < kStages; ++st) {
            ggml::tile::cp_async_wait<kB16Depth - 2>();
            __syncwarp();
            if (st + kB16Depth - 1 < kStages) { issue(st + kB16Depth - 1); }
            ggml::tile::cp_async_commit();
            const std::uint8_t* stage = ring[st % kB16Depth];
#pragma unroll
            for (int u = 0; u < kB16StageUnits; ++u) {
                const auto* at = reinterpret_cast<const uint2*>(x + 16 * (b0 + st * kB16StageUnits + u) + 4 * t);
                uint2 v;
                if constexpr (decltype(global_x)::value) { v = __ldg(at); } else { v = *at; }
                b16_unit(stage + u * moe::kUnitBytes, v, sm.splat, g, t, (u & 1) == 0 ? even : odd);
            }
            __syncwarp(); // every lane is done with this stage before a later issue refills it
        }
    };
    if (shared_x) {
        k_loop(std::false_type{}, reinterpret_cast<const std::uint16_t*>(sm.x[column]));
    } else {
        k_loop(std::true_type{}, row_of(column));
    }
    float sum[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { sum[i] = canon::add_rn(even[i], odd[i]); }
    auto* parts = reinterpret_cast<float (*)[32][4]>(&sm.ring[0][0][0]);
    ggml::tile::cp_async_wait<0>();
    __syncthreads(); // every warp is done with its ring: the second half's sums take its memory
    if (half == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { parts[rg][lane][i] = sum[i]; }
    }
    __syncthreads();
    if (half == 0) {
        // Rows g and g + 8 are gate rows for even g (row 2 i is intermediate i's gate, 2 i + 1 its up): the up row's outputs come from
        // lane + 4.
        const bool gate = (g & 1) == 0;
        const float rs  = canon::mul_rn(1024.0F, gate ? work.alpha_gate : work.alpha_up);
        std::uint16_t y[4], up[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { y[i] = b16_narrow_output(canon::add_rn(sum[i], parts[rg][lane][i]), rs); }
#pragma unroll
        for (int i = 0; i < 4; ++i) { up[i] = static_cast<std::uint16_t>(__shfl_down_sync(0xFFFFFFFFU, y[i], 4)); }
        if (gate) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = 2 * t + (i & 1), k = group * 8 + g / 2 + (i < 2 ? 0 : 4); // rows g, g + 8: intermediates g / 2, g / 2 + 4
                if (c < count) {
                    a.h_rows[static_cast<std::size_t>(first + c) * moe::wide::A16Planes<G>::kHRowElements + k] =
                        expert_lora::swiglu<kLora>(a.source.lora, kLora ? work.entry(c) : 0, k, y[i], up[i]);
                }
            }
        }
    }
    __syncthreads(); // the CTA's h stores come before its count (a cumulative release)
    if (tid == 0) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(a.job_ctas + job) : "memory"); }
}

template <class G>
struct B16DownShared {
    std::uint32_t splat[256];
    alignas(16) uint4 line[kScaledLineVectors];
    alignas(16) std::uint8_t units[kB16DownWarps][G::kDownBlocks * moe::kUnitBytes];
    alignas(16) std::uint8_t h[1][kNmma16RowStride<2 * G::kIntermediate>]; // [columns] at launch
};

// Shared memory behind B16DownShared, with an adapter: the expert's rows of A, and each column's ranks.
template <class G>
struct B16DownTerms {
    alignas(16) std::uint16_t a[kCombineLoraMaxRank][G::kIntermediate];
    float u[moe::kMaxColumns][kCombineLoraMaxRank];
};

template <class G, bool kLora>
__global__ void __launch_bounds__(kB16DownThread, 1) down_b16_kernel(B16Args a) {
    constexpr int kDownBytes = G::kDownBlocks * static_cast<int>(moe::kUnitBytes); // a row group's
    static_assert(G::kDownRowGroups % kB16DownWarps == 0 && G::kDownBlocks % 4 == 0 && kDownBytes % 16 == 0);
    extern __shared__ __align__(16) unsigned char b16_shared[];
    auto& sm                   = *reinterpret_cast<B16DownShared<G>*>(b16_shared);
    const int job              = a.job_base + static_cast<int>(blockIdx.y);
    const PassJob work         = pass_job(a, job, sm.line);
    const std::uint8_t* record = work.record;
    const int first = work.first, count = work.count;
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32, g = lane / 4, t = lane % 4;
    const int group = static_cast<int>(blockIdx.x) * kB16DownWarps + warp;
    if (record != nullptr) { // the weights do not depend on h
        const std::uint8_t* src    = record + G::kGateUpBytes + static_cast<std::size_t>(group) * kDownBytes;
        const std::uint64_t policy = l2_weight_policy(kExpertsLeaveL2);
        for (int i = lane; i < kDownBytes / 16; i += 32) { cp_async_hint<16, Cache::cg>(sm.units[warp] + 16 * i, src + 16 * i, policy); }
    }
    // The factors do not depend on h either: A to shared memory, this lane's two rows of B by rank.
    [[maybe_unused]] auto* terms = reinterpret_cast<B16DownTerms<G>*>(b16_shared + a.terms_at);
    [[maybe_unused]] std::uint16_t b_rows[2][kCombineLoraMaxRank];
    if constexpr (kLora) {
        const ExpertLoraFactors& f = a.factors;
        if (record != nullptr) {
            const std::uint16_t* rows = f.down_a + (f.down_a_shared ? 0 : static_cast<std::int64_t>(work.expert) * f.down_rank * G::kIntermediate);
            for (int i = tid; i < f.down_rank * G::kIntermediate / 8; i += kB16DownThread) { ggml::tile::cp_async16(terms->a[0] + 8 * i, rows + 8 * i, 16); }
            const std::uint16_t* b = f.down_b + (f.down_b_shared ? 0 : static_cast<std::int64_t>(work.expert) * f.down_rank * G::kHidden) + group * 16 + g;
#pragma unroll
            for (int j = 0; j < kCombineLoraMaxRank; ++j) {
                if (j < f.down_rank) { b_rows[0][j] = __ldg(b + j * G::kHidden), b_rows[1][j] = __ldg(b + j * G::kHidden + 8); }
            }
        }
    }
    ggml::tile::cp_async_commit();
    // The combine is small and waits for this grid: it may take its places as soon as every CTA here has one.
    pdl::trigger_dependents();
    b16_fill_splat(sm.splat, kB16DownThread); // read after the barriers below
    if (a.job_wait != 0) { // narrow_a16_mma.cuh's down pass explains the wait
        if (record != nullptr && tid == 0) {
            (void)wait_job_count(a.source, a.job_ctas + job, static_cast<std::uint32_t>(a.gate_up_ctas));
        }
        __syncthreads();
    } else {
        pdl::wait_for_dependencies();
    }
    if (record == nullptr) { return; }
    constexpr int kChunks = 2 * G::kIntermediate / 16;
    for (int i = tid; i < count * kChunks; i += kB16DownThread) {
        const int c = i / kChunks, k = i % kChunks;
        ggml::tile::cp_async16(sm.h[c] + 16 * k, a.h_rows + static_cast<std::size_t>(first + c) * moe::wide::A16Planes<G>::kHRowElements + 8 * k, 16);
    }
    ggml::tile::cp_async_commit();
    ggml::tile::cp_async_wait<0>();
    __syncthreads(); // h, the table and every lane's weight copies
    if constexpr (kLora) {
        const int rank = a.factors.down_rank;
        for (int i = warp; i < count * rank; i += kB16DownWarps) {
            const int c = i / rank, j = i % rank;
            const bool on = expert_lora::column_on(a.lanes, moe::wide::entry_column(work.entry(c), a.top_k, a.dispatch.shared_first));
            const float u = on || j < a.factors.down_always ? expert_lora::warp_product(terms->a[0] + j * G::kIntermediate, reinterpret_cast<const std::uint16_t*>(sm.h[c]), G::kIntermediate) : 0.0F;
            if (lane == 0) { terms->u[c][j] = u; }
        }
        __syncthreads();
    }
    const auto* h             = reinterpret_cast<const std::uint16_t*>(sm.h[min(g, count - 1)]);
    const std::uint8_t* units = sm.units[warp];
    float c[2][2][4]          = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll 4
        for (int b = 0; b < G::kDownBlocks / 2; b += 2) {
            const int at = half * (G::kDownBlocks / 2) + b;
            b16_unit(units + at * moe::kUnitBytes, *reinterpret_cast<const uint2*>(h + 16 * at + 4 * t), sm.splat, g, t, c[half][0]);
            b16_unit(units + (at + 1) * moe::kUnitBytes, *reinterpret_cast<const uint2*>(h + 16 * (at + 1) + 4 * t), sm.splat, g, t, c[half][1]);
        }
    }
    const float rs = canon::mul_rn(1024.0F, work.alpha_down);
    auto* out      = reinterpret_cast<std::uint16_t*>(a.outputs);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = 2 * t + (i & 1);
        if (col < count) {
            const float sum = canon::add_rn(canon::add_rn(c[0][0][i], c[0][1][i]), canon::add_rn(c[1][0][i], c[1][1][i]));
            std::uint16_t y = b16_narrow_output(sum, rs);
            if constexpr (kLora) { // expert_lora_down's expand and add
                float term = 0.0F;
#pragma unroll
                for (int j = 0; j < kCombineLoraMaxRank; ++j) {
                    if (j < a.factors.down_rank) { term = __fmaf_rn(canon::bf16_to_f32(b_rows[i < 2 ? 0 : 1][j]), terms->u[col][j], term); }
                }
                if (term != 0.0F) { y = canon::f32_to_bf16_rn(canon::add_rn(canon::bf16_to_f32(y), term)); }
            }
            out[static_cast<std::size_t>(work.entry(col)) * G::kHidden + group * 16 + g + (i < 2 ? 0 : 8)] = y;
        }
    }
}

void launch_expert_pass_b16(const bf16* x, int columns, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                            const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                            const moe::wide::ExpertsWorkspace& layout, bf16* outputs, cudaStream_t stream, PassPhase phase, PassPart part) {
    using G = moe::Qwen4_35BExperts;
    if (source.shape != moe::kQwen4_35BShape) { throw std::invalid_argument("offloaded_sparse_moe: the BF16 narrow passes are built for 2048 / 512"); }
    B16Args args{reinterpret_cast<const std::uint16_t*>(x), dispatch, source, top_k, job_records, flags, base,
                 reinterpret_cast<std::uint16_t*>(layout.h_rows), layout.job_ctas, outputs, phase,
                 part != PassPart::Down ? 1 : 0, 0};
    const auto gate_up = [&]<class F>() {
        args.gate_up_ctas = G::kGateUpRowGroups / F::kGroups;
        if (part != PassPart::Down) {
            with_expert_lora(source, [&]<bool kLora>() {
                CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, {dim3(args.gate_up_ctas, jobs), dim3(F::kThreads), 0, stream},
                                            gate_up_b16_kernel<G, F, kLora>, args));
            });
            check_launch("BF16 narrow gate/up");
        }
    };
    // Both forms give the same bits. Wider calls have more experts, whose CTAs then fit one wave where three share an SM; at one and two
    // columns a deeper ring is worth more (RTX 5090, node timelines of decode rounds, 22 December 2026: a recurrence layer of two / four
    // / six columns 57.6 / 67.7 / 79.0 us with two CTAs an SM, 58.8 / 67.3 / 77.3 with three, 59.1 / 71.9 / 81.7 on the exact passes).
    if (columns <= 3) {
        gate_up.template operator()<B16Form<4, 3, 3, 2>>();
    } else {
        gate_up.template operator()<B16Form<4, 2, 2, 3>>();
    }
    if (part == PassPart::GateUp) { return; }
    std::size_t shared = offsetof(B16DownShared<G>, h) + static_cast<std::size_t>(std::min(columns, moe::kMaxColumns)) * kNmma16RowStride<2 * G::kIntermediate>;
    const auto down    = [&](auto kernel) {
        CUDA_CHECK(pdl::launch_with(part == PassPart::Down ? pdl::Dependency::Serialized : pdl::Dependency::Programmatic,
                                    {dim3(G::kDownRowGroups / kB16DownWarps, jobs), dim3(kB16DownThread), shared, stream}, kernel, args));
    };
    if (source.lora_call != nullptr && source.lora_call->down_in_experts) {
        args.factors  = source.lora_call->factors;
        args.lanes    = source.lora.lanes;
        args.terms_at = static_cast<int>((shared + 15) / 16 * 16);
        shared        = static_cast<std::size_t>(args.terms_at) + sizeof(B16DownTerms<G>);
        down(down_b16_kernel<G, true>);
    } else {
        down(down_b16_kernel<G, false>);
    }
    check_launch("BF16 narrow down");
}
