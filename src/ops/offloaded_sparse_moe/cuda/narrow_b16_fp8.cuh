// Block-FP8 experts' decode and verification jobs on BF16 tensor cores (NarrowA16::kBf16 on a FP8_E4M3FN_B128 bank of Qwen4-35B-A3B's
// geometry), included by tile_pass.cu after fp8_expert.cuh, whose geometry and scale words these read.
//
// Why. The exact kernels (fp8_expert.cuh) sum integers on the ordinary cores: nine dp4a and an int128 term for each 32 weights of a
// column. Here a warp's 16 rows by 16 elements of K by eight columns are one product.
//
// Arithmetic. A weight is its E4M3FN code, exact in BF16, times its 128 x 128 tile's BF16 scale s. The scale has eight significant bits, so
// code * s is not a BF16 value and stays outside the products: an output's 128 elements of one scale tile go to one FP32 chain of eight
// tensor-core products in K order, and
//
//   acc = fma(chain, s, acc) over a run of tiles in K order,
//
// gate and up in two runs (K's halves) added first + second, down in one. x and h are their BF16 rows, y = bf16(acc), h =
// swiglu_bf16(bf16(gate), bf16(up)); a sum that is not finite gives the canonical NaN. A column's bits depend neither on the job's other
// columns nor on the call's width up to kFp8B16Columns.
//
// The misses that the CPU computes stay exact integers, so an entry's rounding depends on where its expert lies: a fast path (off under
// --reproducible and --lossless).

constexpr int kFp8B16Groups     = 4; // of a gate/up CTA: eight intermediates each, a warp for each half of K
constexpr int kFp8B16Depth      = 2; // stages (scale tiles of K) in a gate/up warp's ring
constexpr int kFp8B16SharedX    = 2; // columns whose x a gate/up CTA copies to shared memory; more are read through L1
constexpr int kFp8B16GateUpWarp = 2 * kFp8B16Groups;
constexpr int kFp8B16GateUp     = 32 * kFp8B16GateUpWarp;
constexpr int kFp8B16DownWarps  = 4; // of a down CTA, 16 rows each
constexpr int kFp8B16Down       = 32 * kFp8B16DownWarps;
constexpr int kFp8B16RowGap     = 16; // past a row in shared memory, so that eight rows' words t lie in different banks

struct Fp8B16Args {
    const std::uint16_t* x; // BF16 [T][hidden]
    MoeDispatch dispatch;
    MoeExpertSource source;
    int top_k;
    const std::uint8_t* const* job_records;
    const std::int32_t* cpu_flags;
    int job_base;
    std::uint16_t* h_rows;   // BF16 [entries][kHRowElements], the first kIntermediate of each
    std::uint32_t* job_ctas; // [max_jobs]: gate/up CTAs whose h is stored
    bf16* outputs;           // [entries][hidden]
    PassPhase phase;
    int job_wait;
    int gate_up_ctas; // a job's
};

// A block's job, from its line (route_dispatch_plan_kernel<.., true>) or the dispatch's tables. No record: nothing to compute.
__device__ __forceinline__ PassJob fp8_b16_job(const Fp8B16Args& a, int job, uint4 (&line)[kScaledLineVectors]) {
    if (a.dispatch.job_lines != nullptr) { return pass_job(a, job, line); }
    PassJob out;
    const MoeDispatch& dispatch = a.dispatch;
    if (job >= *dispatch.job_count || (a.cpu_flags != nullptr && a.cpu_flags[job] != 0)) { return out; }
    const int expert = dispatch.jobs[job];
    out.record       = pass_record(a.phase, a.source, expert, a.job_records, job);
    // The staging kernel reports a record it cannot reach; a pass that reads them in place is the only one to see it.
    if (out.record == nullptr && (a.phase == PassPhase::InPlace || a.phase == PassPhase::InPlaceFrameless) && threadIdx.x == 0 && blockIdx.x == 0) {
        report_error(a.source, offloaded_moe::kErrorUnservedRecord);
    }
    out.expert       = expert;
    out.first        = dispatch.offsets[expert];
    out.count        = dispatch.offsets[expert + 1] - out.first;
    out.table        = dispatch.entries;
    return out;
}

__device__ __forceinline__ std::uint16_t fp8_b16_output(float acc) {
    return isfinite(acc) ? canon::f32_to_bf16_rn(acc) : std::uint16_t{0x7FC0U};
}

// One scale tile (128 elements of K) of a warp's 16 rows, row r staged Stride * (r % 8) + High * (r / 8) bytes into `rows`: c += their
// products with each block n8 of eight columns. Thread (g, t) takes rows g and g + 8, elements 4 t .. 4 t + 3 of every 16, and those of its column of each block, whose tile lies
// at x[n8]; c[n8]: row g then g + 8, columns 2 t and 2 t + 1. `load` reads two words of x (global or shared memory).
template <int Blocks, int Stride, int High, class Load>
__device__ __forceinline__ void fp8_b16_tile(const std::uint8_t* rows, int g, int t, const std::uint16_t* const* x, Load load,
                                             float (&c)[Blocks][4]) {
#pragma unroll
    for (int u = 0; u < kFp8Tile / 16; ++u) {
        const std::uint32_t low  = *reinterpret_cast<const std::uint32_t*>(rows + g * Stride + 16 * u + 4 * t);
        const std::uint32_t high = *reinterpret_cast<const std::uint32_t*>(rows + g * Stride + High + 16 * u + 4 * t);
        const unsigned a0 = e4m3x2_to_bf16x2_bits(static_cast<std::uint16_t>(low));
        const unsigned a1 = e4m3x2_to_bf16x2_bits(static_cast<std::uint16_t>(high));
        const unsigned a2 = e4m3x2_to_bf16x2_bits(static_cast<std::uint16_t>(low >> 16));
        const unsigned a3 = e4m3x2_to_bf16x2_bits(static_cast<std::uint16_t>(high >> 16));
#pragma unroll
        for (int n8 = 0; n8 < Blocks; ++n8) {
            const uint2 v = load(reinterpret_cast<const uint2*>(x[n8] + 16 * u + 4 * t));
            mma_bf16(c[n8][0], c[n8][1], c[n8][2], c[n8][3], a0, a1, a2, a3, v.x, v.y);
        }
    }
}

template <class G>
struct Fp8B16GateUpShared {
    static constexpr int kRowStride = kFp8Tile + kFp8B16RowGap;
    static constexpr int kXStride   = 2 * G::kHidden + 16;
    alignas(16) uint4 line[kScaledLineVectors];
    float scale[2][Fp8Geometry<G>::kXTiles]; // gate, up
    alignas(16) std::uint8_t x[kFp8B16SharedX][kXStride];
    alignas(16) std::uint8_t ring[kFp8B16GateUpWarp][kFp8B16Depth][16 * kRowStride]; // rows 0-7 the gate's, 8-15 the up's
};

// Blocks: of eight columns a job may have (a call of at most 8 or 16 columns).
template <class G, int Blocks, bool kLora>
__global__ void __launch_bounds__(kFp8B16GateUp, 2) gate_up_kernel_fp8_b16(Fp8B16Args a) {
    using F               = Fp8Geometry<G>;
    using S               = Fp8B16GateUpShared<G>;
    constexpr int kStages = F::kXTiles / 2; // a warp's half of K, a scale tile each
    static_assert(F::kXTiles % 2 == 0 && kStages >= kFp8B16Depth && G::kIntermediate % (8 * kFp8B16Groups) == 0);
    __shared__ S sm;
    pdl::trigger_dependents(); // the down pass may launch and copy its weights; it reads h after its job's count
    const int job      = a.job_base + static_cast<int>(blockIdx.y);
    const PassJob work = fp8_b16_job(a, job, sm.line);
    if (work.record == nullptr) { return; }
    const int first = work.first, count = work.count;
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32, g = lane / 4, t = lane % 4;
    const int rg = warp % kFp8B16Groups, half = warp / kFp8B16Groups;
    const int i0 = (static_cast<int>(blockIdx.x) * kFp8B16Groups + rg) * 8; // the warp's first intermediate
    const auto row_of = [&](int c) {
        return a.x + static_cast<std::size_t>(work.entry(c) / a.top_k) * G::kHidden;
    };
    const bool shared_x   = count <= kFp8B16SharedX;
    constexpr int kChunks = 2 * G::kHidden / 16;
    if (shared_x) {
        for (int i = tid; i < count * kChunks; i += kFp8B16GateUp) {
            ggml::tile::cp_async16(sm.x[i / kChunks] + 16 * (i % kChunks), row_of(i / kChunks) + 8 * (i % kChunks), 16);
        }
    } else { // the lines into L1, before the K loop's loads wait for them one after another
        for (int i = tid; i < count * kChunks / 8; i += kFp8B16GateUp) {
            asm volatile("prefetch.global.L1 [%0];" : : "l"(row_of(i / (kChunks / 8)) + 64 * (i % (kChunks / 8))));
        }
    }
    ggml::tile::cp_async_commit();
    // The CTA's 32 intermediates lie in one row of scale tiles.
    if (tid < 2 * F::kXTiles) {
        const int up = tid / F::kXTiles, kt = tid % F::kXTiles;
        const std::uint16_t* tiles = fp8_scales<G>(work.record) + up * F::kGateTiles + (static_cast<int>(blockIdx.x) * kFp8B16Groups * 8 / kFp8Tile) * F::kXTiles;
        sm.scale[up][kt] = canon::bf16_to_f32(__ldg(tiles + kt));
    }
    const std::uint8_t* gate   = work.record + static_cast<std::size_t>(i0) * G::kHidden + half * kStages * kFp8Tile;
    auto& ring                 = sm.ring[warp];
    const std::uint64_t policy = l2_weight_policy(kExpertsLeaveL2);
    const auto issue           = [&](int stage) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { // 16 rows of eight 16-byte pieces
            const int r = lane / 8 + 4 * k, p = lane % 8;
            const std::uint8_t* src = gate + (r < 8 ? std::size_t{0} : F::kMatrixBytes) + static_cast<std::size_t>(r % 8) * G::kHidden + stage * kFp8Tile;
            cp_async_hint<16, Cache::cg>(ring[stage % kFp8B16Depth] + r * S::kRowStride + 16 * p, src + 16 * p, policy);
        }
    };
#pragma unroll
    for (int k = 0; k < kFp8B16Depth - 1; ++k) {
        issue(k);
        ggml::tile::cp_async_commit();
    }
    ggml::tile::cp_async_wait<kFp8B16Depth - 1>(); // x
    __syncthreads();                               // x and the scales
    float acc[Blocks][4] = {};
    const auto k_loop    = [&](auto load, const std::uint16_t* const* column) {
        for (int st = 0; st < kStages; ++st) {
            ggml::tile::cp_async_wait<kFp8B16Depth - 2>();
            __syncwarp();
            if (st + kFp8B16Depth - 1 < kStages) { issue(st + kFp8B16Depth - 1); }
            ggml::tile::cp_async_commit();
            const int kt         = half * kStages + st;
            float c[Blocks][4]   = {};
            const std::uint16_t* x[Blocks];
#pragma unroll
            for (int n8 = 0; n8 < Blocks; ++n8) { x[n8] = column[n8] + kt * kFp8Tile; }
            fp8_b16_tile<Blocks, S::kRowStride, 8 * S::kRowStride>(ring[st % kFp8B16Depth], g, t, x, load, c);
            const float gate_scale = sm.scale[0][kt], up_scale = sm.scale[1][kt];
#pragma unroll
            for (int n8 = 0; n8 < Blocks; ++n8) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { acc[n8][i] = __fmaf_rn(c[n8][i], i < 2 ? gate_scale : up_scale, acc[n8][i]); }
            }
            __syncwarp(); // every lane is done with this stage before a later issue refills it
        }
    };
    // A thread past the job's columns reads its last one; its sums are not used.
    const std::uint16_t* column[Blocks];
#pragma unroll
    for (int n8 = 0; n8 < Blocks; ++n8) {
        const int c = min(8 * n8 + g, count - 1);
        column[n8]  = shared_x ? reinterpret_cast<const std::uint16_t*>(sm.x[min(c, kFp8B16SharedX - 1)]) : row_of(c);
    }
    if (shared_x) {
        k_loop([](const uint2* p) { return *p; }, column);
    } else {
        k_loop([](const uint2* p) { return __ldg(p); }, column);
    }
    // The second half's sums take the rings' memory.
    auto* parts = reinterpret_cast<float (*)[32][Blocks][4]>(&sm.ring[0][0][0]);
    static_assert(sizeof(float) * kFp8B16Groups * 32 * Blocks * 4 <= sizeof(sm.ring));
    ggml::tile::cp_async_wait<0>();
    __syncthreads(); // every warp is done with its ring
    if (half == 1) {
#pragma unroll
        for (int n8 = 0; n8 < Blocks; ++n8) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { parts[rg][lane][n8][i] = acc[n8][i]; }
        }
    }
    __syncthreads();
    if (half == 0) {
#pragma unroll
        for (int n8 = 0; n8 < Blocks; ++n8) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = 8 * n8 + 2 * t + j;
                if (c < count) {
                    const std::uint16_t gate_y = fp8_b16_output(canon::add_rn(acc[n8][j], parts[rg][lane][n8][j]));
                    const std::uint16_t up_y   = fp8_b16_output(canon::add_rn(acc[n8][2 + j], parts[rg][lane][n8][2 + j]));
                    a.h_rows[static_cast<std::size_t>(first + c) * moe::wide::A16Planes<G>::kHRowElements + i0 + g] =
                        expert_lora::swiglu<kLora>(a.source.lora, kLora ? work.entry(c) : 0, i0 + g, gate_y, up_y);
                }
            }
        }
    }
    __syncthreads(); // the CTA's h stores come before its count (a cumulative release)
    if (tid == 0) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(a.job_ctas + job) : "memory"); }
}

// Rows r and r + 8, and columns c and c + 8, are never read by one load, so each pair lies together before one gap: with 16 columns
// 49,872 bytes, of which an SM still holds two blocks.
template <class G, int Blocks>
struct Fp8B16DownShared {
    static constexpr int kRowPair = 2 * G::kIntermediate + kFp8B16RowGap;
    static constexpr int kHBytes  = 2 * G::kIntermediate;
    alignas(16) uint4 line[kScaledLineVectors];
    float scale[Fp8Geometry<G>::kHTiles];
    alignas(16) std::uint8_t rows[kFp8B16DownWarps][8 * kRowPair];
    alignas(16) std::uint8_t h[8 * (Blocks * kHBytes + 16)];
    __device__ __forceinline__ std::uint8_t* row(int warp, int r) { return rows[warp] + (r % 8) * kRowPair + (r / 8) * G::kIntermediate; }
    __device__ __forceinline__ std::uint8_t* column(int c) { return h + (c % 8) * (Blocks * kHBytes + 16) + (c / 8) * kHBytes; }
};
static_assert(2 * (sizeof(Fp8B16DownShared<moe::Qwen4_35BExperts, 2>) + 1024) <= 100 * 1024);

template <class G, int Blocks>
__global__ void __launch_bounds__(kFp8B16Down, 1) down_kernel_fp8_b16(Fp8B16Args a) {
    using F = Fp8Geometry<G>;
    using S = Fp8B16DownShared<G, Blocks>;
    static_assert(G::kHidden % (16 * kFp8B16DownWarps) == 0 && kFp8Tile % (16 * kFp8B16DownWarps) == 0 && G::kIntermediate == 32 * 16);
    extern __shared__ __align__(16) unsigned char fp8_b16_shared[];
    auto& sm                   = *reinterpret_cast<S*>(fp8_b16_shared);
    const int job              = a.job_base + static_cast<int>(blockIdx.y);
    const PassJob work         = fp8_b16_job(a, job, sm.line);
    const std::uint8_t* record = work.record;
    const int first = work.first, count = work.count;
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32, g = lane / 4, t = lane % 4;
    const int row0 = (static_cast<int>(blockIdx.x) * kFp8B16DownWarps + warp) * 16;
    if (record != nullptr) { // the weights do not depend on h
        const std::uint8_t* src    = record + 2 * F::kMatrixBytes + static_cast<std::size_t>(row0) * G::kIntermediate + 16 * lane;
        const std::uint64_t policy = l2_weight_policy(kExpertsLeaveL2);
#pragma unroll
        for (int r = 0; r < 16; ++r) { cp_async_hint<16, Cache::cg>(sm.row(warp, r) + 16 * lane, src + r * G::kIntermediate, policy); }
        if (tid < F::kHTiles) { // the CTA's 64 rows lie in one row of scale tiles
            sm.scale[tid] = canon::bf16_to_f32(__ldg(fp8_scales<G>(record) + 2 * F::kGateTiles + (row0 / kFp8Tile) * F::kHTiles + tid));
        }
    }
    ggml::tile::cp_async_commit();
    // What follows is small and waits for this grid: it may take its places as soon as every CTA here has one.
    pdl::trigger_dependents();
    if (a.job_wait != 0) { // narrow_a16_mma.cuh's down pass explains the wait
        if (record != nullptr && tid == 0) { (void)wait_job_count(a.source, a.job_ctas + job, static_cast<std::uint32_t>(a.gate_up_ctas)); }
        __syncthreads();
    } else {
        pdl::wait_for_dependencies();
    }
    if (record == nullptr) { return; }
    constexpr int kChunks = 2 * G::kIntermediate / 16;
    for (int i = tid; i < count * kChunks; i += kFp8B16Down) {
        const int c = i / kChunks, k = i % kChunks;
        ggml::tile::cp_async16(sm.column(c) + 16 * k, a.h_rows + static_cast<std::size_t>(first + c) * moe::wide::A16Planes<G>::kHRowElements + 8 * k, 16);
    }
    ggml::tile::cp_async_commit();
    ggml::tile::cp_async_wait<0>();
    __syncthreads(); // h, the scales and every lane's weight copies
    const std::uint16_t* column[Blocks];
#pragma unroll
    for (int n8 = 0; n8 < Blocks; ++n8) { column[n8] = reinterpret_cast<const std::uint16_t*>(sm.column(min(8 * n8 + g, count - 1))); }
    float acc[Blocks][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < F::kHTiles; ++kt) {
        float c[Blocks][4] = {};
        const std::uint16_t* x[Blocks];
#pragma unroll
        for (int n8 = 0; n8 < Blocks; ++n8) { x[n8] = column[n8] + kt * kFp8Tile; }
        fp8_b16_tile<Blocks, S::kRowPair, G::kIntermediate>(sm.rows[warp] + kt * kFp8Tile, g, t, x, [](const uint2* p) { return *p; }, c);
        const float scale = sm.scale[kt];
#pragma unroll
        for (int n8 = 0; n8 < Blocks; ++n8) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[n8][i] = __fmaf_rn(c[n8][i], scale, acc[n8][i]); }
        }
    }
    auto* out = reinterpret_cast<std::uint16_t*>(a.outputs);
#pragma unroll
    for (int n8 = 0; n8 < Blocks; ++n8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = 8 * n8 + 2 * t + (i & 1);
            if (c < count) { out[static_cast<std::size_t>(work.entry(c)) * G::kHidden + row0 + g + (i < 2 ? 0 : 8)] = fp8_b16_output(acc[n8][i]); }
        }
    }
}

// One pass of a call of `columns` columns, every job on these kernels (fp8_b16_call). x is read as given; the caller has cleared the jobs'
// counts (prepare_x, or the plan that wrote the job lines).
void launch_expert_pass_fp8_b16(const bf16* x, int columns, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                                const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                                const moe::wide::ExpertsWorkspace& layout, bf16* outputs, cudaStream_t stream, PassPhase phase, PassPart part) {
    using G = moe::Qwen4_35BExperts;
    if (!fp8_b16_call(source, columns)) { throw std::logic_error("offloaded_sparse_moe: not a call of the block-FP8 BF16 passes"); }
    const Fp8B16Args args{reinterpret_cast<const std::uint16_t*>(x), dispatch, source, top_k, job_records, flags, base,
                          reinterpret_cast<std::uint16_t*>(layout.h_rows), layout.job_ctas, outputs, phase,
                          part != PassPart::Down ? 1 : 0, G::kIntermediate / (8 * kFp8B16Groups)};
    const auto launch = [&]<int Blocks>() {
        if (part != PassPart::Down) {
            with_expert_lora(source, [&]<bool kLora>() {
                CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, {dim3(args.gate_up_ctas, jobs), dim3(kFp8B16GateUp), 0, stream},
                                            gate_up_kernel_fp8_b16<G, Blocks, kLora>, args));
            });
            check_launch("fp8 BF16 gate/up");
        }
        if (part == PassPart::GateUp) { return; }
        const int shared = ops::detail::prepare_dynamic_shared<static_cast<int>(sizeof(Fp8B16DownShared<G, Blocks>)),
                                                               down_kernel_fp8_b16<G, Blocks>, true>();
        CUDA_CHECK(pdl::launch_with(part == PassPart::Down ? pdl::Dependency::Serialized : pdl::Dependency::Programmatic,
                                    {dim3(G::kHidden / (16 * kFp8B16DownWarps), jobs), dim3(kFp8B16Down), static_cast<std::size_t>(shared), stream},
                                    down_kernel_fp8_b16<G, Blocks>, args));
        check_launch("fp8 BF16 down");
    };
    if (columns <= 8) {
        launch.template operator()<1>();
    } else {
        launch.template operator()<2>();
    }
}
