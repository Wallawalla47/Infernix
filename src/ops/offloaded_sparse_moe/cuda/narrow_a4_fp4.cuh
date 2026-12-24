// The narrow route of Qwen4-35B-A3B's NVFP4 W4A4 experts on the block-scaled FP4 tensor cores (included by
// nvfp4_pass.cu after narrow_a4_mma.cuh): the jobs of calls of at most moe::kMaxColumns columns (decode and
// verification) and the narrow jobs of wider calls, at the 2,048 x 512 geometry, for banks whose experts share their
// gate and up input scales (a4_nmma_call). It runs the wide route's arithmetic (wide_expert.h): x and h quantized to A4
// by the canonical rule into the W4A4 plane layout (codes of elements j and j + 4 a byte, blocks in plane_block order,
// one E4M3 scale byte a block), the stored E2M1 codes with their E4M3 block scales, each output's sum one chain of
// mma.kind::mxf4nvf4.block_scale m16n8k64 steps in ascending K from zero, y = bf16_rn(acc * alpha), h = swiglu_bf16 of
// the BF16 gate and up, so a narrow job's outputs are the wide route's to the bit: an expert's arithmetic no longer
// follows its column count in a call. The canonical narrow kernels (narrow_a4_mma.cuh) sum the block products exactly
// in int64 instead, which their many integer instructions an output made slower than the 16-bit route at one and two
// columns (22.5 / 30.8 against 18.5 / 24.6 us a layer, 2026-12-05); Qwen3.8-Flash-Next keeps them (its CPU-served
// misses compute the canonical sums, which placement must not change).
//
// - Gate/up: a CTA owns kNmma4Warps row groups (32 intermediates: two A4 blocks of h), a warp a row group over the
//   whole K through a private cp.async ring. Tokens are the MMA's A operand (16 rows, the job's columns first, zero
//   codes and scales past them), the row group's 16 rows its two n = 8 B fragments (rg16_fragments, the wide
//   kernel's own decode of the staged record units): a thread then holds a column's gate and up row of one
//   intermediate in each fragment. The h values meet in shared memory and the CTA writes each column's two A4 blocks
//   into the entry's A4(h) row (the h block row, W4A4Planes<G>::kHRowStride, as the wide route's entries).
// - Down: a warp owns one output row group, its units copied before the PDL wait; the job's A4(h) rows then come to
//   shared memory.

namespace nfp4 {

using G35 = moe::Qwen4_35BExperts;
using P35 = moe::wide::A4Planes<G35>;
using W35 = moe::wide::W4A4Planes<G35>;

constexpr int kWarps      = kNmma4Warps;      // row groups of a gate/up CTA and of a down CTA
constexpr int kThreads    = 32 * kWarps;
constexpr int kStageUnits = kNmma4StageUnits; // units a stage of a gate/up warp's ring: two K64 steps
constexpr int kDepth      = kNmma4Depth;
constexpr int kStageBytes = kStageUnits * static_cast<int>(moe::kUnitBytes);
constexpr int kStages     = G35::kGateUpBlocks / kStageUnits;             // a gate/up warp's (whole K)
constexpr int kGateUpCtas = G35::kGateUpRowGroups / kWarps;               // per job
constexpr int kDownCtas   = G35::kDownRowGroups / kWarps;                 // per job
constexpr int kDownBytes  = G35::kDownBlocks * static_cast<int>(moe::kUnitBytes); // a row group's
constexpr int kCtaIntermediates = 8 * kWarps;                             // two A4 blocks of h
constexpr int kXRowBytes  = P35::kXRowBytes;
constexpr int kHRowBytes  = P35::kHCodeBytes + P35::kHScaleBytes;         // the part of an A4(h) row the kernels read
static_assert(kStageUnits % 4 == 0 && G35::kGateUpBlocks % kStageUnits == 0 && kStages >= kDepth, "whole K64 steps");
static_assert(G35::kDownBlocks % 4 == 0 && kHRowBytes % 16 == 0 && kXRowBytes % 16 == 0, "whole K64 steps, 16-byte rows");
static_assert(kCtaIntermediates == 32 && moe::kMaxColumns <= 8, "two h blocks a CTA; a job's columns fit eight A rows");

// One 16-element block b of a column's A4(x) with the job's input scale into a W4A4 plane row (wide_expert.cu's
// encode: codes of elements j and j + 4 in byte j, elements 8 + j and 12 + j in byte 4 + j, at 8 plane_block(b); the
// scale byte at kXCodeBytes + plane_block(b)).
__device__ __forceinline__ void encode_block(const std::uint16_t* column, float input_scale, int b, std::uint8_t* row) {
    const canon::A4Codes q = canon::quantize_a4_codes(column + 16 * b, input_scale);
    unsigned low = 0, high = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        low |= (static_cast<unsigned>(q.code[j]) | (static_cast<unsigned>(q.code[4 + j]) << 4)) << (8 * j);
        high |= (static_cast<unsigned>(q.code[8 + j]) | (static_cast<unsigned>(q.code[12 + j]) << 4)) << (8 * j);
    }
    const int position = moe::wide::plane_block(b);
    *reinterpret_cast<uint2*>(row + 8 * position) = make_uint2(low, high);
    row[P35::kXCodeBytes + position]             = q.scale_word;
}

// Each narrow job's columns' A4(x) rows once per call (encode_nmma4_kernel's role): CTA (job, c), one block a thread.
__global__ void __launch_bounds__(G35::kHidden / 16) encode_kernel(Nmma4Args a) {
    pdl::trigger_dependents(); // the gate/up pass may launch and start its weight copies; it reads x_rows after its wait
    const MoeDispatch& dispatch = a.dispatch;
    const int job = a.job_base + static_cast<int>(blockIdx.x), c = static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (a.cpu_flags != nullptr && a.cpu_flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    if (pass_record(a.phase, a.source, expert, a.job_records, job) == nullptr) { return; }
    const moe::ExpertScales scales = a.source.scales[expert];
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (c >= count || moe::wide_route(moe::route_count(dispatch, expert), scales)) { return; }
    const int token = moe::wide::entry_column(dispatch.entries[first + c], a.top_k, dispatch.shared_first);
    encode_block(a.x + static_cast<std::size_t>(token) * G35::kHidden, scales.input_gate, static_cast<int>(threadIdx.x),
                 a.x_rows + static_cast<std::size_t>(first + c) * kXRowBytes);
}

// The A fragment of one K64 step from a column's plane row (16 rows: row g the thread's column g, rows 8-15 past
// every job's columns) and the scale word this lane supplies (row ((lane & 1) << 3) | (lane >> 2)), as the wide
// kernel's ldmatrix and scale lanes read the same bytes: a0 / a2 are bytes 4 t and 16 + 4 t of the step's 32, the
// scale word the step's four scale bytes (slot-block order 0, 2, 1, 3 by the plane order).
struct AStep {
    unsigned a0, a2, sfa;
};
__device__ __forceinline__ AStep a_step(const std::uint8_t* row_g, const std::uint8_t* row_s, int code_bytes, int step,
                                        int t) {
    AStep s{0, 0, 0};
    if (row_g != nullptr) {
        s.a0 = *reinterpret_cast<const unsigned*>(row_g + 32 * step + 4 * t);
        s.a2 = *reinterpret_cast<const unsigned*>(row_g + 32 * step + 16 + 4 * t);
    }
    if (row_s != nullptr) { s.sfa = *reinterpret_cast<const unsigned*>(row_s + code_bytes + 4 * step); }
    return s;
}

// A gate/up CTA's shared memory, sized at launch by the call's columns T: the warps' rings, then T plane rows of
// A4(x), whose memory the T rows of BF16 h reuse after the K loop.
struct GateUpLayout {
    static constexpr int kRing = 0;
    static constexpr int kRingBytes = kWarps * kDepth * kStageBytes;
    static constexpr int kX = kRing + kRingBytes;
    static_assert(kRingBytes % 16 == 0 && kCtaIntermediates * 2 <= kXRowBytes, "16-byte rows; a column's h fits its x row");
    __host__ __device__ static constexpr int bytes(int columns) { return kX + columns * kXRowBytes; }
};

template <bool kLora>
__global__ void __launch_bounds__(kThreads) gate_up_kernel(Nmma4Args a, int columns) {
    extern __shared__ __align__(16) unsigned char nfp4_gu_shared[];
    auto* ring_base = reinterpret_cast<std::uint8_t (*)[kDepth][kStageBytes]>(nfp4_gu_shared + GateUpLayout::kRing);
    auto* sx        = reinterpret_cast<std::uint8_t (*)[kXRowBytes]>(nfp4_gu_shared + GateUpLayout::kX);
    auto* sh        = reinterpret_cast<std::uint16_t (*)[kCtaIntermediates]>(nfp4_gu_shared + GateUpLayout::kX);
    (void)columns;
    pdl::trigger_dependents(); // the down pass reads h only after its wait
    const MoeDispatch& dispatch = a.dispatch;
    const int job = a.job_base + static_cast<int>(blockIdx.y);
    const auto idle = [&] {
        if (a.x_rows != nullptr) { pdl::wait_for_dependencies(); }
    };
    if (job >= *dispatch.job_count || (a.cpu_flags != nullptr && a.cpu_flags[job] != 0)) { return idle(); }
    const int expert           = dispatch.jobs[job];
    const std::uint8_t* record = pass_record(a.phase, a.source, expert, a.job_records, job);
    if (record == nullptr) { return idle(); }
    const moe::ExpertScales scales = a.source.scales[expert];
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { return idle(); }
    const int lane = static_cast<int>(threadIdx.x) % 32, rg = static_cast<int>(threadIdx.x) / 32;
    const int g = lane / 4, t = lane % 4;
    const int group = static_cast<int>(blockIdx.x) * kWarps + rg;
    const std::uint8_t* units = record + static_cast<std::size_t>(group) * G35::kGateUpBlocks * moe::kUnitBytes;
    auto& ring = ring_base[rg];
    const auto issue = [&](int stage) {
        const std::uint8_t* src = units + static_cast<std::size_t>(stage) * kStageBytes;
        for (int i = lane; i < kStageBytes / 16; i += 32) { ggml::tile::cp_async16(ring[stage % kDepth] + 16 * i, src + 16 * i, 16); }
    };
#pragma unroll
    for (int k = 0; k < kDepth - 1; ++k) {
        issue(k);
        ggml::tile::cp_async_commit();
    }
    if (a.x_rows != nullptr) {
        pdl::wait_for_dependencies();
        constexpr int kWords = kXRowBytes / 16;
        const auto* src = reinterpret_cast<const uint4*>(a.x_rows + static_cast<std::size_t>(first) * kXRowBytes);
        for (int i = static_cast<int>(threadIdx.x); i < count * kWords; i += kThreads) {
            *reinterpret_cast<uint4*>(sx[i / kWords] + 16 * (i % kWords)) = __ldcg(src + i);
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < count * (G35::kHidden / 16); i += kThreads) {
            const int c = i / (G35::kHidden / 16), b = i % (G35::kHidden / 16);
            const int token = moe::wide::entry_column(dispatch.entries[first + c], a.top_k, dispatch.shared_first);
            encode_block(a.x + static_cast<std::size_t>(token) * G35::kHidden, scales.input_gate, b, sx[c]);
        }
    }
    __syncthreads(); // x rows
    const int sfa_row        = ((lane & 1) << 3) | (lane >> 2);
    const std::uint8_t* xg   = g < count ? sx[g] : nullptr;
    const std::uint8_t* xs   = sfa_row < count ? sx[sfa_row] : nullptr;
    float acc[2][4] = {};
    for (int st = 0; st < kStages; ++st) {
        ggml::tile::cp_async_wait<kDepth - 2>();
        __syncwarp();
        if (st + kDepth - 1 < kStages) { issue(st + kDepth - 1); }
        ggml::tile::cp_async_commit();
        const std::uint8_t* stage = ring[st % kDepth];
#pragma unroll
        for (int k64 = 0; k64 < kStageUnits / 4; ++k64) {
            unsigned lo[2], hi[2], scale_lo, scale_hi;
            moe::wide::rg16_fragments(stage + 4 * k64 * static_cast<int>(moe::kUnitBytes), g, t, lo, hi, scale_lo, scale_hi);
            const AStep s = a_step(xg, xs, P35::kXCodeBytes, st * (kStageUnits / 4) + k64, t);
            mma_nvfp4_e4m3(acc[0][0], acc[0][1], acc[0][2], acc[0][3], s.a0, 0U, s.a2, 0U, lo[0], lo[1], s.sfa, scale_lo);
            mma_nvfp4_e4m3(acc[1][0], acc[1][1], acc[1][2], acc[1][3], s.a0, 0U, s.a2, 0U, hi[0], hi[1], s.sfa, scale_hi);
        }
        __syncwarp(); // every lane is done with this stage before a later issue refills it
    }
    ggml::tile::cp_async_wait<0>();
    __syncthreads(); // every warp is done with the x rows, whose memory the h rows reuse
    // Fragment f's columns 2 t and 2 t + 1 are intermediate 4 f + t's gate and up rows of this row group (row 2 i is
    // intermediate i's gate, 2 i + 1 its up); the thread's column is g (rows 8-15 hold no column).
    if (g < count) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const std::uint16_t gate = canon::f32_to_bf16_rn(canon::mul_rn(acc[f][0], scales.alpha_gate));
            const std::uint16_t up   = canon::f32_to_bf16_rn(canon::mul_rn(acc[f][1], scales.alpha_up));
            const int k               = rg * 8 + 4 * f + t;
            sh[g][k] = expert_lora::swiglu<kLora>(a.source.lora, kLora ? dispatch.entries[first + g] : 0, static_cast<int>(blockIdx.x) * kCtaIntermediates + k, gate, up);
        }
    }
    __syncthreads();
    // The CTA's two A4 blocks of h for each column with the down input scale, as the wide route's epilogue forms them
    // (a4_scale_word of the block's amax, a4_code of each value, zero codes under a zero scale).
    constexpr int kBlocks = kCtaIntermediates / 16;
    for (int i = static_cast<int>(threadIdx.x); i < count * kBlocks; i += kThreads) {
        const int c = i / kBlocks, blk = i % kBlocks;
        const std::uint16_t* h = &sh[c][16 * blk];
        float amax = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = canon::f32_from_bits(canon::f32_bits(canon::bf16_to_f32(h[j])) & 0x7FFFFFFFU);
            amax = v > amax ? v : amax;
        }
        const std::uint8_t scale = canon::a4_scale_word(amax, scales.input_down);
        unsigned code[16] = {};
        if (canon::e4m3_scaled(scale) != 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) { code[j] = canon::a4_code(canon::bf16_to_f32(h[j]), scale, scales.input_down); }
        }
        unsigned low = 0, high = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            low |= (code[j] | (code[4 + j] << 4)) << (8 * j);
            high |= (code[8 + j] | (code[12 + j] << 4)) << (8 * j);
        }
        const int position = moe::wide::plane_block(static_cast<int>(blockIdx.x) * kBlocks + blk);
        std::uint8_t* row  = reinterpret_cast<std::uint8_t*>(a.h_blocks) + static_cast<std::size_t>(first + c) * W35::kHRowStride;
        *reinterpret_cast<uint2*>(row + 8 * position) = make_uint2(low, high);
        row[P35::kHCodeBytes + position]             = scale;
    }
    if (a.job_wait != 0) {
        __syncthreads();
        if (threadIdx.x == 0) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(a.job_ctas + job) : "memory"); }
    }
}

// A down CTA's shared memory: the warps' row groups, then the job's A4(h) rows (as many as the call's columns).
struct DownShared {
    alignas(16) std::uint8_t units[kWarps][kDownBytes];
    alignas(16) std::uint8_t h[1][kHRowBytes]; // [columns] at launch
};
inline std::size_t down_shared_bytes(int columns) {
    return offsetof(DownShared, h) + static_cast<std::size_t>(columns) * kHRowBytes;
}

__global__ void __launch_bounds__(kThreads) down_kernel(Nmma4Args a) {
    extern __shared__ __align__(16) unsigned char nfp4_down_shared[];
    auto& sm = *reinterpret_cast<DownShared*>(nfp4_down_shared);
    const MoeDispatch& dispatch = a.dispatch;
    const int job = a.job_base + static_cast<int>(blockIdx.y);
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    moe::ExpertScales scales{};
    if (job < *dispatch.job_count && (a.cpu_flags == nullptr || a.cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(a.phase, a.source, expert, a.job_records, job);
    }
    if (record != nullptr) {
        scales = a.source.scales[expert];
        first  = dispatch.offsets[expert];
        count  = dispatch.offsets[expert + 1] - first;
        if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { record = nullptr; }
    }
    const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
    const int g = lane / 4, t = lane % 4;
    const int group = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (record != nullptr) {
        const std::uint8_t* src = record + G35::kGateUpBytes + static_cast<std::size_t>(group) * kDownBytes;
        for (int i = lane; i < kDownBytes / 16; i += 32) { ggml::tile::cp_async16(sm.units[warp] + 16 * i, src + 16 * i, 16); }
    }
    ggml::tile::cp_async_commit();
    if (a.job_wait != 0) {
        if (record != nullptr && threadIdx.x == 0) {
            (void)wait_job_count(a.source, a.job_ctas + job, static_cast<std::uint32_t>(kGateUpCtas));
        }
        __syncthreads();
    } else {
        pdl::wait_for_dependencies();
    }
    if (record == nullptr) { return; }
    constexpr int kWords = kHRowBytes / 16;
    for (int i = static_cast<int>(threadIdx.x); i < count * kWords; i += kThreads) {
        const int c = i / kWords, w = i % kWords;
        const auto* src = reinterpret_cast<const uint4*>(reinterpret_cast<const std::uint8_t*>(a.h_blocks) +
                                                         static_cast<std::size_t>(first + c) * W35::kHRowStride);
        *reinterpret_cast<uint4*>(sm.h[c] + 16 * w) = __ldcg(src + w);
    }
    ggml::tile::cp_async_wait<0>();
    __syncthreads(); // the h rows and every lane's weight copies
    const int sfa_row      = ((lane & 1) << 3) | (lane >> 2);
    const std::uint8_t* hg = g < count ? sm.h[g] : nullptr;
    const std::uint8_t* hs = sfa_row < count ? sm.h[sfa_row] : nullptr;
    const std::uint8_t* units = sm.units[warp];
    float acc[2][4] = {};
#pragma unroll 2
    for (int k64 = 0; k64 < G35::kDownBlocks / 4; ++k64) {
        unsigned lo[2], hi[2], scale_lo, scale_hi;
        moe::wide::rg16_fragments(units + 4 * k64 * static_cast<int>(moe::kUnitBytes), g, t, lo, hi, scale_lo, scale_hi);
        const AStep s = a_step(hg, hs, P35::kHCodeBytes, k64, t);
        mma_nvfp4_e4m3(acc[0][0], acc[0][1], acc[0][2], acc[0][3], s.a0, 0U, s.a2, 0U, lo[0], lo[1], s.sfa, scale_lo);
        mma_nvfp4_e4m3(acc[1][0], acc[1][1], acc[1][2], acc[1][3], s.a0, 0U, s.a2, 0U, hi[0], hi[1], s.sfa, scale_hi);
    }
    if (g < count) {
        auto* out = reinterpret_cast<std::uint16_t*>(a.outputs) + static_cast<std::size_t>(dispatch.entries[first + g]) * G35::kHidden;
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const std::uint32_t y0 = canon::f32_to_bf16_rn(canon::mul_rn(acc[f][0], scales.alpha_down));
            const std::uint32_t y1 = canon::f32_to_bf16_rn(canon::mul_rn(acc[f][1], scales.alpha_down));
            *reinterpret_cast<std::uint32_t*>(out + group * 16 + 8 * f + 2 * t) = y0 | (y1 << 16);
        }
    }
}

// One pass at Qwen4-35B-A3B's geometry: an encode (calls of kNmma4EncodeMinColumns or more), the gate/up CTAs and the
// down CTAs of each job, as launch_expert_pass_a4_nmma_g launches the canonical kernels.
template <bool kLora>
void launch_pass(const bf16* x, int columns, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                        const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                        const moe::wide::ExpertsWorkspace& layout, bf16* outputs, cudaStream_t stream, PassPhase phase,
                        PassPart part) {
    const bool encoded = layout.x_plane != nullptr && std::min(columns, moe::kMaxColumns) >= kNmma4EncodeMinColumns;
    Nmma4Args args{reinterpret_cast<const std::uint16_t*>(x), dispatch, source, top_k, job_records, flags, base,
                   layout.h_blocks, outputs, phase, encoded ? layout.x_plane : nullptr};
    args.job_ctas = layout.job_ctas;
    args.job_wait = part != PassPart::Down && layout.job_ctas != nullptr ? 1 : 0;
    static const bool configured = [] {
        const auto set = [](auto kernel, std::size_t bytes) {
            return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) ==
                       cudaSuccess &&
                   cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared) == cudaSuccess;
        };
        return set(gate_up_kernel<kLora>, static_cast<std::size_t>(GateUpLayout::bytes(moe::kMaxColumns))) &&
               set(down_kernel, down_shared_bytes(moe::kMaxColumns));
    }();
    if (!configured) { throw std::runtime_error("offloaded_sparse_moe: the A4 FP4 narrow kernels' shared memory"); }
    const int call_columns = std::min(columns, moe::kMaxColumns);
    if (part != PassPart::Down) {
        if (encoded && !layout.x_entries_encoded) { // else the wide route's prepare wrote every entry's row
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized,
                                        {dim3(jobs, call_columns), dim3(G35::kHidden / 16), 0, stream}, encode_kernel, args));
            check_launch("A4 FP4 narrow x encode");
        }
        CUDA_CHECK(pdl::launch_with(encoded && !layout.x_entries_encoded ? pdl::Dependency::Programmatic
                                                                         : pdl::Dependency::Serialized,
                                    {dim3(kGateUpCtas, jobs), dim3(kThreads),
                                     static_cast<std::size_t>(GateUpLayout::bytes(call_columns)), stream},
                                    gate_up_kernel<kLora>, args, call_columns));
        check_launch("A4 FP4 narrow gate/up");
    }
    if (part == PassPart::GateUp) { return; }
    CUDA_CHECK(pdl::launch_with(part == PassPart::Down ? pdl::Dependency::Serialized : pdl::Dependency::Programmatic,
                                {dim3(kDownCtas, jobs), dim3(kThreads), down_shared_bytes(call_columns), stream},
                                down_kernel, args));
    check_launch("A4 FP4 narrow down");
}

} // namespace nfp4

void launch_expert_pass_a4_fp4(const bf16* x, int columns, const MoeDispatch& dispatch, const MoeExpertSource& source,
                               int top_k, const std::uint8_t* const* job_records, const std::int32_t* flags, int base,
                               int jobs, const moe::wide::ExpertsWorkspace& layout, bf16* outputs, cudaStream_t stream,
                               PassPhase phase, PassPart part) {
    with_expert_lora(source, [&]<bool kLora>() {
        nfp4::launch_pass<kLora>(x, columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase, part);
    });
}
