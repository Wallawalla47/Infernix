// offloaded_sparse_moe's NVFP4 narrow expert passes (passes.h): the exact W4A4 one-column kernels and the A16 and
// two-term A4 kernels below, then the narrow ring, the tensor-core narrow kernels and the row pairs; and the MXFP4
// banks' kernels (Mistral 5), which share the row pairs' A16 encoding.

#include "ops/offloaded_sparse_moe/cuda/nvfp4_bf16_weights.cuh"
#include "ops/mxfp4/mxfp4_exact.h"
#include "ops/offloaded_sparse_moe/cuda/pass_common.cuh"
#include "ops/offloaded_sparse_moe/mxfp4_tall.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/four_over_six.cuh"
#include "ops/linear/mxfp8/mxfp8_group.cuh"

#include <cuda_fp8.h>

#include <type_traits>

namespace infernix::ops::moe_nvfp4 {

// --------------------------------------------------------------------------------------- experts
//
// The W4A4 narrow kernels compute one column of a job at a time (a job of n columns makes n passes
// over its staged weights): at op level (frames, cold L2, uniform routing) they beat an eight-column
// form 1.26-2.3x at every width from one to 64 columns per expert, which was removed 2026-10-11.
// Taking a job's columns two at a time ("column pairs": each weight unit converted once per pair) measured
// flat (recipe C two-term MTP-3 0.9995x, Dense8 W4A4 1.000x; removed 2026-10-28): decode is bound by staging
// and the link, not this arithmetic.
//
// Half2 unit products. A unit's code byte 32q + 4i + j holds rows i (low nibble) and i + 8 (high nibble) at k = 4q + j.
// cvt.rn.f16x2.e2m1x2 turns it into the two E2M1 values as a half2 (low nibble in .x), so lane
// l = 8q + i of a warp takes code word q, i of a unit and accumulates rows i and i + 8 over its four
// k with three HFMA2 against the activation codes, stored with each code in both nibbles so the
// same conversion broadcasts them. Every value is a multiple of 1/2 at most 6 in magnitude, so the
// products are multiples of 1/4 at most 36 and a lane's four-term sum, at most 144, is exact in
// FP16 (ulp 1/8 below 256). Four times it is the lane's share of the doubled-code product sum
// P_b of design §16.2, an integer of at most 576: (P_q * Sw) * Sa summed over the four lanes of a
// row equals (P_b * Sw) * Sa, so the int64 row sums are exactly the CPU engine's.

// One column's A4 block: in byte j of dup[q] the E2M1 code of element
// 4q + j in both nibbles, and the block's e4m3_scaled scale.
struct ActCodes {
    std::uint32_t dup[4];
    std::int32_t scale;
};

__device__ __forceinline__ std::uint32_t dup_nibbles(std::uint32_t codes) { return codes | (codes << 4); }

// The E2M1 code of a doubled value c2 (e2m1_x2's inverse; zero maps to code 0).
__device__ __forceinline__ std::uint32_t e2m1_code_of_x2(int c2) {
    const int m = c2 < 0 ? -c2 : c2; // 0, 1, 2, 3, 4, 6, 8, 12
    const std::uint32_t idx = m <= 4 ? static_cast<std::uint32_t>(m) : m == 6 ? 5U : m == 8 ? 6U : 7U;
    return idx | (c2 < 0 ? 8U : 0U);
}

__device__ __forceinline__ ActCodes act_codes_of(const canon::A4Block& a) {
    ActCodes out;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        std::uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) { w |= e2m1_code_of_x2(a.c2[4 * q + j]) << (8 * j); }
        out.dup[q] = dup_nibbles(w);
    }
    out.scale = a.scale_scaled;
    return out;
}

// The four bytes of a word converted from E2M1 pairs to half2 (low nibble in .x).
__device__ __forceinline__ void e2m1x2_word_to_half2(std::uint32_t word, std::uint32_t (&h)[4]) {
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(word));
}

// Lane l = 8q + i's integer shares (P_q of rows i and i + 8) of one unit against one activation word.
__device__ __forceinline__ void unit_shares(std::uint32_t code_word, std::uint32_t act_word, int& lo, int& hi) {
    std::uint32_t w[4], a[4];
    e2m1x2_word_to_half2(code_word, w);
    e2m1x2_word_to_half2(act_word, a);
    __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&w[0]), *reinterpret_cast<const __half2*>(&a[0]));
#pragma unroll
    for (int j = 1; j < 4; ++j) {
        acc = __hfma2(*reinterpret_cast<const __half2*>(&w[j]), *reinterpret_cast<const __half2*>(&a[j]), acc);
    }
    const __half2 four = __hmul2(acc, __float2half2_rn(4.0F));
    lo = __half2int_rn(__low2half(four));
    hi = __half2int_rn(__high2half(four));
}

// Compact activations (the two-term kernels): a 16-element block's E2M1
// codes with element j at nibble j % 8 of word j / 8.

// Lane q's activation word of a block (ActCodes::dup's layout): byte j holds the code of element
// 4q + j in both nibbles. One byte permute spreads the lane's two code bytes, two masks split their
// nibbles and the shifts duplicate them.
__device__ __forceinline__ std::uint32_t compact_act_word(const std::uint32_t (&codes)[2], int q) {
    const std::uint32_t v  = __byte_perm(codes[q >> 1], 0U, (q & 1) != 0 ? 0x3322U : 0x1100U);
    const std::uint32_t lo = v & 0x000F000FU, hi = v & 0xF000F000U;
    return lo | (lo << 4) | hi | (hi >> 4);
}

// Four times the half2 values of an activation word: exact (at most 24), and a lane's four-term sums
// of products with the weights' E2M1 values are then integers of at most 576, exact in FP16, equal to
// unit_shares's 4 * acc.
__device__ __forceinline__ void act_half2_x4(std::uint32_t word, __half2 (&a)[4]) {
    std::uint32_t h[4];
    e2m1x2_word_to_half2(word, h);
    const __half2 four = __float2half2_rn(4.0F);
#pragma unroll
    for (int j = 0; j < 4; ++j) { a[j] = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), four); }
}

// A lane's integer shares (rows i and i + 8) of one converted weight word against one activation
// word converted by act_half2_x4: unit_shares's integers.
__device__ __forceinline__ void term_shares(const std::uint32_t (&w)[4], const __half2 (&a)[4], int& lo, int& hi) {
    __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&w[0]), a[0]);
#pragma unroll
    for (int j = 1; j < 4; ++j) { acc = __hfma2(*reinterpret_cast<const __half2*>(&w[j]), a[j], acc); }
    lo = __half2int_rn(__low2half(acc));
    hi = __half2int_rn(__high2half(acc));
}

// Lanes 0..15 of each row group's int64 sums: rows i (lo) and i + 8 (hi) per lane, the four lanes
// of a row reduced, as unit_sums leaves them.
template <int Groups, int Columns>
__device__ __forceinline__ void reduce_row_sums(std::int64_t (&lo)[Groups][Columns], std::int64_t (&hi)[Groups][Columns],
                                                std::int64_t (&s)[Groups][Columns]) {
    const int lane = static_cast<int>(threadIdx.x) % 32;
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
#pragma unroll
            for (int offset = 8; offset <= 16; offset <<= 1) {
                lo[g][c] += __shfl_xor_sync(0xFFFFFFFFU, lo[g][c], offset);
                hi[g][c] += __shfl_xor_sync(0xFFFFFFFFU, hi[g][c], offset);
            }
            s[g][c] = (lane & 8) != 0 ? hi[g][c] : lo[g][c];
        }
    }
}

// Exact sums of one column against `Groups` row groups: this warp's units over blocks b = warp,
// warp + kWarps, ... of every group (the groups of a block share its activation word), the int64
// sums of rows i and i + 8 per lane, then the four lanes of a row reduced so that lanes 0..15 hold
// row (lane & 15) of each group.
template <int Groups>
__device__ void unit_sums(const std::uint8_t* matrix, int blocks, const ActCodes* acts, std::int64_t (&s)[Groups]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int q = lane >> 3, i = lane & 7;
    std::int64_t lo[Groups], hi[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) { lo[g] = hi[g] = 0; }
    for (int b = warp; b < blocks; b += kWarps) {
        const ActCodes& a = acts[b];
        const std::uint32_t act_word = a.dup[q];
        const std::int32_t sa        = a.scale;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const std::uint8_t* unit = matrix + (static_cast<std::size_t>(g) * blocks + b) * moe::kUnitBytes;
            const std::uint32_t code_word = *reinterpret_cast<const std::uint32_t*>(unit + 32 * q + 4 * i);
            int p_lo, p_hi;
            unit_shares(code_word, act_word, p_lo, p_hi);
            // |P_q| <= 576 and Sw < 2^18: P_q * Sw fits int32.
            lo[g] += static_cast<std::int64_t>(p_lo * canon::e4m3_scaled(unit[128 + i])) * sa;
            hi[g] += static_cast<std::int64_t>(p_hi * canon::e4m3_scaled(unit[136 + i])) * sa;
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int offset = 8; offset <= 16; offset <<= 1) {
            lo[g] += __shfl_xor_sync(0xFFFFFFFFU, lo[g], offset);
            hi[g] += __shfl_xor_sync(0xFFFFFFFFU, hi[g], offset);
        }
        s[g] = (lane & 8) != 0 ? hi[g] : lo[g];
    }
}

// Quantizes column x[:, t] of entry `first` to A4 codes of blocks [0, blocks) with `scale` into smem (t the entry's
// column: a shared job's entries follow the routed ones, MoeDispatch::shared_first).
__device__ void quantize_column_codes(const bf16* __restrict__ x, int hidden, const std::int32_t* entries, int first,
                                      int top_k, int shared_first, float scale, ActCodes* acts, int blocks) {
    const int t = moe::wide::entry_column(entries[first], top_k, shared_first);
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const auto* v = reinterpret_cast<const std::uint16_t*>(x + static_cast<std::size_t>(t) * hidden + 16 * b);
        const canon::A4Codes c = canon::quantize_a4_codes(v, scale);
        ActCodes out;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const std::uint32_t w = static_cast<std::uint32_t>(c.code[4 * q]) |
                                    (static_cast<std::uint32_t>(c.code[4 * q + 1]) << 8) |
                                    (static_cast<std::uint32_t>(c.code[4 * q + 2]) << 16) |
                                    (static_cast<std::uint32_t>(c.code[4 * q + 3]) << 24);
            out.dup[q] = dup_nibbles(w);
        }
        out.scale = canon::e4m3_scaled(c.scale_word);
        acts[b]   = out;
    }
}

constexpr int kGateUpSliceBytes = kGateUpGroups * moe::kGateUpBlocks * static_cast<int>(moe::kUnitBytes); // 46,080
constexpr int kDownSliceBytes   = kDownGroups * moe::kDownBlocks * static_cast<int>(moe::kUnitBytes);     // 23,040
static_assert(kGateUpSliceBytes % 16 == 0 && kDownSliceBytes % 16 == 0);

// The W4A4 one-column kernels at geometry G (a4_shape): a gate/up CTA's slice of kGateUpGroups row groups (Flash-Next
// 46,080 bytes, Qwen4-35B-A3B 36,864) and a down CTA's of kDownGroups (23,040 and 18,432).
template <class G>
inline constexpr int kGateUpSliceBytesA4 = kGateUpGroups * G::kGateUpBlocks * static_cast<int>(moe::kUnitBytes);
template <class G>
inline constexpr int kDownSliceBytesA4 = kDownGroups * G::kDownBlocks * static_cast<int>(moe::kUnitBytes);

template <class G>
struct GateUpShared {
    alignas(16) std::uint8_t stage[kGateUpSliceBytesA4<G>];
    // The activations are read only by unit_sums and the partial sums are written
    // only after the barrier that follows it, so they share storage. That keeps the CTA (50,112 B
    // at Flash-Next's geometry) under half of an SM's 100 KB, so two of them fit per SM.
    union {
        ActCodes acts[G::kGateUpBlocks];
        std::int64_t partial[kWarps][16 * kGateUpGroups];
    };
    std::uint16_t y[16 * kGateUpGroups];
    std::uint16_t h[16];
};

static_assert(sizeof(GateUpShared<moe::FlashNextExperts>) + 1024 <= 102400 / 2 &&
                  sizeof(GateUpShared<moe::Qwen4_35BExperts>) + 1024 <= 102400 / 2,
              "two gate/up CTAs must fit an SM");

template <class G, bool kLora>
__global__ void __launch_bounds__(kThreads, 2)
    gate_up_kernel(const bf16* __restrict__ x, int hidden, MoeDispatch dispatch,
                   MoeExpertSource source, int top_k, const std::uint8_t* const* __restrict__ job_records,
                   const std::int32_t* __restrict__ cpu_flags, int job_base, canon::A4Block* __restrict__ h_blocks,
                   PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm       = *reinterpret_cast<GateUpShared<G>*>(smem_raw);
    const int job  = job_base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (cpu_flags != nullptr && cpu_flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int slice  = blockIdx.x; // row groups 2*slice, 2*slice+1; h block `slice`
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }
    const moe::ExpertScales scales = source.scales[expert];
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const bool split_input = scales.input_up != scales.input_gate;
    stage_async(record + static_cast<std::size_t>(kGateUpGroups * slice) * G::kGateUpBlocks * moe::kUnitBytes,
                sm.stage, kGateUpSliceBytesA4<G>);
    for (int c = 0; c < count; ++c) { // one pass per column of the job
        // Gate rows are even, up rows odd; with distinct input scales the up rows use their own A4.
        for (int parity = 0; parity < (split_input ? 2 : 1); ++parity) {
            __syncthreads();
            const float input_scale = parity == 0 ? scales.input_gate : scales.input_up;
            quantize_column_codes(x, hidden, dispatch.entries, first + c, top_k, dispatch.shared_first, input_scale,
                                  sm.acts, G::kGateUpBlocks);
            stage_wait();
            // The down pass (a programmatic dependent in captured graphs) may launch once every CTA has its
            // slice: its CTAs then fetch their weights while this pass computes and finishes.
            pdl::trigger_dependents();
            __syncthreads();
            std::int64_t s[kGateUpGroups];
            unit_sums<kGateUpGroups>(sm.stage, G::kGateUpBlocks, sm.acts, s);
            __syncthreads(); // every warp has read sm.acts before sm.partial overwrites it
            if (lane < 16) {
#pragma unroll
                for (int g = 0; g < kGateUpGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
            }
            __syncthreads();
            for (int row = threadIdx.x; row < 16 * kGateUpGroups; row += blockDim.x) {
                const bool gate = (row & 1) == 0;
                if (split_input && gate != (parity == 0)) { continue; }
                std::int64_t total = 0;
                for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
                sm.y[row] = canon::a4_row_output(total, gate ? scales.alpha_gate : scales.alpha_up);
            }
        }
        __syncthreads();
        for (int k = threadIdx.x; k < 16; k += blockDim.x) {
            sm.h[k] = expert_lora::swiglu<kLora>(source.lora, kLora ? dispatch.entries[first + c] : 0, 16 * slice + k, sm.y[2 * k], sm.y[2 * k + 1]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            h_blocks[static_cast<std::size_t>(first + c) * G::kHBlocks + slice] =
                canon::quantize_a4_block(sm.h, scales.input_down);
        }
    }
}

template <class G>
struct DownShared {
    alignas(16) std::uint8_t stage[kDownSliceBytesA4<G>];
    ActCodes acts[G::kHBlocks];
    std::int64_t partial[kWarps][16 * kDownGroups];
};

template <class G>
__global__ void __launch_bounds__(kThreads)
    down_kernel(MoeDispatch dispatch, MoeExpertSource source, int hidden,
                const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ cpu_flags,
                int job_base, const canon::A4Block* __restrict__ h_blocks, int columns_out,
                bf16* __restrict__ outputs, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<DownShared<G>*>(smem_raw);
    const int job = job_base + static_cast<int>(blockIdx.y);
    const int tile = blockIdx.x; // down row groups 4*tile .. 4*tile+3
    // Launched as a programmatic dependent of the gate/up pass: everything read before the PDL wait (the
    // dispatch, the CPU flags, the job records, the frames and the weights) was written before that pass
    // started; only h_blocks, its output, is read after the wait. Every CTA waits, so this grid's
    // completion implies the gate/up pass's.
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    if (job < *dispatch.job_count && (cpu_flags == nullptr || cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(phase, source, expert, job_records, job);
    }
    moe::ExpertScales scales{};
    if (record != nullptr) {
        scales = source.scales[expert];
        first  = dispatch.offsets[expert];
        count  = dispatch.offsets[expert + 1] - first;
        if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { record = nullptr; }
    }
    if (record != nullptr) {
        stage_async(record + G::kGateUpBytes +
                        static_cast<std::size_t>(kDownGroups * tile) * G::kDownBlocks * moe::kUnitBytes,
                    sm.stage, kDownSliceBytesA4<G>);
    }
    pdl::wait_for_dependencies();
    if (record == nullptr) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int c = 0; c < count; ++c) { // one pass per column of the job
        __syncthreads();
        for (int i = threadIdx.x; i < G::kHBlocks; i += blockDim.x) {
            sm.acts[i] = act_codes_of(h_blocks[static_cast<std::size_t>(first + c) * G::kHBlocks + i]);
        }
        stage_wait();
        __syncthreads();
        std::int64_t s[kDownGroups];
        unit_sums<kDownGroups>(sm.stage, G::kDownBlocks, sm.acts, s);
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kDownGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
        }
        __syncthreads();
        const int column = dispatch.entries[first + c];
        for (int row = threadIdx.x; row < 16 * kDownGroups; row += blockDim.x) {
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
            const std::uint16_t y = canon::a4_row_output(total, scales.alpha_down);
            reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * hidden +
                                                      16 * kDownGroups * tile + row] = y;
        }
    }
    (void)columns_out;
}

// One pass of the W4A4 one-column kernels at geometry G (a4_shape): a gate/up CTA per 16 intermediates (one A4 block
// of h) and a down CTA per 64 output rows of each job.
template <class G, bool kLora>
void launch_expert_pass_a4(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                           const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                           canon::A4Block* h_blocks, int columns_out, bf16* outputs, cudaStream_t stream, PassPhase phase,
                           PassPart part) {
    static_assert(G::kGateUpRowGroups / kGateUpGroups == G::kHBlocks, "a gate/up CTA produces one A4 block of h");
    static_assert(G::kDownRowGroups % kDownGroups == 0, "every down CTA owns whole row groups");
    static const bool configured = [] {
        return cudaFuncSetAttribute(gate_up_kernel<G, kLora>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(GateUpShared<G>))) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(DownShared<G>))) == cudaSuccess &&
               cudaFuncSetAttribute(gate_up_kernel<G, kLora>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel<G>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    }();
    if (!configured) { throw std::runtime_error("offloaded_sparse_moe: the W4A4 narrow kernels' shared memory"); }
    if (part != PassPart::Down) {
        gate_up_kernel<G, kLora><<<dim3(G::kGateUpRowGroups / kGateUpGroups, jobs), kThreads, sizeof(GateUpShared<G>), stream>>>(
            x, G::kHidden, dispatch, source, top_k, job_records, flags, base, h_blocks, phase);
        check_launch("gate/up");
    }
    if (part == PassPart::GateUp) { return; }
    // A programmatic dependent of the gate/up pass in captured graphs (down_kernel's PDL contract).
    CUDA_CHECK(pdl::launch_with(part == PassPart::Down ? pdl::Dependency::Serialized : pdl::Dependency::Programmatic,
                                {dim3(G::kDownRowGroups / kDownGroups, jobs), dim3(kThreads), sizeof(DownShared<G>), stream},
                                down_kernel<G>, dispatch, source, static_cast<int>(G::kHidden), job_records, flags, base,
                                static_cast<const canon::A4Block*>(h_blocks), columns_out, outputs, phase));
}

void launch_expert_pass(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                        const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                        canon::A4Block* h_blocks, int columns_out, bf16* outputs, cudaStream_t stream,
                        PassPhase phase = PassPhase::All, PassPart part = PassPart::Both) {
    moe::with_nmma_geometry(source.shape, [&]<class G>() { // a4_shape (moe_experts checks)
        with_expert_lora(source, [&]<bool kLora>() {
            launch_expert_pass_a4<G, kLora>(x, dispatch, source, top_k, job_records, flags, base, jobs, h_blocks, columns_out, outputs, stream, phase, part);
        });
    });
}

// ------------------------------------------------------------------------ A16 narrow route (§16.2.1)
//
// Experts stored without activation scales: x and h are encoded per column (canon::a16_value) and
// every product is three dp4a (signed codes times the unsigned lo and mid bytes and the signed hi
// bytes of X), so P_b and the int64 row sums are the CPU engine's bit for bit. Gate/up CTAs write
// h in BF16 to the entry's row of the workspace's h rows (wide_expert.h); down CTAs encode it under
// its own column exponent.

constexpr int kA16PassColumns = 4; // columns per pass of the multi-column A16 kernels
// Calls of at most this many columns take the one-column A16 kernels. They are faster only for an
// expert of one column (op level, frames, cold L2, uniform routing: 18-22 % at one column, 8-34 %
// slower at 2-8), and a call wider than four columns mostly holds experts of several (an MTP row's
// drafts route alike): C = 2 MTP decode measured 0.8 % faster at 4 than at 8 (C = 8 plain decode,
// independent rows, 1.7 % slower; C = 1 equal), 2026-10-11.
constexpr int kA16OneColumnCalls = 4;

// An encoded A16 block in the layout the dp4a loop reads: four elements' bytes per word.
struct A16Act {
    std::uint32_t lo[4];
    std::uint32_t mid[4];
    std::int32_t hi[4];
};

// Signed bytes of a times unsigned bytes of b, plus c (PTX dp4a.s32.u32).
__device__ __forceinline__ int dp4a_su(int a, std::uint32_t b, int c) {
    int d;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// A 16-byte load, through L2 when the data was written by other CTAs of the running kernel.
template <bool kL2>
__device__ __forceinline__ uint4 load16(const uint4* p) {
    if constexpr (kL2) { return __ldcg(p); }
    return *p;
}

// The thread group a cooperative routine runs in: every thread of a kThreads-thread CTA.
struct CtaGroup {
    static constexpr int kThreads = ::infernix::ops::kThreads;
    __device__ static int thread() { return static_cast<int>(threadIdx.x); }
    __device__ static void sync() { __syncthreads(); }
};

// Encodes `n` <= Columns BF16 columns of `length` elements, column c at base(c), into acts
// [c][length / 16] with their exponents in emax[c]. Every thread of `Group` (kWarps warps) calls it;
// it ends with the group's barrier. kL2 reads the columns through L2 (written by other CTAs of this
// kernel).
template <int Columns, bool kL2 = false, class Group = CtaGroup, class Base>
__device__ void encode_a16_columns(Base base, int n, int length, A16Act* acts, int* emax,
                                   unsigned (&key)[kWarps][Columns]) {
    static_assert(Group::kThreads == kThreads, "the encode reduces over kWarps warps");
    const int tid  = Group::thread();
    const int lane = tid % 32, warp = tid / 32;
    const int vectors = length / 8; // uint4 loads of 8 elements
    unsigned m[Columns];
#pragma unroll
    for (int c = 0; c < Columns; ++c) { m[c] = 0; }
    for (int i = tid; i < n * vectors; i += Group::kThreads) {
        const int c   = i / vectors;
        const uint4 v = load16<kL2>(reinterpret_cast<const uint4*>(base(c)) + i % vectors);
        const unsigned words[4] = {v.x, v.y, v.z, v.w};
        unsigned mm = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) { mm = max(mm, max(words[w] & 0x7FFFU, (words[w] >> 16) & 0x7FFFU)); }
#pragma unroll
        for (int cc = 0; cc < Columns; ++cc) {
            if (cc == c) { m[cc] = max(m[cc], mm); }
        }
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        m[c] = __reduce_max_sync(0xFFFFFFFFU, m[c]);
        if (lane == 0) { key[warp][c] = m[c]; }
    }
    Group::sync();
    if (tid < n) {
        unsigned k = 0;
        for (int w = 0; w < kWarps; ++w) { k = max(k, key[w][tid]); }
        emax[tid] = k >= 0x7F80U ? canon::kA16NonFinite : max(static_cast<int>(k >> 7), 1);
    }
    Group::sync();
    const int blocks = length / 16;
    for (int i = tid; i < n * blocks; i += Group::kThreads) {
        const int c = i / blocks, b = i % blocks;
        const int e = emax[c];
        const auto* src = reinterpret_cast<const uint4*>(base(c) + 16 * b);
        const uint4 v0 = load16<kL2>(src), v1 = load16<kL2>(src + 1);
        const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        A16Act out{};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const auto h  = static_cast<std::uint16_t>(j % 2 == 0 ? words[j / 2] & 0xFFFFU : words[j / 2] >> 16);
            const auto xv = static_cast<std::uint32_t>(e == canon::kA16NonFinite ? 0 : canon::a16_value(h, e));
            const int q = j / 4, s = 8 * (j % 4);
            out.lo[q] |= (xv & 0xFFU) << s;
            out.mid[q] |= ((xv >> 8) & 0xFFU) << s;
            out.hi[q] = static_cast<std::int32_t>(static_cast<std::uint32_t>(out.hi[q]) | (((xv >> 16) & 0xFFU) << s));
        }
        acts[c * blocks + b] = out;
    }
    Group::sync();
}

// Exact sums S[g][c] of row (lane & 15) of `Groups` row groups, A16 activations (§16.2.1). P is
// assembled in wrapping arithmetic: its true value fits int32.
template <int Groups, int Columns>
__device__ void unit_sums_a16(const std::uint8_t* matrix, int blocks, const A16Act* acts, int n,
                              std::int64_t (&s)[Groups][Columns]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = lane & 15, half = lane >> 4;
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int c = 0; c < Columns; ++c) { s[g][c] = 0; }
    }
    for (int u = warp; u < Groups * blocks; u += kWarps) {
        const int g = u / blocks, b = u % blocks;
        const std::uint8_t* unit = matrix + (static_cast<std::size_t>(g) * blocks + b) * moe::kUnitBytes;
        const int w0 = row_quad(unit, r, 2 * half);
        const int w1 = row_quad(unit, r, 2 * half + 1);
        const int sw = canon::e4m3_scaled(unit[128 + r]);
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            if (c < n) { // n is uniform across the warp
                const A16Act& a = acts[c * blocks + b];
                const int lo  = dp4a_su(w1, a.lo[2 * half + 1], dp4a_su(w0, a.lo[2 * half], 0));
                const int mid = dp4a_su(w1, a.mid[2 * half + 1], dp4a_su(w0, a.mid[2 * half], 0));
                const int hi  = __dp4a(w1, a.hi[2 * half + 1], __dp4a(w0, a.hi[2 * half], 0));
                unsigned p = static_cast<unsigned>(lo) + (static_cast<unsigned>(mid) << 8) + (static_cast<unsigned>(hi) << 16);
                p += static_cast<unsigned>(__shfl_xor_sync(0xFFFFFFFFU, static_cast<int>(p), 16));
                const std::int64_t term = static_cast<std::int64_t>(static_cast<int>(p)) * sw;
#pragma unroll
                for (int gg = 0; gg < Groups; ++gg) {
                    if (gg == g) { s[gg][c] += term; }
                }
            }
        }
    }
}

// A gate/up CTA's slice (kGateUpGroups row groups) and a down CTA's (kDownGroups) of geometry G.
template <class G>
inline constexpr int kGateUpSliceBytesOf = kGateUpGroups * G::kGateUpBlocks * static_cast<int>(moe::kUnitBytes);
template <class G>
inline constexpr int kDownSliceBytesOf = kDownGroups * G::kDownBlocks * static_cast<int>(moe::kUnitBytes);

template <class G, int Columns>
struct GateUpShared16 {
    alignas(16) std::uint8_t stage[kGateUpSliceBytesOf<G>];
    union { // acts are read only before the barrier that precedes the partial sums
        A16Act acts[Columns * G::kGateUpBlocks];
        std::int64_t partial[kWarps][16 * kGateUpGroups][Columns];
    };
    std::uint16_t y[Columns][16 * kGateUpGroups];
    int emax[Columns];
    unsigned key[kWarps][Columns];
};

template <class G, int Columns, bool kLora>
__device__ __forceinline__ void gate_up_a16_body(const bf16* __restrict__ x, int hidden, const MoeDispatch& dispatch,
                                                 const MoeExpertSource& source, int top_k,
                                                 const std::uint8_t* const* __restrict__ job_records,
                                                 const std::int32_t* __restrict__ cpu_flags, int job_base,
                                                 std::uint16_t* __restrict__ h_plane, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<GateUpShared16<G, Columns>*>(smem_raw);
    const int job = job_base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (cpu_flags != nullptr && cpu_flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int slice  = blockIdx.x; // row groups 2*slice, 2*slice+1; h block `slice`
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }
    const moe::ExpertScales scales = source.scales[expert];
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    stage_async(record + static_cast<std::size_t>(kGateUpGroups * slice) * G::kGateUpBlocks * moe::kUnitBytes,
                sm.stage, kGateUpSliceBytesOf<G>);
    for (int pass = 0; pass < count; pass += Columns) {
        const int n = min(Columns, count - pass);
        __syncthreads();
        const auto column = [&](int c) {
            return reinterpret_cast<const std::uint16_t*>(x) +
                   static_cast<std::size_t>(moe::wide::entry_column(dispatch.entries[first + pass + c], top_k,
                                                                    dispatch.shared_first)) *
                       hidden;
        };
        encode_a16_columns<Columns>(column, n, G::kHidden, sm.acts, sm.emax, sm.key);
        stage_wait();
        // The down pass (a programmatic dependent in captured graphs) may launch once every CTA has
        // its slice.
        pdl::trigger_dependents();
        __syncthreads();
        std::int64_t s[kGateUpGroups][Columns];
        unit_sums_a16<kGateUpGroups, Columns>(sm.stage, G::kGateUpBlocks, sm.acts, n, s);
        __syncthreads(); // every warp has read sm.acts before sm.partial overwrites it
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kGateUpGroups; ++g) {
#pragma unroll
                for (int c = 0; c < Columns; ++c) { sm.partial[warp][g * 16 + lane][c] = s[g][c]; }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * kGateUpGroups * n; i += blockDim.x) {
            const int row = i % (16 * kGateUpGroups), c = i / (16 * kGateUpGroups);
            const bool gate = (row & 1) == 0;
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row][c]; }
            sm.y[c][row] = canon::a16_row_output(total, sm.emax[c], gate ? scales.alpha_gate : scales.alpha_up);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * n; i += blockDim.x) {
            const int k = i % 16, c = i / 16;
            h_plane[static_cast<std::size_t>(first + pass + c) * moe::wide::A16Planes<G>::kHRowElements + 16 * slice + k] =
                expert_lora::swiglu<kLora>(source.lora, kLora ? dispatch.entries[first + pass + c] : 0, 16 * slice + k, sm.y[c][2 * k], sm.y[c][2 * k + 1]);
        }
    }
}

template <class G, int Columns, bool kLora>
__global__ void __launch_bounds__(kThreads)
    gate_up_kernel_a16(const bf16* __restrict__ x, int hidden, MoeDispatch dispatch, MoeExpertSource source,
                       int top_k, const std::uint8_t* const* __restrict__ job_records,
                       const std::int32_t* __restrict__ cpu_flags, int job_base, std::uint16_t* __restrict__ h_plane,
                       PassPhase phase) {
    gate_up_a16_body<G, Columns, kLora>(x, hidden, dispatch, source, top_k, job_records, cpu_flags, job_base, h_plane, phase);
}

template <class G, int Columns>
struct DownShared16 {
    alignas(16) std::uint8_t stage[kDownSliceBytesOf<G>];
    A16Act acts[Columns * G::kHBlocks];
    std::int64_t partial[kWarps][16 * kDownGroups][Columns];
    int emax[Columns];
    unsigned key[kWarps][Columns];
};

template <class G, int Columns>
__global__ void __launch_bounds__(kThreads)
    down_kernel_a16(MoeDispatch dispatch, MoeExpertSource source, int hidden,
                    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ cpu_flags,
                    int job_base, const std::uint16_t* __restrict__ h_plane, bf16* __restrict__ outputs,
                    PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<DownShared16<G, Columns>*>(smem_raw);
    const int job = job_base + static_cast<int>(blockIdx.y);
    const int tile = blockIdx.x; // down row groups 4*tile .. 4*tile+3
    // A programmatic dependent of the gate/up pass, under down_kernel's contract: only h_plane is read
    // after the PDL wait, and every CTA waits.
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    if (job < *dispatch.job_count && (cpu_flags == nullptr || cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(phase, source, expert, job_records, job);
    }
    moe::ExpertScales scales{};
    if (record != nullptr) {
        scales = source.scales[expert];
        first  = dispatch.offsets[expert];
        count  = dispatch.offsets[expert + 1] - first;
        if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { record = nullptr; }
    }
    if (record != nullptr) {
        stage_async(record + G::kGateUpBytes +
                        static_cast<std::size_t>(kDownGroups * tile) * G::kDownBlocks * moe::kUnitBytes,
                    sm.stage, kDownSliceBytesOf<G>);
    }
    pdl::wait_for_dependencies();
    if (record == nullptr) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int pass = 0; pass < count; pass += Columns) {
        const int n = min(Columns, count - pass);
        __syncthreads();
        const auto column = [&](int c) {
            return h_plane + static_cast<std::size_t>(first + pass + c) * moe::wide::A16Planes<G>::kHRowElements;
        };
        encode_a16_columns<Columns>(column, n, G::kIntermediate, sm.acts, sm.emax, sm.key);
        stage_wait();
        __syncthreads();
        std::int64_t s[kDownGroups][Columns];
        unit_sums_a16<kDownGroups, Columns>(sm.stage, G::kDownBlocks, sm.acts, n, s);
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kDownGroups; ++g) {
#pragma unroll
                for (int c = 0; c < Columns; ++c) { sm.partial[warp][g * 16 + lane][c] = s[g][c]; }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * kDownGroups * n; i += blockDim.x) {
            const int row = i % (16 * kDownGroups), c = i / (16 * kDownGroups);
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row][c]; }
            const int column = dispatch.entries[first + pass + c];
            reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * hidden + 16 * kDownGroups * tile + row] =
                canon::a16_row_output(total, sm.emax[c], scales.alpha_down);
        }
    }
}

// One pass of the A16 narrow kernels at geometry G: a gate/up CTA per 16 intermediates (one h block)
// and a down CTA per 64 output rows of each job. At Qwen3.5-122B-A10B's geometry the four-column
// gate/up CTA holds its 55,296-byte slice and 36,864 bytes of encoded x (one CTA per SM, as the
// Flash-Next four-column CTA's 77 KB).
template <class G, int Columns, bool kLora>
void launch_expert_pass_a16(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                            const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                            std::uint16_t* h_plane, bf16* outputs, cudaStream_t stream,
                            PassPhase phase = PassPhase::All, PassPart part = PassPart::Both) {
    constexpr int kGateUpBytes = static_cast<int>(sizeof(GateUpShared16<G, Columns>));
    constexpr int kDownBytes   = static_cast<int>(sizeof(DownShared16<G, Columns>));
    static_assert(kGateUpBytes <= 99 * 1024 && kDownBytes <= 99 * 1024, "an A16 CTA must fit an SM");
    static_assert(G::kGateUpRowGroups / kGateUpGroups == G::kHBlocks, "a gate/up CTA produces one h block");
    static const bool configured = [] {
        return cudaFuncSetAttribute(gate_up_kernel_a16<G, Columns, kLora>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kGateUpBytes) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel_a16<G, Columns>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kDownBytes) == cudaSuccess &&
               cudaFuncSetAttribute(gate_up_kernel_a16<G, Columns, kLora>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel_a16<G, Columns>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    }();
    if (!configured) { throw std::runtime_error("offloaded_sparse_moe: the A16 narrow kernels' shared memory"); }
    if (part != PassPart::Down) {
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized,
            {dim3(G::kGateUpRowGroups / kGateUpGroups, jobs), dim3(kThreads), static_cast<std::size_t>(kGateUpBytes),
             stream},
            gate_up_kernel_a16<G, Columns, kLora>, x, static_cast<int>(G::kHidden), dispatch, source, top_k, job_records, flags,
            base, h_plane, phase));
        check_launch("A16 gate/up");
    }
    if (part == PassPart::GateUp) { return; }
    // A programmatic dependent of the gate/up pass in captured graphs (down_kernel's PDL contract).
    CUDA_CHECK(pdl::launch_with(
        part == PassPart::Down ? pdl::Dependency::Serialized : pdl::Dependency::Programmatic,
        {dim3(G::kDownRowGroups / kDownGroups, jobs), dim3(kThreads), static_cast<std::size_t>(kDownBytes), stream},
        down_kernel_a16<G, Columns>, dispatch, source, static_cast<int>(G::kHidden), job_records, flags, base,
        static_cast<const std::uint16_t*>(h_plane), outputs, phase));
}

// ------------------------------------------- two-term A4 narrow route (expert-a4-residual-decode)
//
// NVFP4 W4A16 experts under NarrowA16::kA4Residual (canonical_math.h, a4r_*; design §19.3.23): a
// gate/up CTA encodes its column's x as two NVFP4 terms per block under the column's row scale, and
// writes h in BF16 to the entry's row of the workspace's h rows as the A16 route does; a down CTA
// encodes that h row the same way (its row scale spans all 640 elements, so no gate/up CTA can). The
// products are the W4A4 kernels' half2 unit products, both terms against the same converted weight
// word, and every block sum is the exact (P_1 Sa_1 + P_2 Sa_2) Sw in int64: the CPU engine's S
// (a4r_expert.h) bit for bit, so a CPU-served miss changes no output. As the W4A4 kernels, one pass
// per column over the staged weights, two gate/up CTAs per SM.
//
// Per 64-element unit run a lane does one weight-word conversion and two term products (eight HFMA2,
// four conversions to int, two int32 and two int64 multiply-adds) against the W4A4 kernels' one;
// the activations' conversions are made once per block and shared by its row groups.

constexpr int kA4rTerms = canon::kA4ResidualTerms;
static_assert(kA4rTerms == 2, "the unit products are written for two terms");

// One 16-element block of a row as its terms: term t's E2M1 codes (element j at nibble j % 8 of word
// j / 8) and its e4m3_scaled scale.
struct A4rAct {
    std::uint32_t codes[kA4rTerms][2];
    std::int32_t scale[kA4rTerms];
};
static_assert(sizeof(A4rAct) == 24);

// The 16 BF16 values of a block at v (16-byte aligned) into e; returns their largest magnitude key.
__device__ __forceinline__ unsigned load_a4r_block(const std::uint16_t* __restrict__ v, std::uint16_t (&e)[16]) {
    const auto* src = reinterpret_cast<const uint4*>(v);
    const uint4 v0 = src[0], v1 = src[1];
    const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    unsigned key = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        e[2 * w]     = static_cast<std::uint16_t>(words[w] & 0xFFFFU);
        e[2 * w + 1] = static_cast<std::uint16_t>(words[w] >> 16);
        key          = max(key, max(words[w] & 0x7FFFU, (words[w] >> 16) & 0x7FFFU));
    }
    return key;
}

// A block's two terms under row scale rs (canon::a4r_block_terms).
__device__ __forceinline__ A4rAct encode_a4r_block(const std::uint16_t (&e)[16], float rs) {
    canon::A4Codes terms[kA4rTerms];
    canon::a4r_block_terms<kA4rTerms>(e, canon::a4r_multiplier(rs), terms);
    A4rAct out;
#pragma unroll
    for (int t = 0; t < kA4rTerms; ++t) {
        std::uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            lo |= static_cast<std::uint32_t>(terms[t].code[j]) << (4 * j);
            hi |= static_cast<std::uint32_t>(terms[t].code[8 + j]) << (4 * j);
        }
        out.codes[t][0] = lo;
        out.codes[t][1] = hi;
        out.scale[t]    = canon::e4m3_scaled(terms[t].scale_word);
    }
    return out;
}

// Encodes the BF16 row v of Blocks 16-element blocks into acts and its row scale: thread b loads and
// encodes block b (canon::a4r_block_terms), after a CTA-wide maximum of the row's magnitude keys.
// Every thread of the CTA calls it; it ends with a barrier.
template <int Blocks>
__device__ void encode_a4r_row(const std::uint16_t* __restrict__ v, A4rAct* acts, unsigned* keys, float* row_scale) {
    static_assert(Blocks <= kThreads);
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    std::uint16_t e[16] = {};
    unsigned key = 0;
    if (tid < Blocks) { key = load_a4r_block(v + 16 * tid, e); }
    key = __reduce_max_sync(0xFFFFFFFFU, key);
    if (lane == 0) { keys[warp] = key; }
    __syncthreads();
    unsigned all = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { all = max(all, keys[w]); }
    const float rs = canon::a4r_row_scale(all);
    if (tid == 0) { *row_scale = rs; }
    if (tid < Blocks) { acts[tid] = encode_a4r_block(e, rs); }
    __syncthreads();
}

// unit_sums for two-term activations: lanes 0..15 return row (lane & 15) of each of the Groups row
// groups, S = sum_b (P_1 Sa_1 + P_2 Sa_2) Sw over this warp's blocks, reduced as unit_sums does.
template <int Groups>
__device__ void unit_sums_a4r(const std::uint8_t* matrix, int blocks, const A4rAct* acts, std::int64_t (&s)[Groups]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int q = lane >> 3, i = lane & 7;
    std::int64_t lo[Groups], hi[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) { lo[g] = hi[g] = 0; }
    for (int b = warp; b < blocks; b += kWarps) {
        const A4rAct& a = acts[b];
        __half2 x0[4], x1[4];
        act_half2_x4(compact_act_word(a.codes[0], q), x0);
        act_half2_x4(compact_act_word(a.codes[1], q), x1);
        const std::int32_t sa0 = a.scale[0], sa1 = a.scale[1];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const std::uint8_t* unit = matrix + (static_cast<std::size_t>(g) * blocks + b) * moe::kUnitBytes;
            std::uint32_t w[4];
            e2m1x2_word_to_half2(*reinterpret_cast<const std::uint32_t*>(unit + 32 * q + 4 * i), w);
            int p0_lo, p0_hi, p1_lo, p1_hi;
            term_shares(w, x0, p0_lo, p0_hi);
            term_shares(w, x1, p1_lo, p1_hi);
            // |P| <= 576 and Sa < 2^18: P_1 Sa_1 + P_2 Sa_2 < 2^28 fits int32.
            lo[g] += static_cast<std::int64_t>(p0_lo * sa0 + p1_lo * sa1) * canon::e4m3_scaled(unit[128 + i]);
            hi[g] += static_cast<std::int64_t>(p0_hi * sa0 + p1_hi * sa1) * canon::e4m3_scaled(unit[136 + i]);
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int offset = 8; offset <= 16; offset <<= 1) {
            lo[g] += __shfl_xor_sync(0xFFFFFFFFU, lo[g], offset);
            hi[g] += __shfl_xor_sync(0xFFFFFFFFU, hi[g], offset);
        }
        s[g] = (lane & 8) != 0 ? hi[g] : lo[g];
    }
}

struct GateUpSharedA4r {
    alignas(16) std::uint8_t stage[kGateUpSliceBytes];
    // As in GateUpShared: the activations (one column's blocks) are read only
    // by the unit sums and the partial sums written only after the barrier that follows them.
    union {
        A4rAct acts[moe::kGateUpBlocks];
        std::int64_t partial[kWarps][16 * kGateUpGroups];
    };
    std::uint16_t y[16 * kGateUpGroups];
    unsigned keys[kWarps];
    float row_scale;
};

static_assert(sizeof(GateUpSharedA4r) + 1024 <= 102400 / 2, "two two-term gate/up CTAs must fit an SM");

template <bool kLora>
__global__ void __launch_bounds__(kThreads, 2)
    gate_up_kernel_a4r(const bf16* __restrict__ x, MoeDispatch dispatch, MoeExpertSource source, int top_k,
                       const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ cpu_flags,
                       int job_base, std::uint16_t* __restrict__ h_plane, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<GateUpSharedA4r*>(smem_raw);
    const int job = job_base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (cpu_flags != nullptr && cpu_flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int slice  = blockIdx.x; // row groups 2*slice, 2*slice+1; h elements 16*slice..16*slice+15
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }
    const moe::ExpertScales scales = source.scales[expert];
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    stage_async(record + static_cast<std::size_t>(kGateUpGroups * slice) * moe::kGateUpBlocks * moe::kUnitBytes,
                sm.stage, kGateUpSliceBytes);
    for (int c = 0; c < count; ++c) { // one pass per column of the job
        __syncthreads();
        const auto* column = reinterpret_cast<const std::uint16_t*>(x) +
                             static_cast<std::size_t>(moe::wide::entry_column(dispatch.entries[first + c], top_k,
                                                                              dispatch.shared_first)) *
                                 moe::kHidden;
        encode_a4r_row<moe::kGateUpBlocks>(column, sm.acts, sm.keys, &sm.row_scale);
        stage_wait();
        // The down pass (a programmatic dependent in captured graphs) may launch once every CTA has
        // its slice.
        pdl::trigger_dependents();
        __syncthreads();
        std::int64_t s[kGateUpGroups];
        unit_sums_a4r<kGateUpGroups>(sm.stage, moe::kGateUpBlocks, sm.acts, s);
        __syncthreads(); // every warp has read sm.acts before sm.partial overwrites it
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kGateUpGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
        }
        __syncthreads();
        for (int row = threadIdx.x; row < 16 * kGateUpGroups; row += blockDim.x) {
            const bool gate    = (row & 1) == 0;
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
            sm.y[row] = canon::a4r_row_output(total, sm.row_scale, gate ? scales.alpha_gate : scales.alpha_up);
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const int k = static_cast<int>(threadIdx.x);
            h_plane[static_cast<std::size_t>(first + c) * moe::wide::kA16HRowElements + 16 * slice + k] =
                expert_lora::swiglu<kLora>(source.lora, kLora ? dispatch.entries[first + c] : 0, 16 * slice + k, sm.y[2 * k], sm.y[2 * k + 1]);
        }
    }
}

struct DownSharedA4r {
    alignas(16) std::uint8_t stage[kDownSliceBytes];
    A4rAct acts[kHBlocks];
    std::int64_t partial[kWarps][16 * kDownGroups];
    unsigned keys[kWarps];
    float row_scale;
};

__global__ void __launch_bounds__(kThreads)
    down_kernel_a4r(MoeDispatch dispatch, MoeExpertSource source, const std::uint8_t* const* __restrict__ job_records,
                    const std::int32_t* __restrict__ cpu_flags, int job_base, const std::uint16_t* __restrict__ h_plane,
                    bf16* __restrict__ outputs, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm       = *reinterpret_cast<DownSharedA4r*>(smem_raw);
    const int job  = job_base + static_cast<int>(blockIdx.y);
    const int tile = blockIdx.x; // down row groups 4*tile .. 4*tile+3
    // A programmatic dependent of the gate/up pass, under down_kernel's contract: only h_plane is read
    // after the PDL wait, and every CTA waits.
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    if (job < *dispatch.job_count && (cpu_flags == nullptr || cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(phase, source, expert, job_records, job);
    }
    moe::ExpertScales scales{};
    if (record != nullptr) {
        scales = source.scales[expert];
        first  = dispatch.offsets[expert];
        count  = dispatch.offsets[expert + 1] - first;
        if (moe::wide_route(moe::route_count(dispatch, expert), scales)) { record = nullptr; }
    }
    if (record != nullptr) {
        stage_async(record + moe::kGateUpBytes +
                        static_cast<std::size_t>(kDownGroups * tile) * moe::kDownBlocks * moe::kUnitBytes,
                    sm.stage, kDownSliceBytes);
    }
    pdl::wait_for_dependencies();
    if (record == nullptr) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int c = 0; c < count; ++c) { // one pass per column of the job
        __syncthreads();
        encode_a4r_row<kHBlocks>(h_plane + static_cast<std::size_t>(first + c) * moe::wide::kA16HRowElements, sm.acts,
                                 sm.keys, &sm.row_scale);
        stage_wait();
        __syncthreads();
        std::int64_t s[kDownGroups];
        unit_sums_a4r<kDownGroups>(sm.stage, moe::kDownBlocks, sm.acts, s);
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kDownGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
        }
        __syncthreads();
        const int column = dispatch.entries[first + c];
        for (int row = threadIdx.x; row < 16 * kDownGroups; row += blockDim.x) {
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
            reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * moe::kHidden +
                                                      16 * kDownGroups * tile + row] =
                canon::a4r_row_output(total, sm.row_scale, scales.alpha_down);
        }
    }
}

// One pass of the two-term narrow kernels: a gate/up CTA per 16 intermediates and a down CTA per 64
// output rows of each job; h_plane is the workspace's h rows (BF16, wide::kA16HRowElements apart).
template <bool kLora>
void launch_expert_pass_a4r(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                            const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                            std::uint16_t* h_plane, bf16* outputs, cudaStream_t stream, PassPhase phase,
                            PassPart part) {
    static const bool configured = [] {
        return cudaFuncSetAttribute(gate_up_kernel_a4r<kLora>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(GateUpSharedA4r))) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel_a4r, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(DownSharedA4r))) == cudaSuccess &&
               cudaFuncSetAttribute(gate_up_kernel_a4r<kLora>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
               cudaFuncSetAttribute(down_kernel_a4r, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    }();
    if (!configured) { throw std::runtime_error("offloaded_sparse_moe: the two-term narrow kernels' shared memory"); }
    if (part != PassPart::Down) {
        gate_up_kernel_a4r<kLora><<<dim3(kGateUpCtas, jobs), kThreads, sizeof(GateUpSharedA4r), stream>>>(
            x, dispatch, source, top_k, job_records, flags, base, h_plane, phase);
        check_launch("A4 residual gate/up");
    }
    if (part == PassPart::GateUp) { return; }
    // A programmatic dependent of the gate/up pass in captured graphs (down_kernel's PDL contract).
    CUDA_CHECK(pdl::launch_with(part == PassPart::Down ? pdl::Dependency::Serialized : pdl::Dependency::Programmatic,
                                {dim3(kDownCtas, jobs), dim3(kThreads), sizeof(DownSharedA4r), stream},
                                down_kernel_a4r, dispatch, source, job_records, flags, base,
                                static_cast<const std::uint16_t*>(h_plane), outputs, phase));
}


#include "ops/offloaded_sparse_moe/cuda/narrow_ring_a16.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_a16_mma.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_b16_mma.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_rows_a16.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_mxfp4.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_a4_mma.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_a4_fp4.cuh"

// launch_pass's NVFP4 narrow routes (moe_layer.cu): the ring, the row pairs, the tensor-core narrow kernels and the
// one-column and multi-column kernels, as launch_pass describes.
void launch_pass_nvfp4(int columns, const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                       int top_k, const std::uint8_t* const* job_records, const std::int32_t* flags, int base,
                       int jobs, const moe::wide::ExpertsWorkspace& layout, int columns_out, bf16* outputs,
                       cudaStream_t stream, PassPhase phase, PassPart part) {
    if (layout.x_acts != nullptr) {
        launch_ring_pass(columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream,
                         phase, part);
        return;
    }
    if (b16_narrow_call(source, layout)) {
        launch_expert_pass_b16(x, columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase, part);
        return;
    }
    if (a16_rows_call(source, columns, layout)) {
        launch_expert_pass_a16_rows(columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream,
                                    phase, part);
        return;
    }
    if (a16_nmma_call(source, columns, layout)) {
        launch_expert_pass_a16_nmma(columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs,
                                    stream, phase, part);
        return;
    }
    if (source.activation == moe::ExpertActivation::kA16) {
        auto* h_plane = reinterpret_cast<std::uint16_t*>(layout.h_rows);
        if (source.narrow_a16 == moe::NarrowA16::kA4Residual) { // Flash-Next's geometry (moe_experts checks)
            with_expert_lora(source, [&]<bool kLora>() {
                launch_expert_pass_a4r<kLora>(x, dispatch, source, top_k, job_records, flags, base, jobs, h_plane, outputs, stream, phase, part);
            });
            return;
        }
        moe::with_expert_geometry(source.shape, [&]<class G>() {
            with_expert_lora(source, [&]<bool kLora>() {
                if (columns <= kA16OneColumnCalls) {
                    launch_expert_pass_a16<G, 1, kLora>(x, dispatch, source, top_k, job_records, flags, base, jobs, h_plane, outputs, stream, phase, part);
                } else {
                    launch_expert_pass_a16<G, kA16PassColumns, kLora>(x, dispatch, source, top_k, job_records, flags, base, jobs, h_plane, outputs, stream, phase, part);
                }
            });
        });
        return;
    }
    if (a4_nmma_call(source, columns, layout)) {
        launch_expert_pass_a4_nmma(x, columns, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs,
                                   stream, phase, part);
        return;
    }
    launch_expert_pass(x, dispatch, source, top_k, job_records, flags, base, jobs, layout.h_blocks, columns_out, outputs,
                       stream, phase, part);
}

} // namespace infernix::ops::moe_nvfp4
