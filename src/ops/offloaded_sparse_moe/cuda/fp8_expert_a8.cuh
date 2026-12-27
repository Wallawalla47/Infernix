// Block-FP8 expert banks on MXFP8 activations (WideA16::kA8 on a block-FP8 bank, --a8-activations, LOSSY, opt-in: one
// term; WideA16::kFp8Pair, the expert-fp8-pair fast path: two terms), included by fp8_expert.cuh ahead of its pass
// launcher. In a wide call (more than moe::kMaxColumns columns) the jobs of more
// than kMaxColumns columns run block-scaled FP8 tensor-core tiles (mma kind::mxf8f6f4, E4M3 x E4M3 with FP32
// accumulation, the full FP8 rate on RTX 5090) instead of fp8_expert.cuh's exact limb tiles. Jobs of at most
// kMaxColumns columns keep the exact narrow kernels and CPU-served misses (at most kMaxCpuColumns columns each) the
// CPU's exact route: an expert's bits follow its column count in the call, never where it is computed.
//
// Activations: each token's x and each wide entry's h as `Terms` MXFP8 terms per 32 values (canon::mxfp8_group: E4M3
// codes under a UE8M0 power of two; a second term encodes what the first left, computed exactly in binary32).
// Weights: the record's E4M3 codes as stored (UE8M0 scale 1). Each output sums each 128-element scale tile's MMAs in
// FP32 (the tensor core's order within a k32 step; k32 steps and terms in ascending order), then adds
// fma(tile_sum, tile_scale, total) into its FP32 total in ascending K, the tile scale being the record's BF16 128 x 128
// scale. Gate/up: y = bf16_rn(total), h = canon::swiglu_bf16(gate, up), then h's MXFP8 terms (the CTA holds one whole
// 32-value group of every entry it computes); down: y = bf16_rn(total). A column's bits depend on neither the call's
// other columns nor its position in a tile.

namespace fp8m {

// A CTA's block: 256 weight rows x 64 columns, 8 x 2 warps of 32 x 32. An SM holds one, and a column's terms are read once for all of its
// rows: against 64 rows (two CTAs an SM, each of one block) a pass takes 29 to 49 % less time with two terms and 7 to 35 % less with
// one, at 1,024 to 32,768 tokens of Qwen4-35B-A3B; 128 rows lie between (2026-12-27, the same bits).
constexpr int kRowWarps  = 8;
constexpr int kRows      = 32 * kRowWarps;
constexpr int kColumns   = 64; // one planned tile
constexpr int kThreads   = 32 * kRowWarps * 2;
constexpr int kUnits     = kRows / 2; // intermediates of a gate/up block (its gate rows, then its up rows): whole MXFP8 groups of h
constexpr int kStageK    = 64;  // two k32 steps a stage; a scale tile is two stages
constexpr int kRowStride = kStageK + 16; // padded staged rows: conflict-free ldmatrix (8 rows at 20-word steps)
static_assert(kUnits <= kFp8Tile, "a block's gate rows share a tile scale");
static_assert(kColumns == kGgmlTileColumns, "a CTA computes one planned tile");
static_assert(kFp8Tile == 2 * kStageK, "a scale tile is two stages");
static_assert(offloaded_moe::kMaxCpuColumns <= moe::kMaxColumns, "CPU-served jobs are narrow: they keep exact bits");

using moe::wide::fp8_a8_term_bytes;

// The 16-byte pieces of a term's K / 32 UE8M0 words (the term row's padding covers the last one's tail).
__host__ __device__ constexpr int scale_pieces(int k) { return (k / 32 + 15) / 16; }
// Staged UE8M0 bytes a column: an odd number of 16-byte pieces, so the 8 columns a warp's MMA reads sit in distinct
// banks.
__host__ __device__ constexpr int scale_stride(int k) { return 16 * (scale_pieces(k) | 1); }

template <int K, int Terms>
struct Shared {
    alignas(16) std::uint8_t w[2][kRows][kRowStride];
    alignas(16) std::uint8_t x[2][Terms][kColumns][kRowStride];
    alignas(16) std::uint8_t xs[Terms][kColumns][scale_stride(K)];
};

// The CTA's tile over K: rows row_of(r) (K codes each, 16-byte aligned), columns act(c) (Terms MXFP8 rows of K
// values, fp8_a8_term_bytes(K) apart, 16-byte aligned), scale_of(m, kt) the binary32 tile scale of rows 32 m .. 32 m + 31
// and scale tile kt. Thread (warp, lane) ends with rows 32 (warp / 2) + 16 mt + g (+ 8 for q >= 2)
// and columns 32 (warp % 2) + 8 nt + 2t + (q & 1) in out[mt][nt][q]. Every thread calls it; it ends with a barrier,
// so the caller may reuse the shared stages.
template <int K, int Terms, class RowOf, class Act, class ScaleOf>
__device__ __forceinline__ void compute(Shared<K, Terms>& sm, RowOf row_of, Act act, ScaleOf scale_of,
                                        float (&out)[2][4][4]) {
    static_assert(K % kFp8Tile == 0);
    constexpr int kStages  = K / kStageK;
    constexpr int kTB      = fp8_a8_term_bytes(K);
    constexpr int kXPieces = 4 * Terms * kColumns; // 16-byte copies of activation codes a stage, one of each of the first threads
    static_assert(kRows * 4 == 2 * kThreads && kXPieces <= kThreads);
    const int tid = static_cast<int>(threadIdx.x), warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, wm = warp / 2, wn = warp % 2;
    // The thread's copies, the same every stage: two 16-byte pieces of weight rows and at most one of activation rows.
    const std::uint8_t* wsrc[2];
    int wdst[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + kThreads * k, r = i / 4, u = i % 4;
        wsrc[k] = row_of(r) + 16 * u;
        wdst[k] = r * kRowStride + 16 * u;
    }
    const int xu = tid % 4, xc = (tid / 4) % kColumns, xt = tid / (4 * kColumns);
    const std::uint8_t* const xsrc = act(xc) + xt * kTB + 16 * xu;
    const int xdst                 = (xt * kColumns + xc) * kRowStride + 16 * xu;
    const auto issue = [&](int buf, int s) {
#pragma unroll
        for (int k = 0; k < 2; ++k) { ggml::tile::cp_async16(&sm.w[buf][0][0] + wdst[k], wsrc[k] + s * kStageK, 16); }
        if (tid < kXPieces) { ggml::tile::cp_async16(&sm.x[buf][0][0][0] + xdst, xsrc + s * kStageK, 16); }
    };
    // Every column's UE8M0 words for all of K, in the first stage's group.
    constexpr int kPer = scale_pieces(K); // 16-byte pieces a column and term
    for (int i = tid; i < Terms * kColumns * kPer; i += kThreads) {
        const int u = i % kPer, c = (i / kPer) % kColumns, t = i / (kPer * kColumns);
        ggml::tile::cp_async16(&sm.xs[t][c][16 * u], act(c) + t * kTB + K + 16 * u, 16);
    }
    issue(0, 0);
    ggml::tile::cp_async_commit();
    float tile[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) { out[mt][nt][q] = tile[mt][nt][q] = 0.0F; }
        }
    }
    for (int s = 0; s < kStages; ++s) {
        const int buf = s & 1;
        if (s + 1 < kStages) { issue(buf ^ 1, s + 1); }
        ggml::tile::cp_async_commit();
        ggml::tile::cp_async_wait<1>(); // everything but the next stage's copies has landed
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kStageK / 32; ++kk) {
            int a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                ggml::tile::ldmatrix_x4(
                    a[mt], &sm.w[buf][32 * wm + 16 * mt + (lane % 8) + 8 * ((lane / 8) % 2)][32 * kk + 16 * (lane / 16)]);
            }
            const int kb = (s * kStageK) / 32 + kk;
#pragma unroll
            for (int t = 0; t < Terms; ++t) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    // Columns 32 wn + 16 np .. + 15: b[0], b[1] for n8 tile 2 np, b[2], b[3] for 2 np + 1.
                    int b[4];
                    ggml::tile::ldmatrix_x4(
                        b, &sm.x[buf][t][32 * wn + 16 * np + (lane % 8) + 8 * (lane / 16)][32 * kk + 16 * ((lane / 8) % 2)]);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int nt      = 2 * np + h;
                        const unsigned sf = sm.xs[t][32 * wn + 8 * nt + g][kb]; // read by lanes 4g (column g)
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            mma_fp8_e4m3_block_scaled<0, 0>(
                                tile[mt][nt][0], tile[mt][nt][1], tile[mt][nt][2], tile[mt][nt][3],
                                static_cast<unsigned>(a[mt][0]), static_cast<unsigned>(a[mt][1]),
                                static_cast<unsigned>(a[mt][2]), static_cast<unsigned>(a[mt][3]),
                                static_cast<unsigned>(b[2 * h]), static_cast<unsigned>(b[2 * h + 1]), 0x7F7F7F7FU, sf);
                        }
                    }
                }
            }
        }
        if (s % 2 == 1) { // a scale tile (two stages) ends
            const float scale = scale_of(wm, s / 2);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        out[mt][nt][q]  = __fmaf_rn(tile[mt][nt][q], scale, out[mt][nt][q]);
                        tile[mt][nt][q] = 0.0F;
                    }
                }
            }
        }
        __syncthreads(); // the next stage's copies reuse this buffer
    }
}

// The current device's SMs.
inline int sm_count() {
    int device = 0, count = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
    return count;
}

// The value of an MXFP8 code under exponent e (e < 255), exact in binary32.
__device__ __forceinline__ float code_value(std::uint8_t code, std::uint32_t e) {
    const float scale = e == 0U ? 0x1p-127F : canon::f32_from_bits(e << 23);
    const float v     = __fmul_rn(canon::e4m3_value(code & 0x7FU), scale);
    return (code & 0x80U) != 0 ? -v : v;
}

// Terms MXFP8 terms of 32 values (binary32) into `row` (codes at +32 grp of each term, the word at +K + grp).
template <int K, int Terms>
__device__ __forceinline__ void encode_group(float (&v)[32], std::uint8_t* row, int grp) {
#pragma unroll
    for (int t = 0; t < Terms; ++t) {
        const canon::Mxfp8Group q = canon::mxfp8_group(v);
        std::uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = q.code[4 * j] | (std::uint32_t{q.code[4 * j + 1]} << 8) | (std::uint32_t{q.code[4 * j + 2]} << 16) |
                   (std::uint32_t{q.code[4 * j + 3]} << 24);
        }
        std::uint8_t* dst = row + t * fp8_a8_term_bytes(K);
        *reinterpret_cast<uint4*>(dst + 32 * grp)      = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(dst + 32 * grp + 16) = make_uint4(w[4], w[5], w[6], w[7]);
        dst[K + grp]                                   = q.exponent;
        if (t + 1 < Terms) {
            // What this term left (exact: the code is the value rounded on the group's grid); a NaN group keeps a
            // NaN, so the next term's word is 255 too.
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                v[j] = q.exponent == 255U ? v[j] : __fsub_rn(v[j], code_value(q.code[j], q.exponent));
            }
        }
    }
}

} // namespace fp8m

// Every token's x as Terms MXFP8 rows (one thread a 32-value group), fp8_a8_x_row_bytes apart in the x_mx plane.
template <class G, int Terms>
__global__ void __launch_bounds__(256) encode_x_fp8_a8(const bf16* __restrict__ x, int columns, std::uint8_t* __restrict__ x_mx) {
    constexpr int kGroups = G::kHidden / 32;
    const int i           = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= columns * kGroups) { return; }
    const int column = i / kGroups, grp = i % kGroups;
    const auto* src  = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(column) * G::kHidden + 32 * grp);
    float v[32];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 u                = src[p];
        const std::uint32_t words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * p + 2 * j]     = canon::bf16_to_f32(static_cast<std::uint16_t>(words[j] & 0xFFFFU));
            v[8 * p + 2 * j + 1] = canon::bf16_to_f32(static_cast<std::uint16_t>(words[j] >> 16));
        }
    }
    constexpr int kRow = moe::wide::fp8_a8_x_row_bytes(G::kHidden);
    fp8m::encode_group<G::kHidden, Terms>(v, x_mx + static_cast<std::size_t>(column) * kRow, grp);
}

// Gate/up of a wide pass's tiles on 8-bit activations. A planned tile (64 columns) has G::kIntermediate / kUnits row blocks;
// the CTA takes block after block of the pass, its own first and then every gridDim.x-th, computes kUnits intermediates
// (their gate rows, then their up rows) and writes each entry's h for them as MXFP8 groups of every one of HTerms terms
// into the entry's h row. Many rows a CTA: a column's x terms are read once for all of them.
template <class G, int Terms, int HTerms, bool kLora>
__global__ void __launch_bounds__(fp8m::kThreads, 1)
    gate_up_tile_fp8_a8(const std::uint8_t* __restrict__ x_mx, MoeDispatch dispatch, int top_k,
                        const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ tiles,
                        const std::int32_t* __restrict__ first_tile, int job_base, int jobs, std::uint8_t* __restrict__ h_rows, ExpertLoraHook lora) {
    using F = Fp8Geometry<G>;
    constexpr int kUnits = fp8m::kUnits, kBlocks = G::kIntermediate / kUnits;
    extern __shared__ __align__(16) unsigned char tile_shared[];
    auto& sm = *reinterpret_cast<fp8m::Shared<G::kHidden, Terms>*>(tile_shared);
    const int first = first_tile[job_base], count = (first_tile[job_base + jobs] - first) * kBlocks;
    for (int at = static_cast<int>(blockIdx.x); at < count; at += static_cast<int>(gridDim.x)) {
    const GgmlTile tl          = ggml_tile_at(dispatch, tiles, first + at / kBlocks);
    const std::uint8_t* record = job_records[tl.job];
    if (tl.column0 >= tl.count || record == nullptr) { continue; } // CTA-uniform
    const int i0      = at % kBlocks * kUnits;
    const auto entry  = [&](int c) { return tl.first + min(tl.column0 + c, tl.count - 1); };
    const auto row_of = [&](int r) {
        return record + (static_cast<std::size_t>(r < kUnits ? 0 : G::kIntermediate) + i0 + r % kUnits) * G::kHidden;
    };
    constexpr int kXRow = moe::wide::fp8_a8_x_row_bytes(G::kHidden);
    const auto act      = [&](int c) {
        return x_mx + static_cast<std::size_t>(dispatch.entries[entry(c)] / top_k) * kXRow;
    };
    const std::uint16_t* scales = fp8_scales<G>(record) + (i0 / kFp8Tile) * F::kXTiles;
    const auto scale_of         = [&](int m, int kt) {
        return canon::bf16_to_f32(scales[(m >= fp8m::kRowWarps / 2 ? F::kGateTiles : 0) + kt]);
    };
    float out[2][4][4];
    fp8m::compute(sm, row_of, act, scale_of, out);
    // y and h through shared memory (the stages are free): [kUnits intermediates][64 columns] BF16, the up rows' y first,
    // then each entry's h in their place.
    static_assert(sizeof(sm.w) >= kUnits * fp8m::kColumns * 2);
    auto* yh      = reinterpret_cast<std::uint16_t(*)[fp8m::kColumns]>(&sm.w[0][0][0]);
    const int tid = static_cast<int>(threadIdx.x), warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, t = lane % 4, wm = warp / 2, wn = warp % 2;
    const int r0 = 32 * (wm % (fp8m::kRowWarps / 2)); // the warp's first intermediate of the block
    if (wm >= fp8m::kRowWarps / 2) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    yh[r0 + 16 * mt + g + 8 * (q >> 1)][32 * wn + 8 * nt + 2 * t + (q & 1)] = canon::f32_to_bf16_rn(out[mt][nt][q]);
                }
            }
        }
    }
    __syncthreads();
    if (wm < fp8m::kRowWarps / 2) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int r = r0 + 16 * mt + g + 8 * (q >> 1), c = 32 * wn + 8 * nt + 2 * t + (q & 1);
                    std::uint16_t& cell = yh[r][c];
                    if constexpr (kLora) {
                        if (tl.column0 + c >= tl.count) { continue; } // no such entry
                        cell = expert_lora::swiglu<true>(lora, dispatch.entries[tl.first + tl.column0 + c], i0 + r, canon::f32_to_bf16_rn(out[mt][nt][q]), cell);
                    } else {
                        cell = canon::swiglu_bf16(canon::f32_to_bf16_rn(out[mt][nt][q]), cell);
                    }
                }
            }
        }
    }
    __syncthreads();
    // kUnits / 32 MXFP8 groups a column: thread 64 u + c reads group u's 32 intermediates of column c (consecutive threads,
    // consecutive BF16 cells).
    static_assert(fp8m::kColumns * (kUnits / 32) <= fp8m::kThreads);
    const int c = tid % fp8m::kColumns, u = tid / fp8m::kColumns;
    if (u < kUnits / 32 && tl.column0 + c < tl.count) {
        float v[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) { v[j] = canon::bf16_to_f32(yh[32 * u + j][c]); }
        fp8m::encode_group<G::kIntermediate, HTerms>(
            v, h_rows + static_cast<std::size_t>(tl.first + tl.column0 + c) * moe::wide::A16Planes<G>::kHRowBytes,
            i0 / 32 + u);
    }
    __syncthreads(); // the next block's copies reuse the stages
    }
}

// Down of a wide pass's tiles on 8-bit activations, block after block as gate_up_tile_fp8_a8 (kRows output rows a block),
// reading each entry's h terms from its h row.
template <class G, int Terms>
__global__ void __launch_bounds__(fp8m::kThreads, 1)
    down_tile_fp8_a8(MoeDispatch dispatch, int hidden, const std::uint8_t* const* __restrict__ job_records,
                     const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ first_tile, int job_base,
                     int jobs, const std::uint8_t* __restrict__ h_rows, bf16* __restrict__ outputs) {
    using F = Fp8Geometry<G>;
    constexpr int kRows = fp8m::kRows, kBlocks = G::kHidden / kRows;
    extern __shared__ __align__(16) unsigned char tile_shared[];
    auto& sm = *reinterpret_cast<fp8m::Shared<G::kIntermediate, Terms>*>(tile_shared);
    const int first = first_tile[job_base], count = (first_tile[job_base + jobs] - first) * kBlocks;
    for (int at = static_cast<int>(blockIdx.x); at < count; at += static_cast<int>(gridDim.x)) {
    const GgmlTile tl          = ggml_tile_at(dispatch, tiles, first + at / kBlocks);
    const std::uint8_t* record = job_records[tl.job];
    if (tl.column0 >= tl.count || record == nullptr) { continue; } // CTA-uniform
    const int row0           = at % kBlocks * kRows;
    const std::uint8_t* down = record + 2 * F::kMatrixBytes;
    const auto entry         = [&](int c) { return tl.first + min(tl.column0 + c, tl.count - 1); };
    const auto row_of        = [&](int r) { return down + static_cast<std::size_t>(row0 + r) * G::kIntermediate; };
    const auto act           = [&](int c) {
        return h_rows + static_cast<std::size_t>(entry(c)) * moe::wide::A16Planes<G>::kHRowBytes;
    };
    const std::uint16_t* scales = fp8_scales<G>(record) + 2 * F::kGateTiles;
    const auto scale_of         = [&](int m, int kt) { return canon::bf16_to_f32(scales[(row0 + 32 * m) / kFp8Tile * F::kHTiles + kt]); };
    float out[2][4][4];
    fp8m::compute(sm, row_of, act, scale_of, out);
    const int tid = static_cast<int>(threadIdx.x), warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, t = lane % 4, wm = warp / 2, wn = warp % 2;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int c = 32 * wn + 8 * nt + 2 * t + (q & 1);
            if (tl.column0 + c >= tl.count) { continue; }
            const std::size_t base = static_cast<std::size_t>(dispatch.entries[tl.first + tl.column0 + c]) * hidden;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                reinterpret_cast<std::uint16_t*>(outputs)[base + row0 + 32 * wm + 16 * mt + g + 8 * (q >> 1)] =
                    canon::f32_to_bf16_rn(out[mt][nt][q]);
            }
        }
    }
    }
}


// Every token's x as the route's MXFP8 terms into the call's x term plane (beside its exact x limbs, which the
// narrow jobs read).
void launch_encode_x_fp8_a8(const Tensor& x, const MoeExpertSource& source, const moe::wide::ExpertsWorkspace& layout,
                            cudaStream_t stream) {
    const int columns = static_cast<int>(x.ne[1]);
    moe::with_nmma_geometry(source.shape, [&]<class G>() {
        const unsigned blocks = static_cast<unsigned>((columns * (G::kHidden / 32) + 255) / 256);
        const auto* data      = static_cast<const bf16*>(x.data);
        if (moe::wide::fp8_a8_terms(source.wide_a16) == 1) {
            encode_x_fp8_a8<G, 1><<<blocks, 256, 0, stream>>>(data, columns, layout.x_terms_plane);
        } else {
            encode_x_fp8_a8<G, 2><<<blocks, 256, 0, stream>>>(data, columns, layout.x_terms_plane);
        }
        check_launch("fp8 a8 encode x");
    });
}

// The wide jobs of a pass of a block-FP8 bank's MXFP8 wide call (planned by launch_plan_ggml; `tile_bound` bounds
// the pass's tiles), on the route's MXFP8 terms of x and h (moe::wide::fp8_a8_terms, fp8_a8_h_terms): gate/up with SwiGLU
// and h's MXFP8 terms, then down into `outputs`.
template <class G, bool kLora>
void launch_tiles_fp8_a8(moe::WideA16 route, const ExpertLoraHook& lora, const MoeDispatch& dispatch, int top_k, const std::uint8_t* const* job_records,
                         int base, int jobs, const moe::wide::ExpertsWorkspace& layout, bf16* outputs,
                         unsigned tile_bound, cudaStream_t stream) {
    static_assert(moe::wide::fp8_a8_term_bytes(G::kIntermediate) * moe::wide::kFp8A8MaxTerms <=
                      moe::wide::A16Planes<G>::kHRowBytes,
                  "a wide entry's h terms fit its h row");
    static_assert(G::kIntermediate % fp8m::kUnits == 0 && G::kHidden % fp8m::kRows == 0);
    const auto run = [&]<int Terms, int HTerms>() {
        constexpr auto gate_up      = gate_up_tile_fp8_a8<G, Terms, HTerms, kLora>;
        constexpr auto down         = down_tile_fp8_a8<G, HTerms>;
        constexpr int kGateUpShared = sizeof(fp8m::Shared<G::kHidden, Terms>), kDownShared = sizeof(fp8m::Shared<G::kIntermediate, HTerms>);
        const auto blocks = [&](unsigned a_tile) { return std::min(tile_bound * a_tile, static_cast<unsigned>(fp8m::sm_count())); };
        gate_up<<<blocks(G::kIntermediate / fp8m::kUnits), fp8m::kThreads, detail::prepare_dynamic_shared<kGateUpShared, gate_up, true>(), stream>>>(
            layout.x_terms_plane, dispatch, top_k, job_records, layout.tiles, layout.pass_tiles, base, jobs, layout.h_rows, lora);
        check_launch("fp8 a8 gate/up tiles");
        down<<<blocks(G::kHidden / fp8m::kRows), fp8m::kThreads, detail::prepare_dynamic_shared<kDownShared, down, true>(), stream>>>(
            dispatch, static_cast<int>(G::kHidden), job_records, layout.tiles, layout.pass_tiles, base, jobs, layout.h_rows,
            outputs);
        check_launch("fp8 a8 down tiles");
    };
    if (moe::wide::fp8_a8_terms(route) == 1) {
        run.template operator()<1, 1>();
    } else if (moe::wide::fp8_a8_h_terms(route) == 1) {
        run.template operator()<2, 1>();
    } else {
        run.template operator()<2, 2>();
    }
}
