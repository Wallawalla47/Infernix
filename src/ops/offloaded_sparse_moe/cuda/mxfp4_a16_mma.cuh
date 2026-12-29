// Exact A16 prompt tiles. Included by narrow_mxfp4.cuh after its
// geometry and the scalar narrow paths. The 16 rows of an RG16 unit
// already occupy an MMA A fragment, packed in two 4-bit halves.
namespace nano_integer {

constexpr int kWarpsPerBlock = 4;
using G = Mxfp4Geometry;
static_assert(G::kIntermediate / 16 == kThreads);
static_assert(G::kIntermediate / 16 * sizeof(A16Act) == G::kHRowElements * 2);

// Where a row group's unit of 32 elements keeps its codes and scale words: an RG16 unit, or (Tall, the down matrix of a
// record in the load's tall form, mxfp4_tall.h) its 16 rows, group `a` of a band's eight, of a tall unit.
template <bool Tall>
struct Rows {
    int a = 0;
    static constexpr int kBytes = Tall ? moe::tall::kUnitBytes : G::kUnitBytes;

    __device__ __forceinline__ const std::uint8_t* scales(const std::uint8_t* unit) const {
        return unit + (Tall ? moe::tall::kScales + 16 * a : 256);
    }
    // The codes of elements 4 quad .. 4 quad + 3 of rows i (low nibbles) and i + 8 (high nibbles).
    __device__ __forceinline__ unsigned quad(const std::uint8_t* unit, int i, int quad) const {
        if constexpr (Tall) {
            const auto* line = unit + moe::tall::kLineBytes * 4 * quad + moe::tall::line_byte(a, i);
            return static_cast<unsigned>(line[0]) | static_cast<unsigned>(line[moe::tall::kLineBytes]) << 8 |
                   static_cast<unsigned>(line[2 * moe::tall::kLineBytes]) << 16 |
                   static_cast<unsigned>(line[3 * moe::tall::kLineBytes]) << 24;
        } else {
            return reinterpret_cast<const unsigned*>(unit)[quad * 8 + i];
        }
    }
};

// A warp handles 16 rows by one or more 8-column tiles. Its four lanes for
// each row pair inspect disjoint blocks, then share the two references.
// Stay on the fast scale-only scan if even dead words fit in int64. In the
// tall form no dead word lies outside its row's span.
template <int Groups, bool Tall>
__device__ __forceinline__ bool references(const std::uint8_t* matrix, Rows<Tall> rows, int i, int q, int& e0, int& e1) {
    int lo0 = 255, lo1 = 255, hi0 = 0, hi1 = 0;
#pragma unroll 4
    for (int g = q; g < Groups; g += 4) {
        const auto* scales = rows.scales(matrix + g * Rows<Tall>::kBytes);
        const int a = scales[i], b = scales[i + 8];
        lo0 = min(lo0, a);
        hi0 = max(hi0, a);
        lo1 = min(lo1, b);
        hi1 = max(hi1, b);
    }
#pragma unroll
    for (int offset = 1; offset <= 2; offset *= 2) {
        lo0 = min(lo0, __shfl_xor_sync(0xffffffffU, lo0, offset));
        hi0 = max(hi0, __shfl_xor_sync(0xffffffffU, hi0, offset));
        lo1 = min(lo1, __shfl_xor_sync(0xffffffffU, lo1, offset));
        hi1 = max(hi1, __shfl_xor_sync(0xffffffffU, hi1, offset));
    }
    e0 = lo0;
    e1 = lo1;
    const bool beyond = __any_sync(0xffffffffU, max(hi0 - lo0, hi1 - lo1) > kMxfp4Int64Spread);
    if (Tall || !beyond) { return beyond; }
    // A dead block may have an arbitrary scale. It cannot force
    // the row outside the live-spread bounds of the artifact.
    Mxfp4Span a, b;
    for (int g = q; g < Groups; g += 4) {
        const auto u = mxfp4_load_unit(matrix + g * G::kUnitBytes, i);
        a.add(u.scales & 255U, mxfp4_live(u, 0));
        b.add((u.scales >> 8) & 255U, mxfp4_live(u, 1));
    }
#pragma unroll
    for (int offset = 1; offset <= 2; offset *= 2) {
        a.live_lo = min(a.live_lo, __shfl_xor_sync(0xffffffffU, a.live_lo, offset));
        a.live_hi = max(a.live_hi, __shfl_xor_sync(0xffffffffU, a.live_hi, offset));
        b.live_lo = min(b.live_lo, __shfl_xor_sync(0xffffffffU, b.live_lo, offset));
        b.live_hi = max(b.live_hi, __shfl_xor_sync(0xffffffffU, b.live_hi, offset));
    }
    e0 = a.live_lo;
    e1 = b.live_lo;
    return __any_sync(0xffffffffU, max(a.live_hi - e0, b.live_hi - e1) > kMxfp4Int64Spread);
}

// Reuse the same decoded RG16 fragment for multiple 16x8
// products. The exponent deltas depend only on the weight row.
template <bool Wide, int Groups, int Tiles, bool Tall>
__device__ __forceinline__ void multiply(const std::uint8_t* matrix, Rows<Tall> rows, const A16Act* const* x,
                                         int i, int q, int e0, int e1, exact::I128 (*out)[4]) {
    std::int64_t sum[Tiles][4]{};
#pragma unroll 2
    for (int g = 0; g < Groups; ++g) {
        const auto* unit = matrix + g * Rows<Tall>::kBytes;
        const auto* words = rows.scales(unit);
        const unsigned p0 = rows.quad(unit, i, q), p1 = rows.quad(unit, i, q + 4);
        const unsigned a0 = canon::e2m1_x2_quad(p0 & 0x0f0f0f0fU);
        const unsigned a1 = canon::e2m1_x2_quad((p0 >> 4) & 0x0f0f0f0fU);
        const unsigned a2 = canon::e2m1_x2_quad(p1 & 0x0f0f0f0fU);
        const unsigned a3 = canon::e2m1_x2_quad((p1 >> 4) & 0x0f0f0f0fU);
        // Clamp scales on dead blocks too. Their exact dot is zero.
        const int scale0 = 1 << min(max(int(words[i]) - e0, 0), kMxfp4Int64Spread);
        const int scale1 = 1 << min(max(int(words[i + 8]) - e1, 0), kMxfp4Int64Spread);
#pragma unroll
        for (int tile_id = 0; tile_id < Tiles; ++tile_id) {
            const auto& b0 = x[tile_id][2 * g];
            const auto& b1 = x[tile_id][2 * g + 1];
            int lo[4], mid[4], hi[4];
            mma_s8u8_k32_zero(lo[0], lo[1], lo[2], lo[3], a0, a1, a2, a3, b0.lo[q], b1.lo[q]);
            mma_s8u8_k32_zero(mid[0], mid[1], mid[2], mid[3], a0, a1, a2, a3, b0.mid[q], b1.mid[q]);
            mma_s8s8_k32_zero(hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, b0.hi[q], b1.hi[q]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // Wrap the limb combination. Its signed value is the
                // exact block dot (< 2^30 in magnitude). Out-of-range
                // shifts are possible only for dead blocks, with dot 0.
                const int p = static_cast<int>(static_cast<unsigned>(lo[j]) +
                    (static_cast<unsigned>(mid[j]) << 8) + (static_cast<unsigned>(hi[j]) << 16));
                if constexpr (Wide) {
                    if (p) {
                        const int shift = words[i + (j / 2) * 8] - (j < 2 ? e0 : e1);
                        mxfp4::add_block(out[tile_id][j], p, shift);
                    }
                } else {
                    sum[tile_id][j] += static_cast<std::int64_t>(p) * (j < 2 ? scale0 : scale1);
                }
            }
        }
    }
    if constexpr (!Wide) {
#pragma unroll
        for (int u = 0; u < Tiles; ++u) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { out[u][j] = mxfp4_i128(sum[u][j]); }
        }
    }
}

template <bool Up, int Tiles, bool Tall, bool kLora = false>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
tile(Mxfp4Args a, const int* h_emax) {
    static_assert(!(Up && Tall)); // the up matrix keeps the stored form
    const int most = Tiles == 1 ? a.most : 0; // launch: the wider tiles take whole calls
    constexpr int groups = Up ? G::kUpBlocks : G::kDownBlocks;
    const int job = a.job_base + blockIdx.y;
    if (job >= *a.dispatch.job_count || (a.cpu_flags && a.cpu_flags[job])) { return; }
    const int expert = a.dispatch.jobs[job];
    const auto* record = pass_record(a.phase, a.source, expert, a.job_records, job);
    if (!record) { return; }
    const int first = a.dispatch.offsets[expert];
    const int count = a.dispatch.offsets[expert + 1] - first;
    if (most && count > most) { return; }
    const int start = 8 * Tiles * blockIdx.z;
    if (start >= count) { return; }
    const int lane = threadIdx.x % 32, i = lane / 4, q = lane % 4;
    const int group = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
    // The row group's units, or the band's that holds it.
    const auto* matrix = record + (Up ? 0 : G::kUpBytes) +
                         (Tall ? group / moe::tall::kGroups * moe::tall::kGroups : group) * groups * G::kUnitBytes;
    const Rows<Tall> rows{Tall ? group % moe::tall::kGroups : 0};
    int e0, e1;
    const bool wide = references<groups>(matrix, rows, i, q, e0, e1);
    const auto* acts = reinterpret_cast<const A16Act*>(Up ? a.x_rows : reinterpret_cast<const std::uint8_t*>(a.h_rows));
    for (int c = start; c < count; c += 8 * Tiles * gridDim.z) {
        const A16Act* x[Tiles];
#pragma unroll
        for (int u = 0; u < Tiles; ++u) {
            const int column = min(c + u * 8 + i, count - 1);
            const int t = Up ? a.dispatch.entries[first + column] / a.top_k : mxfp4_h_row(most, job, first, column);
            x[u] = acts + static_cast<std::size_t>(t) * (2 * groups);
        }
        exact::I128 result[Tiles][4]{};
        if (wide) {
#pragma unroll
            for (int u = 0; u < Tiles; ++u) {
                if (c + u * 8 < count) { multiply<true, groups, 1>(matrix, rows, x + u, i, q, e0, e1, result + u); }
            }
        } else {
            multiply<false, groups, Tiles>(matrix, rows, x, i, q, e0, e1, result);
        }
#pragma unroll
        for (int u = 0; u < Tiles; ++u) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int column = c + 8 * u + 2 * q + j;
                if (column >= count) { continue; }
                const int dst = mxfp4_h_row(most, job, first, column);
                const int slot = a.dispatch.entries[first + column];
                const int exp = Up ? a.x_emax[slot / a.top_k] : h_emax[dst];
                const auto lo = mxfp4::output_bf16(result[u][j], e0, exp);
                const auto hi = mxfp4::output_bf16(result[u][j + 2], e1, exp);
                const int r = group * 16 + i;
                if constexpr (Up) {
                    auto* h = a.h_rows + static_cast<std::size_t>(dst) * G::kHRowElements;
                    h[r] = expert_lora::table_activation<kLora>(a.source.lora, slot, r, lo, a.source.ggml.relu2);
                    h[r + 8] = expert_lora::table_activation<kLora>(a.source.lora, slot, r + 8, hi, a.source.ggml.relu2);
                } else {
                    auto* y = reinterpret_cast<std::uint16_t*>(a.outputs) + static_cast<std::size_t>(slot) * G::kHidden;
                    y[r] = lo;
                    y[r + 8] = hi;
                }
            }
        }
    }
}

// The workspace row already has room for the encoded limbs. Keep
// all codes in shared memory until every BF16 input has been read.
__global__ void __launch_bounds__(kThreads) encode_hidden(Mxfp4Args a, int* h_emax) {
    const int job = a.job_base + blockIdx.y;
    if (job >= *a.dispatch.job_count || (a.cpu_flags && a.cpu_flags[job])) { return; }
    const int expert = a.dispatch.jobs[job];
    if (!pass_record(a.phase, a.source, expert, a.job_records, job)) { return; }
    __shared__ A16Act acts[kThreads];
    __shared__ int e;
    __shared__ unsigned key[kWarps][1];
    const int first = a.dispatch.offsets[expert], count = a.dispatch.offsets[expert + 1] - first;
    if (a.most && count > a.most) { return; }
    for (int c = blockIdx.x; c < count; c += gridDim.x) {
        const int t = mxfp4_h_row(a.most, job, first, c);
        auto* h = a.h_rows + static_cast<std::size_t>(t) * G::kHRowElements;
        encode_a16_columns<1, true>([&](int) { return h; }, 1, G::kIntermediate, acts, &e, key);
        if (!threadIdx.x) { h_emax[t] = e; }
        reinterpret_cast<A16Act*>(h)[threadIdx.x] = acts[threadIdx.x];
        __syncthreads();
    }
}

template <int Tiles>
void launch_tiles(Mxfp4Args a, int* h_emax, int jobs, int columns, bool tall, cudaStream_t stream) {
    constexpr int threads = kWarpsPerBlock * 32;
    const int slices = a.most ? (a.most + 8 * Tiles - 1) / (8 * Tiles) : std::min(16, 1 + (columns * a.top_k - 1) / (8 * Tiles * 512));
    with_expert_lora(a.source, [&]<bool kLora>() {
        tile<true, Tiles, false, kLora><<<dim3(G::kUpRowGroups / kWarpsPerBlock, jobs, slices), threads, 0, stream>>>(a, h_emax);
    });
    check_launch("MXFP4 integer MMA up");
    encode_hidden<<<dim3(a.most ? a.most : std::min(128, columns), jobs), kThreads, 0, stream>>>(a, h_emax);
    check_launch("MXFP4 encode hidden");
    const dim3 grid(G::kDownRowGroups / kWarpsPerBlock, jobs, slices);
    if (tall) { tile<false, Tiles, true><<<grid, threads, 0, stream>>>(a, h_emax); }
    else { tile<false, Tiles, false><<<grid, threads, 0, stream>>>(a, h_emax); }
    check_launch("MXFP4 integer MMA down");
}

void launch(Mxfp4Args a, int* h_emax, int jobs, int columns, bool tall, cudaStream_t stream) {
    // On a 5090, extra tiles help resident experts much earlier
    // than they help full requests with concurrent transfers. Keep
    // one tile through the 4K case (Nano design §9.8).
    if (a.most) { return launch_tiles<1>(a, h_emax, jobs, columns, tall, stream); }
    if (columns >= 16384) { return launch_tiles<4>(a, h_emax, jobs, columns, tall, stream); }
    if (columns >= 8192) { return launch_tiles<2>(a, h_emax, jobs, columns, tall, stream); }
    launch_tiles<1>(a, h_emax, jobs, columns, tall, stream);
}

} // namespace nano_integer
