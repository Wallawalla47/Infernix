#include "models/muse_glimmer/execution/text_kernels.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "models/muse_glimmer/execution/target_attention_mma.h"
#include "models/muse_glimmer/geometry.h"
#include "ops/common/softcap.cuh"
#include "ops/inkling2/kv_codec.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/offloaded_sparse_moe/cuda/rg16_head.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::models::muse_glimmer::kernels {
namespace {

using Bf = __nv_bfloat16;
using ops::detail::decode_nvfp4_e2m1x2;
using ops::detail::decode_nvfp4_e4m3;

constexpr int qwidth = kTargetQueryHeads * kTargetHeadDim;
constexpr int kvwidth = kTargetKvHeads * kTargetHeadDim;
constexpr int qkvg = 2 * qwidth + 2 * kvwidth;
constexpr int d = kTargetHeadDim;
constexpr int threads = 128;
constexpr int warps = threads / 32;

__device__ float as_float(Bf value) { return __bfloat162float(value); }
__device__ Bf bf(float value) { return __float2bfloat16_rn(value); }
__device__ float round_bf(float value) { return as_float(bf(value)); }

__device__ __forceinline__ std::uint32_t pack_pair(float low, float high) {
    return __bfloat16_as_ushort(bf(low)) | static_cast<std::uint32_t>(__bfloat16_as_ushort(bf(high))) << 16;
}

__device__ float warp_sum(float value) {
    for (int stride = 16; stride > 0; stride /= 2) { value += __shfl_down_sync(0xffffffff, value, stride); }
    return value;
}

__device__ float block_sum(float value) {
    __shared__ float sum[warps];
    __shared__ float total;
    value = warp_sum(value);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (!lane) { sum[warp] = value; }
    __syncthreads();
    if (!warp) {
        const float full = warp_sum(lane < warps ? sum[lane] : 0.F);
        if (!lane) { total = full; }
    }
    __syncthreads();
    return total;
}

// Values 2 pair and 2 pair + 1 of a row's group. RG16's 144 bytes hold 16 rows of 16 values: rows r and r + 8 share a byte,
// then the sixteen rows' scales.
__device__ float2 value_pair(const std::uint8_t* codes, int row, int group, int pair, int k) {
    const auto* unit = codes + (static_cast<std::size_t>(row / 16) * (k / 16) + group) * 144;
    const int r = row % 16, c = 2 * pair;
    const int off     = (c / 8) * 64 + ((c & 7) / 4) * 32 + (r & 7) * 4 + (c & 3);
    const int shift   = r < 8 ? 0 : 4;
    const auto a = (unit[off] >> shift) & 15, b = (unit[off + 1] >> shift) & 15;
    const float scale   = decode_nvfp4_e4m3(unit[128 + r]);
    const float2 values = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(a | (b << 4)));
    return {values.x * scale, values.y * scale};
}

__global__ void embedding_kernel(const int* ids, const std::uint8_t* codes, Bf* out, int width, float m) {
    const int t = blockIdx.x, row = ids[t];
    for (int i = threadIdx.x; i < width / 2; i += blockDim.x) {
        const auto v = value_pair(codes, row, i / 8, i & 7, width);
        auto* p = out + static_cast<std::size_t>(t) * width + 2 * i;
        p[0] = bf(v.x * m);
        p[1] = bf(v.y * m);
    }
}

__global__ void bf16_embedding_kernel(const int* ids, const Bf* table, Bf* out, int width) {
    const int t = blockIdx.x, row = ids[t];
    for (int i = threadIdx.x * 8; i < width; i += blockDim.x * 8) {
        ops::store_vec(out + static_cast<std::size_t>(t) * width + i, ops::load_vec<uint4>(table + static_cast<std::size_t>(row) * width + i));
    }
}

__global__ void rms_kernel(const Bf* x, Bf* out, int width, float eps) {
    const auto at = static_cast<std::size_t>(blockIdx.x) * width;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float a = as_float(x[at + i]);
        sum += a * a;
    }
    const float inv = rsqrtf(block_sum(sum) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) { out[at + i] = bf(as_float(x[at + i]) * inv); }
}

__global__ void rope_at_kernel(Bf* table, const int* positions, float theta) {
    pdl::enter();
    const int col        = threadIdx.x;
    const float inv_freq = 1.0F / powf(theta, (2.F * col) / d);
    float sine, cosine;
    sincosf(static_cast<float>(positions[blockIdx.x]) * inv_freq, &sine, &cosine);
    table[blockIdx.x * d + col]         = bf(cosine);
    table[blockIdx.x * d + col + d / 2] = bf(sine);
}

__global__ void store_rows_kernel(const Bf* key, const Bf* value, const int* rows, Bf* key_plane, Bf* value_plane) {
    pdl::enter();
    const auto from = static_cast<std::size_t>(blockIdx.x) * (kvwidth / 4) + threadIdx.x;
    const auto to   = static_cast<std::size_t>(rows[blockIdx.x]) * (kvwidth / 4) + threadIdx.x;
    reinterpret_cast<uint2*>(key_plane)[to]   = reinterpret_cast<const uint2*>(key)[from];
    reinterpret_cast<uint2*>(value_plane)[to] = reinterpret_cast<const uint2*>(value)[from];
}

// The planes a move_rows launch covers: the local layers' K and V rings, then the global layers' pages'.
constexpr int kRingPlanes = 2 * static_cast<int>(kTargetLocalLayers), kPagePlanes = 4 * static_cast<int>(kTargetGlobalLayers);
struct MovePlanes {
    RowPlane pages[kPagePlanes];
};

// Grid [block][plane], a block's rows in registers between its reads and its writes: thread t has words t + 128 i of each.
__global__ void __launch_bounds__(128) move_rows_kernel(const RowMoves* moves, std::uint32_t* rings, MovePlanes planes) {
    pdl::enter();
    constexpr int kRowWords = static_cast<int>(kKvRowBytes / 4);
    static_assert(kRowWords == 128);
    const RowMoves& move = moves[blockIdx.x];
    const int plane = static_cast<int>(blockIdx.y), t = static_cast<int>(threadIdx.x);
    const bool ring  = plane < kRingPlanes;
    std::uint32_t* const base = ring ? rings + static_cast<std::size_t>(plane) * kTargetRingSlots * kRowWords
                                     : static_cast<std::uint32_t*>(planes.pages[plane - kRingPlanes].data);
    const int words  = ring ? kRowWords : planes.pages[plane - kRingPlanes].row_bytes / 4;
    if (t >= words) { return; }
    std::uint32_t held[kMoveRows];
#pragma unroll
    for (int i = 0; i < kMoveRows; ++i) {
        if (i < move.count) { held[i] = base[static_cast<std::size_t>(ring ? move.ring[0][i] : move.page[0][i]) * words + t]; }
    }
    // A target row is a source of an earlier row at most, and a thread owns one word of every row: it has read all it will overwrite.
#pragma unroll
    for (int i = 0; i < kMoveRows; ++i) {
        if (i < move.count) { base[static_cast<std::size_t>(ring ? move.ring[1][i] : move.page[1][i]) * words + t] = held[i]; }
    }
}

// Feature `lane` of one normalized (and, on a local layer, rotated) query or key head.
__device__ __forceinline__ Bf qk_feature(const Bf* src, const Bf* trig, int lane, bool query, float eps, float q_scale,
                                         bool local) {
    const float a = as_float(src[lane]);
    const float inv = rsqrtf(block_sum(a * a) / d + eps);
    const auto norm = [&](float z) {
        const float n = round_bf(z * inv);
        return query ? round_bf(n * q_scale) : n;
    };
    const float value = norm(a);
    if (!local) { return bf(value); }
    const int column = lane & (d / 2 - 1);
    const float rot = norm(as_float(src[lane ^ (d / 2)])) * (lane < d / 2 ? -1.F : 1.F);
    const float c = round_bf(value * as_float(trig[column]));
    const float s = round_bf(rot * as_float(trig[column + d / 2]));
    return bf(c + s);
}

// A row of 128 values, held by each of the block's four warps, into its vq2 code and scale.
__device__ __forceinline__ void store_vq2(const float (&x)[4], std::uint8_t* codes, std::uint8_t* side, bool value) {
    namespace codec = ops::inkling2::detail;
    static_assert(warps == 4 && threads == 128);
    __shared__ codec::Vq2Find finds[warps][32];
    (void)codec::kv_encode_vq2<warps>(x, static_cast<int>(threadIdx.x & 31), codes, side, value, static_cast<int>(threadIdx.x >> 5), finds);
}

// Value `lane` of a head row into its INT8-G64 codes and scales.
__device__ __forceinline__ void store_int8(std::int8_t* codes, __half* scales, int lane, float value) {
    constexpr int kGroup = ops::kKVCacheInt8Group;
    static_assert(kGroup == 64 && d == threads);
    __shared__ float largest[warps];
    float top = fabsf(value);
    for (int stride = 16; stride > 0; stride /= 2) { top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, stride)); }
    const int warp = lane >> 5, group = lane / kGroup;
    if ((lane & 31) == 0) { largest[warp] = top; }
    __syncthreads();
    const auto params = ops::kv_cache_int8_quant_params(fmaxf(largest[2 * group], largest[2 * group + 1]));
    codes[lane]       = ops::kv_cache_int8_quant_code(value, params.inverse_scale);
    if (lane % kGroup == 0) { scales[group] = params.scale; }
}

template <bool Int8>
__global__ void qkv_rows_kernel(const Bf* packed, const Bf* rope, Bf* q, Bf* k, __half* v, float eps, float q_scale,
                                bool local, const int* rows, __half* ks, __half* vs) {
    // Its blocks are many and all there at once: the attention may launch beside them and read what earlier calls left.
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int head = blockIdx.x, token = blockIdx.y, lane = threadIdx.x;
    const Bf* src = packed + static_cast<std::size_t>(token) * qkvg + head * d;
    const int row = rows != nullptr ? rows[token] : token;
    if (row < 0 && head >= kTargetQueryHeads) { return; }
    const auto kv_row = static_cast<std::size_t>(row) * kvwidth;
    if constexpr (Int8) {
        if (head >= kTargetQueryHeads) {
            const bool value = head >= kTargetQueryHeads + kTargetKvHeads;
            const int at     = head - kTargetQueryHeads - (value ? kTargetKvHeads : 0);
            const float x    = as_float(value ? src[lane] : qk_feature(src, rope + token * d, lane, false, eps, q_scale, local));
            store_int8(reinterpret_cast<std::int8_t*>(value ? static_cast<void*>(v) : static_cast<void*>(k)) + kv_row + at * d,
                       (value ? vs : ks) + static_cast<std::size_t>(row) * (2 * kTargetKvHeads) + at * 2, lane, x);
            return;
        }
    }
    if (head >= kTargetQueryHeads + kTargetKvHeads) {
        v[kv_row + (head - kTargetQueryHeads - kTargetKvHeads) * d + lane] = __float2half_rn(as_float(src[lane]));
        return;
    }
    const bool query = head < kTargetQueryHeads;
    Bf* dst = query ? q + static_cast<std::size_t>(token) * qwidth + head * d : k + kv_row + (head - kTargetQueryHeads) * d;
    dst[lane] = qk_feature(src, rope + token * d, lane, query, eps, q_scale, local);
}

// A block: four heads of a column, a warp each, a lane four adjacent values: 32 query heads in blocks 0 to 7, then both key and both
// value heads. A head's norm adds its squares in block_sum's order, so a key has the bits qkv_rows gives it.
template <ops::inkling2::KvCodec C>
__global__ void __launch_bounds__(threads) coded_rows_kernel(const Bf* packed, Bf* q, std::uint8_t* k, std::uint8_t* v, std::uint8_t* ks,
                                                             std::uint8_t* vs, float eps, float q_scale, const int* rows, PackedFlags flags) {
    namespace codec          = ops::inkling2::detail;
    constexpr bool kRotated  = codec::rotated(C);
    constexpr auto kKeyForm  = codec::key_form(C), kValueForm = codec::value_form(C);
    pdl::trigger_dependents(); // as qkv_rows_kernel
    pdl::wait_for_dependencies();
    const int token = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // Four heads a block; of a rotated form, whose search a whole block shares, one key or value head.
    constexpr int kQueryBlocks = static_cast<int>(kTargetQueryHeads) / 4;
    const bool shared_head     = kRotated && static_cast<int>(blockIdx.x) >= kQueryBlocks;
    const int head   = shared_head ? static_cast<int>(kTargetQueryHeads + blockIdx.x) - kQueryBlocks : 4 * static_cast<int>(blockIdx.x) + warp;
    const bool query = head < kTargetQueryHeads, value = head >= kTargetQueryHeads + kTargetKvHeads;
    const int row    = rows[token];
    if (!query && row < 0) { return; }
    const Bf* src       = packed + static_cast<std::size_t>(token) * qkvg + head * d;
    const uint2 raw     = reinterpret_cast<const uint2*>(src)[lane];
    std::uint16_t bits[4] = {static_cast<std::uint16_t>(raw.x), static_cast<std::uint16_t>(raw.x >> 16), static_cast<std::uint16_t>(raw.y),
                             static_cast<std::uint16_t>(raw.y >> 16)};
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { x[j] = as_float(__ushort_as_bfloat16(bits[j])); }
    if (value) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { x[j] = __half2float(__float2half_rn(x[j])); }
    } else {
        float quarter[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float a = as_float(src[32 * w + lane]);
            quarter[w]    = warp_sum(a * a);
        }
        const float sum = (quarter[0] + quarter[2]) + (quarter[1] + quarter[3]);
        const float inv = rsqrtf(__shfl_sync(0xffffffffU, sum, 0) / d + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j]    = round_bf(x[j] * inv);
            if (query) { x[j] = round_bf(x[j] * q_scale); }
            bits[j] = __bfloat16_as_ushort(bf(x[j]));
        }
    }
    if (query) {
        if constexpr (kRotated) { codec::kv_rotate_query(x, lane); }
        reinterpret_cast<uint2*>(q + static_cast<std::size_t>(token) * qwidth + head * d)[lane] =
            make_uint2(pack_pair(x[0], x[1]), pack_pair(x[2], x[3]));
        return;
    }
    const std::size_t at = static_cast<std::size_t>(row) * kTargetKvHeads + (head & 1);
    bool unpackable      = false;
    const auto encode    = [&]<codec::KvForm Form>(std::uint8_t* codes, std::uint8_t* side) {
        if constexpr (Form == codec::KvForm::Vq2) {
            store_vq2(x, codes + at * codec::code_bytes(Form), side + at * codec::side_bytes(Form), value);
            return;
        }
        (void)codec::kv_encode<kRotated, Form == codec::KvForm::Bf16p>(Form, x, bits, lane, codes + at * codec::code_bytes(Form),
                                                                        side + at * codec::side_bytes(Form), value, unpackable);
    };
    if (value) {
        encode.template operator()<kValueForm>(v, vs);
    } else {
        encode.template operator()<kKeyForm>(k, ks);
    }
    if constexpr (C == ops::inkling2::KvCodec::Bf16Packed) {
        if (unpackable && lane == 0) {
            const int at = token / flags.width;
            atomicMin(flags.unpackable + (flags.lanes != nullptr ? flags.lanes[at] : at), static_cast<unsigned>(flags.positions[token]));
        }
    }
}

__device__ __forceinline__ Bf swiglu_value(Bf gate_word, Bf up) {
    const float gate = as_float(gate_word);
    const float silu = round_bf(gate / (1.0F + expf(-gate)));
    return bf(silu * as_float(up));
}

__global__ void swiglu_kernel(const Bf* packed, Bf* out, int n) {
    pdl::enter();
    constexpr int f = kTargetIntermediate;
    const int at = blockDim.x * blockIdx.x + threadIdx.x;
    if (at < n) {
        const auto base = (at / f) * (2 * f) + at % f;
        out[at] = swiglu_value(packed[base], packed[base + f]);
    }
}

__global__ void add_kernel(Bf* x, const Bf* y, int n) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) { x[i] = bf(as_float(x[i]) + as_float(y[i])); }
}

__global__ void take_rows_kernel(const Bf* x, const int* rows, Bf* result, int width, int n) {
    const int at = blockDim.x * blockIdx.x + threadIdx.x;
    if (at < n) { result[at] = x[static_cast<std::size_t>(rows[at / width]) * width + at % width]; }
}

__global__ void softcap_fp32_kernel(float* logits, int n, float multiplier, float cap, bool bf16) {
    pdl::enter();
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) { logits[i] = ops::softcapped(logits[i], multiplier, cap, bf16); }
}

// A block over kWinnerRows tokens of a column: their logits capped, and the best of those in play (rg16_winner_kernel joins the blocks').
constexpr int kWinnerRows = 4096;
__global__ void softcap_winners_kernel(float* logits, int vocabulary, ops::detail::Rg16HeadArgs args, int parts, int total) {
    __shared__ unsigned long long best[warps];
    const int part = static_cast<int>(blockIdx.x), column = static_cast<int>(blockIdx.y), end = min((part + 1) * kWinnerRows, vocabulary);
    const ops::HeadColumn asked = args.columns[column];
    float* const y              = logits + static_cast<std::size_t>(column) * vocabulary;
    unsigned long long key      = 0ULL;
    for (int i = part * kWinnerRows + static_cast<int>(threadIdx.x); i < end; i += threads) {
        const float logit = ops::softcapped(y[i], args.cap.multiplier, args.cap.cap, args.cap.bf16);
        y[i]              = logit;
        key               = max(key, ops::detail::rg16_head_key(asked, logit, i));
    }
    key = ops::sampling_block_max_key(key, best);
    if (threadIdx.x == 0) { args.best[static_cast<std::size_t>(part) * total + column] = key; }
}

__global__ void projection_bound_kernel(const std::uint8_t* codes, const std::uint8_t* scales, const Bf* gain, float* out, int first, int k) {
    __shared__ float parts[threads];
    const int tid = threadIdx.x, row = first + static_cast<int>(blockIdx.x);
    float sum = 0.F;
    for (int byte = tid; byte < k / 2; byte += threads) {
        const float2 code = ops::detail::decode_nvfp4_e2m1x2(codes[static_cast<std::int64_t>(row) * (k / 2) + byte]);
        const float scale = ops::detail::decode_nvfp4_e4m3(scales[ops::detail::nvfp4_scale_byte_offset(row, byte / 8, k)]);
        const float low = code.x * scale * (1.F + as_float(gain[2 * byte])), high = code.y * scale * (1.F + as_float(gain[2 * byte + 1]));
        sum += low * low + high * high;
    }
    parts[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < threads; ++i) { sum += parts[i]; }
        out[blockIdx.x] = sum;
    }
}

int blocks(int n) { return (n + threads - 1) / threads; }
const Bf* in(const Tensor& x) { return static_cast<const Bf*>(x.data); }
Bf* out(Tensor& x) { return static_cast<Bf*>(x.data); }

} // namespace

float projection_bound(const Weight& w, int first, int rows, const Tensor& gain, cudaStream_t stream) {
    if (w.layout != QuantLayout::BlockScaleK16M128x4 || first < 0 || rows <= 0 || first + rows > w.n || gain.ne[0] != w.k) {
        throw std::invalid_argument("Muse Glimmer: a projection bound of other rows");
    }
    const DeviceBuffer squares(static_cast<std::size_t>(rows) * sizeof(float));
    projection_bound_kernel<<<rows, threads, 0, stream>>>(static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales), in(gain),
                                                          static_cast<float*>(squares.p), first, w.k);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> host(static_cast<std::size_t>(rows));
    CUDA_CHECK(cudaMemcpyAsync(host.data(), squares.p, squares.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return std::sqrt(*std::ranges::max_element(host) * static_cast<float>(w.k)) * ops::detail::nvfp4_a16_alpha(w);
}

void embedding(const int* ids, const Weight& w, Tensor& result, cudaStream_t stream) {
    if (w.qtype == QType::BF16) {
        bf16_embedding_kernel<<<result.ne[1], threads, 0, stream>>>(ids, static_cast<const Bf*>(w.qdata), out(result), w.k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    embedding_kernel<<<result.ne[1], threads, 0, stream>>>(
        ids, static_cast<const std::uint8_t*>(w.qdata), out(result), w.k, w.weight_multiplier);
    CUDA_CHECK(cudaGetLastError());
}

void scale_free_rms(const Tensor& x, Tensor& result, float eps, cudaStream_t stream) {
    rms_kernel<<<x.ne[1], threads, 0, stream>>>(in(x), out(result), x.ne[0], eps);
    CUDA_CHECK(cudaGetLastError());
}

void prepare_rope_at(Tensor& table, const int* positions, float theta, cudaStream_t stream) {
    CUDA_CHECK(pdl::launch_consumer({dim3(table.ne[1]), dim3(d / 2), 0, stream}, rope_at_kernel, out(table), positions, theta));
}

void qkv_rows(const Tensor& packed, const Tensor& rope, Tensor& q, const CacheRows& rows, float eps, float q_scale,
              bool local, cudaStream_t stream) {
    const dim3 grid(kTargetQueryHeads + 2 * kTargetKvHeads, packed.ne[1]);
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(d), 0, stream},
                                    rows.key_scales != nullptr ? qkv_rows_kernel<true> : qkv_rows_kernel<false>, in(packed), in(rope),
                                    out(q), reinterpret_cast<Bf*>(rows.key), reinterpret_cast<__half*>(rows.value), eps,
                                    q_scale, local, rows.rows, reinterpret_cast<__half*>(rows.key_scales),
                                    reinterpret_cast<__half*>(rows.value_scales)));
}

void coded_rows(ops::inkling2::KvCodec codec, const Tensor& packed, Tensor& q, const CacheRows& rows, float eps, float q_scale,
                const PackedFlags& flags, cudaStream_t stream) {
    using ops::inkling2::KvCodec;
    if (!rows.rows || !rows.key_scales || !rows.value_scales || (codec == KvCodec::Bf16Packed && (!flags.unpackable || !flags.positions))) {
        throw std::invalid_argument("Muse Glimmer: coded rows need their slots, side records and, for bf16p, the lanes' flags");
    }
    const auto kernel = [&] {
        switch (codec) {
        case KvCodec::Fp8Row: return coded_rows_kernel<KvCodec::Fp8Row>;
        case KvCodec::Nvfp4G16: return coded_rows_kernel<KvCodec::Nvfp4G16>;
        case KvCodec::Fp8KeyNvfp4V: return coded_rows_kernel<KvCodec::Fp8KeyNvfp4V>;
        case KvCodec::Bf16Packed: return coded_rows_kernel<KvCodec::Bf16Packed>;
        case KvCodec::Q4KeyVq2V: return coded_rows_kernel<KvCodec::Q4KeyVq2V>;
        default: throw std::invalid_argument("Muse Glimmer: not a coded KV format");
        }
    }();
    const auto bytes = [](std::uint16_t* p) { return reinterpret_cast<std::uint8_t*>(p); };
    const unsigned kv_blocks = 2 * kTargetKvHeads / (ops::inkling2::detail::rotated(codec) ? 1 : warps);
    CUDA_CHECK(pdl::launch_consumer({dim3(kTargetQueryHeads / warps + kv_blocks, packed.ne[1]), dim3(threads), 0, stream}, kernel,
                                    in(packed), out(q), bytes(rows.key), bytes(rows.value), bytes(rows.key_scales), bytes(rows.value_scales),
                                    eps, q_scale, rows.rows, flags));
}

void store_rows(const Tensor& key, const Tensor& value, const int* rows, std::uint16_t* key_plane,
                std::uint16_t* value_plane, cudaStream_t stream) {
    CUDA_CHECK(pdl::launch_consumer({dim3(key.ne[1]), dim3(kvwidth / 4), 0, stream}, store_rows_kernel, in(key), in(value), rows,
                                    reinterpret_cast<Bf*>(key_plane), reinterpret_cast<Bf*>(value_plane)));
}

void move_rows(const RowMoves* moves, int blocks, std::uint16_t* rings, std::span<const RowPlane> pages, cudaStream_t stream) {
    if (moves == nullptr || rings == nullptr || blocks < 1 || pages.size() > static_cast<std::size_t>(kPagePlanes) ||
        std::ranges::any_of(pages, [](const RowPlane& p) { return !p.data || p.row_bytes < 4 || p.row_bytes % 4 != 0 || p.row_bytes > static_cast<int>(kKvRowBytes); })) {
        throw std::invalid_argument("Muse Glimmer: invalid rows to move");
    }
    MovePlanes planes{};
    std::ranges::copy(pages, planes.pages);
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(kRingPlanes + pages.size())), dim3(128), 0, stream},
                                    move_rows_kernel, moves, reinterpret_cast<std::uint32_t*>(rings), planes));
}

void take_rows(const Tensor& x, const int* rows, Tensor& result, cudaStream_t stream) {
    const int n = result.ne[0] * result.ne[1];
    take_rows_kernel<<<blocks(n), threads, 0, stream>>>(in(x), rows, out(result), result.ne[0], n);
    CUDA_CHECK(cudaGetLastError());
}

void swiglu(const Tensor& packed, Tensor& result, cudaStream_t stream) {
    const int n = result.ne[0] * result.ne[1];
    CUDA_CHECK(pdl::launch_consumer({dim3(blocks(n)), dim3(threads), 0, stream}, swiglu_kernel, in(packed), out(result), n));
}

void add(Tensor& x, const Tensor& y, cudaStream_t stream) {
    const int n = x.ne[0] * x.ne[1];
    add_kernel<<<blocks(n), threads, 0, stream>>>(out(x), in(y), n);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t softcap_winners_workspace_bytes(std::int32_t vocabulary, std::int32_t columns) {
    return static_cast<std::size_t>((vocabulary + kWinnerRows - 1) / kWinnerRows) * static_cast<std::size_t>(columns) * sizeof(unsigned long long) + 256;
}

void softcap_winners(Tensor& logits, const ops::HeadCap& cap, const ops::HeadColumn* columns, ops::HeadWinner* winners, WorkspaceArena& workspace, cudaStream_t stream) {
    const int vocabulary = logits.ne[0], total = logits.ne[1], parts = (vocabulary + kWinnerRows - 1) / kWinnerRows;
    if (logits.dtype != DType::FP32 || !logits.is_contiguous() || columns == nullptr || winners == nullptr) { throw std::invalid_argument("Muse Glimmer: invalid head winners"); }
    auto scope = workspace.scope();
    const ops::detail::Rg16HeadArgs args{cap, columns, static_cast<unsigned long long*>(workspace.alloc_bytes(softcap_winners_workspace_bytes(vocabulary, total) - 256).data)};
    softcap_winners_kernel<<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(total)), threads, 0, stream>>>(static_cast<float*>(logits.data), vocabulary, args, parts, total);
    CUDA_CHECK(cudaGetLastError());
    ops::detail::rg16_winner_kernel<><<<total, ops::detail::kRg16WinnerThreads, 0, stream>>>(args.best, parts, total, winners);
    CUDA_CHECK(cudaGetLastError());
}

void softcap_fp32(Tensor& logits, float multiplier, float cap, bool bf16, cudaStream_t stream) {
    const int n = logits.ne[0] * logits.ne[1];
    CUDA_CHECK(pdl::launch_consumer({dim3(blocks(n)), dim3(threads), 0, stream}, softcap_fp32_kernel,
                                    static_cast<float*>(logits.data), n, multiplier, cap, bf16));
}

} // namespace infernix::models::muse_glimmer::kernels
