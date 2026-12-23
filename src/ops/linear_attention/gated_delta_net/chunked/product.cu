// Mistral 5's Gated DeltaProduct prompt recurrence in chunks of 16 delta steps, three a token (infernix/ops/gated_delta_product.h,
// GdpArithmetic::Chunked). Step u is step j = u % 3 of token t = u / 3: the decay g acts at j = 0 only, a query is read after
// j = 2, and with that a token is three tokens of the gated delta rule, whose chunked arithmetic (launch.h, Compensated) and
// consumer warp (consumer.cuh) serve it unchanged.
//
// What differs is where a chunk is prepared. The gated delta rule shares one Q/K packet among a Q/K head's value heads, so
// separate blocks prepare it and publish it in device memory. Here every value head has its own keys and a token has three of
// them: the packets of 16,384 tokens would be 774 MB. Each block therefore prepares its own chunks: kProducers warps take the
// chunks in turn and write them straight into the shared-memory ring that its consumer warps read. The two blocks of a head
// (32 of its 64 value columns each) both prepare its keys, which costs a quarter of a tensor core's time and no memory traffic.
//
// Blocks: 48 of 8 warps, one an SM. A consumer warp's chain of products is the critical path and has an SM sub-partition's
// tensor core nearly to itself; a producer warp shares it. The other SMs stay free for the experts of the same prompt call,
// which run beside the recurrence.
#include "ops/linear_attention/gated_delta_net/chunked/consumer.cuh"
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/linear_attention/gated_delta_net/chunked/prepare.cuh"

#include "core/pdl.cuh"
#include "infernix/ops/gated_delta_product.h"
#include "ops/common/warp.cuh"

namespace infernix::ops::detail::gated_delta_net::chunked {
namespace {

constexpr int kSteps        = kGdpSteps;
constexpr int kStripe       = 32; // value columns a block
constexpr int kConsumerWarps = kStripe / 8;
constexpr int kProducers    = 4;
constexpr int kThreadsBlock = (kConsumerWarps + kProducers) * 32;
constexpr int kRing         = 7; // stages: at least kProducers (the parity waits below), and the shared memory allows seven
static_assert(kGdpKeyDim == kStateDim && kGdpValueDim % kStripe == 0 && kRing >= kProducers);

// The product's heads: 64 value rows, and an output row for the steps that end a token.
struct DeltaProduct {
    static constexpr int kValueDim = kGdpValueDim;

    __device__ __forceinline__ static void store_output(const Arguments& args, const float (&acc)[4], int chunk, int head,
                                                        int column, int lane) {
        const int col = column + (lane & 3) * 2;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int step = chunk * kChunkSize + lane / 4 + 8 * half, token = step / kSteps;
            if (step - token * kSteps == kSteps - 1 && token < args.tokens) {
                store_vec(args.out + (static_cast<std::int64_t>(token) * args.value_heads + head) * kValueDim + col,
                          __floats2bfloat162_rn(acc[2 * half] * args.scale, acc[2 * half + 1] * args.scale));
            }
        }
    }
};

struct ProductShared {
    RecurrenceShared<kStripe, kRing> ring;
    // A producer warp's scratch.
    struct Scratch {
        float q_norm[kChunkSize], k_norm[kChunkSize];
        float kk[kChunkSize * kChunkSize], qk_dot[kChunkSize * kChunkSize], lower[kChunkSize * kChunkSize];
        float gate[kChunkSize], beta[kChunkSize];
    } scratch[kProducers];
};
static_assert(sizeof(ProductShared) <= 99 * 1024);

// Eight BF16 values of a 16-lane row group as its FP16 packet words, scaled by the power of two that puts the row's norm in
// (1/2, 1] (prepare.cuh), and the row's remaining factor.
__device__ __forceinline__ uint4 packet_words(const uint4& bits, float& factor) {
    const auto* const b = reinterpret_cast<const __nv_bfloat16*>(&bits);
    float x[8];
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = __bfloat162float(b[i]);
        sum  = fmaf(x[i], x[i], sum);
    }
    const float inverse = rsqrtf(warp_sum<16>(sum) + kNormEps);
    const float power   = power_of_two_floor(inverse);
    factor              = inverse * power_of_two_reciprocal(power);
    return make_uint4(pack_f16x2_rn(x[0] * power, x[1] * power), pack_f16x2_rn(x[2] * power, x[3] * power),
                      pack_f16x2_rn(x[4] * power, x[5] * power), pack_f16x2_rn(x[6] * power, x[7] * power));
}

// A producer warp's chunk: its keys, queries, values and gates into `stage`. Rows past the call's last step are zeros with a zero
// beta, so they change nothing; a query row that ends no token keeps what the stage held, and nothing reads its products.
__device__ __forceinline__ void prepare_stage(RecurrenceShared<kStripe, kRing>::Stage& stage, ProductShared::Scratch& own,
                                              const Arguments& args, int head, int value_start, int chunk, int lane) {
    const int first = chunk * kChunkSize, steps = args.tokens * kSteps;
    const int half = lane >> 4, col = (lane & 15) * 8; // two rows at a time, eight elements a lane
    // The first row that ends a token: step first + r is 2 modulo 3, and first is chunk modulo 3.
    const int end0 = (kSteps - 1 + kSteps - chunk % kSteps) % kSteps;
    const auto row_of = [&](int step) { return static_cast<std::int64_t>(step / kSteps) * args.value_heads + head; };
    // Every load of the chunk before any is used.
    uint4 key[8], query[3], value[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int step = first + 2 * i + half;
        key[i] = step < steps ? load_vec<uint4>(args.k + (row_of(step) * kSteps + step % kSteps) * kStateDim + col)
                              : make_uint4(0U, 0U, 0U, 0U);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = end0 + kSteps * (2 * i + half), step = first + r;
        query[i] = r < kChunkSize && step < steps ? load_vec<uint4>(args.q + row_of(step) * kStateDim + col)
                                                  : make_uint4(0U, 0U, 0U, 0U);
    }
    constexpr int kVectors = kStripe / 8; // 16-byte vectors of a value row's stripe
    static_assert(kChunkSize * kVectors == 64);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int at = lane + 32 * i, step = first + at / kVectors;
        value[i] = step < steps ? load_vec<uint4>(args.v + (row_of(step) * kSteps + step % kSteps) * kGdpValueDim +
                                                  value_start + at % kVectors * 8)
                                : make_uint4(0U, 0U, 0U, 0U);
    }
    const int own_step = first + lane;
    const bool live    = lane < kChunkSize && own_step < steps;
    const float g      = live && own_step % kSteps == 0 ? args.g[row_of(own_step)] : 0.0F;
    const float beta   = live ? args.beta[row_of(own_step) * kSteps + own_step % kSteps] : 0.0F;

#pragma unroll
    for (int i = 0; i < 2; ++i) { store_vec(stage.value + (lane + 32 * i) * 8, value[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 2 * i + half;
        float factor;
        store_vec(stage.qk.k + vector_index(r, col), packet_words(key[i], factor));
        if ((lane & 15) == 0) { own.k_norm[r] = factor; }
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = end0 + kSteps * (2 * i + half);
        float factor;
        const uint4 words = packet_words(query[i], factor);
        if (r < kChunkSize) {
            store_vec(stage.qk.q + vector_index(r, col), words);
            if ((lane & 15) == 0) { own.q_norm[r] = factor; }
        }
    }
    __syncwarp();

    // dot(K_r, K_c) and dot(Q_r, K_c) of the packet's rows, their factors applied after the products.
    float kk[2][4]{}, qk[2][4]{};
#pragma unroll
    for (int offset = 0; offset < kStateDim; offset += 16) {
        unsigned ka[4], qa[4];
        load_vector_a(stage.qk.k, offset, lane, ka);
        load_vector_a(stage.qk.q, offset, lane, qa);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            unsigned b[2];
            ldmatrix_x2(b[0], b[1],
                        smem_addr(stage.qk.k + vector_index(n * 8 + (lane & 7), offset + ((lane >> 3) & 1) * 8)));
            mma_f16(kk[n][0], kk[n][1], kk[n][2], kk[n][3], ka[0], ka[1], ka[2], ka[3], b[0], b[1]);
            mma_f16(qk[n][0], qk[n][1], qk[n][2], qk[n][3], qa[0], qa[1], qa[2], qa[3], b[0], b[1]);
        }
    }
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
            const float k_c                 = own.k_norm[c];
            own.kk[r * kChunkSize + c]      = kk[n][i] * own.k_norm[r] * k_c;
            own.qk_dot[r * kChunkSize + c]  = qk[n][i] * own.q_norm[r] * k_c;
        }
    }
    __syncwarp();
    control_chunk(stage.control, own.gate, own.beta, own.lower, own.kk, own.qk_dot, own.k_norm, own.q_norm, g, beta, lane);
    __syncwarp();
}

__global__ __launch_bounds__(kThreadsBlock, 1) void chunk_product_kernel(Arguments args) {
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm       = *reinterpret_cast<ProductShared*>(backing);
    auto& ring     = sm.ring;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int head = blockIdx.x / (kGdpValueDim / kStripe), value_start = blockIdx.x % (kGdpValueDim / kStripe) * kStripe;
    const int chunks = chunk_count(args.tokens * kSteps);
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < kRing; ++i) {
            cta_mbarrier_init(&ring.full[i], 1);
            cta_mbarrier_init(&ring.empty[i], kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    pdl::enter_streaming();
    if (warp < kConsumerWarps) {
        consume<DeltaProduct, kStripe, false, float>(ring, args, head, value_start + warp * 8, chunks, lane);
        return;
    }
    // Producer p writes chunks p, p + kProducers, .... It waits for the chunk its stage held, kRing chunks earlier. A parity names
    // that phase alone: the chunk before it in the stage is gone, since this producer's last chunk waited for a later one.
    const int producer = warp - kConsumerWarps;
    for (int chunk = producer; chunk < chunks; chunk += kProducers) {
        const int slot = chunk % kRing, turn = chunk / kRing;
        if (turn > 0) { cta_mbarrier_wait(&ring.empty[slot], (turn - 1) & 1); }
        prepare_stage(ring.stage[slot], sm.scratch[producer], args, head, value_start, chunk, lane);
        if (lane == 0) { cta_mbarrier_arrive(&ring.full[slot]); }
    }
}

} // namespace

void launch_product(const Arguments& args, cudaStream_t stream) {
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(chunk_product_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(sizeof(ProductShared))));
        return true;
    }();
    (void)configured;
    const dim3 grid(static_cast<unsigned>(args.value_heads * (kGdpValueDim / kStripe)));
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(kThreadsBlock), sizeof(ProductShared), stream}, chunk_product_kernel, args));
}

} // namespace infernix::ops::detail::gated_delta_net::chunked
