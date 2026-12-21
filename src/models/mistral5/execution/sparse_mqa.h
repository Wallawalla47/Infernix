#pragma once

#include "core/arena.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/qsa.h"
#include "infernix/ops/qsa_index_fp8.h"

namespace infernix::models::mistral5 {

struct LoraLayer;

// Borrowed operands in converter parent order. Both the trunk and drafter
// use the same mixer. The caller handles the input RMSNorm and residual.
struct SparseMqaOperands {
    Weight qkv;           // [4096 + 256 + 256,3072]
    Weight output;        // [3072,4096]
    Weight index_query;   // [512,3072]
    Weight index_key;     // [128 + 4,3072] parent, or [128,3072] with separate head weights
    Weight index_weights; // [4,3072] when the drafter stores the two matrices in different formats
    Tensor query_norm, query_bias; // affine LayerNorm [3072]
    ops::QsaIndexKeyNorm key_norm;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    bool lossless = false; // exact computation, including after reference cache decoding
    bool mxfp8_inputs = false;
    bool prompt = false; // set by the call, not the load
    bool bf16_mma = false; // likewise, BF16 prompt tiles
    ops::LinearRoutes routes = ops::LinearRoutes::Exact; // prompt calls' Q8 route, set by the call
    const LoraLayer* lora = nullptr;
};

struct SparseMqaCache {
    Tensor index_codes, index_scales; // E4M3 [128,64,1,P], FP32 [1,64,1,P]
    ops::QsaKVLayer layer;            // ordinary KV cache, unused when blocked is present
    Tensor blocked;                   // reference cache U8 [528,64,P]
    float scale_floor = 0;
};

// The Program owns both page tables and supplies the physical token slots
// for each append. Table rows and logical positions are common to both.
// Slots are computed once per call and shared across layers in the pool.
struct SparseMqaCall {
    ops::QsaBatch batch;
    Tensor index_tables;
    Tensor index_slots;
    Tensor blocked_slots;
    int max_context = 0;
    // I32, at least one a column, all -1: the counts of a bound within
    // 2,048, where every key is visible. Unset, each layer writes its own.
    Tensor every_key;
    Tensor packed_failures; // BF16 packed verification only, I32 [width,batch] across trunk layers
};

[[nodiscard]] std::size_t sparse_mqa_workspace_bytes(const SparseMqaOperands& p, int max_columns,
                                                     int max_context, KvCacheStorage storage);

// x and out are disjoint BF16 [3072,T]. One full rectangular batch, no
// padded columns. Writes prospective cache rows, never a committed length.
void sparse_mqa(const SparseMqaOperands& p, const Tensor& x, SparseMqaCache& cache,
                const SparseMqaCall& call, Tensor& out, WorkspaceArena& work, cudaStream_t stream);

} // namespace infernix::models::mistral5
