#pragma once

// The target forward's small kernels: everything between the shared linear and normalization Ops and its attention.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/inkling2_attention.h"
#include "infernix/ops/rg16_linear.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <span>

namespace infernix::models::muse_glimmer::kernels {

// The most a value of rows [first, first + rows) of W x can reach, for any x = g * u with u a column of `gain`'s width whose mean
// square is at most 1 and g = 1 + gain, as an offset RMS norm gives: max over the rows of sqrt(K) |w (1 + gain)|. Waits for the device.
[[nodiscard]] float projection_bound(const Weight& w, int first, int rows, const Tensor& gain, cudaStream_t stream);

// Rows ids[t] of the table, RG16 or BF16, in BF16.
void embedding(const int* ids, const Weight& w, Tensor& out, cudaStream_t stream);
void scale_free_rms(const Tensor& x, Tensor& out, float eps, cudaStream_t stream);
// BF16 [128, T]: row t holds the cosines, then the sines, of position positions[t] (device I32).
void prepare_rope_at(Tensor& table, const int* positions, float theta, cudaStream_t stream);
// Where a call's keys (BF16) and values (FP16) go: its row t to row rows[t] (device I32) of the planes, nowhere where that
// is negative, or without `rows` to row t. With scales (FP16, 4 a row: two heads' two groups of 64 values) the planes hold I8
// codes (INT8-G64): scale = fp16(largest magnitude / 127), code = rint(value / scale) within [-127, 127].
struct CacheRows {
    std::uint16_t* key;
    std::uint16_t* value;
    const int* rows             = nullptr;
    std::uint16_t* key_scales   = nullptr;
    std::uint16_t* value_scales = nullptr;
};
// Splits the packed Q/K/V/gate columns: queries (scaled) and keys normalized, and on a local layer rotated.
void qkv_rows(const Tensor& packed, const Tensor& rope, Tensor& q, const CacheRows& rows, float eps, float q_scale,
              bool local, cudaStream_t stream);
// The same of a global layer whose keys and values are kept as `codec`'s codes (rows.key and rows.value, with the side records in
// rows.key_scales and rows.value_scales). A k4v2 key is kept rotated, so its query is bf16(2^-4 H128 q). `unpackable` (bf16p,
// U32 [lanes]) takes the least of positions[t] of lane lanes[t / width], or without `lanes` of t / width, whose row has no packed form.
struct PackedFlags {
    std::uint32_t* unpackable = nullptr;
    const int *lanes = nullptr, *positions = nullptr;
    int width = 1;
};
void coded_rows(ops::inkling2::KvCodec codec, const Tensor& packed, Tensor& q, const CacheRows& rows, float eps, float q_scale,
                const PackedFlags& flags, cudaStream_t stream);
// Row t of `key` and `value` [256, T] into row rows[t] (device I32) of the planes.
void store_rows(const Tensor& key, const Tensor& value, const int* rows, std::uint16_t* key_plane,
                std::uint16_t* value_plane, cudaStream_t stream);
// A node round's accepted rows to their positions (target_attention_mma.h: a column's slot is not its depth's): in every plane, for
// each block b of `blocks`, row from[b][i] into to[b][i], i below count[b], all of a block read before any is written. Of the local
// layers' `rings` rows ring[0..1][b][i], of each of `pages` rows page[0..1][b][i].
inline constexpr int kMoveRows = 16; // of a block
struct RowMoves {
    int count;
    int page[2][kMoveRows], ring[2][kMoveRows]; // from, to
};
struct RowPlane {
    void* data;
    int row_bytes; // a multiple of 4, at most kKvRowBytes
};
void move_rows(const RowMoves* moves, int blocks, std::uint16_t* rings, std::span<const RowPlane> pages, cudaStream_t stream);

// out[:, t] = x[:, rows[t]] (device I32), BF16.
void take_rows(const Tensor& x, const int* rows, Tensor& out, cudaStream_t stream);
void swiglu(const Tensor& packed, Tensor& out, cudaStream_t stream);
void add(Tensor& x, const Tensor& y, cudaStream_t stream);
// cap tanh(multiplier x / cap) in FP32: at the values the model's best tokens take, a BF16 step is 0.125 to 0.25.
// bf16 (--logits-dtype bf16): the head's sums are rounded to BF16 first.
void softcap_fp32(Tensor& logits, float multiplier, float cap, bool bf16, cudaStream_t stream);
// The same, with every column's winner as ops::rg16_head gives it (rg16_linear.h) for its request `columns`; every logit is stored.
[[nodiscard]] std::size_t softcap_winners_workspace_bytes(std::int32_t vocabulary, std::int32_t columns);
void softcap_winners(Tensor& logits, const ops::HeadCap& cap, const ops::HeadColumn* columns, ops::HeadWinner* winners, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::models::muse_glimmer::kernels
