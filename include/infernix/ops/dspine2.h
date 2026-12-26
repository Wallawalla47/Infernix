#pragma once

// The Ops of Tencent's Qwen4-35B-A3B DSpine2 drafter (docs/maintainer/dspine2.md) that no general Op covers. Each
// computes, in FP32 from its represented BF16/FP32 inputs, the step of Tencent's reference (github.com/Tencent/DSpine
// at eeca6fc78f8f, sglang_dspine/models/qwen4_dspine2.py forward_draft_step) it names, rounding to BF16 where the
// reference stores a BF16 tensor; tools/dspine2/reference.py is the model-level oracle and tests/ops/test_dspine2.cpp
// checks every Op against a naive FP64 oracle at the drafter's shapes.
//
// Notation: H = 2048 (the hidden width); a request (lane) b drafts one block of 7 rows s = 0..6 at RoPE positions
// a_b + s, a_b being its committed length (the anchor's position); a block tensor [D, 7, B] holds row s of lane b in
// column b * 7 + s. B is 1..8. Every tensor is contiguous unless a stride is named, and outputs never overlap inputs.
// No Op allocates, keeps state, or synchronizes; all are stream-ordered and capture into CUDA Graphs.

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/sampling.h"
#include "core/paged_kv_cache.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

inline constexpr std::int32_t kDSpine2Hidden    = 2048;
inline constexpr std::int32_t kDSpine2Rows      = 7;    // proposals a block
inline constexpr std::int32_t kDSpine2Taps      = 7;    // mixer inputs of target layers 20, 24, 28, 32, 34, 36, 38
inline constexpr std::int32_t kDSpine2IndexRows = 512;  // one target attention layer's index query (4 heads x 128)
inline constexpr std::int32_t kDSpine2QsaLayers = 5;    // target attention layers 23, 27, 31, 35, 39
inline constexpr std::int32_t kDSpine2Selected  = 2048; // positions a reader attends at most (k_sel)
inline constexpr std::int32_t kDSpine2Window    = 512;  // the recent window it always attends (w_loc)
inline constexpr std::int32_t kDSpine2Candidates = 16;  // drafts' recorded candidates (the sparse verification's)
// The feature column of one committed position: the seven mixer inputs (rows [i H, (i + 1) H)), the final mixer output
// (rows [7 H, 8 H)) and the five index queries (rows [8 H + l 512, 8 H + (l + 1) 512)).
inline constexpr std::int32_t kDSpine2FeatureRows = 8 * kDSpine2Hidden + kDSpine2QsaLayers * kDSpine2IndexRows;

// Rows of a [V, H] table the drafter reads by token id (the target's token embedding or head), in chunks of 8 values:
// contiguous BF16 (exact); Q8_G32_FP16 RowSplit (row_split_k128_v1: int8 codes [V, K_pad] and FP16 scales
// [V, K_pad / 32]; a value is code * scale in FP32); or bf16_p12 (core/weight.h P12Rows; decoded exactly to its BF16
// words). The planes are device memory, or pinned host memory a kernel reads in place.
enum class DSpine2RowFormat : std::uint8_t { Bf16, Q8, P12 };
struct DSpine2TableRows {
    const void* values       = nullptr; // BF16 [V, H]; Q8 or P12 codes
    const void* scales       = nullptr; // Q8: FP16 scales; P12: the row words (u32 [V + 1])
    const void* nibbles      = nullptr; // P12: the exponent nibbles (u8 [V, H / 2])
    const void* escapes      = nullptr; // P12: the escape list
    DSpine2RowFormat format  = DSpine2RowFormat::Bf16;
    std::int32_t rows        = 0;
    std::int32_t row_pad     = 0; // Q8: K_pad (codes a row); BF16 and P12: H
};

// A BF16, Q8_G32_FP16 RowSplit or BF16_P12 [V, 2048] weight's rows (others throw).
[[nodiscard]] DSpine2TableRows dspine2_table_rows(const Weight& table);
[[nodiscard]] DSpine2TableRows dspine2_table_rows(const Tensor& bf16_table);

// The committed-context ring (one feature column per position, slot position % capacity, per lane), stored in a
// CyclicKVCache layer's K and V planes as raw BF16 words (K: rows [0, F/2), V: rows [F/2, F)).
struct DSpine2Ring {
    void* k                      = nullptr;
    void* v                      = nullptr;
    std::int32_t capacity        = 0;
    std::int32_t padded_capacity = 0;
};

/// Stores row b's first counts[b] columns of `features` (BF16 [F, W, B]) at positions[j, b] into lane slots[b].
void dspine2_store_context(const Tensor& features, const Tensor& positions, const Tensor& counts, const Tensor& slots,
                           const DSpine2Ring& ring, cudaStream_t stream);

/// The drafter's committed-context inputs of each lane at committed length a = frontiers[b] (positions a - 1, a - 2,
/// a - 3 from its ring; a position below 0 reads zeros and is invalid):
///   taps6 BF16 [6 H, B]: the mixer inputs of layers 20/24/28/32/36 and the final mixer output, at a - 1;
///   boundary BF16 [H, 3, B, 2]: the mixer inputs of layers 34 (plane 0) and 38 (plane 1) at a - 3, a - 2, a - 1
///                              (column b 3 + t of a plane; zeros where invalid);
///   valid I32 [3, B]: whether a - 3 + t >= 0;
///   index_q BF16 [512, B, 5]: the five index queries at a - 1 (layer l's [512, B] contiguous, as qsa_select reads it);
///   previous I32 [B]: a - 1.
void dspine2_gather_context(const DSpine2Ring& ring, const Tensor& frontiers, const Tensor& slots, Tensor& taps6,
                            Tensor& boundary, Tensor& valid, Tensor& index_q, Tensor& previous, cudaStream_t stream);

/// One norm a segment: out rows [off_i, off_i + D_i) of column j = bf16(rms(x_i[:, j]) * w_i) (rms with eps, no unit
/// offset), x_i read at column stride `stride` elements. Up to 6 segments; D_i a multiple of 8.
struct DSpine2NormSegment {
    const void* x        = nullptr; // BF16
    std::int64_t stride  = 0;       // elements between columns
    const void* weight   = nullptr; // BF16 [D]
    std::int32_t rows    = 0;
};
void dspine2_norm_concat(const DSpine2NormSegment* segments, std::int32_t count, std::int32_t columns, float eps,
                         Tensor& out, cudaStream_t stream);
/// The same norms in one launch, segment i into its own output: column j of `outputs[i].out` (BF16, column stride
/// `outputs[i].stride` elements) = bf16(rms(x_i[:, j]) * w_i). Up to 6 segments of at most 2048 rows; every x, weight
/// and output 16-byte aligned at every column.
struct DSpine2NormOutput {
    void* out           = nullptr;
    std::int64_t stride = 0;
};
void dspine2_norms(const DSpine2NormSegment* segments, const DSpine2NormOutput* outputs, std::int32_t count,
                   std::int32_t columns, float eps, cudaStream_t stream);

/// out = silu(x) elementwise, with x [G * D, N] regrouped to out [D, N, G] (G = 1: a plain SiLU).
void dspine2_silu_regroup(const Tensor& x, std::int32_t groups, Tensor& out, cudaStream_t stream);

/// The five layers' contexts: probs = bf16(softmax(fusion[i, :])) (FP32 [5, 6]); for i < 5,
///   raw = bf16(base[:, b] + bf16(sum_t probs[i, t] taps6[t H : (t + 1) H, b])), ctx[:, b, i] = bf16(rms(raw) * norm).
/// base BF16 [H, B] (context_proj over taps6), out BF16 [H, B, 5].
void dspine2_context(const Tensor& taps6, const Tensor& base, const Tensor& fusion, const Tensor& norm, float eps,
                     Tensor& out, cudaStream_t stream);

/// The block's first hidden states: row 0 = bf16(e + mtp_delta), row s >= 1 = bf16(r (slot_embed[s - 1] +
/// tail_delta[:, b, s - 1])) with r = sqrt(max(mean(e^2), 1e-6)) of the anchor's embedding e; then h = bf16(h +
/// ctx0[:, b]) and hn = bf16(rms(h) * norm). e, mtp_delta, ctx0 BF16 [H, B]; tail_delta BF16 [H, B, 6]; slot_embed
/// BF16 [6, H]; h, hn BF16 [H, 7, B].
void dspine2_init_block(const Tensor& embedded, const Tensor& mtp_delta, const Tensor& tail_delta,
                        const Tensor& slot_embed, const Tensor& ctx0, const Tensor& norm, float eps, Tensor& h,
                        Tensor& hn, cudaStream_t stream);

/// The sublayer's dynamic 2-tap causal convolution over block rows (`which` 0: prepare, 1: finish): with
/// c0 = coef[which 256 + d / 16], c1 = coef[which 256 + 128 + d / 16] (coef BF16 [512, 7B]),
///   y[d, s] = (base[which, 0, d] + c0) x[d, s] + (s > 0 ? (base[which, 1, d] + c1) x[d, s - 1] : 0).
/// prepare: out = bf16(y); with steer (BF16 [H, 7B]) also q = bf16(out + steer) and kv = bf16(out + 0.5 steer).
/// finish: residual = bf16(residual + bf16(y)) in place, and with norm, out = bf16(rms(residual) * norm).
void dspine2_conv_prepare(const Tensor& x, const Tensor& coef, const Tensor& base, const Tensor* steer, Tensor& out,
                          Tensor* q, Tensor* kv, cudaStream_t stream);
void dspine2_conv_finish(const Tensor& x, const Tensor& coef, const Tensor& base, Tensor& residual, const Tensor* norm,
                         float eps, Tensor* out, cudaStream_t stream);

/// The QSA reader's query/key preparation at positions a_b + s: q = query rows [h 512, h 512 + 256) of `query`
/// (BF16 [>= 8192, 7B]), qn = bf16(rms(q) (1 + q_norm)), partial RoPE (theta 1e7, the first 64 dims, pairs (i, i + 32)),
/// each rotated value rounded to BF16, then bf16(qr (1 + q_scale[h])) rounded to BF16 (q_scale BF16 [16, 256]);
/// k = key_value rows [g 256, (g + 1) 256) normalized and rotated as q (no scale); v = rows [512 + g 256, ...).
/// q_out BF16 [256, 16, 7B], k_out BF16 [256, 2, 7B]. The gates stay in `query` (rows [h 512 + 256, (h + 1) 512)).
void dspine2_qsa_prepare(const Tensor& query, const Tensor& key_value, const Tensor& frontiers, const Tensor& q_norm,
                         const Tensor& k_norm, const Tensor& q_scale, float eps, Tensor& q_out, Tensor& k_out,
                         cudaStream_t stream);

/// The positions a reader attends at committed length a = frontiers[b] (Tencent's normalization): every position
/// below a when a <= 2048; else the target's selected positions below a - 512 (its blocks `selected` I32 [512, B]
/// expanded to their 4 positions in ascending order, counts[b] blocks, -1: every complete block), the first 1536 of
/// them, then the window [a - 512, a). positions I32 [2048, B], lengths I32 [B].
void dspine2_qsa_positions(const Tensor& selected, const Tensor& counts, const Tensor& frontiers, Tensor& positions,
                           Tensor& lengths, cudaStream_t stream);

// One target attention layer's paged K/V and the lanes' block-table rows: page-major planes [row, 64, 2, pages] of
// any storage but the vector-quantized ones (bf16, bf16p, int8, fp8, nvfp4, k8v4; dspine2_qsa_attention decodes them).
struct DSpine2TargetKV {
    PagedKVLayerView kv;
    Tensor block_tables;        // I32 [pages per row, rows]
    Tensor table_rows;          // I32 [B]
};

/// The reader's attention of query head h (kv head h / 8) over the target's keys at `positions` (score q.k / 16,
/// FP32 softmax), the block's causal keys (rows 0..s) and the sink logit sink[h], merged by log-sum-exp:
///   o = (sum_kv exp(l - L) v), L = logsumexp(l_kv, sink), ao = bf16(o sigmoid(gate)),
///   stats[h] = sigmoid(sink - l_kv), stats[16 + h] = 2 sigmoid(0.2 l_kv) - 1 (l_kv the log-sum-exp of the keys).
/// q BF16 [256, 16, 7B], k/v of the block BF16 [256, 2, 7B] (v = key_value rows [512, 1024)), ao BF16 [4096, 7B],
/// stats FP32 [32, 7B]. `scratch` is dspine2_qsa_attention_scratch_bytes(B).
[[nodiscard]] std::size_t dspine2_qsa_attention_scratch_bytes(std::int32_t lanes);
void dspine2_qsa_attention(const Tensor& q, const Tensor& block_k, const Tensor& key_value, const Tensor& query,
                           const DSpine2TargetKV& target, const Tensor& positions, const Tensor& lengths,
                           const Tensor& sink, void* scratch, Tensor& ao, Tensor& stats, cudaStream_t stream);

/// The GDN reader's causal conv4 over the three boundary rows and the block: for channel c of `heads` x 128,
///   y[s] = silu(sum_{j=0..3} w[c, j] x[s - 3 + j]), x[t < 0] the boundary rows (valid[t] or zero),
/// then (l2) y / sqrt(sum_head y^2 + 1e-6) over each head's 128 channels. `proj` BF16 [P, 10B] is a projection over
/// the block's columns (0 .. 7B) then the boundary's (7B + b 3 + t); the channels are its rows [row, row + C);
/// weight BF16 [C, 4]; out FP32 [C, 7B].
void dspine2_gdn_conv(const Tensor& proj, std::int32_t row, std::int32_t channels, const Tensor& valid,
                      const Tensor& weight, bool l2, Tensor& out, cudaStream_t stream);

// A target GDN layer's recurrent states: FP32, or FP16 under --fast-path fp16-gdn-state, [128 (k), 128 (v), 32
// (heads)] a slot (k fastest), slot s at base + s * slot_stride elements.
struct DSpine2TargetState {
    const void* base          = nullptr;
    bool fp16                 = false;
    std::int64_t slot_stride  = 0;
    Tensor slots;             // I32 [B]
};

/// The GDN reader (heads 32, dims 128, scale 1/sqrt(128); value head h reads key head h / 2):
/// (S decodes to FP32 exactly from either state format, then rounds to BF16 as Tencent's reader casts it)
///   readonly: o = (bf16(q) . bf16(S)) scale;
///   inblock (WY): g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), G = cumsum(g) over the block,
///     L[i, j<i] = (k_i . k_j) beta_i exp(G_i - G_j), delta = (I + L)^-1 ((v - (bf16(k) . bf16(S)) e^G) beta),
///     o_i = (bf16(q_i) . bf16(S)) scale e^G_i + sum_{j<=i} (q_i . k_j) scale e^(G_i - G_j) delta_j;
/// then out = bf16(rms(o) norm sigmoid(z)) (eps 1e-6). q, k FP32 [16 128, 7B]; v FP32 [32 128, 7B]; z (4096 rows),
/// a and b (32 rows each, inblock) are rows `z_row`, `a_row`, `b_row` of `gates` (BF16 [P, >= 7B]); out BF16
/// [4096, 7B]. k, v, a_log and dt_bias are null (and a_row, b_row -1) for readonly.
void dspine2_gdn_read(const Tensor& q, const Tensor* k, const Tensor* v, const Tensor& gates, std::int32_t z_row,
                      std::int32_t a_row, std::int32_t b_row, const Tensor* a_log, const Tensor* dt_bias,
                      const DSpine2TargetState& state, const Tensor& norm, Tensor& out, cudaStream_t stream);

/// The CLSM gate's latent: lat = bf16(silu(h_down + stats . s_down^T + bias)) (h_down: rows [h_row, h_row + 128) of
/// `gates` BF16 [P, >= 7B]; stats FP32 [32, 7B]; s_down FP32 [128, 32]; bias FP32 [128]); lat BF16 [128, 7B].
void dspine2_clsm_latent(const Tensor& gates, std::int32_t h_row, const Tensor& stats, const Tensor& s_down,
                         const Tensor& bias, Tensor& lat, cudaStream_t stream);
/// ao = bf16(ao + bf16(go (base_scale + 0.5 tanh(dyn)))) in place (base_scale FP32 [H]).
void dspine2_clsm_apply(const Tensor& go, const Tensor& dyn, const Tensor& base_scale, Tensor& ao, cudaStream_t stream);

/// out = bf16(gate silu ... ): out[d, n] = bf16(silu(x[d, n]) x[D + d, n]) over x [2 D, N].
void dspine2_silu_mul_halves(const Tensor& x, Tensor& out, cudaStream_t stream);

/// out = bf16(rms(x[:, map(j)]) * w) for the block rows s < 6: column j = b * 6 + s reads x column b * 7 + s.
void dspine2_norm_senders(const Tensor& x, const Tensor& weight, float eps, Tensor& out, cudaStream_t stream);

/// The bridge's dynamic candidates: per sender column, the two highest router logits (lower cluster first on a tie),
/// their 2 x 256 cluster token ids where novel (else -1). logits BF16 [1024, N], ids/novel I32 [1024, 256],
/// out I32 [512, N].
void dspine2_bridge_clusters(const Tensor& router_logits, const Tensor& cluster_ids, const Tensor& cluster_novel,
                             Tensor& dynamic_ids, cudaStream_t stream);

/// out[i, n] = rows[ids[i, n]] . x[:, n] in FP32 (ids -1: -inf), rows decoded as DSpine2TableRows; lane l of a row's
/// warp sums chunks l + 32 j of 8 in order, then the xor butterfly. ids I32 [M, N] at column stride `ids_stride`
/// (elements, >= M), x BF16 [H, N] (16-byte aligned); out FP32 [M, N] at column stride `out_stride`.
void dspine2_row_dots(const DSpine2TableRows& rows, const Tensor& ids, std::int32_t m, std::int64_t ids_stride,
                      const Tensor& x, Tensor& out, std::int64_t out_stride, cudaStream_t stream);

/// The bridge's prediction law: over the core logits (BF16 [8192, N]) and the dynamic logits (FP32 [512, N], -inf
/// excluded) scaled by beta = 0.5 + 11.5 sigmoid(raw_inv_temp[hop]), softmax over all 8704; p_core BF16
/// [8192, N], p_dynamic BF16 [512, N].
void dspine2_bridge_softmax(const Tensor& core_logits, const Tensor& dynamic_logits, const Tensor& raw_inv_temp,
                            std::int32_t hop, Tensor& p_core, Tensor& p_dynamic, cudaStream_t stream);

/// e_in [H, 7, B]: row 0 the anchor's embedding e (BF16 [H, B]), row s >= 1 = bf16(core[:, b 6 + s - 1] +
/// sum_i p_dynamic[i] embed[ids[i]]) (core = bf16(p_core . E_core), BF16 [H, 6B]); embed rows as DSpine2TableRows. The FP32
/// sum runs in a fixed order (32 partial sums of 16 rows, added in order) in `scratch` (dspine2_bridge_embed_scratch_bytes).
[[nodiscard]] std::size_t dspine2_bridge_embed_scratch_bytes(std::int32_t lanes);
void dspine2_bridge_embed(const Tensor& embedded, const Tensor& core, const Tensor& p_dynamic, const Tensor& dynamic_ids,
                          const DSpine2TableRows& embed, void* scratch, Tensor& e_in, cudaStream_t stream);

/// The bridge's spine over each lane's 7 rows (8 heads of 64, ALiBi slopes -0.25 2^(h/7), causal, scale 1/8):
/// with en_all = [k | v | adj | gate_e | steer_e] (BF16 [2560, 7B]) and hn_all = [q | gate_q | ctx] (BF16 [1536, 7B]),
///   agg = softmax(q.k / 8 + alibi) v, g = sigmoid(gate_q + gate_e + gate_bias[hop]), msg = g (agg + adj),
///   u = (hop > 0 ? sigmoid(rec_bias[hop - 1]) u : 0) + msg (FP32 [512, 7B], updated in place),
///   u_mod = bf16(u (1 + tanh(ctx))) (BF16 [512, 7B]), steer_in = [steer_e ; bf16(u)] (BF16 [1024, 7B]).
void dspine2_spine(const Tensor& en_all, const Tensor& hn_all, const Tensor& gate_biases, const Tensor& rec_biases,
                   std::int32_t hop, Tensor& u, Tensor& u_mod, Tensor& steer_in, cudaStream_t stream);

/// The bridge's write: h = bf16(h + sqrt(max(mean(h^2), 1e-30)) write_scales[hop] wproj), h = bf16(h + ctx[:, b]),
/// hn = bf16(rms(h) norm). h in place BF16 [H, 7B]; wproj BF16 [H, 7B]; ctx BF16 [H, B] at column stride `ctx_stride`.
void dspine2_bridge_write(const Tensor& wproj, const Tensor& write_scales, std::int32_t hop, const Tensor& ctx,
                          std::int64_t ctx_stride, const Tensor& norm, float eps, Tensor& h, Tensor& hn,
                          cudaStream_t stream);

/// The `k` highest of `valid` FP32 logits a column ([>= valid, N]), descending, equal values by lower row: ids I32
/// [k, N]. k is 64 or 128; `scratch` is dspine2_topk_scratch_bytes(valid, N, k).
[[nodiscard]] std::size_t dspine2_topk_scratch_bytes(std::int32_t valid, std::int32_t columns, std::int32_t k);
void dspine2_topk(const Tensor& logits, std::int32_t valid, std::int32_t k, void* scratch, Tensor& ids,
                  cudaStream_t stream);
/// The same over each column's listed rows (screened_head_candidates): rows I32 [cap, N] with their logits FP32
/// [cap, N], the first counts[n] live (k <= counts[n] <= cap <= 256): the k live rows of highest logit, descending,
/// equal logits by lower row (ids I32 [k, N]).
void dspine2_topk_listed(const Tensor& rows, const Tensor& logits, const Tensor& counts, std::int32_t k, Tensor& ids,
                         cudaStream_t stream);

/// The ids of a row_dots call over rows gathered first (a head read through a gather: bf16_p12 or GGUF blocks):
/// for columns n < N and i < M, gather[n M + i] = max(ids[n ids_stride + i], 0) (I32 [M N]: every id a token, so the
/// gather reads only rows of the table) and local[n M + i] = ids[n ids_stride + i] >= 0 ? n M + i : -1 (I32 [M N]: the
/// gathered row, or -1 for a row_dots of -inf).
void dspine2_gather_ids(const Tensor& ids, std::int32_t m, std::int64_t ids_stride, std::int32_t columns,
                        Tensor& gather, Tensor& local, cudaStream_t stream);

/// Rows of a table by token id: out[:, n] = bf16(rows[ids[n]]) (BF16 [H, N]).
void dspine2_gather_rows(const DSpine2TableRows& rows, const Tensor& ids, Tensor& out, cudaStream_t stream);

/// The tail corrector's step-s inputs of each lane: innov = [bf16(rms(bf16(e - e_in[:, b 7 + s])) innov_norm) ;
/// bf16(rms(bf16(u[:, b 7 + s])) spine_norm)] (BF16 [2560, B]) and gu_in rows [H, 3 H) = [bf16(rms(e) embed_norm) ;
/// bf16(rms(w) lm_norm)] (gu_in BF16 [3 H, B]). e and w are the embedding's and the head's rows of token tokens[b]
/// (I32 [B], valid ids), or (`*_by_lane`) row b of a table of the lanes' rows gathered beforehand.
struct DSpine2TailRows {
    DSpine2TableRows embed, head;
    bool embed_by_lane = false, head_by_lane = false;
};
void dspine2_tail_input(const DSpine2TailRows& rows, const Tensor& tokens, const Tensor& e_in, const Tensor& u,
                        std::int32_t step, const Tensor& innov_norm, const Tensor& spine_norm,
                        const Tensor& embed_norm, const Tensor& lm_norm, float eps, Tensor& innov, Tensor& gu_in,
                        cudaStream_t stream);

/// m = bf16(x[:, b 7 + s] + delta[:, b]) (BF16 [H, B]) and out rows [0, H) = bf16(rms(m) norm) (out column stride
/// `out_stride`). x BF16 [H, 7B] (step-indexed, `x_step` >= 0) or [H, B] (x_step < 0).
void dspine2_add_norm(const Tensor& x, std::int32_t x_step, const Tensor& delta, const Tensor& norm, float eps,
                      Tensor& m, Tensor& out, std::int64_t out_stride, cudaStream_t stream);

/// The tail's causal prefix attention at step s (16 heads of 128, ALiBi slopes -0.25 2^(h/15), scale 1/sqrt(128)):
/// q/k/v = qkv rows [0, H), [H, 2H), [2H, 3H) (BF16 [3H, B]); k and v enter `cache` (FP32 [2, H, 7, B]) at step s;
/// ao = bf16(s == 0 ? v : softmax(q.k_j / sqrt(128) + alibi(s - j)) v_j over j <= s) (BF16 [H, B]).
void dspine2_tail_attention(const Tensor& qkv, std::int32_t step, Tensor& cache, Tensor& ao, cudaStream_t stream);

/// The step's pick: x = bf16(m + pfx) is formed by the caller; `scores` FP32 [K, B] (K 64 or 128: the K candidates'
/// head rows . x, `candidates` I32 [K, 7B] column b 7 + s). The step's 16 best (descending, the lower candidate index
/// on ties; a NaN score counts as -inf) become the recorded
/// candidates; a greedy row (temperature <= 0) drafts the best, a sampled row draws from q = its filtered
/// softmax(score / T) over the 16 (top_k, top_p, min_p; Gumbel-max rows coupled to the target's noise at the drafted
/// position) with seed and sub-key (frontier + s, kSamplePurposeDSpine2Proposal, s). Writes drafts I32 [K_out, B] at
/// row s, out_candidates I32 [16, K_out, B], q FP32 [16, K_out, B], confidence FP32 [K_out, B] (q_1 = softmax(score) at
/// T 1 over the 16: of the drafted token for a greedy or Gumbel-max row, sum_r q(r) q_1(r) for every other sampled row, which
/// reads the earlier steps' draws and not this one's) and current I32 [B] (the drafted token, the next step's input). With
/// `lattice` (FP32 [16, K_out, B]) it also keeps the 16 recorded candidates' scores, descending (the ranking a tree's
/// side leaves take: candidate_chain_tree's scores).
void dspine2_pick(const Tensor& scores, const Tensor& candidates, std::int32_t step, std::int32_t drafts_out,
                  const SamplingConfig* configs, const Tensor& frontiers, Tensor& drafts, Tensor& out_candidates,
                  Tensor& q, Tensor* confidence, Tensor& current, cudaStream_t stream, Tensor* lattice = nullptr);

/// A projection and the elementwise step after it, in the projection's launch. With y = bf16(W x) (ops::linear under
/// A16Only), row r of column n:
///   Silu:   out[d, n, g] = bf16(silu(y[g D + d, n])) over `groups` groups of D rows (dspine2_silu_regroup);
///   Add:    out = bf16(a + y) (dspine2_add);
///   Clsm:   out = bf16(out + bf16(a (base_scale + 0.5 tanh(y)))) in place (dspine2_clsm_apply, a its gated values);
///   SwiGlu: out[d, n] = bf16(silu(y[d, n]) y[D + d, n]) over W's 2 D rows (dspine2_silu_mul_halves).
/// Bit for bit ops::linear followed by that Op, but for NVFP4 [4096, 6144] at one column: its schedule adds a row's
/// products in another order, so a projected value next to a tie of its BF16 rounding may round to the other side.
/// dspine2_linear_fused says whether a weight, width and finish have a fused route (the drafter's Q8 and NVFP4 shapes
/// at one to eight lanes; weights' data is not read); dspine2_linear throws without one. x BF16 [K, N], 16-byte
/// aligned; out must not alias x or a. No workspace.
struct DSpine2Finish {
    enum class Kind : std::uint8_t { Silu, Add, Clsm, SwiGlu };
    Kind kind;
    const Tensor* a          = nullptr; // Add: the addend; Clsm: the gated values (BF16, the projection's shape)
    const Tensor* base_scale = nullptr; // Clsm: FP32 [rows]
    std::int32_t groups      = 1;       // Silu
};
[[nodiscard]] bool dspine2_linear_fused(const Weight& w, std::int32_t columns, DSpine2Finish::Kind kind) noexcept;
void dspine2_linear(const Tensor& x, const Weight& w, const DSpine2Finish& finish, Tensor& out, cudaStream_t stream);

/// x = bf16(a + b) elementwise (same-shaped BF16).
void dspine2_add(const Tensor& a, const Tensor& b, Tensor& x, cudaStream_t stream);

/// Transposes a BF16 [R, C] matrix (C fastest) to [C, R] (one-time table preparation).
void dspine2_transpose(const Tensor& in, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
