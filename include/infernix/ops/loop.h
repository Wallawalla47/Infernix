#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::ops {

/**
 * Recurrent-depth loop Ops: a loop adapter's workspace entry, its cross-pass mixers and
 * LoopCD-Hidden (docs/looped-qwen.md). The adapter's per-pass low-rank updates of the core's
 * projections are LoRA sites (include/infernix/ops/lora.h).
 *
 * Shapes follow the Tensor convention (ne[0] fastest). Activations are contiguous BF16 [H, T]
 * (column t is token t). A low-rank down matrix is FP32 [K, R] (row r of the adapter's [R, K] matrix
 * contiguous over its K inputs), an up matrix FP32 [R, N]. A gate row is an FP32 vector; an empty
 * Tensor is a row of zeros.
 *
 * Every oracle evaluates the formula naively in FP64 from the represented inputs (the BF16
 * activations and the FP32 parameters). An FP32 output is compared with that value directly; a BF16
 * output is promoted and compared, its single storage rounding belonging to the Op's criterion.
 * Reduction order and intermediate precision (FP32 at least) are private choices; results are
 * deterministic for a given shape. No input aliases an output unless an Op says so.
 *
 * Column t's values do not depend on the other columns of a call. A call of more than 64 columns
 * sums its low-rank products and rank values in another fixed order than a narrower one, so a
 * caller that needs a column's bytes whatever its call's width runs calls of at most 64 columns.
 */

// A per-channel vector v[i] = base[i] + pass[i] + remaining[i] (FP32 [H] each; pass and remaining
// may be empty), the effective value of one pass's gate.
struct LoopGateRow {
    Tensor base;
    Tensor pass;
    Tensor remaining;
};

// Workspace of loop_entry and loop_mix for T in [first, last] with rank R (a multiple of four up to
// 128).
[[nodiscard]] std::size_t loop_entry_workspace_bytes(std::int32_t rank, std::int32_t first,
                                                     std::int32_t last);
[[nodiscard]] std::size_t loop_mix_workspace_bytes(std::int32_t rank, std::int32_t first,
                                                   std::int32_t last);

/**
 * Workspace entry of a recurrent pass. With a = anchor[:, t], m = previous[:, t] (BF16 [H, T]):
 *
 *   ns    = m * w_s / sqrt(mean(m^2) + 1e-5),   na = a * w_a / sqrt(mean(a^2) + 1e-5)
 *   s_hat = ns * sqrt(mean(a^2) + 1e-6) / sqrt(mean(ns^2) + 1e-6)
 *   delta = up^T (down^T [ns; na])               down FP32 [2H, R], up FP32 [R, H]
 *   out   = a + tanh(gs) * (s_hat - a) + gm * delta
 *
 * w_s, w_a are FP32 [H]; gs and gm are gate rows. `out` is BF16 [H, T] and may not alias anchor or
 * previous.
 */
void loop_entry(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                const Tensor& anchor_norm, const Tensor& down, const Tensor& up,
                const LoopGateRow& state_gate, const LoopGateRow& mix_gate, Tensor& out,
                WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Cross-pass mixer before a core layer of a recurrent pass, in place on x (BF16 [H, T]) with
 * m = previous[:, t]:
 *
 *   u = down^T (m * w / sqrt(mean(m^2) + 1e-5)),   x <- bf16(x + kappa * x + gamma * up^T u)
 *
 * w FP32 [H], down FP32 [H, R], up FP32 [R, H]; kappa and gamma are gate rows. previous may not
 * alias x.
 */
void loop_mix(Tensor& x, const Tensor& previous, const Tensor& norm, const Tensor& down,
              const Tensor& up, const LoopGateRow& kappa, const LoopGateRow& gamma,
              WorkspaceArena& workspace, cudaStream_t stream);

// One cross-pass mixer's down side: its norm weight w FP32 [H] and down matrix FP32 [H, R].
struct LoopMixDown {
    Tensor norm;
    Tensor down;
};
/**
 * The products of several cross-pass mixers that read the same previous pass (one pass's mixers),
 * computed together: with m = previous[:, t] and offset_i = R_0 + ... + R_(i-1),
 *
 *   u[offset_i + r, t] = sum_k down_i[k, r] * m[k, t] * w_i[k] / sqrt(mean(m^2) + 1e-5)
 *
 * u is FP32 [>= sum of R_i, T] contiguous. `stats` is FP32 [>= T] contiguous scratch that holds
 * 1 / sqrt(mean(m^2) + 1e-5) per column until the call completes. Mixer i's rows are the bytes of
 * the u loop_mix computes for it; loop_mix_apply lands each mixer from them.
 */
void loop_mix_project(const Tensor& previous, std::span<const LoopMixDown> mixers, Tensor& u,
                      Tensor& stats, cudaStream_t stream);
/**
 * One cross-pass mixer's update from its rank rows of a loop_mix_project u, in place on x (BF16
 * [H, T] contiguous):
 *
 *   x <- bf16(x + kappa * x + gamma * up^T u[rank_offset .. rank_offset + R, t])
 *
 * up FP32 [R, H]; u FP32 [>= rank_offset + R, T] contiguous. After loop_mix_project, the bytes
 * loop_mix writes.
 */
void loop_mix_apply(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                    const LoopGateRow& kappa, const LoopGateRow& gamma, cudaStream_t stream);

/**
 * LoopCD-Hidden, in place on m (BF16 [H, T]) against reference (BF16 [H, T]):
 *
 *   h = m + omega(t) * (m - reference),   m <- bf16(h * sqrt(mean(m^2) + 1e-6) / sqrt(mean(h^2) + 1e-6))
 *
 * with the RMS match applied when `rms_match`. Column t belongs to lane L(t) = rows[t / row_width]
 * (rows I32, one entry per row of columns); omega(t) = lane_omega[L(t)] (FP32 [lanes]), zero for a
 * lane outside [0, lanes). A column of omega zero is left exactly as it was.
 */
struct LoopLaneOmega {
    Tensor lane_omega;
    Tensor rows;
    std::int32_t row_width = 1;
};
void loop_cd_hidden(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega, bool rms_match,
                    cudaStream_t stream);

// --- The hyper-connection form (looped qwen4_exp adapters) ----------------------------------------
//
// A column of H = G * D values holds G residual streams of D values each (stream g is rows [g D, (g + 1) D)). Every
// RMS is taken over one stream with eps 1e-6, rms_g(v) = sqrt(mean over stream g of v^2 + 1e-6), and every norm
// weight is used as stored (an adapter's (1 + w) is folded in). `delta_rms_match` is the trainer's v4 form: tanh on
// the delta gates and the low-rank delta RMS-matched per stream to its reference; without it the delta enters as the
// G = 1 Ops' does. `mul_ref_rms` takes s_hat = ns * rms_g(a) instead of RMS-matching ns to a.
//
// A v4 delta's per-stream RMS comes from a Gram matrix of its up matrix: FP32 [R, R, G] (ne[2] = stream),
// gram[r, s, g] = sum over i in stream g of up[r, i] * up[s, i] (loop_stream_gram), so that
// mean_g(delta^2) = u^T gram_g u / D. The same column-independence and 64-column rule as above hold.
struct LoopStreamForm {
    std::int32_t streams = 1;
    bool delta_rms_match = false;
    bool mul_ref_rms     = false;
};

// gram (FP32 [R, R, G]) of up (FP32 [R, H]), H a multiple of G.
void loop_stream_gram(const Tensor& up, std::int32_t streams, Tensor& gram, cudaStream_t stream);

[[nodiscard]] std::size_t loop_entry_streams_workspace_bytes(std::int32_t rank, std::int32_t streams,
                                                             std::int32_t first, std::int32_t last);

/**
 * The workspace entry in the hyper-connection form. Per stream g of column t, with a = anchor, m = previous:
 *
 *   ns    = m * w_s / rms_g(m),   na = a * w_a / rms_g(a)
 *   s_hat = ns * rms_g(a) / rms_g(ns)            (mul_ref_rms: ns * rms_g(a))
 *   delta = up^T (down^T [ns; na])               down FP32 [2H, R], up FP32 [R, H]
 *   out   = a + tanh(gs) (s_hat - a) + gm delta                              (delta_rms_match off)
 *   out   = a + tanh(gs) (s_hat - a) + tanh(gm) delta rms_g(a) / rms_g(delta)  (delta_rms_match)
 *
 * `gram` is up's Gram matrix (FP32 [R, R, G]) with delta_rms_match, else may be empty. Other rules as loop_entry.
 */
void loop_entry_streams(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                        const Tensor& anchor_norm, const Tensor& down, const Tensor& up, const Tensor& gram,
                        const LoopGateRow& state_gate, const LoopGateRow& mix_gate, const LoopStreamForm& form,
                        Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * One pass's cross-pass mixers' products in the hyper-connection form: loop_mix_project with each stream normed on
 * its own, u[offset_i + r, t] = sum_k down_i[k, r] m[k, t] w_i[k] / rms_g(k)(m). `stats` is FP32 [>= G T] scratch
 * (1 / rms_g(m) of column t at t G + g) until the call completes.
 */
void loop_mix_streams_project(const Tensor& previous, std::span<const LoopMixDown> mixers, std::int32_t streams,
                              Tensor& u, Tensor& stats, cudaStream_t stream);
/**
 * One mixer's update from its rows of a loop_mix_streams_project u, in place on x (BF16 [H, T]):
 *
 *   x <- bf16(x + kappa x + gamma delta)                                          (delta_rms_match off)
 *   x <- bf16(x + tanh(kappa) x + tanh(gamma) delta rms_g(x) / rms_g(delta))     (delta_rms_match)
 *
 * with delta = up^T u[rank_offset .. rank_offset + R, t] and rms_g(x) of x before the update. `gram` as
 * loop_entry_streams; `scale` is FP32 [>= G T] scratch until the call completes.
 */
void loop_mix_streams_apply(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                            const Tensor& gram, const LoopGateRow& kappa, const LoopGateRow& gamma,
                            const LoopStreamForm& form, Tensor& scale, cudaStream_t stream);

// loop_cd_hidden with the RMS match taken per stream (the trainer's loop_cd_rms_mode "per_stream").
void loop_cd_hidden_streams(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega, bool rms_match,
                            std::int32_t streams, cudaStream_t stream);

} // namespace infernix::ops
