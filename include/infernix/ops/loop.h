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
 * LoopCD-Hidden (docs/looped-qwen.md). The 27B adapter's per-pass low-rank updates of the core's
 * projections are LoRA sites (include/infernix/ops/lora.h); Qwen4Exp's (Flash-Next) are the
 * lowrank_project / lowrank_expand_add pair below, ported from NInfer-all's loop Ops.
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

// The gate a low-rank expansion scales rank value r by: g[r] = scale * (1 + pass[r] + remaining[r]) (pass and
// remaining FP32 [R] or empty: an ungated update is its scale alone).
struct LowRankGate {
    Tensor pass;
    Tensor remaining;
    float scale = 1.0F;
};

// The most down matrices one low-rank product reads, and expansions one expansion launch writes.
inline constexpr std::size_t kLowRankMaximumDowns      = 4;
inline constexpr std::size_t kLowRankMaximumExpansions = 4;

// u[offset_i + r, t] = sum_k A_i[k, r] * x[k, t] for x BF16 [K, T] contiguous and each down matrix A_i FP32 [K, R_i]
// contiguous (one to four, sum of R_i = R <= 128), u FP32 [R, T] contiguous: the matrices' rank rows follow each other
// in u, offset_i = R_0 + ... + R_(i-1). No workspace. (A loop adapter's low-rank update of a projection: Flash-Next.)
void lowrank_project(const Tensor& x, std::span<const Tensor> downs, Tensor& u, cudaStream_t stream);

// One expansion of lowrank_expand_add: its rank rows of u, up matrix and gate, and the destination it adds into.
struct LowRankExpansion {
    std::int32_t rank_offset = 0;
    Tensor up;
    LowRankGate gate;
    Tensor* destination = nullptr;
};

// destination_e[n, t] = bf16(destination_e[n, t] + sum_r B_e[r, n] * g_e[r] * u[offset_e + r, t]) for each of one to
// four expansions: B FP32 [R, N] contiguous (R a multiple of four up to 128, one R for the launch), u FP32
// [>= offset + R, T] contiguous, each destination BF16 [N, T] with contiguous rows in each column and any column stride
// (rows of a wider plane); an FP32 destination (router logits) takes the sum unrounded. The update is added after the
// projection's own rounding, as PEFT adds a LoRA's term to its base layer's output. The destinations share a dtype and
// width and overlap neither each other nor u; updated in place, no workspace.
void lowrank_expand_add(const Tensor& u, std::span<const LowRankExpansion> expansions, cudaStream_t stream);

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

/**
 * The same recurrent-depth steps over a hyper-connection stack (the qwen4_exp loop adapters of
 * Qwen3.8-Flash-Next and Qwen4-35B-A3B, docs/looped-qwen.md): each column t is one token's S
 * streams of H values, BF16 [W, T] contiguous with W = S * H and stream s at rows [s H, (s + 1) H),
 * the layout of the model's residual. Every norm and RMS reads one stream over its H values with
 * eps 1e-6 (rms_s(x) = sqrt(mean over stream s of x^2 + 1e-6)); every vector (norm gains and gate
 * rows) is FP32 [W]; H is a multiple of four. Statistics and low-rank products are FP32, each output
 * rounds to BF16 once. The oracle evaluates in FP64 from the represented inputs.
 *
 * The 64-column rule above holds for these Ops too.
 */

// How the stack entry scales its normed state to the anchor: s_hat = ns * rms_s(a) (ReferenceRms,
// alesha-pro's version 3) or ns * rms_s(a) / rms_s(ns) (RmsMatch).
enum class LoopEntryScale : std::uint8_t { ReferenceRms, RmsMatch };
// How a low-rank delta d enters the value v it updates: g * d with the gate as it is (Raw), or
// tanh(g) * d * rms_s(v) / rms_s(d) per stream (RmsMatch: Looped Qwen4-35B-A3B's delta_rms_match).
enum class LoopDeltaScale : std::uint8_t { Raw, RmsMatch };

struct LoopStackForm {
    std::int32_t streams        = 1;
    LoopEntryScale entry_scale  = LoopEntryScale::RmsMatch;
    LoopDeltaScale delta_scale  = LoopDeltaScale::Raw;
};

// Workspace of loop_stack_entry for T in [first, last] with rank R (a multiple of four up to 128).
[[nodiscard]] std::size_t loop_stack_entry_workspace_bytes(const LoopStackForm& form, std::int32_t width,
                                                           std::int32_t rank, std::int32_t first,
                                                           std::int32_t last);

/**
 * The stack entry of a recurrent pass. With a = anchor[:, t] and m = previous[:, t], per stream s:
 *
 *   ns    = m / rms_s(m) * w_s,   na = a / rms_s(a) * w_a
 *   s_hat = ns * rms_s(a)  (ReferenceRms)   or   ns * rms_s(a) / rms_s(ns)  (RmsMatch)
 *   delta = up^T (down^T [ns; na])          down FP32 [2W, R] over every stream, up FP32 [R, W]
 *   out   = a + tanh(gs) * (s_hat - a) + gm * delta                                (Raw)
 *   out   = a + tanh(gs) * (s_hat - a) + tanh(gm) * delta * rms_s(a) / rms_s(delta) (RmsMatch)
 *
 * w_s, w_a FP32 [W] (the gains the norms multiply by); gs and gm gate rows of W. anchor, previous
 * and out are BF16 [W, T]; out may not alias either input.
 */
void loop_stack_entry(const Tensor& anchor, const Tensor& previous, const LoopStackForm& form,
                      const Tensor& state_norm, const Tensor& anchor_norm, const Tensor& down,
                      const Tensor& up, const LoopGateRow& state_gate, const LoopGateRow& mix_gate,
                      Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * The products of a pass's cross-pass mixers over a stack that all read `previous` (BF16 [W, T]):
 * with m = previous[:, t] and offset_i = R_0 + ... + R_(i-1),
 *
 *   u[offset_i + r, t] = sum_k down_i[k, r] * m[k] * w_i[k] / rms_s(m)     s the stream of k
 *
 * down_i FP32 [W, R_i], w_i FP32 [W]; at most 16 mixers. u FP32 [>= sum of R_i, T] contiguous.
 * `stats` is FP32 [>= S T] scratch that holds the streams' 1 / rms_s(m) until the call completes.
 */
void loop_stack_mix_project(const Tensor& previous, std::int32_t streams,
                            std::span<const LoopMixDown> mixers, Tensor& u, Tensor& stats,
                            cudaStream_t stream);

// Workspace of loop_stack_mix_apply for T in [first, last] (the FP32 delta of every row).
[[nodiscard]] std::size_t loop_stack_mix_apply_workspace_bytes(const LoopStackForm& form, std::int32_t width,
                                                               std::int32_t first, std::int32_t last);

/**
 * One stack mixer's update from its rank rows of a loop_stack_mix_project u, in place on x (BF16
 * [W, T]) with d = up^T u[rank_offset .. rank_offset + R, t] (up FP32 [R, W]):
 *
 *   x <- bf16(x + kappa * x + gamma * d)                                             (Raw)
 *   x <- bf16(x + tanh(kappa) * x + tanh(gamma) * d * rms_s(x) / rms_s(d))           (RmsMatch)
 */
void loop_stack_mix_apply(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                          const LoopGateRow& kappa, const LoopGateRow& gamma, const LoopStackForm& form,
                          WorkspaceArena& workspace, cudaStream_t stream);

/**
 * LoopCD-Hidden over a stack, in place on m (BF16 [W, T]) against reference (BF16 [W, T]):
 *
 *   h = m + omega(t) * (m - reference),   m <- bf16(h * rms_g(m) / rms_g(h))  (with `rms_match`)
 *
 * where g is the whole column (`groups` 1, alesha-pro's version 3) or each stream (`groups` S,
 * Looped Qwen4-35B-A3B), each of W / groups rows. omega(t) as loop_cd_hidden reads it; a column of
 * omega zero is left exactly as it was.
 */
void loop_stack_cd_hidden(Tensor& m, const Tensor& reference, std::int32_t groups,
                          const LoopLaneOmega& omega, bool rms_match, cudaStream_t stream);

} // namespace infernix::ops
