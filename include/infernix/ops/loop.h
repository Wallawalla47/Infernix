#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::ops {

/**
 * Recurrent-depth loop Ops: a loop adapter's low-rank products, its workspace entry and
 * cross-pass mixer (over one residual or a hyper-connection stack), LoopCD-Hidden and
 * LoopCD-Logits (docs/looped-qwen.md, docs/inkling2.md).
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
 */

// The gate a low-rank expansion scales rank r by: g[r] = scale * (1 + pass[r] + remaining[r]).
struct LowRankGate {
    Tensor pass;
    Tensor remaining;
    float scale = 1.0F;
};

// The most down matrices one low-rank product reads.
inline constexpr std::size_t kLowRankMaximumDowns = 4;

// u[offset_i + r, t] = sum_k A_i[k, r] * x[k, t] for x BF16 [K, T] contiguous and each down matrix
// A_i FP32 [K, R_i] contiguous (one to four, sum of R_i = R <= 128), u FP32 [R, T] contiguous: the
// matrices' rank rows follow each other in u, offset_i = R_0 + ... + R_(i-1). No workspace. Column
// t's values do not depend on the other columns of the call; a call of more than 64 columns sums in
// another fixed order than a narrower one.
void lowrank_project(const Tensor& x, std::span<const Tensor> downs, Tensor& u,
                     cudaStream_t stream);

// destination[n, t] = bf16(destination[n, t] + sum_r B[r, n] * g[r] * u[rank_offset + r, t]) for
// B FP32 [R, N] contiguous (R a multiple of four up to 128), u FP32 [>= rank_offset + R, T]
// contiguous, destination BF16 [N, T] with contiguous rows in each column and any column stride
// (rows of a wider plane); g from `gate` (pass and remaining FP32 [R] or empty). An FP32
// destination (a tensor-parallel rank's residual partial) takes the sum unrounded. Several
// expansions may read one u, each its own rank rows. The destination is updated in place; no
// workspace. Column t's values do not depend on the other columns of the call; a call of more than
// 64 columns sums the rank values in another fixed order than a narrower one, and so do
// loop_entry, loop_mix, loop_mix_apply and lowrank_gdn_gating.
void lowrank_expand_add(const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                        const LowRankGate& gate, Tensor& destination, cudaStream_t stream);

// One expansion of lowrank_expand_add_many: its rank rows of u, up matrix and gate, and the
// destination it adds into.
struct LowRankExpansion {
    std::int32_t rank_offset = 0;
    Tensor up;
    LowRankGate gate;
    Tensor* destination = nullptr;
};
// The most expansions one lowrank_expand_add_many call takes.
inline constexpr std::size_t kLowRankMaximumExpansions = 4;
// lowrank_expand_add for one to four expansions of one u in one launch: each destination receives
// the bytes its own lowrank_expand_add call writes. The up matrices share one rank R; the
// destinations share one dtype (BF16 or FP32) and do not overlap each other or u.
void lowrank_expand_add_many(const Tensor& u, std::span<const LowRankExpansion> expansions,
                             cudaStream_t stream);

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

// A Gated DeltaNet control's low-rank update for lowrank_gdn_gating: its rank rows of u, up matrix
// FP32 [R, H] and gate; an empty `up` leaves the control as it is.
struct LowRankControl {
    std::int32_t rank_offset = 0;
    Tensor up;
    LowRankGate gate;
};
/**
 * Gated DeltaNet gates from the a and b controls with a loop visit's low-rank updates of them, the
 * bytes of lowrank_expand_add into a and into b followed by gdn_gating:
 *
 *   a'[h, t] = bf16(a[h, t] + sum_r Ua[r, h] * ga[r] * u[oa + r, t]),   b' likewise
 *   g[h, t]  = -exp(A_log[h]) * softplus(a'[h, t] + dt_bias[h]),        beta[h, t] = sigmoid(b'[h, t])
 *
 * a and b are BF16 [H, T] with contiguous rows in each column and any column stride (the a and b
 * rows of one plane); they are read, not written. u is FP32 [>= offset + R, T] contiguous for each
 * update; A_log and dt_bias FP32 [H]; g and beta contiguous FP32 [H, T]. The oracle evaluates the
 * formula naively in FP64 with a' and b' rounded once to BF16.
 */
void lowrank_gdn_gating(const Tensor& a, const Tensor& b, const Tensor& u,
                        const LowRankControl& a_update, const LowRankControl& b_update,
                        const Tensor& A_log, const Tensor& dt_bias, Tensor& g, Tensor& beta,
                        cudaStream_t stream);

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
 * The same recurrent-depth steps over a hyper-connection stack (Qwen3.8-Flash-Next's loop adapter,
 * docs/looped-qwen.md): each column t is one token's S streams of H values, FP32 [W, T] contiguous
 * with W = S * H and stream s at rows [s H, (s + 1) H). Every norm and RMS reads one stream over
 * its H values with eps 1e-6 (rms(x) = sqrt(mean(x^2) + 1e-6)), the outputs are FP32 and every
 * vector (norm weights and gate rows) is FP32 [W]. The oracle evaluates in FP64 from the FP32
 * inputs; the outputs are compared as FP32 sums.
 */

// How the stack entry scales its normed state to the anchor: s_hat = ns * rms(a) (ReferenceRms,
// the anchor's RMS times the unit-RMS state) or ns * rms(a) / rms(ns) (RmsMatch).
enum class LoopEntryScale { ReferenceRms, RmsMatch };

// Workspace of loop_stack_entry for T in [first, last] with S streams and rank R.
[[nodiscard]] std::size_t loop_stack_entry_workspace_bytes(std::int32_t streams,
                                                           std::int32_t rank, std::int32_t first,
                                                           std::int32_t last);

/**
 * The stack entry of a recurrent pass. With a = anchor[:, t] and m = previous[:, t], per stream:
 *
 *   ns    = m / rms(m) * w_s,   na = a / rms(a) * w_a
 *   s_hat = ns * rms(a)  (ReferenceRms)   or   ns * rms(a) / rms(ns)  (RmsMatch)
 *   delta = up^T (down^T [ns; na])         down FP32 [2W, R] over all streams, up FP32 [R, W]
 *   out   = a + tanh(gs) * (s_hat - a) + gm * delta
 *
 * w_s, w_a FP32 [W]; gs and gm gate rows of W. anchor, previous and out are FP32 [W, T]; out may
 * not alias either input. R is a multiple of four up to 128.
 */
void loop_stack_entry(const Tensor& anchor, const Tensor& previous, std::int32_t streams,
                      const Tensor& state_norm, const Tensor& anchor_norm, const Tensor& down,
                      const Tensor& up, const LoopGateRow& state_gate, const LoopGateRow& mix_gate,
                      LoopEntryScale scale, Tensor& out, WorkspaceArena& workspace,
                      cudaStream_t stream);

/**
 * The products of a pass's cross-pass mixers over a stack that all read `previous` (FP32 [W, T]):
 * with m = previous[:, t] and offset_i = R_0 + ... + R_(i-1),
 *
 *   u[offset_i + r, t] = sum_k down_i[k, r] * m[k] * w_i[k] / rms_s(m)     s the stream of k
 *
 * down_i FP32 [W, R_i], w_i FP32 [W]; u FP32 [>= sum of R_i, T] contiguous. `stats` is FP32
 * [>= S T] scratch that holds the streams' 1 / rms(m) until the call completes.
 */
void loop_stack_mix_project(const Tensor& previous, std::int32_t streams,
                            std::span<const LoopMixDown> mixers, Tensor& u, Tensor& stats,
                            cudaStream_t stream);

// One stack mixer's update from its rank rows of a loop_stack_mix_project u, in place on x (FP32
// [W, T]): x <- x + kappa * x + gamma * up^T u[rank_offset .. rank_offset + R, t].
void loop_stack_mix_apply(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                          const LoopGateRow& kappa, const LoopGateRow& gamma, cudaStream_t stream);

/**
 * LoopCD-Hidden over a stack, in place on m (FP32 [W, T]) against reference (FP32 [W, T]):
 *
 *   h = m + omega(t) * (m - reference),   m <- h * rms_g(m) / rms_g(h)  (with `rms_match`)
 *
 * where g is the whole column (`groups` 1) or each stream (`groups` S, each of W / S rows).
 * omega(t) as loop_cd_hidden reads it; a column of omega zero is left exactly as it was.
 */
void loop_stack_cd_hidden(Tensor& m, const Tensor& reference, std::int32_t groups,
                          const LoopLaneOmega& omega, bool rms_match, cudaStream_t stream);

// The workspace of loop_cd_logits for a call of T columns.
[[nodiscard]] std::size_t loop_cd_logits_workspace_bytes(std::int32_t columns);

/**
 * LoopCD-Logits (arXiv:2610.02185, Eq. 3 and 4), in place on z (BF16 [V, T], column t one token's
 * logits) against reference (BF16 [V, T], the same token's logits from the reference pass's state):
 *
 *   w(t)    = omega(t)                                   fixed
 *   w(t)    = omega(t) * (1 - (p1(t) - p2(t)))           adaptive
 *   z[v, t] <- bf16(z[v, t] + w(t) * (z[v, t] - reference[v, t]))
 *
 * p1 >= p2 are the two largest probabilities of softmax(z[0 .. domain, t]): its two largest
 * entries, a tie counted twice. omega(t) is LoopLaneOmega's weight of column t. Every one of the V
 * rows is updated; `domain` (1 .. V) bounds only the distribution the margin reads. A column of
 * weight zero is left exactly as it was. The oracle computes w(t) in FP64 from the represented
 * logits and promotes the BF16 output; that one storage rounding is the criterion. `workspace`
 * holds loop_cd_logits_workspace_bytes(T) for the adaptive form (the fixed form takes none).
 */
void loop_cd_logits(Tensor& z, const Tensor& reference, const LoopLaneOmega& omega, bool adaptive,
                    std::int32_t domain, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * The input of a head calibrated on a model's last-layer residual r, from its final-normed hidden
 * x = rmsnorm(r, from_weight) (docs/looped-qwen.md): with g = unit_offset ? 1 + w : w,
 *
 *   out[d, t] = bf16(x[d, t] * g_to[d] / g_from[d])
 *
 * which is rmsnorm(r, to_weight) of the same r up to x's storage rounding (both norms share r's
 * scale). x and out are contiguous BF16 [D, T]; out may be x. from_weight and to_weight are
 * contiguous BF16 or FP32 [D]. A channel whose from-gain is zero carries no value of r and writes
 * zero.
 */
void norm_reweight(const Tensor& x, const Tensor& from_weight, const Tensor& to_weight,
                   bool unit_offset, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
