#pragma once

// The FP64 oracle of the gated delta rule and its product form (docs/maintainer/mistral5_nano-design.md §9.1-9.2).
// Per token and value head the state S [value_dim][key_dim] decays once by alpha = exp(g), then takes `steps` delta
// steps j = 0 .. steps - 1 with keys k_j, values v_j and gates beta_j:
//   S = S + beta_j * (v_j - S k_j) k_j^T
// (the decay folded into step 0: S = alpha S + beta_0 (v_0 - alpha S k_0) k_0^T), and is read out with the query:
// out = scale * S q. Keys and queries are L2-normalised first when asked
// (x * 1 / sqrt(sum x^2 + 1e-6), as the reference's `_normalize`). One step with key_dim == value_dim is the gated delta
// rule (Qwen's GDN); three steps with key_dim 128 and value_dim 64 are Mistral 5's gated delta product (the reference's
// per-token recurrence, tests/models/nemotron_shortcut/test_gdp_kernels.py `_step` in the fork).

#include "ops/host_parallel.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::test::gdn_ref {

struct Inputs {
    std::int64_t key_dim     = 0;
    std::int64_t value_dim   = 0;
    std::int64_t steps       = 1; // delta steps a token (the product's Householder factors)
    std::int64_t qk_heads    = 0;
    std::int64_t value_heads = 0;
    std::int64_t tokens      = 0;

    // q/k/v contain the exact FP32 values represented by their public BF16 tensors.
    // g/beta/state contain the exact public FP32 values.
    std::vector<float> q;     // [tokens][qk_heads][key_dim]
    std::vector<float> k;     // [tokens][steps][qk_heads][key_dim]
    std::vector<float> v;     // [tokens][steps][value_heads][value_dim]
    std::vector<float> g;     // [tokens][value_heads]: the log decay
    std::vector<float> beta;  // [tokens][steps][value_heads]
    std::vector<float> state; // [value_heads][value_dim][key_dim]
};

struct Result {
    std::vector<double> out;         // [tokens][value_heads][value_dim]
    std::vector<double> final_state; // [value_heads][value_dim][key_dim]
    // When requested, token t occupies the contiguous state slot t (after all its steps).
    std::vector<double> snapshots;
};

inline std::int64_t qk_head(std::int64_t value_head, std::int64_t qk_heads,
                            std::int64_t value_heads) {
    return value_head / (value_heads / qk_heads);
}

inline Result evaluate(const Inputs& in, double scale, bool normalize_qk,
                       bool record_snapshots = false) {
    const std::int64_t K    = in.key_dim;
    const std::int64_t V    = in.value_dim;
    const std::int64_t J    = in.steps;
    const std::int64_t H_qk = in.qk_heads;
    const std::int64_t H_v  = in.value_heads;
    const std::int64_t T    = in.tokens;
    if (K <= 0 || V <= 0 || J <= 0 || H_qk <= 0 || H_v < H_qk || H_v % H_qk != 0 || T <= 0) {
        throw std::invalid_argument("gdn_ref: invalid geometry");
    }

    const std::size_t q_size     = static_cast<std::size_t>(K * H_qk * T);
    const std::size_t k_size     = static_cast<std::size_t>(K * H_qk * J * T);
    const std::size_t value_size = static_cast<std::size_t>(V * H_v * J * T);
    const std::size_t out_size   = static_cast<std::size_t>(V * H_v * T);
    const std::size_t state_size = static_cast<std::size_t>(V * K * H_v);
    if (in.q.size() != q_size || in.k.size() != k_size || in.v.size() != value_size ||
        in.g.size() != static_cast<std::size_t>(H_v * T) ||
        in.beta.size() != static_cast<std::size_t>(H_v * J * T) || in.state.size() != state_size) {
        throw std::invalid_argument("gdn_ref: input size does not match geometry");
    }

    // These are logical Q/K values, not a model of any production staging tensor.
    constexpr double kNormEps = 1.0e-6;
    const auto logical = [&](const std::vector<float>& x, std::size_t vectors) {
        std::vector<double> out(x.size());
        for (std::size_t n = 0; n < vectors; ++n) {
            const std::size_t base = n * static_cast<std::size_t>(K);
            double sumsq           = 0.0;
            for (std::int64_t d = 0; d < K; ++d) {
                const double value = static_cast<double>(x[base + static_cast<std::size_t>(d)]);
                out[base + static_cast<std::size_t>(d)] = value;
                sumsq += value * value;
            }
            if (normalize_qk) {
                const double inv = 1.0 / std::sqrt(sumsq + kNormEps);
                for (std::int64_t d = 0; d < K; ++d) { out[base + static_cast<std::size_t>(d)] *= inv; }
            }
        }
        return out;
    };
    const std::vector<double> q_logical = logical(in.q, static_cast<std::size_t>(T * H_qk));
    const std::vector<double> k_logical = logical(in.k, static_cast<std::size_t>(T * J * H_qk));

    Result result;
    result.out.resize(out_size);
    result.final_state.resize(state_size);
    if (record_snapshots) { result.snapshots.resize(state_size * static_cast<std::size_t>(T)); }

    // Value heads are independent recurrences writing disjoint outputs, so they spread over the
    // host threads; each head's arithmetic (and so every result) is unchanged.
    const std::int64_t head_state = V * K;
    parallel_ranges(H_v, host_thread_count(), [&](std::int64_t first_head, std::int64_t last_head) {
        std::vector<double> state(static_cast<std::size_t>(head_state));
        std::vector<double> delta(static_cast<std::size_t>(V));
        for (std::int64_t h = first_head; h < last_head; ++h) {
            const std::size_t state_base = static_cast<std::size_t>(h * head_state);
            for (std::int64_t i = 0; i < head_state; ++i) {
                state[static_cast<std::size_t>(i)] =
                    static_cast<double>(in.state[state_base + static_cast<std::size_t>(i)]);
            }

            const std::int64_t qh = qk_head(h, H_qk, H_v);
            for (std::int64_t t = 0; t < T; ++t) {
                const std::size_t gb = static_cast<std::size_t>(t * H_v + h);
                const double alpha  = std::exp(static_cast<double>(in.g[gb]));
                for (std::int64_t j = 0; j < J; ++j) {
                    // Step 0 carries the decay; the later steps see the decayed state (their alpha is 1, exactly).
                    const double step_alpha  = j == 0 ? alpha : 1.0;
                    const std::size_t k_base = static_cast<std::size_t>(((t * J + j) * H_qk + qh) * K);
                    const std::size_t v_base = static_cast<std::size_t>(((t * J + j) * H_v + h) * V);
                    const double beta =
                        static_cast<double>(in.beta[static_cast<std::size_t>((t * J + j) * H_v + h)]);

                    for (std::int64_t row = 0; row < V; ++row) {
                        double state_dot_k         = 0.0;
                        const std::size_t row_base = static_cast<std::size_t>(row * K);
                        for (std::int64_t col = 0; col < K; ++col) {
                            state_dot_k += state[row_base + static_cast<std::size_t>(col)] *
                                           k_logical[k_base + static_cast<std::size_t>(col)];
                        }
                        delta[static_cast<std::size_t>(row)] =
                            beta * (static_cast<double>(in.v[v_base + static_cast<std::size_t>(row)]) -
                                    step_alpha * state_dot_k);
                    }

                    for (std::int64_t row = 0; row < V; ++row) {
                        const std::size_t row_base = static_cast<std::size_t>(row * K);
                        const double row_delta     = delta[static_cast<std::size_t>(row)];
                        for (std::int64_t col = 0; col < K; ++col) {
                            const std::size_t index = row_base + static_cast<std::size_t>(col);
                            state[index]            = step_alpha * state[index] +
                                           row_delta * k_logical[k_base + static_cast<std::size_t>(col)];
                        }
                    }
                }

                const std::size_t q_base   = static_cast<std::size_t>((t * H_qk + qh) * K);
                const std::size_t out_base = static_cast<std::size_t>((t * H_v + h) * V);
                for (std::int64_t row = 0; row < V; ++row) {
                    double state_dot_q         = 0.0;
                    const std::size_t row_base = static_cast<std::size_t>(row * K);
                    for (std::int64_t col = 0; col < K; ++col) {
                        state_dot_q += state[row_base + static_cast<std::size_t>(col)] *
                                       q_logical[q_base + static_cast<std::size_t>(col)];
                    }
                    result.out[out_base + static_cast<std::size_t>(row)] = scale * state_dot_q;
                }

                if (record_snapshots) {
                    const std::size_t snapshot_base =
                        static_cast<std::size_t>(t) * state_size + state_base;
                    for (std::int64_t i = 0; i < head_state; ++i) {
                        result.snapshots[snapshot_base + static_cast<std::size_t>(i)] =
                            state[static_cast<std::size_t>(i)];
                    }
                }
            }

            for (std::int64_t i = 0; i < head_state; ++i) {
                result.final_state[state_base + static_cast<std::size_t>(i)] =
                    state[static_cast<std::size_t>(i)];
            }
        }
    });
    return result;
}

} // namespace infernix::test::gdn_ref
