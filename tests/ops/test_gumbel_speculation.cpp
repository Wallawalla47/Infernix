// Gumbel-max sampling (SamplingConfig::gumbel_max, the reproducible and lossless routes): a sampled
// request's speculative verification returns exactly the tokens plain sampling draws at the same
// positions, through the chain acceptance (single-block and multi-block routes) and the sparse
// acceptance; and the draws follow the truncated distribution (top-k, top-p).
//
// Plain sampling draws column c of a row with logical position (the input token's) L + c under
// kSamplePurposeDecode; the verification of a round with frontier L keys column c at L + c + 1. Both
// name the produced token's position, so the same Gumbel noise decides both.

#include "ops/op_family.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/candidate_selector.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_round.h"
#include "ops/op_tester.h"
#include "core/device.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

float bf16_round(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    u = ((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16) << 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

ops::SamplingConfig gumbel_config(unsigned long long seed) {
    ops::SamplingConfig c;
    c.temperature = 0.8F;
    c.top_k       = 20;
    c.top_p       = 0.95F;
    c.seed        = seed;
    c.gumbel_max  = true;
    return c;
}

// Plain sampling of one [rows, B] column set over the first `vocab` rows: every row's token at its logical
// position.
std::vector<std::int32_t> plain(const std::vector<float>& column_logits, int rows, int vocab, int batch,
                                const std::vector<ops::SamplingConfig>& configs, const std::vector<std::int32_t>& positions) {
    DeviceBuffer logits = to_device_bf16(column_logits);
    DeviceBuffer cfg    = to_device(configs);
    DeviceBuffer pos    = to_device(positions);
    DeviceBuffer out(static_cast<std::size_t>(batch) * 4);
    Tensor tl(logits.p, DType::BF16, {rows, batch}), to(out.p, DType::I32, {batch}), tp(pos.p, DType::I32, {batch});
    DeviceBuffer scratch(std::max<std::size_t>(ops::sampling_workspace_capacity_bytes(vocab, batch, batch), 1));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    ops::sample(tl, to, vocab, static_cast<const ops::SamplingConfig*>(cfg.p), tp, ops::kSamplePurposeDecode, workspace,
                nullptr);
    cuda_synchronize();
    return from_device<std::int32_t>(out, static_cast<std::size_t>(batch));
}

// Chain verification of K drafts per row against the plain tokens: row b's first accept[b] drafts are
// the plain tokens, the next (if any) is not; the round must license plain's tokens. The logits have
// `rows` rows, of which the first `vocab` are the token domain.
int verification_case(int vocab, int rows, int k, int batch, bool sparse, std::mt19937& rng) {
    const int cols = k + 1;
    std::normal_distribution<float> normal(0.0F, 3.0F);
    std::vector<float> logits(static_cast<std::size_t>(rows) * cols * batch);
    for (auto& v : logits) { v = bf16_round(normal(rng)); }
    std::vector<ops::SamplingConfig> configs;
    std::vector<std::int32_t> lengths(batch);
    for (int b = 0; b < batch; ++b) {
        configs.push_back(gumbel_config(1000 + 17 * b));
        lengths[b] = 300 + 41 * b;
    }
    // Plain tokens per column (input position L + c).
    std::vector<std::vector<std::int32_t>> y(batch, std::vector<std::int32_t>(cols));
    for (int c = 0; c < cols; ++c) {
        std::vector<float> column(static_cast<std::size_t>(rows) * batch);
        std::vector<std::int32_t> positions(batch);
        for (int b = 0; b < batch; ++b) {
            std::copy_n(logits.begin() + (static_cast<std::size_t>(b) * cols + c) * rows, rows,
                        column.begin() + static_cast<std::size_t>(b) * rows);
            positions[b] = lengths[b] + c;
        }
        const auto tokens = plain(column, rows, vocab, batch, configs, positions);
        for (int b = 0; b < batch; ++b) { y[b][c] = tokens[b]; }
    }
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k) * batch), extents(batch, k), accept(batch);
    for (int b = 0; b < batch; ++b) {
        accept[b] = b % 3 == 0 ? 0 : (b % 3 == 1 ? k / 2 : k);
        for (int j = 0; j < k; ++j) {
            drafts[static_cast<std::size_t>(b) * k + j] =
                j < accept[b] ? y[b][j] : (j == accept[b] ? (y[b][j] + 1) % vocab : static_cast<std::int32_t>(rng() % vocab));
        }
    }
    std::vector<std::int32_t> candidates(static_cast<std::size_t>(ops::kSparseSpeculativeCandidates) * k * batch);
    std::vector<float> q(candidates.size(), 0.0F);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const std::size_t draft = i / ops::kSparseSpeculativeCandidates;
        const int slot          = static_cast<int>(i % ops::kSparseSpeculativeCandidates);
        candidates[i]           = slot == 0 ? drafts[draft] : static_cast<std::int32_t>((drafts[draft] + 1 + slot) % vocab);
        q[i]                    = slot == 0 ? 0.6F : 0.4F / (ops::kSparseSpeculativeCandidates - 1);
    }
    DeviceBuffer d_logits = to_device_bf16(logits), d_drafts = to_device(drafts), d_extents = to_device(extents);
    DeviceBuffer d_lengths = to_device(lengths), d_cfg = to_device(configs);
    DeviceBuffer d_targets = to_device(std::vector<std::int32_t>(static_cast<std::size_t>(cols) * batch, 0));
    DeviceBuffer d_cand = to_device(candidates), d_q = to_device(q);
    DeviceBuffer d_anchors(static_cast<std::size_t>(batch) * 4), d_licensed(static_cast<std::size_t>(cols) * batch * 4),
        d_counts(static_cast<std::size_t>(batch) * 4), d_accepted(static_cast<std::size_t>(batch) * 4);
    Tensor tt(d_targets.p, DType::I32, {cols, batch}), tl(d_logits.p, DType::BF16, {rows, cols, batch});
    Tensor td(d_drafts.p, DType::I32, {k, batch}), te(d_extents.p, DType::I32, {batch});
    Tensor tlen(d_lengths.p, DType::I32, {batch}), ta(d_anchors.p, DType::I32, {batch});
    Tensor tlic(d_licensed.p, DType::I32, {cols, batch}), tc(d_counts.p, DType::I32, {batch});
    Tensor tacc(d_accepted.p, DType::I32, {batch});
    Tensor tcand(d_cand.p, DType::I32, {ops::kSparseSpeculativeCandidates, k, batch});
    Tensor tq(d_q.p, DType::FP32, {ops::kSparseSpeculativeCandidates, k, batch});
    const ops::SpeculativeAcceptExecutionEnvelope envelope{false};
    const std::size_t bytes =
        sparse ? ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(vocab, envelope, k, k, batch, batch)
               : ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(vocab, k, k, batch, batch);
    DeviceBuffer scratch(std::max<std::size_t>(bytes, 1));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    const auto* cfg = static_cast<const ops::SamplingConfig*>(d_cfg.p);
    if (sparse) {
        ops::speculative_accept_sparse_drafts(tt, tl, td, tcand, tq, te, tlen, ta, tlic, tc, tacc, vocab, cfg, envelope,
                                              workspace, nullptr);
    } else {
        ops::speculative_accept_greedy_drafts(tt, tl, td, te, tlen, ta, tlic, tc, tacc, vocab, cfg, workspace, nullptr);
    }
    cuda_synchronize();
    const auto licensed = from_device<std::int32_t>(d_licensed, static_cast<std::size_t>(cols) * batch);
    const auto accepted = from_device<std::int32_t>(d_accepted, static_cast<std::size_t>(batch));
    const auto out_len  = from_device<std::int32_t>(d_lengths, static_cast<std::size_t>(batch));
    int failures = 0;
    for (int b = 0; b < batch; ++b) {
        bool ok = accepted[b] == accept[b] && out_len[b] == lengths[b] + accept[b] + 1;
        for (int j = 0; j <= accept[b]; ++j) { ok = ok && licensed[static_cast<std::size_t>(b) * cols + j] == y[b][j]; }
        if (!ok) {
            ++failures;
            std::cerr << "FAIL " << (sparse ? "sparse" : "chain") << " V=" << vocab << " row " << b << ": accepted "
                      << accepted[b] << " (want " << accept[b] << ")\n";
        }
    }
    std::cout << (sparse ? "sparse" : "chain") << " verification V=" << vocab << " K=" << k << " B=" << batch << ": "
              << (failures == 0 ? "plain tokens" : "MISMATCH") << "\n";
    return failures;
}

// The draws follow the truncated distribution: one column, many seeds.
int distribution_case(std::mt19937& rng) {
    constexpr int kVocab = 200, kSeeds = 20000;
    std::normal_distribution<float> normal(0.0F, 1.5F);
    std::vector<float> column(kVocab);
    for (auto& v : column) { v = bf16_round(normal(rng)); }
    std::vector<float> logits(static_cast<std::size_t>(kVocab) * kSeeds);
    std::vector<ops::SamplingConfig> configs(kSeeds);
    std::vector<std::int32_t> positions(kSeeds, 77);
    for (int s = 0; s < kSeeds; ++s) {
        std::copy(column.begin(), column.end(), logits.begin() + static_cast<std::size_t>(s) * kVocab);
        configs[s] = gumbel_config(static_cast<unsigned long long>(s) * 7919ULL + 1);
    }
    const auto tokens = plain(logits, kVocab, kVocab, kSeeds, configs, positions);
    // The expected support: the top 20 by logit, weights exp((x - x0) / T), the shortest prefix whose
    // weight reaches top_p of the total, renormalized.
    std::vector<int> order(kVocab);
    for (int i = 0; i < kVocab; ++i) { order[i] = i; }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return column[a] > column[b] || (column[a] == column[b] && a < b); });
    std::vector<double> w(20);
    double total = 0.0;
    for (int j = 0; j < 20; ++j) {
        w[j] = std::exp((column[order[j]] - column[order[0]]) / 0.8);
        total += w[j];
    }
    int support = 0;
    double cum = 0.0;
    for (int j = 0; j < 20; ++j) {
        cum += w[j];
        support = j + 1;
        if (cum >= 0.95 * total) { break; }
    }
    double mass = 0.0;
    for (int j = 0; j < support; ++j) { mass += w[j]; }
    std::vector<int> count(kVocab, 0);
    for (const int t : tokens) { ++count[t]; }
    double worst = 0.0;
    int outside = 0;
    for (int v = 0; v < kVocab; ++v) {
        const int rank = static_cast<int>(std::find(order.begin(), order.end(), v) - order.begin());
        const double p = rank < support ? w[rank] / mass : 0.0;
        if (p == 0.0) {
            outside += count[v];
            continue;
        }
        worst = std::max(worst, std::fabs(count[v] / static_cast<double>(kSeeds) - p));
    }
    std::cout << "distribution: support " << support << ", largest frequency error " << worst << ", draws outside "
              << outside << "\n";
    if (outside != 0 || worst > 0.015) {
        std::cerr << "FAIL Gumbel-max draws do not follow the truncated distribution\n";
        return 1;
    }
    return 0;
}

// Coupled drafts (candidates ZH-01): candidate_selector_path's gumbel_max rows draw draft i with the Gumbel
// key its verification column gives each candidate, (seed, L + i + 1, token). With a drafter whose law at every
// position equals the target's (zero codebooks, so edge = unary score; the target's logits are those scores on
// the same 16 candidates, its support those 16), every draft must then be the target's own draw: the chain
// accepts all K. The same drafter drawing with its proposal uniform (a row without gumbel_max at the selector)
// is a draw from the same law that the verification accepts only by chance; its count is printed for
// comparison, not checked. `cuts`: the rows also have a top-p, a top-k or a min-p that leaves out some of the sixteen.
// The selector then has to leave out the same ones, or a draft is a token the target cannot draw.
int coupled_case(int k, int batch, std::mt19937& rng, bool cuts = false) {
    constexpr int kRows = 248320, kVocab = 248077, kRank = 256, kCandidates = 16;
    std::normal_distribution<float> normal(0.0F, 1.5F);
    const std::size_t lattice = static_cast<std::size_t>(kCandidates) * k * batch;
    std::vector<std::int32_t> ids(lattice);
    std::vector<float> unary(lattice);
    for (std::size_t column = 0; column < static_cast<std::size_t>(k) * batch; ++column) {
        const auto first = static_cast<std::int32_t>(rng() % (kVocab - 40 * kCandidates));
        for (int c = 0; c < kCandidates; ++c) {
            ids[column * kCandidates + c]   = first + 37 * c;
            unary[column * kCandidates + c] = bf16_round(normal(rng));
        }
    }
    std::vector<ops::SamplingConfig> coupled, plain_rows;
    std::vector<std::int32_t> lengths(batch), anchors(batch, 5);
    for (int b = 0; b < batch; ++b) {
        ops::SamplingConfig c = gumbel_config(4000 + 29 * b);
        c.top_k               = kCandidates; // the target's support: exactly the drafter's candidates
        c.top_p               = 1.0F;
        if (cuts) {
            c.top_k = b % 3 == 1 ? 4 : kCandidates;
            c.top_p = b % 3 == 0 ? 0.7F : b % 3 == 1 ? 0.75F : 0.9F;
            c.min_p = b % 3 == 2 ? 0.15F : 0.0F;
        }
        coupled.push_back(c);
        c.gumbel_max = false;
        plain_rows.push_back(c);
        lengths[b] = 500 + 13 * b;
    }
    // The target's logits: -30 off the candidates, the candidates' scores at their column; the bonus
    // column repeats the last position's.
    const int cols = k + 1;
    std::vector<float> logits(static_cast<std::size_t>(kRows) * cols * batch, -30.0F);
    for (int b = 0; b < batch; ++b) {
        for (int column = 0; column < cols; ++column) {
            const std::size_t at = static_cast<std::size_t>(b) * k + std::min(column, k - 1);
            for (int c = 0; c < kCandidates; ++c) {
                logits[(static_cast<std::size_t>(b) * cols + column) * kRows + ids[at * kCandidates + c]] =
                    unary[at * kCandidates + c];
            }
        }
    }
    DeviceBuffer d_ids = to_device(ids), d_unary = to_device(unary), d_anchors = to_device(anchors);
    DeviceBuffer d_base = to_device(lengths);
    DeviceBuffer d_hidden(static_cast<std::size_t>(kRank) * k * batch * 2);
    DeviceBuffer d_predecessor(static_cast<std::size_t>(kRank) * kRows * 2), d_successor(d_predecessor.bytes);
    cuda_check(cudaMemset(d_hidden.p, 0, d_hidden.bytes), "cudaMemset");
    cuda_check(cudaMemset(d_predecessor.p, 0, d_predecessor.bytes), "cudaMemset");
    cuda_check(cudaMemset(d_successor.p, 0, d_successor.bytes), "cudaMemset");
    DeviceBuffer d_logits = to_device_bf16(logits);
    const auto accepted_with = [&](const std::vector<ops::SamplingConfig>& selector_configs) {
        DeviceBuffer d_sel = to_device(selector_configs), d_cfg = to_device(coupled);
        DeviceBuffer d_drafts(static_cast<std::size_t>(k) * batch * 4), d_q(lattice * 4);
        Tensor tids(d_ids.p, DType::I32, {kCandidates, k, batch}), tunary(d_unary.p, DType::FP32, {kCandidates, k, batch});
        Tensor thidden(d_hidden.p, DType::BF16, {kRank, k, batch}), tanchors(d_anchors.p, DType::I32, {batch});
        Tensor tpred(d_predecessor.p, DType::BF16, {kRank, kRows}), tsucc(d_successor.p, DType::BF16, {kRank, kRows});
        Tensor tbase(d_base.p, DType::I32, {batch});
        Tensor tdrafts(d_drafts.p, DType::I32, {k, batch}), tq(d_q.p, DType::FP32, {kCandidates, k, batch});
        DeviceBuffer selector_scratch(std::max<std::size_t>(ops::candidate_selector_path_workspace_capacity_bytes(k, k, batch, batch), 1));
        WorkspaceArena selector_workspace(DeviceSpan{selector_scratch.p, selector_scratch.bytes});
        ops::candidate_selector_path(tids, tunary, thidden, tanchors, tpred, tsucc, tbase,
                                     static_cast<const ops::SamplingConfig*>(d_sel.p), tdrafts, tq, nullptr,
                                     selector_workspace, nullptr);
        DeviceBuffer d_extents = to_device(std::vector<std::int32_t>(batch, k)), d_lengths = to_device(lengths);
        DeviceBuffer d_targets = to_device(std::vector<std::int32_t>(static_cast<std::size_t>(cols) * batch, 0));
        DeviceBuffer d_round_anchors(static_cast<std::size_t>(batch) * 4), d_licensed(static_cast<std::size_t>(cols) * batch * 4),
            d_counts(static_cast<std::size_t>(batch) * 4), d_accepted(static_cast<std::size_t>(batch) * 4);
        Tensor tt(d_targets.p, DType::I32, {cols, batch}), tl(d_logits.p, DType::BF16, {kRows, cols, batch});
        Tensor te(d_extents.p, DType::I32, {batch}), tlen(d_lengths.p, DType::I32, {batch});
        Tensor ta(d_round_anchors.p, DType::I32, {batch}), tlic(d_licensed.p, DType::I32, {cols, batch});
        Tensor tc(d_counts.p, DType::I32, {batch}), tacc(d_accepted.p, DType::I32, {batch});
        DeviceBuffer scratch(std::max<std::size_t>(
            ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(kVocab, k, k, batch, batch), 1));
        WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
        ops::speculative_accept_greedy_drafts(tt, tl, tdrafts, te, tlen, ta, tlic, tc, tacc, kVocab,
                                              static_cast<const ops::SamplingConfig*>(d_cfg.p), workspace, nullptr);
        cuda_synchronize();
        return from_device<std::int32_t>(d_accepted, static_cast<std::size_t>(batch));
    };
    const auto coupled_accepted = accepted_with(coupled);
    const auto plain_accepted   = accepted_with(plain_rows);
    int failures = 0, coupled_total = 0, plain_total = 0;
    for (int b = 0; b < batch; ++b) {
        coupled_total += coupled_accepted[b];
        plain_total += plain_accepted[b];
        if (coupled_accepted[b] != k) {
            ++failures;
            std::cerr << "FAIL coupled drafts row " << b << ": accepted " << coupled_accepted[b] << " of " << k << "\n";
        }
    }
    std::cout << "coupled drafts K=" << k << " B=" << batch << (cuts ? " cut" : "") << ": accepted " << coupled_total << " of " << k * batch
              << " (proposal-uniform drafts of the same law: " << plain_total << ")\n";
    return failures;
}

std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

// The full-vocabulary draw's Gumbel noise at (seed, produced position, token), in FP64 from its documented key
// (sampling.h): w = (the key's high 32 bits + 0.5) 2^-32 (in FP32, held below 1), g = -log(-log(1 - w)).
double oracle_full_noise(std::uint64_t seed, std::int32_t position, std::int32_t token) {
    std::uint64_t key = splitmix64(seed ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) *
                                           0xD1B54A32D192ED03ULL));
    key = splitmix64(key ^ (static_cast<std::uint64_t>(ops::kSamplePurposeGumbel) << 21) ^
                     (static_cast<std::uint64_t>(static_cast<std::uint32_t>(token)) * 0x2545F4914F6CDD1DULL));
    const float w = std::min((static_cast<float>(static_cast<std::uint32_t>(key >> 32)) + 0.5F) * 0x1p-32F,
                             0x1.fffffep-1F);
    return -std::log(-std::log1p(-static_cast<double>(w)));
}

// Coupled drafts on a call that verifies them by equality with sample()'s own draws (candidate_selector_path's
// couple_draws, Inkling 2's DFlash2): draft i of a round at frontier L is coupled with the target's draw at verify
// column i (input position L + i). `whole`: the rows sample the whole vocabulary (top_k 0), and draft i is the
// candidate maximizing edge / temperature + that draw's Gumbel noise (keyed at L + i + 1). With the edges equal to the
// target's logits on the candidates (zero codebooks; every other logit -60, never drawn), every draft must be plain
// sampling's own token at its column: rows at temperature 1 and 0.7, a greedy row, and a row that also sets
// gumbel_max (full_vocabulary takes precedence, as in sample()). Each sampled draft of a row without gumbel_max is also
// the FP64 oracle's (oracle_full_noise, its documented key) wherever the oracle's two best scores differ by more than
// 1e-4, which pins the key to the documented one rather than to sample()'s alone. Else the rows sample the default top
// 20, which couple_draws leaves alone: a sampled row without gumbel_max draws exactly as without it (the proposal's
// uniform), and the greedy and gumbel_max rows are plain sampling's tokens (the Gumbel-max coupling of candidates
// ZH-01). The rows' proposal-uniform drafts (no couple_draws) match plain sampling only by chance; their count is
// printed, not checked, and their proposal_q must equal the coupled call's (coupling changes the draw, not the law).
// `tiny` (RX-09): the sampled rows run at temperature 1e-7, where |edge| / T passes the exact bound, and two candidates
// of every column tie for the best edge: the target draws over keys centred on its best logit and the draft over
// edges centred on its best candidate, so each tie is decided by the noise alone, as the FP64 oracle decides it.
int coupled_draws_case(int k, int batch, bool softcap, bool whole, std::mt19937& rng, bool tiny = false) {
    // Inkling 2 Mini's logits: its real vocabulary's rows (the Program samples [vocab, columns], the domain its rows).
    constexpr int kVocab = 200058, kRows = kVocab, kRank = 256, kCandidates = 16;
    std::normal_distribution<float> normal(0.0F, 2.0F);
    const std::size_t lattice = static_cast<std::size_t>(kCandidates) * k * batch;
    std::vector<std::int32_t> ids(lattice);
    std::vector<float> unary(lattice);
    for (std::size_t column = 0; column < static_cast<std::size_t>(k) * batch; ++column) {
        const auto first = static_cast<std::int32_t>(rng() % (kVocab - 40 * kCandidates));
        for (int c = 0; c < kCandidates; ++c) {
            ids[column * kCandidates + c]   = first + 37 * c;
            unary[column * kCandidates + c] = normal(rng);
        }
        if (tiny) {
            float top = unary[column * kCandidates];
            for (int c = 1; c < kCandidates; ++c) { top = std::max(top, unary[column * kCandidates + c]); }
            unary[column * kCandidates + 3] = unary[column * kCandidates + 9] = top + 1.0F;
        }
    }
    std::vector<ops::SamplingConfig> target(batch);
    std::vector<std::int32_t> lengths(batch), anchors(batch, 5);
    for (int b = 0; b < batch; ++b) {
        ops::SamplingConfig c;
        c.temperature     = b % 4 == 1 ? 0.0F : (tiny ? 1e-7F : (b % 2 == 0 ? 1.0F : 0.7F));
        c.top_k           = whole ? 0 : 20;
        c.top_p           = 1.0F;
        c.min_p           = 0.0F;
        c.seed            = 9000 + 37 * b;
        c.full_vocabulary = whole;
        c.gumbel_max      = b % 4 == 3;
        target[b]         = c;
        lengths[b]        = 700 + 19 * b;
    }
    constexpr float kSoftcap = 30.0F; // Inkling 2's final_logit_softcapping (the selector's after its correction)
    DeviceBuffer d_ids = to_device(ids), d_unary = to_device(unary), d_anchors = to_device(anchors);
    DeviceBuffer d_base = to_device(lengths), d_sel = to_device(target);
    DeviceBuffer d_hidden(static_cast<std::size_t>(kRank) * k * batch * 2);
    DeviceBuffer d_predecessor(static_cast<std::size_t>(kRank) * kVocab * 2), d_successor(d_predecessor.bytes);
    cuda_check(cudaMemset(d_hidden.p, 0, d_hidden.bytes), "cudaMemset");
    cuda_check(cudaMemset(d_predecessor.p, 0, d_predecessor.bytes), "cudaMemset");
    cuda_check(cudaMemset(d_successor.p, 0, d_successor.bytes), "cudaMemset");
    struct Walk {
        std::vector<std::int32_t> drafts;
        std::vector<float> q;
    };
    const auto walk = [&](bool couple) {
        DeviceBuffer d_drafts(static_cast<std::size_t>(k) * batch * 4), d_q(lattice * 4);
        Tensor tids(d_ids.p, DType::I32, {kCandidates, k, batch}), tunary(d_unary.p, DType::FP32, {kCandidates, k, batch});
        Tensor thidden(d_hidden.p, DType::BF16, {kRank, k, batch}), tanchors(d_anchors.p, DType::I32, {batch});
        Tensor tpred(d_predecessor.p, DType::BF16, {kRank, kVocab}), tsucc(d_successor.p, DType::BF16, {kRank, kVocab});
        Tensor tbase(d_base.p, DType::I32, {batch});
        Tensor tdrafts(d_drafts.p, DType::I32, {k, batch}), tq(d_q.p, DType::FP32, {kCandidates, k, batch});
        DeviceBuffer scratch(std::max<std::size_t>(ops::candidate_selector_path_workspace_capacity_bytes(k, k, batch, batch), 1));
        WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
        ops::candidate_selector_path(tids, tunary, thidden, tanchors, tpred, tsucc, tbase,
                                     static_cast<const ops::SamplingConfig*>(d_sel.p), tdrafts, tq, nullptr, workspace,
                                     nullptr, softcap ? kSoftcap : 0.0F, couple);
        cuda_synchronize();
        return Walk{from_device<std::int32_t>(d_drafts, static_cast<std::size_t>(k) * batch),
                    from_device<float>(d_q, lattice)};
    };
    // The edges the selector scores: unary, or softcap * tanh(unary / softcap) (here the host's tanh, which may differ
    // from the device's tanhf by an ulp: only two scores within that of each other could then draw differently, which
    // this fixed fixture does not hold).
    std::vector<float> edges = unary;
    if (softcap) {
        for (float& e : edges) { e = kSoftcap * std::tanh(e / kSoftcap); }
    }
    // The target's logits: the edges on the column's candidates, -60 elsewhere; its column i is draft i's position.
    std::vector<std::vector<std::int32_t>> plain_tokens(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) {
        std::vector<float> logits(static_cast<std::size_t>(kRows) * batch, -60.0F);
        std::vector<std::int32_t> positions(batch);
        for (int b = 0; b < batch; ++b) {
            const std::size_t at = static_cast<std::size_t>(b) * k + i;
            for (int c = 0; c < kCandidates; ++c) {
                logits[static_cast<std::size_t>(b) * kRows + ids[at * kCandidates + c]] = edges[at * kCandidates + c];
            }
            positions[b] = lengths[b] + i;
        }
        DeviceBuffer d_logits = to_device(logits), d_cfg = to_device(target), d_pos = to_device(positions);
        DeviceBuffer d_out(static_cast<std::size_t>(batch) * 4);
        Tensor tl(d_logits.p, DType::FP32, {kRows, batch}), to(d_out.p, DType::I32, {batch});
        Tensor tp(d_pos.p, DType::I32, {batch});
        DeviceBuffer scratch(std::max<std::size_t>(ops::sampling_workspace_capacity_bytes(kVocab, batch, batch), 1));
        WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
        ops::sample(tl, to, kVocab, static_cast<const ops::SamplingConfig*>(d_cfg.p), tp, ops::kSamplePurposeDecode,
                    workspace, nullptr, true); // as Inkling 2's every call declares
        cuda_synchronize();
        plain_tokens[static_cast<std::size_t>(i)] = from_device<std::int32_t>(d_out, static_cast<std::size_t>(batch));
    }
    const Walk coupled = walk(true), proposal = walk(false);
    const std::string mode = std::string(whole ? "whole-vocabulary" : "top-20") + (tiny ? " at T 1e-7" : "");
    int failures = 0, matched = 0, chance = 0, off_argmax = 0, judged = 0;
    for (int b = 0; b < batch; ++b) {
        const double T = target[b].temperature;
        for (int i = 0; i < k; ++i) {
            const std::size_t at   = static_cast<std::size_t>(b) * k + i;
            const std::int32_t own = plain_tokens[static_cast<std::size_t>(i)][static_cast<std::size_t>(b)];
            int best = 0;
            for (int c = 1; c < kCandidates; ++c) { best = edges[at * kCandidates + c] > edges[at * kCandidates + best] ? c : best; }
            off_argmax += coupled.drafts[at] != ids[at * kCandidates + best] ? 1 : 0;
            const bool untouched = !whole && T > 0.0 && !target[b].gumbel_max; // a top-20 row couple_draws leaves
            if (whole && T > 0.0 && !target[b].gumbel_max) {
                // The FP64 oracle's coupled draw and its margin.
                std::vector<double> score(kCandidates);
                for (int c = 0; c < kCandidates; ++c) {
                    score[c] = edges[at * kCandidates + c] / T +
                               oracle_full_noise(target[b].seed, lengths[b] + i + 1, ids[at * kCandidates + c]);
                }
                int pick = 0;
                for (int c = 1; c < kCandidates; ++c) { pick = score[c] > score[pick] ? c : pick; }
                double second = -1e300;
                for (int c = 0; c < kCandidates; ++c) {
                    if (c != pick) { second = std::max(second, score[c]); }
                }
                if (score[pick] - second > 1e-4) {
                    ++judged;
                    if (coupled.drafts[at] != ids[at * kCandidates + pick]) {
                        ++failures;
                        std::cerr << "FAIL " << mode << " coupling row " << b << " draft " << i << ": drafted "
                                  << coupled.drafts[at] << ", the FP64 oracle's " << ids[at * kCandidates + pick] << "\n";
                    }
                }
            }
            chance += proposal.drafts[at] == own ? 1 : 0;
            if (untouched) {
                if (coupled.drafts[at] != proposal.drafts[at]) {
                    ++failures;
                    std::cerr << "FAIL " << mode << " row " << b << " draft " << i
                              << ": couple_draws changed a top-20 row's proposal draw\n";
                }
            } else if (coupled.drafts[at] == own) {
                ++matched;
            } else {
                ++failures;
                std::cerr << "FAIL " << mode << " coupling row " << b << " draft " << i << ": drafted " << coupled.drafts[at]
                          << ", plain sampling's " << own << "\n";
            }
            for (int c = 0; c < kCandidates; ++c) {
                if (coupled.q[at * kCandidates + c] != proposal.q[at * kCandidates + c]) {
                    ++failures;
                    std::cerr << "FAIL " << mode << " coupling row " << b << " draft " << i << ": proposal_q differs\n";
                    break;
                }
            }
        }
    }
    std::cout << mode << " coupled drafts K=" << k << " B=" << batch << (softcap ? " softcap" : "") << ": " << matched
              << " of " << k * batch << " are plain sampling's tokens, " << judged
              << " judged against the FP64 key oracle (" << off_argmax
              << " off the argmax; the same rows' proposal-uniform drafts: " << chance << ")\n";
    if (whole && judged == 0) {
        std::cerr << "FAIL " << mode << " coupling: no draft was judged against the FP64 key oracle\n";
        ++failures;
    }
    return failures;
}

// Coupled argmax drafts (speculative_couple_drafts, candidates QK-04): a Gumbel-max row's MTP draft of step `step`,
// re-drawn under the key its verification column gives each token (L + step + 1), is plain sampling's own draw of
// the drafter's logits at the input position L + step (the same support and noise: checked exactly, which pins the
// key's offset), so verification by equality accepts it whenever the drafter's logits are the target's. A greedy row
// and a sampled row without gumbel_max keep their argmax drafts; probability follows the re-drawn row
// (argmax_with_probability's, then exp(l_new - lse)). `shortlist`: the drafter's rows are an increasing id map over
// 65,536 of the tokens (the target's logits off the map are -30, so its support is on the map).
int couple_drafts_case(int batch, int step, bool shortlist, std::mt19937& rng) {
    constexpr int kRows = 248320, kVocab = 248077, kHead = 65536, per = 1;
    const int head_rows = shortlist ? kHead : kRows, valid = shortlist ? kHead : kVocab;
    const int cols = step + 2; // the target's verification columns
    const int drafts_per_row = per, columns = per * batch;
    std::vector<std::int32_t> map(kHead);
    if (shortlist) {
        std::vector<std::int32_t> all(kVocab);
        for (int v = 0; v < kVocab; ++v) { all[static_cast<std::size_t>(v)] = v; }
        std::shuffle(all.begin(), all.end(), rng);
        std::copy_n(all.begin(), kHead, map.begin());
        std::sort(map.begin(), map.end());
    }
    const auto token_of = [&](int row) { return shortlist ? map[static_cast<std::size_t>(row)] : row; };
    std::normal_distribution<float> normal(0.0F, 3.0F);
    std::vector<float> target(static_cast<std::size_t>(kRows) * cols * batch, shortlist ? -30.0F : 0.0F);
    for (int b = 0; b < batch; ++b) {
        for (int c = 0; c < cols; ++c) {
            float* column = target.data() + (static_cast<std::size_t>(b) * cols + c) * kRows;
            if (shortlist) {
                for (int r = 0; r < kHead; ++r) { column[map[static_cast<std::size_t>(r)]] = bf16_round(normal(rng)); }
            } else {
                for (int v = 0; v < kRows; ++v) { column[v] = bf16_round(normal(rng)); }
            }
        }
    }
    // The drafter's column for row b's draft: the target's verifying column.
    const auto verifying = [&](int) { return step; };
    std::vector<float> drafter(static_cast<std::size_t>(head_rows) * columns);
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j < drafts_per_row; ++j) {
            const float* column = target.data() + (static_cast<std::size_t>(b) * cols + verifying(j)) * kRows;
            float* out          = drafter.data() + (static_cast<std::size_t>(b) * per + j) * head_rows;
            for (int r = 0; r < head_rows; ++r) { out[r] = column[token_of(r)]; }
        }
    }
    // Row 1 greedy, row 2 sampled without gumbel_max, the others coupled.
    std::vector<ops::SamplingConfig> configs;
    std::vector<std::int32_t> lengths(batch);
    for (int b = 0; b < batch; ++b) {
        ops::SamplingConfig c = gumbel_config(7000 + 31 * b);
        if (b == 1) { c.temperature = 0.0F; }
        if (b == 2) { c.gumbel_max = false; }
        configs.push_back(c);
        lengths[b] = 900 + 23 * b;
    }
    const auto coupled = [&](int b) { return b != 1 && b != 2; };

    DeviceBuffer d_drafter = to_device_bf16(drafter), d_cfg = to_device(configs), d_lengths = to_device(lengths);
    DeviceBuffer d_map = to_device(map), d_drafts(static_cast<std::size_t>(columns) * 4),
                 d_probability(static_cast<std::size_t>(columns) * 4);
    Tensor tdrafter(d_drafter.p, DType::BF16, {head_rows, columns}), tdrafts(d_drafts.p, DType::I32, {columns});
    Tensor tprobability(d_probability.p, DType::FP32, {columns}), tlengths(d_lengths.p, DType::I32, {batch});
    DeviceBuffer scratch(std::max(ops::argmax_with_probability_workspace_bytes(DType::BF16, head_rows, valid, columns),
                                  ops::speculative_couple_drafts_workspace_bytes(valid, columns)));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    ops::argmax_with_probability(tdrafter, tdrafts, tprobability, valid, workspace, nullptr);
    cuda_synchronize();
    const auto argmax_drafts = from_device<std::int32_t>(d_drafts, static_cast<std::size_t>(columns));
    ops::speculative_couple_drafts(tdrafter, valid, shortlist ? static_cast<const std::int32_t*>(d_map.p) : nullptr,
                                   static_cast<const ops::SamplingConfig*>(d_cfg.p), tlengths, step + 1, tdrafts,
                                   tprobability, workspace, nullptr);
    cuda_synchronize();
    const auto rows        = from_device<std::int32_t>(d_drafts, static_cast<std::size_t>(columns));
    const auto probability = from_device<float>(d_probability, static_cast<std::size_t>(columns));

    int failures = 0, redrawn = 0;
    // Plain sampling of the drafter's logits at each draft's input position (token ids).
    std::vector<std::vector<std::int32_t>> plain_tokens(static_cast<std::size_t>(batch));
    for (int j = 0; j < drafts_per_row; ++j) {
        std::vector<float> column(static_cast<std::size_t>(kRows) * batch);
        std::vector<std::int32_t> positions(batch);
        for (int b = 0; b < batch; ++b) {
            std::copy_n(target.begin() + (static_cast<std::size_t>(b) * cols + verifying(j)) * kRows, kRows,
                        column.begin() + static_cast<std::size_t>(b) * kRows);
            positions[b] = lengths[b] + verifying(j);
        }
        const auto tokens = plain(column, kRows, kVocab, batch, configs, positions);
        for (int b = 0; b < batch; ++b) { plain_tokens[static_cast<std::size_t>(b)].push_back(tokens[b]); }
    }
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j < drafts_per_row; ++j) {
            const std::size_t t = static_cast<std::size_t>(b) * per + j;
            if (!coupled(b)) {
                if (rows[t] != argmax_drafts[t]) {
                    ++failures;
                    std::cerr << "FAIL couple: uncoupled row " << b << " draft " << j << " changed\n";
                }
                continue;
            }
            redrawn += rows[t] != argmax_drafts[t] ? 1 : 0;
            if (token_of(rows[t]) != plain_tokens[static_cast<std::size_t>(b)][static_cast<std::size_t>(j)]) {
                ++failures;
                std::cerr << "FAIL couple: row " << b << " draft " << j << " token " << token_of(rows[t])
                          << ", plain sampling's " << plain_tokens[static_cast<std::size_t>(b)][static_cast<std::size_t>(j)]
                          << "\n";
            }
            // The head's probability of the drawn row, in FP64 from the stored logits.
            const float* column = drafter.data() + t * head_rows;
            double sum          = 0.0;
            for (int r = 0; r < valid; ++r) { sum += std::exp(static_cast<double>(column[r]) - column[rows[t]]); }
            const double want = 1.0 / sum;
            if (!(std::abs(probability[t] - want) <= 1e-4 * want)) {
                ++failures;
                std::cerr << "FAIL couple: row " << b << " draft " << j << " probability " << probability[t]
                          << ", want " << want << "\n";
            }
        }
    }
    std::cout << "coupled MTP drafts step=" << step << " B=" << batch << (shortlist ? " shortlist" : "")
              << ": " << (failures == 0 ? "plain sampling's draws" : "MISMATCH") << " (" << redrawn
              << " re-drawn off the argmax)\n";
    return failures;
}

// speculative_couple_sparse_drafts against the FP64 oracle of its formula (oracle_full_noise, the documented key) and
// against plain full-vocabulary sampling: the target holds `count` finite-mass rows (every other logit -60, never drawn)
// and the op gets those rows' log-probabilities, so at the target's temperature each draft is plain sampling's token.
// Row 1 is greedy, row 2 runs at 1e-7 with its two best tied, the others at 1, 0.7 and 0.5.
int couple_sparse_case(int count, int batch, int step, bool mapped, std::mt19937& rng) {
    constexpr int kVocab = 262144;
    std::normal_distribution<float> normal(0.0F, 1.5F);
    std::uniform_int_distribution<int> pick(0, kVocab - 1);
    std::vector<float> logits(static_cast<std::size_t>(kVocab) * batch, -60.0F), logprobs;
    std::vector<std::int32_t> rows, ids(static_cast<std::size_t>(count) * batch), lengths(batch), positions(batch);
    std::vector<ops::SamplingConfig> configs;
    for (int b = 0; b < batch; ++b) {
        ops::SamplingConfig c;
        c.temperature     = b == 1 ? 0.0F : b == 2 ? 1e-7F : b % 3 == 0 ? 1.0F : b % 3 == 1 ? 0.7F : 0.5F;
        c.top_k           = 0;
        c.seed            = 5100 + 17 * b;
        c.full_vocabulary = true;
        configs.push_back(c);
        lengths[b]   = 700 + 41 * b;
        positions[b] = lengths[b] + step;
        std::vector<float> values(count);
        for (float& v : values) { v = bf16_round(normal(rng)); }
        std::sort(values.rbegin(), values.rend());
        if (b == 2 && count > 1) { values[1] = values[0]; }
        double sum = 0.0;
        for (const float v : values) { sum += std::exp(static_cast<double>(v)); }
        for (int j = 0; j < count; ++j) {
            int id = pick(rng);
            while (std::find(ids.begin() + b * count, ids.begin() + b * count + j, id) != ids.begin() + b * count + j) {
                id = pick(rng);
            }
            ids[b * count + j]                                  = id;
            logits[static_cast<std::size_t>(b) * kVocab + id] = values[j];
            logprobs.push_back(static_cast<float>(values[j] - std::log(sum)));
            rows.push_back(mapped ? b * count + j : id);
        }
    }
    DeviceBuffer d_rows = to_device(rows), d_lp = to_device(logprobs), d_map = to_device(ids), d_cfg = to_device(configs),
                 d_lengths = to_device(lengths), d_drafts(static_cast<std::size_t>(batch) * 4),
                 d_confidence(static_cast<std::size_t>(batch) * 4);
    Tensor tdrafts(d_drafts.p, DType::I32, {batch}), tconfidence(d_confidence.p, DType::FP32, {batch});
    ops::speculative_couple_sparse_drafts(Tensor(d_rows.p, DType::I32, {count, batch}), Tensor(d_lp.p, DType::FP32, {count, batch}),
                                          mapped ? static_cast<const std::int32_t*>(d_map.p) : nullptr,
                                          static_cast<const ops::SamplingConfig*>(d_cfg.p),
                                          Tensor(d_lengths.p, DType::I32, {batch}), step + 1, tdrafts, tconfidence, nullptr);
    cuda_synchronize();
    const auto drafts     = from_device<std::int32_t>(d_drafts, static_cast<std::size_t>(batch));
    const auto confidence = from_device<float>(d_confidence, static_cast<std::size_t>(batch));

    DeviceBuffer d_logits = to_device(logits), d_positions = to_device(positions), d_out(static_cast<std::size_t>(batch) * 4),
                 scratch(ops::sampling_workspace_capacity_bytes(kVocab, batch, batch));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    Tensor out(d_out.p, DType::I32, {batch});
    ops::sample(Tensor(d_logits.p, DType::FP32, {kVocab, batch}), out, kVocab, static_cast<const ops::SamplingConfig*>(d_cfg.p),
                Tensor(d_positions.p, DType::I32, {batch}), ops::kSamplePurposeDecode, workspace, nullptr, true);
    cuda_synchronize();
    const auto plain_tokens = from_device<std::int32_t>(d_out, static_cast<std::size_t>(batch));

    int failures = 0, close = 0, off_best = 0;
    for (int b = 0; b < batch; ++b) {
        const float* lp = logprobs.data() + b * count;
        int want        = 0;
        double best = -std::numeric_limits<double>::infinity(), second = best;
        for (int j = 0; j < count && configs[b].temperature > 0.0F; ++j) {
            const double score = (static_cast<double>(lp[j]) - lp[0]) / configs[b].temperature +
                                 oracle_full_noise(configs[b].seed, lengths[b] + step + 1, ids[b * count + j]);
            if (score > best) {
                second = best;
                best   = score;
                want   = j;
            } else {
                second = std::max(second, score);
            }
        }
        off_best += want != 0;
        if (configs[b].temperature > 0.0F && best - second < 1e-4) {
            ++close;
            continue;
        }
        if (drafts[b] != ids[b * count + want] || confidence[b] != lp[want] || plain_tokens[b] != drafts[b]) {
            ++failures;
            std::cerr << "FAIL couple_sparse: row " << b << " drafted " << drafts[b] << " (" << confidence[b] << "), oracle "
                      << ids[b * count + want] << " (" << lp[want] << "), plain sampling " << plain_tokens[b] << "\n";
        }
    }
    std::cout << "coupled sparse drafts n=" << count << " step=" << step << " B=" << batch << (mapped ? " mapped" : "") << ": "
              << (failures == 0 ? "the oracle's and plain sampling's" : "MISMATCH") << " (" << off_best
              << " off the best rank, " << close << " too close to judge)\n";
    return failures;
}

} // namespace

INFERNIX_OP_TEST(gumbel_speculation) {
    if (cuda_unavailable()) {
        std::cout << "gumbel_speculation: SKIP (CUDA unavailable)\n";
        return 77;
    }
    std::mt19937 rng(20261021);
    int failures = 0;
    try {
        // The sparse acceptance serves Qwen's public token domain (248,077 of 248,320 logit rows) only.
        failures += verification_case(200, 200, 4, 6, false, rng);
        failures += verification_case(248077, 248320, 4, 6, false, rng);
        failures += verification_case(248077, 248320, 7, 3, true, rng);
        failures += distribution_case(rng);
        failures += coupled_case(7, 6, rng);
        failures += coupled_case(15, 2, rng);
        failures += coupled_case(7, 6, rng, true);
        failures += coupled_case(15, 3, rng, true);
        failures += coupled_draws_case(7, 8, false, true, rng);
        failures += coupled_draws_case(7, 5, true, true, rng);
        failures += coupled_draws_case(7, 8, false, false, rng);
        failures += coupled_draws_case(7, 5, true, false, rng);
        failures += coupled_draws_case(7, 8, false, true, rng, true);
        failures += coupled_draws_case(7, 5, true, true, rng, true);
        for (int step = 0; step < 4; ++step) {
            failures += couple_sparse_case(4, 8, step, true, rng);
            failures += couple_sparse_case(step == 3 ? 1 : 16, 5, step, false, rng);
        }
        failures += couple_drafts_case(4, 0, false, rng);
        failures += couple_drafts_case(5, 1, true, rng);
        failures += couple_drafts_case(6, 2, false, rng);
        failures += couple_drafts_case(8, 4, true, rng);
    } catch (const std::exception& e) {
        std::cerr << "FAIL exception: " << e.what() << "\n";
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failures\n";
        return 1;
    }
    std::cout << "gumbel_speculation: verification returns plain sampling's tokens\n";
    return 0;
}
